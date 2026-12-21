# SPDX-License-Identifier: Apache-2.0
"""MP CacheBlend scheduler adapter using the server's unified lookup RPC."""

# Standard
from typing import Any
import time

# Third Party
from lmcache.integration.vllm.vllm_multi_process_adapter import (
    ExtraConfigDefault,
    LMCacheMPSchedulerAdapter,
)
from lmcache.utils import init_logger
from lmcache.v1.common.custom_types import (
    CBUnifiedLookupResult,
    IPCCacheServerKey,
)
from lmcache.v1.common.token_codec import num_packed_tokens
from lmcache.v1.transport.futures import MessagingFuture

logger = init_logger(__name__)


class MPBlendSchedulerAdapter(LMCacheMPSchedulerAdapter):
    """Use the server's unified lookup in place of the ordinary prefix RPC."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if len(self.req_clients) != 1:
            raise ValueError("MP CacheBlend requires one MP server")
        self._blend_server_url, self._blend_client = next(
            iter(self.req_clients.items())
        )
        cfg = kwargs.get("extra_config") or {}
        self._blend_timeout = float(
            cfg.get("lmcache.mp.mq_timeout", ExtraConfigDefault.mq_timeout.default)
        )
        self._blend_pending: dict[
            str,
            tuple[
                IPCCacheServerKey,
                MessagingFuture[CBUnifiedLookupResult | None],
                float,
            ],
        ] = {}
        self._blend_draining: dict[
            str, tuple[MessagingFuture[CBUnifiedLookupResult | None], float]
        ] = {}
        self._blend_resolved: dict[
            str, tuple[IPCCacheServerKey, CBUnifiedLookupResult]
        ] = {}

    def maybe_submit_lookup_request(
        self,
        request_id: str,
        packed_token_ids: bytes,
        cache_salt: str = "",
        request_configs: dict[str, Any] | None = None,
        reserve_last_token: bool = False,
        include_unfull_chunk: bool = False,
        start: int = 0,
    ) -> bool:
        self._ensure_heartbeat_started()
        if not self.is_healthy or request_id in self._blend_pending:
            return False
        if request_id in self._blend_resolved:
            return False
        end = max(0, num_packed_tokens(packed_token_ids) - int(reserve_last_token))
        if not include_unfull_chunk:
            end -= end % self.lmcache_tokens_per_chunk
        key = IPCCacheServerKey(
            model_name=self.model_name,
            world_size=self.world_size,
            worker_id=None,
            token_bytes=packed_token_ids,
            start=start,
            end=end,
            request_id=request_id,
            cache_salt=cache_salt,
            request_configs=request_configs,
        )
        future = self._blend_client.cb_unified_lookup(key, self.tp_size)
        self._blend_pending[request_id] = (
            key,
            future,
            time.monotonic() + self._blend_timeout,
        )
        return True

    def check_lookup_result(self, request_id: str) -> int | None:
        if not self.is_healthy:
            self._blend_pending.pop(request_id, None)
            return 0
        resolved = self._blend_resolved.get(request_id)
        if resolved is not None:
            return resolved[1].prefix_coverage_tokens
        pending = self._blend_pending.get(request_id)
        if pending is None:
            return 0
        key, future, deadline = pending
        if time.monotonic() >= deadline:
            logger.warning("CacheBlend lookup timed out for %s", request_id)
            self._retire_blend_pending(request_id)
            return 0
        if not future.query():
            return None
        try:
            result = future.result()
        except Exception:
            logger.exception("CacheBlend lookup failed for %s", request_id)
            self._blend_pending.pop(request_id)
            return 0
        if result is None:
            # The server has submitted prefetch; poll the same request again.
            self._blend_pending[request_id] = (
                key,
                self._blend_client.cb_unified_lookup(key, self.tp_size),
                deadline,
            )
            return None
        self._blend_pending.pop(request_id)
        self._blend_resolved[request_id] = (key, result)
        return result.prefix_coverage_tokens

    def get_blend_lookup(
        self, request_id: str
    ) -> tuple[IPCCacheServerKey, CBUnifiedLookupResult] | None:
        """Return the finished lookup, including non-prefix ranges."""
        return self._blend_resolved.get(request_id)

    def _retire_blend_pending(self, request_id: str) -> None:
        pending = self._blend_pending.pop(request_id, None)
        if pending is not None:
            _, future, deadline = pending
            if not future.query():
                self._blend_draining[request_id] = (future, deadline)

    def cleanup_lookup_result(self, request_id: str) -> None:
        self._retire_blend_pending(request_id)
        self._blend_resolved.pop(request_id, None)

    def end_session(self, request_id: str) -> None:
        if not self.is_healthy:
            self._blend_pending.pop(request_id, None)
            self._blend_draining.pop(request_id, None)
            self._blend_resolved.pop(request_id, None)
            return
        self._retire_blend_pending(request_id)
        self._blend_resolved.pop(request_id, None)
        draining = self._blend_draining.pop(request_id, None)
        if draining is not None:
            future, deadline = draining
            if not future.wait(timeout=max(0.0, deadline - time.monotonic())):
                logger.warning(
                    "Timed out draining CacheBlend lookup for %s before end_session",
                    request_id,
                )
                self._mark_lookup_timed_out(self._blend_server_url)
                return
        super().end_session(request_id)
