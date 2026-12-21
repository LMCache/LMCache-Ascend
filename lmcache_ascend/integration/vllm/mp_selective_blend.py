# SPDX-License-Identifier: Apache-2.0
"""Qwen3 and experimental DeepSeek MLA selective blending before tail forward."""

# Standard
from dataclasses import dataclass, replace
from typing import Any
import json

# Third Party
from lmcache import torch_dev
from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector
from lmcache.integration.vllm.lmcache_mp_metadata import (
    BlendScatterTask,
    LMCacheMPConnectorMetadata,
)
from lmcache.integration.vllm.vllm_multi_process_adapter import ExtraConfigDefault
from lmcache.utils import init_logger
from lmcache.v1.common.token_codec import unpack_token_ids
from lmcache.v1.platform import resolve_kv_wrapper_factory
from lmcache.v1.platform.base.event_ipc import get_event_ipc_backend
from vllm.distributed import get_tp_group
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.forward_context import get_forward_context
from vllm.v1.request import RequestStatus
import torch

# First Party
from lmcache_ascend.integration.vllm.mp_blend_client import MPBlendSchedulerAdapter
from lmcache_ascend.v1.blend.mp_selective import SelectiveConfig, selective_prefill

logger = init_logger(__name__)

_MERGED_WORKERS = {
    "lmcache_ascend.integration.vllm.merged_blend_worker.MergedBlendWorker",
}


@dataclass
class BlendCoverageTask(BlendScatterTask):
    """Allocated coverage, separate from actual prefix/non-prefix cache hits.

    computed_prefix_tokens was ready before this schedule. prefix_hit_tokens
    becomes ready only after prefix retrieval succeeds. coverage_end includes
    holes the selective executor must compute before the tail can run.
    tail_tokens is non-zero when a terminal suffix is merged into the same
    selective prefill step.
    """

    computed_prefix_tokens: int
    prefix_hit_tokens: int
    coverage_end: int
    tail_tokens: int = 0


class MPSelectiveBlendConnector(LMCacheMPConnector):
    """Complete loaded coverage with model-specific selective computation.

    Uses the standard vLLM scheduler and forward context. External coverage is
    promised before allocation, then fulfilled synchronously in start_load_kv,
    including known-load-failure recomputation. Unknown transport outcomes abort
    the forward. DeepSeek native Ascend quantization is opt-in for accuracy
    reference runs, and DeepSeek/Qwen3 can merge the terminal suffix into
    selective prefill.
    """

    def __init__(
        self, vllm_config: Any, role: KVConnectorRole, kv_cache_config: Any = None
    ) -> None:
        cfg = vllm_config
        self.selective_vllm_config = cfg
        self.mla_reference = cfg.model_config.hf_config.model_type == "deepseek_v3"
        get_config = cfg.kv_transfer_config.get_from_extra_config
        self.merge_tail = get_config(
            "lmcache.mp.blend_merge_tail",
            get_config("lmcache.mp.blend_merge_mla_tail", False),
        )
        self.selective_config = SelectiveConfig(
            ratio=float(get_config("lmcache.mp.blend_recompute_ratio", 0.15)),
            check_layer=get_config("lmcache.mp.blend_check_layer", 1),
        )
        self._validate_config(cfg, kv_cache_config)
        self.selective_caches: dict[str, Any] = {}
        super().__init__(vllm_config, role, kv_cache_config)
        if self.lazy_offload:
            raise ValueError(
                self._reject_unsupported("lazy offload", "requires eager offload")
            )
        self._blend_rpc_timeout = get_config(
            "lmcache.mp.mq_timeout", ExtraConfigDefault.mq_timeout.default
        )
        if role == KVConnectorRole.SCHEDULER:
            self._coverage_plans: dict[str, BlendCoverageTask] = {}
        else:
            self._blend_rope_registered = False
            # Keep strong references to exported RoPE memory and its IPC wrapper
            # until cb_unregister_rope() releases the MP server's handles.
            self._blend_rope_wrapper = None
            self.mla_relocation_table: torch.Tensor | None = None
            self._blend_scatter_succeeded: set[str] = set()

    @staticmethod
    def _reject_unsupported(feature: str, reason: str) -> str:
        return f"{feature}: {reason}"

    def _validate_config(self, cfg: Any, kv_cache_config: Any) -> None:
        """Validate runtime boundaries for experimental MP selective blending.

        Selective prefill invokes model layers directly in Python eager mode
        on a single synchronous TP sequence with unquantized ACL_FORMAT_ND KV,
        graph capture, APC, async scheduling, LoRA, speculative decoding,
        PP/DP, and multi-group KV layouts are rejected upfront rather than
        silently corrupting KV.
        """
        parallel = cfg.parallel_config
        model_type = cfg.model_config.hf_config.model_type
        checks = [
            (
                cfg.scheduler_config.async_scheduling,
                "async scheduling",
                "requires async_scheduling=False",
            ),
            (
                not cfg.model_config.enforce_eager,
                "graph mode",
                "requires enforce_eager=True",
            ),
            (
                cfg.cache_config.enable_prefix_caching,
                "prefix caching",
                "must be disabled",
            ),
            (cfg.scheduler_config.max_num_seqs != 1, "max_num_seqs", "requires 1"),
            (cfg.lora_config is not None, "LoRA", "not supported"),
            (
                cfg.speculative_config is not None,
                "speculative decoding",
                "not supported",
            ),
            (
                parallel.pipeline_parallel_size != 1
                or parallel.data_parallel_size != 1,
                "PP/DP",
                "requires pipeline_parallel_size=1 and data_parallel_size=1",
            ),
            (
                kv_cache_config is not None
                and len(kv_cache_config.kv_cache_groups) != 1,
                "KV cache groups",
                "requires 1 group",
            ),
            (
                self.merge_tail and parallel.worker_cls not in _MERGED_WORKERS,
                "tail merge",
                "requires MergedBlendWorker",
            ),
        ]
        violations = [
            self._reject_unsupported(feature, reason)
            for failed, feature, reason in checks
            if failed
        ]

        if self.mla_reference:
            violations.extend(self.validate_mla_config(cfg))
        elif model_type != "qwen3":
            violations.append(
                self._reject_unsupported("model_type", "requires qwen3 or deepseek_v3")
            )
        else:
            if cfg.model_config.quantization is not None:
                violations.append(
                    self._reject_unsupported(
                        "quantization", "Qwen3 requires unquantized weights"
                    )
                )
            if str(cfg.cache_config.cache_dtype).startswith("fp8"):
                violations.append(
                    self._reject_unsupported(
                        "FP8 KV cache", "requires unquantized KV cache"
                    )
                )

        if violations:
            raise ValueError(
                "Unsupported MP selective blending configuration:\n- "
                + "\n- ".join(violations)
            )

    @classmethod
    def validate_mla_config(cls, cfg: Any) -> list[str]:
        """Return unsupported-config violations for experimental DeepSeek MLA."""
        extra = cfg.kv_transfer_config.get_from_extra_config
        parallel = cfg.parallel_config
        checks = [
            (
                not extra("lmcache.mp.mla_accuracy_reference", False),
                "DeepSeek MLA",
                "requires explicit lmcache.mp.mla_accuracy_reference=true",
            ),
            (
                cfg.model_config.quantization not in (None, "ascend"),
                "quantization",
                "MLA only supports unquantized or native Ascend quantization",
            ),
            (
                str(cfg.model_config.dtype) != "torch.bfloat16",
                "dtype",
                "MLA requires BF16 activations",
            ),
            (
                parallel.enable_expert_parallel
                or parallel.use_sequence_parallel_moe
                or parallel.prefill_context_parallel_size != 1
                or parallel.decode_context_parallel_size != 1,
                "SP/EP/CP",
                "MLA requires TP-only execution",
            ),
            (
                cfg.cache_config.cache_dtype not in ("auto", "bfloat16"),
                "cache_dtype",
                "MLA requires unquantized BF16 KV cache",
            ),
        ]
        return [
            cls._reject_unsupported(feature, reason)
            for failed, feature, reason in checks
            if failed
        ]

    def create_lmcache_mp_scheduler_adapter(
        self, **adapter_kwargs: Any
    ) -> MPBlendSchedulerAdapter:
        return MPBlendSchedulerAdapter(**adapter_kwargs)

    def get_num_new_matched_tokens(
        self, request: Any, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        """Report coverage beyond the ready prefix, reserving the final token.

        Ordinary lookup accounting continues to describe real prefix hits.
        Repeated calls before allocation replace the pending load spec; they
        neither advance the request nor publish a scatter task.
        """
        self._coverage_plans.pop(request.request_id, None)
        count, asynchronous = super().get_num_new_matched_tokens(
            request, num_computed_tokens
        )
        if count is None:
            return count, asynchronous
        lookup = self.scheduler_adapter.get_blend_lookup(request.request_id)
        if lookup is None:
            return count, asynchronous
        key, result = lookup
        prefix = result.prefix_coverage_tokens
        end = max(num_computed_tokens, min(prefix, request.num_tokens - 1))
        matches = []
        for match in sorted(result.non_prefix_segments, key=lambda m: m.cur_st):
            if match.cur_st >= end and match.cur_ed <= request.num_tokens - 1:
                matches.append(match)
                end = match.cur_ed
        if end <= num_computed_tokens:
            return 0, False
        self._coverage_plans[request.request_id] = BlendCoverageTask(
            key, matches, [], num_computed_tokens, prefix, end
        )
        logger.info(
            "MP_BLEND_EVENT %s",
            json.dumps(
                {
                    "event": "lookup",
                    "request_id": request.request_id,
                    "prefix_coverage_tokens": prefix,
                    "planned_segments": [[m.cur_st, m.cur_ed] for m in matches],
                    "ready_prefix_tokens": num_computed_tokens,
                    "coverage_end": end,
                }
            ),
        )
        return end - num_computed_tokens, False

    def update_state_after_alloc(
        self, request: Any, blocks: Any, num_external_tokens: int
    ) -> None:
        """Bind the load spec to allocated blocks, clamping if vLLM reduced tokens."""
        base_external_tokens = num_external_tokens
        task = self._coverage_plans.get(request.request_id)
        if task is not None:
            expected = task.coverage_end - task.computed_prefix_tokens
            if num_external_tokens != expected:
                logger.warning(
                    "Clamping blend coverage for %s from %d to %d external tokens",
                    request.request_id,
                    expected,
                    num_external_tokens,
                )
                if num_external_tokens <= 0 or num_external_tokens > expected:
                    self._coverage_plans.pop(request.request_id, None)
                    task = None
                    base_external_tokens = 0
                else:
                    allowed_end = task.computed_prefix_tokens + num_external_tokens
                    task.coverage_end = allowed_end
                    if allowed_end < task.prefix_hit_tokens:
                        # Base prefix RETRIEVE cannot be shortened below the
                        # server prefix hit; cancel it and recompute locally.
                        task.prefix_hit_tokens = task.computed_prefix_tokens
                        base_external_tokens = 0
                    task.matches = [m for m in task.matches if m.cur_ed <= allowed_end]
            if task is not None:
                task.block_ids = [list(ids) for ids in blocks.get_block_ids()]
        # The base tracker controls actual prefix RETRIEVE ranges, lookup
        # locks and STORE watermarks.
        super().update_state_after_alloc(request, blocks, base_external_tokens)

    def build_connector_meta(self, scheduler_output: Any) -> LMCacheMPConnectorMetadata:
        """Attach allocated specs to tail forwards without changing the schedule."""
        metadata = super().build_connector_meta(scheduler_output)
        merge_eligible = (
            self.merge_tail and len(scheduler_output.num_scheduled_tokens) == 1
        )
        for request_id in scheduler_output.num_scheduled_tokens:
            task = self._coverage_plans.pop(request_id, None)
            if task is None:
                continue
            if merge_eligible and task.matches:
                tail = scheduler_output.num_scheduled_tokens.get(request_id, 0)
                if tail > 0 and task.coverage_end + tail == len(
                    unpack_token_ids(task.key.token_bytes)
                ):
                    task = replace(task, tail_tokens=tail)
            metadata.blend_scatter_tasks.append(task)
        return metadata

    def start_load_kv(self, forward_context: Any, **kwargs: Any) -> None:
        """Wait for actual loads and finish coverage before ordinary forward.

        Prefix loads use device futures directly, so synchronous failures do
        not enter the ordinary adapter's asynchronous invalid-block recovery.
        A false result is passed to complete_blend for TP-wide recomputation;
        transport exceptions propagate because late writes cannot be ruled out.
        """
        metadata = self._get_connector_metadata()
        if not isinstance(metadata, LMCacheMPConnectorMetadata):
            raise TypeError("expected MP connector metadata")
        if not metadata.blend_scatter_tasks:
            super().start_load_kv(forward_context, **kwargs)
            return
        self._delay_free_req_ids.update(metadata.delay_free_req_ids)
        device = torch.device("npu", torch_dev.current_device())
        stream = torch_dev.current_stream(device)
        events = get_event_ipc_backend(device)
        retrieves = {
            entry.request_id: entry
            for entry in metadata.requests
            if entry.direction == "RETRIEVE"
        }
        for task in metadata.blend_scatter_tasks:
            if not isinstance(task, BlendCoverageTask):
                raise TypeError("selective connector requires a coverage task")
            req_id = task.key.request_id
            prefix_ok = True
            load_exc: Exception | None = None
            try:
                if task.prefix_hit_tokens > task.computed_prefix_tokens:
                    entry = retrieves[req_id]
                    op = entry.op
                    before = events.create_event(device)
                    events.record_event(before, stream)
                    key = replace(
                        task.key,
                        worker_id=self.worker_adapter.worker_id,
                        start=op.start,
                        end=op.end,
                    )
                    prefix_ok = (
                        self.worker_adapter.req_client.retrieve(
                            key,
                            self.worker_adapter.instance_id,
                            [op.flat_block_ids],
                            events.export_event(before, device),
                            max(
                                op.skip_first_n_tokens,
                                task.computed_prefix_tokens - op.start,
                            ),
                        )
                        .to_device_future(device=device, event_backend=events)
                        .wait_on_stream(stream, timeout=self._blend_rpc_timeout)
                    )
                self._scatter_blend_tasks([task])
            except Exception as exc:
                load_exc = exc
            scatter_ok = not task.matches or req_id in self._blend_scatter_succeeded
            try:
                if load_exc is not None:
                    self.complete_blend(task, False, forward_context, aborted=True)
                else:
                    self.complete_blend(task, prefix_ok and scatter_ok, forward_context)
            finally:
                self._blend_scatter_succeeded.discard(req_id)
            if load_exc is not None:
                raise load_exc

    def run_mla_reference(
        self, model: Any, *args: Any, **kwargs: Any
    ) -> torch.Tensor | None:
        """Supply a native eager context sized to each selective layer call."""
        # Standard
        from contextlib import contextmanager

        # Third Party
        from vllm_ascend.ascend_forward_context import set_ascend_forward_context

        # First Party
        from lmcache_ascend.v1.blend.mla_selective import mla_selective_prefill

        @contextmanager
        def layer_context(count: int, index: int):
            with set_ascend_forward_context(
                None,
                self.selective_vllm_config,
                num_tokens=count,
                num_actual_tokens=count,
                model_instance=model,
                skip_compiled=True,
            ):
                get_forward_context().layer_idx = index
                yield

        return mla_selective_prefill(
            model, *args, layer_context=layer_context, **kwargs
        )

    def _register_blend_rope(self) -> None:
        """Register the model's RoPE cache (or MLA rotation window) with the server."""
        model = get_forward_context().model_instance
        if self.mla_reference:
            attn = model.model.layers[0].self_attn
            rope = attn.rotary_emb
            # First Party
            from lmcache_ascend.v1.blend.mla_selective import (
                relocation_rope_cache,
                uses_ascend_mla_rope,
            )

            dtype = next(iter(self.selective_caches.values()))[0].dtype
            # Retained on self so GC does not free the relocated NPU tensor
            # while the MP server holds an IPC handle to it.
            table = relocation_rope_cache(rope.cos_sin_cache, dtype)
            self.mla_relocation_table = table
            wrapper = resolve_kv_wrapper_factory(table.device.type)(table)
            self.worker_adapter.req_client.cb_register_rope(
                self.worker_adapter.instance_id,
                [wrapper],
                attn.qk_rope_head_dim,
                uses_ascend_mla_rope(rope) or bool(rope.is_neox_style),
                [0],
                [[attn.kv_lora_rank, attn.qk_rope_head_dim]],
                [attn.qk_rope_head_dim],
            ).result(timeout=self._blend_rpc_timeout)
        else:
            rope = next(
                (
                    module
                    for module in model.modules()
                    if hasattr(module, "cos_sin_cache")
                    and hasattr(module, "is_neox_style")
                ),
                None,
            )
            if rope is None:
                raise RuntimeError("RoPE cache is unavailable for CacheBlend")
            cache = rope.cos_sin_cache
            wrapper = resolve_kv_wrapper_factory(cache.device.type)(cache)
            self.worker_adapter.req_client.cb_register_rope(
                self.worker_adapter.instance_id,
                [wrapper],
                int(rope.head_size),
                bool(rope.is_neox_style),
                [],
                [],
                [],
            ).result(timeout=self._blend_rpc_timeout)
        # Retained on self to keep the IPC wrapper alive until unregister.
        self._blend_rope_wrapper = wrapper
        self._blend_rope_registered = True

    def register_kv_caches(self, kv_caches: dict[str, Any]) -> None:
        """Capture worker-local paged KV, rejecting packed Ascend formats."""
        # Third Party
        import torch_npu

        for pair in kv_caches.values():
            for tensor in pair:
                if self.mla_reference and not tensor.is_contiguous():
                    raise ValueError(
                        "MLA token scatter requires contiguous cache planes"
                    )
                if torch_npu.get_npu_format(tensor) not in (0, 2):
                    raise ValueError(
                        "MP selective blending requires NPU KV format 0 or 2"
                    )
        super().register_kv_caches(kv_caches)
        self.selective_caches = kv_caches

    def complete_blend(
        self,
        task: BlendCoverageTask,
        loaded: bool,
        forward_context: Any,
        *,
        aborted: bool = False,
    ) -> None:
        """Agree on load success, then compute every outstanding position.

        A confirmed failure on any TP rank discards all hits for this step.
        A transport/timeout exception on any rank participates in the collective
        with aborted=True so peers do not hang, and all ranks abort without
        recomputing over potentially racing late writes.
        """
        group = get_tp_group()
        first_cache = next(iter(self.selective_caches.values()))[0]
        state = torch.tensor(
            [int(loaded and not aborted), int(aborted)],
            device=first_cache.device,
            dtype=torch.int32,
        )
        reduced = group.all_reduce(state)
        success_count, abort_count = reduced.tolist()
        if abort_count > 0:
            if aborted:
                return
            raise RuntimeError("TP peer aborted CacheBlend load")
        all_loaded = success_count == group.world_size
        ready = task.computed_prefix_tokens
        if all_loaded:
            ready = max(ready, min(task.prefix_hit_tokens, task.coverage_end))
        stats = {"computed_end": task.coverage_end, "retained_prefix_tokens": ready}
        if ready < task.coverage_end:
            executor = (
                self.run_mla_reference if self.mla_reference else selective_prefill
            )
            tail = task.tail_tokens if all_loaded else 0
            tail_hidden = executor(
                forward_context.model_instance,
                self.selective_caches,
                unpack_token_ids(task.key.token_bytes)[: task.coverage_end + tail],
                task.block_ids[0],
                [(m.cur_st, m.cur_ed) for m in task.matches] if all_loaded else [],
                self.selective_config,
                reduce_scores=group.all_reduce,
                broadcast=group.broadcast,
                computed_prefix_tokens=ready,
                **({"output_tail_tokens": tail} if tail else {}),
            )
            if tail and tail_hidden is not None:
                forward_context.lmcache_merged_tail_hidden_states = tail_hidden
                stats["merged_tail_tokens"] = tail
        logger.info(
            "MP_BLEND_EVENT %s",
            json.dumps(
                {
                    "event": "selective_prefill_complete",
                    "request_id": task.key.request_id,
                    "worker_id": self.worker_adapter.worker_id,
                    "load_success_count": success_count,
                    "full_recompute_fallback": not all_loaded,
                    **stats,
                }
            ),
        )

    def request_finished(
        self, request: Any, block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        """Discard unconsumed coverage and let the base connector end the session."""
        self._coverage_plans.pop(request.request_id, None)
        return super().request_finished(request, block_ids)

    def unregister_kv_caches(self) -> None:
        """Release RoPE IPC handle and captured views with the base connector."""
        if self._blend_rope_registered:
            self.worker_adapter.req_client.cb_unregister_rope(
                self.worker_adapter.instance_id
            ).result(timeout=self._blend_rpc_timeout)
            self._blend_rope_registered = False
            self._blend_rope_wrapper = None
            self.mla_relocation_table = None
        super().unregister_kv_caches()
        self.selective_caches = {}

    def restore_kv_caches(self) -> None:
        """Reject sleep/wake until refreshed paged views are supported."""
        raise NotImplementedError("MP selective blending does not support sleep/wake")

    def _skip_request_load(self, request: Any) -> bool:
        # A preemption can recycle the same physical blocks. The server's
        # applied-range set cannot distinguish that from an intact scatter.
        return request.status == RequestStatus.PREEMPTED or super()._skip_request_load(
            request
        )

    def _scatter_blend_tasks(self, tasks: list[BlendScatterTask]) -> None:
        tasks = [task for task in tasks if task.matches]
        if not tasks:
            return
        if not self._blend_rope_registered:
            self._register_blend_rope()
        device = torch.device("npu", torch_dev.current_device())
        stream = torch_dev.current_stream(device)
        events = get_event_ipc_backend(device)
        for task in tasks:
            before = events.create_event(device)
            events.record_event(before, stream)
            key = replace(task.key, worker_id=self.worker_adapter.worker_id)
            future = self.worker_adapter.req_client.cb_retrieve_pre_computed(
                key,
                task.matches,
                task.block_ids,
                self.worker_adapter.instance_id,
                events.export_event(before, device),
            )
            # A transport failure has an unknown scatter outcome: abort the
            # forward instead of racing a late scatter with local recompute.
            done_handle, scatter_ran = future.result(timeout=self._blend_rpc_timeout)
            logger.info(
                "MP_BLEND_EVENT %s",
                json.dumps(
                    {
                        "event": "scatter_worker",
                        "request_id": key.request_id,
                        "worker_id": self.worker_adapter.worker_id,
                        "scatter_ran": scatter_ran,
                        "matches": len(task.matches),
                        "block_table_lengths": [len(ids) for ids in task.block_ids],
                    }
                ),
            )
            # False may also carry an event draining a failed partial scatter.
            # Recompute must wait for it just as a successful consumer does.
            if done_handle:
                events.wait_event(events.import_event(done_handle, device), stream)
            if scatter_ran:
                self._blend_scatter_succeeded.add(key.request_id)
