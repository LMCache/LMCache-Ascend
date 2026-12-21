# SPDX-License-Identifier: Apache-2.0
"""CPU contract checks for the MP CacheBlend engine client."""

# Standard
from types import SimpleNamespace
import threading

# Third Party
from lmcache.integration.vllm.lmcache_mp_metadata import (
    LMCacheMPConnectorMetadata,
)
from lmcache.v1.common.custom_types import (
    CBMatchResult,
    CBUnifiedLookupResult,
    IPCCacheServerKey,
)
from lmcache.v1.common.token_codec import pack_token_ids
from lmcache.v1.transport.futures import MessagingFuture
import pytest

# First Party
from lmcache_ascend.integration.vllm.mp_blend_client import (
    MPBlendSchedulerAdapter,
)


def _match(start: int, end: int) -> CBMatchResult:
    return CBMatchResult(0, end - start, start, end, b"hit")


@pytest.mark.parametrize("include_unfull_chunk,expected_end", [(False, 12), (True, 13)])
def test_unified_lookup_polls_until_sparse_result(
    include_unfull_chunk: bool, expected_end: int
) -> None:
    class Client:
        def __init__(self) -> None:
            self.calls: list[IPCCacheServerKey] = []

        def cb_unified_lookup(self, key: IPCCacheServerKey, tp_size: int):
            assert tp_size == 1
            self.calls.append(key)
            future = MessagingFuture()
            result = (
                None
                if len(self.calls) == 1
                else CBUnifiedLookupResult(4, [_match(8, 12)])
            )
            future.set_result(result)
            return future

    client = Client()
    adapter = object.__new__(MPBlendSchedulerAdapter)
    adapter.model_name = "qwen3"
    adapter.parallel_strategy = SimpleNamespace(kv_world_size=1, kv_tp_size=1)
    adapter.lmcache_tokens_per_chunk = 4
    adapter._health_events = {"server": threading.Event()}
    adapter._health_events["server"].set()
    adapter._blend_client = client
    adapter._blend_pending = {}
    adapter._blend_resolved = {}
    adapter._blend_timeout = 10
    adapter._ensure_heartbeat_started = lambda: None

    assert adapter.maybe_submit_lookup_request(
        "r", pack_token_ids(range(13)), include_unfull_chunk=include_unfull_chunk
    )
    assert adapter.check_lookup_result("r") is None
    assert adapter.check_lookup_result("r") == 4
    lookup = adapter.get_blend_lookup("r")
    assert lookup is not None
    key, result = lookup
    assert key.end == expected_end
    assert result.non_prefix_segments[0].cur_st == 8
    assert len(client.calls) == 2


@pytest.mark.parametrize("load_result", [True, False, "timeout"])
@pytest.mark.parametrize("sparse", [False, True])
def test_selective_load_completion_orders_tail_or_aborts(
    monkeypatch, load_result, sparse
):
    """A prefix-only hit still needs a wait; unknown writes cannot reach the tail."""
    # Third Party
    from lmcache.integration.vllm.lmcache_mp_metadata import LMCacheMPRequestMetadata
    from lmcache.integration.vllm.vllm_multi_process_adapter import LoadStoreOp
    from lmcache.v1.common.errors import LMCacheTimeoutError

    # First Party
    from lmcache_ascend.integration.vllm import mp_selective_blend as module

    calls = []
    events = SimpleNamespace(
        create_event=lambda device: object(),
        record_event=lambda event, stream: None,
        export_event=lambda event, device: b"before",
        import_event=lambda handle, device: calls.append("import") or object(),
        wait_event=lambda event, stream: calls.append("wait"),
    )
    future = MessagingFuture()
    if load_result == "timeout":
        future.set_exception(LMCacheTimeoutError("unknown remote outcome"))
    else:
        future.set_result((b"done", load_result))
    client = SimpleNamespace(
        retrieve=lambda *args: future, cb_retrieve_pre_computed=lambda *args: future
    )
    connector = object.__new__(module.MPSelectiveBlendConnector)
    connector.worker_adapter = SimpleNamespace(
        req_client=client, worker_id=0, instance_id=1
    )
    connector._delay_free_req_ids = set()
    connector._blend_rpc_timeout = 1
    connector._blend_rope_registered = True
    connector._blend_scatter_succeeded = set()
    connector.complete_blend = (
        lambda task, loaded, context, *, aborted=False: calls.append(
            ("abort" if aborted else "complete", loaded)
        )
    )
    monkeypatch.setattr(
        module,
        "torch_dev",
        SimpleNamespace(
            current_device=lambda: 0, current_stream=lambda device: object()
        ),
    )
    monkeypatch.setattr(module, "get_event_ipc_backend", lambda device: events)
    # No device tensor, stream or context is created by this test.
    monkeypatch.setattr(module.torch, "device", lambda *args: "cpu")
    key = IPCCacheServerKey.from_token_ids("qwen3", 1, None, range(9), request_id="r")
    meta = LMCacheMPConnectorMetadata()
    meta.blend_scatter_tasks = [
        module.BlendCoverageTask(
            key,
            [_match(4, 8)] if sparse else [],
            [[1, 2, 3]],
            0,
            0 if sparse else 8,
            8,
        )
    ]
    meta.requests = [
        LMCacheMPRequestMetadata(
            request_id="r",
            direction="RETRIEVE",
            op=LoadStoreOp(
                token_bytes=key.token_bytes, block_ids=[[1, 2]], start=0, end=8
            ),
        )
    ]
    if sparse:
        meta.requests = []
    connector.bind_connector_metadata(meta)
    if load_result == "timeout":
        with pytest.raises(LMCacheTimeoutError):
            connector.start_load_kv(SimpleNamespace())
        assert calls == [("abort", False)]
    else:
        connector.start_load_kv(SimpleNamespace())
        assert calls == ["import", "wait", ("complete", load_result)]


def test_selective_worker_reports_delayed_free_after_store_only_step() -> None:
    # First Party
    from lmcache_ascend.integration.vllm.mp_selective_blend import (
        MPSelectiveBlendConnector,
    )

    connector = object.__new__(MPSelectiveBlendConnector)
    connector._can_store = True
    connector.lazy_offload = False
    connector._delay_free_req_ids = set()
    connector.worker_adapter = SimpleNamespace(get_finished=lambda ids: (ids, set()))
    metadata = LMCacheMPConnectorMetadata()
    metadata.delay_free_req_ids = {"saved"}
    connector.bind_connector_metadata(metadata)
    connector.start_load_kv(SimpleNamespace())

    finished, _ = connector.get_finished({"saved", "already_freed"})
    assert finished == {"saved"}
    finished, _ = connector.get_finished({"saved"})
    assert not finished


def test_preempted_request_skips_blend_and_base_retrieve_fallback(
    monkeypatch,
) -> None:
    """PREEMPTED skips blend coverage; empty blend tasks delegate to base RETRIEVE."""
    # Third Party
    from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector
    from lmcache.integration.vllm.lmcache_mp_metadata import LMCacheMPRequestMetadata
    from lmcache.integration.vllm.vllm_multi_process_adapter import LoadStoreOp
    from vllm.v1.request import RequestStatus

    # First Party
    from lmcache_ascend.integration.vllm.mp_selective_blend import (
        MPSelectiveBlendConnector,
    )

    connector = object.__new__(MPSelectiveBlendConnector)
    connector._coverage_plans = {}
    connector.scheduler_adapter = SimpleNamespace(get_blend_lookup=lambda req_id: None)
    request = SimpleNamespace(
        request_id="preempted-req",
        status=RequestStatus.PREEMPTED,
        num_tokens=16,
    )
    assert connector._skip_request_load(request)

    def fake_base_matched(self, req, num_computed_tokens):
        assert self._skip_request_load(req)
        return 0, False

    monkeypatch.setattr(
        LMCacheMPConnector, "get_num_new_matched_tokens", fake_base_matched
    )
    assert connector.get_num_new_matched_tokens(request, 0) == (0, False)
    assert "preempted-req" not in connector._coverage_plans

    # When no blend_scatter_tasks are attached, start_load_kv must delegate to
    # super().start_load_kv so ordinary RETRIEVE requests are never dropped.
    submitted = []
    connector._delay_free_req_ids = set()
    connector.worker_adapter = SimpleNamespace(
        create_recorded_event=lambda: b"evt",
        batched_submit_retrieve_requests=lambda req_ids, ops, event, **kw: (
            submitted.append((req_ids, ops, event))
        ),
    )
    key = IPCCacheServerKey.from_token_ids(
        "qwen3", 1, None, range(16), request_id="base-retrieve-req"
    )
    metadata = LMCacheMPConnectorMetadata()
    metadata.requests = [
        LMCacheMPRequestMetadata(
            request_id="base-retrieve-req",
            direction="RETRIEVE",
            op=LoadStoreOp(
                token_bytes=key.token_bytes, block_ids=[[1, 2]], start=0, end=8
            ),
        )
    ]
    connector.bind_connector_metadata(metadata)
    connector.start_load_kv(SimpleNamespace())

    assert len(submitted) == 1
    assert submitted[0][0] == ["base-retrieve-req"]


def test_end_session_drains_in_flight_unified_lookup() -> None:
    """END_SESSION must wait for an in-flight cb_unified_lookup to finish."""
    # Standard
    import time

    events: list[str] = []
    future: MessagingFuture = MessagingFuture()
    adapter = object.__new__(MPBlendSchedulerAdapter)
    adapter._health_events = {"server": threading.Event()}
    adapter._health_events["server"].set()
    adapter._server_urls = ["server"]
    adapter._blend_server_url = "server"
    adapter._lookups = {}
    adapter._blend_pending = {
        "r": (
            IPCCacheServerKey.from_token_ids(
                "qwen3", 1, None, range(4), request_id="r"
            ),
            future,
            time.monotonic() + 5.0,
        )
    }
    adapter._blend_draining = {}
    adapter._blend_resolved = {}
    adapter.req_clients = {
        "server": SimpleNamespace(
            end_session=lambda rid: events.append(f"end_session:{rid}")
        )
    }

    # Simulate request_finished order: cleanup_lookup_result runs before end_session.
    adapter.cleanup_lookup_result("r")
    assert "r" not in adapter._blend_pending
    assert "r" in adapter._blend_draining

    def complete_later() -> None:
        time.sleep(0.05)
        events.append("lookup_done")
        future.set_result(CBUnifiedLookupResult(4, []))

    t = threading.Thread(target=complete_later)
    t.start()
    adapter.end_session("r")
    t.join()

    assert events == ["lookup_done", "end_session:r"]
    assert not adapter._blend_pending
    assert not adapter._blend_draining
    assert not adapter._blend_resolved


def test_end_session_timeout_draining_marks_server_timed_out() -> None:
    """Mark the server timed out and skip END_SESSION when lookup draining times out."""
    # Standard
    import time

    timed_out_urls: list[str] = []
    ended: list[str] = []
    future: MessagingFuture = MessagingFuture()
    adapter = object.__new__(MPBlendSchedulerAdapter)
    adapter._health_events = {"server": threading.Event()}
    adapter._health_events["server"].set()
    adapter._server_urls = ["server"]
    adapter._blend_server_url = "server"
    adapter._lookups = {}
    adapter._blend_pending = {
        "r": (
            IPCCacheServerKey.from_token_ids(
                "qwen3", 1, None, range(4), request_id="r"
            ),
            future,
            time.monotonic() - 1.0,
        )
    }
    adapter._blend_draining = {}
    adapter._blend_resolved = {}
    adapter._mark_lookup_timed_out = lambda url: timed_out_urls.append(url)
    adapter.req_clients = {
        "server": SimpleNamespace(end_session=lambda rid: ended.append(rid))
    }

    adapter.cleanup_lookup_result("r")
    adapter.end_session("r")

    assert timed_out_urls == ["server"]
    assert ended == []
    assert not adapter._blend_draining


def test_tp_peer_does_not_hang_when_one_rank_load_raises(monkeypatch) -> None:
    """A per-rank wait_on_stream exception must still enter TP all_reduce."""
    # Third Party
    from lmcache.integration.vllm.lmcache_mp_metadata import LMCacheMPRequestMetadata
    from lmcache.integration.vllm.vllm_multi_process_adapter import LoadStoreOp
    from lmcache.v1.common.errors import LMCacheTimeoutError
    import torch

    # First Party
    from lmcache_ascend.integration.vllm import mp_selective_blend as blend_mod

    barrier = threading.Barrier(2, timeout=5.0)
    shared_tensors: list[torch.Tensor] = []
    lock = threading.Lock()
    recompute_calls: list[int] = []

    class FakeTPGroup:
        world_size = 2

        def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
            with lock:
                shared_tensors.append(tensor.clone())
            barrier.wait()
            total = shared_tensors[0] + shared_tensors[1]
            return total.clone()

        def broadcast(self, tensor: torch.Tensor) -> torch.Tensor:
            return tensor

    events = SimpleNamespace(
        create_event=lambda device: object(),
        record_event=lambda event, stream: None,
        export_event=lambda event, device: b"before",
        import_event=lambda handle, device: object(),
        wait_event=lambda event, stream: None,
    )
    monkeypatch.setattr(
        blend_mod,
        "torch_dev",
        SimpleNamespace(
            current_device=lambda: 0, current_stream=lambda device: object()
        ),
    )
    monkeypatch.setattr(blend_mod, "get_event_ipc_backend", lambda device: events)
    monkeypatch.setattr(blend_mod.torch, "device", lambda *args: "cpu")
    monkeypatch.setattr(blend_mod, "get_tp_group", lambda: FakeTPGroup())
    monkeypatch.setattr(
        blend_mod,
        "selective_prefill",
        lambda *args, **kwargs: recompute_calls.append(1),
    )

    def make_connector(rank: int, should_timeout: bool):
        future = MessagingFuture()
        if should_timeout:
            future.set_exception(LMCacheTimeoutError("rank0 timeout"))
        else:
            future.set_result((b"done", True))
        connector = object.__new__(blend_mod.MPSelectiveBlendConnector)
        connector.worker_adapter = SimpleNamespace(
            req_client=SimpleNamespace(retrieve=lambda *args: future),
            worker_id=rank,
            instance_id=rank + 1,
        )
        connector._delay_free_req_ids = set()
        connector._blend_rpc_timeout = 1
        connector._blend_rope_registered = True
        connector._blend_scatter_succeeded = set()
        connector.mla_reference = False
        connector.selective_caches = {"layer0": [torch.zeros(1)]}
        key = IPCCacheServerKey.from_token_ids(
            "qwen3", 2, None, range(9), request_id="r"
        )
        meta = LMCacheMPConnectorMetadata()
        meta.blend_scatter_tasks = [
            blend_mod.BlendCoverageTask(key, [], [[1, 2, 3]], 0, 8, 8)
        ]
        meta.requests = [
            LMCacheMPRequestMetadata(
                request_id="r",
                direction="RETRIEVE",
                op=LoadStoreOp(
                    token_bytes=key.token_bytes, block_ids=[[1, 2]], start=0, end=8
                ),
            )
        ]
        connector.bind_connector_metadata(meta)
        return connector

    outcomes: dict[int, Exception | None] = {}

    def run_rank(rank: int, should_timeout: bool) -> None:
        conn = make_connector(rank, should_timeout)
        try:
            conn.start_load_kv(SimpleNamespace(model_instance=object()))
            outcomes[rank] = None
        except Exception as exc:
            outcomes[rank] = exc

    t0 = threading.Thread(target=run_rank, args=(0, True))
    t1 = threading.Thread(target=run_rank, args=(1, False))
    t0.start()
    t1.start()
    t0.join(timeout=5.0)
    t1.join(timeout=5.0)

    assert not t0.is_alive() and not t1.is_alive()
    assert isinstance(outcomes[0], LMCacheTimeoutError)
    assert isinstance(outcomes[1], RuntimeError)
    assert "TP peer aborted" in str(outcomes[1])
    assert recompute_calls == []


def test_update_state_after_alloc_clamps_or_degrades_on_reduced_tokens(
    monkeypatch,
) -> None:
    """Reduced num_external_tokens must clamp or drop coverage instead of raising."""
    # Third Party
    from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector

    # First Party
    from lmcache_ascend.integration.vllm.mp_selective_blend import (
        BlendCoverageTask,
        MPSelectiveBlendConnector,
    )

    base_calls: list[tuple[str, int]] = []
    monkeypatch.setattr(
        LMCacheMPConnector,
        "update_state_after_alloc",
        lambda self, req, blocks, n: base_calls.append((req.request_id, n)),
    )

    connector = object.__new__(MPSelectiveBlendConnector)
    blocks = SimpleNamespace(get_block_ids=lambda: [[10, 11, 12]])
    key = IPCCacheServerKey.from_token_ids("qwen3", 1, None, range(24), request_id="r1")
    # Case 1: reduced from 16 external tokens to 10 (allowed_end = 4 + 10 = 14)
    connector._coverage_plans = {
        "r1": BlendCoverageTask(
            key,
            [_match(8, 12), _match(12, 16)],
            [],
            computed_prefix_tokens=4,
            prefix_hit_tokens=8,
            coverage_end=20,
        )
    }
    connector.update_state_after_alloc(SimpleNamespace(request_id="r1"), blocks, 10)
    clamped = connector._coverage_plans["r1"]
    assert clamped.coverage_end == 14
    assert clamped.prefix_hit_tokens == 8
    assert [(m.cur_st, m.cur_ed) for m in clamped.matches] == [(8, 12)]
    assert clamped.block_ids == [[10, 11, 12]]

    # Case 2: reduced to 0 external tokens -> drop blend plan and degrade to recompute
    key2 = IPCCacheServerKey.from_token_ids(
        "qwen3", 1, None, range(24), request_id="r2"
    )
    connector._coverage_plans["r2"] = BlendCoverageTask(
        key2,
        [_match(8, 12)],
        [],
        computed_prefix_tokens=4,
        prefix_hit_tokens=8,
        coverage_end=16,
    )
    connector.update_state_after_alloc(SimpleNamespace(request_id="r2"), blocks, 0)
    assert "r2" not in connector._coverage_plans

    # Case 3: reduced below prefix_hit_tokens -> cancel base prefix RETRIEVE and
    # keep clamped coverage_end so complete_blend recomputes [4, 8) locally.
    key3 = IPCCacheServerKey.from_token_ids(
        "qwen3", 1, None, range(24), request_id="r3"
    )
    connector._coverage_plans["r3"] = BlendCoverageTask(
        key3,
        [_match(12, 16)],
        [],
        computed_prefix_tokens=4,
        prefix_hit_tokens=12,
        coverage_end=20,
    )
    connector.update_state_after_alloc(SimpleNamespace(request_id="r3"), blocks, 4)
    clamped3 = connector._coverage_plans["r3"]
    assert clamped3.coverage_end == 8
    assert clamped3.prefix_hit_tokens == 4
    assert clamped3.matches == []
    assert clamped3.block_ids == [[10, 11, 12]]
    assert base_calls == [("r1", 10), ("r2", 0), ("r3", 0)]
