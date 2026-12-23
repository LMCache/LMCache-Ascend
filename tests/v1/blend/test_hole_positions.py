# SPDX-License-Identifier: Apache-2.0

# Standard
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

# Third Party
from lmcache.v1.memory_management import MemoryFormat
import pytest
import torch

# First Party
from lmcache_ascend.v1.npu_hole_connector import (
    VLLMBufferLayerwiseNPUHoleConnector,
    VLLMBufferLayerwiseNPULegacyHoleConnector,
)


def _connector(cls=VLLMBufferLayerwiseNPUHoleConnector):
    connector = cls.__new__(cls)
    connector.kv_device = torch.device("cpu")
    connector._prepare_transfer_context = Mock(return_value=torch.arange(8))
    connector._allocate_gpu_buffers = Mock(return_value=(Mock(), Mock()))
    connector._buffer_flush_events = {}
    connector._buffer_load_events = {}
    connector._buffer_rope_events = {}
    connector._buffer_scatter_events = {}
    connector._emit_hole_reuse_timer = Mock()
    connector._hole_skip_gap_zeroing_enabled = False
    connector._get_full_slot_mapping = Mock(return_value=(torch.arange(8), 8))
    connector._emit_reuse_timer = Mock()
    connector._hole_fine_grained_sync_enabled = True
    connector._hole_fine_grained_sync_runtime_disabled = False
    connector._reuse_timer_force_sync_enabled = False
    connector._fine_grained_sync_enabled = True
    connector._fine_grained_sync_runtime_disabled = False
    connector._gap_buffer_semantics = "hole"
    connector.buffer_mapping = {}
    connector.rope_stream = Mock()
    connector.cache_positions = True
    connector.fused_rotary_emb = Mock()
    connector.num_layers = 2
    connector.load_stream = Mock()
    return connector


@pytest.mark.parametrize(
    "cls",
    [VLLMBufferLayerwiseNPUHoleConnector, VLLMBufferLayerwiseNPULegacyHoleConnector],
)
@pytest.mark.parametrize("cache_positions", [True, False])
def test_hole_initializes_cached_positions_on_load_stream(cls, cache_positions):
    connector = _connector(cls)
    connector.cache_positions = cache_positions
    connector._hole_skip_gap_zeroing_enabled = True
    calls = []
    arange, zeros = torch.arange, torch.zeros

    def track(fn, name):
        def create(*args, **kwargs):
            tensor = fn(*args, **kwargs)
            calls.append(name)
            return tensor

        return create

    @contextmanager
    def observe_stream(stream):
        assert stream is connector.load_stream
        calls.append("load_enter")
        try:
            yield
        finally:
            calls.append("load_exit")

    module = "lmcache_ascend.v1.npu_hole_connector"
    with (
        patch(f"{module}.trace_flow_enabled", return_value=False),
        patch.object(torch.cuda, "stream", observe_stream),
        patch.object(torch, "arange", track(arange, "new")),
        patch.object(torch, "zeros", track(zeros, "old")),
    ):
        stream = connector.batched_to_gpu([0, 5], [3, 8], prefix_end=8)
        next(stream)
        stream.close()
    if cache_positions:
        assert calls == ["load_enter", "new", "old", "load_exit"]
    else:
        assert not calls
    connector.load_stream.wait_stream.assert_not_called()


@pytest.mark.parametrize(
    "has_gap, skip, fine, disabled, expected",
    [
        (True, False, True, False, True),
        (True, True, True, False, False),
        (False, False, True, False, False),
        (True, False, False, False, False),
        (True, False, True, True, False),
    ],
)
def test_gap_indices_ordered_before_rope(has_gap, skip, fine, disabled, expected):
    connector = _connector()
    connector.cache_positions = False
    connector._hole_skip_gap_zeroing_enabled = skip
    connector._hole_fine_grained_sync_enabled = fine
    connector._hole_fine_grained_sync_runtime_disabled = disabled
    producer = Mock()
    calls = Mock()
    calls.attach_mock(connector.rope_stream.wait_stream, "wait")
    calls.attach_mock(connector._allocate_gpu_buffers, "allocate")
    with (
        patch.object(torch.cuda, "current_stream", return_value=producer),
        patch.object(torch, "where", wraps=torch.where) as where,
        patch(
            "lmcache_ascend.v1.npu_hole_connector.trace_flow_enabled",
            return_value=False,
        ),
    ):
        calls.attach_mock(where, "where")
        send = connector.batched_to_gpu([0, 5], [3 if has_gap else 5, 8], prefix_end=8)
        next(send)
        send.close()
    if expected:
        connector.rope_stream.wait_stream.assert_called_once_with(producer)
        assert [c[0] for c in calls.mock_calls] == [
            "where",
            "wait",
            "where",
            "allocate",
        ]
    else:
        connector.rope_stream.wait_stream.assert_not_called()
    connector.load_stream.wait_stream.assert_not_called()


@pytest.mark.parametrize(
    "cls",
    [VLLMBufferLayerwiseNPUHoleConnector, VLLMBufferLayerwiseNPULegacyHoleConnector],
)
def test_delayed_compute_does_not_erase_loaded_positions(cls):
    """Exercise the real first transfer, observing both positions at RoPE entry."""
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")

    connector = _connector(cls)
    device = torch.device("npu")
    connector.kv_device = device
    connector.load_stream = torch.npu.Stream()
    connector.rope_stream = torch.npu.Stream()
    connector._hole_skip_gap_zeroing_enabled = True
    positions = torch.arange(8, device=device)
    connector._prepare_transfer_context.return_value = positions
    connector._get_full_slot_mapping.return_value = positions, 8
    buffers = [
        SimpleNamespace(tensor=torch.empty(2, 8, 128, device=device)) for _ in range(2)
    ]
    source = SimpleNamespace(
        tensor=torch.ones(2, 3, 128, pin_memory=True),
        metadata=SimpleNamespace(
            fmt=MemoryFormat.KV_2TD, cached_positions=positions[1:4].clone()
        ),
    )
    observed = []

    def capture(old, new, key):
        observed.append((old.clone(), new.clone(), old))
        return key

    connector.fused_rotary_emb = capture
    matrix = torch.ones(4096, 4096, dtype=torch.bfloat16, device=device)
    out = torch.empty_like(matrix)
    torch.mm(matrix, matrix, out=out)
    torch.npu.synchronize()

    def allocate(*args, **kwargs):
        # All shared inputs are ready. Delay only work before position init.
        for _ in range(backlog):
            torch.mm(matrix, matrix, out=out)
        return buffers

    connector._allocate_gpu_buffers = allocate
    with (
        patch.object(torch.cuda, "stream", torch.npu.stream),
        patch.object(torch.cuda, "current_stream", torch.npu.current_stream),
    ):
        for backlog in (0, 1, 2, 4, 8, 16, 64):
            transfer = connector.batched_to_gpu([0, 5], [3, 8], prefix_end=8)
            try:
                next(transfer)
                transfer.send([source, source])
            finally:
                torch.npu.synchronize()
                transfer.close()
            old, new, final_old = observed.pop()
            expected = [1, 2, 3, 0, 0, 1, 2, 3]
            assert old.tolist() == expected, backlog
            assert new.tolist() == list(range(8)), backlog
            assert final_old.tolist() == expected, backlog
