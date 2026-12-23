# SPDX-License-Identifier: Apache-2.0

# Standard
from contextlib import contextmanager
from unittest.mock import Mock, patch

# Third Party
import pytest
import torch

# First Party
from lmcache_ascend.v1.npu_hole_connector import VLLMBufferLayerwiseNPUHoleConnector


@pytest.mark.parametrize("cache_positions", [True, False])
def test_hole_initializes_cached_positions_on_load_stream(cache_positions):
    connector = VLLMBufferLayerwiseNPUHoleConnector.__new__(
        VLLMBufferLayerwiseNPUHoleConnector
    )
    connector.kv_device = torch.device("cpu")
    connector._prepare_transfer_context = Mock(return_value=torch.arange(8))
    connector._allocate_gpu_buffers = Mock(return_value=(Mock(), Mock()))
    connector._buffer_flush_events = {}
    connector._buffer_load_events = {}
    connector._buffer_rope_events = {}
    connector._buffer_scatter_events = {}
    connector._emit_hole_reuse_timer = Mock()
    connector._hole_skip_gap_zeroing_enabled = False
    connector.cache_positions = cache_positions
    connector.fused_rotary_emb = Mock()
    connector.num_layers = 2
    connector.load_stream = Mock()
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
