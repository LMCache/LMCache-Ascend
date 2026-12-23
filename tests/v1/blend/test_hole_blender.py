# SPDX-License-Identifier: Apache-2.0

# Standard
from types import SimpleNamespace
from unittest.mock import Mock, patch

# Third Party
import pytest
import torch

# First Party
from lmcache_ascend.v1.blend.hole_blender import LMCBlenderHole
from lmcache_ascend.v1.npu_hole_connector import (
    OVERWRITE_HOLE_LAYER,
    VLLMBufferLayerwiseNPUHoleConnector,
    _slice_source_tokens,
)


class _CacheKey:
    def split_layers(self, num_layers):
        return [self] * num_layers


def test_sparse_retrieve_keeps_full_key_when_vllm_prefix_splits_hit_range():
    key = _CacheKey()
    segment_helper = Mock()
    segment_helper.make_cache_key.return_value = key

    memory_obj = Mock()
    task = Mock()
    task.result.return_value = [memory_obj]
    storage_manager = Mock()
    storage_manager.layerwise_batched_get.return_value = iter([task])
    cache_engine = SimpleNamespace(num_layers=1, storage_manager=storage_manager)

    connector_call = {}

    def batched_to_gpu(starts, ends, **kwargs):
        connector_call.update(starts=starts, ends=ends, kwargs=kwargs)
        yield
        yield
        yield

    blender = LMCBlenderHole.__new__(LMCBlenderHole)
    blender.cache_engine = cache_engine
    blender.gpu_connector = SimpleNamespace(batched_to_gpu=batched_to_gpu)
    blender.segment_helper = segment_helper
    blender.num_layers = 1
    blender.emit_timer = Mock()

    tokens = torch.arange(600)
    load_spec = SimpleNamespace(
        hit_ranges=[(0, 500)],
        covered_tokens=500,
        location="LocalCPUBackend",
    )

    outputs = list(blender._sparse_retrieve_layer(tokens, load_spec, prefix_start=128))

    segment_helper.make_cache_key.assert_called_once_with(tokens, (0, 500), None)
    assert connector_call["starts"] == [128]
    assert connector_call["ends"] == [500]
    assert connector_call["kwargs"]["source_offsets"] == [128]
    assert connector_call["kwargs"]["prefix_end"] == 500
    expected_mask = torch.zeros(600, dtype=torch.bool)
    expected_mask[:500] = True
    assert torch.equal(outputs[-1], expected_mask)


def test_slice_source_tokens_selects_suffix_from_full_cached_segment():
    cached_segment = torch.arange(500)

    source = _slice_source_tokens(cached_segment, source_offset=128, num_tokens=372)

    assert torch.equal(source, torch.arange(128, 500))


def _build_dense_blender(extra_config, checks):
    model = Mock()
    model.model.layers = [Mock() for _ in range(6)]
    config = SimpleNamespace(
        extra_config=extra_config,
        blend_check_layers=checks,
        blend_recompute_ratios=[0.2],
        blend_thresholds=None,
    )
    path = "lmcache_ascend.v1.blend.hole_blender"
    with (
        patch(f"{path}.infer_hole_model_from_vllm") as infer,
        patch(f"{path}.HoleSegmentHelper"),
    ):
        infer.return_value.vllm_model = model
        blender = LMCBlenderHole(Mock(), Mock(), model, config)
    blender.emit_timer = Mock()
    blender.test_hole = False
    return blender


@pytest.mark.parametrize(
    "config, layer, checks, skip, full",
    [
        (None, 1, [3], 0, False),
        ({}, 1, [3], 0, False),
        ({"hole_full_kv_writeback": False}, 1, [3], 0, False),
        ({"hole_full_kv_writeback": True}, 0, [3], 0, False),
        ({"hole_full_kv_writeback": True}, 1, [3], 0, True),
        ({"hole_full_kv_writeback": True}, 2, [3], 0, True),
        ({"hole_full_kv_writeback": True}, 1, [3], 1, False),
        ({"hole_full_kv_writeback": True}, 1, [3, 4], 0, False),
        ({"hole_full_kv_writeback": True}, 1, [], 0, False),
    ],
)
def test_dense_pre_check_write(config, layer, checks, skip, full):
    blender = _build_dense_blender(config, checks)
    blender._active_num_falses = skip
    gap = torch.tensor([1, 3])
    blender.gpu_connector.get_gap_positions.return_value = gap
    k = torch.arange((5 + skip) * 4).view(-1, 4).float()
    v = k + 100
    old_k = torch.full_like(k[skip:], -1)
    old_v = torch.full_like(v[skip:], -1)
    blender.gpu_connector.get_kv.return_value = (old_k, old_v)
    q = torch.ones_like(k)
    result = blender.process_qkv(
        q,
        k,
        v,
        q,
        layer,
        None,
        None,
        qk_post_processing=lambda q, k, *args: (q, k + 1),
    )
    assert torch.equal(result[1], k + 1)
    assert torch.equal(result[2], v)
    assert blender.metadata.imp_indices is None
    for buf, fresh in [(old_k, k + 1), (old_v, v)]:
        expected = torch.full_like(buf, -1)
        rows = torch.arange(5) if full else gap
        expected[rows] = fresh[skip:][rows]
        assert torch.equal(buf, expected)


@pytest.mark.parametrize("value", [None, 0, 1, "false", "true", [1, 2]])
def test_reject_non_boolean_full_kv_writeback(value):
    with pytest.raises(ValueError, match="hole_full_kv_writeback"):
        _build_dense_blender({"hole_full_kv_writeback": value}, [3])


@pytest.mark.parametrize("enabled", [False, True])
def test_dense_write_preserves_check_and_masks_later_layers(enabled):
    blender = _build_dense_blender({"hole_full_kv_writeback": enabled}, [3])
    blender._active_num_falses = 0
    blender._adaptive_topk_enabled = False
    blender.gpu_connector.get_gap_positions.return_value = torch.tensor([1, 3])
    blender.gpu_connector.get_hit_positions.return_value = torch.tensor([0, 2, 4, 5, 6])
    q = torch.ones((7, 4))
    k = q.clone()
    k[4] *= 10
    v = k + 1
    selected = torch.tensor([1, 3, 4])
    for layer in [3, 4]:
        old_k = torch.zeros_like(k)
        old_v = torch.zeros_like(v)
        blender.gpu_connector.get_kv.return_value = (old_k, old_v)
        rows = slice(None) if layer == 3 else selected
        out = blender.process_qkv(
            q[rows],
            k[rows],
            v[rows],
            q[rows],
            layer,
            None,
            Mock(),
            qk_post_processing=lambda q, k, *args: (q, k),
        )
        assert torch.equal(blender.metadata.imp_indices, selected)
        for buf, fresh in zip(out[1:3], (k, v), strict=True):
            expected = torch.zeros_like(fresh)
            expected[selected] = fresh[selected]
            assert torch.equal(buf, expected)


def test_full_writeback_preserves_gap_validation_on_buffer_mismatch():
    blender = _build_dense_blender({"hole_full_kv_writeback": True}, [3])
    blender._active_num_falses = 0
    blender.gpu_connector.get_gap_positions.return_value = torch.tensor([1])
    k = torch.ones((5, 4))
    old_k = torch.zeros_like(k)
    old_v = torch.zeros((4, 4))
    blender.gpu_connector.get_kv.return_value = (old_k, old_v)
    with pytest.raises(ValueError, match="Hole buffer shape mismatch"):
        blender.process_qkv(
            k,
            k,
            k,
            k,
            1,
            None,
            None,
            qk_post_processing=lambda q, k, *args: (q, k),
        )
    assert not old_k.any()
    assert not old_v.any()


@pytest.mark.parametrize(
    "enabled, checks, prefix, masked, compatible, omitted",
    [
        (True, [3], 0, 0, True, {1, 2}),
        (True, [5], 0, 0, True, {1, 2, 3, 4}),
        (True, [1], 0, 0, True, set()),
        (False, [3], 0, 0, True, set()),
        (True, [3, 4], 0, 0, True, set()),
        (True, [3], 1, 0, True, set()),
        (True, [3], 0, 1, True, set()),
        (True, [3], 0, 0, False, set()),
    ],
)
def test_hole_omit_loads_and_release_refs(
    enabled, checks, prefix, masked, compatible, omitted
):
    blender = _build_dense_blender({"hole_full_kv_writeback": enabled}, checks)
    blender._active_num_falses = masked
    blender.cache_engine.num_layers = blender.num_layers
    blender.segment_helper.make_cache_key.return_value = _CacheKey()
    objects = [Mock() for _ in range(blender.num_layers)]
    tasks = [Mock() for _ in objects]
    for task, obj in zip(tasks, objects, strict=True):
        task.result.return_value = [obj]
    storage = blender.cache_engine.storage_manager
    storage.layerwise_batched_get.return_value = iter(tasks)
    sent = []

    def consumer():
        for _ in objects:
            sent.append((yield))
        yield
        yield

    if compatible:
        blender.gpu_connector = Mock(spec=VLLMBufferLayerwiseNPUHoleConnector)
    connector = blender.gpu_connector
    connector.batched_to_gpu.return_value = consumer()
    connector.get_gap_positions.return_value = torch.tensor([1])
    spec = SimpleNamespace(
        hit_ranges=[(0, 8)], covered_tokens=8, location="LocalCPUBackend"
    )
    stream = blender._sparse_retrieve_layer(torch.arange(8), spec, prefix_start=prefix)
    next(stream)
    next(stream)
    q = torch.ones((8, 4))
    connector.get_kv.return_value = (q[masked:].clone(), q[masked:].clone())
    blender.process_qkv(
        q, q, q, q, 0, None, None, qk_post_processing=lambda q, k, *args: (q, k)
    )
    list(stream)
    assert len(sent) == len(objects)
    for i, obj in enumerate(objects):
        if i in omitted:
            assert sent[i] is OVERWRITE_HOLE_LAYER
        else:
            assert sent[i] == [obj]
        obj.ref_count_down.assert_called_once_with()


def test_omitted_hole_load_requires_complete_overwrite():
    blender = _build_dense_blender({"hole_full_kv_writeback": True}, [3])
    blender._omit_load_until = 3
    q = torch.ones((5, 4))
    blender.gpu_connector.get_kv.return_value = (q.clone(), q[:-1].clone())
    with pytest.raises(RuntimeError, match="Missing full K/V writeback"):
        blender.process_qkv(
            q, q, q, q, 1, None, None, qk_post_processing=lambda q, k, *args: (q, k)
        )
