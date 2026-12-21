# SPDX-License-Identifier: Apache-2.0
"""CPU numerical checks against independent HuggingFace Qwen3 full prefill."""

# Standard
from types import SimpleNamespace

# Third Party
from transformers import Qwen3Config, Qwen3Model
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
import pytest
import torch
import torch.nn.functional as F

# First Party
from lmcache_ascend.v1.blend import mp_selective
from lmcache_ascend.v1.blend.mp_selective import (
    SelectiveConfig,
    select_positions,
    selective_prefill,
)


def attention(q, k, v, positions, scale, atten_mask=None):
    allowed = torch.arange(k.shape[0])[None, :] <= positions[:, None]
    if atten_mask is not None:
        torch.testing.assert_close(~atten_mask[0, 0], allowed)
    return F.scaled_dot_product_attention(
        q.transpose(0, 1)[None],
        k.transpose(0, 1)[None],
        v.transpose(0, 1)[None],
        attn_mask=allowed,
        scale=scale,
        enable_gqa=True,
    )[0].transpose(0, 1)


def cpu_transfer(buffer, caches, slots, from_paged):
    """CPU reference for the public fused transfer contract."""
    valid = slots >= 0
    for view, cache in zip(buffer, caches, strict=True):
        paged = cache.flatten(0, 1).flatten(1)
        if from_paged:
            view[valid] = paged[slots[valid]]
        else:
            paged[slots[valid]] = view[valid]


@pytest.fixture(autouse=True)
def patch_npu_ops(monkeypatch):
    monkeypatch.setattr(mp_selective, "npu_causal_attention", attention)
    monkeypatch.setattr(mp_selective, "npu_kv_transfer", cpu_transfer)


def norm_adapter(norm):
    def call(x, residual=None):
        if residual is None:
            return norm(x)
        total = x + residual
        return norm(total), total

    return call


def model_adapter(model):
    """Adapt public HF weights to vLLM's fused projection/norm interface."""
    layers = []
    for index, layer in enumerate(model.layers):
        a = layer.self_attn

        def project(x, a=a):
            return torch.cat((a.q_proj(x), a.k_proj(x), a.v_proj(x)), dim=-1), None

        def rope(positions, q, k):
            cos, sin = model.rotary_emb(q[None], positions[None])
            qh = q.reshape(1, -1, 4, 8).transpose(1, 2)
            kh = k.reshape(1, -1, 2, 8).transpose(1, 2)
            qh, kh = apply_rotary_pos_emb(qh, kh, cos, sin)
            return qh.transpose(1, 2).reshape(q.shape), kh.transpose(1, 2).reshape(
                k.shape
            )

        layers.append(
            SimpleNamespace(
                input_layernorm=norm_adapter(layer.input_layernorm),
                post_attention_layernorm=norm_adapter(layer.post_attention_layernorm),
                mlp=layer.mlp,
                self_attn=SimpleNamespace(
                    qkv_proj=project,
                    q_norm=a.q_norm,
                    k_norm=a.k_norm,
                    rotary_emb=rope,
                    q_size=32,
                    kv_size=16,
                    num_heads=4,
                    num_kv_heads=2,
                    head_dim=8,
                    scaling=8**-0.5,
                    o_proj=lambda x, a=a: (a.o_proj(x), None),
                    attn=SimpleNamespace(
                        layer_name=str(index),
                        impl=SimpleNamespace(use_bnsd_kv_cache=False),
                    ),
                ),
            )
        )
    return SimpleNamespace(
        model=SimpleNamespace(layers=layers, norm=norm_adapter(model.norm)),
        embed_input_ids=model.embed_tokens,
        reference=model,
    )


def setup_model():
    torch.manual_seed(354)
    cfg = Qwen3Config(
        vocab_size=100,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        attention_dropout=0.0,
    )
    cfg._attn_implementation = "eager"
    model = Qwen3Model(cfg).eval()
    old = [1, 2, 3, 10, 11, 12, 13, 14]
    new = [4, 5, 6, 10, 11, 12, 13, 14]
    with torch.no_grad():
        old_kv = model(torch.tensor([old]), use_cache=True).past_key_values
        fresh = model(torch.tensor([new]), use_cache=True).past_key_values
    # Non-monotonic physical block IDs catch logical/physical indexing errors.
    table = [2, 0, 3, 1]
    slots = torch.tensor(table).repeat_interleave(2) * 2 + torch.arange(8) % 2
    caches = {}
    for i in range(3):
        pair = [torch.full((5, 2, 2, 8), float("nan")) for _ in range(2)]
        for dst, value in zip(
            pair, (old_kv.layers[i].keys, old_kv.layers[i].values), strict=True
        ):
            dst.view(10, 2, 8)[slots[3:]] = value[0].transpose(0, 1)[3:]
        caches[str(i)] = pair
    return model_adapter(model), caches, new, table, slots, fresh


@pytest.mark.parametrize("hits", [[(3, 8)], []])
def test_ratio_one_matches_hf_full_recompute_and_preserves_other_blocks(hits):
    model, caches, tokens, table, slots, fresh = setup_model()
    result = selective_prefill(
        model,
        caches,
        tokens,
        table,
        hits,
        SelectiveConfig(1.0),
    )
    assert result is None
    for i in range(3):
        for actual, expected in zip(
            caches[str(i)], (fresh.layers[i].keys, fresh.layers[i].values), strict=True
        ):
            torch.testing.assert_close(
                actual.view(10, 2, 8)[slots],
                expected[0].transpose(0, 1),
                atol=1e-6,
                rtol=1e-5,
            )
            assert actual[4].isnan().all()


@pytest.mark.parametrize("ratio", [0.15, 1.0])
def test_merged_tail_matches_dense_reference(ratio):
    model, caches, tokens, table, slots, fresh = setup_model()
    # Seed hits with the dense reference so their reuse has an exact oracle.
    for i in range(3):
        for dst, src in zip(
            caches[str(i)], (fresh.layers[i].keys, fresh.layers[i].values), strict=True
        ):
            dst.view(10, 2, 8)[slots[3:6]] = src[0].transpose(0, 1)[3:6]
    tail_hidden = selective_prefill(
        model,
        caches,
        tokens,
        table,
        [(3, 6)],
        SelectiveConfig(ratio),
        output_tail_tokens=2,
    )
    with torch.no_grad():
        expected = model.reference(torch.tensor([tokens])).last_hidden_state[0, -2:]
    torch.testing.assert_close(tail_hidden, expected, atol=1e-6, rtol=1e-5)
    for i in range(3):
        for dst, src in zip(
            caches[str(i)], (fresh.layers[i].keys, fresh.layers[i].values), strict=True
        ):
            torch.testing.assert_close(
                dst.view(10, 2, 8)[slots[-2:]],
                src[0].transpose(0, 1)[-2:],
                atol=1e-6,
                rtol=1e-5,
            )


def test_sparse_prefill_keeps_misses_and_preserves_unselected_cached_kv():
    model, caches, tokens, table, slots, _ = setup_model()
    before = {name: [x.clone() for x in pair] for name, pair in caches.items()}
    selective_prefill(
        model,
        caches,
        tokens,
        table,
        [(3, 8)],
        SelectiveConfig(0.2),
    )
    # Refresh one of five hits. The other four stay bit-identical in layers 1 and 2.
    for i in [1, 2]:
        for actual, old in zip(caches[str(i)], before[str(i)], strict=True):
            assert torch.isfinite(actual.view(10, 2, 8)[slots]).all()
            unchanged = [
                pos
                for pos in range(3, 8)
                if torch.equal(
                    actual.view(10, 2, 8)[slots[pos]],
                    old.view(10, 2, 8)[slots[pos]],
                )
            ]
            assert len(unchanged) == 4


@pytest.mark.parametrize(
    "ratio,expected_hits",
    [(0, []), (0.15, [5]), (0.5, [5, 8, 10]), (1.0, [1, 3, 4, 5, 7, 8, 10])],
)
def test_selection_chooses_largest_deviations_with_ratio_budget(ratio, expected_hits):
    fresh = torch.zeros(11, 2)
    cached = torch.full_like(fresh, float("nan"))
    hits = torch.tensor([1, 3, 4, 5, 7, 8, 10])
    cached[hits] = torch.tensor(
        [
            [1.0, 0.0],
            [4.0, 0.0],
            [2.0, 0.0],
            [7.0, 0.0],
            [3.0, 0.0],
            [6.0, 0.0],
            [5.0, 0.0],
        ]
    )

    def unexpected_collective(_):
        pytest.fail("0% selection must not call a scoring collective")

    kwargs = (
        {"reduce_scores": unexpected_collective, "broadcast": unexpected_collective}
        if ratio == 0
        else {}
    )
    selected = select_positions(fresh, cached, hits, ratio, **kwargs)
    assert selected.tolist() == sorted([0, 2, 6, 9] + expected_hits)


@pytest.mark.parametrize("ratio,hits", [(1.0, [(3, 8)]), (0.2, [(3, 8)]), (0.2, [])])
def test_ready_prefix_is_read_but_never_computed_or_overwritten(ratio, hits):
    model, caches, tokens, table, slots, fresh = setup_model()
    prefix = 2
    for i in range(3):
        for cache, expected in zip(
            caches[str(i)], (fresh.layers[i].keys, fresh.layers[i].values), strict=True
        ):
            cache.view(10, 2, 8)[slots[:prefix]] = expected[0].transpose(0, 1)[:prefix]
    before = {name: [x.clone() for x in pair] for name, pair in caches.items()}
    selective_prefill(
        model,
        caches,
        tokens,
        table,
        hits,
        SelectiveConfig(ratio),
        computed_prefix_tokens=prefix,
    )
    for i in range(3):
        for cache, old, expected in zip(
            caches[str(i)],
            before[str(i)],
            (fresh.layers[i].keys, fresh.layers[i].values),
            strict=True,
        ):
            torch.testing.assert_close(
                cache.view(10, 2, 8)[slots[:prefix]],
                old.view(10, 2, 8)[slots[:prefix]],
                rtol=0,
                atol=0,
            )
            assert cache[4].isnan().all()
            if ratio == 1.0 or not hits:
                torch.testing.assert_close(
                    cache.view(10, 2, 8)[slots],
                    expected[0].transpose(0, 1),
                    rtol=1e-5,
                    atol=1e-6,
                )


@pytest.mark.parametrize("loaded,success_count", [(False, 0), (True, 1)])
@pytest.mark.parametrize("tail", [0, 2])
def test_tp_load_failure_computes_coverage_before_tail(
    monkeypatch, loaded, success_count, tail
):
    """One failed rank forces even successful ranks to recompute all coverage."""
    # Third Party
    from lmcache.v1.common.custom_types import CBMatchResult, IPCCacheServerKey

    # First Party
    from lmcache_ascend.integration.vllm import mp_selective_blend as module
    from lmcache_ascend.integration.vllm.mp_selective_blend import BlendCoverageTask

    model, caches, tokens, table, slots, fresh = setup_model()
    connector = object.__new__(module.MPSelectiveBlendConnector)
    connector.mla_reference = False
    connector.selective_caches = caches
    connector.selective_config = SelectiveConfig(0.2)
    connector.worker_adapter = SimpleNamespace(worker_id=0)
    group = SimpleNamespace(
        world_size=2,
        all_reduce=lambda value: torch.tensor([success_count, 0]),
        broadcast=lambda value: value,
    )
    monkeypatch.setattr(module, "get_tp_group", lambda: group)
    key = IPCCacheServerKey.from_token_ids("qwen3", 2, None, tokens, request_id="r")
    coverage = len(tokens) - tail
    args = (
        key,
        [CBMatchResult(3, coverage, 3, coverage, b"hit")],
        [table],
        0,
        2,
        coverage,
    )
    task = BlendCoverageTask(*args, tail_tokens=tail)
    context = SimpleNamespace(model_instance=model)
    connector.complete_blend(task, loaded, context)
    assert not hasattr(context, "lmcache_merged_tail_hidden_states")
    for i in range(3):
        for actual, expected in zip(
            caches[str(i)], (fresh.layers[i].keys, fresh.layers[i].values), strict=True
        ):
            torch.testing.assert_close(
                actual.view(10, 2, 8)[slots[:coverage]],
                expected[0].transpose(0, 1)[:coverage],
                atol=1e-6,
                rtol=1e-5,
            )


def test_validate_config_collects_all_violations() -> None:
    """_validate_config aggregates all unsupported flags into one ValueError."""
    # First Party
    from lmcache_ascend.integration.vllm.mp_selective_blend import (
        MPSelectiveBlendConnector,
    )

    def make_cfg(
        *,
        model_type: str = "qwen3",
        enforce_eager: bool = True,
        enable_prefix_caching: bool = False,
        max_num_seqs: int = 1,
        lora_config: object | None = None,
        speculative_config: object | None = None,
        quantization: str | None = None,
        dtype: str = "torch.bfloat16",
        cache_dtype: str = "auto",
        pp: int = 1,
        dp: int = 1,
        ep: bool = False,
        worker_cls: str = "worker",
        extra: dict | None = None,
    ) -> SimpleNamespace:
        extra_cfg = extra or {}
        return SimpleNamespace(
            model_config=SimpleNamespace(
                enforce_eager=enforce_eager,
                hf_config=SimpleNamespace(model_type=model_type),
                quantization=quantization,
                dtype=dtype,
            ),
            cache_config=SimpleNamespace(
                enable_prefix_caching=enable_prefix_caching,
                cache_dtype=cache_dtype,
            ),
            scheduler_config=SimpleNamespace(
                max_num_seqs=max_num_seqs, async_scheduling=False
            ),
            lora_config=lora_config,
            speculative_config=speculative_config,
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=pp,
                data_parallel_size=dp,
                enable_expert_parallel=ep,
                use_sequence_parallel_moe=False,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                worker_cls=worker_cls,
            ),
            kv_transfer_config=SimpleNamespace(
                get_from_extra_config=lambda key, default=None: extra_cfg.get(
                    key, default
                )
            ),
        )

    connector = object.__new__(MPSelectiveBlendConnector)
    connector.mla_reference = False
    connector.merge_tail = False
    connector._validate_config(make_cfg(), None)

    bad_qwen = make_cfg(
        enforce_eager=False,
        enable_prefix_caching=True,
        lora_config=object(),
        quantization="awq",
        cache_dtype="fp8",
    )
    with pytest.raises(ValueError) as exc_info:
        connector._validate_config(bad_qwen, None)
    msg = str(exc_info.value)
    for expected in (
        "graph mode",
        "prefix caching",
        "LoRA",
        "quantization",
        "FP8 KV cache",
    ):
        assert expected in msg

    connector.mla_reference = True
    connector._validate_config(
        make_cfg(
            model_type="deepseek_v3",
            quantization="ascend",
            extra={"lmcache.mp.mla_accuracy_reference": True},
        ),
        None,
    )

    bad_mla = make_cfg(
        model_type="deepseek_v3",
        dtype="torch.float16",
        ep=True,
        cache_dtype="fp8",
    )
    with pytest.raises(ValueError) as mla_exc:
        connector._validate_config(bad_mla, None)
    mla_msg = str(mla_exc.value)
    for expected in ("DeepSeek MLA", "dtype", "SP/EP/CP", "cache_dtype"):
        assert expected in mla_msg
    assert "FP8 KV cache" not in mla_msg


def test_selective_prefill_ratio_zero_all_hits_stops_at_check_layer(
    monkeypatch,
) -> None:
    """ratio=0 with 100% hits and no tail exits instead of running 0-query attention."""
    model, caches, tokens, table, slots, fresh = setup_model()
    for i in range(3):
        for dst, value in zip(
            caches[str(i)], (fresh.layers[i].keys, fresh.layers[i].values), strict=True
        ):
            dst.view(10, 2, 8)[slots] = value[0].transpose(0, 1)
    attn_calls: list[int] = []

    def tracking_attention(q, k, v, positions, scale, atten_mask=None):
        attn_calls.append(q.shape[0])
        assert q.shape[0] > 0
        return attention(q, k, v, positions, scale, atten_mask=atten_mask)

    monkeypatch.setattr(mp_selective, "npu_causal_attention", tracking_attention)
    out = selective_prefill(
        model,
        caches,
        tokens,
        table,
        [(0, len(tokens))],
        SelectiveConfig(ratio=0.0, check_layer=1),
    )
    assert out is None
    assert attn_calls == [len(tokens)]
