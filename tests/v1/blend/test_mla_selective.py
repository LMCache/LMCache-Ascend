# SPDX-License-Identifier: Apache-2.0
"""Unit tests for pure-PyTorch helpers in mla_selective."""

# Standard
from types import SimpleNamespace as NS

# Third Party
import torch

# First Party
from lmcache_ascend.v1.blend.mla_selective import (
    align_moe_context,
    build_moe_layer_map,
    relocation_rope_cache,
)


def test_relocation_preserves_yarn_amplitude_and_content():
    angles = torch.arange(128)[:, None] * torch.tensor([[0.17, 0.031]])
    cos_sin_cache = torch.cat((angles.cos(), angles.sin()), -1) * 1.1
    x = torch.randn(5, 1, 4)
    old, new = torch.arange(5), torch.arange(7, 12)

    def apply_scaled_rope(z, pos):
        cs = cos_sin_cache[pos]
        cos, sin = cs[:, :2][:, None], cs[:, 2:][:, None]
        a, b = z[..., ::2], z[..., 1::2]
        return torch.stack((a * cos - b * sin, b * cos + a * sin), -1).flatten(-2)

    cached = apply_scaled_rope(x, old)
    table = relocation_rope_cache(cos_sin_cache, x.dtype)

    def complex_rotation(z, cs):
        phase = torch.complex(cs[:, :2], cs[:, 2:])[:, None]
        z = torch.view_as_complex(z.reshape(5, 1, 2, 2).contiguous())
        return z, phase

    z, phase_old = complex_rotation(cached, table[old])
    _, phase_new = complex_rotation(cached, table[new])
    relocated = torch.view_as_real(z * phase_old.conj() * phase_new).flatten(-2)
    torch.testing.assert_close(relocated, apply_scaled_rope(x, new))


def test_native_moe_context_tracks_actual_layer_registration():
    context = NS(
        all_moe_layers=[
            "model.layers.3.mlp.experts",
            "model.layers.4.mlp.experts",
            "model.layers.40.mlp.experts",
        ],
        moe_layer_index=0,
    )
    align_moe_context(context, "model.layers.4.self_attn.attn")
    assert context.moe_layer_index == 1
    align_moe_context(context, "model.layers.40.self_attn.attn")
    assert context.moe_layer_index == 2
    moe_map = build_moe_layer_map(
        context.all_moe_layers,
        ["model.layers.3.", "model.layers.4.", "model.layers.40."],
    )
    align_moe_context(context, "model.layers.3.self_attn.attn", moe_map)
    assert context.moe_layer_index == 0
    align_moe_context(context, "model.layers.40.self_attn.attn", moe_map)
    assert context.moe_layer_index == 2
    context.all_moe_layers = None
    align_moe_context(context, "model.layers.4.self_attn.attn", moe_map)
    assert context.moe_layer_index == 2


def test_mla_selective_ratio_zero_all_hits_stops_at_check_layer(monkeypatch) -> None:
    """ratio=0 with 100% hits and no tail exits before 0-token MLA attention."""
    # Third Party
    import vllm.forward_context as fc

    # First Party
    from lmcache_ascend.v1.blend import mla_selective
    from lmcache_ascend.v1.blend.selective_base import SelectiveConfig

    kv_lora_rank, rope_dim, hidden_dim = 4, 2, 8
    attn_calls: list[int] = []

    def fake_project(attn, hidden, positions, scratch=None):
        n = hidden.shape[0]
        return (
            torch.zeros(n, 2, 4),
            torch.zeros(n, kv_lora_rank),
            torch.zeros(n, rope_dim),
        )

    def fake_expand(attn, latent, rope):
        n = latent.shape[0]
        return torch.zeros(n, 2, 4), torch.zeros(n, 2, 4)

    def fake_attention(attn, q, k, v, mask):
        attn_calls.append(q.shape[0])
        assert q.shape[0] > 0
        return torch.zeros_like(q)

    monkeypatch.setattr(mla_selective, "project_mla", fake_project)
    monkeypatch.setattr(mla_selective, "expand_mla", fake_expand)
    monkeypatch.setattr(mla_selective, "mla_attention", fake_attention)
    monkeypatch.setattr(
        mla_selective,
        "_make_mla_scratch",
        lambda count, lr, rd, dtype, device: (
            torch.empty(0),
            torch.empty(0),
            torch.arange(count, device=device),
        ),
    )
    monkeypatch.setattr(
        fc, "get_forward_context", lambda: NS(all_moe_layers=None, moe_layer_index=0)
    )

    def norm(x, residual=None):
        return (x, residual) if residual is not None else x

    layers = []
    caches = {}
    for idx in range(3):
        layer_name = f"model.layers.{idx}.self_attn.mla_attn"
        caches[layer_name] = (
            torch.zeros(1, 8, 1, kv_lora_rank),
            torch.zeros(1, 8, 1, rope_dim),
        )
        layers.append(
            NS(
                input_layernorm=norm,
                post_attention_layernorm=norm,
                mlp=lambda x: x,
                self_attn=NS(
                    kv_lora_rank=kv_lora_rank,
                    qk_rope_head_dim=rope_dim,
                    num_local_heads=2,
                    qk_head_dim=4,
                    o_proj=lambda x, is_prefill=True: (x, None),
                    mla_attn=NS(mla_attn=NS(layer_name=layer_name)),
                ),
            )
        )
    model = NS(
        model=NS(layers=layers, norm=norm),
        embed_input_ids=lambda ids: torch.zeros(len(ids), hidden_dim),
    )
    out = mla_selective.mla_selective_prefill(
        model,
        caches,
        [1, 2, 3, 4],
        [0],
        [(0, 4)],
        SelectiveConfig(ratio=0.0, check_layer=1),
    )
    assert out is None
    assert attn_calls == [4]
