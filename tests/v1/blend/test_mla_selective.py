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
