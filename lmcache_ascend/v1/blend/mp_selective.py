# SPDX-License-Identifier: Apache-2.0
"""Qwen3 selective prefill over MP-scattered KV, independent of legacy LMCache."""

# Standard
from collections.abc import Mapping, Sequence
from typing import Any

# Third Party
import torch

# First Party
from lmcache_ascend.v1.blend.selective_base import (
    BaseSelectivePrefill,
    SelectiveConfig,
    TensorOp,
    identity,
    select_positions,
)

__all__ = [
    "BaseSelectivePrefill",
    "Qwen3SelectivePrefill",
    "SelectiveConfig",
    "TensorOp",
    "build_causal_mask",
    "identity",
    "npu_causal_attention",
    "npu_kv_transfer",
    "select_positions",
    "selective_prefill",
]


def build_causal_mask(positions: torch.Tensor, key_len: int) -> torch.Tensor:
    """Build a (1, 1, Q, K) bool mask blocking keys after each query position."""
    key_positions = torch.arange(key_len, device=positions.device)
    return (key_positions[None, :] > positions[:, None])[None, None]


def npu_causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    positions: torch.Tensor,
    scale: float,
    atten_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run Ascend fused GQA with absolute-position causal masking."""
    # Third Party
    import torch_npu

    blocked = (
        atten_mask
        if atten_mask is not None
        else build_causal_mask(positions, k.shape[0])
    )
    result, _ = torch_npu.npu_fused_infer_attention_score(
        query=q.contiguous().unsqueeze(0),
        key=k.contiguous().unsqueeze(0),
        value=v.contiguous().unsqueeze(0),
        atten_mask=blocked,
        num_heads=q.shape[1],
        num_key_value_heads=k.shape[1],
        scale=scale,
        input_layout="BSND",
        sparse_mode=0,
        softmax_lse_flag=False,
    )
    return result.squeeze(0)


def npu_kv_transfer(
    buffer: torch.Tensor,
    caches: Sequence[torch.Tensor],
    slots: torch.Tensor,
    from_paged: bool,
) -> None:
    """Use the legacy connector's fused NHD paged/contiguous KV transfer."""
    # First Party
    from lmcache_ascend import c_ops

    # SEPARATE_KV=2; both K/V and the token axis are contiguous inside a block.
    c_ops.single_layer_kv_transfer(
        buffer, tuple(caches), slots, from_paged, 2, False, False
    )


class Qwen3SelectivePrefill(BaseSelectivePrefill):
    """Qwen3 GQA selective prefill using a reusable contiguous KV buffer."""

    def get_layer_cache(
        self, layer: Any, caches: Mapping[str, Sequence[torch.Tensor]]
    ) -> Sequence[torch.Tensor]:
        return caches[layer.self_attn.attn.layer_name]

    def run_layers(
        self,
        layers: Sequence[Any],
        layer_caches: Sequence[Sequence[torch.Tensor]],
        hidden: torch.Tensor,
        slots: torch.Tensor,
        hits: torch.Tensor,
        positions: torch.Tensor,
        computed_prefix_tokens: int,
        config: SelectiveConfig,
        reduce_scores: TensorOp,
        broadcast: TensorOp,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        first_k = layer_caches[0][0]
        hit_slots = torch.full_like(slots, -1)
        hit_slots[hits] = slots[hits]
        prefix_slots = torch.full_like(slots, -1)
        prefix_slots[:computed_prefix_tokens] = slots[:computed_prefix_tokens]
        hit_slots[:computed_prefix_tokens] = slots[:computed_prefix_tokens]
        write_slots = slots.clone()
        write_slots[:computed_prefix_tokens] = -1

        kv_buffer = torch.empty(
            (2, slots.shape[0], layers[0].self_attn.kv_size),
            dtype=first_k.dtype,
            device=first_k.device,
        )
        full_k, full_v = kv_buffer.unbind(0)
        key_len = slots.shape[0]
        atten_mask = (
            build_causal_mask(positions, key_len) if config.check_layer > 0 else None
        )
        residual = None
        for index, (layer, (ck, cv)) in enumerate(
            zip(layers, layer_caches, strict=True)
        ):
            attn = layer.self_attn
            if residual is None:
                residual = hidden
                hidden = layer.input_layernorm(hidden)
            else:
                hidden, residual = layer.input_layernorm(hidden, residual)
            qkv, _ = attn.qkv_proj(hidden)
            q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
            q = attn.q_norm(q.reshape(-1, attn.num_heads, attn.head_dim)).reshape(
                q.shape
            )
            k = attn.k_norm(k.reshape(-1, attn.num_kv_heads, attn.head_dim)).reshape(
                k.shape
            )
            q, k = attn.rotary_emb(positions, q, k)
            # Never read gaps from paged memory: they may contain NaNs or another
            # request's data. Mandatory queries fill every skipped slot below.
            if index >= config.check_layer:
                npu_kv_transfer(kv_buffer, (ck, cv), hit_slots, True)
            elif computed_prefix_tokens:
                npu_kv_transfer(kv_buffer, (ck, cv), prefix_slots, True)
            if index == config.check_layer:
                local_selected = select_positions(
                    k,
                    full_k[computed_prefix_tokens:],
                    hits - computed_prefix_tokens,
                    config.ratio,
                    reduce_scores,
                    broadcast,
                )
                positions = local_selected + computed_prefix_tokens
                if positions.numel() == 0:
                    break
                atten_mask = build_causal_mask(positions, key_len)
                write_slots = torch.full_like(slots, -1)
                write_slots[positions] = slots[positions]
                q, k, v, residual = (
                    q[local_selected],
                    k[local_selected],
                    v[local_selected],
                    residual[local_selected],
                )
            if index < config.check_layer:
                full_k[computed_prefix_tokens:].copy_(k)
                full_v[computed_prefix_tokens:].copy_(v)
            else:
                full_k.index_copy_(0, positions, k)
                full_v.index_copy_(0, positions, v)
            npu_kv_transfer(kv_buffer, (ck, cv), write_slots, False)
            attended = npu_causal_attention(
                q.reshape(-1, attn.num_heads, attn.head_dim),
                full_k.reshape(-1, attn.num_kv_heads, attn.head_dim),
                full_v.reshape(-1, attn.num_kv_heads, attn.head_dim),
                positions,
                attn.scaling,
                atten_mask=atten_mask,
            )
            hidden, _ = attn.o_proj(attended.reshape(-1, attn.q_size))
            hidden, residual = layer.post_attention_layernorm(hidden, residual)
            hidden = layer.mlp(hidden)
        return hidden, residual


def selective_prefill(*args: Any, **kwargs: Any) -> torch.Tensor | None:
    """Refresh Qwen3 paged KV and optionally return tail hidden states."""
    return Qwen3SelectivePrefill().run(*args, **kwargs)
