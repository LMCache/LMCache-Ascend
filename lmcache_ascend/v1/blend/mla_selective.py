# SPDX-License-Identifier: Apache-2.0
"""Experimental DeepSeek MLA selective prefill on Ascend NPU."""

# Standard
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import Any

# Third Party
import torch

# First Party
from lmcache_ascend.v1.blend.selective_base import (
    BaseSelectivePrefill,
    SelectiveConfig,
    TensorOp,
    select_positions,
)

_FULL_CAUSAL_MASKS: dict[torch.device, torch.Tensor] = {}


def _get_full_causal_mask(device: torch.device) -> torch.Tensor:
    mask = _FULL_CAUSAL_MASKS.get(device)
    if mask is None:
        mask = torch.ones(2048, 2048, device=device, dtype=torch.bool).triu(1)
        _FULL_CAUSAL_MASKS[device] = mask
    return mask


def _sparse_causal_mask(positions: torch.Tensor, length: int) -> torch.Tensor | None:
    if positions.numel() == length:
        return None
    key_positions = torch.arange(length, device=positions.device)
    return (key_positions[None] > positions[:, None])[None, None]


def mla_attention(attn, q, k, v, mask):
    """Ascend fused MLA attention with sparse absolute-position causal mask."""
    # Third Party
    import torch_npu

    full = q.shape[0] == k.shape[0]
    if full:
        mask = _get_full_causal_mask(q.device)
    nope = attn.qk_nope_head_dim
    output, _ = torch_npu.npu_fused_infer_attention_score(
        q[..., :nope],
        k[..., :nope].contiguous(),
        v.contiguous(),
        query_rope=q[..., nope:],
        key_rope=k[..., nope:].contiguous(),
        num_heads=attn.num_local_heads,
        num_key_value_heads=attn.num_local_heads,
        input_layout="TND",
        atten_mask=mask,
        sparse_mode=3 if full else 0,
        scale=attn.scaling,
        antiquant_mode=0,
        antiquant_scale=None,
        block_table=None,
        block_size=0,
        softmax_lse_flag=False,
        actual_seq_lengths=[q.shape[0]],
        actual_seq_lengths_kv=[k.shape[0]],
    )
    return output


def build_moe_layer_map(
    all_moe_layers: Sequence[str] | None,
    layer_prefixes: Sequence[str],
) -> dict[str, int]:
    """Map each layer name prefix to its index in vLLM's MoE registry in O(L)."""
    if all_moe_layers is None:
        return {}
    prefix_set = set(layer_prefixes)
    mapping: dict[str, int] = {}
    for idx, name in enumerate(all_moe_layers):
        prefix = ""
        for part in name.split(".")[:-1]:
            prefix += part + "."
            if prefix in prefix_set:
                if prefix in mapping:
                    raise ValueError(
                        "MLA reference requires one MoE registration per layer"
                    )
                mapping[prefix] = idx
                break
    return mapping


def align_moe_context(
    context: Any,
    attention_name: str,
    moe_layer_map: Mapping[str, int] | None = None,
) -> None:
    """Select the actual layer in vLLM's ordered MoE custom-op registry."""
    if context.all_moe_layers is None:
        return
    prefix = attention_name.split(".self_attn.", 1)[0] + "."
    if moe_layer_map is not None:
        idx = moe_layer_map.get(prefix)
        if idx is not None:
            context.moe_layer_index = idx
        return
    matches = [
        i for i, name in enumerate(context.all_moe_layers) if name.startswith(prefix)
    ]
    if len(matches) > 1:
        raise ValueError("MLA reference requires one MoE registration per layer")
    if matches:
        context.moe_layer_index = matches[0]


def uses_ascend_mla_rope(rope: Any) -> bool:
    """Ascend DeepSeek stores GPT-J inputs in a NeoX output/cache layout."""
    return type(rope).__name__ == "AscendDeepseekScalingRotaryEmbedding"


def rotate_positions(
    tensor: torch.Tensor,
    positions: torch.Tensor,
    rope: Any,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply Ascend native MLA interleave RoPE."""
    # Third Party
    import torch_npu

    if cos is None:
        cos = rope.cos_cached[positions][:, None, None]
    if sin is None:
        sin = rope.sin_cached[positions][:, None, None]
    return torch_npu.npu_interleave_rope(tensor.unsqueeze(2), cos, sin).squeeze(2)


def relocation_rope_cache(cache: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Remove constant YaRN amplitude from the undo/redo rotation table."""
    cos, sin = cache.float().chunk(2, -1)
    norm = torch.sqrt(cos.square() + sin.square())
    if not bool(torch.isfinite(norm).all()) or float(norm.min()) <= 0:
        raise ValueError("Invalid MLA RoPE table")
    if float(norm.max() / norm.min()) > 1.02:
        raise ValueError("MLA relocation requires position-independent RoPE amplitude")
    return torch.cat((cos / norm, sin / norm), -1).to(dtype).contiguous()


def _make_mla_scratch(
    count: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bs = 128
    blocks = (count + bs - 1) // bs
    ck = torch.empty((blocks, bs, 1, kv_lora_rank), dtype=dtype, device=device)
    cr = torch.empty((blocks, bs, 1, qk_rope_head_dim), dtype=dtype, device=device)
    scratch_slots = torch.arange(count, device=device)
    return ck, cr, scratch_slots


def project_mla(
    attn: Any,
    hidden: torch.Tensor,
    positions: torch.Tensor,
    scratch: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Use native quantized projections; return Q, normalized latent and K-rope."""
    # Third Party
    import torch_npu

    combined = attn.fused_qkv_a_proj(hidden)[0]
    query_low, kv = combined.split(
        [attn.q_lora_rank, attn.kv_lora_rank + attn.qk_rope_head_dim], -1
    )
    query = attn.q_b_proj(attn.q_a_layernorm(query_low))[0].view(
        -1, attn.num_local_heads, attn.qk_head_dim
    )
    count = hidden.shape[0]
    if scratch is None:
        ck, cr, scratch_slots = _make_mla_scratch(
            count,
            attn.kv_lora_rank,
            attn.qk_rope_head_dim,
            hidden.dtype,
            hidden.device,
        )
    else:
        ck, cr, scratch_slots = scratch
    cos = attn.rotary_emb.cos_cached[positions][:, None, None]
    sin = attn.rotary_emb.sin_cached[positions][:, None, None]
    _, _, key_rope, latent = torch_npu.npu_kv_rmsnorm_rope_cache(
        kv.reshape(count, 1, 1, -1),
        attn.kv_a_layernorm.weight,
        cos,
        sin,
        scratch_slots,
        cr,
        ck,
        epsilon=attn.kv_a_layernorm.variance_epsilon,
        cache_mode="PA",
        is_output_kv=True,
    )
    latent = latent.reshape(count, attn.kv_lora_rank)
    key_rope = key_rope.reshape(count, 1, attn.qk_rope_head_dim)
    query_nope, query_rope = query.split(
        [attn.qk_nope_head_dim, attn.qk_rope_head_dim], -1
    )
    query_rope = rotate_positions(
        query_rope, positions, attn.rotary_emb, cos=cos, sin=sin
    )
    return torch.cat((query_nope, query_rope), -1), latent, key_rope[:, 0]


def expand_mla(
    attn: Any, latent: torch.Tensor, key_rope: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand cached latent through the loaded KV up-projection for prefill."""
    expanded = attn.kv_b_proj(latent)[0].view(
        -1, attn.num_local_heads, attn.qk_nope_head_dim + attn.v_head_dim
    )
    key, value = expanded.split([attn.qk_nope_head_dim, attn.v_head_dim], -1)
    key = torch.cat((key, key_rope[:, None].expand(-1, attn.num_local_heads, -1)), -1)
    return key, value


class MLASelectivePrefill(BaseSelectivePrefill):
    """DeepSeek MLA selective prefill writing directly to paged latent/RoPE planes."""

    def __init__(
        self,
        layer_context: Callable[[int, int], AbstractContextManager] = (
            lambda count, index: nullcontext()
        ),
    ) -> None:
        self.layer_context = layer_context

    def get_layer_cache(
        self, layer: Any, caches: Mapping[str, Sequence[torch.Tensor]]
    ) -> Sequence[torch.Tensor]:
        return caches[layer.self_attn.mla_attn.mla_attn.layer_name]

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
        # Third Party
        from vllm.forward_context import get_forward_context

        length = slots.shape[0]
        write_slots = slots[computed_prefix_tokens:]
        mask = _sparse_causal_mask(positions, length)
        layer_prefixes = [
            layer.self_attn.mla_attn.mla_attn.layer_name.split(".self_attn.", 1)[0]
            + "."
            for layer in layers
        ]
        moe_layer_map: dict[str, int] | None = None
        scratch_key: tuple[int, int, int, torch.dtype] | None = None
        scratch: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        residual = None
        for index, (layer, (ck, cr)) in enumerate(
            zip(layers, layer_caches, strict=True)
        ):
            attn = layer.self_attn
            paged_c = ck.view(-1, attn.kv_lora_rank)
            paged_r = cr.view(-1, attn.qk_rope_head_dim)
            if residual is None:
                residual = hidden
                hidden = layer.input_layernorm(hidden)
            else:
                hidden, residual = layer.input_layernorm(hidden, residual)
            key = (
                hidden.shape[0],
                attn.kv_lora_rank,
                attn.qk_rope_head_dim,
                hidden.dtype,
            )
            if key != scratch_key:
                scratch = _make_mla_scratch(
                    hidden.shape[0],
                    attn.kv_lora_rank,
                    attn.qk_rope_head_dim,
                    hidden.dtype,
                    hidden.device,
                )
                scratch_key = key
            with self.layer_context(hidden.shape[0], index):
                q, latent, rope = project_mla(attn, hidden, positions, scratch=scratch)
            if index == config.check_layer:
                # Compare only valid hit rows; never expand uninitialized cache gaps.
                local_hits = hits - computed_prefix_tokens
                fresh = cached = latent
                if hits.numel() and config.ratio > 0:
                    metric_width = attn.num_local_heads * attn.qk_head_dim
                    fresh = latent.new_zeros(
                        (length - computed_prefix_tokens, metric_width)
                    )
                    cached = torch.zeros_like(fresh)
                    fresh_k, _ = expand_mla(attn, latent[local_hits], rope[local_hits])
                    hit_slots = slots[hits]
                    cached_k, _ = expand_mla(
                        attn, paged_c[hit_slots], paged_r[hit_slots]
                    )
                    fresh[local_hits] = fresh_k.flatten(1)
                    cached[local_hits] = cached_k.flatten(1)
                chosen = select_positions(
                    fresh, cached, local_hits, config.ratio, reduce_scores, broadcast
                )
                positions = chosen + computed_prefix_tokens
                if positions.numel() == 0:
                    break
                write_slots = slots[positions]
                mask = _sparse_causal_mask(positions, length)
                q, latent, rope, residual = (
                    q[chosen],
                    latent[chosen],
                    rope[chosen],
                    residual[chosen],
                )
            # Fill every miss before gathering in prompt order for attention.
            paged_c[write_slots] = latent
            paged_r[write_slots] = rope
            k, v = expand_mla(attn, paged_c[slots], paged_r[slots])
            attended = mla_attention(attn, q, k, v, mask)
            with self.layer_context(positions.numel(), index):
                hidden = attn.o_proj(attended.flatten(1), is_prefill=True)[0]
                hidden, residual = layer.post_attention_layernorm(hidden, residual)
                ctx = get_forward_context()
                if moe_layer_map is None and ctx.all_moe_layers is not None:
                    moe_layer_map = build_moe_layer_map(
                        ctx.all_moe_layers, layer_prefixes
                    )
                align_moe_context(ctx, attn.mla_attn.mla_attn.layer_name, moe_layer_map)
                hidden = layer.mlp(hidden)
        return hidden, residual


def mla_selective_prefill(
    *args: Any,
    layer_context: Callable[[int, int], AbstractContextManager] = lambda count, index: (
        nullcontext()
    ),
    **kwargs: Any,
) -> torch.Tensor | None:
    """Refresh MLA KV using expanded-K deviation and optionally return the tail."""
    return MLASelectivePrefill(layer_context).run(*args, **kwargs)
