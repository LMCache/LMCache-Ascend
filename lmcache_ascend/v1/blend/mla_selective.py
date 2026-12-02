# SPDX-License-Identifier: Apache-2.0
"""Experimental DeepSeek MLA selective prefill on Ascend NPU."""

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import torch

from lmcache_ascend.v1.blend.mp_selective import (
    SelectiveConfig,
    TensorOp,
    identity,
    select_positions,
)


def mla_attention(attn, q, k, v, positions):
    """Ascend fused MLA attention with sparse absolute-position causal mask."""
    import torch_npu

    full = q.shape[0] == k.shape[0]
    if full:
        mask = torch.ones(2048, 2048, device=q.device, dtype=torch.bool).triu(1)
    else:
        mask = (
            torch.arange(k.shape[0], device=q.device)[None] > positions[:, None]
        )[None, None]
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
        softmax_lse_flag=True,
        actual_seq_lengths=[q.shape[0]],
        actual_seq_lengths_kv=[k.shape[0]],
    )
    return output


def align_moe_context(context: Any, attention_name: str) -> None:
    """Select the actual layer in vLLM's ordered MoE custom-op registry."""
    if context.all_moe_layers is None:
        return
    prefix = attention_name.split(".self_attn.", 1)[0] + "."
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
    tensor: torch.Tensor, positions: torch.Tensor, rope: Any
) -> torch.Tensor:
    """Apply Ascend native MLA interleave RoPE."""
    import torch_npu

    cos = rope.cos_cached[positions][:, None, None]
    sin = rope.sin_cached[positions][:, None, None]
    return torch_npu.npu_interleave_rope(
        tensor.unsqueeze(2), cos, sin
    ).squeeze(2)


def relocation_rope_cache(cache: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Remove constant YaRN amplitude from the undo/redo rotation table."""
    cos, sin = cache.float().chunk(2, -1)
    norm = torch.sqrt(cos.square() + sin.square())
    if not bool(torch.isfinite(norm).all()) or float(norm.min()) <= 0:
        raise ValueError("Invalid MLA RoPE table")
    if float(norm.max() / norm.min()) > 1.02:
        raise ValueError("MLA relocation requires position-independent RoPE amplitude")
    return torch.cat((cos / norm, sin / norm), -1).to(dtype).contiguous()


def project_mla(
    attn: Any, hidden: torch.Tensor, positions: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Use native quantized projections; return Q, normalized latent and K-rope."""
    import torch_npu

    combined = attn.fused_qkv_a_proj(hidden)[0]
    query_low, kv = combined.split(
        [attn.q_lora_rank, attn.kv_lora_rank + attn.qk_rope_head_dim], -1
    )
    query = attn.q_b_proj(attn.q_a_layernorm(query_low))[0].view(
        -1, attn.num_local_heads, attn.qk_head_dim
    )
    count, bs = hidden.shape[0], 128
    blocks = (count + bs - 1) // bs
    ck = hidden.new_empty((blocks, bs, 1, attn.kv_lora_rank))
    cr = hidden.new_empty((blocks, bs, 1, attn.qk_rope_head_dim))
    _, _, key_rope, latent = torch_npu.npu_kv_rmsnorm_rope_cache(
        kv.reshape(count, 1, 1, -1),
        attn.kv_a_layernorm.weight,
        attn.rotary_emb.cos_cached[positions][:, None, None],
        attn.rotary_emb.sin_cached[positions][:, None, None],
        torch.arange(count, device=hidden.device),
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
    query_rope = rotate_positions(query_rope, positions, attn.rotary_emb)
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


@torch.inference_mode()
def mla_selective_prefill(
    model: Any,
    caches: Mapping[str, Sequence[torch.Tensor]],
    token_ids: Sequence[int],
    block_ids: Sequence[int],
    hit_ranges: Sequence[tuple[int, int]],
    config: SelectiveConfig,
    reduce_scores: TensorOp = identity,
    broadcast: TensorOp = identity,
    computed_prefix_tokens: int = 0,
    layer_context: Callable[[int, int], AbstractContextManager] = lambda count, index: (
        nullcontext()
    ),
    output_tail_tokens: int = 0,
) -> torch.Tensor | None:
    """Refresh paged MLA KV using expanded-K deviation, optionally returning tail hidden states."""
    layers = list(model.model.layers)
    length = len(token_ids)
    if not 0 < config.check_layer < len(layers):
        raise ValueError("check_layer must lie inside the model")
    if not 0 <= computed_prefix_tokens < length:
        raise ValueError("computed prefix must lie inside the request")
    if not 0 <= output_tail_tokens <= length - computed_prefix_tokens:
        raise ValueError("output tail must follow the computed prefix")
    tail_start = length - output_tail_tokens
    previous_end = computed_prefix_tokens
    for start, end in hit_ranges:
        if not previous_end <= start < end <= tail_start:
            raise ValueError("hit ranges must be sorted, disjoint and after prefix")
        previous_end = end

    first = caches[layers[0].self_attn.mla_attn.mla_attn.layer_name][0]
    device = first.device
    block_size = first.shape[1]
    positions = torch.arange(length, device=device)
    block_table = torch.tensor(block_ids, device=device, dtype=torch.long)
    slots = block_table[positions // block_size] * block_size + positions % block_size
    hits = torch.tensor(
        [p for start, end in hit_ranges for p in range(start, end)],
        device=device,
        dtype=torch.long,
    )
    positions = positions[computed_prefix_tokens:]
    write_slots = slots[computed_prefix_tokens:]
    hidden = model.embed_input_ids(
        torch.tensor(token_ids[computed_prefix_tokens:], device=device)
    )
    residual = None
    for index, layer in enumerate(layers):
        attn = layer.self_attn
        ck, cr = caches[attn.mla_attn.mla_attn.layer_name]
        paged_c, paged_r = (
            ck.view(-1, attn.kv_lora_rank),
            cr.view(-1, attn.qk_rope_head_dim),
        )
        if residual is None:
            residual = hidden
            hidden = layer.input_layernorm(hidden)
        else:
            hidden, residual = layer.input_layernorm(hidden, residual)
        with layer_context(hidden.shape[0], index):
            q, latent, rope = project_mla(attn, hidden, positions)
        if index == config.check_layer:
            # Compare only valid hit rows; never expand uninitialized cache gaps.
            local_hits = hits - computed_prefix_tokens
            fresh = cached = latent
            if hits.numel() and config.ratio > 0:
                metric_width = attn.num_local_heads * attn.qk_head_dim
                fresh = latent.new_zeros((length - computed_prefix_tokens, metric_width))
                cached = torch.zeros_like(fresh)
                fresh_k, _ = expand_mla(attn, latent[local_hits], rope[local_hits])
                hit_slots = slots[hits]
                cached_k, _ = expand_mla(attn, paged_c[hit_slots], paged_r[hit_slots])
                fresh[local_hits] = fresh_k.flatten(1)
                cached[local_hits] = cached_k.flatten(1)
            chosen = select_positions(
                fresh, cached, local_hits, config.ratio, reduce_scores, broadcast
            )
            positions = chosen + computed_prefix_tokens
            write_slots = slots[positions]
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
        attended = mla_attention(attn, q, k, v, positions)
        with layer_context(positions.numel(), index):
            hidden = attn.o_proj(attended.flatten(1), is_prefill=True)[0]
            hidden, residual = layer.post_attention_layernorm(hidden, residual)
            from vllm.forward_context import get_forward_context

            align_moe_context(
                get_forward_context(), attn.mla_attn.mla_attn.layer_name
            )
            hidden = layer.mlp(hidden)
    if output_tail_tokens:
        tail = hidden[-output_tail_tokens:]
        tail_residual = residual[-output_tail_tokens:]
        tail_hidden_states, _ = model.model.norm(tail, tail_residual)
        return tail_hidden_states
    return None
