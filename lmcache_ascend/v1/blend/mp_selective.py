# SPDX-License-Identifier: Apache-2.0
"""Qwen3 selective prefill over MP-scattered KV, independent of legacy LMCache.

Compute all positions through the check layer's QKV projection. Select cached
positions by squared K deviation, retaining every uncached position. Later
layers compute only those queries against the full, causally masked KV.
"""

# Standard
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
import math

# Third Party
import torch

TensorOp = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class SelectiveConfig:
    """One zero-based check layer and fraction of cached tokens to refresh."""

    ratio: float = 0.15
    check_layer: int = 1

    def __post_init__(self) -> None:
        if not math.isfinite(self.ratio) or not 0 <= self.ratio <= 1:
            raise ValueError("selective ratio must be finite and in [0, 1]")
        if not isinstance(self.check_layer, int) or self.check_layer < 1:
            raise ValueError("check_layer must be an integer >= 1")


def identity(tensor: torch.Tensor) -> torch.Tensor:
    """Single-rank reduction/broadcast used by the standalone executor."""
    return tensor


def select_positions(
    fresh_k: torch.Tensor,
    cached_k: torch.Tensor,
    hit_positions: torch.Tensor,
    ratio: float,
    reduce_scores: TensorOp = identity,
    broadcast: TensorOp = identity,
) -> torch.Tensor:
    """Return sorted mandatory misses plus top-deviation cache hits."""
    if hit_positions.numel() == 0:
        return torch.arange(fresh_k.shape[0], device=fresh_k.device)
    keep = torch.ones(fresh_k.shape[0], dtype=torch.bool, device=fresh_k.device)
    keep[hit_positions] = False
    if ratio == 0:
        return torch.where(keep)[0]
    scores = torch.sum(
        (
            fresh_k[hit_positions].to(torch.float32)
            - cached_k[hit_positions].to(torch.float32)
        )
        ** 2,
        dim=[1],
    )
    scores = reduce_scores(scores)
    count = min(hit_positions.numel(), max(1, int(hit_positions.numel() * ratio)))
    chosen = torch.topk(scores, k=count).indices
    chosen = broadcast(chosen)
    keep[hit_positions[chosen]] = True
    return torch.where(keep)[0]


def npu_causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    positions: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Run Ascend fused GQA with absolute-position causal masking."""
    # Third Party
    import torch_npu

    key_positions = torch.arange(k.shape[0], device=q.device)
    blocked = (key_positions[None, :] > positions[:, None])[None, None]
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


@torch.inference_mode()
def selective_prefill(
    model: Any,
    caches: Mapping[str, Sequence[torch.Tensor]],
    token_ids: Sequence[int],
    block_ids: Sequence[int],
    hit_ranges: Sequence[tuple[int, int]],
    config: SelectiveConfig,
    reduce_scores: TensorOp = identity,
    broadcast: TensorOp = identity,
    computed_prefix_tokens: int = 0,
    output_tail_tokens: int = 0,
) -> torch.Tensor | None:
    """Refresh Qwen3 paged KV through len(token_ids), optionally returning tail hidden states."""
    layers = model.model.layers
    length = len(token_ids)
    if not 0 < config.check_layer < len(layers):
        raise ValueError("check_layer must be a nonzero layer inside the model")
    if length == 0:
        raise ValueError("selective prefill requires nonempty input")
    if not 0 <= computed_prefix_tokens < length:
        raise ValueError("computed prefix must be inside the input")
    if not 0 <= output_tail_tokens <= length - computed_prefix_tokens:
        raise ValueError("output tail must follow the computed prefix")
    coverage_end = length - output_tail_tokens
    previous_end = computed_prefix_tokens
    for start, end in hit_ranges:
        if not previous_end <= start < end <= coverage_end:
            raise ValueError(
                "hit ranges must be sorted, disjoint and before the output tail"
            )
        previous_end = end

    layer_caches = [caches[layer.self_attn.attn.layer_name] for layer in layers]
    first_k = layer_caches[0][0]
    device = first_k.device
    block_size = first_k.shape[1]

    positions = torch.arange(length, device=device)
    hits = torch.tensor(
        [p for start, end in hit_ranges for p in range(start, end)],
        device=device,
        dtype=torch.long,
    )
    block_table = torch.tensor(block_ids, device=device, dtype=torch.long)
    slots = block_table[positions // block_size] * block_size + positions % block_size
    hit_slots = torch.full_like(slots, -1)
    hit_slots[hits] = slots[hits]
    prefix_slots = torch.full_like(slots, -1)
    prefix_slots[:computed_prefix_tokens] = slots[:computed_prefix_tokens]
    hit_slots[:computed_prefix_tokens] = slots[:computed_prefix_tokens]
    write_slots = slots.clone()
    write_slots[:computed_prefix_tokens] = -1
    positions = positions[computed_prefix_tokens:]

    kv_buffer = torch.empty(
        (2, length, layers[0].self_attn.kv_size),
        dtype=first_k.dtype,
        device=device,
    )
    full_k, full_v = kv_buffer.unbind(0)
    hidden = model.embed_input_ids(
        torch.tensor(token_ids[computed_prefix_tokens:], device=device)
    )
    residual = None
    for index, (layer, (ck, cv)) in enumerate(zip(layers, layer_caches, strict=True)):
        attn = layer.self_attn
        if residual is None:
            residual = hidden
            hidden = layer.input_layernorm(hidden)
        else:
            hidden, residual = layer.input_layernorm(hidden, residual)
        qkv, _ = attn.qkv_proj(hidden)
        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
        q = attn.q_norm(q.reshape(-1, attn.num_heads, attn.head_dim)).reshape(q.shape)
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
        )
        hidden, _ = attn.o_proj(attended.reshape(-1, attn.q_size))
        hidden, residual = layer.post_attention_layernorm(hidden, residual)
        hidden = layer.mlp(hidden)
    if output_tail_tokens:
        tail_hidden_states, _ = model.model.norm(
            hidden[-output_tail_tokens:], residual[-output_tail_tokens:]
        )
        return tail_hidden_states
    return None
