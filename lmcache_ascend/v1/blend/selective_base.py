# SPDX-License-Identifier: Apache-2.0
"""Shared base class and token selection for selective prefill."""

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


class BaseSelectivePrefill:
    """Validate inputs, index slots, embed tokens and normalize the tail."""

    def get_layer_cache(
        self, layer: Any, caches: Mapping[str, Sequence[torch.Tensor]]
    ) -> Sequence[torch.Tensor]:
        raise NotImplementedError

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
        raise NotImplementedError

    @torch.inference_mode()
    def run(
        self,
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
        layers = list(model.model.layers)
        length = len(token_ids)
        if config.check_layer >= len(layers):
            raise ValueError("check_layer must lie inside the model")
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

        layer_caches = [self.get_layer_cache(layer, caches) for layer in layers]
        first_cache = layer_caches[0][0]
        device = first_cache.device
        block_size = first_cache.shape[1]

        positions = torch.arange(length, device=device)
        hits = torch.tensor(
            [p for start, end in hit_ranges for p in range(start, end)],
            device=device,
            dtype=torch.long,
        )
        block_table = torch.tensor(block_ids, device=device, dtype=torch.long)
        slots = (
            block_table[positions // block_size] * block_size + positions % block_size
        )
        positions = positions[computed_prefix_tokens:]
        hidden = model.embed_input_ids(
            torch.tensor(token_ids[computed_prefix_tokens:], device=device)
        )

        hidden, residual = self.run_layers(
            layers,
            layer_caches,
            hidden,
            slots,
            hits,
            positions,
            computed_prefix_tokens,
            config,
            reduce_scores,
            broadcast,
        )
        if output_tail_tokens:
            tail_hidden_states, _ = model.model.norm(
                hidden[-output_tail_tokens:], residual[-output_tail_tokens:]
            )
            return tail_hidden_states
        return None
