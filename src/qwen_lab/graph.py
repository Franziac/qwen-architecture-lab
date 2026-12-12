"""The editable computation graph. Indices refer to the current layer order."""
from dataclasses import dataclass
import math

import torch
from torch import nn

LINEAR = "linear_attention"
FULL = "full_attention"


@dataclass(frozen=True)
class Skip:
    source: int
    target: int
    scale: float = 0.1

    def validate(self, depth: int) -> None:
        if not 0 <= self.source < self.target < depth:
            raise ValueError("Skip requires 0 <= source < target < depth.")
        if not math.isfinite(self.scale):
            raise ValueError("Skip scale must be finite.")


def layer_order(depth: int, drop: tuple[int, ...] = (),
                order: tuple[int, ...] | None = None) -> tuple[int, ...]:
    """Select unique original layer indices in their new execution order."""
    if order is not None and drop:
        raise ValueError("Use --drop or --order, not both.")
    indices = drop if order is None else order
    if len(set(indices)) != len(indices) or any(i < 0 or i >= depth for i in indices):
        raise ValueError(f"Layer indices must be unique and in [0, {depth - 1}].")
    selected = tuple(i for i in range(depth) if i not in drop) if order is None else order
    if not selected:
        raise ValueError("At least one decoder layer is required.")
    return selected


def rewire_layers(model: nn.Module, order: tuple[int, ...]) -> None:
    """Physically remove/reorder modules and align Qwen's hybrid cache slots.

    Call once, immediately after loading the original checkpoint, before any
    forward pass. Do not retain or reuse a cache from the old architecture.
    """
    backbone = model.model
    order = layer_order(len(backbone.layers), order=order)
    selected = [backbone.layers[i] for i in order]
    kinds = [layer.layer_type for layer in selected]
    # The Qwen hybrid cache uses a full attention layer for sequence length and
    # a linear attention layer to check recurrent state. Retain both types.
    if set(kinds) != {LINEAR, FULL}:
        raise ValueError("This lab requires at least one layer of each attention type.")
    for i, layer in enumerate(selected):
        mixer = layer.linear_attn if layer.layer_type == LINEAR else layer.self_attn
        mixer.layer_idx = i
    backbone.layers = nn.ModuleList(selected)
    for config in (model.config, backbone.config):
        config.num_hidden_layers = len(selected)
        config.layer_types = list(kinds)


def run_layers(layers, hidden, *, rotary, positions, causal_mask,
               cache=None, skip: Skip | None = None):
    """Edit this loop to experiment with new connections or routing.

    The optional edge connects the OUTPUT of source to the INPUT of target.
    Its activation is local to this forward pass, not stored in a module.
    """
    saved = None
    for i, layer in enumerate(layers):
        if skip is not None and i == skip.target:
            hidden = hidden + skip.scale * saved

        hidden = layer(
            hidden,
            position_embeddings=rotary,
            attention_mask=causal_mask if layer.layer_type == FULL else None,
            position_ids=positions,
            past_key_values=cache,
            use_cache=cache is not None,
        )

        if skip is not None and i == skip.source:
            saved = hidden
    return hidden


class ResearchGraph(nn.Module):
    """A small, explicit forward pass over the pretrained Qwen text modules.

    Single-device, text-only, unpadded batch of one. No generation framework,
    training loss, multimodal inputs, or custom kernel assumptions.
    """
    def __init__(self, model: nn.Module, skip: Skip | None = None):
        super().__init__()
        self.model = model
        self.skip = skip
        if skip is not None:
            skip.validate(len(model.model.layers))

    def forward(self, input_ids: torch.Tensor, *, cache=None,
                use_cache: bool = False, logits_to_keep: int = 1):
        # Import lazily so graph topology tests need only PyTorch.
        from transformers.cache_utils import DynamicCache
        from transformers.masking_utils import create_causal_mask

        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
            raise ValueError("Expected unpadded input_ids of shape [1, sequence_length > 0].")
        if cache is not None and not use_cache:
            raise ValueError("A cache was supplied with use_cache=False.")
        if logits_to_keep < 0:
            raise ValueError("logits_to_keep must be nonnegative.")

        backbone = self.model.model
        if use_cache and cache is None:
            cache = DynamicCache(config=backbone.config)

        hidden = backbone.embed_tokens(input_ids)
        start = cache.get_seq_length() if cache is not None else 0
        positions = torch.arange(start, start + input_ids.shape[1], device=input_ids.device)[None, :]
        # Qwen expects three rotary axes; all axes use the text position here.
        rotary = backbone.rotary_emb(hidden, positions.expand(3, -1, -1))
        mask = create_causal_mask(
            config=backbone.config,
            inputs_embeds=hidden,
            attention_mask=None,
            past_key_values=cache,
            position_ids=positions,
        )

        hidden = run_layers(backbone.layers, hidden, rotary=rotary,
                            positions=positions, causal_mask=mask,
                            cache=cache, skip=self.skip)
        hidden = backbone.norm(hidden)
        if logits_to_keep:
            hidden = hidden[:, -logits_to_keep:, :]
        return self.model.lm_head(hidden), cache
