"""Pluggable dummy-input builders for meta-device tracing across HF model archetypes."""

from __future__ import annotations

import inspect
from typing import Any

import torch


def build_meta_inputs(
    model: torch.nn.Module,
    config: Any,
    task_archetype: str,
    batch_size: int = 1,
    seq_len: int = 16,
    decoder_seq_len: int = 8,
) -> dict[str, Any]:
    """Build zero-memory `meta` tensors matching `model.forward`'s signature."""
    sig = inspect.signature(model.forward)
    params = set(sig.parameters.keys())
    kwargs: dict[str, Any] = {}

    if task_archetype == "vision":
        image_size = getattr(config, "image_size", 224)
        if isinstance(image_size, (list, tuple)):
            h, w = int(image_size[0]), int(image_size[1])
        else:
            h = w = int(image_size)
        num_channels = int(getattr(config, "num_channels", 3))
        if "pixel_values" in params:
            kwargs["pixel_values"] = torch.empty(
                (batch_size, num_channels, h, w), dtype=torch.float32, device="meta"
            )
        return kwargs

    # Text-based archetypes (causal_lm, encoder, encoder_decoder, vlm text spine)
    if "input_ids" in params:
        kwargs["input_ids"] = torch.empty((batch_size, seq_len), dtype=torch.long, device="meta")

    if task_archetype == "encoder_decoder":
        if "decoder_input_ids" in params:
            kwargs["decoder_input_ids"] = torch.empty(
                (batch_size, decoder_seq_len), dtype=torch.long, device="meta"
            )
        if "attention_mask" in params:
            kwargs["attention_mask"] = torch.ones((batch_size, seq_len), dtype=torch.long, device="meta")
        if "decoder_attention_mask" in params:
            kwargs["decoder_attention_mask"] = torch.ones(
                (batch_size, decoder_seq_len), dtype=torch.long, device="meta"
            )
    elif task_archetype == "encoder":
        if "attention_mask" in params:
            kwargs["attention_mask"] = torch.ones((batch_size, seq_len), dtype=torch.long, device="meta")
        if "token_type_ids" in params and getattr(config, "type_vocab_size", 0):
            kwargs["token_type_ids"] = torch.zeros((batch_size, seq_len), dtype=torch.long, device="meta")
    else:
        # Causal LM: omit attention_mask when not needed to keep causal mask tracing clean,
        # unless model specifically doesn't default it.
        pass

    if "use_cache" in params:
        kwargs["use_cache"] = False
    if "return_dict" in params:
        kwargs["return_dict"] = True

    return kwargs
