"""Nano DFlash 2: validate the compiled geometry and account for its per-card storage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

from engine.models.shared.dflash import dflash_ring_bytes, draft_weight_bytes, read_dflash_shapes
from engine.safetensors import read_json

_TAPS = (5, 21, 39, 57, 72)
_WIDTH = 3072
_BLOCK = 16
_CONFIG: dict[str, object] = {
    "hidden_size": _WIDTH,
    "intermediate_size": 6144,
    "num_hidden_layers": len(_TAPS),
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "rms_norm_eps": 1e-6,
    "rope_parameters.rope_theta": 10000,
    "sliding_window": 2048,
    "is_causal": True,
    "vocab_size": 262144,
    "num_target_layers": 72,
    "dflash_config.block_size": _BLOCK,
    "dflash_config.mask_token_id": 999,
    "dflash_config.target_layer_ids": list(_TAPS),
    "dflash_config.tap_mode": "readout",
    "dflash_config.conv_kernel_size": 2,
    "dflash_config.conv_group_size": 16,
}


def dflash_shapes() -> dict[str, tuple[int, ...]]:
    """Return a fresh map of required BF16 tensor names to dimensions in safetensors order."""
    layer: dict[str, tuple[int, ...]] = {
        "self_attn.q_proj.weight": (2048, _WIDTH),
        "self_attn.k_proj.weight": (256, _WIDTH),
        "self_attn.v_proj.weight": (256, _WIDTH),
        "self_attn.o_proj.weight": (_WIDTH, 2048),
        "self_attn.q_norm.weight": (128,),
        "self_attn.k_norm.weight": (128,),
        "mlp.gate_proj.weight": (6144, _WIDTH),
        "mlp.up_proj.weight": (6144, _WIDTH),
        "mlp.down_proj.weight": (_WIDTH, 6144),
        "input_layernorm.weight": (_WIDTH,),
        "post_attention_layernorm.weight": (_WIDTH,),
    }
    for branch in ("attention_conv", "mlp_conv"):
        layer[f"{branch}.base_kernel"] = (2, 2, _WIDTH)
        layer[f"{branch}.kernel_projection.weight"] = (768, _WIDTH)
    return {
        "fc.weight": (_WIDTH, len(_TAPS) * _WIDTH),
        "hidden_norm.weight": (_WIDTH,),
        "norm.weight": (_WIDTH,),
        **{f"layers.{i}.{name}": shape for i in range(len(_TAPS)) for name, shape in layer.items()},
    }


@dataclass(frozen=True, slots=True)
class DflashMemory:
    """Per-card bytes for all loaded weights and for one slot's KV ring."""

    weights: int
    ring: int


def dflash_memory(directory: Path, cards: int) -> DflashMemory:
    """Read Nano's DFlash 2 config and BF16 tensor headers. Return sizes for one or two cards.
    Raise ValueError for an incompatible drafter or card count, OSError on file access errors."""
    if cards not in (1, 2):
        raise ValueError("Nano DFlash 2 needs one or two cards")
    config = read_json(directory / "config.json")
    for name, expected in _CONFIG.items():
        value: object = config
        for key in name.split("."):
            value = cast("dict[str, object]", value).get(key) if isinstance(value, dict) else None
        if value != expected or isinstance(value, bool) != isinstance(expected, bool):
            raise ValueError(f"{directory}: unsupported Nano DFlash 2 parameter {name}")
    shapes = read_dflash_shapes(directory, expected=dflash_shapes())
    return DflashMemory(
        weights=sum(draft_weight_bytes(name, shape, cards) for name, shape in shapes.items()),
        ring=dflash_ring_bytes(shapes, cards, value_bytes=2),
    )


def dflash_working(prompt_chunk: int) -> int:
    """Per-card bytes for BF16 readout capture and pass scratch; prompt_chunk is the maximum prompt rows."""
    # The pass uses at most one block of scratch and output logits. The target owns the BF16 head.
    return 2 * _WIDTH * len(_TAPS) * max(prompt_chunk, _BLOCK) + (32 << 20)
