"""Size the drafter as load_mtp or load_dflash stores it, independent of its on-disk precision.
Only the mock and the reference use the committed MTP manifest.
"""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Iterable
from pathlib import Path
from typing import Any, cast

from engine.gguf_files import prediction_blocks

COMMITTED = Path(__file__).resolve().parents[3] / "docs" / "model"
"""Holds mtp-manifest.json, a copy of the MTP layer's manifest: the drafter of the mock and the reference, which
have no model file. A served start never reads it."""

_SPLIT = (
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "gate_proj.weight",
    "up_proj.weight",
    "down_proj.weight",
)
"""Split over the cards by rows (q, k, v, gate, up) or by columns (o, down): the MLP's and the MTP layer's shared
expert's."""
_UNUSED = ".indexer."
"""The MTP layer's indexer: the draft layer attends to its last cells without it."""
DFLASH_FILES = ("model.safetensors", "config.json")
"""DFlash 2's files in its directory, as incoai/Qwen3.8-Flash-Next-DFlash2 publishes them (core/models/qwen4exp/model.h,
kDfWeights and kDfConfig)."""
DFLASH_UNUSED = "candidate_selector."
"""The checkpoint's candidate selector, which the core does not load (ADR-0050 item 5)."""
DFLASH_RING = 2112
"""K and V cells a slot keeps per DFlash 2 layer (core/models/qwen4exp/layout.h, DF_RING)."""
Q8_BLOCK = (32, 34)
"""The 8-bit K and V and indexer keys on the cards, the MTP layer's too: 34 bytes per 32 values (layout.h, Q8_BLOCK)."""
IQ4_NL_BLOCK = (32, 18)
"""The MTP layer's experts on the cards: 18 bytes per 32 values."""


def split_layout_error(directory: Path) -> FileNotFoundError:
    return FileNotFoundError(
        f"{directory} holds DFlash 2 split one file a tensor, which is no longer read: put the drafter's "
        "model.safetensors and config.json there (MODEL_FILES.md)"
    )


def read_shapes(directory: Path) -> dict[str, tuple[int, ...]]:
    """Each tensor's shape the core loads: from DFlash 2's `model.safetensors` header, leaving out the candidate
    selector's, or from the MTP layer's `mtp-manifest.json`, a map of names."""
    weights = directory / DFLASH_FILES[0]
    if weights.is_file():
        with weights.open("rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            header = cast("dict[str, dict[str, Any]]", json.loads(f.read(n)))
        return {
            name: tuple(t["shape"])
            for name, t in header.items()
            if name != "__metadata__" and not name.startswith(DFLASH_UNUSED)
        }
    f = directory / "mtp-manifest.json"
    if f.is_file():
        return {n: tuple(t["shape"]) for n, t in json.loads(f.read_text()).items()}
    if (directory / "dflash-manifest.json").is_file():
        raise split_layout_error(directory)
    raise FileNotFoundError(f"no drafter in {directory}")


def bundled_shapes(
    fields: dict[str, object], tensors: Iterable[tuple[str, tuple[int, ...]]]
) -> dict[str, tuple[int, ...]]:
    """The resident Qwen MTP shapes, in the same order as read_shapes. fields: the decoder GGUF's metadata.
    tensors: its prediction tensor names and shapes, innermost dimension first. Raises ValueError for an absent or
    incomplete block."""
    blocks = prediction_blocks(fields)
    if len(blocks) != 1:
        raise ValueError("the model does not contain a single bundled MTP block")
    prefix = f"blk.{blocks.start}."
    shapes = {name.removeprefix(prefix): shape[::-1] for name, shape in tensors}
    if not shapes:
        raise ValueError("the GGUF contains no tensors for its prediction block")

    def take(key: str) -> tuple[int, ...]:
        try:
            return shapes.pop(key + ".weight")
        except KeyError as exc:
            raise ValueError(f"the bundled MTP block lacks {prefix}{key}.weight") from exc

    resident: dict[str, tuple[int, ...]] = {}
    attention = "mtp.layers.0.self_attn."
    if "attn_qkv.weight" in shapes:
        qkv_rows, embd = take("attn_qkv")
        arch = fields["general.architecture"]
        heads = fields.get(f"{arch}.attention.head_count_kv")
        width = fields.get(f"{arch}.attention.key_length")
        if type(heads) is not int or type(width) is not int or min(heads, width) < 1 or 2 * heads * width >= qkv_rows:
            raise ValueError("invalid attention dimensions for the bundled MTP QKV projection")
        kv = heads * width
        for proj, n in (("q", qkv_rows - 2 * kv), ("k", kv), ("v", kv)):
            resident[f"{attention}{proj}_proj.weight"] = (n, embd)
    else:
        for proj in ("q", "k", "v"):
            resident[f"{attention}{proj}_proj.weight"] = take(f"attn_{proj}")
    resident[f"{attention}o_proj.weight"] = take("attn_output")
    for proj in ("gate", "up", "down"):
        resident[f"mtp.layers.0.mlp.shared_expert.{proj}_proj.weight"] = take(f"ffn_{proj}_shexp")

    if "ffn_gate_up_exps.weight" in shapes:
        gate_up = take("ffn_gate_up_exps")
    else:
        gate = take("ffn_gate_exps")
        if gate != take("ffn_up_exps") or len(gate) != 3:
            raise ValueError("the bundled MTP gate and up expert shapes disagree")
        experts, rows, cols = gate
        gate_up = (experts, rows * 2, cols)
    resident["mtp.layers.0.mlp.experts.gate_up_proj"] = gate_up
    resident["mtp.layers.0.mlp.experts.down_proj"] = take("ffn_down_exps")

    for family in ("hc_attn", "hc_ffn"):
        parts = ("down_inject",) if f"{family}_down_inject.weight" in shapes else ("down", "inject")
        for part in ("norm", "up", *parts):
            key = f"{family}_{part}"
            resident[f"mtp.{key}"] = take(key)
    # All other matrices the draft kernel reads are whole on each card; its unused indexer has no allocation.
    for key in (
        "ffn_gate_inp",
        "ffn_gate_inp_shexp",
        "attn_q_norm",
        "attn_k_norm",
        "nextn.eh_proj",
        "nextn.enorm",
        "nextn.hnorm",
        "nextn.hc_head_norm",
        "nextn.hc_head_down",
        "nextn.hc_head_up",
    ):
        resident[f"mtp.{key}"] = take(key)
    return resident


def draft_kv_cell(shapes: dict[str, tuple[int, ...]], attention_kv: int) -> int:
    """The values of K and V the MTP layer keeps per cell: its k and v projections' rows. Without the MTP layer's
    shapes (DFlash 2, whose ring is its own, or no drafter) it is attention_kv, a main attention layer's K and V values
    per token from the model file, which the MTP layer's equal; the plan counts that ring for every drafter."""
    if not any(n.startswith("mtp.") for n in shapes):
        return attention_kv
    return sum(shapes[f"mtp.layers.0.self_attn.{p}_proj.weight"][0] for p in ("k", "v"))


def _align(n: int) -> int:
    return -(-n // 256) * 256


def _experts(shape: tuple[int, ...], cards: int, gate_up: bool) -> int:
    """One card's share of the routed experts, as `load_mtp` lays out each expert's slot: each matrix 256-byte
    aligned. gate_up: [experts, 2 x ff, embd], else down: [experts, embd, ff]."""
    values, nbytes = IQ4_NL_BLOCK
    experts, rows, cols = shape
    if gate_up:
        return experts * 2 * _align(rows // 2 // cards * cols // values * nbytes)
    return experts * _align(rows * (cols // cards) // values * nbytes)


def kv_per_slot(shapes: dict[str, tuple[int, ...]], context: int, cards: int) -> int:
    """One slot's K and V on each card, bytes. The MTP layer holds them as Q8_0 for the whole context (`load_mtp`), and
    each DFlash 2 layer as F32 in a ring of its own (`load_dflash`)."""
    keys = [(name, shape[0]) for name, shape in shapes.items() if name.endswith("self_attn.k_proj.weight")]
    if any(name.startswith("mtp.") for name, _ in keys):
        values, nbytes = Q8_BLOCK
        return sum(2 * context * (rows // cards) // values * nbytes for _, rows in keys)
    return sum(2 * DFLASH_RING * (rows // cards) * 4 for _, rows in keys)


def draft_per_card(shapes: dict[str, tuple[int, ...]], cards: int) -> int:
    """The drafter's weights on each card."""
    total = 0
    for name, shape in shapes.items():
        if _UNUSED in name:
            continue
        values = math.prod(shape)
        if name.endswith("experts.gate_up_proj"):
            total += _experts(shape, cards, gate_up=True) + shape[0] * 4  # and the slot map
        elif name.endswith("experts.down_proj"):
            total += _experts(shape, cards, gate_up=False)
        elif "norm" in name or name.endswith("base_kernel"):  # widened from BF16 to F32 at the load
            total += values * 4
        elif name.endswith(_SPLIT):
            total += values * 2 // cards
        else:
            total += values * 2
    return total
