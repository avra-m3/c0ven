"""NemoChonk text weights in file order, including packed expert blocks and their scales."""

from __future__ import annotations

import re
from dataclasses import dataclass

from engine.api.interface import SplitKind
from engine.models.nemochonk.tensors import LAYER_PATTERN, FileTensor

_GLOBAL = {
    "tok_embeddings.weight": SplitKind.COLUMNS,
    "output.weight": SplitKind.ROWS,
    "norm.weight": SplitKind.WHOLE,
    "wide_residual_readout.read_logit": SplitKind.WHOLE,
    # File order is [embedding | hidden], one input projection per card.
    "mtp_linear.weight": SplitKind.COLUMNS,
    "mtp_norm_e.weight": SplitKind.WHOLE,
    "mtp_norm_h.weight": SplitKind.WHOLE,
    "mtp_norm.weight": SplitKind.WHOLE,
}
_ROWS = {
    "attention.wq.weight",
    "attention.wo_gate.weight",
    "attention.w_beta.weight",
    "attention.w_decay.weight",
    "attention.decay.A_log",
    "attention.decay.dt_bias",
    "attention.q_conv1d.weight",
    "attention.k_conv1d.weight",
    "attention.v_conv1d.weight",
    "ffn.ffn.w1.weight",
    "shared_experts.w1.weight",
}
_COLUMNS = {"attention.wo.weight", "ffn.ffn.w2.weight", "shared_experts.w2.weight"}
_WHOLE = {
    "attention_norm.weight",
    "attention.o_norm.weight",
    "attention.indexer.k_norm.bias",
    "attention.indexer.k_norm.weight",
    "attention.indexer.q_input_norm.bias",
    "attention.indexer.q_input_norm.weight",
    "attention.indexer.weights_proj.weight",
    "attention.indexer.wk.weight",
    "attention.indexer.wq_b.weight",
    "ffn_norm.weight",
    "gate.weight",
    "router_biases",
    "routed_expert_down_proj.weight",
    "routed_expert_norm.weight",
    "routed_expert_up_proj.weight",
    "shortcut_moe_pre_norm.weight",
    "shortcut_moe_reader.read_logit",
} | {
    f"{block}_connection.{part}"
    for block in ("attention", "ffn")
    for part in ("reader.read_logit", "writer.discount.retention_logit", "writer.write_logit")
}


def split_of(name: str, pattern: str = LAYER_PATTERN) -> SplitKind:
    """Split of a loaded text tensor by name and target layer pattern. Raises KeyError for unknown names."""
    if name in _GLOBAL:
        return _GLOBAL[name]
    if match := re.fullmatch(r"(?:mtp_)?layers\.(\d+)\.(.+)", name):
        layer, part = match.groups()
        if expert := re.fullmatch(r"experts\.\d+\.(w[12])\.weight(?:_scale)?", part):
            return SplitKind.EXPERT_ROWS if expert[1] == "w1" else SplitKind.EXPERT_COLUMNS
        if part in ("attention.wk.weight", "attention.wv.weight"):
            single = name.startswith("mtp_") or pattern[int(layer) : int(layer) + 1] == "*"
            return SplitKind.WHOLE if single else SplitKind.ROWS
        if part in _ROWS:
            return SplitKind.ROWS
        if part in _COLUMNS:
            return SplitKind.COLUMNS
        if part in _WHOLE:
            return SplitKind.WHOLE
    raise KeyError(f"no split rule for {name}")


@dataclass(frozen=True, slots=True)
class CardSlice:
    """Copy `rows` spans of `row_bytes` bytes, starting at absolute shard byte `offset`,
    advancing `stride` bytes in the source and packing the destination without gaps."""

    offset: int
    rows: int
    row_bytes: int
    stride: int

    @property
    def nbytes(self) -> int:
        """Packed size in bytes."""
        return self.rows * self.row_bytes


def card_slice(t: FileTensor, card: int, cards: int, pattern: str = LAYER_PATTERN) -> CardSlice:
    """Physical slice of loaded tensor `t` for zero-based `card` of one or two `cards` under target layer `pattern`.
    Raises KeyError for unknown names, ValueError for invalid cards, unloaded tensors or uneven splits."""
    if cards not in (1, 2) or not 0 <= card < cards:
        raise ValueError(f"invalid card {card} of {cards}")
    if not t.loaded:
        raise ValueError(f"not loaded: {t.name}")
    kind = split_of(t.name, pattern)
    if kind is SplitKind.WHOLE:
        return CardSlice(t.offset, 1, t.nbytes, t.nbytes)
    rows = t.shape[0]
    if rows <= 0 or t.nbytes <= 0 or t.nbytes % rows:
        raise ValueError(f"invalid rows: {t.name}")
    stride = t.nbytes // rows
    columns = kind in (SplitKind.COLUMNS, SplitKind.EXPERT_COLUMNS)
    if kind in (SplitKind.EXPERT_ROWS, SplitKind.EXPERT_COLUMNS):
        # Each scale byte describes 16 packed bytes (32 values). Both use the same block boundary.
        block = 1 if t.name.endswith(".weight_scale") else 16
        if t.dtype != "U8" or t.shape != (rows, stride) or stride % (block * (cards if columns else 1)):
            raise ValueError(f"incomplete MXFP4 block: {t.name}")
    if columns:
        if len(t.shape) != 2 or t.shape[1] % cards or stride % cards:
            raise ValueError(f"uneven column split: {t.name}")
        if cards > 1:
            width = stride // cards
            return CardSlice(t.offset + card * width, rows, width, stride)
    elif rows % cards:
        raise ValueError(f"uneven row split: {t.name}")
    size = t.nbytes // cards
    return CardSlice(t.offset + card * size, 1, size, size)


def bytes_per_card(t: FileTensor, cards: int, pattern: str = LAYER_PATTERN) -> int:
    """Resident bytes of `t` on each of one or two `cards` under target layer `pattern`.
    Return zero for skipped tensors and cached experts.
    Raises KeyError for unknown loaded names and ValueError for invalid counts or uneven splits."""
    if cards not in (1, 2):
        raise ValueError(f"expected one or two cards, got {cards}")
    if not t.loaded or t.role.startswith("text.mxfp4."):
        return 0
    part = card_slice(t, 0, cards, pattern)
    if t.role.endswith(".fp8.weight"):
        if part.row_bytes % 64:
            raise ValueError(f"split crosses an MXFP8 block: {t.name}")
        return part.nbytes // 64 * 33
    return part.nbytes
