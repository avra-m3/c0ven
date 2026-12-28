"""Model-agnostic DFlash 2 directory discovery, config reading and safetensors header parsing (ADR-0067, ADR-0107)."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, cast

from engine.safetensors import read_json

DFLASH_FILES = ("model.safetensors", "config.json")
"""DFlash 2's published files in its directory (core/models/shared/dflash_loader.h)."""
_CODEBOOKS = ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook")
# shared/step.h: verifier capacity, including the anchor, and total rows across slots.
_MAX_RUN = 8
STEP_ROWS = 16
_MAX_HEADER_BYTES = 64 * 1024 * 1024
# Row splits on Q/K/V and gate/up; column splits on attention output and down.
_SPLIT = (
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "gate_proj.weight",
    "up_proj.weight",
    "down_proj.weight",
)


def draft_weight_bytes(name: str, shape: tuple[int, ...], cards: int) -> int:
    """Per-card bytes for one loaded draft tensor. Widen norms and convolution kernels to F32.
    Supply the checkpoint name, dimensions and a positive card count compatible with the projection split."""
    if name in _CODEBOOKS:
        return 0
    values = math.prod(shape)
    if "norm" in name or name.endswith("base_kernel"):
        return values * 4
    return values * 2 // cards if name.endswith(_SPLIT) else values * 2


@dataclass(frozen=True, slots=True)
class DflashGeometry:
    """DFlash sizes in elements and tokens. The target supplies one hidden vector per selected layer.

    heads, kv_heads and ff are whole-model counts before splitting. targets gives ordered readout IDs.
    group is the number of channels sharing one convolution weight. window counts positions per slot.
    selector_rank, selector_top_k and selector_vocab count features, candidates and tokens, or zero if absent.
    """

    embd: int
    heads: int
    kv_heads: int
    dim: int
    ff: int
    group: int
    window: int
    targets: tuple[int, ...]
    mask: int
    causal: bool
    selector_rank: int = 0
    selector_top_k: int = 0
    selector_vocab: int = 0

    @property
    def selector_host_bytes(self) -> int:
        """Host bytes shared by the draft cards: two BF16 codebooks and one F32 projection per row."""
        return 4 * self.selector_rank * (self.selector_vocab + STEP_ROWS)

    @property
    def features(self) -> int:
        """BF16 values per target feature row."""
        return len(self.targets) * self.embd

    @property
    def taps(self) -> int:
        """Dynamic convolution coefficients per row, over both sets of two taps."""
        return 4 * (self.embd // self.group)

    @property
    def splits(self) -> int:
        """Tiles of half a head that cover the window and a draft block."""
        cells = self.dim // 2
        return -(-(self.window + _MAX_RUN) // cells)

    def check_cards(self, cards: int) -> None:
        """Raise ValueError unless the last group splits both kinds of heads and whole BF16 tiles."""
        if cards < 1 or self.heads % cards or self.kv_heads % cards or self.ff % (32 * cards):
            raise ValueError(f"DFlash 2 does not split over {cards} cards")

    def ring_bytes(self, cards: int, value_bytes: int) -> int:
        """Per-card key and value storage for one slot, given a checked split and bytes per element."""
        ring = self.splits * (self.dim // 2)
        return 2 * len(self.targets) * ring * (self.kv_heads // cards) * self.dim * value_bytes

    def step_bytes(self, cards: int) -> int:
        """Per-card bytes for df_load_card buffers other than weights and rings, for a checked split."""
        qd, kd = self.heads // cards * self.dim, self.kv_heads // cards * self.dim
        partials = self.heads // cards * self.splits * (self.dim + 2)
        row = 2 * self.features + 26 * self.embd + 4 * self.taps + 14 * qd + 8 * kd
        plans = 2 * (16 + 32 * STEP_ROWS)
        return STEP_ROWS * (row + 10 * (self.ff // cards) + 4 * partials) + plans

    def shapes(self) -> dict[str, tuple[int, ...]]:
        """Required BF16 tensors in safetensors order before splitting or widening norms and taps."""
        qd, kd, e = self.heads * self.dim, self.kv_heads * self.dim, self.embd
        layer: dict[str, tuple[int, ...]] = {
            "self_attn.q_proj.weight": (qd, e),
            "self_attn.k_proj.weight": (kd, e),
            "self_attn.v_proj.weight": (kd, e),
            "self_attn.o_proj.weight": (e, qd),
            "self_attn.q_norm.weight": (self.dim,),
            "self_attn.k_norm.weight": (self.dim,),
            "mlp.gate_proj.weight": (self.ff, e),
            "mlp.up_proj.weight": (self.ff, e),
            "mlp.down_proj.weight": (e, self.ff),
            "input_layernorm.weight": (e,),
            "post_attention_layernorm.weight": (e,),
        }
        for branch in ("attention_conv", "mlp_conv"):
            layer[f"{branch}.base_kernel"] = (2, 2, e)
            layer[f"{branch}.kernel_projection.weight"] = (self.taps, e)
        selector: dict[str, tuple[int, ...]] = {}
        if self.selector_rank:
            selector = {name: (self.selector_vocab, self.selector_rank) for name in _CODEBOOKS}
            selector["candidate_selector.hidden_projection.weight"] = (self.selector_rank, e)
        return {
            **selector,
            "fc.weight": (e, self.features),
            "hidden_norm.weight": (e,),
            "norm.weight": (e,),
            **{f"layers.{i}.{name}": shape for i in range(len(self.targets)) for name, shape in layer.items()},
        }


def read_dflash_geometry(directory: Path, *, expected: dict[str, object] | None = None) -> DflashGeometry:
    """Read and validate DFlash 2 config.json. expected optionally pins target-specific dotted keys.
    Raise ValueError for malformed or incompatible geometry, OSError for file errors."""
    config = read_json(directory / DFLASH_FILES[1])
    for name, want in (expected or {}).items():
        value: object = config
        for key in name.split("."):
            value = cast("dict[str, object]", value).get(key) if isinstance(value, dict) else None
        if value != want or isinstance(value, bool) != isinstance(want, bool):
            raise ValueError(f"{directory}: unsupported DFlash 2 parameter {name}")
    if not isinstance(config.get("dflash_config"), dict) or not isinstance(config.get("rope_parameters"), dict):
        raise ValueError(f"{directory}: missing dflash_config or rope_parameters")
    draft = cast("dict[str, object]", config["dflash_config"])

    def dim(key: str, source: dict[str, object] = config) -> int:
        value = source.get(key)
        if type(value) is not int or not 0 < value < 2**32:
            raise ValueError(f"{directory}: invalid {key}")
        return value

    layers = dim("num_hidden_layers")
    embd, ff = dim("hidden_size"), dim("intermediate_size")
    heads, kv, width = dim("num_attention_heads"), dim("num_key_value_heads"), dim("head_dim")
    window, group = dim("sliding_window"), dim("conv_group_size", draft)
    if embd % 64 or embd % group or ff % 32 or dim("conv_kernel_size", draft) != 2:
        raise ValueError(f"{directory}: invalid DFlash 2 convolution or projection dimensions")
    if heads % kv or width % 32 or width > 256:
        raise ValueError(f"{directory}: invalid DFlash 2 attention groups or head_dim")
    if max(embd * max(layers, 4), ff * 2, width * (heads + 2 * kv)) >= 2**32:
        raise ValueError(f"{directory}: DFlash 2 row width exceeds 32 bits")
    if not _MAX_RUN <= window < 2**32 - _MAX_RUN - width:
        raise ValueError(f"{directory}: invalid sliding_window")
    causal, block = config.get("is_causal", False), dim("block_size", draft)
    if type(causal) is not bool or block < _MAX_RUN or (not causal and block != _MAX_RUN):
        raise ValueError(f"{directory}: incompatible block_size or is_causal")
    for name, value in (
        ("rope_theta", config["rope_parameters"].get("rope_theta")),
        ("rms_norm_eps", config.get("rms_norm_eps")),
    ):
        if isinstance(value, bool) or not isinstance(value, int | float) or not 0 < value <= 3.4028235e38:
            raise ValueError(f"{directory}: invalid {name}")
    mask = draft.get("mask_token_id")
    if type(mask) is not int or not 0 <= mask < 2**31:
        raise ValueError(f"{directory}: invalid mask_token_id")
    raw = draft.get("target_layer_ids")
    if not isinstance(raw, list) or len(cast("list[object]", raw)) != layers:
        raise ValueError(f"{directory}: expected one target_layer_ids entry per layer")
    targets: list[int] = []
    for layer in cast("list[object]", raw):
        if type(layer) is not int or not 0 <= layer < 2**32 - 1 or (targets and layer <= targets[-1]):
            raise ValueError(f"{directory}: invalid target_layer_ids")
        targets.append(layer)
    rank = top_k = vocab = 0
    if "selector_rank" in draft or "selector_top_k" in draft:
        rank, top_k = dim("selector_rank", draft), dim("selector_top_k", draft)
        vocab = dim("vocab_size")
        if rank > embd or top_k > vocab:
            raise ValueError(f"{directory}: invalid DFlash 2 candidate selector dimensions")
    result = DflashGeometry(embd, heads, kv, width, ff, group, window, tuple(targets), mask, causal, rank, top_k, vocab)
    if result.splits * (width + 2) >= 2**32:
        raise ValueError(f"{directory}: DFlash 2 split stride exceeds 32 bits")
    return result


def draft_vocab(directory: Path, vocab: int) -> tuple[int, ...]:
    """Return sorted target IDs, or () for the full head. Raise ValueError for bad IDs, OSError on read failure."""
    path = directory / "draft-vocab.u32"
    if not path.exists():
        return ()
    size = path.stat().st_size
    if not size or size % 4 or size > 65536 * 4:
        raise ValueError(f"{path}: expected 1 to 65536 uint32 token IDs")
    ids = tuple(i for (i,) in struct.iter_unpack("<I", path.read_bytes()))
    if ids != tuple(sorted(set(ids))) or ids[-1] >= vocab:
        raise ValueError(f"{path}: token IDs must be in range and strictly increasing")
    return ids


class DflashTensors(dict[str, tuple[int, ...]]):
    """Drafter tensors with the geometry needed for placement, which tensor widths alone cannot supply."""

    def __init__(
        self, geometry: DflashGeometry, tensors: dict[str, tuple[int, ...]], ids: tuple[int, ...] = ()
    ) -> None:
        """Copy the tensor shapes and geometry. ids holds sorted target IDs or () for the full head."""
        super().__init__(tensors)
        self.geometry = geometry
        self.ids = ids


class DraftKind(Enum):
    """Unified drafter directory classification matching core/models/shared/dflash_loader.h."""

    DFLASH = "dflash"
    DFLASH_PARTIAL = "dflash_partial"
    DFLASH_LEGACY = "dflash_legacy"
    MTP = "mtp"
    NONE = "none"


def split_layout_error(directory: Path) -> FileNotFoundError:
    """Error for the retired one-file-per-tensor DFlash layout."""
    return FileNotFoundError(
        f"{directory} holds DFlash 2 split one file a tensor, which is no longer read: put the drafter's "
        "model.safetensors and config.json there (MODEL_FILES.md)"
    )


def classify_draft_dir(directory: Path) -> DraftKind:
    """Classify a drafter directory with the same precedence as the core loader."""
    has_weights = (directory / DFLASH_FILES[0]).is_file()
    has_config = (directory / DFLASH_FILES[1]).is_file()
    if has_weights and has_config:
        return DraftKind.DFLASH
    if (directory / "dflash-manifest.json").is_file():
        return DraftKind.DFLASH_LEGACY
    if has_weights or has_config:
        return DraftKind.DFLASH_PARTIAL
    if (directory / "mtp-manifest.json").is_file():
        return DraftKind.MTP
    return DraftKind.NONE


def require_dflash_or_mtp(directory: Path) -> DraftKind:
    """Classify an explicitly requested drafter directory, raising on legacy, partial or absent layouts."""
    kind = classify_draft_dir(directory)
    if kind is DraftKind.DFLASH_LEGACY:
        raise split_layout_error(directory)
    if kind is DraftKind.DFLASH_PARTIAL:
        missing = DFLASH_FILES[1] if (directory / DFLASH_FILES[0]).is_file() else DFLASH_FILES[0]
        raise FileNotFoundError(f"{directory} is an incomplete DFlash 2 directory: missing {missing}")
    if kind is DraftKind.NONE:
        raise FileNotFoundError(f"no drafter in {directory}")
    return kind


def is_dflash_dir(directory: Path) -> bool:
    """True when `directory` holds published model.safetensors and config.json; raises on legacy split manifests."""
    kind = classify_draft_dir(directory)
    if kind is DraftKind.DFLASH_LEGACY:
        raise split_layout_error(directory)
    return kind is DraftKind.DFLASH


def find_dflash_dir(model: Path) -> Path | None:
    """Find a published dflash/ in the model directory or beside the model file, else None.
    Raise FileNotFoundError for the retired split manifest."""
    dflash = (model if model.is_dir() else model.parent) / "dflash"
    return dflash if is_dflash_dir(dflash) else None


def _strict_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def _is_nonneg_int(value: object) -> bool:
    return type(value) is int and value >= 0


def read_dflash_shapes(
    directory: Path, *, expected: dict[str, tuple[int, ...]] | None = None
) -> dict[str, tuple[int, ...]]:
    """Read the directory's model.safetensors header, excluding metadata. Normalize codebook names.
    With expected, require those exact BF16 tensors, dimensions and byte lengths.
    Raise ValueError on malformed or incompatible headers and OSError on I/O."""

    weights = directory / DFLASH_FILES[0]
    file_size = weights.stat().st_size
    if file_size < 8:
        raise ValueError(f"{weights}: no safetensors header")
    with weights.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        if n == 0 or n > _MAX_HEADER_BYTES or n > file_size - 8:
            raise ValueError(f"{weights}: invalid safetensors header length {n}")
        raw = f.read(n)
    if len(raw) != n:
        raise ValueError(f"{weights}: short safetensors header")
    parsed: object = json.loads(raw, object_pairs_hook=_strict_object_pairs)
    if not isinstance(parsed, dict):
        raise ValueError(f"{weights}: safetensors header must be an object")
    payload_size = file_size - (8 + n)
    shapes: dict[str, tuple[int, ...]] = {}
    for name, entry in cast("dict[str, object]", parsed).items():
        if name == "__metadata__":
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"{weights}: {name} entry must be an object")
        meta = cast("dict[str, object]", entry)
        shape = meta.get("shape")
        if not isinstance(shape, list) or not all(_is_nonneg_int(d) for d in cast("list[object]", shape)):
            raise ValueError(f"{weights}: {name} has invalid shape")
        offsets = meta.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(cast("list[object]", offsets)) != 2
            or not _is_nonneg_int(cast("list[object]", offsets)[0])
            or not _is_nonneg_int(cast("list[object]", offsets)[1])
        ):
            raise ValueError(f"{weights}: {name} has invalid data_offsets")
        begin, end = cast("tuple[int, int]", tuple(cast("list[int]", offsets)))
        if end < begin or end > payload_size:
            raise ValueError(f"{weights}: {name} data_offsets out of bounds")
        if name.removesuffix(".weight") in _CODEBOOKS:
            name = name.removesuffix(".weight")
        dims = tuple(cast("list[int]", shape))
        if name in shapes or (
            expected is not None
            and (expected.get(name) != dims or meta.get("dtype") != "BF16" or end - begin != 2 * math.prod(dims))
        ):
            raise ValueError(f"{weights}: incompatible DFlash 2 tensor {name}")
        shapes[name] = dims
    if expected is not None and (missing := expected.keys() - shapes.keys()):
        raise ValueError(f"{weights}: missing DFlash 2 tensor {min(missing)}")
    return shapes


def dflash_hidden_size(directory: Path) -> object:
    """Read `hidden_size` from DFlash 2's `config.json`."""
    return cast("dict[str, object]", json.loads((directory / DFLASH_FILES[1]).read_text())).get("hidden_size")
