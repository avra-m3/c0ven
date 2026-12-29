"""Combine Nano's routing counts with the current launch's expert capacities."""

import logging
import os
from collections.abc import Iterator
from pathlib import Path

from engine.memory_plan import MemoryPlan, PlanError
from engine.models.nemochonk.split import card_slice
from engine.models.nemochonk.tensors import LAYER_PATTERN, TensorTable, bank_layout
from engine.models.shared.routing import read_counts

_SHIPPED = Path(__file__).with_name("routing_profile.tsv")
_LAYERS = tuple(i - 1 for i, kind in enumerate(LAYER_PATTERN) if kind == "E")
_EXPERTS = 512
log = logging.getLogger(__name__)


def routing_counts(layers: tuple[int, ...] = _LAYERS, experts: int = _EXPERTS) -> dict[int, list[int]]:
    """Return counts per local ID for each checkpoint layer, or zeros without a usable profile.
    Raise ValueError for repeated layer keys or an empty bank."""
    if experts <= 0 or len(set(layers)) != len(layers):
        raise ValueError("invalid Nano routing keys")
    return _calibration(dict.fromkeys(layers, experts))


def _calibration(widths: dict[int, int]) -> dict[int, list[int]]:
    cache = os.environ.get("ENGINE_CACHE_DIR") or os.environ.get("ENGINE_MTP_CACHE_DIR")
    paths = [Path(cache) / "nemochonk-routing_profile.tsv"] if cache else []
    for path in [*paths, _SHIPPED]:
        try:
            with path.open() as f:
                result = read_counts(f, widths)
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as exc:
            log.warning("Ignoring routing profile %s: %s", path, exc)
        else:
            log.info("Using routing profile %s", path)
            return result
    # Native expert_order breaks ties by ID, including an entirely cold layer.
    log.warning("No Nano routing profile; placing experts in ID order")
    return {layer: [0] * n for layer, n in widths.items()}


def _capacities(mp: MemoryPlan) -> Iterator[tuple[int, int, int, int]]:
    banks, tiers = mp.banks, mp.tiers
    if banks is None or tiers is None or any(len(v) != len(banks.target) for v in (tiers.vram, tiers.arena, tiers.ssd)):
        raise PlanError("expected a Nano tier plan")
    for b, gpu, host, disk in zip(banks.target, tiers.vram, tiers.arena, tiers.ssd, strict=True):
        if not all(type(n) is int and n >= 0 for n in (gpu, host, disk)) or gpu + host + disk != b.experts:
            raise PlanError(f"invalid Nano tier capacities at layer {b.layer}")
        yield b.layer, gpu, host, disk


def _slices(table: TensorTable) -> Iterator[str]:
    pattern = table.params["hybrid_layer_pattern"]
    for t in table.tensors:
        if not t.loaded:
            continue
        part = card_slice(t, 0, 2, pattern)
        end = part.offset + (part.rows - 1) * part.stride + part.row_bytes
        if not (
            t.offset >= 0
            and part.rows > 0
            and 0 < part.row_bytes <= part.stride
            and t.offset <= part.offset < end <= t.offset + t.nbytes
        ):
            raise PlanError(f"invalid Nano split: {t.name}")
        yield f"{t.name} {part.rows} {part.row_bytes} {part.stride}"


def routing_profile(mp: MemoryPlan, table: TensorTable | None = None) -> bytes:
    """Encode required tier counts, optional calibration and paired rank slices for native open.
    mp supplies the layout. table must match it and is required for pairs. Raise PlanError for
    missing or inconsistent placement and ValueError or KeyError for invalid splits or layer keys.
    Calibration comes from the cache, the shipped profile, or ID order when neither is usable.
    """
    banks = mp.banks
    if banks is None or (table and bank_layout(table, mtp=bool(banks.draft)) != banks):
        raise PlanError("Nano placement does not match the target banks")
    layers = banks.legacy_layers()
    capacities = tuple(_capacities(mp))
    counts = _calibration({key: b.experts for key, b in zip(layers, banks.target, strict=True)})
    rows = [" ".join(map(str, (layer, gpu, host, disk, *counts[layer]))) for layer, gpu, host, disk in capacities]
    if mp.page_classes == 2:
        if table is None:
            raise PlanError("missing Nano split table")
        rows.extend(_slices(table))
    return ("\n".join(rows) + "\n").encode("ascii")
