"""Combine Nano's routing counts with the current launch's expert capacities."""

import logging
import os
from pathlib import Path

from engine.memory_plan import MemoryPlan, PlanError
from engine.models.nemochonk.split import card_slice
from engine.models.nemochonk.tensors import LAYER_PATTERN, TensorTable

_SHIPPED = Path(__file__).with_name("routing_profile.tsv")
_LAYERS = tuple(i - 1 for i, kind in enumerate(LAYER_PATTERN) if kind == "E")
_EXPERTS = 512
log = logging.getLogger(__name__)


def _read(path: Path, layers: tuple[int, ...], experts: int) -> dict[int, list[int]]:
    # Sparse Qwen-style triples use checkpoint layer numbers, not dense plan row indices.
    counts = {layer: [0] * experts for layer in layers}
    seen: set[tuple[int, int]] = set()
    for line in path.read_text().splitlines():
        fields = line.partition("#")[0].split()
        if not fields:
            continue
        layer, expert, count = map(int, fields)
        if layer not in counts or not 0 <= expert < experts or not 0 <= count < 2**32:
            raise ValueError("invalid layer, expert or count")
        if (layer, expert) in seen:
            raise ValueError("duplicate expert")
        seen.add((layer, expert))
        counts[layer][expert] = count
    if not all(any(row) for row in counts.values()):
        raise ValueError("missing routing counts for a layer")
    return counts


def routing_counts(layers: tuple[int, ...] = _LAYERS, experts: int = _EXPERTS) -> dict[int, list[int]]:
    """Return counts for the given checkpoint layers and expert count, or zeros without a usable profile."""
    cache = os.environ.get("ENGINE_CACHE_DIR") or os.environ.get("ENGINE_MTP_CACHE_DIR")
    paths = [Path(cache) / "nemochonk-routing_profile.tsv"] if cache else []
    for path in [*paths, _SHIPPED]:
        try:
            result = _read(path, layers, experts)
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as exc:
            log.warning("Ignoring routing profile %s: %s", path, exc)
        else:
            log.info("Using routing profile %s", path)
            return result
    # Native expert_order breaks ties by ID, including an entirely cold layer.
    log.warning("No Nano routing profile; placing experts in ID order")
    return {layer: [0] * experts for layer in layers}


def routing_profile(mp: MemoryPlan, table: TensorTable | None = None) -> bytes:
    """Encode Nano tiers and, on two cards, the loaded tensor slices from the required table.

    Raise PlanError for incompatible tiers or a missing split table. Invalid slices raise ValueError or KeyError.

    Read layer/expert/count triples from ENGINE_CACHE_DIR/nemochonk-routing_profile.tsv,
    then the shipped profile. Without usable counts, native placement follows expert ID.
    """
    pattern = table.params["hybrid_layer_pattern"] if table else LAYER_PATTERN
    layers = tuple(i - 1 for i, tag in enumerate(pattern) if tag == "E")
    experts = table.params["moe"]["num_experts"] if table else _EXPERTS
    tiers = mp.tiers
    if mp.cards not in (1, 2) or tiers is None or len(tiers.vram) != len(layers):
        raise PlanError("expected a Nano tier plan")
    counts = routing_counts(layers, experts)
    rows: list[str] = []
    for layer, gpu, host, disk in zip(layers, tiers.vram, tiers.arena, tiers.ssd, strict=True):
        if min(gpu, host, disk) < 0 or gpu + host + disk != experts:
            raise PlanError(f"invalid Nano tier capacities at layer {layer}")
        rows.append(" ".join(map(str, (layer, gpu, host, disk, *counts[layer]))))
    if mp.cards == 2:
        if table is None:
            raise PlanError("missing Nano split table")
        for t in table.tensors:
            if t.loaded:
                part = card_slice(t, 0, mp.cards, pattern)
                rows.append(f"{t.name} {part.rows} {part.row_bytes} {part.stride}")
    return ("\n".join(rows) + "\n").encode("ascii")
