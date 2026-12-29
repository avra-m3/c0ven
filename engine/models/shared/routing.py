"""Optional routing calibration. Counts never change a bank's tier capacities."""

from __future__ import annotations

from collections.abc import Iterable


def read_counts(lines: Iterable[str], widths: dict[int, int]) -> dict[int, list[int]]:
    """Expand sparse checkpoint-layer, local-ID, count triples to the supplied bank widths.
    Skip blank lines and # comments. Raise ValueError for malformed uint32 counts, duplicate
    or unknown IDs, or a bank with no observations. The caller chooses any fallback profile.
    """
    counts = {layer: [0] * n for layer, n in widths.items()}
    seen: set[tuple[int, int]] = set()
    for line in lines:
        fields = line.partition("#")[0].split()
        if not fields:
            continue
        layer, expert, count = map(int, fields)
        if layer not in counts or not 0 <= expert < widths[layer] or not 0 <= count < 2**32:
            raise ValueError("invalid layer, expert or count")
        if (layer, expert) in seen:
            raise ValueError("duplicate expert")
        seen.add((layer, expert))
        counts[layer][expert] = count
    if not all(any(row) for row in counts.values()):
        raise ValueError("missing routing counts for a layer")
    return counts
