"""Routed products in execution order. Dense and shared branches stay in the model's layer program."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import accumulate


def _uint(value: int) -> bool:
    return type(value) is int and 0 <= value < 2**32


@dataclass(frozen=True, slots=True)
class ExpertBank:
    """One routed product. id is stable within a model; layer is the checkpoint's zero-based layer.
    experts is the number of local IDs, used the number selected per token. Widths count elements at
    the input, activation and output. Invalid counts, widths or unsigned 32-bit indices raise ValueError.
    """

    id: int
    layer: int
    experts: int
    used: int
    inputs: int
    hidden: int
    outputs: int

    def __post_init__(self) -> None:
        if not _uint(self.id) or not _uint(self.layer):
            raise ValueError("invalid expert bank ID or checkpoint layer")
        if not _uint(self.experts) or not _uint(self.used) or not 0 < self.used <= self.experts:
            raise ValueError("expert bank must select between one and all of its experts")
        if not all(_uint(n) and n for n in (self.inputs, self.hidden, self.outputs)):
            raise ValueError("expected positive expert product widths")


@dataclass(frozen=True, slots=True)
class BankLayout:
    """Target and draft banks in their own execution order. Only target banks enter placement.
    cuts[i] is the exclusive block end after i target banks, zero at the origin or a forbidden cut.
    offsets[i] is the first flat routing index of target bank i; the sentinel is the total count.
    Raise ValueError for duplicate IDs, invalid boundaries or a table too large for uint32 offsets.
    """

    target: tuple[ExpertBank, ...]
    cuts: tuple[int, ...]
    draft: tuple[ExpertBank, ...] = ()
    offsets: tuple[int, ...] = field(init=False)

    def __post_init__(self) -> None:
        if not all(type(v) is tuple for v in (self.target, self.cuts, self.draft)):
            raise ValueError("bank sequences must be immutable")
        if not self.target or len(self.cuts) != len(self.target) + 1 or self.cuts[0] != 0 or not self.cuts[-1]:
            raise ValueError("incomplete target bank boundaries")
        ids = {b.id for b in (*self.target, *self.draft)}
        if len(ids) != len(self.target) + len(self.draft):
            raise ValueError("duplicate expert bank ID")
        start = 0
        for end, cut in enumerate(self.cuts):
            if not _uint(cut):
                raise ValueError("invalid group cut")
            if cut:
                if not all(self.cuts[start] <= b.layer < cut for b in self.target[start:end]):
                    raise ValueError("group cut separates a bank from its checkpoint layer")
                start = end
        offsets = tuple(accumulate((b.experts for b in self.target), initial=0))
        if not _uint(offsets[-1]) or not _uint(sum(b.experts for b in self.draft)):
            raise ValueError("expert bank offset overflow")
        object.__setattr__(self, "offsets", offsets)

    def blocks(self, first: int, end: int) -> tuple[int, int]:
        """Return the half-open block range for target banks [first, end). Raise ValueError for an illegal cut."""
        if not 0 <= first < end <= len(self.target) or (first and not self.cuts[first]) or not self.cuts[end]:
            raise ValueError("illegal expert bank group cut")
        return self.cuts[first], self.cuts[end]

    def legacy_layers(self) -> tuple[int, ...]:
        """Return checkpoint IDs for a layer-keyed profile. Raise ValueError if two banks share a layer."""
        keys = tuple(b.layer for b in self.target)
        if len(set(keys)) != len(keys):
            raise ValueError("ambiguous layer-keyed routing profile")
        return keys
