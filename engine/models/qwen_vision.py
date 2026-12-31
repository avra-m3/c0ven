"""Qwen merger dimensions shared by indexed checkpoint conversion and the memory planner."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

from engine.memory_plan import MemoryPlan, ModelMemory, PlanError, PlanOptions, choose_split, plan
from engine.models.qwen4exp.tensors import TensorTable, from_gguf
from engine.safetensors import index_path, is_safetensors, read_json

if TYPE_CHECKING:
    from pathlib import Path

    from engine.models.qwen_family import MemorySizer
    from engine.models.shared.packing import Fields


def _dimension(fields: Mapping[str, object], key: str) -> int:
    value = fields.get(key)
    if type(value) is not int or value < 1:
        raise ValueError(f"invalid vision dimension {key}: {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class VisionShape:
    """Qwen merger dimensions. The patch side is in pixels, merge in patches per side and positions in rows.
    Widths count values per row; eps is the LayerNorm epsilon. Raise ValueError for incompatible dimensions.
    """

    layers: int
    width: int
    ff: int
    heads: int
    side: int
    merge: int
    out: int
    positions: int
    eps: float

    def __post_init__(self) -> None:
        if (
            min(self.layers, self.width, self.ff, self.heads, self.side, self.merge, self.out, self.positions) < 1
            or max(self.layers, self.width, self.ff, self.heads, self.out, self.merged) > 65535
            or self.side > 256
            or self.merge > 32
            or self.positions > 65535**2
            or not 0 < self.eps < math.inf
        ):
            raise ValueError("invalid vision dimensions or layer norm epsilon")
        if self.width % (4 * self.heads):
            raise ValueError("vision heads need equal widths divisible by four for 2D RoPE")
        if self.width % 32 or self.ff % 16:
            raise ValueError("vision GEMM needs hidden_size divisible by 32 and intermediate_size by 16")
        if math.isqrt(self.positions) ** 2 != self.positions:
            raise ValueError("expected a square vision position table")

    @property
    def merged(self) -> int:
        """Values in the merger input for one projected row."""
        return self.width * self.merge**2

    @classmethod
    def from_config(cls, source: object) -> VisionShape:
        """Read a Transformers vision_config. Raise ValueError for missing or invalid fields."""
        if not isinstance(source, dict):
            raise ValueError("missing vision_config")
        config = cast("Mapping[str, object]", source)
        eps = config.get("layer_norm_eps", 1e-6)
        if isinstance(eps, bool) or not isinstance(eps, int | float):
            raise ValueError("invalid vision layer_norm_eps")
        return cls(
            _dimension(config, "depth"),
            _dimension(config, "hidden_size"),
            _dimension(config, "intermediate_size"),
            _dimension(config, "num_heads"),
            _dimension(config, "patch_size"),
            _dimension(config, "spatial_merge_size"),
            _dimension(config, "out_hidden_size"),
            _dimension(config, "num_position_embeddings"),
            float(eps),
        )

    def fields(self) -> Fields:
        """Native projector metadata for the packed BF16 matrices and F32 embeddings."""
        return {
            "clip.projector_type": "qwen3vl_merger",
            "clip.vision.projection_dim": self.out,
            "clip.vision.block_count": self.layers,
            "clip.vision.embedding_length": self.width,
            "clip.vision.feed_forward_length": self.ff,
            "clip.vision.attention.head_count": self.heads,
            "clip.vision.patch_size": self.side,
            "clip.vision.spatial_merge_size": self.merge,
            "clip.vision.attention.layer_norm_epsilon": self.eps,
            "clip.vision.image_mean": [0.5] * 3,
            "clip.vision.image_std": [0.5] * 3,
        }

    def working(self, windows: int, cards: int) -> tuple[int, int]:
        """Estimate host bytes and bytes per encoder card for up to `windows` rows on `cards` cards.
        Allow for ordinary pages, no peer access and full staging slots even with all experts cached.
        """
        d, ff, m = self.width, self.ff, self.merged
        layer = 2 * d * (4 * d + ff + 32 * -(-ff // 32))
        stages = (layer, 2 * m * m, 2 * m * self.out)
        slots = 2 * max(stages)
        packed = (self.layers - 1) * layer + sum(stages)
        patch = 3 * self.side**2
        stride = self.heads * 16 * -(-(d // self.heads) // 16)
        rows = windows * self.merge**2
        host = max(packed, slots) + windows * self.out * 4 + rows * (2 * patch + (4 * stride if cards > 1 else 0))
        # Three transposed patch kernels, the table, norms and biases stay resident beside the GELU lookup.
        resident = d * (3 * patch + self.positions + 3) + self.layers * (9 * d + ff) + m + self.out
        return host, slots + 4 * resident + 2 * 65536


def _read(path: Path) -> VisionShape:
    if is_safetensors(path):
        config = read_json(index_path(path).with_name("config.json")).get("vision_config")
        return VisionShape.from_config(config)
    table = from_gguf(path)
    if table.fields.get("clip.projector_type") != "qwen3vl_merger":
        raise ValueError(f"{path}: not a qwen3vl_merger encoder")

    def dim(name: str) -> int:
        return _dimension(table.fields, "clip.vision." + name)

    pos = next((t.shape for t in table.tensors if t.name == "v.position_embd.weight"), ())
    if len(pos) != 2 or pos[0] != dim("embedding_length"):
        raise ValueError("invalid vision position table")
    eps = table.fields.get("clip.vision.attention.layer_norm_epsilon")
    if isinstance(eps, bool) or not isinstance(eps, int | float):
        raise ValueError("invalid vision layer_norm_epsilon")
    return VisionShape(
        dim("block_count"),
        pos[0],
        dim("feed_forward_length"),
        dim("attention.head_count"),
        dim("patch_size"),
        dim("spatial_merge_size"),
        dim("projection_dim"),
        pos[1],
        float(eps),
    )


def planner_with_vision(
    options: PlanOptions, table: TensorTable, prepare: Callable[[PlanOptions], MemorySizer]
) -> Callable[[PlanOptions], MemoryPlan]:
    """Read the selected projector once. Return a planner for its host and first-group device allocations.
    prepare(options) sizes a text layout once for the equal and capacity-weighted cuts.
    Use `table` for the text embedding width. Raise ValueError on mismatch or PlanError for an infeasible plan.
    """
    shape = _read(options.vision) if options.vision and not isinstance(options.vision, bool) else None
    if shape and shape.out != table.field(f"{table.architecture}.embedding_length"):
        raise ValueError("vision projection_dim must match the text embedding_length")

    def size(m: ModelMemory, o: PlanOptions) -> MemoryPlan:
        if shape:
            devices = m.groups[0] if m.groups else tuple(range(m.cards))
            host, device = shape.working(min(4096, o.context or m.trained_context), len(devices))
            o = replace(o, host_working=o.host_working + host)
            m = replace(
                m,
                working_per_card=m.working_per_card + device,
                card_working=tuple(n + (device if i in devices else 0) for i, n in enumerate(m.card_working)),
            )
        return plan(m, o)

    def replan(target: PlanOptions) -> MemoryPlan:
        resize = prepare(target)

        def balanced(o: PlanOptions) -> ModelMemory:
            return resize(o.equal, False)

        memory = balanced(target)
        if not memory.ranks:
            return size(memory, target)
        # Try the output and expert cuts first. Moving recurrent work onto the
        # wider rank is worthwhile if it unlocks an otherwise unavailable fit.
        try:
            fast = choose_split(memory, target, balanced, size, lambda cuts: resize(target.equal, False, cuts))
        except PlanError:
            # The balanced fit has already failed for these exact options.
            return size(resize(target.equal, True), target)
        if not fast.streamed_kv_bytes and (fast.ranks or fast.experts_cached == fast.experts_total):
            return fast
        extra = resize(target.equal, True)
        if extra.ranks == memory.ranks:
            return fast
        try:
            roomy = choose_split(extra, target, balanced, size, lambda cuts: resize(target.equal, True, cuts))
        except PlanError:
            return fast
        if not fast.ranks or (
            roomy.streamed_kv_bytes < fast.streamed_kv_bytes and roomy.arena_bytes <= fast.arena_bytes
        ):
            return roomy
        return fast

    return replan
