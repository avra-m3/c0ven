"""Tensor placement, memory accounting and ABI config for models with the Qwen recurrent decoder layout."""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Mapping
from functools import lru_cache
from math import prod
from pathlib import Path
from typing import cast

from engine.api.interface import CORE_RESERVE, PAGE_CELLS, OpenConfig, SplitKind, Tensor
from engine.memory_plan import MemoryPlan, ModelMemory, PlanOptions
from engine.models.qwen4exp import numbers
from engine.models.qwen4exp.draft import (
    DFLASH_FILES,
    Q8_BLOCK,
    draft_kv_cell,
    draft_per_card,
    kv_per_slot,
    split_layout_error,
)
from engine.models.qwen4exp.tensors import Category, FileTensor, LayerKind, TensorTable, from_gguf_cached

CPU_WORKERS = 16
"""One per core of the test machine's 7945HX (DESIGN.md, section 9): the count when the host is not read (the mock and
the reference)."""


_RULES: list[tuple[re.Pattern[str], SplitKind]] = [
    (re.compile(p), k)
    for p, k in [
        (r"blk\.\d+\.ffn_(gate|up)_exps\.weight", SplitKind.EXPERT_ROWS),
        (r"blk\.\d+\.ffn_down_exps\.weight", SplitKind.EXPERT_COLUMNS),
        (r"blk\.\d+\.ffn_gate_inp(_shexp)?\.weight", SplitKind.WHOLE),
        (r"blk\.\d+\.ffn_(gate|up)_shexp\.weight", SplitKind.ROWS),
        (r"blk\.\d+\.ffn_down_shexp\.weight", SplitKind.COLUMNS),
        (r"blk\.\d+\.(attn_output|ssm_out)\.weight", SplitKind.COLUMNS),
        (r"blk\.\d+\.(attn_q|attn_k|attn_v|attn_gate|attn_qkv)\.weight", SplitKind.ROWS),
        (r"blk\.\d+\.(attn_q_norm|attn_k_norm|ssm_norm)\.weight", SplitKind.WHOLE),
        (r"blk\.\d+\.ssm_(a|dt\.bias|alpha\.weight|beta\.weight|conv1d\.weight)", SplitKind.ROWS),
        (r"blk\.\d+\.indexer\..*", SplitKind.WHOLE),
        (r"blk\.\d+\.hc_(attn|ffn)_norm\.weight", SplitKind.WHOLE),
        (r"blk\.\d+\.hc_(attn|ffn)_(down|up|inject)\.weight", SplitKind.ROWS),
        (r"blk\.\d+\.ple_norm_.*", SplitKind.WHOLE),
        (r"blk\.\d+\.ple_(conv1d|key|value)\.weight", SplitKind.ROWS),
        (r"token_embd\.weight", SplitKind.COLUMNS),
        (r"output\.weight", SplitKind.ROWS),
        (r"output_hc_norm\.weight", SplitKind.WHOLE),
        (r"output_hc_(down|up)\.weight", SplitKind.ROWS),
        (r"per_layer_token_embd\.weight", SplitKind.FILE),
    ]
]


def backbone_split(name: str) -> SplitKind:
    """Placement for the Qwen models' shared, unpacked tensors. Raise KeyError for an unknown GGUF name."""
    for pattern, kind in _RULES:
        if pattern.fullmatch(name):
            return kind
    raise KeyError(f"no split rule for {name}")


def bytes_per_card(t: FileTensor, cards: int, split: Callable[[str], SplitKind]) -> int:
    """Device payload bytes for `t` on one of `cards`, outside the expert cache. `split` places unconverted matrices."""
    if t.category in (Category.EXPERTS, Category.EMBEDDING):
        return 0
    # Both native loaders convert these tensors before uploading. The ABI's split describes the file tensor.
    name = t.name.split(".", 2)[-1] if t.name.startswith("blk.") else t.name
    match name:
        case (
            "hc_attn_down.weight"
            | "hc_attn_down_inject.weight"
            | "hc_attn_inject.weight"
            | "hc_attn_up.weight"
            | "hc_ffn_down.weight"
            | "hc_ffn_down_inject.weight"
            | "hc_ffn_inject.weight"
            | "hc_ffn_up.weight"
            | "output_hc_down.weight"
            | "output_hc_up.weight"
            | "ffn_gate_inp.weight"
            | "ffn_gate_inp_shexp.weight"
            | "indexer.k_proj.weight"
            | "indexer.q_proj.weight"
            | "ple_key.weight"
            | "ple_value.weight"
        ):
            return BF16 * prod(t.shape)
        case "ssm_alpha.weight" | "ssm_beta.weight" | "ssm_beta_alpha.weight":
            return BF16 * prod(t.shape) // cards
        case (
            "attn_q_norm.weight"
            | "attn_k_norm.weight"
            | "hc_attn_norm.weight"
            | "hc_ffn_norm.weight"
            | "indexer.k_norm.weight"
            | "indexer.q_norm.weight"
            | "output_hc_norm.weight"
            | "ple_norm_conv.weight"
            | "ple_norm_key.weight"
            | "ple_norm_query.weight"
            | "ple_conv1d.weight"
            | "ssm_norm.weight"
        ):
            return F32 * prod(t.shape)
        case _:
            match split(t.name):
                case SplitKind.WHOLE:
                    return t.nbytes
                case SplitKind.ROWS | SplitKind.COLUMNS:
                    return -(-t.nbytes // cards)
                case _:
                    return 0


@lru_cache(maxsize=4)
def file_table(model: Path, table_cache: Path | None) -> TensorTable:
    """Read the GGUF tensor table for any shard of `model`; `table_cache` optionally retains it between starts."""
    return from_gguf_cached(model, table_cache)


def draft_dir(model: Path) -> Path | None:
    """The drafter's directory beside the model file: `dflash/` with DFlash 2's `model.safetensors` and `config.json`
    (MODEL_FILES.md, "The DFlash 2 drafter"), else `mtp/` with its manifest (MODEL_FILES.md, "The MTP layer"), else
    None. A `dflash/` that holds only the split layout (`dflash-manifest.json`) raises FileNotFoundError."""
    dflash = model.parent / "dflash"
    if all((dflash / name).is_file() for name in DFLASH_FILES):
        return dflash
    if (dflash / "dflash-manifest.json").is_file():
        raise split_layout_error(dflash)
    mtp = model.parent / "mtp"
    return mtp if (mtp / "mtp-manifest.json").is_file() else None


def vision_file(model: Path) -> Path | None:
    """The image encoder beside the model file: the one `mmproj-*.gguf` there (MODEL_FILES.md), else None."""
    found = sorted(model.parent.glob("mmproj-*.gguf"))
    return found[0] if len(found) == 1 else None


PROMPT_CHUNK = 4352
"""The rows of a prompt chunk the core sizes its buffers for (core/api/model.h, `prompt_chunk`)."""
FP16 = 2
BF16 = 2
F32 = 4
STAGED_LAYERS = 2
"""The layers of experts not cached that the prompt path stages on each card (model.cpp, `staging`)."""
STAGE_ALIGN = 256
"""The alignment of each matrix in staging (model.cpp, `align256`)."""


def _stage_bytes(table: TensorTable, layer: int, cards: int) -> int:
    """What one expert of the layer takes in a card's prompt staging: its gate, up and down, each aligned."""

    def size(name: str) -> int:
        nbytes = table.by_name()[f"blk.{layer}.ffn_{name}_exps.weight"].nbytes // table.experts_per_layer // cards
        return -(-nbytes // STAGE_ALIGN) * STAGE_ALIGN

    return 2 * size("gate") + size("down")


def _widths(table: TensorTable) -> tuple[int, int]:
    """One attention layer's K and V values per token, all heads, and its indexer key's values per token: the rows
    of the first attention layer's `attn_k` and `attn_v`, and of its `indexer.k_proj`."""
    names = table.by_name()
    layer = table.layer_kinds().index(LayerKind.ATTENTION)

    def rows(name: str) -> int:
        return names[f"blk.{layer}.{name}.weight"].shape[1]

    return rows("attn_k") + rows("attn_v"), rows("indexer.k_proj")


def _q8(values: int) -> int:
    """The bytes of `values` in the 8-bit KV."""
    per, nbytes = Q8_BLOCK
    return values // per * nbytes


def deltanet_state_bytes(table: TensorTable) -> int:
    """One DeltaNet layer's state (spec/MODEL_LAYER.md, 2.7): the conv's last `conv_kernel - 1` rows of q, k and v,
    and the recurrence, a state_size square for each value head."""
    a = table.architecture
    inner, state = _int(table, f"{a}.ssm.inner_size"), _int(table, f"{a}.ssm.state_size")
    conv_rows = (_int(table, f"{a}.ssm.conv_kernel") - 1) * (inner + 2 * _int(table, f"{a}.ssm.group_count") * state)
    recurrence = state * inner
    return (conv_rows + recurrence) * F32


def ple_history_bytes(table: TensorTable) -> int:
    """The PLE conv history of the layers that have one (spec/MODEL_IO.md): `conv_kernel - 1` steps of each n-gram
    position, a hyper-connection's width each."""
    a = table.architecture
    width = _int(table, f"{a}.hyper_connection.count") * _int(table, f"{a}.embedding_length")
    steps = (_int(table, f"{a}.ple.conv_kernel") - 1) * _int(table, f"{a}.ple.ngram_size")
    layers = len(cast("list[int]", table.field(f"{a}.ple.layers")))
    return layers * steps * width * F32


def _int(table: TensorTable, key: str) -> int:
    return int(cast("int", table.field(key)))


def model_memory(
    table: TensorTable,
    cards: int,
    shapes: dict[str, tuple[int, ...]],
    split_of: Callable[[str], SplitKind],
    working: Mapping[int, int],
    *,
    replicate_ple_history: bool = False,
) -> ModelMemory:
    """Bytes per card for `table` on one or two cards. `shapes` describes the drafter (empty for none);
    `split_of` returns each tensor's placement. `working` maps card count to fixed working bytes per card, excluding the
    reserve. With `replicate_ple_history`, each card reserves and checkpoints a full PLE history.
    Raise ValueError for an unsupported card count."""
    if cards not in (1, 2):
        raise ValueError(f"the engine runs on one or two cards, not {cards}")
    expert_total = table.bytes_of(Category.EXPERTS)
    experts = table.layers * table.experts_per_layer
    kinds = table.layer_kinds()
    attention = kinds.count(LayerKind.ATTENTION)
    kv_values, key_values = _widths(table)
    kv_cell = attention * _q8(kv_values)
    indexer_cell = attention * _q8(key_values)
    # The prompt path's fp16 K and V for each context token (prompt.cpp, `P.kh`, `P.vh`). Per pool token: each
    # attention layer's pooled indexer key in f32, one for each page (model.cpp, `L.pooled`), and one fp16 copy of
    # those keys split in two halves (prompt.cpp, `P.ikh`, `P.ikl`).
    fp16_kv = FP16 * kv_values
    pooled_key = F32 * key_values // PAGE_CELLS
    split_key = 2 * FP16 * key_values // PAGE_CELLS
    deltanet = kinds.count(LayerKind.DELTANET) * deltanet_state_bytes(table)
    ple_history = ple_history_bytes(table)
    checkpoint_bytes = deltanet + (cards if replicate_ple_history else 1) * ple_history
    draft_kv = numbers.DRAFT_WINDOW * _q8(draft_kv_cell(shapes, kv_values))
    draft_kv_planned = draft_kv // cards

    def working_of(o: PlanOptions, pool: int) -> int:
        """What the core holds beside the plan's rows, and the difference between its K and V and indexer keys and
        those rows: the plan counts a draft ring on each slot, and raw keys for each slot's whole context."""
        rows = min(PROMPT_CHUNK, o.context // 64 * 64)
        by_context = (rows + fp16_kv) * o.context // cards
        by_pool = (attention * pooled_key + split_key) * pool // cards
        drafter = o.slots * (kv_per_slot(shapes, o.context, cards) if o.draft else 0)
        return (
            by_context
            + by_pool
            + drafter
            - o.slots * draft_kv_planned
            - indexer_cell // cards * (o.slots * o.context - pool)
        )

    return ModelMemory(
        cards=cards,
        staging_per_uncached=STAGED_LAYERS * max(_stage_bytes(table, layer, cards) for layer in range(table.layers)),
        weights_per_card=sum(bytes_per_card(t, cards, split_of) for t in table.tensors),
        draft_per_card=draft_per_card(shapes, cards),
        working_per_card=CORE_RESERVE + working[cards],
        layers=table.layers,
        experts=experts,
        expert_bytes=expert_total // experts,
        kv_cell_per_card=kv_cell // cards,
        indexer_cell_per_card=indexer_cell // cards,
        state_per_card=checkpoint_bytes // cards,
        draft_kv_per_card=draft_kv // cards,
        resident_cells=numbers.RESIDENT_CELLS,
        kv_cell_host=kv_cell,
        draft_kv_host=draft_kv,
        checkpoint_bytes=checkpoint_bytes,
        max_context=numbers.MAX_YARN_SCALE * table.context_length,
        trained_context=table.context_length,
        ngram_bytes=sum(t.nbytes for t in table.tensors if split_of(t.name) is SplitKind.FILE),
        ngram_row_bytes=next(
            (t.nbytes // t.shape[-1] for t in table.tensors if split_of(t.name) is SplitKind.FILE and t.shape), 0
        ),
        working_of=working_of,
    )


def open_from_plan(
    table: TensorTable,
    options: PlanOptions,
    mp: MemoryPlan,
    split_of: Callable[[str], SplitKind],
    *,
    served: bool,
    draft: Path | None,
    deterministic: bool,
    cpu_workers: int,
) -> tuple[OpenConfig, MemoryPlan]:
    """Build the ABI config for `mp` and `options`. A served model supplies its tensor offsets and splits;
    the mock has none. `draft` is the optional drafter directory. `ENGINE_CPU_WORKERS` overrides `cpu_workers`."""
    tensors = (
        tuple(
            Tensor(t.name, t.ggml_type, t.shard - 1, t.offset, t.nbytes, t.shape, split_of(t.name), t.layer)
            for t in table.tensors
        )
        if served
        else ()
    )
    config = OpenConfig(
        shard_paths=tuple(str(p) for p in table.shard_paths),
        tensors=tensors,
        slots=options.slots,
        max_context=mp.options.context,
        pages=mp.pages,
        checkpoints=options.checkpoints,
        kv_resident_cells=mp.kv_resident_cells,
        experts_cached=mp.experts_cached,
        cpu_workers=int(os.environ.get("ENGINE_CPU_WORKERS", cpu_workers)),
        eos_ids=table.eos_ids,
        vocab_size=table.vocab,
        deterministic=deterministic,
        draft_dir=str(draft) if draft is not None else "",
        ngram_in_ram=options.ngram_in_ram,
        ngram_hugetlb=options.ngram_hugetlb,
        max_cards=mp.cards,
    )
    return config, mp
