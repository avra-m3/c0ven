"""Tensor placement, memory accounting and ABI config for models with the Qwen recurrent decoder layout."""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from math import prod
from pathlib import Path
from typing import cast

from engine.api.abi import MAX_CARDS
from engine.api.interface import CORE_RESERVE, PAGE_CELLS, OpenConfig, SplitKind, Tensor
from engine.gguf_files import first_shard
from engine.memory_plan import GIB, MIB, MemoryPlan, ModelMemory, PlanOptions, host_limit
from engine.models.qwen4exp import numbers
from engine.models.qwen4exp.draft import (
    Q8_BLOCK,
    draft_kv_cell,
    draft_per_card,
    embedded_mtp_layer,
    kv_per_slot,
    read_gguf_mtp,
    read_shapes,
)
from engine.models.qwen4exp.tensors import Category, FileTensor, LayerKind, TensorTable, from_gguf_cached
from engine.models.qwen_checkpoint import checkpoint, router_width
from engine.models.shared.dflash import DflashTensors, find_dflash_dir
from engine.models.shared.open_config import build_open_config
from engine.safetensors import is_safetensors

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
    """Read the native layout for a checkpoint or GGUF. `table_cache` optionally retains GGUF tables between starts."""
    return checkpoint(model).table if is_safetensors(model) else from_gguf_cached(model, table_cache)


def decoder_table(table: TensorTable) -> TensorTable:
    """Exclude trailing NextN blocks from `table`; raise ValueError for invalid counts or missing decoder layers."""
    arch = table.architecture
    total = table.fields.get(f"{arch}.block_count")
    nextn = table.fields.get(f"{arch}.nextn_predict_layers", 0)
    if type(total) is not int or type(nextn) is not int or not 0 <= nextn < total:
        raise ValueError(f"invalid block_count {total!r} or nextn_predict_layers {nextn!r}")
    layers = total - nextn
    found = {t.layer for t in table.tensors if t.layer >= 0}
    if any(i >= total for i in found) or sum(i < layers for i in found) != layers:
        raise ValueError(f"tensor layer numbers disagree with block_count {total} and nextn_predict_layers {nextn}")
    return replace(table, tensors=tuple(t for t in table.tensors if t.layer < layers))


def planning_cards(available: int) -> int:
    """Pass all available cards to the setup that chooses the tensor split. Zero means no cards were read."""
    return available


def _mtp_companion(model: Path) -> Path | None:
    root = model if model.is_dir() else model.parent
    exact = first_shard(root / f"mtp-{model.name}")
    if exact.is_file() and exact.suffix == ".gguf":
        return exact
    for directory in (root, root / "MTP", root / "mtp"):
        matches = {
            first_shard(file)
            for file in directory.glob("mtp*.gguf")
            if (file.name == "mtp.gguf" or file.name.startswith("mtp-")) and file.is_file()
        }
        if matches:
            return matches.pop() if len(matches) == 1 else None
    return None


def draft_dir(model: Path, table_cache: Path | None = None, *, cards: int = 2) -> Path | None:
    """Find the drafter for `model` on any card count. Prefer DFlash, then embedded MTP, a companion GGUF,
    then a raw MTP manifest. Return None if absent. `table_cache` optionally retains GGUF headers.
    Raise FileNotFoundError for a legacy DFlash layout. Model header and I/O errors propagate."""
    dflash = find_dflash_dir(model)
    if dflash is not None:
        return dflash
    if is_safetensors(model):
        source = checkpoint(model)
        if source.mtp:
            return source.path
    elif model.is_file() and embedded_mtp_layer(file_table(model, table_cache)) is not None:
        return model
    if companion := _mtp_companion(model):
        return companion
    mtp = (model if model.is_dir() else model.parent) / "mtp"
    return mtp if (mtp / "mtp-manifest.json").is_file() else None


def read_draft_shapes(
    draft: Path, model: Path | None, table_cache: Path | None = None
) -> tuple[dict[str, tuple[int, ...]], tuple[int, int] | None]:
    """Read drafter tensor shapes and optional per-expert MTP bytes. `draft` is a directory, the target index
    or a GGUF. `model` is required for a file. `table_cache` optionally retains GGUF headers. Raise ValueError
    for an incompatible companion. Manifest, header and I/O errors propagate."""
    if draft.is_file():
        if model is None:
            raise ValueError(f"{draft} is a file, not a drafter directory")
        raw = file_table(model, table_cache)
        if any(draft.samefile(p) for p in raw.shard_paths):
            if is_safetensors(model):
                source = checkpoint(model)
                if not source.mtp:
                    raise ValueError(f"{draft}: checkpoint has no MTP layer")
                return {t.name: t.shape for t in source.mtp}, None
            return read_gguf_mtp(raw)
        if is_safetensors(draft):
            raise ValueError(f"{draft}: not this checkpoint's MTP layer")
        return read_gguf_mtp(file_table(draft, table_cache), target=decoder_table(raw))
    return read_shapes(draft), None


def vision_file(model: Path) -> Path | None:
    """Return the embedded encoder's index or the only mmproj GGUF beside the model. None if absent or ambiguous."""
    if is_safetensors(model):
        source = checkpoint(model)
        return source.path if source.image else None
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


@dataclass(frozen=True, slots=True)
class Group:
    """One tensor-parallel group of 1 or 2 cards holding contiguous layers [l0, l1)."""

    g: int
    w: int
    devs: tuple[int, ...]
    l0: int
    l1: int


def default_group_widths(cards: int) -> tuple[int, ...]:
    """Pairs of 2 plus at most one single of 1."""
    out: list[int] = []
    n = cards
    while n > 0:
        w = 2 if n >= 2 else 1
        out.append(w)
        n -= w
    return tuple(out)


def parse_group_widths(spec: str, cards: int) -> tuple[int, ...]:
    """Parse ENGINE_GROUPS (e.g. '2,1' or '1,1') into widths of 1 or 2 summing to cards."""
    if not spec:
        return ()
    out: list[int] = []
    for raw in spec.split(","):
        part = raw.strip()
        if not part or not part.isdigit():
            raise ValueError(f'ENGINE_GROUPS: bad width in "{spec}"')
        w = int(part)
        if w not in (1, 2):
            raise ValueError(f"ENGINE_GROUPS: width {w} is not 1 or 2")
        out.append(w)
    if sum(out) != cards:
        raise ValueError(f'ENGINE_GROUPS="{spec}" sums to {sum(out)}, not {cards} cards')
    return tuple(out)


def _best_pairs(cards: int, need: int, mem: Sequence[int]) -> list[tuple[int, int]]:
    """Exact search for `need` disjoint pairs minimizing total within-pair VRAM difference."""
    best_imb: int | None = None
    best: list[tuple[int, int]] = []
    cur: list[tuple[int, int]] = []

    def search(mask: int, start: int, cur_imb: int) -> None:
        nonlocal best_imb, best
        if len(cur) == need:
            if best_imb is None or cur_imb < best_imb:
                best_imb = cur_imb
                best = list(cur)
            return
        rem = need - len(cur)
        free_cards = sum(1 for i in range(start, cards) if not (mask & (1 << i)))
        if free_cards < 2 * rem:
            return
        if best_imb is not None and cur_imb >= best_imb:
            return
        for a in range(start, cards):
            if mask & (1 << a):
                continue
            for b in range(a + 1, cards):
                if mask & (1 << b):
                    continue
                cur.append((a, b))
                search(mask | (1 << a) | (1 << b), a + 1, cur_imb + abs(mem[a] - mem[b]))
                cur.pop()

    search(0, 0, 0)
    best.sort()
    return best


def plan_groups(
    cards: int,
    vram: Sequence[int],
    nlayers: int,
    head_draft_bytes: int = 0,
    widths: Sequence[int] = (),
) -> tuple[Group, ...]:
    """Plan groups and weighted layer ranges [l0, l1) for 1..MAX_CARDS cards."""
    if not 1 <= cards <= MAX_CARDS:
        raise ValueError(f"plan_groups: card count {cards} out of range 1..{MAX_CARDS}")
    ws = tuple(widths) if widths else default_group_widths(cards)
    if any(w not in (1, 2) for w in ws):
        raise ValueError("plan_groups: group width must be 1 or 2")
    if sum(ws) != cards:
        raise ValueError("plan_groups: widths do not sum to cards")
    if nlayers < len(ws):
        raise ValueError("plan_groups: fewer layers than groups")

    have_mem = len(vram) >= cards and all(vram[i] > 0 for i in range(cards))
    mem = [vram[i] for i in range(cards)] if have_mem else [1] * cards

    npairs = sum(1 for w in ws if w == 2)
    pairs = _best_pairs(cards, npairs, mem)
    used = {d for pair in pairs for d in pair}
    singles = [i for i in range(cards) if i not in used]

    devs_by_g: list[tuple[int, ...]] = []
    pi = si = 0
    for w in ws:
        if w == 2:
            devs_by_g.append(pairs[pi])
            pi += 1
        else:
            devs_by_g.append((singles[si],))
            si += 1

    ng = len(ws)
    weights = [ws[g] * min(mem[d] for d in devs_by_g[g]) for g in range(ng)]
    if have_mem and head_draft_bytes > 0 and ng > 1:
        last = weights[-1]
        weights[-1] = last - head_draft_bytes if last > head_draft_bytes else max(1, last // 4)
    total_w = sum(weights)

    counts = [0] * ng
    rems = [0] * ng
    for g in range(ng):
        num = nlayers * weights[g]
        c, r = divmod(num, total_w)
        if c == 0:
            c, r = 1, 0
        counts[g] = c
        rems[g] = r
    assigned = sum(counts)
    while assigned < nlayers:
        pick = max(range(ng), key=lambda g: rems[g])
        counts[pick] += 1
        rems[pick] = 0
        assigned += 1
    while assigned > nlayers:
        candidates = [g for g in range(ng) if counts[g] > 1]
        pick = min(candidates, key=lambda g: rems[g])
        counts[pick] -= 1
        rems[pick] = total_w
        assigned -= 1

    groups: list[Group] = []
    cur_l = 0
    for g in range(ng):
        groups.append(Group(g=g, w=ws[g], devs=devs_by_g[g], l0=cur_l, l1=cur_l + counts[g]))
        cur_l += counts[g]
    return tuple(groups)


def page_classes_of(groups: Sequence[Group]) -> int:
    """Maximum group width (1 or 2): the KV page pool's class count."""
    return max((grp.w for grp in groups), default=1)


def _group_of_card(groups: tuple[Group, ...], cards: int) -> list[Group]:
    by_dev: list[Group | None] = [None] * cards
    for grp in groups:
        for d in grp.devs:
            by_dev[d] = grp
    return [grp for grp in by_dev if grp is not None]


def model_memory(
    table: TensorTable,
    cards: int,
    shapes: dict[str, tuple[int, ...]],
    split_of: Callable[[str], SplitKind],
    working: Mapping[int, int],
    *,
    working_experts: int = 512,
    card_vram: Sequence[int] = (),
    widths: Sequence[int] = (),
    replicate_ple_history: bool = False,
    dflash_attention_input: bool = False,
    mtp_expert_bytes: tuple[int, int] | None = None,
    resident_block_bytes: int = 0,
) -> ModelMemory:
    """Bytes per card for `table` on 1..MAX_CARDS cards. One or two cards in a single group hold every layer; more
    cards (or an ENGINE_GROUPS override) split layers into asymmetric groups of width 1 or 2. `shapes` describes the
    drafter (empty for none); `split_of` returns each tensor's placement. `working` maps group width (1 or 2) to
    fixed working bytes per card at `working_experts` rows per router, excluding the reserve.
    With `replicate_ple_history`, each card reserves and checkpoints a full PLE history.
    With dflash_attention_input, the drafter taps the mixer after each configured target layer.
    A positive `resident_block_bytes` enables full KV residency for a single group and gives the VM block size
    for its expert cache. Raise ValueError for an unsupported card count or incompatible router."""
    if not 1 <= cards <= MAX_CARDS:
        raise ValueError(f"the engine runs on 1 to {MAX_CARDS} cards, not {cards}")
    arch = table.architecture
    used = table.field(f"{arch}.expert_used_count")
    width = table.field(f"{arch}.embedding_length")
    count = router_width(table.field(f"{arch}.expert_count"), used, table.layers)
    for tensor in table.tensors:
        if tensor.name.endswith(".ffn_gate_inp.weight") and tensor.shape != (width, count):
            raise ValueError(f"{tensor.name} disagrees with embedding_length or expert_count")
        if tensor.category is Category.EXPERTS and (len(tensor.shape) != 3 or tensor.shape[-1] != count):
            raise ValueError(f"{tensor.name} disagrees with expert_count")
    head = 0
    if any(name.startswith("mtp.") for name in shapes):
        router = shapes.get("mtp.layers.0.mlp.gate.weight", ())
        if len(router) != 2 or router[1] != width:
            raise ValueError(f"MTP needs a router of embedding width {width}; the head gives {router}")
        head = router_width(router[0], used, 1)
    # Extra prompt logits, count/base/cursor, two tile lists and three maps per layer beyond the reference budget.
    extra = max(0, count - working_experts) * ((PROMPT_CHUNK + 3 + 3 * table.layers) * F32 + 2 * 16)
    # The target and MTP share STEP_MAX_ROWS of decode logits.
    extra += max(0, max(count, head) - working_experts) * 16 * F32
    expert_total = table.bytes_of(Category.EXPERTS)
    experts = table.layers * count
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
    gdn_state = deltanet_state_bytes(table)
    ple_state = ple_history_bytes(table)
    draft_kv = numbers.DRAFT_WINDOW * _q8(draft_kv_cell(shapes, kv_values))

    widths_use = tuple(widths) if widths else parse_group_widths(os.environ.get("ENGINE_GROUPS", ""), cards)
    # The core discounts only the output matrix and the drafter when it divides the layers.
    head_draft = table.by_name()["output.weight"].nbytes + (
        (1536 * MIB if "fc.weight" in shapes else 2048 * MIB) if shapes else 0
    )
    groups = plan_groups(cards, card_vram, table.layers, head_draft, widths_use)
    vocab_bytes = 0
    if isinstance(shapes, DflashTensors) and shapes.ids:
        if shapes.ids[-1] >= table.vocab:
            raise ValueError("draft-vocab.u32 contains an ID outside the target vocabulary")
        vocab_bytes = 4 * len(shapes.ids)
    df = shapes.geometry if isinstance(shapes, DflashTensors) else None
    if df is not None:
        df.check_cards(groups[-1].w)
        if df.selector_rank and df.selector_vocab != table.vocab:
            raise ValueError("DFlash 2 candidate selector vocabulary mismatch")
        if df.embd != table.field(f"{table.architecture}.embedding_length") or df.mask >= table.vocab:
            raise ValueError("DFlash 2 hidden_size or mask_token_id is incompatible with this target")
        if df.targets[-1] + int(dflash_attention_input) >= table.layers:
            raise ValueError("DFlash 2 target_layer_ids exceed the decoder's readouts")

    def draft_working(o: PlanOptions, rows: int, w: int, *, last: bool) -> int:
        if not o.draft or not last:
            return 0
        ring = o.slots * kv_per_slot(shapes, o.context, w)
        if df is None:
            return ring
        scratch = df.step_bytes(w)
        # Flash-Next captures layer means before the PLE scratch is free. Qwen4 can reuse it.
        reused = (2 * F32 + FP16) * df.embd if dflash_attention_input else 0
        scratch += rows * max(0, 2 * df.features - reused)
        scratch += rows * F32 * max(0, 2 * (df.kv_heads // w) * df.dim - df.embd)
        return ring + scratch

    # Each rank holding layer 1 keeps the full history, even when the group splits its weights.
    ple_copies = cards if replicate_ple_history else sum(g.w for g in groups if g.l0 <= 1 < g.l1)
    checkpoint_bytes = kinds.count(LayerKind.DELTANET) * gdn_state + ple_copies * ple_state

    if len(groups) == 1:
        draft_kv_planned = draft_kv // cards
        slot_bytes = [_stage_bytes(table, layer, cards) for layer in range(table.layers)]
        # share_cards backs each layer separately. Its expert slots use the same aligned matrices as staging.
        block = resident_block_bytes
        full_cache = 0
        if block > 0:
            for size in slot_bytes:
                layer_bytes = size * table.experts_per_layer
                full_cache += -(-layer_bytes // block) * block

        def working_of(o: PlanOptions, pool: int) -> int:
            """What the core holds beside the plan's rows, and the difference between its K and V and indexer keys and
            those rows: the plan counts a draft ring on each slot, and raw keys for each slot's whole context."""
            rows = min(PROMPT_CHUNK, o.context // 64 * 64)
            by_context = (rows + fp16_kv) * o.context // cards
            by_pool = (attention * pooled_key + split_key) * pool // cards
            drafter = draft_working(o, rows, cards, last=True)
            return (
                by_context
                + by_pool
                + drafter
                - o.slots * draft_kv_planned
                - indexer_cell // cards * (o.slots * o.context - pool)
            )

        return ModelMemory(
            cards=cards,
            staging_per_uncached=STAGED_LAYERS * max(slot_bytes),
            resident_expert_bytes=full_cache,
            weights_per_card=sum(bytes_per_card(t, cards, split_of) for t in table.tensors),
            draft_per_card=draft_per_card(shapes, cards, mtp_expert_bytes=mtp_expert_bytes),
            working_per_card=CORE_RESERVE + working[cards] + extra,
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
            draft_host=df.selector_host_bytes + vocab_bytes if df else 0,
            host_kv_only_if_streamed=True,
            checkpoint_bytes=checkpoint_bytes,
            max_context=numbers.MAX_YARN_SCALE * table.context_length,
            trained_context=table.context_length,
            ngram_bytes=sum(t.nbytes for t in table.tensors if split_of(t.name) is SplitKind.FILE),
            ngram_row_bytes=next(
                (t.nbytes // t.shape[-1] for t in table.tensors if split_of(t.name) is SplitKind.FILE and t.shape), 0
            ),
            working_of=working_of,
        )

    by_card = _group_of_card(groups, cards)
    last_g = len(groups) - 1
    card_weights: list[int] = []
    card_draft: list[int] = []
    card_working: list[int] = []
    card_staging: list[int] = []
    card_attn: list[int] = []
    card_gdn: list[int] = []
    for grp in by_card:
        w = grp.w
        is_last = grp.g == last_g
        w_bytes = 0
        for t in table.tensors:
            if t.layer >= 0:
                if grp.l0 <= t.layer < grp.l1:
                    w_bytes += bytes_per_card(t, w, split_of)
            elif (t.category is Category.HEAD and is_last) or (t.category is Category.EMBEDDING and grp.g == 0):
                w_bytes += bytes_per_card(t, w, split_of)
        card_weights.append(w_bytes)
        card_draft.append(draft_per_card(shapes, w, mtp_expert_bytes=mtp_expert_bytes) if is_last else 0)
        card_working.append(CORE_RESERVE + working[w] + extra)
        card_staging.append(STAGED_LAYERS * max(_stage_bytes(table, layer, w) for layer in range(grp.l0, grp.l1)))
        card_attn.append(sum(1 for layer in range(grp.l0, grp.l1) if kinds[layer] is LayerKind.ATTENTION))
        card_gdn.append(sum(1 for layer in range(grp.l0, grp.l1) if kinds[layer] is LayerKind.DELTANET))

    def card_reserve_of(o: PlanOptions) -> tuple[int, ...]:
        out: list[int] = []
        for d, grp in enumerate(by_card):
            w = grp.w
            is_last = grp.g == last_g
            holds_ple = grp.l0 <= 1 < grp.l1
            g_kv = card_attn[d] * _q8(kv_values) // w
            g_idx = card_attn[d] * _q8(key_values) // w
            ple_reserve = ple_state if replicate_ple_history or holds_ple else 0
            g_state = card_gdn[d] * gdn_state // w + ple_reserve
            g_dkv = draft_kv // w if is_last else 0
            out.append(g_kv * min(o.context, numbers.RESIDENT_CELLS) + g_idx * o.context + g_state + g_dkv)
        return tuple(out)

    def card_working_of(o: PlanOptions, pool: int) -> tuple[int, ...]:
        rows = min(PROMPT_CHUNK, o.context // 64 * 64)
        out: list[int] = []
        for d, grp in enumerate(by_card):
            w = grp.w
            is_last = grp.g == last_g
            g_idx = card_attn[d] * _q8(key_values) // w
            by_context = (rows + fp16_kv) * o.context // w
            by_pool = (card_attn[d] * pooled_key + split_key) * pool // w
            drafter = draft_working(o, rows, w, last=is_last)
            g_dkv_planned = draft_kv // w if is_last else 0
            out.append(by_context + by_pool + drafter - o.slots * g_dkv_planned - g_idx * (o.slots * o.context - pool))
        return tuple(out)

    return ModelMemory(
        cards=cards,
        staging_per_uncached=max(card_staging),
        weights_per_card=max(card_weights),
        draft_per_card=max(card_draft),
        working_per_card=max(card_working),
        layers=table.layers,
        experts=experts,
        expert_bytes=expert_total // experts,
        kv_cell_per_card=kv_cell // cards,
        indexer_cell_per_card=indexer_cell // cards,
        state_per_card=checkpoint_bytes // cards,
        draft_kv_per_card=draft_kv // groups[-1].w,
        resident_cells=numbers.RESIDENT_CELLS,
        kv_cell_host=kv_cell,
        draft_kv_host=draft_kv,
        draft_host=df.selector_host_bytes + vocab_bytes if df else 0,
        host_kv_only_if_streamed=True,
        checkpoint_bytes=checkpoint_bytes,
        max_context=numbers.MAX_YARN_SCALE * table.context_length,
        trained_context=table.context_length,
        ngram_bytes=sum(t.nbytes for t in table.tensors if split_of(t.name) is SplitKind.FILE),
        ngram_row_bytes=next(
            (t.nbytes // t.shape[-1] for t in table.tensors if split_of(t.name) is SplitKind.FILE and t.shape), 0
        ),
        card_weights=tuple(card_weights),
        groups=tuple(grp.devs for grp in groups),
        group_layers=tuple((grp.l0, grp.l1) for grp in groups),
        card_draft=tuple(card_draft),
        card_working=tuple(card_working),
        card_working_of=card_working_of,
        card_reserve_of=card_reserve_of,
        card_staging_per_uncached=tuple(card_staging),
        page_classes=page_classes_of(groups),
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
    the mock has none. `draft` is the optional drafter path. `ENGINE_CPU_WORKERS` overrides `cpu_workers`."""
    tensors = (
        tuple(
            Tensor(t.name, t.ggml_type, t.shard - 1, t.offset, t.nbytes, t.shape, split_of(t.name), t.layer)
            for t in table.tensors
        )
        if served
        else ()
    )
    limit = host_limit(mp.options) if options.hugetlb_pool is not None else None
    config = build_open_config(
        mp,
        shard_paths=tuple(str(p) for p in table.shard_paths),
        tensors=tensors,
        eos_ids=table.eos_ids,
        vocab_size=table.vocab,
        deterministic=deterministic,
        cpu_workers=cpu_workers,
        ordinary_host_limit=limit,
        draft_dir=str(draft) if draft is not None else "",
        vision_budget=GIB,
    )
    if served and table.shard_paths and is_safetensors(table.shard_paths[0]):
        config = replace(config, prepare=checkpoint(table.shard_paths[0]).prepare)
    return config, mp
