"""Tensor placement, memory accounting and ABI config for models with the Qwen recurrent decoder layout."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import lru_cache
from math import lcm, prod
from pathlib import Path
from typing import cast

import gguf

from engine.api.abi import MAX_CARDS
from engine.api.interface import CORE_RESERVE, PAGE_CELLS, OpenConfig, SplitKind, Tensor
from engine.gguf_files import first_shard
from engine.memory_plan import GIB, MIB, SSD_HOST_FLOOR, MemoryPlan, ModelMemory, PlanOptions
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
from engine.models.shared.banks import BankLayout, ExpertBank
from engine.models.shared.dflash import DflashTensors, find_dflash_dir
from engine.models.shared.groups import Group, group_of_card, page_classes_of, plan_groups, rank_widths
from engine.models.shared.open_config import TensorView, build_open_config
from engine.safetensors import is_safetensors

CPU_WORKERS = 16
"""One per core of the test machine's 7945HX (DESIGN.md, section 9): the count when the host is not read (the mock and
the reference)."""


def family(architecture: str, embedding_length: object) -> str:
    """Return the implementation name; reject a non-integer width for the shared GGUF identifier."""
    if architecture == "qwen4exp" and embedding_length is not None:
        if type(embedding_length) is not int:
            raise ValueError("qwen4exp.embedding_length is not an integer")
        if embedding_length == 2048:
            return "qwen4"
    return architecture


_GLOBAL_SPLITS = {
    "token_embd.weight": SplitKind.COLUMNS,
    "output.weight": SplitKind.ROWS,
    "output_hc_norm.weight": SplitKind.WHOLE,
    "output_hc_down.weight": SplitKind.ROWS,
    "output_hc_up.weight": SplitKind.ROWS,
    "per_layer_token_embd.weight": SplitKind.FILE,
}

_BLOCK_SPLITS = {
    "ffn_gate_exps.weight": SplitKind.EXPERT_ROWS,
    "ffn_up_exps.weight": SplitKind.EXPERT_ROWS,
    "ffn_down_exps.weight": SplitKind.EXPERT_COLUMNS,
    "ffn_gate_inp.weight": SplitKind.WHOLE,
    "ffn_gate_inp_shexp.weight": SplitKind.WHOLE,
    "ffn_gate_shexp.weight": SplitKind.ROWS,
    "ffn_up_shexp.weight": SplitKind.ROWS,
    "ffn_down_shexp.weight": SplitKind.COLUMNS,
    "attn_output.weight": SplitKind.COLUMNS,
    "attn_q.weight": SplitKind.ROWS,
    "attn_k.weight": SplitKind.ROWS,
    "attn_v.weight": SplitKind.ROWS,
    "attn_gate.weight": SplitKind.ROWS,
    "attn_qkv.weight": SplitKind.ROWS,
    "attn_q_norm.weight": SplitKind.WHOLE,
    "attn_k_norm.weight": SplitKind.WHOLE,
    "ssm_out.weight": SplitKind.COLUMNS,
    "ssm_norm.weight": SplitKind.WHOLE,
    "ssm_a": SplitKind.ROWS,
    "ssm_dt.bias": SplitKind.ROWS,
    "ssm_alpha.weight": SplitKind.ROWS,
    "ssm_beta.weight": SplitKind.ROWS,
    "ssm_conv1d.weight": SplitKind.ROWS,
    "hc_attn_norm.weight": SplitKind.WHOLE,
    "hc_ffn_norm.weight": SplitKind.WHOLE,
    "hc_attn_down.weight": SplitKind.ROWS,
    "hc_attn_up.weight": SplitKind.ROWS,
    "hc_attn_inject.weight": SplitKind.ROWS,
    "hc_ffn_down.weight": SplitKind.ROWS,
    "hc_ffn_up.weight": SplitKind.ROWS,
    "hc_ffn_inject.weight": SplitKind.ROWS,
    "ple_conv1d.weight": SplitKind.ROWS,
    "ple_key.weight": SplitKind.ROWS,
    "ple_value.weight": SplitKind.ROWS,
}


def backbone_split(name: str) -> SplitKind:
    """Placement for the Qwen models' shared, unpacked tensors. Raise KeyError for an unknown GGUF name."""
    # A placement visits the entire tensor table. Do one lookup per layer suffix rather
    # than matching the block number over and over for unrelated projections.
    parts = name.split(".", 2)
    if len(parts) == 3 and parts[0] == "blk" and parts[1].isdecimal():
        suffix = parts[2]
        kind = _BLOCK_SPLITS.get(suffix)
        if kind is None and suffix.startswith(("indexer.", "ple_norm_")) and "\n" not in suffix:
            return SplitKind.WHOLE
    else:
        kind = _GLOBAL_SPLITS.get(name)
    if kind is None:
        raise KeyError(f"no split rule for {name}")
    return kind


def bytes_per_card(t: FileTensor, cards: int, split: Callable[[str], SplitKind]) -> int:
    """Device payload bytes for `t` on one of `cards`, outside the expert cache. `split` places unconverted matrices."""
    if t.category in (Category.EXPERTS, Category.EMBEDDING):
        return 0
    suffix = t.name.split(".", 2)[-1] if t.name.startswith("blk.") else t.name
    return _uploaded(t, cards, split(t.name), suffix)


def _uploaded(t: FileTensor, cards: int, kind: SplitKind, name: str) -> int:
    # Both native loaders convert these tensors before uploading. The ABI's split describes the file tensor.
    if name in {
        "hc_attn_down.weight",
        "hc_attn_down_inject.weight",
        "hc_attn_inject.weight",
        "hc_attn_up.weight",
        "hc_ffn_down.weight",
        "hc_ffn_down_inject.weight",
        "hc_ffn_inject.weight",
        "hc_ffn_up.weight",
        "output_hc_down.weight",
        "output_hc_up.weight",
        "ffn_gate_inp.weight",
        "ffn_gate_inp_shexp.weight",
        "indexer.k_proj.weight",
        "indexer.q_proj.weight",
        "ple_key.weight",
        "ple_value.weight",
    }:
        return BF16 * prod(t.shape)
    if name in {"ssm_alpha.weight", "ssm_beta.weight", "ssm_beta_alpha.weight"}:
        return BF16 * prod(t.shape) // cards
    if name in {
        "attn_q_norm.weight",
        "attn_k_norm.weight",
        "hc_attn_norm.weight",
        "hc_ffn_norm.weight",
        "indexer.k_norm.weight",
        "indexer.q_norm.weight",
        "output_hc_norm.weight",
        "ple_norm_conv.weight",
        "ple_norm_key.weight",
        "ple_norm_query.weight",
        "ple_conv1d.weight",
        "ssm_norm.weight",
    }:
        return F32 * prod(t.shape)
    if kind is SplitKind.WHOLE:
        return t.nbytes
    if kind in (SplitKind.ROWS, SplitKind.COLUMNS):
        return -(-t.nbytes // cards)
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
"""The layers of experts not cached that the prompt path stages on each card (kv_share.cpp, `staging`)."""
STAGE_ALIGN = 256
"""The alignment of each matrix in staging (align.h, `align256`)."""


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


MemorySizer = Callable[..., ModelMemory]


def memory_sizer(
    table: TensorTable,
    cards: int,
    shapes: dict[str, tuple[int, ...]],
    split_of: Callable[[str], SplitKind],
    working: Mapping[int, int],
    *,
    working_experts: int = 512,
    kv_tail_claims: int = 2,
    card_vram: Sequence[int] = (),
    widths: Sequence[int] = (),
    devices: tuple[tuple[int, ...], ...] = (),
    max_slots: int | None = None,
    dflash_attention_input: bool = False,
    mtp_expert_bytes: tuple[int, int] | None = None,
) -> MemorySizer:
    """Prepare a function of (equal, spread_keys) for `table` on 1..MAX_CARDS cards.
    A single group of one or two cards holds every layer. More cards (or an ENGINE_GROUPS override) split
    layers into groups of width 1 or 2. `shapes` describes the drafter (empty for none); `split_of` returns
    each tensor's placement. `working` maps group width to fixed working bytes per card at `working_experts`
    rows per router, excluding the reserve.
    Resolve the topology, tensor placement and bank sizes once per target. Discard the sizing function after
    comparing cuts: equal forces symmetric widths, spread_keys lets an uneven pair skew recurrent states.
    Each verifier row needs `kv_tail_claims` pages beyond its indexer selection and read-ahead.
    With dflash_attention_input, the drafter taps the mixer after each configured target layer.
    Raise ValueError for an unsupported card count or incompatible router."""
    if not 1 <= cards <= MAX_CARDS:
        raise ValueError(f"the engine runs on 1 to {MAX_CARDS} cards, not {cards}")
    kinds = table.layer_kinds()
    layers = len(kinds)
    arch = table.architecture
    used = table.field(f"{arch}.expert_used_count")
    width = _int(table, f"{arch}.embedding_length")
    hidden = _int(table, f"{arch}.expert_feed_forward_length")
    count = router_width(table.field(f"{arch}.expert_count"), used, layers)
    assert isinstance(used, int)  # checked by router_width
    by_name = table.by_name()
    target = tuple(ExpertBank(i, i, count, used, width, hidden, width) for i in range(layers))
    for bank in target:
        prefix = f"blk.{bank.layer}.ffn_"
        for suffix, expected in (
            ("gate_inp", (bank.inputs, bank.experts)),
            ("gate_exps", (bank.inputs, bank.hidden, bank.experts)),
            ("up_exps", (bank.inputs, bank.hidden, bank.experts)),
            ("down_exps", (bank.hidden, bank.outputs, bank.experts)),
        ):
            name = prefix + suffix + ".weight"
            if name not in by_name or by_name[name].shape != expected:
                raise ValueError(f"{name} disagrees with embedding_length, expert width or expert_count")
    draft_banks: tuple[ExpertBank, ...] = ()
    head = 0
    if any(name.startswith("mtp.") for name in shapes):
        router = shapes.get("mtp.layers.0.mlp.gate.weight", ())
        if len(router) != 2 or router[1] != width:
            raise ValueError(f"MTP needs a router of embedding width {width}; the head gives {router}")
        head = router_width(router[0], used, 1)
        ff, _ = shapes["mtp.layers.0.mlp.shared_expert.gate_proj.weight"]
        draft_banks = (ExpertBank(layers, 0, head, used, width, ff, width),)
    banks = BankLayout(target, tuple(range(layers + 1)), draft_banks)
    # Extra prompt logits, count/base/cursor, two tile lists and three maps per layer beyond the reference budget.
    extra = max(0, count - working_experts) * ((PROMPT_CHUNK + 3 + 3 * layers) * F32 + 2 * 16)
    # The target and MTP share STEP_MAX_ROWS of decode logits.
    extra += max(0, max(count, head) - working_experts) * 16 * F32
    # Each rank stages at most one expert during prompt. Decode can borrow one lease per row and route.
    bank_bytes = tuple(
        sum(by_name[f"blk.{layer}.ffn_{matrix}_exps.weight"].nbytes for matrix in ("gate", "up", "down"))
        for layer in range(layers)
    )
    host_sizes = tuple(size // count for size in bank_bytes)
    # Three unaligned O_DIRECT spans, one promotion slot and two banks of swap pieces.
    disk_slot = -(-max(host_sizes) // 4096) * 4096 + 6 * 4096
    disk_ring = (max(16 * used, cards) + 1 + 2 * 64) * disk_slot
    attention = kinds.count(LayerKind.ATTENTION)
    first = kinds.index(LayerKind.ATTENTION)
    kv_values = sum(by_name[f"blk.{first}.attn_{key}.weight"].shape[1] for key in ("k", "v"))
    key_values = by_name[f"blk.{first}.indexer.k_proj.weight"].shape[1]
    kv_cell = attention * _q8(kv_values)
    # kvs_row_claims in qwen-family/card.h: 512 indexed pages and 32 ahead, for up to 8 rows of a slot.
    min_stream_pages = 8 * (512 + kv_tail_claims + 32) + 1
    indexer_cell = attention * _q8(key_values)
    # Each attention layer's pooled indexer key in f32, one for each page (weights.cpp, `L.pooled`), and one fp16 copy
    # of those keys split in two halves (prompt_products.cpp, `P.ikh`, `P.ikl`).
    pooled_key = F32 * key_values // PAGE_CELLS
    split_key = 2 * FP16 * key_values // PAGE_CELLS
    gdn_state = deltanet_state_bytes(table)
    ple_state = ple_history_bytes(table)
    draft_kv = numbers.DRAFT_WINDOW * _q8(draft_kv_cell(shapes, kv_values))

    # The core discounts only the output matrix and the drafter when it divides the layers.
    head_draft = by_name["output.weight"].nbytes + (
        (1536 * MIB if "fc.weight" in shapes else 2048 * MIB) if shapes else 0
    )
    groups = plan_groups(cards, card_vram, layers, head_draft, widths, devices=devices)
    last = groups[-1]
    vocab = table.vocab
    vocab_bytes = 0
    if isinstance(shapes, DflashTensors) and shapes.ids:
        if shapes.ids[-1] >= vocab:
            raise ValueError("draft-vocab.u32 contains an ID outside the target vocabulary")
        vocab_bytes = 4 * len(shapes.ids)
    df = shapes.geometry if isinstance(shapes, DflashTensors) else None
    if df is not None:
        df.check_cards(last.w)
        if df.selector_rank and df.selector_vocab != vocab:
            raise ValueError("DFlash 2 candidate selector vocabulary mismatch")
        if df.embd != table.field(f"{table.architecture}.embedding_length") or df.mask >= vocab:
            raise ValueError("DFlash 2 hidden_size or mask_token_id is incompatible with this target")
        if df.targets[-1] + int(dflash_attention_input) >= layers:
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
    def history(grp: Group) -> int:
        return ple_state if grp.l0 <= 1 < grp.l1 else 0

    checkpoint_bytes = kinds.count(LayerKind.DELTANET) * gdn_state + sum(g.w * history(g) for g in groups)

    def staged(layer: int, w: int, channels: int = 0) -> int:
        # Prompt staging aligns gate, up and down separately on every rank.
        def aligned(matrix: str) -> int:
            size = (
                by_name[f"blk.{layer}.ffn_{matrix}_exps.weight"].nbytes // count * (channels or hidden // w) // hidden
            )
            return -(-size // STAGE_ALIGN) * STAGE_ALIGN

        return 2 * aligned("gate") + aligned("down")

    slots = tuple(staged(i, grp.w) for grp in groups for i in range(grp.l0, grp.l1))
    attn = [kinds[grp.l0 : grp.l1].count(LayerKind.ATTENTION) for grp in groups]
    keys = [attn[grp.g] * _q8(key_values) // grp.w for grp in groups]
    draft_bytes = draft_per_card(shapes, last.w, mtp_expert_bytes=mtp_expert_bytes)
    draft_ring = draft_kv // last.w

    # Resolve placement once per tensor, not once per group and again
    # for file-backed weights. Global output tensors belong to the final group;
    # token embeddings stay on the host and experts have their own budget.
    owner = [g for g in groups for _ in range(g.l0, g.l1)] if len(groups) > 1 else []

    # Keep the uncut byte lengths for the projections that may move. Round each
    # tensor separately when cutting it, as the native loader does.
    shared_sizes: list[list[int]] = [[] for _ in groups]
    recurrent_sizes: list[list[int]] = [[] for _ in groups]
    weights = [0] * len(groups)
    files: list[FileTensor] = []
    output = 0
    for t in table.tensors:
        kind = split_of(t.name)
        if kind is SplitKind.FILE:
            files.append(t)
            continue
        if kind in (SplitKind.EXPERT_ROWS, SplitKind.EXPERT_COLUMNS) or t.name == "token_embd.weight":
            continue
        parts = t.name.split(".", 2)
        suffix = parts[2] if len(parts) == 3 else t.name
        layer = int(parts[1]) if len(parts) == 3 else -1
        g = owner[layer] if owner and layer >= 0 else last
        weights[g.g] += _uploaded(t, g.w, kind, suffix)
        if g.w == 1:
            continue
        if t.name == "output.weight":
            output = _uploaded(t, 1, kind, suffix)
        elif suffix in {"ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"}:
            shared_sizes[g.g].append(_uploaded(t, 1, kind, suffix))
        elif (
            layer >= 0
            and kinds[layer] == LayerKind.DELTANET
            and (suffix.startswith("attn_") or (suffix.startswith("ssm_") and suffix != "ssm_norm.weight"))
        ):
            recurrent_sizes[g.g].append(_uploaded(t, 1, kind, suffix))
    fixed = [CORE_RESERVE + working[grp.w] + extra for grp in groups]

    # The prompt products take tiles of 64 rows. Every down projection must also
    # start on a quantization block, including the shared branch.
    def tile(grp: Group) -> int:
        return lcm(
            64,
            *(
                gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType(by_name[f"blk.{i}.ffn_down_{kind}.weight"].ggml_type)][
                    0
                ]
                for i in range(grp.l0, grp.l1)
                for kind in ("exps", "shexp")
            ),
        )

    keys_total = _int(table, f"{arch}.ssm.group_count")
    costs = [weights[g.g] + fixed[g.g] + (draft_bytes if g == last else 0) for g in groups]
    tiles = [tile(g) if g.w == 2 else 64 for g in groups]

    def working_bytes(o: PlanOptions, pool: int, grp: Group = last) -> int:
        rows = min(PROMPT_CHUNK if o.prompt_chunk is None else o.prompt_chunk, o.context // 64 * 64)
        # One page per indexer block. Both FP16 head rows and the chunk's row count keep the spans
        # 256-byte aligned (scratch_layout.h).
        blocks = -(-(o.context // PAGE_CELLS) // grp.w)
        by_context = max(F32 * rows * blocks, FP16 * kv_values * o.context // grp.w)
        by_pool = (attn[grp.g] * pooled_key + split_key) * pool // grp.w
        drafter = draft_working(o, rows, grp.w, last=grp is last)
        # The plan already counts a draft ring per slot and raw index keys for each slot's whole context.
        planned = o.slots * (draft_ring if grp is last else 0) + keys[grp.g] * (o.slots * o.context - pool)
        return by_context + by_pool + drafter - planned

    kv = [attn[grp.g] * _q8(kv_values) // grp.w for grp in groups]

    def fixed_state(grp: Group) -> int:
        state = kinds[grp.l0 : grp.l1].count(LayerKind.DELTANET) * gdn_state // grp.w
        return state + history(grp) + (draft_ring if grp is last else 0)

    states = [fixed_state(grp) for grp in groups]

    def size(equal: bool, spread_keys: bool, ff_cuts: Sequence[int] = ()) -> ModelMemory:
        ranks = rank_widths(
            groups,
            () if equal else card_vram,
            costs,
            hidden,
            tiles,
            keys=keys_total,
            key_tile=2,
            spread_keys=spread_keys,
            vocab=vocab,
            ff_cuts=ff_cuts,
        )
        grouped = len(groups) > 1 or bool(ranks)
        by_card = group_of_card(groups, cards) if grouped else []
        rank_slots: tuple[tuple[int, ...], ...] = ()
        adjusted: list[int] = [weights[g.g] for g in by_card]
        if ranks:
            # Match stage_rank in expert_budget.h. A zero width uses the default split.
            ranks = tuple(replace(r, stage_peer=bool(r.ff and 2 * r.ff != hidden)) for r in ranks)
            rank_slots = tuple(
                tuple(staged(i, g.w, ranks[d].ff) for d in g.devs) for g in groups for i in range(g.l0, g.l1)
            )

            def price(g: Group, lengths: Sequence[int], width0: int, total: int) -> None:
                if not width0 or 2 * width0 == total:
                    return
                left, right = g.devs
                for whole in lengths:
                    adjusted[left] += whole * width0 // total - whole // 2
                    adjusted[right] += whole * (total - width0) // total - whole // 2

            for g in groups:
                rank = ranks[g.devs[0]]
                price(g, shared_sizes[g.g], rank.ff, hidden)
                price(g, recurrent_sizes[g.g], rank.keys, keys_total)
            price(last, (output,), ranks[last.devs[0]].vocab, vocab)

        def card_working_of(o: PlanOptions, pool: int) -> tuple[int, ...]:
            sizes = [working_bytes(o, pool, grp) for grp in by_card]
            if ranks:
                rows = min(PROMPT_CHUNK if o.prompt_chunk is None else o.prompt_chunk, o.context // 64 * 64)
                # Each rank uses its own shared expert but needs room for the wider of
                # its cached and staged products. A single card already holds both.
                for d, rank in enumerate(ranks):
                    if not rank.ff:
                        continue
                    extra_ff = rank.ff - hidden // 2
                    sizes[d] += rows * (
                        abs(extra_ff) * 2 * used
                        + max(0, extra_ff) * 10
                        + max(0, rank.keys - keys_total // 2) * _int(table, f"{arch}.ssm.state_size") * 64
                    ) + 16 * 4 * max(0, rank.vocab - vocab // 2)
            return tuple(sizes)

        def card_reserve_of(o: PlanOptions) -> tuple[int, ...]:
            cells = min(o.context, numbers.RESIDENT_CELLS)
            out = [kv[g.g] * cells + keys[g.g] * o.context + states[g.g] for g in by_card]
            if ranks:
                for d, g in enumerate(by_card):
                    if ranks[d].keys:
                        recurrent = kinds[g.l0 : g.l1].count(LayerKind.DELTANET) * gdn_state
                        out[d] += recurrent * ranks[d].keys // keys_total - recurrent // g.w
            return tuple(out)

        def stage_slot(d: int, group: Group) -> int:
            if not ranks:
                return max(slots[group.l0 : group.l1])
            idx = group.devs.index(d)
            if ranks[d].stage_peer:
                idx = 1 - idx
            return max(row[idx] for row in rank_slots[group.l0 : group.l1])

        return ModelMemory(
            cards=cards,
            # A prompt tile needs 64 tokens and the indexer reads four-token blocks.
            min_context=64,
            context_multiple=4,
            max_slots=max_slots,
            staging_per_uncached=STAGED_LAYERS * max(slots),
            weights_per_card=max(adjusted or weights),
            draft_per_card=draft_bytes,
            working_per_card=max(fixed),
            banks=banks,
            expert_bytes=sum(bank_bytes) // banks.offsets[-1],
            layer_expert_bytes=host_sizes,
            uniform_cache=True,
            ssd_tier=True,
            ssd_headroom=SSD_HOST_FLOOR,
            ssd_staging_ring=disk_ring,
            kv_cell_per_card=kv_cell // cards,
            indexer_cell_per_card=indexer_cell // cards,
            state_per_card=checkpoint_bytes // cards,
            draft_kv_per_card=draft_ring,
            resident_cells=numbers.RESIDENT_CELLS,
            min_stream_pages=min_stream_pages,
            kv_cell_host=kv_cell,
            draft_kv_host=0,
            draft_host=df.selector_host_bytes + vocab_bytes if df else 0,
            draft_codebooks=df.codebook_bytes if df else 0,
            host_kv_only_if_streamed=True,
            checkpoint_bytes=checkpoint_bytes,
            max_context=numbers.MAX_YARN_SCALE * table.context_length,
            trained_context=table.context_length,
            ngram_bytes=sum(t.nbytes for t in files),
            ngram_row_bytes=next((t.nbytes // t.shape[-1] for t in files if t.shape), 0),
            cache_slot_bytes=() if ranks else slots,
            ranks=ranks,
            rank_slot_bytes=rank_slots,
            working_of=None if grouped else working_bytes,
            card_kv_cell=tuple(kv[grp.g] for grp in by_card),
            card_weights=tuple(adjusted),
            groups=tuple(grp.devs for grp in groups) if grouped else (),
            group_layers=tuple((grp.l0, grp.l1) for grp in groups) if grouped else (),
            card_draft=tuple(draft_bytes if grp is last else 0 for grp in by_card),
            card_working=tuple(fixed[grp.g] for grp in by_card),
            card_working_of=card_working_of if grouped else None,
            card_reserve_of=card_reserve_of if grouped else None,
            card_staging_per_uncached=tuple(STAGED_LAYERS * stage_slot(d, g) for d, g in enumerate(by_card)),
            page_classes=page_classes_of(groups) if grouped else 0,
        )

    return size


def open_from_plan(
    table: TensorTable,
    options: PlanOptions,
    mp: MemoryPlan,
    split_of: Callable[[str], SplitKind],
    *,
    replan: Callable[[PlanOptions], MemoryPlan],
    served: bool,
    draft: Path | None,
    deterministic: bool,
    cpu_workers: int,
) -> tuple[OpenConfig, MemoryPlan]:
    """Build the ABI config for `mp` and `options`. A served model supplies its tensor offsets and splits;
    the mock has none. `replan` retains only the metadata needed to size new targets.
    `draft` is the optional drafter path. `ENGINE_CPU_WORKERS` overrides `cpu_workers`."""

    def inspect() -> tuple[Tensor, ...]:
        return tuple(
            Tensor(t.name, t.ggml_type, t.shard - 1, t.offset, t.nbytes, t.shape, split_of(t.name), t.layer)
            for t in table.tensors
        )

    limit = mp.ordinary_host_limit if options.hugetlb_pool is not None else None
    config = build_open_config(
        mp,
        shard_paths=tuple(str(p) for p in table.shard_paths),
        tensors=TensorView(inspect) if served else (),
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
    return replace(config, replan=replan), mp
