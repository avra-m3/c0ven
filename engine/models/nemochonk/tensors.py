"""Nano tensors in the layout split between cards, plus any skipped safetensors weights."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from engine.models.nemochonk.gguf import gguf_draft, gguf_planes
from engine.models.shared.banks import BankLayout, ExpertBank
from engine.safetensors import Index, Tensor, index_path, is_safetensors, read_headers, read_index, read_json

LAYER_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
# The target and MTP use the same attention kernels (core/models/nemochonk/weights.cpp).
_DSA = {
    "n_heads": 4,
    "head_dim": 128,
    "topk": 2048,
    "norm_eps": 1e-6,
    "rope_head_dim": 0,
    "match_nope": True,
    "ssmax_scaling": False,
}
_NANO: dict[str, Any] = {
    "dim": 3072,
    "norm_eps": 1e-5,
    "hidden_dim": 12288,
    "vocab_size": 262144,
    "tied_embeddings": False,
    "unemb_logits_in_fp32": True,
    "n_layers": 72,
    "n_heads": 16,
    "n_kv_heads": 1,
    "head_dim": 256,
    "nope": "nope",
    "ragged_attention": None,
    "softmax_tanh_gating": None,
    "llama_4_scaling": None,
    "ssmax_scaling": False,
    "lerope": False,
    "kv_sharing": None,
    "q_lora_rank": None,
    "kv_lora_rank": None,
    "qk_rope_head_dim": None,
    "qk_nope_head_dim": None,
    "v_head_dim": None,
    "hybrid_layer_pattern": LAYER_PATTERN,
    "layer_naming_convention": "megatron",
    "ffn_type": "squared_relu",
    "squared_relu_tanh_clamp_scale": 16.0,
    "moe": {
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "num_expert_groups": 1,
        "num_expert_groups_per_tok": 1,
        "route_every_n": 1,
        "first_k_dense_replace": 0,
        "num_shared_experts": 1,
        "expert_latent_dim": 768,
        "expert_hidden_dim": 4096,
        "expert_latent_rms_norm": True,
        "shortcut_moe_pos1": True,
        "experts_fake_quant": "mxfp4",
        "use_load_balancing_bias": True,
        "routed_scale": 3.16,
        "router_bias_space": "score",
        "renorm_strategy": "NORMALIZED_SIGMOID",
    },
    "gdp": {
        "n_qk_heads": 24,
        "n_v_heads": 24,
        "qk_head_dim": 128,
        "v_head_dim": 64,
        "conv_kernel_size": 4,
        "num_householder": 3,
        "output_gate": "mamba2",
        "decay": {"activation": "softplus", "lower_bound": None},
    },
    "dsa": {**_DSA, "sharing": ",".join("full" if tag == "*" else "off" for tag in LAYER_PATTERN)},
    "residual": {
        "residual_discount": None,
        "wide_residual": {"num_residuals": 3, "wide_embedding": False, "retention": {"max_forget": 0.1}},
    },
    "converted": {"PackMxfp4RoutedExperts": True},
    "quantization": {
        "qformat_weight": "fp8_e4m3",
        "qscheme_weight": "BLOCK",
        "block_size_in": 32,
        "block_size_out": 1,
        "use_ue8m0_for_qscales": True,
        "quantize_attn_projections": True,
        "quantize_indexer_q_projection": True,
    },
}
_DRAFT: dict[str, Any] = {
    "mtp": {
        "n_layers": 1,
        "depth": 3,
        "target_activation_layers": "-1",
        "norm_strategy": "megatron",
        "is_moe": True,
        "shortcut_moe": True,
        "dspark": None,
        "nope": "nope",
        "ragged_attention": None,
        "dsa": {**_DSA, "sharing": None},
    }
}


@dataclass(frozen=True, slots=True)
class FileTensor(Tensor):
    """Tensor, role, file layer (-1 outside text layers) and whether its bytes need storage.
    GGUF shapes and sizes describe the unpacked layout; offsets are for planning, not direct reads."""

    role: str
    layer: int
    loaded: bool


@dataclass(frozen=True, slots=True)
class TensorTable:
    """Paths indexed by FileTensor.shard, logical tensors and the parameters used to plan this checkpoint."""

    shard_paths: tuple[Path, ...]
    tensors: tuple[FileTensor, ...]
    params: dict[str, Any]


def bank_layout(table: TensorTable, *, mtp: bool = False) -> BankLayout:
    """Return the checked table's target schedule, with a separate NextN bank if mtp.
    The mixer preceding each E supplies the checkpoint layer. Raise ValueError for an invalid schedule.
    """
    pattern = table.params["hybrid_layer_pattern"]
    moe = table.params["moe"]
    latent = moe["expert_latent_dim"]

    def bank(key: int, layer: int) -> ExpertBank:
        return ExpertBank(
            key, layer, moe["num_experts"], moe["num_experts_per_tok"], latent, moe["expert_hidden_dim"], latent
        )

    positions = tuple(i for i, tag in enumerate(pattern) if tag == "E")
    target = tuple(bank(i - 1, i - 1) for i in positions)
    cuts = (0, *(i + 1 for i in positions[:-1]), len(pattern))
    return BankLayout(target, cuts, (bank(len(pattern), 0),) if mtp else ())


def _check(actual: dict[str, Any], expected: dict[str, Any], prefix: str = "") -> None:
    for key, want in expected.items():
        got = actual.get(key)
        if key not in actual or type(got) is not type(want):
            raise ValueError(f"unsupported Nano parameter: {prefix}{key}")
        if isinstance(want, dict):
            _check(cast(dict[str, Any], got), cast(dict[str, Any], want), f"{prefix}{key}.")
        elif got != want:
            raise ValueError(f"unsupported Nano parameter: {prefix}{key}")


def _check_shape(params: dict[str, Any]) -> None:
    # The two card halves must each fill complete activation and draft head work groups.
    for key, multiple, minimum in (("hidden_dim", 256, 256), ("vocab_size", 64, 1256)):
        size = params.get(key)
        if type(size) is not int or size % multiple or not minimum <= size <= _NANO[key]:
            raise ValueError(f"unsupported Nano parameter: {key}")
    pattern = params.get("hybrid_layer_pattern")
    if (
        not isinstance(pattern, str)
        or sorted(pattern) != sorted(LAYER_PATTERN)
        or pattern[0] == "-"
        or "--" in pattern
        or any(tag == "E" and (not i or pattern[i - 1] not in "M*") for i, tag in enumerate(pattern))
    ):
        raise ValueError("unsupported Nano parameter: hybrid_layer_pattern")
    sharing = ",".join("full" if tag == "*" else "off" for tag in pattern)
    required = dict(_NANO, dsa={**_DSA, "sharing": sharing}, hybrid_layer_pattern=pattern)
    del required["hidden_dim"], required["vocab_size"]
    _check(params, required)


def _checkpoint(model: Path, *, draft: bool = False) -> tuple[Index, dict[str, Any]]:
    root = model if model.is_dir() else model.parent
    params = read_json(root / "params.json")
    _check_shape(params)
    if draft:
        _check(params, _DRAFT)
    for prefix in ("", "mtp.") if draft else ("",):
        dsa = (params["mtp"] if prefix else params)["dsa"]
        for flag in ("fp8_indexer", "fp8_kv_cache"):
            if type(dsa.get(flag, False)) is not bool:
                raise ValueError(f"unsupported Nano parameter: {prefix}dsa.{flag}")
    context = params.get("max_position_embeddings")
    if type(context) is not int or not 0 < context < 2**32:
        raise ValueError("max_position_embeddings must be a positive integer")
    return read_index(model), params


def recognize(model: Path) -> bool:
    """True for a Nano directory, index or indexed shard with matching params. Unreadable inputs return False."""
    try:
        _checkpoint(model)
    except ValueError, OSError:
        return False
    return True


def indexed_family(model: Path) -> str:
    """Return the setup key for an indexed Nano directory, index or shard. Reject other parameters."""
    if not recognize(model):
        raise ValueError(f"unsupported safetensors checkpoint: {model}")
    return "nemochonk"


def _classify(
    params: dict[str, Any], headers: tuple[Tensor, ...], draft: bool = False, *, gguf: bool = False
) -> tuple[FileTensor, ...]:
    remaining = {t.name: t for t in headers}
    if len(remaining) != len(headers):
        raise ValueError("duplicate Nano tensor")
    classified: dict[str, FileTensor] = {}
    dim = params["dim"]
    residuals = params["residual"]["wide_residual"]["num_residuals"]
    block = params["quantization"]["block_size_in"]

    def add(name: str, *shape: int, dtype: str = "BF16", kind: str = "") -> None:
        parts = name.split(".")
        layer = int(parts[1]) if parts[0] == "layers" else -1
        role = "text." + (kind or parts[2 if layer >= 0 else 0])
        if name.startswith("mtp_"):
            role = "mtp." + (kind or "other")
        t = remaining.pop(name, None)
        if t is None:
            raise ValueError(f"missing Nano tensor: {name}")
        if t.dtype != dtype or t.shape != shape:
            raise ValueError(f"{name}: expected {dtype} {shape}, got {t.dtype} {t.shape}")
        # The loader consumes projection scales in scratch; the BF16 indexer needs no scale.
        loaded = kind != "fp8.qscale_weight"
        classified[name] = FileTensor(name, dtype, t.shape, t.shard, t.offset, t.nbytes, role, layer, loaded)

    def pair(base: str, rows: int, cols: int, *, packed: bool = False) -> None:
        if packed:
            add(f"{base}.weight", rows, cols // 2, dtype="U8", kind="mxfp4.weight")
            add(f"{base}.weight_scale", rows, cols // block, dtype="U8", kind="mxfp4.weight_scale")
        else:
            add(f"{base}.weight", rows, cols, kind="projection" if gguf else "fp8.weight")
            if not gguf:
                add(f"{base}.qscale_weight", rows, cols // block, dtype="F32", kind="fp8.qscale_weight")

    def connection(base: str) -> None:
        for key in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"):
            add(f"{base}_connection.{key}", residuals)

    def gdp(base: str) -> None:
        g = params["gdp"]
        q = g["n_qk_heads"] * g["qk_head_dim"]
        v = g["n_v_heads"] * g["v_head_dim"]
        h = g["num_householder"]
        for key, width in (("q", q), ("k", q * h), ("v", v * h)):
            add(f"{base}.w{key}.weight", width, dim)
            add(f"{base}.{key}_conv1d.weight", width, g["conv_kernel_size"])
        add(f"{base}.decay.A_log", g["n_v_heads"])
        add(f"{base}.decay.dt_bias", g["n_v_heads"])
        add(f"{base}.w_beta.weight", g["n_v_heads"] * h, dim)
        add(f"{base}.w_decay.weight", g["n_v_heads"], dim)
        add(f"{base}.o_norm.weight", v)
        add(f"{base}.wo_gate.weight", v, dim)
        add(f"{base}.wo.weight", dim, v)

    def attention(base: str) -> None:
        q = params["n_heads"] * params["head_dim"]
        kv = params["n_kv_heads"] * params["head_dim"]
        dsa = params["dsa"]
        width = dsa["head_dim"]
        pair(f"{base}.wq", q, dim)
        pair(f"{base}.wk", kv, dim)
        pair(f"{base}.wv", kv, dim)
        pair(f"{base}.wo", dim, q)
        pair(f"{base}.indexer.wq_b", width * dsa["n_heads"], dim)
        add(f"{base}.indexer.wk.weight", width, dim)
        add(f"{base}.indexer.weights_proj.weight", dsa["n_heads"], dim)
        for key in ("weight", "bias"):
            add(f"{base}.indexer.k_norm.{key}", width)
            add(f"{base}.indexer.q_input_norm.{key}", dim)

    def experts(base: str) -> None:
        moe = params["moe"]
        count = moe["num_experts"]
        latent = moe["expert_latent_dim"]
        hidden = moe["expert_hidden_dim"]
        add(f"{base}.gate.weight", count, dim)
        add(f"{base}.router_biases", count, dtype="F32")
        add(f"{base}.shortcut_moe_pre_norm.weight", dim)
        add(f"{base}.routed_expert_norm.weight", latent)
        add(f"{base}.routed_expert_down_proj.weight", latent, dim)
        add(f"{base}.routed_expert_up_proj.weight", dim, latent)
        pair(f"{base}.shared_experts.w1", hidden, dim)
        pair(f"{base}.shared_experts.w2", dim, hidden)
        for expert in range(count):
            pair(f"{base}.experts.{expert}.w1", hidden, latent, packed=True)
            pair(f"{base}.experts.{expert}.w2", latent, hidden, packed=True)

    add("tok_embeddings.weight", params["vocab_size"], dim)
    add("output.weight", params["vocab_size"], dim)
    add("norm.weight", dim)
    add("wide_residual_readout.read_logit", residuals)
    for i, tag in enumerate(params["hybrid_layer_pattern"]):
        # Shortcut MoE and its FFN connection use the preceding attention layer's file number.
        base = f"layers.{i - (tag == 'E')}"
        branch = "attention" if tag in "M*" else "ffn"
        add(f"{base}.{branch}_norm.weight", dim)
        connection(f"{base}.{branch}")
        if tag == "M":
            gdp(f"{base}.attention")
        elif tag == "*":
            attention(f"{base}.attention")
        elif tag == "E":
            add(f"{base}.shortcut_moe_reader.read_logit", residuals)
            experts(base)
        else:
            pair(f"{base}.ffn.ffn.w1", params["hidden_dim"], dim)
            pair(f"{base}.ffn.ffn.w2", dim, params["hidden_dim"])

    if draft:
        pair("mtp_linear", dim, 2 * dim)
        for norm in ("mtp_norm_e", "mtp_norm_h", "mtp_norm", "mtp_layers.0.attention_norm", "mtp_layers.0.ffn_norm"):
            add(f"{norm}.weight", dim)
        attention("mtp_layers.0.attention")
        experts("mtp_layers.0")

    for name, t in remaining.items():
        if name.startswith(("vision_", "patch_merger.", "pre_mm_projector_norm.")):
            role = "vision"
        elif not draft and name.startswith("mtp_"):
            base, _, field = name.rpartition(".")
            if t.dtype == "U8":
                role = f"mtp.mxfp4.{field}"
            elif field == "qscale_weight" or (field == "weight" and base + ".qscale_weight" in remaining):
                role = f"mtp.fp8.{field}"
            else:
                role = "mtp.other"
        else:
            raise ValueError(f"unexpected Nano tensor: {name}")
        classified[name] = FileTensor(name, t.dtype, t.shape, t.shard, t.offset, t.nbytes, role, -1, False)
    return tuple(classified[t.name] for t in headers)


def same_checkpoint(model: Path, draft: Path) -> bool:
    """Whether draft names the target directory, its index or one of its indexed shards.
    Raise OSError or ValueError for an unreadable or invalid target index."""
    root = model if model.is_dir() else model.parent
    if draft.is_dir():
        return root.resolve() == draft.resolve()
    if root.resolve() != draft.parent.resolve():
        return False
    if draft.name == index_path(model).name:
        return True
    return any(draft.name == path.name for path in read_index(model).shard_paths)


def read_table(model: Path, *, draft: bool | Path = False) -> TensorTable:
    """Read safetensors or GGUF. A true draft selects automatic MTP; a path names the checkpoint or companion.
    Raise ValueError for invalid or incomplete requested weights, OSError on I/O."""
    if not is_safetensors(model):
        head = draft if isinstance(draft, Path) else gguf_draft(model, LAYER_PATTERN) if draft else None
        if draft and not head:
            raise ValueError("no Nano MTP layer")
        paths, headers, context = gguf_planes(model, LAYER_PATTERN, head)
        params = {**_NANO, "max_position_embeddings": context}
        return TensorTable(paths, _classify(params, headers, bool(draft), gguf=True), params)
    if isinstance(draft, Path):
        if not same_checkpoint(model, draft):
            raise ValueError("Nano requires the same checkpoint for target and draft")
        draft = True
    index, params = _checkpoint(model, draft=draft)
    return TensorTable(index.shard_paths, _classify(params, read_headers(index), draft), params)
