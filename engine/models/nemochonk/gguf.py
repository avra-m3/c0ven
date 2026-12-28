"""Nano GGUF: bind stacked GGML tensors to the loader's logical planes before card splitting."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import gguf

from engine.gguf_files import SHARD, first_shard, shard_identity, shard_paths
from engine.safetensors import Tensor

_GLOBAL = {
    "token_embd.weight": "tok_embeddings.weight",
    "output.weight": "output.weight",
    "output_norm.weight": "norm.weight",
    "hc_head_read.weight": "wide_residual_readout.read_logit",
}
_NEXT = {
    "nextn.eh_proj.weight": "mtp_linear.weight",
    "nextn.enorm.weight": "mtp_norm_e.weight",
    "nextn.hnorm.weight": "mtp_norm_h.weight",
    "nextn.shared_head_norm.weight": "mtp_norm.weight",
}
_LAYER = {
    "attn_norm.weight": "attention_norm.weight",
    "ffn_norm.weight": "ffn_norm.weight",
    "attn_q.weight": "attention.wq.weight",
    "attn_k.weight": "attention.wk.weight",
    "attn_v.weight": "attention.wv.weight",
    "attn_output.weight": "attention.wo.weight",
    "attn_gate.weight": "attention.wo_gate.weight",
    "ssm_a.weight": "attention.decay.A_log",
    "ssm_dt.bias": "attention.decay.dt_bias",
    "ssm_norm.weight": "attention.o_norm.weight",
    "ssm_beta.weight": "attention.w_beta.weight",
    "ssm_alpha.weight": "attention.w_decay.weight",
    "indexer.attn_q_b.weight": "attention.indexer.wq_b.weight",
    "indexer.attn_k.weight": "attention.indexer.wk.weight",
    "indexer.proj.weight": "attention.indexer.weights_proj.weight",
    "indexer.k_norm.bias": "attention.indexer.k_norm.bias",
    "indexer.k_norm.weight": "attention.indexer.k_norm.weight",
    "indexer.q_norm.bias": "attention.indexer.q_input_norm.bias",
    "indexer.q_norm.weight": "attention.indexer.q_input_norm.weight",
    "ffn_up.weight": "ffn.ffn.w1.weight",
    "ffn_down.weight": "ffn.ffn.w2.weight",
    "ffn_gate_inp.weight": "gate.weight",
    "ffn_pre_exp_norm.weight": "shortcut_moe_pre_norm.weight",
    "ffn_routed_norm.weight": "routed_expert_norm.weight",
    "ffn_latent_down.weight": "routed_expert_down_proj.weight",
    "ffn_latent_up.weight": "routed_expert_up_proj.weight",
    "ffn_up_shexp.weight": "shared_experts.w1.weight",
    "ffn_down_shexp.weight": "shared_experts.w2.weight",
    "exp_probs_b.bias": "router_biases",
    "hc_moe_read.weight": "shortcut_moe_reader.read_logit",
    "hc_attn_read.weight": "attention_connection.reader.read_logit",
    "hc_attn_write.weight": "attention_connection.writer.write_logit",
    "hc_attn_mix.weight": "attention_connection.writer.discount.retention_logit",
    "hc_ffn_read.weight": "ffn_connection.reader.read_logit",
    "hc_ffn_write.weight": "ffn_connection.writer.write_logit",
    "hc_ffn_mix.weight": "ffn_connection.writer.discount.retention_logit",
}


@dataclass(frozen=True, slots=True)
class Header:
    """Ordered GGUF paths, physical tensors, training context in tokens and presence of a NextN block."""

    paths: tuple[Path, ...]
    tensors: tuple[Tensor, ...]
    context: int
    nextn: bool


def _check(fields: dict[str, object], pattern: str) -> tuple[int, bool]:
    blocks = re.findall(r"[M*][-E]?", pattern)
    nextn = "nemochonk.nextn_predict_layers" in fields
    if nextn:
        blocks.append("*E")
    required: dict[str, object] = {
        "embedding_length": 3072,
        "vocab_size": 262144,
        "block_count": len(blocks),
        "feed_forward_length": [12288 if "-" in b else 0 for b in blocks],
        "attention.head_count": 16,
        "attention.head_count_kv": [int("*" in b) for b in blocks],
        "attention.layer_norm_rms_epsilon": 1e-5,
        "attention.layer_norm_epsilon": 1e-6,
        "attention.key_length": 256,
        "attention.value_length": 256,
        "expert_count": 512,
        "expert_used_count": 10,
        "expert_shared_count": 1,
        "expert_feed_forward_length": [4096 if "E" in b else 0 for b in blocks],
        "expert_weights_scale": 3.16,
        "expert_weights_norm": True,
        "expert_gating_func": 2,
        "moe_latent_size": 768,
        "attention.indexer.head_count": 4,
        "attention.indexer.key_length": 128,
        "attention.indexer.top_k": 2048,
        "ssm.conv_kernel": 4,
        "ssm.group_count": 24,
        "ssm.state_size": 128,
        "ssm.time_step_rank": 24,
        "ssm.inner_size": 1536,
        "router_bias_space": "score",
        "hyper_connection.count": 3,
    }
    if nextn:
        required["nextn_predict_layers"] = 1
    if fields.get("general.architecture") != "nemochonk" or "nemochonk.ssm.decay_min" in fields:
        raise ValueError("unsupported Nano GGUF architecture or decay")
    for key, want in required.items():
        got = fields.get(f"nemochonk.{key}")
        if isinstance(want, float) and isinstance(got, float) and math.isclose(want, got, rel_tol=1e-7):
            continue
        if type(want) is not type(got) or got != want:
            raise ValueError(f"unsupported Nano GGUF: {key}")
    context = fields.get("nemochonk.context_length")
    if type(context) is not int or context < 131072:
        raise ValueError("unsupported Nano GGUF: context_length")
    return context, nextn


# Cache only the compact table, not the vocabulary, tensor maps or open files.
@lru_cache(maxsize=2)
def _headers(paths: tuple[Path, ...], identity: str, pattern: str) -> Header:
    tensors: dict[str, Tensor] = {}
    fields: dict[str, object] = {}
    for shard, path in enumerate(paths):
        reader = gguf.GGUFReader(path)
        if not shard:
            fields = {k: f.contents() for k, f in reader.fields.items() if k.startswith(("nemochonk.", "general."))}
        for t in reader.tensors:
            shape = tuple(reversed([int(x) for x in t.shape]))
            while len(shape) > 1 and shape[0] == 1:
                shape = shape[1:]
            if t.name in tensors:
                raise ValueError(f"duplicate tensor: {t.name}")
            tensors[t.name] = Tensor(t.name, t.tensor_type.name, shape, shard, int(t.data_offset), int(t.n_bytes))
        del reader
    context, nextn = _check(fields, pattern)
    return Header(paths, tuple(tensors.values()), context, nextn)


def _read(model: Path, pattern: str) -> Header:
    paths = shard_paths(model)
    return _headers(paths, shard_identity(paths), pattern)


def gguf_draft(model: Path, pattern: str) -> Path | None:
    """Return the first GGUF shard with embedded NextN or its matching mtp- sibling, else None.
    Raise OSError on I/O or ValueError for metadata incompatible with the Nano layer pattern."""
    first = first_shard(model)
    if _read(first, pattern).nextn:
        return first
    names = [first.name]
    if match := SHARD.fullmatch(first.name):
        names.insert(0, f"{match['stem']}.gguf")
    for name in names:
        companion = first.with_name("mtp-" + name)
        if companion.is_file() and _read(companion, pattern).nextn:
            return companion
    return None


def logical_tensors(header: Header, pattern: str, *, draft: bool, base: int) -> list[Tensor]:
    """Bind header to the operation pattern. Return target or draft planes with shard numbers offset by base.
    Raise ValueError for incompatible types, roles or expert shapes. Plane sizes are after unpacking."""
    layers = [i for i, tag in enumerate(pattern) if tag in "M*"]
    result: list[Tensor] = []
    for t in header.tensors:
        shard = base + t.shard
        shape = t.shape
        if t.name in _GLOBAL:
            if draft:
                continue
            name = _GLOBAL[t.name]
        else:
            match = re.fullmatch(r"blk\.(\d+)\.(.+)", t.name)
            if not match or (block := int(match[1])) >= len(layers) + header.nextn:
                raise ValueError(f"unexpected Nano GGUF tensor: {t.name}")
            if (block == len(layers)) != draft:
                continue
            part = match[2]
            if draft:
                prefix = "mtp_layers.0."
            else:
                layer = layers[block]
                # A dense FFN owns a separate schedule entry. A shortcut MoE shares its mixer's entry.
                if pattern.startswith("-", layer + 1) and part.startswith(("ffn_", "hc_ffn_")):
                    layer += 1
                prefix = f"layers.{layer}."
            if part in ("ffn_up_exps.weight", "ffn_down_exps.weight"):
                up = part == "ffn_up_exps.weight"
                rows, cols = (4096, 768) if up else (768, 4096)
                if t.dtype != "MXFP4" or shape != (512, rows, cols):
                    raise ValueError(f"{t.name}: expected 512 GGML MXFP4 experts")
                codes, scales = rows * cols // 2, rows * cols // 32
                for eid in range(512):
                    name = f"{prefix}experts.{eid}.w{1 if up else 2}.weight"
                    offset = t.offset + eid * (codes + scales)
                    result.append(Tensor(name, "U8", (rows, cols // 2), shard, offset, codes))
                    result.append(Tensor(name + "_scale", "U8", (rows, cols // 32), shard, offset + codes, scales))
                continue
            if part == "ssm_conv1d.weight":
                if shape != (16896, 4) or t.dtype not in ("F32", "F16", "BF16"):
                    raise ValueError(f"{t.name}: invalid GDP convolution")
                offset = t.offset
                for tag, rows in (("q", 3072), ("k", 9216), ("v", 4608)):
                    name = f"{prefix}attention.{tag}_conv1d.weight"
                    result.append(Tensor(name, "BF16", (rows, 4), shard, offset, rows * 8))
                    offset += rows * 4 * (4 if t.dtype == "F32" else 2)
                continue
            if part in ("hc_attn_mix.weight", "hc_ffn_mix.weight"):
                if shape != (3, 3):
                    raise ValueError(f"{t.name}: invalid residual mix")
                shape = (3,)
            if draft and part in _NEXT:
                name = _NEXT[part]
            elif part in _LAYER:
                name = prefix + _LAYER[part]
            else:
                raise ValueError(f"unexpected Nano GGUF tensor: {t.name}")
        f32 = name.endswith(".router_biases")
        if (f32 and t.dtype != "F32") or t.dtype not in ("F32", "F16", "BF16", "Q8_0"):
            raise ValueError(f"{t.name}: unsupported Nano GGUF type {t.dtype}")
        result.append(
            Tensor(name, "F32" if f32 else "BF16", shape, shard, t.offset, math.prod(shape) * (4 if f32 else 2))
        )
    return result


def gguf_planes(model: Path, pattern: str, draft: Path | None) -> tuple[tuple[Path, ...], tuple[Tensor, ...], int]:
    """Return ordered shards, logical planes and training context in tokens. The draft is a GGUF path or None.
    Offsets identify the source range. Sizes and splits describe the data after conversion.
    Raise ValueError for incompatible files, OSError on I/O."""
    target = _read(model, pattern)
    paths = target.paths
    context = target.context
    tensors = logical_tensors(target, pattern, draft=False, base=0)
    if draft is not None:
        first = first_shard(draft)
        embedded = any(first.samefile(path) for path in paths)
        head = target if embedded else _read(first, pattern)
        context = min(context, head.context)
        if not head.nextn:
            raise ValueError(f"{draft}: no Nano MTP layer")
        tensors.extend(logical_tensors(head, pattern, draft=True, base=0 if embedded else len(paths)))
        if not embedded:
            paths += head.paths
    return paths, tuple(tensors), context
