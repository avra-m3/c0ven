"""Project Qwen Transformers checkpoints onto the split and storage rules of the native Qwen kernels."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from pathlib import Path
from typing import Any, cast

import numpy as np

from engine.api.interface import OpenConfig
from engine.gguf_files import shard_identity
from engine.models.qwen4exp.tensors import TOKEN_IDS, FileTensor, TensorTable, from_gguf
from engine.models.qwen_vision import VisionShape
from engine.models.shared.open_config import TensorView
from engine.models.shared.packing import Array, Fields, Kind, Weight, bf16_chunks, cached_files, mapped, write_gguf
from engine.safetensors import Index, Tensor, checkpoint_files, index_path, read_headers, read_index, read_json

_BASE = "model.language_model."
_PLE = _BASE + "layers.1.ple.ple_embedding."
_TOKENS = {
    "<|im_start|>": 248045,
    "<|im_end|>": 248046,
    "<|endoftext|>": 248044,
    "system": 8678,
    "assistant": 74455,
    "Ċ": 198,
}
_Q8, _BF, _F32 = Kind.Q8_0, Kind.BF16, Kind.F32


@dataclass(frozen=True, slots=True)
class _Profile:
    family: str
    embd: int
    layers: int
    heads: int
    vheads: int
    used: int
    context: int
    part_rows: int
    experts: int = 0


_PROFILES = {
    "qwen4_exp": _Profile("qwen4exp", 2560, 48, 24, 48, 10, 262144, 2500012),
    "qwen4_moe": _Profile("qwen4", 2048, 40, 16, 32, 8, 1048576, 1250028),
}


def _require(config: object, expected: dict[str, object]) -> None:
    if not isinstance(config, dict):
        raise ValueError("missing checkpoint configuration")
    for key, value in expected.items():
        found: object = cast("dict[str, object]", config).get(key)
        if type(value) is int and type(found) is float and found.is_integer():
            found = int(found)
        if type(found) is not type(value) or found != value:
            raise ValueError(f"unsupported Qwen {key}: expected {value}")


def router_width(count: object, used: object, layers: int) -> int:
    """Return the expert count per layer. Reject non-integers, fewer than `used` winners or maps too large
    for the native byte count (`layers` decoder layers or one MTP layer)."""
    if type(count) is not int or type(used) is not int or not 0 < used <= count:
        raise ValueError(f"expert_count {count} must cover expert_used_count {used}")
    if layers * count * 8 >= 1 << 32:
        raise ValueError("expert_count is too large for the slot and staging maps")
    return count


def _profile(model: Path) -> _Profile:
    config = read_json(index_path(model).with_name("config.json"))
    kind = config.get("model_type")
    if not isinstance(kind, str) or kind not in _PROFILES:
        raise ValueError(f"unsupported safetensors checkpoint: {model}")
    p = _PROFILES[kind]
    text = config.get("text_config")
    _require(
        text,
        {
            "hidden_size": p.embd,
            "num_hidden_layers": p.layers,
            "num_attention_heads": p.heads,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 248320,
            "hc_count": 4,
            "hc_lowrank": p.embd // 8,
            "num_experts_per_tok": p.used,
            "moe_intermediate_size": p.embd // 4,
            "shared_expert_intermediate_size": p.embd // 4,
            "max_position_embeddings": p.context,
            "layer_types": ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(p.layers)],
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": p.vheads,
            "indexer_n_heads": 4,
            "indexer_head_dim": 128,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "indexer_kv_heads": 1,
            "rms_norm_eps": 1e-6,
            "ple_layer_ids": [2],
            "ple_conv_kernel_size": 4,
            "heads_per_ngram": 8,
            "ngram_size": 3,
            "split_ngram_parts": 128,
            "eos_token_id": 248044,
            "output_gate_type": "sigmoid",
            "hidden_act": "silu",
            "attention_bias": False,
        },
    )
    _require(
        cast("dict[str, Any]", text).get("rope_parameters"),
        {
            "rope_theta": 10000000,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": True,
            "rope_type": "default",
        },
    )
    _require(config, {"image_token_id": 248056, "video_token_id": 248057})
    count = cast("dict[str, object]", text).get("num_experts")
    return replace(p, experts=router_width(count, p.used, p.layers))


def recognize(model: Path) -> str:
    """Identify the Transformers family by its config and index membership. Raise ValueError or OSError on error."""
    p = _profile(model)
    read_index(model)
    return p.family


def _tiled(heads: int, width: int, *, prefix: int = 0, columns: bool = False) -> Callable[[Array], Array]:
    # Source head k * group + j follows key k. The native kernels expect j * keys + k.
    order = np.arange(heads * width).reshape(16, heads // 16, width).transpose(1, 0, 2).ravel()
    take = np.concatenate((np.arange(prefix), prefix + order))
    return lambda a: np.take(a, take, axis=1 if columns else 0)


class _Layout:
    def __init__(self, index: Index, headers: tuple[Tensor, ...]) -> None:
        self.index = index
        self.remaining = {t.name: t for t in headers}
        self.weights: list[Weight] = []

    def take(self, name: str, shape: tuple[int, ...], dtype: str = "BF16") -> Tensor:
        t = self.remaining.pop(name, None)
        if t is None or t.dtype != dtype or t.shape != shape:
            raise ValueError(f"{name}: expected {dtype} {shape}")
        return t

    def add(
        self,
        t: Tensor,
        name: str,
        kind: Kind,
        *,
        shape: tuple[int, ...] | None = None,
        view: Callable[[Array], Array] | None = None,
        norm: bool = False,
        decay: bool = False,
    ) -> None:
        def chunks() -> Iterator[Array]:
            data = mapped(self.index, t)
            yield from bf16_chunks(view(data) if view else data, kind, add_one=norm, decay=decay)

        self.weights.append(Weight(name, shape or t.shape, kind, chunks))

    def matrix(
        self,
        source: str,
        shape: tuple[int, ...],
        name: str,
        kind: Kind = _BF,
        *,
        view: Callable[[Array], Array] | None = None,
        norm: bool = False,
        decay: bool = False,
    ) -> None:
        self.add(
            self.take(source, shape),
            name,
            kind,
            shape=tuple(n for n in shape if n != 1),
            view=view,
            norm=norm,
            decay=decay,
        )

    def pair(self, name: str) -> None:
        a, b = self.weights[-2:]
        if a.shape[1:] != b.shape[1:] or a.kind != b.kind:
            raise ValueError(f"incompatible tensors for {name}")

        def chunks() -> Iterator[Array]:
            yield from a.chunks()
            yield from b.chunks()

        self.weights[-2:] = [Weight(name, (a.shape[0] + b.shape[0], *a.shape[1:]), a.kind, chunks)]

    def mixer(self, p: _Profile, source: str, name: str, *, inject: bool = True) -> None:
        h, r = 4 * p.embd, p.embd // 8
        self.matrix(source + "hc_norm.weight", (h,), name + "norm.weight", _F32, norm=True)
        self.matrix(source + "input_mix_weight_down.weight", (r, h), name + "down.weight")
        self.matrix(source + "input_mix_weight_up.weight", (h, r), name + "up.weight")
        if inject:
            self.matrix(source + "block_inject_weight.weight", (4, h), name + "inject.weight")

    def layer(self, p: _Profile, src: str, dst: str, *, attention: bool) -> None:
        e, f, n = p.embd, p.embd // 4, p.experts
        self.mixer(p, src + "attn_hyper_connection.", dst + "hc_attn_")
        self.mixer(p, src + "mlp_hyper_connection.", dst + "hc_ffn_")
        mlp = src + "mlp."
        both = self.take(mlp + "experts.gate_up_proj", (n, 2 * f, e))
        self.add(both, dst + "ffn_gate_exps.weight", _Q8, shape=(n, f, e), view=lambda a: a[:, :f])
        self.add(both, dst + "ffn_up_exps.weight", _Q8, shape=(n, f, e), view=lambda a: a[:, f:])
        self.matrix(mlp + "experts.down_proj", (n, e, f), dst + "ffn_down_exps.weight", _Q8)
        self.matrix(mlp + "gate.weight", (n, e), dst + "ffn_gate_inp.weight")
        self.matrix(mlp + "shared_expert_gate.weight", (1, e), dst + "ffn_gate_inp_shexp.weight")
        for part in ("gate", "up", "down"):
            self.matrix(
                mlp + f"shared_expert.{part}_proj.weight",
                (e, f) if part == "down" else (f, e),
                dst + f"ffn_{part}_shexp.weight",
                _Q8,
            )
        if attention:
            attn = src + "self_attn."
            self.matrix(attn + "q_proj.weight", (2 * p.heads * 256, e), dst + "attn_q.weight", _Q8)
            self.matrix(attn + "o_proj.weight", (e, p.heads * 256), dst + "attn_output.weight", _Q8)
            for kind in ("k", "v"):
                self.matrix(attn + kind + "_proj.weight", (512, e), dst + "attn_" + kind + ".weight", _Q8)
            for kind in ("q", "k"):
                self.matrix(
                    attn + kind + "_norm.weight", (256,), dst + "attn_" + kind + "_norm.weight", _F32, norm=True
                )
                self.matrix(
                    attn + "indexer." + kind + "_layernorm.weight",
                    (128,),
                    dst + "indexer." + kind + "_norm.weight",
                    _F32,
                    norm=True,
                )
            qk = self.take(attn + "indexer.index_qk_proj.weight", (640, e))
            self.add(qk, dst + "indexer.q_proj.weight", _BF, shape=(512, e), view=lambda a: a[:512])
            self.add(qk, dst + "indexer.k_proj.weight", _BF, shape=(128, e), view=lambda a: a[512:])
        else:
            lin = src + "linear_attn."
            v = p.vheads * 128
            qkv = _tiled(p.vheads, 128, prefix=4096)
            rows = _tiled(p.vheads, 1)
            self.matrix(lin + "in_proj_qkv.weight", (4096 + v, e), dst + "attn_qkv.weight", _Q8, view=qkv)
            self.matrix(lin + "in_proj_z.weight", (v, e), dst + "attn_gate.weight", _Q8, view=_tiled(p.vheads, 128))
            if p.family == "qwen4":
                self.pair(dst + "attn_qkv_gate.weight")
            self.matrix(lin + "conv1d.weight", (4096 + v, 1, 4), dst + "ssm_conv1d.weight", _F32, view=qkv)
            self.matrix(
                lin + "out_proj.weight", (e, v), dst + "ssm_out.weight", _Q8, view=_tiled(p.vheads, 128, columns=True)
            )
            self.matrix(lin + "norm.weight", (128,), dst + "ssm_norm.weight", _F32)
            self.matrix(lin + "A_log", (p.vheads,), dst + "ssm_a", _F32, view=rows, decay=True)
            self.matrix(lin + "dt_bias", (p.vheads,), dst + "ssm_dt.bias", _F32, view=rows)
            for part in ("beta", "alpha"):
                self.matrix(lin + f"in_proj_{part[0]}.weight", (p.vheads, e), dst + f"ssm_{part}.weight", view=rows)

            if p.family == "qwen4":
                self.pair(dst + "ssm_beta_alpha.weight")

    def decoder(self, p: _Profile) -> Fields:
        e = p.embd
        self.matrix("lm_head.weight", (248320, e), "output.weight", _Q8)
        self.matrix(_BASE + "embed_tokens.weight", (248320, e), "token_embd.weight", _Q8)
        self.mixer(p, _BASE + "hyper_connection_mixer.", "output_hc_", inject=False)
        for layer in range(p.layers):
            self.layer(p, f"{_BASE}layers.{layer}.", f"blk.{layer}.", attention=layer % 4 == 3)
        src, dst = _BASE + "layers.1.ple.", "blk.1.ple_"
        for part in ("key", "query", "conv"):
            self.matrix(src + f"norm_{part}.weight", (4 * e,), dst + f"norm_{part}.weight", _F32, norm=True)
        self.matrix(src + "conv1d.weight", (4 * e, 1, 4), dst + "conv1d.weight", _F32)
        self.matrix(src + "key_proj.weight", (4 * e, e), dst + "key.weight")
        self.matrix(src + "value_proj.weight", (e, e), dst + "value.weight")
        parts = [self.take(_PLE + f"ngram_embedding.shard_{i}.weight", (p.part_rows, e // 16)) for i in range(128)]

        def chunks() -> Iterator[Array]:
            for t in parts:
                yield from bf16_chunks(mapped(self.index, t), _Q8)

        rows = p.part_rows * 128
        self.weights.append(Weight("per_layer_token_embd.weight", (rows, e // 16), _Q8, chunks))

        def integers(suffix: str, n: int) -> list[int]:
            t = self.take(_PLE + suffix, (n,), "I64")
            return [int(x) for x in mapped(self.index, t)]

        sizes = integers("ngram_heads_vocab_sizes", 16)
        offsets = integers("ngram_heads_offsets", 16)
        if any(s <= 0 or o < 0 or o + s > rows for o, s in zip(offsets, sizes, strict=True)):
            raise ValueError("invalid PLE head range")
        values: Fields = {
            "embedding_length": e,
            "context_length": p.context,
            "block_count": p.layers,
            "hyper_connection.count": 4,
            "hyper_connection.low_rank": e // 8,
            "ssm.group_count": 16,
            "ssm.time_step_rank": p.vheads,
            "ssm.state_size": 128,
            "ssm.inner_size": p.vheads * 128,
            "ssm.conv_kernel": 4,
            "attention.head_count": p.heads,
            "attention.head_count_kv": 2,
            "attention.key_length": 256,
            "attention.value_length": 256,
            "rope.dimension_count": 64,
            "rope.freq_base": 1e7,
            "rope.dimension_sections": [11, 11, 10, 0],
            "attention.layer_norm_rms_epsilon": 1e-6,
            "attention.indexer.head_count": 4,
            "attention.indexer.key_length": 128,
            "attention.indexer.top_k": 2048,
            "attention.compress_ratios": [4 if i % 4 == 3 else 0 for i in range(p.layers)],
            "full_attention_interval": 4,
            "expert_count": p.experts,
            "expert_used_count": p.used,
            "expert_feed_forward_length": e // 4,
            "expert_shared_feed_forward_length": e // 4,
            "ple.layers": [1],
            "ple.ngram_size": 3,
            "ple.conv_kernel": 4,
            "ple.heads_per_ngram": 8,
            "ple.head_vocab_sizes": sizes,
            "ple.head_offsets": offsets,
            "ple.layer_multipliers": integers("layer_multipliers", 3),
            "ple.eos_token_id": 248044,
            "ple.image_token_id": 248056,
            "embedding_length_per_layer_input": e // 16,
        }
        return {**{f"qwen4exp.{k}": v for k, v in values.items()}, "tokenizer.ggml.eos_token_id": 248046}

    def vision(self, s: VisionShape) -> Fields:
        src = "model.visual."
        patch = self.take(src + "patch_embed.proj.weight", (s.width, 3, 2, s.side, s.side))
        self.add(patch, "v.patch_embd.weight", _F32, shape=(s.width, 3, s.side, s.side), view=lambda a: a[:, :, 0])
        self.add(patch, "v.patch_embd.weight.1", _F32, shape=(s.width, 3, s.side, s.side), view=lambda a: a[:, :, 1])
        self.matrix(src + "patch_embed.proj.bias", (s.width,), "v.patch_embd.bias", _F32)
        self.add(self.take(src + "pos_embed.weight", (s.positions, s.width)), "v.position_embd.weight", _F32)

        def pair(source: str, name: str, n: int, k: int = 0) -> None:
            self.matrix(src + source + ".weight", (n, k) if k else (n,), name + ".weight", _BF if k else _F32)
            self.matrix(src + source + ".bias", (n,), name + ".bias", _F32)

        for i in range(s.layers):
            head, out = f"blocks.{i}.", f"v.blk.{i}."
            pair(head + "norm1", out + "ln1", s.width)
            pair(head + "norm2", out + "ln2", s.width)
            pair(head + "attn.proj", out + "attn_out", s.width, s.width)
            pair(head + "attn.qkv", out + "attn_qkv", 3 * s.width, s.width)
            pair(head + "mlp.linear_fc1", out + "ffn_up", s.ff, s.width)
            pair(head + "mlp.linear_fc2", out + "ffn_down", s.width, s.ff)
        pair("merger.norm", "v.post_ln", s.width)
        pair("merger.linear_fc1", "mm.0", s.merged, s.merged)
        pair("merger.linear_fc2", "mm.2", s.out, s.merged)
        return s.fields()


@dataclass(frozen=True, slots=True)
class Checkpoint:
    """One validated Qwen checkpoint, its projected planning table and optional image and draft weights."""

    files: tuple[Path, ...]
    index: Index
    table: TensorTable
    fields: Fields
    decoder: tuple[Weight, ...]
    image_fields: Fields
    image: tuple[Weight, ...]
    mtp: tuple[Tensor, ...]
    identity: str  # shard identity used to read the tensor offsets

    @property
    def path(self) -> Path:
        """The source index, also used to select its embedded vision encoder or MTP layer."""
        return self.files[-2]

    def prepare(self, config: OpenConfig) -> OpenConfig:
        """Materialize the planned kernel layout, preserving external draft and vision overrides.
        Return a native config or raise OSError or ValueError on a cache or input failure."""

        pack = partial(cached_files, self.files, identity=self.identity)
        vision, draft = config.vision_path, config.draft_dir
        embedded_image = bool(vision) and Path(vision).resolve() == self.path.resolve()
        embedded_mtp = bool(draft) and Path(draft).resolve() == self.path.resolve()
        if embedded_image and not self.image:
            raise ValueError(f"{self.path}: no embedded image encoder")
        if embedded_mtp and not self.mtp:
            raise ValueError(f"{self.path}: no embedded MTP layer")

        def build(root: Path) -> None:
            # The core only needs the control IDs. The front end reads the original tokenizer.
            tokens = [""] * 248320
            for token, i in {**_TOKENS, "<|image_pad|>": 248056, "<|video_pad|>": 248057}.items():
                tokens[i] = token
            write_gguf(
                root / "decoder.gguf", "qwen4exp", {**self.fields, "tokenizer.ggml.tokens": tokens}, self.decoder
            )

        path = pack("qwen-q8-v1", sum(w.nbytes for w in self.decoder), build) / "decoder.gguf"
        actual = from_gguf(path)
        if tuple((t.name, t.shape, t.ggml_type) for t in actual.tensors) != tuple(
            (w.name, w.shape[::-1], int(w.kind)) for w in self.decoder
        ):
            raise ValueError(f"{path}: cached layout differs from the plan")
        planned = config.tensors
        offsets = tuple(t.offset for t in actual.tensors)
        tensors = TensorView(lambda: tuple(replace(t, offset=o) for t, o in zip(planned, offsets, strict=True)))
        if embedded_image:

            def build_image(root: Path) -> None:
                write_gguf(root / "vision.gguf", "clip", self.image_fields, self.image)

            vision = str(pack("qwen-vision-v2", sum(w.nbytes for w in self.image), build_image) / "vision.gguf")
        if embedded_mtp:

            def build_mtp(root: Path) -> None:
                # The native expert cache hashes this tensor-only manifest.
                source = hashlib.sha256(self.identity.encode()).hexdigest()
                manifest: dict[str, object] = {}
                for t in self.mtp:
                    mapped(self.index, t).tofile(root / t.name)
                    manifest[t.name] = {
                        "shape": t.shape,
                        "dtype": t.dtype,
                        "offset": 0,
                        "bytes": t.nbytes,
                        "source": source,
                    }
                (root / "mtp-manifest.json").write_text(json.dumps(manifest))

            draft = str(pack("qwen-mtp-v2", sum(t.nbytes for t in self.mtp), build_mtp))
        return replace(
            config, shard_paths=(str(path),), tensors=tensors, vision_path=vision, draft_dir=draft, prepare=None
        )


def checkpoint(model: Path) -> Checkpoint:
    """Read one directory, index or member shard. Reject a mismatched config, shape, dtype or tensor name.
    Only the three small PLE hash arrays are read from the payload. I/O and validation errors propagate."""
    files = checkpoint_files(model)
    return _checkpoint(model, files, shard_identity(files))


@lru_cache(maxsize=2)
def _checkpoint(model: Path, files: tuple[Path, ...], identity: str) -> Checkpoint:
    p = _profile(model)
    index = read_index(model)
    layout = _Layout(index, read_headers(index))
    fields = layout.decoder(p)
    weights = tuple(layout.weights)
    table = TensorTable(
        tuple(FileTensor(w.name, w.kind.name, int(w.kind), w.shape[::-1], w.nbytes, 1, 0) for w in weights),
        (index_path(model),),
        {**fields, "general.architecture": "qwen4exp", TOKEN_IDS: _TOKENS},
    )
    layout.weights.clear()
    vision: Fields = {}
    if any(name.startswith("model.visual.") for name in layout.remaining):
        config = read_json(index_path(model).with_name("config.json")).get("vision_config")
        _require(
            config,
            {"out_hidden_size": p.embd, "temporal_patch_size": 2, "in_channels": 3, "hidden_act": "gelu_pytorch_tanh"},
        )
        vision = layout.vision(VisionShape.from_config(config))
    # Validate the source shapes before committing disk space. Native MTP reads the original BF16 layout.
    mtp = tuple(layout.remaining.values())
    if mtp:
        draft = _Layout(index, mtp)
        e = p.embd
        draft.take("mtp.pre_fc_norm_embedding.weight", (e,))
        draft.take("mtp.pre_fc_norm_hidden.weight", (4 * e,))
        for branch in ("embedding", "hidden"):
            draft.take(f"mtp.fc_{branch}.weight", (e, e))
        draft.mixer(p, "mtp.hyper_connection_mixer.", "output_hc_", inject=False)
        gate = draft.remaining.get("mtp.layers.0.mlp.gate.weight")
        if gate is None or len(gate.shape) != 2:
            raise ValueError("missing or invalid MTP router")
        head = replace(p, experts=router_width(gate.shape[0], p.used, 1))
        draft.layer(head, "mtp.layers.0.", "blk.0.", attention=True)
        if draft.remaining:
            raise ValueError(f"unexpected Qwen tensor: {next(iter(draft.remaining))}")
    return Checkpoint(
        files,
        index,
        table,
        fields,
        weights,
        vision,
        tuple(layout.weights),
        mtp,
        identity,
    )
