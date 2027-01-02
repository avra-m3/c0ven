"""What the front end reads from the model's files: the tokenizer, the chat template, the stop tokens, the defaults.

From the GGUF's metadata (MODEL_FILES.md, "Metadata keys"), unless a `tokenizer.json` or a `chat_template.jinja` is
given. The front end reads the file's header only; the tensors are the engine's.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import gguf
from tokenizers import Tokenizer

import protocol
from frontend.template import ChatTemplate, TekkenTemplate
from frontend.tokenizer import from_json, from_vocabulary


@dataclass(frozen=True, slots=True)
class Model:
    name: str
    tokenizer: Tokenizer
    template: ChatTemplate | TekkenTemplate
    stop_ids: frozenset[int]
    """Tokens that end the output and are not shown: the end of a turn and the end of text."""
    defaults: protocol.Settings
    path: str = ""
    arch: str = ""
    """The GGUF's `general.architecture`, passed to the engine so it need not read the header again."""

    @property
    def image_layout(self) -> protocol.ImageLayout:
        """The patch geometry and prompt layout expected by this model."""
        return protocol.ROW_IMAGE_LAYOUT if isinstance(self.template, TekkenTemplate) else protocol.IMAGE_LAYOUT


SHARD = re.compile(r"^(?P<stem>.*)-\d{5}-of-(?P<count>\d{5})\.gguf$")
"""A split GGUF's file name. Only the first shard holds the metadata. The engine has its own copy
(engine/gguf_files.py), since the front end does not import the engine (ADR-0024, item 7)."""


def first_shard(model: Path) -> Path:
    """The first shard of a split GGUF, from the path of any of its shards; any other file is itself."""
    m = SHARD.match(model.name)
    return model if m is None else model.with_name(f"{m['stem']}-00001-of-{m['count']}.gguf")


def _field(reader: gguf.GGUFReader, key: str) -> object | None:
    f = reader.get_field(key)
    return None if f is None else f.contents()


def _array(reader: gguf.GGUFReader, key: str) -> list[str | int]:
    value = _field(reader, key)
    if not isinstance(value, list):
        raise ValueError(f"the GGUF has no {key}")
    return cast("list[str | int]", value)


def _stop_ids(tokenizer: Tokenizer, *ids: object) -> frozenset[int]:
    out = {i for i in ids if isinstance(i, int)}
    for token in ("<|im_end|>", "<|endoftext|>"):
        if (i := tokenizer.token_to_id(token)) is not None:
            out.add(i)
    return frozenset(out)


def _is_tekken(path: Path) -> bool:
    return path.name == "tekken.json"


def _transformers(path: Path) -> bool:
    root = path if path.is_dir() else path.parent
    return path.name == "model.safetensors.index.json" or (
        (path.is_dir() or path.suffix == ".safetensors") and (root / "model.safetensors.index.json").is_file()
    )


def nano_path(path: Path | None) -> bool:
    """Recognize Nano input paths; the engine checks the checkpoint and shard membership."""
    return (
        path is not None
        and not _transformers(path)
        and (path.is_dir() or path.name == "consolidated.safetensors.index.json" or path.suffix == ".safetensors")
    )


def _nano_model(model_path: Path, tokenizer: Tokenizer, chat_template: Path | None, name: str | None) -> Model:
    vocab = 262_144
    if nano_path(model_path):
        params = (model_path if model_path.is_dir() else model_path.parent) / "params.json"
        if params.is_file():
            vocab = json.loads(params.read_bytes()).get("vocab_size")
    if type(vocab) is not int or tokenizer.get_vocab_size() != vocab:
        raise ValueError(f"Nano requires a Tekken vocabulary of {vocab} tokens")
    specials = tokenizer.get_added_tokens_decoder()
    if len(specials) != 1000:
        raise ValueError("Nano requires 1000 Tekken special tokens before the byte tokens")
    controls = {
        1: "<s>",
        2: "</s>",
        3: "[INST]",
        4: "[/INST]",
        5: "[AVAILABLE_TOOLS]",
        6: "[/AVAILABLE_TOOLS]",
        7: "[TOOL_RESULTS]",
        8: "[/TOOL_RESULTS]",
        9: "[TOOL_CALLS]",
        17: "[SYSTEM_PROMPT]",
        18: "[/SYSTEM_PROMPT]",
        32: "[ARGS]",
        34: "[THINK]",
        35: "[/THINK]",
        36: "[MODEL_SETTINGS]",
        37: "[/MODEL_SETTINGS]",
    }
    for rank, spelling in controls.items():
        if rank not in specials or specials[rank].content != spelling:
            raise ValueError(f"Nano requires Tekken control {spelling} at id {rank}")
    nano = TekkenTemplate(tokenizer, chat_template.read_text() if chat_template else None)
    return Model(
        name or "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        tokenizer,
        nano,
        frozenset({nano.eos}),
        protocol.Settings(top_p=1.0, min_p=0.005, top_k=protocol.TOP_K_MAX),
        str(model_path),
        "nemochonk",
    )


def load(
    gguf_path: Path | None,
    tokenizer_json: Path | None = None,
    chat_template: Path | None = None,
    name: str | None = None,
) -> Model:
    if gguf_path is not None and _transformers(gguf_path):
        root = gguf_path if gguf_path.is_dir() else gguf_path.parent
        config: object = json.loads((root / "config.json").read_bytes())
        if not isinstance(config, dict):
            raise ValueError(f"{root / 'config.json'}: expected a JSON object")
        kind = cast(dict[str, object], config).get("model_type")
        if not isinstance(kind, str) or kind not in ("qwen4_exp", "qwen4_moe"):
            raise ValueError(f"unsupported safetensors checkpoint: {gguf_path}")
        qwen4 = kind == "qwen4_moe"
        assets = root / "tokenizer-compat" if qwen4 else root
        tokenizer = from_json(tokenizer_json or assets / "tokenizer.json")
        for control, rank in (
            ("<|im_start|>", 248045),
            ("<|im_end|>", 248046),
            ("<|endoftext|>", 248044),
            ("<|image_pad|>", 248056),
            ("<|video_pad|>", 248057),
        ):
            if tokenizer.token_to_id(control) != rank:
                raise ValueError(f"{gguf_path} needs {control} at id {rank}")
        source = (chat_template or assets / "chat_template.jinja").read_text()
        return Model(
            name or root.name or root.resolve().name or kind,
            tokenizer,
            ChatTemplate(source, qwen4=qwen4),
            _stop_ids(tokenizer),
            protocol.Settings(),
            str(gguf_path),
            "qwen4" if qwen4 else "qwen4exp",
        )
    if gguf_path is not None and nano_path(gguf_path):
        root = gguf_path if gguf_path.is_dir() else gguf_path.parent
        path = tokenizer_json or root / "tekken.json"
        if not _is_tekken(path):
            raise ValueError("Nano requires tekken.json")
        return _nano_model(gguf_path, from_json(path), chat_template, name)
    if gguf_path is None:
        if tokenizer_json is None:
            raise ValueError("without a GGUF file, give both tokenizer.json and the chat template")
        tokenizer = from_json(tokenizer_json)
        if _is_tekken(tokenizer_json):
            template = TekkenTemplate(tokenizer, chat_template.read_text() if chat_template else None)
            return Model(
                name or tokenizer_json.parent.name,
                tokenizer,
                template,
                frozenset({template.eos}),
                protocol.Settings(),
            )
        if chat_template is None:
            raise ValueError("without a GGUF file, give both tokenizer.json and the chat template")
        return Model(
            name or tokenizer_json.parent.name,
            tokenizer,
            ChatTemplate(chat_template.read_text()),
            _stop_ids(tokenizer),
            protocol.Settings(),
        )
    reader = gguf.GGUFReader(first_shard(gguf_path))
    if tokenizer_json is not None:
        tokenizer = from_json(tokenizer_json)
    else:
        tokens = _array(reader, "tokenizer.ggml.tokens")
        merges = _array(reader, "tokenizer.ggml.merges")
        types = _array(reader, "tokenizer.ggml.token_type")
        pre = _field(reader, "tokenizer.ggml.pre")
        if not isinstance(pre, str):
            raise ValueError(f"{gguf_path} has no tokenizer.ggml.pre; give the model's tokenizer.json with --tokenizer")
        tokenizer = from_vocabulary([str(t) for t in tokens], [str(m) for m in merges], [int(t) for t in types], pre)
    if _field(reader, "general.architecture") == "nemochonk":
        if tokenizer_json is not None and not _is_tekken(tokenizer_json):
            raise ValueError("Nano requires tekken.json")
        if tokenizer_json is None and _field(reader, "tokenizer.ggml.pre") != "tekken-num3":
            raise ValueError("Nano GGUF requires a tekken-num3 tokenizer")
        return _nano_model(gguf_path, tokenizer, chat_template, name)
    source = chat_template.read_text() if chat_template else _field(reader, "tokenizer.chat_template")
    if not isinstance(source, str):
        raise ValueError(f"{gguf_path} has no chat template")
    defaults = protocol.Settings()
    temp, top_k, top_p = (_field(reader, f"general.sampling.{k}") for k in ("temp", "top_k", "top_p"))
    defaults = protocol.Settings(
        temperature=float(temp) if isinstance(temp, (int, float)) else defaults.temperature,
        top_k=int(top_k) if isinstance(top_k, int) else defaults.top_k,
        top_p=float(top_p) if isinstance(top_p, (int, float)) else defaults.top_p,
    )
    model_name = name or str(_field(reader, "general.name") or gguf_path.stem)
    return Model(
        model_name,
        tokenizer,
        ChatTemplate(source, qwen4=_field(reader, "tokenizer.ggml.pre") == "qwen4"),
        _stop_ids(
            tokenizer,
            _field(reader, "tokenizer.ggml.eos_token_id"),
            _field(reader, "tokenizer.ggml.padding_token_id"),
        ),
        defaults,
        str(gguf_path),
        str(_field(reader, "general.architecture") or ""),
    )
