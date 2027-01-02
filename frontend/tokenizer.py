"""The tokenizer and the incremental detokenizer (ADR-0004: Hugging Face `tokenizers`).

Load Hugging Face `tokenizer.json` or build byte-level BPE from Tekken's ranked bytes.
For Flash-Next the GGUF carries the same vocabulary and merges
(`tokenizer.ggml.*`), so without the JSON the tokenizer is rebuilt from them, as the JSON describes it: the normalizer
and pre-tokenizer that `tokenizer.ggml.pre` names, byte-level BPE, and the added tokens matched whole. For Flash-Next,
reference/prompts.jsonl checks it end to end (tests/end_to_end/qwen4exp/test_model_text.py).
"""

from __future__ import annotations

import json
from base64 import b64decode
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from weakref import WeakKeyDictionary

from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers

from frontend.prompt_segments import SegmentedPrompt

PRETOKENIZE = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+"
    r"|\s+(?!\S)|\s+"
)
"""The word and digit splits shared by `qwen35` and `qwen4`."""

JOYAI_LLM = (
    r"\p{N}{1,3}",
    "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
    r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*"
    r"|\s*[\r\n]+|\s+(?!\S)|\s+",
)
"""DeepSeek-V3's splits (`joyai-llm`), applied in turn: runs of up to three digits, CJK runs, then words and
punctuation. DeepSeek-V4.1-Flash's tokenizer.json has these and no normalizer; llama.cpp gives `joyai-llm` the same
(`src/llama-vocab.cpp:319-328` at 3cf0325)."""

TEKKEN_NUM3 = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
"""Tekken v15's config.pattern. Digit groups start at the right."""

PRE_TOKENIZERS = ("qwen35", "qwen4", "joyai-llm", "tekken-num3")
"""The `tokenizer.ggml.pre` values from_vocabulary builds."""

CONTROL = 3
USER_DEFINED = 4
"""llama.cpp's token types for special and other added tokens (`tokenizer.ggml.token_type`)."""


def from_json(path: Path) -> Tokenizer:
    """Load Tekken from a file named tekken.json, otherwise a Hugging Face tokenizer.

    File and parser errors propagate. Inconsistent Tekken ranks or sizes raise ValueError.
    """
    if path.name == "tekken.json":
        return _tekken(path)
    return Tokenizer.from_file(str(path))


def _tekken(path: Path) -> Tokenizer:
    data = json.loads(path.read_bytes())
    config = data["config"]
    offset: int = config["default_num_special_tokens"]
    size: int = config["default_vocab_size"]
    specials: list[str] = []
    for row in data["special_tokens"]:
        if row["rank"] != len(specials):
            raise ValueError("Tekken special ranks must start at zero and be consecutive")
        specials.append(row["token_str"])
    if len(specials) != offset or size < offset + 256:
        raise ValueError("inconsistent Tekken vocabulary sizes")

    # ByteLevel keeps printable bytes and maps the rest in byte order starting at U+0100.
    alphabet = set(pre_tokenizers.ByteLevel.alphabet())
    extra = iter(sorted(c for c in alphabet if ord(c) >= 256))
    chars = [chr(b) if chr(b) in alphabet else next(extra) for b in range(256)]
    vocab: dict[str, int] = {}
    pairs: list[tuple[str, str]] = []
    for rank, row in enumerate(data["vocab"][: size - offset]):
        raw = b64decode(row["token_bytes"], validate=True)
        if row["rank"] != rank or not raw or (rank < 256 and raw != bytes([rank])):
            raise ValueError(f"invalid Tekken vocabulary at rank {rank}")
        word = "".join(chars[b] for b in raw)
        # Tekken ranks the result, not the pair. Every split into two earlier entries has that priority.
        for i in range(1, len(word)):
            if word[:i] in vocab and word[i:] in vocab:
                pairs.append((word[:i], word[i:]))
        vocab[word] = offset + rank
    vocab.update({s: i for i, s in enumerate(specials)})
    if len(vocab) != size:
        raise ValueError("missing or duplicate Tekken tokens")
    tk = Tokenizer(models.BPE(vocab=vocab, merges=pairs, ignore_merges=True))
    tk.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(config["pattern"]), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tk.decoder = decoders.ByteLevel()
    tk.add_special_tokens(specials)  # pyright: ignore[reportUnknownMemberType]: the stub's list is untyped
    tk.encode_special_tokens = True  # Chat delimiters are inserted by id. Their spellings in user text are ordinary.
    return tk


def from_vocabulary(tokens: Sequence[str], merges: Sequence[str], token_types: Sequence[int], pre: str) -> Tokenizer:
    """The tokenizer the GGUF's `tokenizer.ggml.tokens`, `merges`, `token_type` and `pre` describe.

    Raises ValueError for a `pre` not in PRE_TOKENIZERS, a malformed merge, or an added token whose id is not its
    index in `tokens`."""
    if pre not in PRE_TOKENIZERS:
        raise ValueError(
            f"tokenizer.ggml.pre {pre!r} is not one the front end builds ({', '.join(PRE_TOKENIZERS)}); "
            "give the model's tokenizer.json with --tokenizer"
        )
    added = {i for i, t in enumerate(token_types) if t in (CONTROL, USER_DEFINED)}
    vocab = {tok: i for i, tok in enumerate(tokens)}
    pairs: list[tuple[str, str]] = []
    for m in merges:
        a, sep, b = m.partition(" ")
        if not sep:
            raise ValueError(f"bad merge: {m!r}")
        pairs.append((a, b))
    tk = Tokenizer(
        models.BPE(
            vocab=vocab,
            merges=pairs,
            fuse_unk=False,
            byte_fallback=False,
            ignore_merges=pre in ("qwen4", "tekken-num3"),
        )
    )
    if pre == "qwen35":
        tk.normalizer = normalizers.NFC()
    splits = {"joyai-llm": JOYAI_LLM, "tekken-num3": (TEKKEN_NUM3,)}.get(pre, (PRETOKENIZE,))
    tk.pre_tokenizer = pre_tokenizers.Sequence(
        [
            *(pre_tokenizers.Split(Regex(r), behavior="isolated", invert=False) for r in splits),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tk.decoder = decoders.ByteLevel()
    specials = [AddedToken(tokens[i], special=token_types[i] == CONTROL, normalized=False) for i in sorted(added)]
    tk.add_tokens(specials)  # pyright: ignore[reportUnknownMemberType]: the stub's list is untyped
    if pre == "tekken-num3":
        tk.encode_special_tokens = True
    for i in sorted(added):
        if tk.token_to_id(tokens[i]) != i:
            raise ValueError(f"added token {tokens[i]!r} landed at {tk.token_to_id(tokens[i])}, not {i}")
    return tk


_ordinary_encoders: WeakKeyDictionary[Tokenizer, Tokenizer] = WeakKeyDictionary()


def _ordinary(tk: Tokenizer) -> Tokenizer:
    # Share the BPE and pre-tokenizer without the table that matches added tokens in input strings.
    if (base := _ordinary_encoders.get(tk)) is None:
        base = Tokenizer(tk.model)
        base.normalizer = tk.normalizer
        base.pre_tokenizer = tk.pre_tokenizer
        _ordinary_encoders[tk] = base
    return base


def encode(tk: Tokenizer, text: str) -> list[int]:
    """Encode without BOS. In a segmented prompt, match added tokens only in template delimiters."""
    if isinstance(text, SegmentedPrompt):
        ids: list[int] = []
        for part, controls in text.segments:
            encoder = tk if controls else _ordinary(tk)
            ids.extend(encoder.encode(part, add_special_tokens=False).ids)
        return ids
    return list(tk.encode(text, add_special_tokens=False).ids)


def think_end_control(tk: Tokenizer) -> int | None:
    """The ID of `</think>` if it is a special added token in `tk`, else None.
    A tokenizer with an ordinary added `</think>` keeps the text parser."""
    close = tk.token_to_id("</think>")
    if close is None:
        return None
    token = tk.get_added_tokens_decoder().get(close)
    return close if token is not None and token.special else None


def decode(tk: Tokenizer, ids: Sequence[int]) -> str:
    """Decode token ids together, keeping special tokens and replacing incomplete UTF-8."""
    return tk.decode(list(ids), skip_special_tokens=False)


@dataclass(slots=True)
class Detokenizer:
    """Decode a stream of token ids, keeping special tokens for the output parser.
    Retain a short window for incomplete UTF-8 and decoders that join adjacent words."""

    tokenizer: Tokenizer
    ids: list[int] = field(default_factory=lambda: [], init=False)
    _sent: int = field(default=0, init=False)
    """Characters already sent from the start of the retained window."""
    _byte_level: bool = field(init=False)

    def __post_init__(self) -> None:
        self._byte_level = isinstance(self.tokenizer.decoder, decoders.ByteLevel)

    def push(self, token_ids: Sequence[int]) -> str:
        """Return new text, deferring a possible incomplete character until more ids or flush."""
        if not token_ids:
            return ""
        self.ids.extend(token_ids)
        text = self.tokenizer.decode(self.ids, skip_special_tokens=False)
        pending = text.endswith("�")
        if pending and len(self.ids) <= 8:
            return ""
        new = text[self._sent : len(text) - pending]
        if self._byte_level and not pending:
            # A complete byte-level chunk needs no preceding word for the next decode.
            self.ids.clear()
            self._sent = 0
        else:
            if len(self.ids) > 8:
                # At most three trailing bytes can join the next UTF-8 character. Only the
                # final replacement can change, even in a long run of malformed bytes.
                self.ids = self.ids[-3:]
                text = self.tokenizer.decode(self.ids, skip_special_tokens=False)
            self._sent = len(text) - pending
        return new

    def flush(self) -> str:
        """End a stream or control boundary, returning even an incomplete character as a replacement."""
        if not self.ids:
            return ""
        text = self.tokenizer.decode(self.ids, skip_special_tokens=False)[self._sent :]
        self.ids.clear()
        self._sent = 0
        return text
