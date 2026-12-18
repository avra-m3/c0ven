r"""Compare the Nano tokenizer and one default chat request against mistral-common on CPU.

From the repo root:

    uv --no-config run --no-project --isolated --python 3.14.10 \
        --with tokenizers==0.23.3 --with mistral-common==1.13.1 --with tiktoken==0.14.0 \
        python -B -m tools.check_nemochonk_tokenizer
"""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from typing import Any

from mistral_common.protocol.instruct.messages import UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy, Tokenized
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from tokenizers import Tokenizer

from frontend.tokenizer import Detokenizer, decode, encode, from_json
from tools.nemochonk_inventory import ROOT

PROMPT = "What is the capital of France? Answer in one word."
CASES = (
    "",
    PROMPT,
    " \t\r\n  foo  \n\nbar\r  ",
    "HTTPServerXML2 don't I'LL...///\n",
    "0 12 123 1234 12345 123456 1234567890 ١٢٣٤٥",
    "é e\u0301 中文かな 한글 مرحبا हिन्दी",
    "\x00a👩‍💻🫠🇫🇷𐍈�",
    "<s>[INST]user[/INST]</s>[THINK]x[/THINK][MODEL_SETTINGS]",
)


def _check_decode(tk: Tokenizer, ids: list[int], text: str) -> None:
    if decode(tk, ids) != text:
        raise AssertionError(f"decode mismatch: {ids!r}")
    stream = Detokenizer(tk)
    pieces = [stream.push([i]) for i in ids]
    if "".join(pieces) + stream.flush() != text:
        raise AssertionError(f"stream mismatch: {ids!r}")


def _chat(tk: Tokenizer) -> list[int]:
    def special(name: str) -> int:
        token = tk.token_to_id(name)
        if token is None:
            raise ValueError(f"missing {name}")
        return token

    return [
        special("<s>"),
        special("[MODEL_SETTINGS]"),
        *encode(tk, '{"reasoning_effort": "high"}'),
        special("[/MODEL_SETTINGS]"),
        special("[INST]"),
        *encode(tk, PROMPT),
        special("[/INST]"),
    ]


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-prompt", type=Path, help="Write the reference input for tools.nemochonk_reference")
    args = parser.parse_args()
    path = ROOT / "tekken.json"
    print(path)
    for package in ("mistral-common", "tiktoken", "tokenizers"):
        print(package, version(package))
    tk = from_json(path)
    reference: MistralTokenizer[Any, Any, Any, Any, Tokenized]
    # The factory and request types in mistral-common leave their message parameters unspecified.
    reference = MistralTokenizer.from_file(path)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    plain = reference.instruct_tokenizer.tokenizer  # pyright: ignore[reportUnknownMemberType]
    specials = list(range(1000))
    _check_decode(tk, specials, plain.decode(specials, special_token_policy=SpecialTokenPolicy.KEEP))
    literals = [plain.decode([i], special_token_policy=SpecialTokenPolicy.KEEP) for i in specials]
    for text in (*CASES, *literals):
        ids = encode(tk, text)
        expected = plain.encode(text, bos=False, eos=False)
        if ids != expected or plain.decode(ids) != text:
            raise AssertionError(f"{text!r}: got {ids}, expected {expected}")
        _check_decode(tk, ids, text)
    print(f"plain and streaming: {len(CASES)} cases + {len(literals)} literal special strings matched")
    print("plain", encode(tk, PROMPT))
    request = ChatCompletionRequest(messages=[UserMessage(content=PROMPT)])
    print(request.model_dump_json())
    expected = reference.encode_chat_completion(request).tokens  # pyright: ignore[reportUnknownMemberType]
    ids = _chat(tk)
    if ids != expected:
        raise AssertionError(f"chat: got {ids}, expected {expected}")
    text = plain.decode(expected, special_token_policy=SpecialTokenPolicy.KEEP)
    _check_decode(tk, ids, text)
    print(text)
    print("chat", ids)
    if args.save_prompt:
        data = {"messages": [{"role": "user", "content": PROMPT}], "input_ids": expected, "rendered": text}
        with args.save_prompt.open("x") as f:
            f.write(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    _main()
