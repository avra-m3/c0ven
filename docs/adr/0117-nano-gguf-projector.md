# ADR-0117: load a Nano GGUF image projector

**Status:** draft. Extends [ADR-0111](0111-nano-gguf.md) and supersedes the explicit
`--vision` requirement in [ADR-0113](0113-nano-image-rows.md) for GGUF companions.
Projector discovery superseded by [ADR-0135](0135-streamed-pixtral.md).
**Revisit when:** a projector needs its own input layout or new weight conversions.

## Decision

A Nano GGUF can use the [published projector](../MODEL_FILES.md#nemochonk-nano) beside the text file.
The exact companion name opts in. A directory shared with another model may hold unrelated projectors.
The indexed image weights still require an explicit path.

Both formats bind the same Pixtral matrices. Check the projector's dimensions and normalization before
allocating its slab. Restore one tensor at a time to BF16 with the text loader's conversion. The host
pass and its memory allowance are independent of the file format.

## Why

Requiring the indexed checkpoint for images would make a GGUF deployment keep two sets of text weights.
The [Mistral-format converter](https://github.com/ggml-org/llama.cpp/blob/3cf03257f219afbe7334045ff7c6a06ac68c627d/conversion/llava.py#L113-L129)
keeps Q and K in the encoder's pair order. Its extra row-break embedding comes from the text model.
Nano already embeds the row break as a text token.
