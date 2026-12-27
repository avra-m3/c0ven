# ADR-0114: templates choose how to read reasoning and tool calls

**Status:** draft, 2026-12-28. Extends [ADR-0004](0004-write-or-reuse.md)
item 2 for tokenizers without a Jinja template.
**Revisit when:** a template needs an output event other than text, reasoning or a function call.

## Context

Some chat templates mark calls with text. Tekken v15 uses control IDs. A literal spelling of a control in a
message or a JSON argument is data. Tekken drops call IDs from the prompt, so results must be in call order.

## Decision

1. The API adapters normalize function calls and pair results by ID before the template sees them. A template
   receives a single conversation shape. It can render with Jinja or emit token IDs directly.
2. The template supplies a parser per request. It can select text markers, bind token controls to parser events
   or supply its own parser. The streaming loop and API writers share the same output events.
3. Tekken uses [v15 controls](https://github.com/mistralai/mistral-common/blob/v1.13.1/src/mistral_common/tokens/tokenizers/instruct.py)
   directly by default. In a Jinja override only template constants and the BOS and EOS variables can emit control IDs.

## Consequences

Ordinary prompts pay no cost for a second render. The engine receives the same kind of token stream regardless
of the API or the template. It needs no tool parser.
