# ADR-0106: copy the last prefix page even when full if the model requires it

**Status:** draft, 2026-12-24. Supersedes [ADR-0033](0033-paged-kv-kept-by-python.md#decision) item 2 in part.
**Revisit when:** disk blocks can distinguish two continuations of the same prefix.

## Context

For some models the state in a token's cell depends on the next token. Two requests can share a prefix but
continue it with different tokens. If the prefix ends on a page boundary, sharing the whole page lets one
request change the other request's last cell.

## Decision

1. The loaded model decides whether the last prefix page must be private. The core reports that decision through
   `engine_info.private_prefix_tail` in the [C ABI](../../include/engine_api.h).
2. On admission, Python still copies the one to three used cells of a partial page. If the flag is set and the
   prefix ends on a full page, Python asks the core to copy all four cells and map the copy into the slot.
   Earlier full pages stay shared.
3. The [disk tier](../CACHING.md#the-disk-tier) refuses models that set the flag. A block's name covers the tokens
   through its end. It omits the next token, so two checkpoints can give the same name to different block contents.

## Consequences

Admission must find a free page of the right class for the copy. Copying the last page on restore cannot repair
a wrong cell read from an earlier block on disk.
