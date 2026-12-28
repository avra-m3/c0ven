# ADR-0122: pass the Qwen expert count to the router

**Status:** draft. Supersedes [ADR-0063](0063-a-kernel-module-for-each-expert-count.md).
**Revisit when:** a checkpoint changes the number of experts selected per token.

## Decision

The [target](../MODEL_FILES.md) and its MTP head each supply their own router width.
Pass that width to the prompt and decode kernels, including the kernels that read the shared gate
after the routed logits. Check each expert tensor against its router before loading it.

Keep the fixed-width selection paths for the published widths. For other widths each lane keeps
only its best candidates, at most the number of experts selected per token. The sub-group merges
the queues in rank order. One work-group scans the prompt counts in tiles. Each tile carries its
totals for assignments and cached and staged tiles into the next.

## Why

A row can end partway through a sub-group or span several work-groups. Bounding register and local
storage by the number of winners and the scan tile lets one module handle either case. The recorded
products, cache maps and CPU jobs still use the same number of winners per token.
