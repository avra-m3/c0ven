# ADR-0146: read a resident n-gram table in place

**Status:** draft. 2027-01-02. Supersedes the n-gram cache placement in [ADR-0097](0097-huge-page-padding.md).
**Revisit when:** a resident row can move during a gather.

## Context

[ADR-0070](0070-the-ngram-table-takes-the-huge-pages-the-arena-leaves.md) places the whole table at
one range of addresses when it fits in memory. The row decoder accepts pointers. Copying a resident
row into a second cache takes memory and saves no disk reads.

## Decision

1. For a table in RAM, pass pointers into the table to the row decoder. Each row counts as a memory
   hit. The plan and the engine report zero cache rows.
2. For a table in the file, keep the row cache. This includes the fallback when a reserved mapping fails.

## Consequences

The last reserved page of a resident table can have unused space. The table's reservation and the token
embedding's use of space after streamed KV are unchanged.
