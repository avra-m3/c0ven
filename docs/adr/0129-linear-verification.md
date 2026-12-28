# ADR-0129: verify one linear draft per slot

**Status:** draft. Supersedes [ADR-0095](0095-terminal-sibling.md) and [ADR-0096](0096-spare-terminal-row.md).
**Revisit when:** a serving benchmark shows a throughput gain from branching at the same output quality.

## Decision

Each proposal gives one sequence. The engine verifies a prefix and commits the accepted rows.
The row's position is both its KV write address and its position in the model.

A sibling would require a second position, a second recurrent path and promotion of the winning
state in every target. No serving measurement justifies those paths. The engine can still shorten
a verification window or choose a longer sequence from lookup.
