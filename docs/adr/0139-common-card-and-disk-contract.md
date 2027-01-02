# ADR-0139: all models plan on the visible cards and support disk checkpoints

**Status:** draft. Supersedes the per-model disk opt-out in [ADR-0112](0112-disk-block-successor.md).
Extends [ADR-0134](0134-shared-card-groups.md).
Superseded in part by [ADR-0140](0140-live-card-placement.md).
**Revisit when:** a model cannot use every visible card or cannot save and restore its KV pages.

## Decision

[Startup](../../engine/process.py) checks the card count against the ABI limit and passes every
visible card to the planner in device order. The operator selects a subset through device affinity.

Every model implements disk checkpoints. The operator enables the disk tier with `--kv-disk`.
The model still defines its page layout, checkpoint boundaries and prefix keys.
