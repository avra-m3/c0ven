# ADR-0136: address routed experts by bank

**Status:** draft. Extends [expert tiers](0133-expert-tiers.md) and [card groups](0134-shared-card-groups.md).
**Revisit when:** placement needs an expert spanning several products.

## Decision

A bank contains the experts a router chooses from for one product. Its ID is stable within the model.
A checkpoint layer can have several banks or none. A legacy profile keyed by layer can describe only
one bank per routed layer. The model keeps dense and shared branches out of the routing table.

The model supplies target banks in execution order. A bank gives its checkpoint layer, expert count,
number selected per token and product widths. Prefix sums of expert counts address the flat routing
and placement tables. Local IDs start at zero in each bank. Draft banks have a separate address space
and memory budget.

Group boundaries use the model's legal block cuts. A cut cannot divide banks that use the same
checkpoint layer. For Nano, a cut keeps each mixer with its routed feed-forward block.
A split expert has one location and costs each rank the bytes of its own slice.

The planner and loader validate their own input. The shared code needs no model names, new C fields
or per-token interpretation of the layout.
