# ADR-0135: stream Pixtral layers into spare card memory

**Status:** draft. Supersedes the host-only encoder and explicit selection in
[ADR-0113](0113-nano-image-rows.md) and projector discovery in [ADR-0117](0117-nano-gguf-projector.md).
**Revisit when:** an encoder needs more than two simultaneous stages.

## Decision

Select the indexed encoder when present, or the only `mmproj-*.gguf` beside a GGUF.
An explicit projector takes precedence. `--no-vision` skips discovery and allocation.

Keep Pixtral weights in host memory, ordered by stage. Use the [shared vision slots](0099-vision-in-spare-pages.md)
for a huge-page slab. On the first rank of the first group, allocate two device slots and
the activations for one image from space left after the text allocations and card reserve.
Copy the next stage while the card reads the current one. Release the device buffers after the
merger and adapter finish. Use the CPU if the host staging or transient device buffers cannot fit.

Matrix inputs are BF16. Residuals, rotary pairs and attention scores stay in FP32.
The [single-card comparison](../measurements/MEASUREMENTS.md#2026-12-28-nano-pixtral)
shows a lower median time to the first token at both image sizes with the same text cache.
The two passes can round differently. Repeated patterns can give different projected rows.
