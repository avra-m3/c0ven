# ADR-0120: Qwen projector dimensions come from the encoder

**Status:** draft. Extends [ADR-0062](0062-a-models-shape-comes-from-its-file.md),
[ADR-0110](0110-shared-vision.md) and [ADR-0113](0113-nano-image-rows.md).
**Revisit when:** an encoder needs a different patch layout or a fixed-size kernel wins a timed comparison.

## Decision

Both Qwen decoders read the [merger's dimensions](../MODEL_FILES.md#the-image-encoder) from the
selected projector. An indexed checkpoint writes them into the packed projector. The planner uses
the same fields to estimate host storage and device memory on the first group. It allows for two
stage slots per card even when the prompt slots can hold the weights.

The core checks tensor axes and types before use. Dimensions reach the shared kernels as launch
arguments. Work-group tiles stay fixed. Attention pads each head to whole XMX tiles and splits
wide outputs across groups. Each group scores the full head.

The text model alone cannot tell the front end how to pack pixels for a separate projector.
The C ABI reports bytes per patch per frame and the merge side. The engine passes the patch side
in pixels and the merge side in patches to the front end as `image_patch_side` and `image_merge`
in `INFO`. Image and video use the same layout.
