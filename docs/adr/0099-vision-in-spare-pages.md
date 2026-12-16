# ADR-0099: pack Qwen4 image weights into spare reserved pages

**Status:** draft. Supersedes [ADR-0098](0098-stream-vision-weights.md). Extends
[ADR-0093](0093-hugetlb-host-pool.md).
**Revisit when:** the driver can read reserved pages safely on both cards.

## Decision

Pack the projector matrices once at load. Reading and packing them again for every image puts
disk reads on the request path. With `ENGINE_STREAM_VISION_WEIGHTS=ON`, the core can keep the
packed matrices in a vision slab in `HostPool`. The control plane sets `ENGINE_CONFIG_HUGETLB_VISION`
only if a GiB remains after the arena, n-gram, KV and checkpoint claims. The flag permits up to
one GiB. It changes no structure layout. No other placement depends on it.

The CPU workers fill one of two pinned slots from the slab. All active cards copy from that slot
before the CPU reuses it. Each card separately waits for its kernels to release the destination.
The driver never sees the slab pointer.

Without the build option, permission or a successful mapping, the original packed allocation stays
in pinned memory. The ordinary memory plan allows for this path. Neither path rereads the matrices
to serve an image.
