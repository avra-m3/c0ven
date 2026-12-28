# NemoChonk tensor inventory

[NemoChonk-Nano-95B-A7B-Preview at `734979ee6f2e51b194a223139ce58b00f7a6dde2`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/734979ee6f2e51b194a223139ce58b00f7a6dde2)
contains 60,861 tensors in 4 shards.
The [inventory](nemochonk_inventory.tsv) lists physical header types and shapes.
Bytes exclude headers. The tool checks the index, contiguous spans and scale pairs
without reading tensor values.

For logical shape `[R, C]`, `params.json` specifies packed MXFP4 routed experts
(U8 `[R, C/2]`, U8 `weight_scale` `[R, C/32]`). The FP8 E4M3 configuration
corresponds to BF16 `[R, C]` weights with F32 `qscale_weight` `[R, C/32]`.
No header declares an FP8 dtype. Both layouts include MTP.

On each card the loader packs every BF16 projection with a `qscale_weight`, including
`attention.indexer.wq_b`, as MXFP8. The card stores one E4M3FN byte per weight, then
one UE8M0 scale byte per block of 32 weights. The loader rounds to nearest even
and clamps magnitudes above 448 times the block scale. A column split keeps whole blocks.
GGUF projections have no separate scales and stay in BF16.

Run `uv run --no-config --no-project python tools/nemochonk_inventory.py` from the repository root.

| Role | Dtype | Tensors | Payload bytes |
|---|---|---:|---:|
| mtp.fp8.qscale_weight | F32 | 8 | 9,043,968 |
| mtp.fp8.weight | BF16 | 8 | 144,703,488 |
| mtp.mxfp4.weight | U8 | 1,024 | 1,610,612,736 |
| mtp.mxfp4.weight_scale | U8 | 1,024 | 100,663,296 |
| mtp.other | BF16 | 16 | 13,445,120 |
| mtp.other | F32 | 1 | 2,048 |
| text.attention | BF16 | 464 | 3,955,760,128 |
| text.attention_connection | BF16 | 120 | 720 |
| text.attention_norm | BF16 | 40 | 245,760 |
| text.ffn_connection | BF16 | 96 | 576 |
| text.ffn_norm | BF16 | 32 | 196,608 |
| text.fp8.qscale_weight | F32 | 104 | 154,140,672 |
| text.fp8.weight | BF16 | 104 | 2,466,250,752 |
| text.gate | BF16 | 28 | 88,080,384 |
| text.mxfp4.weight | U8 | 28,672 | 45,097,156,608 |
| text.mxfp4.weight_scale | U8 | 28,672 | 2,818,572,288 |
| text.norm | BF16 | 1 | 6,144 |
| text.output | BF16 | 1 | 1,610,612,736 |
| text.routed_expert_down_proj | BF16 | 28 | 132,120,576 |
| text.routed_expert_norm | BF16 | 28 | 43,008 |
| text.routed_expert_up_proj | BF16 | 28 | 132,120,576 |
| text.router_biases | F32 | 28 | 57,344 |
| text.shortcut_moe_pre_norm | BF16 | 28 | 172,032 |
| text.shortcut_moe_reader | BF16 | 28 | 168 |
| text.tok_embeddings | BF16 | 1 | 1,610,612,736 |
| text.wide_residual_readout | BF16 | 1 | 6 |
| vision | BF16 | 276 | 3,339,231,232 |
| Total | | 60,861 | 63,283,851,710 |
