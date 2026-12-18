# NemoChonk Nano preview

## Attention cache precision

Mistral's `params.json` sets `dsa.fp8_indexer` and `dsa.fp8_kv_cache`. The spike defers both.
The [pinned eager reference](https://github.com/huggingface/transformers/blob/793e698992c59d7ccf369ae999b24f2d3244f957/src/transformers/models/mistral5_nemochonk/modeling_mistral5_nemochonk.py#L454-L485)
uses BF16 projections and cache entries with FP32 index scores. It cannot verify FP8 rounding or
the resulting changes in selected positions.

Each card stores eight layers of one 256-wide key, one 256-wide value and one 128-wide index key.
At two bytes per element that costs 10,240 bytes per position (8,192 KV and 2,048 index).
At 131,072 positions this is 1,280 MiB. FP8 would cost an estimated 660 MiB and save 620 MiB
per card at that length, assuming one four-byte scale per 128 elements. These figures exclude
page tables, padding and scratch space.

## Prompt attention precision

The BF16 prompt path keeps scaled QK scores, online softmax, PV and the input to the output
projection in FP32. It rounds the mixer output to BF16. The eager reference rounds the scores,
probabilities and context to BF16. The comparison against HF retains its original limits.

On the 2,338-token document and 27-token chat, respectively, 12 of 48 and 4 of 128 mixer
comparisons exceed the HF peak/RMS limit of 0.12. All pass relative L2 ≤ 0.015. The two modes
have identical prompt outputs. The peak failures cover 307 distinct long and 8 distinct short
layer/row pairs. These are explained reference-rounding exceedances: for every affected mixer
and row, both GPU errors against FP64 are smaller than HF's. Pooled prompt relative L2 against
FP64 is 0.001659 GPU and 0.008936 HF (long), 0.001675 GPU and 0.008775 HF (short).

`tools/nemochonk_fp64.py` computes the oracle from the captured BF16 Q/K/V, selected positions
and BF16 output weights without intermediate rounding. `--replay` reports each mixer and every
row crossing the original mixer peak limit. The snapshot's `checks-5e2/342-5e2-{final,shortfinal}-report.log`
records layer, row or `mixer`, GPU relative L2 and peak/RMS, then HF relative L2 and peak/RMS.
