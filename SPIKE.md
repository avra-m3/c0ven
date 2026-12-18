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
