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

## Feed-forward activation

The checkpoint sets `squared_relu_tanh_clamp_scale` to 16.0. The
[converter](https://github.com/huggingface/transformers/blob/793e698992c59d7ccf369ae999b24f2d3244f957/src/transformers/models/mistral5_nemochonk/convert_mistral5_nemochonk_to_hf.py#L189-L190)
passes it as `mlp_softcap`. The
[activation](https://github.com/huggingface/transformers/blob/793e698992c59d7ccf369ae999b24f2d3244f957/src/transformers/activations.py#L217-L236)
is `relu(16 * tanh(x / 16))²`. The
[reference](https://github.com/huggingface/transformers/blob/793e698992c59d7ccf369ae999b24f2d3244f957/src/transformers/models/mistral5_nemochonk/modeling_mistral5_nemochonk.py#L138-L175)
casts the capped value back to the input dtype before squaring only for routed experts.
`shared/activation.h` computes the function in FP32 on CPU and GPU. Packed expert decode
quantizes the result to A8. Packed prompt tiles take FP16.

`tools/check_nemochonk_ffn.py` replays the normalized input to each dense FFN and shared expert.
It checks the output against `ffn.{i}` or `shared.{i}` after verifying the original dumps byte
for byte. The limits are relative L2 ≤ 0.02 and peak error divided by reference RMS ≤ 0.15.
For a comparison outside those limits, both errors against FP64 must be no greater than HF's
for the whole output and for each offending row. The oracle widens the same BF16 input and
both MXFP8-round-tripped BF16 weights and computes both products and the activation in FP64.

Dense and shared FFNs use `mv_xmx_bf16` for W1 and `matvec_bf16` for W2. Keeping the
activation in FP32 until after W2 avoids an extra rounding of the squared values. Under the
strict row-by-row rule above, seven BF16-hidden comparisons fail. With FP32 storage, 243 of 256
pass directly against HF. The other 13 exceed the HF peak limit. All 13 outputs and all 32
offending rows pass the FP64 rule. The snapshot's `checks-5f/342-5f-final-check.log` gives
both errors for every comparison.

## Precision choices

For a mixer outside its HF limits, the speed comparison accepts relative L2 against FP64 up
to `max(0.015, 1.5 × HF relative L2)` and peak/RMS against FP64 up to `1.5 × HF peak/RMS`.
Both must hold for that mixer at that step. Individual row errors are diagnostic. The archived
outputs give these counts (`checks-5g/342-5g-policy.log`):

| Path | Within HF limits | Within FP64 limits only | Outside both |
|---|---:|---:|---:|
| BF16 hidden, XMX W2 | 242 | 14 | 0 |
| FP32 hidden, mixed W2 | 243 | 13 | 0 |
| Two-pass BF16 prompt attention, long replay | 46 | 2 | 0 |
| FP32 through Wo, long replay | 36 | 12 | 0 |

`FFN::bf16_hidden` selects the XMX path. `nemochonk_ffn` sets it with `NANO_FFN_BF16=1`.
The default remains FP32. `nemochonk_w2` measures W2 on the same activated rows, with a
BF16 output on both paths. Its `hidden.bin` contains FP32 rows in schedule order, 27 then
2,338 per layer. The fixture uses the saved post-mixer residual, HF FFN reader and norm,
then FP32 W1 and activation. Input conversion is outside the timed region.

| Prompt tokens | W2, BF16 XMX | W2, FP32 hidden |
|---:|---:|---:|
| 27 | 9.295 ms | 38.411 ms |
| 2,338 | 714.899 ms | 3,192.879 ms |

These are sums of 32 device-time medians on D129, nine samples after at least 200 ms warmup
per layer and path (`checks-5g/342-5g-realw2.log`). The 2,338-token attention kernels alone
take 55.113 ms for two-pass BF16 and 90.430 ms for FP32 through Wo, summed over eight layers
(`checks-5e2/342-5e2-{two,final}.log`). Those attention timings exclude Wo. None of these
times measures end-to-end prefill.

## Shortcut routing

For an `E` at schedule index `i`, the checkpoint layer is `i - 1`. Its shortcut reader takes
`residual.{i - 2}`, before that mixer. After RMSNorm, the 3,072-wide BF16 row feeds the gate
and the 768-wide latent projection. The
[reference router](https://github.com/huggingface/transformers/blob/793e698992c59d7ccf369ae999b24f2d3244f957/src/transformers/models/mistral5_nemochonk/modeling_mistral5_nemochonk.py#L211-L225)
selects ten of 512 experts by `sigmoid(logit) + bias`. Each selected weight is
`3.16 × sigmoid(logit) / (sum of selected sigmoids + 1e-20)`. The bias affects selection
only. The weighted expert sum passes through a second RMSNorm before the return projection.

`kernels/include/route.h` ranks keys for both Qwen and Nano. Qwen ranks logits and
renormalizes softmax probabilities. Nano supplies biased sigmoid scores and gathers the
unbiased probabilities by ID. `tools/check_nemochonk_router.py` checks the gate from the
saved normalized row and from the GPU shortcut separately. It matches weights by ID with
absolute tolerance `1e-4`. A changed set is always reported. A near tie requires the HF
10th/11th margin and every exchanged score's distance from 10th place to be at most `2e-6`.

Both paths match all 952 short and 65,520 long HF sets. From the saved normalized row,
the largest weight errors are `4.77e-7` and `5.96e-7`. From the pre-mixer residual, one
short and nine long prompt rows exceed `1e-4`. The largest difference is `0.000316203`.
The shortcut read is bitwise exact. RMSNorm rounds some values to adjacent BF16 numbers;
the normalized output at schedule index 19 also exceeds the shortcut reader's peak limit
on the long prompt. All latent projections and latent norms pass directly.

The strict checker exits 1 on both replays. The separate FP64 check starts at the saved
reader output and keeps RMSNorm in FP64. All affected mixers meet both FP64 limits.
Across the five affected long gate mixers, FP64 selects different experts from both HF
and GPU on 186 rows. The comparison checks both the weights on the agreed IDs and the
full 512 entries with zeroes for unselected experts. See `checks-5g/342-5g-report.log`,
`342-5g-rlong-norm.log` and `342-5g-r{short,long}-full.log` in the checkpoint directory.
The return projection takes the saved HF expert sum. This replay does not execute the
routed experts.
