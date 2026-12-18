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

Prompt attention defaults to two passes on XMX, with BF16 QK operands, probabilities and
context. Its pooled long-prompt relative L2 against FP64 is 0.008937; HF's is 0.008936.
Two of 48 comparisons exceed the HF peak limit; both pass the mixer rule below.

`NANO_ATTN_FP32=1` keeps scaled QK scores, online softmax, PV and the input to the output
projection in FP32. It rounds the mixer output to BF16. The eager reference rounds the scores,
probabilities and context to BF16. The comparison against HF retains its original limits.

With that opt-in on the 2,338-token document and 27-token chat, respectively, 12 of 48 and 4 of 128 mixer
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

Dense and shared FFNs use `mv_xmx_bf16` for both projections by default. Keeping the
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

`NANO_FFN_FP32=1` switches W2 to `matvec_bf16` with FP32 hidden values.
`nemochonk_w2` measures W2 on the same activated rows, with a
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
The router-only replay takes the saved HF expert sum for the return projection.

## Routed layer replay

`nemochonk_routed` runs every MoE from the two saved residuals around its mixer, first
with HF IDs and weights, then with the GPU gate. Both runs use the same resident weights.
The shared expert reads the post-mixer residual. The shortcut projects the pre-mixer
residual into the latent space. The GPU sums ten weighted products in FP32, rounds to BF16,
normalizes, projects back to 3,072 channels and adds the shared output.

The shared planner sets capacities from the card and `MemAvailable` at load, with a
4,096-position context and 5 GiB host floor. The short HF prompt supplies 27 calibration
rows. Neither its decode nor the long prompt contributes counts. Qwen and Nano use the
same prompt count weight and cold-cache ranking in `core/load/routing.h`. Ties go to the
lower ID. The hottest experts fill the card, the next fill the arena, and the remainder
stay on disk. Placement is fixed during the comparison. Short prompt hit rates are
in-sample.

Resident prompt jobs group by slot into FP16 tiles. Decode uses grouped A8 products.
`CpuExperts::compute_many` handles the host and disk jobs with A8 and scatters unweighted
products into the assigned ranks. Disk prefetch starts after selection, before the latent
projection. The reader pool reads independent planes concurrently. One prompt batch holds
its leases through CPU completion while the next batch fills the other staging slots.

`tools.check_nemochonk_routed prepare DIR --case long --router LONG --profile SHORT/ref.bin
--mem-floor 5` takes the two router fixtures. For `--case short` use the short router
directory; its `ref.bin` is the default profile. In the isolated GPU container, pass
`--routed DIR --case long` to `tools.check_nemochonk_load` with the load probe binary and
a new output directory. The routed binary must be next to the probe. Use
`tools.check_nemochonk_routed check OUT --case long --mem-floor 5` on the CPU, then
`tools.nemochonk_routed_fp64 OUT --case long --router LONG --mem-floor 5` for every
layer-step outside relative L2 0.035 or peak/RMS 0.18. The FP64 replay uses the saved
latent input, HF routing, native MXFP4 weights, FP64 latent norm and up projection, and
the shared FFN oracle. Both branches stay in FP64 through addition.

Each `times.tsv` row covers one MoE. `gpu_ms` uses device timestamps around the resident
expert list, excluding the shared FFN. `cpu_ms` includes miss preparation and both CPU
products. `read_ms` measures submission to completion for each read batch. `wait_ms` is
the CPU worker's blocked wait for unfinished reads. `overlap_ms` intersects the union of
read and CPU intervals with the host submission-to-completion window for resident and
shared work. `read_overlap_ms` counts just the read intersection. `join_ms` is the wait
for the miss worker after GPU synchronization. These intervals are not additive.
`wall_ms` includes routing through the final addition, excluding fixture I/O. Active
bandwidth divides aligned bytes by summed batch times; wall bandwidth divides the same
bytes by summed MoE times. Both use decimal GB.

### D129 results

The snapshot's `checks-5h/342-5h-{rs3,rl3}-check.log` records every comparison. Each path
matches the selected sets for all 952 short and 65,520 long rows. The strict checker exits
1: per path, 13 routed sums and four MoE outputs exceed the short peak limit, and 15 sums
and 23 outputs exceed the long peak limit. All pass L2. The independent FP64 check resolves
all 110 exceptions across both paths (`342-5h-{rs3,rl3}/result-oracle.log`). It checks
whole layer-steps, including rows inside the direct limits. The largest long relative L2
is 0.01335 for the sum and 0.01390 for the output.

The long replay starts with 19,743,072,256 host bytes available. Sysman reports 25,669,140,480
card bytes. The planner includes its usual 1 GiB reserve. Of 14,336 experts, 3,857 are on
the GPU, 3,238 in the host arena and 7,241 on disk. The two paths have identical hit counts
(`342-5h-rl3/result/placement.tsv` and `342-5h-rl3-audit.log`).

| Phase | GPU | Host | Disk |
|---|---:|---:|---:|
| 2,338 prompt tokens | 198,191 (30.27%) | 147,899 (22.59%) | 308,550 (47.13%) |
| Two decode steps | 421 (75.18%) | 53 (9.46%) | 86 (15.36%) |

Times in ms, summed over all 28 MoEs (`342-5h-rl3/result/{forced,own}/times.tsv`):

| Routes and step | GPU experts | CPU misses | Disk wait | Overlap | Wall |
|---|---:|---:|---:|---:|---:|
| HF 1 | 3.073 | 10.643 | 92.993 | 7.184 | 108.921 |
| HF 2 | 3.090 | 8.576 | 84.641 | 5.845 | 98.786 |
| GPU 1 | 3.041 | 12.080 | 36.100 | 7.151 | 54.613 |
| GPU 2 | 3.088 | 8.691 | 36.740 | 5.968 | 51.730 |

Each path reads 288,849,920 aligned bytes during decode. GPU routing achieves 3.516 GB/s
active and 2.716 GB/s over MoE wall time. Forced routing achieves 1.549 and 1.391 GB/s.
Only the GPU-selected active rate falls in the 2.9–6.6 GB/s reference range. Forced
routing runs first, then GPU routing. Two steps per path cannot
isolate the cause of the bandwidth difference. Disk wait dominates both. On the long
GPU-routed prompt, CPU misses take 8.403 s of 12.681 s wall time. Grouping by expert
reuses a single read across many tokens, but each token still needs both products.

`ENGINE_UNLOCKED_ARENA=1` is set. System swap deltas in/out are 4,044/170,173 pages
for the short run and 98,866/468,674 for the long run. Minimum available memory is
9,870,454,784 and 9,344,950,272 bytes respectively. The kernel log query returns no
copy-engine resets or binding errors (`342-5h-{rs3,rl3}/run.times.kernel.log`).
These are layer replays with independent inputs, not full-model generation timings.
