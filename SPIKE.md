# NemoChonk Nano preview

**Two Intel Arc Pro B60s serve [44.35, 81.28 and 152.23 aggregate decode tokens/s](#served-batched-split)
with one, two and eight slots after 128 prompt tokens.** One Intel Arc Pro B60 serves 27.36 decode tokens/s with
[23 GiB of HugeTLB backing](#one-b60-with-freed-host-memory). The
one-slot control uses the calibrated profile. It averages 26.83, 27.68
and 27.56 tokens/s after prompts of 128, 2,048 and 8,192 tokens.

With less host memory the same three lengths average 13.38,
16.17 and 15.43 tokens/s. Prefill reaches about 188 tokens/s for 2,048
and 8,192 tokens. The 128-token case takes about 3.2 seconds to first
visible text. In these [served measurements](#held-out-routing-comparison)
Qwen4 held most of the hugepage pool. Only 2 GiB of the 6.52 GiB of
resident arena data used HugeTLB. The remaining 4.52 GiB used ordinary,
unlocked pages that could swap out. The host was actively swapping.

The [exchange measurements and long trace](#two-card-decode-decision)
support trying the physical split. The planning estimate is 36.05 decode
tokens/s at 8,192 prompt tokens. Serving admits one or two cards through
the normal planner. The [same-input mixer checks](#same-input-mixer-checks)
find no split-only failures.

This spike reads the original preview safetensors at revision
`734979ee6f2e51b194a223139ce58b00f7a6dde2`. This is the agreed exception to
the checkpoint constraint in [#342](https://github.com/avra-m3/c0ven/issues/342).
Expert codes and scales stay packed through loading and staging.

## Rebased onto main (2026-12-20)

The branch was rebased from `bd4b081` onto `origin/main` `6c71ca4d`, 792 commits later. The pre-rebase head is kept
as `spike/mxfp4-weights-342-pre-rebase` (`cc77d1bc`). Every measurement below was taken on the pre-rebase code. None
has been repeated since: the GPU hold after the 8,192-token compute-engine resets is still in force.

Where main had solved the same thing, main's version was kept and Nano adapted to it:

- **Qwen code is main's.** `core/models/qwen4exp`, `kernels/models/qwen4exp` and `core/models/shared/qwen-family`
  match main byte for byte. The spike's extractions there (`cpu::Arena` in Qwen, `expert_order`, `merge_candidates`,
  the hyper-connection and route kernels) were dropped from Qwen; Nano keeps using them. Main's Qwen kernels compile
  to the same SPIR-V on both builds. Shared quant kernels differ only by the added `QT_MXFP4` cases.
- **Kernel headers.** Main added `kernels/shared/{hc,gdn,gdn_prompt,indexer,attention_cells,attention_decode}.h`
  under the names the spike used in `kernels/include`, which comes first on the include path. The spike's copies are
  renamed `nano_*.h` so Qwen keeps main's. The kernel-defining fragments moved to `kernels/include/nano/*.inc`. The
  spike's `route.h` was dropped for main's identical generalisation. `wg_sum` comes from main's `math.h` (the same
  in-order sum).
- **Rows per step.** Main widened `STEP_MAX_ROWS` to 16. Nano stays at its validated 8 (`core/models/nemochonk/rows.h`,
  `STEP_NARROW_ROWS`) and uses the `common_r8` kernels. Main's `mv_xmx_bf16` no longer reads past the live rows, which
  also closes the full-chunk head overread at the kernel level.
- **Drafting.** Main replaced the speculative scheduler the spike's native MTP was written for (draft sources,
  `Model::drafter`, terminal forks). Nano's MTP hooks stay in the code behind `nemochonk::NativeDraft` and still serve
  the offline checks, but the engine does not call them: Nano serves without drafting until they are ported. The
  `--draft-max` options were removed for now.
- **Interfaces.** Nano implements main's `Model::step(..., StepInput)`, `note_prompt_routing(bool)` and the KV disk
  tier hooks (unsupported: `--kv-disk` fails cleanly), `ModelSetup.checkpoint_rule` and `draft_dir(model, cache)`,
  and `ModelMemory.trained_context` (131,072). Nano's kernels are Xe2-only: their Alchemist builds are empty stubs.
  The frontend keeps main's id-based reasoning end and segmented prompts; Tekken's control tokens take their own path.

CPU checks after the rebase: a release build with all native targets, `ctest -LE gpu` 45/45 (main 41/41), host
pytest 1,192 passed (main 1,171), ruff on `engine`, `frontend` and `tests`, and basedpyright with 0 errors.

## Native draft serving

On two B60s, `python -m frontend --model PATH --draft-max 1` enables
the preview's embedded MTP block. Use `2` or `3` for deeper proposals.
The default and `--no-draft` open only the text table. The
[planner](engine/models/nemochonk/setup.py) includes the [draft weights](#sequential-draft-weights)
and [history buffers](#draft-history-and-catch-up) before assigning
target experts. All three depths use the same placement.

The [shared engine](core/api/engine_api.cpp) samples proposals and
target rows with the request's penalties and position-based random
numbers. The confidence cutoff remains 0.5. `--draft-max` caps the
native layer. A lone writer can also use the shared token lookup.
`layer_drafts` and `layer_accepted` exclude `lookup_drafts` and
`lookup_accepted`. `ENGINE_AUDIT_PICKS=1` logs `VERIFY` with the slot,
pending input position, proposal source and IDs, then `target` and
the sampled IDs through the correction or bonus.

`checks-8d2/compare.log` compares IDs before the frontend consumes
control tokens. Seven requests per setting give 225 IDs, including a
seeded request with penalties, two concurrent requests and limits of
one and two tokens. All IDs match a serial target with the draft
plan's 28 routing rows (356 device experts per layer on average).
The ordinary `--no-draft` server places 378 per layer and also matches.

| Native limit | Verified | Accepted | First mismatches |
|---|---:|---:|---:|
| Off | 0 | 0 | 0 |
| 1 | 106 | 82 | 24 |
| 2 | 155 | 100 | 37 |
| 3 | 195 | 105 | 51 |

These are smoke counts. Verified includes the suffix after the first
mismatch. Lookup contributes zero. In `http3/server.log` at position
128 the proposals are `1073 2731 14852`. The target picks `1073 3482`.
Verification resumes at 130, rejects the first proposal, and resumes
again at 131.

The shared scheduler check uses checkpoint marks at 64 and 67 to
exercise full and partial copies with different following tokens.
It records 12 restores, four stalls with one-cell lookahead and
208 accepted out of 387 native proposals. All 531 non-cancelled IDs
match serial, including reuse after cancellation and a 507-token
prompt with five tokens left. The [forced windows](#target-verification-with-forced-proposals)
and six history replays also pass.

`checks-8d2/review.log` records `ENGINE_UNLOCKED_ARENA=1`, a 5 GiB
host floor and only locked 1 GiB HugeTLB pages for Nano. HTTP off,
one, two and three use 12, 14, 14 and 14 GiB. System swap pages in/out
are 1,053/0, 6,027/550, 900/1,221 and 954/0. Serial and native use
14 GiB each with 1,962/1,722 and 3,285/0. The log gives the window
and slot runs separately. Loki shows no copy reset, binding error or
Qwen wake during the Nano checks.

The shared Qwen regression is incomplete. Qwen3.8 IQ3_S with MTP
finishes two 64-token requests. The third hits
`zeFenceHostSynchronize returned 0x70000001`. Loki records
`VM worker error: -16` on both devices. The Qwen arena uses 9,822,732,288
ordinary unlocked bytes, no HugeTLB, with 92,841/20,520 system swap
pages in/out (`checks-8d2/qwen38.log`). There is no paired no-draft
result or established cause.

### Served draft timings before a device failure

`checks-8e1/` records the [served benchmark](#served-benchmark-method)
on two B60s at `fb06964b`, context 8,704, one slot. The first 8,192-token
request with `--draft-max 1` fails before the first output token.
`d11/server.log` reports `zeFenceHostSynchronize returned 0x70000001`.
At 07:54:59.982 UTC on 2026-12-19, Loki records compute engine resets
(`class=ccs`) on both 03:00.0 and 08:00.0, with memory CAT errors
and unsuccessful fault responses (`-EINVAL`). The cause is unknown.
No depth-two, depth-three, two-chat or separate profiling run follows.

The ordinary `--no-draft` plan keeps 10,562 target experts on the cards.
Drafting moves 634 to the host (2,119,041,024 B). The matched control
runs `--no-draft` with the draft planner's expert tiers. Its 28 routing
rows match the draft run byte for byte. Both keep 9,928 target experts
on the cards. All 514 completed draft IDs match the matched control.
The ordinary control first differs from the matched one at zero-based
output indices 123, 16 and 74 in prompt length order, in every repeat.
The ordinary comparison therefore includes different continuations.

Each control gives the mean of three requests per length. The two
draft samples are single observations, with no repeat or speedup claim.
Prefill and net decode are scheduler tokens/s. TTFT is seconds to visible
text. Gaps are mean per-request scheduler percentiles in ms. `analysis.log`
also gives ranges for prefill, TTFT and gaps.

| Plan | Prompt | Prefill | TTFT | Decode [range] | Gap p50 / p95 |
|---|---:|---:|---:|---:|---:|
| Ordinary | 128 | 117.68 | 1.13 | 44.72 [44.67–44.77] | 22.23 / 23.02 |
| Matched | 128 | 103.20 | 1.29 | 44.51 [44.33–44.61] | 22.35 / 23.19 |
| Depth 1 | 128 | 89.74 | 1.51 | 55.17 | 27.15 / 29.30 |
| Ordinary | 2,048 | 403.58 | 5.10 | 44.33 [44.31–44.37] | 22.45 / 23.14 |
| Matched | 2,048 | 376.61 | 5.47 | 43.99 [43.91–44.10] | 22.61 / 23.55 |
| Depth 1 | 2,048 | 372.68 | 5.53 | 57.82 | 27.08 / 30.01 |
| Ordinary | 8,192 | 402.21 | 20.41 | 43.73 [43.68–43.79] | 22.75 / 23.55 |
| Matched | 8,192 | 374.19 | 21.93 | 43.75 [43.67–43.80] | 22.75 / 23.48 |

At 128 tokens, 92 of 123 verified native proposals match (74.8%).
At 2,048, 91 of 106 match (85.8%). At depth one these are both
conditional and cumulative rates. There are 229 two-row native
windows and two one-row windows with no room for a proposal.
The two requests also take 40 and 43 ordinary steps. Only the second
uses lookup: three eight-row windows, 12 of 21 proposals accepted.
At lookup depths 1 through 7 the conditional counts are 2/3, 2/2,
2/2, 2/2, 2/2, 1/2 and 1/1. The cumulative prefixes match in two
of three windows through depth five and one of three thereafter.
`VERIFY` excludes unused proposals before selection and clipping.

The verification forwards sum to 3,012 and 2,753 ms (`NANO_STEP`).
The corresponding `round_ns` totals include another 139 and 123 ms
for sampling, commit and other round work. The scheduler spans exceed
`round_ns` plus `step_ns` by 559 and 527 ms. These differences do
not isolate catch-up or proposal cost.

`ENGINE_UNLOCKED_ARENA=1` permits fallback. The ordinary, matched and
draft launches use 12, 14 and 14 GiB of locked 1 GiB HugeTLB pages
with no ordinary remainder or disk experts. The host floor is 5 GiB.
System swap pages in/out are 8,075/584, 8,464/3,720 and 2,599/18,066
respectively, including the failed prefill. `events.log` shows no
copy-engine reset, binding error or Qwen wake. `commands.txt` identifies
the harness and raw inputs, picks and metrics.

### Prompt head input bounds

[`mv_xmx_bf16`](kernels/common.cl) reads eight BF16 rows before it
limits stores to the live count. For a captured prompt of length `n`,
the last row starts at `n - 1`. At `a9d66107` the head passes that
address directly. Its exclusive read end is `n + 7` rows. With 2,368
allocated rows, length 2,361 fits exactly. Length 2,362 exceeds the
allocation by 6,144 bytes per card and 2,368 by 43,008 bytes
(`7 × 3,072 × 2`). This is a possible cause of the resets in
`checks-8e1/`; the logs do not identify the faulting instruction.

The [head](core/models/nemochonk/head.h) uses the normalized address
when eight rows fit. Otherwise it copies the live BF16 row to the start
of the same card's collapse scratch after normalization. Both buffers
round the positive chunk capacity up to a multiple of eight. The copy
needs no extra device allocation or planner allowance. Fresh readouts,
chained verification and draft decode start at row zero. The other
Nano XMX projections use eight-row steps in padded buffers or fixed
tiles, including the MTP input projection.

Run `ctest -R '^nemochonk_head_test$' -V` in the build directory.
The [host test](core/tests/nemochonk_head_test.cpp) uses the production
allocation and address selection with host storage and `memcpy`. It
checks the eight-row extent and every live BF16 word for each prompt
length through capacities 1, 8, 9, 31, 2,367, 2,368 and 2,369, and
decode widths 1–8. With the original `return norm + (normalized ? row
* E : 0);` in `input`, the first failure at capacity 2,368 is length
2,362. All cases pass with the copy. This checks neither device command
execution nor recovery of the 8,192-token request.

## Draft history and catch-up

The two-card `open_verifier` captures `d.norm` for every target row
before the next forward reuses scratch. It pairs row i with input token
i + 1. The [Mistral proposer](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py#L330-L438)
uses the last row to start a [three-step prediction](#three-draft-predictions).

`prompt_runs` publishes all known pairs, including the pair across a
chunk boundary. Each slot defers its last normalized row until the next
token is known. The draft layer needs only its input projection,
attention norm and key, value and index stores for history. A target
window publishes pairs only after `commit_runs` validates every run.
Accepted inputs replace speculative feedback. The remaining suffix
is outside the causal prefix.

`mtp_catchup` checks shifted tokens and source rows against the committed
part of the capture. `mtp_catchup_prompt` addresses a tail by its end
in the packed chunk. Only terminal rows in `keep` run attention, the
[packed FP16 expert path](#draft-expert-precision) and the head.
`mtp_drafts` gathers the preceding pass in caller order. Each pass
checks its own positions against the context and mapped pages.

A checkpoint holds GDP, the deferred BF16 row (6,144 B) and the target
position. Pages retain the preceding pairs. Reset requires a fresh
mapping. A fork must copy the last prefix page even at a page boundary:
the next token determines its last draft cell. Earlier full pages may
stay shared. [Sequence state](engine/seqstate/manager.py) reserves the
copy in its page class and queues an unmap on release. A draft pass
checks its shifted write against the mapping before verification
clips the target window to the pages and remaining token budget.

`checks-8d1/winhistory/samples.log` compares a mixed prompt chunk and
two windows of native proposals with forced acceptance counts (0, 3)
and (2, 1). The [test](core/tests/nemochonk_slots.cpp) takes the final
three target streams from the trace, selects the retained rows and
replays the full draft block from position zero. At lengths 2,047,
27, 2,048, 31, 2,051 and 33, every live byte of both KV replicas and
the striped index matches. All 18 subsequent full logit vectors match
exactly. The test also checks invalid commits, reordered gathers,
private tails, slot reuse and the 2,056-token context limit. This does
not measure acceptance rate.

The history run allocates 23,454,265,020 B per card against a budget
of 24,594,863,360 B after the 1 GiB reserve. The plan includes the
padded prompt capture, two eight-row feedback banks and one deferred
row per slot. All [13 verification windows](#target-verification-with-forced-proposals)
pass again. The short no-draft plan, tokens, logits and greedy choices
match `checks-7e1` byte for byte. The slot and eight-writer controls pass.

`checks-8d1/review.log` records `ENGINE_UNLOCKED_ARENA=1`, a 5 GiB
host floor and only locked 1 GiB HugeTLB backing. The history and
one- and two-slot window runs use 14 GiB each. System swap pages in/out
are 2,363/8,716, 9,632/0 and 48,091/0 respectively. The short, slot
and batch controls use 13, 12 and 13 GiB with 6,331/0, 8,194/0 and
7,936/0 pages. Loki shows no Qwen wake, copy-engine reset or binding
error.

## Target verification with forced proposals

`open_verifier` uses the [two-card draft placement](#sequential-draft-weights)
offline. It takes tokens from the caller.

`Nano::step` verifies one `StepPlan` in one [split decode](#batched-split-decode)
chain. A slot has one consecutive run. The first input is the pending
target token, followed by the proposed tokens. Each convolution reads
the slot's committed history and earlier projections in its run. One
GDP group per head and run carries its FP32 state across rows, with
three updates per row. The group saves each row's result and the history
kernel saves the corresponding three BF16 projections. The committed
state stays in place.

`commit_runs` checks the entire set of runs before either card copies
state. For `a` accepted proposals, the copy takes all 32 layers from
snapshot `row0 + a`. The slot advances by `a + 1`. The correction or
bonus is the next input. KV and index writes stay in their mapped pages.
The index score and attention kernels use each row's logical prefix,
so the next pass overwrites a rejected cell before reading it. The
mapping can extend beyond the committed length.

`checks-8c/win{1,2}` holds the plans and output of
[`nemochonk_slots`](core/tests/nemochonk_slots.cpp). The context is
2,056 tokens. A 2,047-token prefix crosses the 2,048-cell boundary
inside the window. The second slot starts at 27. Both use reversed
page pairs. All acceptance lengths at depths one through three pass.
One slot also takes eight rows. Mixed runs verify in the opposite
order to commit. Each of 13 windows has one `NANO_CHAIN` record with
28 requests and 81 rounds.

At identical placement, 100 full logit vectors match serial target
decode byte for byte. The checks include the rejected continuation,
the correction or bonus and decode through the overwritten tail.
All 201 candidate lists agree with the full logits. GDP, convolution
history, position, both KV replicas and the live index keys match
exactly at commit and after continuation.

The [working estimate](#sequential-draft-weights) covers eight GDP
snapshots and eight rows of logits even for one slot. Host candidate
buffers also hold eight rows. Each card
allocates 23,452,897,296 B for one slot and 23,451,655,192 B for two.
The corresponding budgets after the 1 GiB reserve are 24,595,167,488
and 24,593,929,472 B. Both runs use `ENGINE_UNLOCKED_ARENA=1`, a
5 GiB free host floor and 14 GiB entirely on locked 1 GiB HugeTLB
pages. System swap pages in/out are 3,244/1,383 and 7,354/0.

The four no-draft controls match the [batched split](#solo-and-batched-rows)
plans, tokens, logits and greedy choices byte for byte. All 44 logit
checks pass, including the archived one-card controls. The slot replay
passes 11 idle-peer audits, checkpoint restore and page reuse. All 35
ordinary batched rows match solo. `checks-8c/review.log` gives backing
and swap per run. Loki shows no Qwen wake, copy-engine reset or binding
error across the eight runs.

## Draft expert precision

The offline draft uses the [prompt tiles](kernels/quant/moe_mxfp4.cl#L102-L139)
for every routed W1 and W2, even with a single row. They unpack MXFP4
in registers, read FP16 activations and accumulate in FP32. The
[dispatch](core/models/nemochonk/moe.cpp#L295-L296) leaves target decode
on A8.

For the [five prompts](#a8-decode-control), 415 same-input checks pass
directly and 20 by the [FP64 rule](#precision-choices). All 15 greedy
IDs agree with eager and FP64. On identical head inputs all 960 ranks
agree. All 4,439 expert sets match. On the long prompt the first step
differs from eager on 14 sparse rows and from FP64 on 159. At depth
three FP64 differs by two cells (`checks-8b3/summary.log`).

Independent trajectories still have decision differences and 15 numerical
exceptions: one at depth one, five at depth two and nine at depth three.
All logits pass. Top-64 overlap ranges from 62 to 64 with either reference.
All ten feedback rows match the preceding normalized output bit for bit.
Rebuilding attention from captured history gives relative L2 against FP64
of .00610 to .01032. Omitting the preceding row raises it to .04496 to
1.19446 (`history.log`).

On the [original failing input](#a8-decode-control), channel 2953 moves
from −17.875 to −17.375. The routed up projection's relative L2 and
peak/RMS against FP64 fall from .00999/.31690 to .00367/.04498.
Against eager they are .00767/.09072, within the direct limits.
`checks-8b3/original/recheck.log` uses A8 feedback to reproduce the
two-row control byte for byte and measures both paths on its inputs.
With FP16 feedback the second input changes. The corresponding FP16
projection reads −17.625 at that channel and passes directly.

`checks-8b3/compare.log` compares the two paths at the same down projection,
expert IDs and weights for each of the 15 new decode rows. Against FP64
products from those inputs, median relative L2 of the weighted sum drops
from .0047 to .0016. It falls on every row. Median peak/RMS falls from
.0316 to .0183, though individual peaks can rise.

The timing build repeats each row with both expert paths in A8, tile,
tile, A8 order. After four warmups it records 20 samples per path per
row. Each card times its own expert products between barriers. The host
times the whole MoE call through both fences, including the shared FFN
and exchange. These are warm repeated rows, not end-to-end token times.
All five traces, candidate lists, logits and greedy IDs from this build
match the separate uninstrumented runs byte for byte (`paired.log`).

| Interval | A8 median µs | FP16 median µs | Median of per-row median differences µs |
|---|---:|---:|---:|
| Card 0 experts | 82.50 | 162.29 | +79.84 |
| Card 1 experts | 82.55 | 162.29 | +79.61 |
| Both cards, MoE wall | 291.17 | 368.57 | +77.70 |

The short no-draft control reproduces the `checks-7e1` plan, tokens,
logits and greedy IDs byte for byte. With `ENGINE_UNLOCKED_ARENA=1` and
a 5 GiB free host floor the arena uses only locked 1 GiB HugeTLB pages:
14 per draft run, 13 for the control. System swap pages in/out are
11,160/0, 4,660/0, 4,396/0, 3,349/0 and 5,824/0 in increasing prompt
length order, 114,927/0 for the control. The paired runs record 2,754/0
to 38,797/0, the original-input replay 4,568/0. Loki shows no Qwen wake,
copy-engine reset or binding error.

## Three draft predictions

The offline replay uses the same draft block at each depth. The
[Mistral model](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/mtp.py#L273-L297)
returns one tensor after `mtp_norm`. The
[autoregressive proposer](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py#L330-L438)
uses it for both the vocabulary projection and the next hidden input.
The [input update](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py#L641-L689)
advances the token, position and sequence length.

On each B60 two BF16 rows alternate as the source and destination of
feedback. The pair costs 12,288 B per card. Depths two and three apply
`mtp_norm_h` to the previous normalized draft and `mtp_norm_e` to the
embedding of the previous greedy ID. The same paged KV and index layer
extends by one position each time. The eager and FP64 checks rebuild
keys and values from their own attention inputs. The same-input checks
use the captured history and recompute the selections.

The two full prompts start with the target greedy ID. A strict prefix
starts with the next recorded prompt token. All subsequent inputs come
from the draft. The 14-row case fills the last position. With context 16
the replay rejects 15, 16 and 17 rows before weight loading. At 2,048
rows the second prediction makes the first sparse selection.

### A8 decode control

| Rows | Context | First input | Draft IDs | System swap pages in/out |
|---:|---:|---:|---|---:|
| 2 | 8 | 3745 | 1413, 1907, 1044 | 5,648/0 |
| 14 | 16 | 14603 | 1460, 1327, 7856 | 57,701/0 |
| 27 | 8,704 | 34 | 1073, 2731, 14852 | 4,332/0 |
| 2,048 | 8,704 | 1032 | 1051, 1044, 1032 | 2,669/0 |
| 2,338 | 8,704 | 34 | 1073, 2731, 14852 | 5,545/0 |

`checks-8b2/` holds commands, captures and checksums. For both full
prompts the plan and all bytes through prediction one match `checks-8b1/`.
All ten feedback rows match the previous normalized row bit for bit.
All 44,390 draft expert ranks run on GPU. The short no-draft control
matches the earlier plan, tokens, logits and greedy IDs byte for byte.
It records 4,583/0 system swap pages. With `ENGINE_UNLOCKED_ARENA=1`
and a 5 GiB host floor, all arena pages are locked 1 GiB HugeTLB pages,
14 per draft run and 13 for the control. Loki shows no Qwen wake,
copy-engine reset or binding error.

All 15 greedy choices agree with both independent trajectories. Top-64
overlap ranges from 61 to 64 with eager and 62 to 64 with FP64. Each
native list matches a full sort of all logits, including values. With
the same head input all 960 ranks match both references.

| Depth | Same-input direct | FP64 only | Outside both | Independent trajectory outside both |
|---:|---:|---:|---:|---:|
| 1 | 197 | 18 | 0 | 2 |
| 2 | 107 | 2 | 1 | 8 |
| 3 | 105 | 5 | 0 | 17 |

Counts include the hidden input at each depth, so a normalized output
outside the limits can recur as the next input. `summary.log` lists
the failures separately from decision differences. On identical inputs
all 4,439 expert sets match both references. Maximum absolute weight
error against eager is 4.77e-7. All 294 sparse rows reproduce the native
score ranking as sets. Only the original 14 rows differ from eager,
within one BF16 ULP. FP64 differs by one more cell at depth three
on the long prompt. With independent history that prompt differs from
eager by two cells at each later depth, beyond one ULP at depth two.

The same-input failure is the routed up projection at depth two
with two prompt rows. Its shortcut input is identical. Against FP64,
device L2 is .00999 and peak/RMS is .31690, versus eager .00725 and
.13545. The peak exceeds .20317. Channel 2953 reads −17.875 on device,
−17.25 eager and −17.43714 in FP64. The two expert sums differ.
Normalizing each sum in FP64 and rounding to BF16 reproduces its latent
exactly. Projecting each latent in FP64 and rounding also reproduces
every output, including 2953 (`peak.log`). The projection amplifies
earlier differences within this mixer. The combined FFN passes.
At depth three on independent inputs the device selects expert 195
over 238 by .000755. Both references select 238.

The [decode products](core/models/nemochonk/experts.cpp#L148-L167)
quantize the down projection and the activated W1 output in groups
of 32. The [A8 scale and reciprocal](kernels/include/a8.h#L9-L15)
are FP32. In the two-row case the shortcut norm and down projection
match eager and BF16-rounded FP64 exactly. The gate weights differ by
at most 1.20e-7. Replacing them with either reference's weights leaves
the rounded expert sum unchanged.

`checks-8b2/causal/precision-final.log` isolates A8 on the captured
down projection. It uses the original MXFP4 planes, device gate weights
and FP64 products, activation, reduction, norm and projection. The
ten individual expert products are reconstructions. The first device
capture after the down projection is the [weighted sum](core/models/nemochonk/model.cpp#L476-L484).
Before the final BF16 boundaries, channel 2953 is −17.35059 without
A8, −17.84156 with A8 before W1 alone, −17.31625 before W2 alone
and −17.81355 with both. The
largest single-expert changes with both are −.10817 for expert 66,
−.09803 for 172 and −.08670 for 4. Each replaces just that expert
in the unquantized control. RMS normalization makes these changes
nonadditive.

With both A8 inputs, rounding the [rank sum](kernels/router_bf16.cl#L31-L52),
[latent and up projection](core/models/nemochonk/router.cpp#L35-L42)
at their BF16 boundaries gives −17.84819, −17.84152 and −17.875.
All 768 sums, 768 latent values and 3,072 outputs match the capture.
Using FP64 scales instead changes the code at input 110: the exact
ratio is −63.5, the FP32 reciprocal product −63.499996. This changes
294 rounded sum elements but leaves the rounded peak channel unchanged.

With fixed activated inputs, splitting W2 at 2,048 channels or using
one FP32 product gives the same rounded outputs. A separate PyTorch
FP32 control from W1 onward differs from the device in one rounded
sum element (506), one latent and 49 outputs for either split. Forward,
reverse and expert-ID reduction orders all retain −17.875. The first
A8 boundary explains the peak failure without a split-specific error.

The independent depth-three logits miss the limits for 2 and 2,048
rows. Device relative L2 and peak/RMS against FP64 are .01754/.08892
and .00504/.04597 respectively. Eager gives .00648/.04577 and
.00762/.02936. Both cases pass with identical head inputs.

For each of the ten later steps, rebuilding attention in FP64 from
captured inputs gives device relative L2 of .00634 to .01346. Omitting
the immediately preceding row raises it to .04410 to 1.19296
(`history.log`). For the 27-row prompt at depth three, the device
attention peak/RMS against the independent FP64 trajectory is 1.22010.
In FP64, substituting only the current device input changes the peak
by .34305 RMS. Substituting only earlier rows gives .33654, and both
together give .67975. The remaining device peak against that last
reference is .53819. Both input drift and attention arithmetic contribute.

## First draft prediction

The [offline replay](core/tests/nemochonk_draft.cpp) reads the last target
residual at each prompt position from `checks-7e1/admit-{short,long}-live`.
The target's three streams collapse through `wide_residual_readout` and
`norm`. Position i pairs that result with the shared embedding of token
i + 1. The last token comes from the target's full-vocabulary greedy
choice. There are 26 or 2,337 history rows and one decode row.

The [Mistral block](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/mtp.py#L170-L297)
uses one residual stream. Card zero projects `mtp_norm_e` of the embedding.
Card one projects `mtp_norm_h` of the target output. The FP32 sum rounds
to BF16. This row feeds both the attention norm and the shortcut norm.
The shared FFN reads the normalized sum of that row and NoPE attention.
The routed and shared outputs add before the final residual addition.
`mtp_norm` feeds the target vocabulary projection and candidate merge.
The separate draft KV and index layer shares the target page map and
mixer scratch. Serving opens only the text weights.

The [reference](tools/nemochonk_mtp_reference.py) reads original shards.
HF omits MTP. The eager check uses its router, expert and activation
modules with the draft weights. The FP64 forward keeps its own top-k
choices. The [checker](tools/check_nemochonk_mtp.py) runs both from the
same target residuals and again from captured mixer inputs. Each run
reports the history and the single decode row separately.

On identical mixer inputs 77 of 86 comparisons pass directly. The other
nine pass the [FP64 rule](#precision-choices). All 2,365 expert sets match
both references. Maximum absolute eager weight error is 4.77e-7. Both
cards agree on all 378 short and 2,692,096 long causal cells. Sorting the
native scores reproduces all 290 sparse selections. Eager selects different
sets on 14 rows (90 replacements), all within one BF16 ULP of the cutoff.
FP64 differs on 159 rows (262 replacements). Both last-row sets match.
The last normalized rows match eager exactly on identical residuals.
With identical head input both references agree on all 64 ranks.

Both independent trajectories and the device predict 1073 after token 34
on both prompts. The 64 candidate IDs match as sets. The device IDs and
values match a full sort of its 262,144 logits. The table gives same-rank
counts and relative L2 errors for the single prediction.

| Prompt | Same rank eager / FP64 | Device norm vs FP64 | Device logits vs FP64 | KL(eager‖device) |
|---|---:|---:|---:|---:|
| 27 | 49 / 48 | .006857 | .008309 | 2.350e-7 |
| 2,338 | 39 / 33 | .006645 | .007581 | 4.470e-6 |

The independent trajectories miss two peak/RMS limits on the decode
row. Against FP64, short attention scores .44006 device versus .24875
eager, and the long residual before `mtp_norm` scores .10924 versus
.06197. With identical inputs the short attention peak against eager
is .00958 and the long addition is exact. On the long trajectory, 33
sparse selections differ from eager, nine beyond one ULP. One expert
set differs. Three short and 140 long rows exceed 1e-4 absolute error
on the 512 routing weights, counting unselected experts as zero.

`checks-8b1/` holds commands, raw captures and checksums. With context
8,704, one slot and 2,368 prompt rows of capacity, each B60 allocates
23,399,126,952 B against 25,667,859,456 B planned, including the 1 GiB
reserve. Beyond weights and 104,448,000 B of state and pages this leaves
542,122,664 B of actual working allocations. The replay needs neither
target miss staging nor verification snapshots. All 23,650 routed ranks
run on GPU. The short no-draft control matches the earlier placement,
tokens, logits and greedy choices byte for byte.

With `ENGINE_UNLOCKED_ARENA=1` and a 5 GiB free host floor, each draft
run maps 14 GiB and the control 13 GiB, all locked 1 GiB HugeTLB pages.
System swap pages in/out are 15,226/0 short, 2,828/0 long and 12,453/0
control. Loki shows no Qwen wake, copy-engine reset or binding error.

## Sequential draft weights

`read_table(..., draft=True)` and native `load_weights(path, true)` include
one block for all three prediction depths.
The [inventory](docs/model/nemochonk_inventory.md) has 2,081 `mtp_` tensors
with 1,878,470,656 payload bytes. Seven projections use the same file-order
MXFP8 round trip as the target. The indexer query stays BF16. The eight F32
scale arrays occupy no device storage.

The [Mistral input projection](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/mtp.py#L95-L119)
takes embedding columns first, hidden columns second. Each card gets one
half of `mtp_linear`, eight Q heads and the matching O columns. Shared and
routed FFNs split at channel 2,048. Norms, router, latent projections,
index projections and the one KV head are replicated. Embedding and output
belong to the target. All 512 draft experts use their IDs as GPU slots.

The [split check](tools/check_nemochonk_draft.py) reads both cards back
against an [independent reference](tools/nemochonk_draft_reference.py).
It reads raw shard headers, casts through `ml_dtypes.float8_e4m3fn` and
keeps the original packed planes. All 25 non-expert tensors and 2,048
expert planes match byte for byte, including both copies of each replica.
At 25,669,140,480 B per B60, one slot and context 8,704, the plan places
9,936 target experts on the cards and 4,400 in RAM. The ordinary text
plan fits 10,562 on the cards. The difference of 626 includes the buffer
estimates below.

| Loaded weights | Bytes per card |
|---|---:|
| Target trunk, including 76,098 B of alignment | 5,203,248,384 |
| Target experts | 16,604,725,248 |
| Draft trunk | 88,944,640 |
| Draft experts | 855,638,016 |
| Planner and both device counters | 22,752,556,288 |

The load test allocates no inference buffers. The draft plan charges
14,204,928 B of GDP per slot per card, half the state. Host checkpoints
keep both halves and a four-byte position. Each of the 2,176 physical
pages holds four cells. Per cell and layer, both cards keep 1,024 B of
BF16 KV each and split the 256 B index key by page parity. The eight
target layers take 80,216,064 B per card. One prospective draft pool
takes 10,027,008 B. The text-only plan retains its full GDP and index
reserves for placement compatibility.

The working *estimate* of 2,794,143,488 B per card includes the usual
1 GiB reserve, the target working estimate and eight logit and attention
partial rows. Actual text logits and host candidates have only one writer
at one slot. Verification needs up to `STEP_MAX_ROWS` even then. The
estimate adds eight GDP snapshots (113,639,424 B), one BF16 hidden row
per slot plus two per verification row (104,448 B), and FP32 projection
partials and scores (475,136 B). It assumes sequential reuse of target
mixer and MoE scratch. Target prompt staging adds 16,711,680 B separately.
The draft bank needs no miss staging.

`checks-8a/` holds the commands, raw output and checksums. The no-draft
short live control reproduces the previous placement file, tokens, logits
and greedy choices exactly. With `ENGINE_UNLOCKED_ARENA=1` and a 5 GiB
floor the loader and control map 14 and 13 GiB respectively, all locked
1 GiB HugeTLB pages. Swap pages in/out are 239/0 and 314/0. Loki records
no Qwen wake, copy-engine reset or binding error.

## Batched split decode

`decode` in `core/api/engine_api.cpp` already passes one `StepIn` per
ready slot to `Model::step`. In `core/models/qwen4exp/model.cpp`, `step`
fills one `StepPlan` (`shared/step.h`) and submits one recorded list per
card. `record` and `record_head` use the smallest fitting `step_width`
(`core/step/width.h`: 1, 2, 3, 4, 6 or 8). Four writers therefore share one
width-four pass. Only live rows return candidates, in input order.

In `core/models/nemochonk/model.cpp`, `Nano::step` calls `forward` once
for ordinary two-card writers on that same plan. Dependent positions of
one slot run in order. Packed prompt writers stay on the prompt path.
One `Pair` records the batch through `head`, with row-strided logits
and `topk_rows`. One service loop and one fence pair precede the merge
of each row's candidates. The planner budgets seven extra rows of logits
and attention partials per card and a 256 KiB host packet per MoE layer.

Qwen uses width-aware A8 `matvec` for quantized weights. Nano's GDP,
attention and index projections, dense and shared FFNs, router, latent
products and vocabulary use Qwen's BF16 path. `mv_xmx_bf16` in
`kernels/common.cl` already reads eight activation rows and computes
an 8 × 16 XMX tile even for one token. The live count controls writes.
Storage covers eight rows with the same K splits and FP32 reduction order.

Each plan row indexes convolution history and FP32 GDP state by slot,
with three ordered updates per head. `attn_store` and `attn_split8` use
the full page table. `attn_merge8` has separate partials per row.
`MQA::select` scores each row's causal prefix at the longest prefix's
stride. Nano selects tokens, unlike Qwen's pooled blocks. Dense rows
also store index keys. If any prefix exceeds 2,048, the cards exchange
candidates once per attention layer. Dense rows ignore their slice.
Sparse rows merge by score then lower logical position.

After Nano's sigmoid gate, `Experts::record_decode` uses Qwen's
`group_slots` from `kernels/include/group_slots.h` to group resident
assignments `10 × row + rank` by cache slot. The largest compiled group
has four members for MXFP4 and eight for Qwen. Both A8 products use
`kernels/quant/moe.cl:moe_down_g`, with Nano's activation between them.
Assignment indices survive both products for the sum in rank order.

Qwen collects per-row misses into one `CpuExperts::compute_many` call
per missed layer. `Moe::record` and `service` publish all IDs
and latent rows from card zero under one layer doorbell. `Misses::submit`
already groups jobs by expert for `compute_many` and scatters unweighted
results by row and rank. Both cards wait only if any rank missed and
use each whole CPU result once in place of the two GPU partials.

In [peer event order](#two-card-forward-check), each direction scales
each [payload](#one-row-exchanges) by live rows: 3 KiB embedding, 12 KiB
per output, 42 KiB per MoE (all rank products followed by all shared
partials), 16 KiB per candidate round. That is 73 or 81 rounds per batch.

**Estimate** from [chained costs](#cost-per-chained-row): start at
22.739 ms. Share 2.740 ms recording and submitting, and assume 8 of
11.573 non-MoE ms and 3 of 7.829 MoE ms are reusable projections.
These proxies round the [long trace](#split-work-at-long-context)
to half the split projection times (16.679 and 3.548 ms), plus the
replicated router and latent products for MoE. Charge the remaining
8.999 ms per row, including state, attention, transfers, distinct experts
and exposed CPU waits. Assume unchanged overlap and no expert reuse.
`13.740 + 8.999 × rows` gives 31.74 ms for two (15.87 ms/row) and
49.74 ms for four (12.43 ms/row).

### Solo and batched rows

`core/tests/nemochonk_slots.cpp` replays fixed tokens at the same placement
and starting state. The permuted batches have two through eight rows.
One prefix has 2,338 tokens, another 127. Six identical 27-token prefixes
exercise groups larger than four. CPU misses range from 42 to 108 per step.
All 35 batched rows match solo GDP checkpoints and full-vocabulary logits
byte for byte. The test also checks the merged candidates against the logits.

The diagnostic build in `checks-7e1/projections.py` compares 1,130 captures
per row (8,299,072 bytes) including both cards' XMX outputs, active cells,
routes and mixer residuals. All match solo exactly (`projections8.log`).
The [slot isolation](#slot-isolation-checks) replay passes 11 idle-peer
audits, restore and page reuse. Forced and live runs match the archived
plans, tokens, logits and greedy IDs on both sequences. All 44 full-logit
comparisons pass (`admit.log`, `logits.log`).

The shared code passes 18 native tests before and after. The host suite
passes 532 tests before and 533 after, including the new placement budget
test. The driver-backed two-card Qwen short KL dump matches
`checks-7d-qwen/head-short-driver/dump.bin` byte for byte over 4,955 positions.

The [same-input gate](#same-input-mixer-checks) gives byte-identical
short and long TSVs to `checks-7c4b`. Of 2,090 comparisons, 2,029 meet
the literal 1.5× ratios on both placements. The same 61 miss on both.
There are no split-only misses. All pass the original combined rule.

## Served batched split

`checks-7e1/` holds the [served matrix](#served-benchmark-method) at
context 8,704. Eight slots fit, the API limit. All 99 streams return
257 tokens without prefix reuse. The table gives mean aggregate tokens/s
over three runs, the mean time between the earliest and latest first
scheduler events, and ordinary decode steps summed over the runs.
The step column reads `live rows × steps`. Prompt writers are separate.

| Slots | Prompt | Prefill | Decode [range] | First gap (s) | Ordinary steps |
|---:|---:|---:|---:|---:|---|
| 1 | 128 | 110.01 | 44.35 [44.07–44.51] | 0 | 1 × 768 |
| 1 | 2,048 | 397.93 | 43.87 [43.78–43.96] | 0 | 1 × 768 |
| 1 | 8,192 | 401.25 | 43.17 [42.89–43.61] | 0 | 1 × 768 |
| 2 | 128 | 111.88 | 81.28 [80.85–81.67] | <0.001 | 2 × 768 |
| 2 | 2,048 | 396.53 | 43.89 [43.65–44.04] | 5.20 | 1 × 3, 2 × 765 |
| 2 | 8,192 | 334.13 | 15.99 [15.29–16.40] | 26.14 | 1 × 1,535 |
| 8 | 128 | 110.35 | 152.23 [148.83–155.73] | 4.42 | 8 × 768 |
| 8 | 2,048 | 219.31 | 27.06 [25.94–28.37] | 69.46 | 1 × 1,398, 2 × 1,586, 3 × 511 |
| 8 | 8,192 | 296.80 | 10.09 [10.09–10.10] | 196.76 | 1 × 5,629, 2 × 255 |

At 128 tokens, two slots reach 1.84× the [serial rate](#served-split-with-chained-decode).
The 1,533 paired steps in the two-slot run average 24.92 ms, or
12.46 ms/row against the 15.87 ms estimate. Eight live rows take
35.28 ms, or 4.41 ms/row. `NANO_STEP` measures the native call.
Aggregate decode includes gaps from the first scheduler event to the
last across all requests, so it can fall well below the native rate.

No step in this matrix has four live rows. A separate four-slot control
at 128 prompt tokens gives 768 four-row steps across three runs.
They average 30.77 ms, or 7.69 ms/row against the 12.43 ms estimate.
Aggregate decode is 130.13 [125.62–137.46] tokens/s (`control4.analysis.log`).
The arena uses 13 GiB of locked 1 GiB HugeTLB pages, with no ordinary
remainder or disk experts. System swap in/out is 6,956/5,478 pages.

At 8,192 tokens the two-slot scheduler never pairs ordinary rows.
With eight slots, 255 steps have two rows and none have more. The mean
of individual stream rates is 41.18 and 39.60 tokens/s respectively
(`results.log`). The gap between starts accounts for the low aggregate
rate. At 2,048 tokens, two-slot response hashes swap between the first
two repeats relative to the serial run. Both pairs occur in both builds.

The one-, two- and eight-slot arenas use 12, 12 and 14 GiB of locked
1 GiB HugeTLB pages with no ordinary remainder or disk experts. System
swap in/out in pages is 12,548/4,942, 19,141/57,665 and 289,821/18,451.
`review.log` gives backing, swap and Loki checks per run. No copy-engine
or binding errors appear. External `xpu-smi` events recur.

## Served split with chained decode

The one-slot average rises from [40.78](#served-split-before-chaining) to
43.92 tokens/s (+7.7%), 60.5% above the [one-card control](#one-b60-with-freed-host-memory).
`checks-7c4b/` holds the same [served matrix](#served-benchmark-method),
with three repetitions at context 8,704. All 27 streams return 257 tokens
with zero prefix reuse. Rates are aggregate tokens/s, mean [range]. TTFT
is mean seconds to visible text in request order. Gaps are means of each
run's scheduler percentiles in ms.

| Slots | Prompt | Prefill | Decode | TTFT | p50 | p95 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 117.79 [112.61–125.28] | 44.33 [43.89–44.79] | 1.13 | 22.34 | 23.79 |
| 1 | 2,048 | 401.97 [397.21–406.74] | 44.12 [43.75–44.32] | 5.12 | 22.49 | 23.36 |
| 1 | 8,192 | 401.87 [399.74–404.01] | 43.31 [42.53–43.92] | 20.42 | 22.87 | 24.64 |
| 2 | 128 | 107.36 [103.05–110.18] | 44.13 [43.84–44.62] | 2.46 / 2.46 | 44.98 | 46.88 |
| 2 | 2,048 | 396.64 [390.05–403.49] | 30.38 [30.15–30.73] | 10.35 / 10.37 | 45.39 | 47.61 |
| 2 | 8,192 | 339.47 [336.86–343.17] | 16.39 [16.25–16.49] | 31.38 / 39.86 | 22.80 | 23.79 |

Both runs use the same expert placement as before chaining. The one-slot
routing counts are byte-identical. Two slots still run ordinary rows
serially. `NANO_STEP` measures each forward including its timing output.
The second-row mean includes zero for steps with only one row.

| Prompt | Two-row steps / steps per repeat | First ms | Second ms | Total ms |
|---:|---:|---:|---:|---:|
| 128 | 256 / 256 | 22.706 | 22.607 | 45.313 |
| 2,048 | 255 / 256 | 22.848 | 22.748 | 45.596 |
| 8,192 | 0 / 512 | 22.936 | 0 | 22.936 |

At 2,048 one writer runs with the other prompt. At 8,192 the first
stream completes before the second starts decoding. The aggregate rate
includes the intervening prompt work. The streams' first scheduler tokens
are 25.229–25.574 seconds apart.

At 2,048 with two slots, both response hashes differ from the earlier
matrix in the second repetition. The students request produces visible
text first. Reversing launch order on `482592b4` reproduces both hashes
(`order-check.log`). The other 25 streams match the earlier matrix.
Two-slot routing files differ, including a change from six packed writers
to three. With `NANO_BENCH` and route counting off, all three one-slot
hashes match the chained matrix.

### Cost per chained row

One-slot ordinary forward time falls from 24.375 to 22.739 ms, a saving
of 1.636 ms. The host issues one list per card. Its 16.438 ms servicing
requests includes 15.668 ms polling and 0.770 ms handling them. This
overlaps GPU work. The final two fences take 2.887 ms together. Compare
the whole 19.325 ms service and fence interval with 19.845 ms in fences
before chaining. Time outside those intervals falls from 4.530 to
3.414 ms, including 2.689 ms recording and 0.051 ms submitting the
chained lists. These are host intervals, not an attribution of GPU idle time.

The resident product interval grows from 2.292 to 2.461 ms per row,
including device construction of the live groups. CPU miss compute rises
from 0.686 to 0.742 ms. The 0.209 ms device join includes every layer's
mask check. Before chaining the 0.075 ms host join counted only pending
futures after a list completed. These intervals measure different work.

Mean ms per scheduler step from a separate one-cycle replay with paired
timestamps. Lengths carry equal weight. Send, peer wait, join and expert
time are included in the list spans. `analysis.log` has the individual lengths.

| Slots | Card | Non-MoE | MoE | Experts | Send | Peer wait | Join | Host fence | Syncs |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | D128 | 11.573 | 7.829 | 2.436 | 0.231 | 0.173 | 0.141 | 2.897 | 1 |
| 1 | D129 | 11.573 | 7.817 | 2.438 | 0.233 | 0.230 | 0.142 | 0.001 | 1 |
| 2 | D128 | 19.212 | 13.057 | 4.061 | 0.381 | 0.282 | 0.260 | 4.817 | 1.665 |
| 2 | D129 | 19.221 | 13.030 | 4.043 | 0.381 | 0.421 | 0.259 | 0.002 | 1.665 |

`gaps.log` replays `482592b4` with device timestamps from the end of
each list to the start of the next in the same row. For one slot the
197.27 gaps per card total 5.112 ms on D128 and 5.238 ms on D129
(25.9 and 26.5 µs per gap). At two slots they total 8.557 and
8.789 ms per scheduler step. A chained row has no gaps between lists.
These gaps include time the host spends recording. They overlap the host
intervals above. Recording now precedes the single submission.

One-slot device changes in ms, chained minus the gap replay (`compare.log`):

| Card | Non-MoE | MoE | Experts | Send | Peer wait |
|---|---:|---:|---:|---:|---:|
| D128 | −0.279 | +0.098 | +0.172 | −0.023 | −0.067 |
| D129 | −0.232 | +0.167 | +0.168 | −0.020 | +0.077 |

The host candidate merge takes 0.0046 ms, versus 0.0044 in the gap replay.
Two slots take 0.0075 versus 0.0072 ms per step.

### Chained decode checks

`checks-7c4b/iso/` repeats the [same-input checks](#same-input-mixer-checks).
For decode the list saves each block output and both residual replicas
before copying in the corresponding one-card residual. No intermediate
fence is needed to substitute the next input. Both runs have identical
normalized inputs, gate activations, down projections, routes, GDP states,
scores and head inputs. All 4,760 short and 21,569,536 long active cells
match, including 2,336 sparse rows checked against a stable sort.
Both FP64 result tables match `checks-7c3c/` byte for byte. Of 2,090
comparisons, 2,029 pass the literal FP64 test on both paths, 61 miss
on both and none fail only on the split. All pass the original combined
rule. The largest relative L2 difference between the two paths is 0.00114317.

The native build without the substitution overlay reproduces the previous
split's plans, token IDs, full logits and greedy predictions byte for byte
on all four short/long, forced/live trajectories. All 44 HF logit checks
pass with the archived one-card control. The slot test passes all nine
idle-peer checks, checkpoint restore, page reuse, isolation and logits.
Its four ordinary decode rows and the trajectories' 18 decode rows all
emit `NANO_CHAIN`.

Before and after the doorbell extraction, 18 native CPU tests and 532 host
tests pass. Both Qwen kernel variants build on both target IPs. The native
router and grouped router binaries differ beyond the two common changed
words in the other kernels (`qwen-detail.log`). This run does not test
Qwen inference. The build script includes `nemochonk_forward` so each
build compiles its own mixer kernels.

All 19 launches set `ENGINE_UNLOCKED_ARENA=1` and `--mem-floor 5`.
The arenas are locked, entirely backed by 1 GiB HugeTLB pages. Minimum
sampled available memory is 28,057,788 KiB. No foreign activity, copy-engine
or binding errors appear. `review.log` includes the Loki queries and backing
lines. Swap counts are host-wide pages including probes. The admission
checks overlap the CPU oracle. The two smoke builds precede the final
matrix. `profile-smoke1` uses CPU events, `profile-bell1` uses doorbells.

| Run | Locked GiB | Swap in / out |
|---|---:|---:|
| profile-smoke1 | 12 | 614 / 54 |
| profile-bell1 | 12 | 3,169 / 10,312 |
| matrix1 | 12 | 38,941 / 5,833 |
| matrix2 | 12 | 11,327 / 11,311 |
| profile1 | 12 | 7,675 / 0 |
| profile2 | 12 | 3,201 / 0 |
| profile-gaps1 | 12 | 1,461 / 0 |
| profile-gaps2 | 12 | 9,237 / 0 |
| short-one | 13 | 791 / 0 |
| short-two | 13 | 1,237 / 0 |
| long-one | 13 | 7,428 / 68,863 |
| long-two | 13 | 11,941 / 80,088 |
| admit-short-forced | 13 | 3,478 / 21 |
| admit-short-live | 13 | 3,365 / 35 |
| admit-long-forced | 13 | 6,674 / 7,904 |
| admit-long-live | 13 | 10,538 / 2,080 |
| admit-slots-live | 12 | 6,646 / 697 |
| reverse2 | 12 | 3,031 / 1,744 |
| untimed1 | 12 | 3,922 / 1,807 |

## Served split before chaining

`checks-7c4a/` holds the two-card runs on `02a36ad` with the normal planner,
context 8,704, the shipped routing profile and [served benchmark method](#served-benchmark-method).
All 27 streams finish at 257 tokens with no prefix reuse. The first request
is the one-card control request. Two slots add the students request.
Rates are aggregate tokens/s, mean [range] across three runs. TTFT is
mean seconds to visible text in request order. Gaps are means of each run's
scheduler percentiles in ms.

| Slots | Prompt | Prefill | Decode | TTFT | p50 | p95 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 111.94 [110.83–113.63] | 40.80 [39.42–41.58] | 1.19 | 24.08 | 25.47 |
| 1 | 2,048 | 401.67 [395.37–406.91] | 41.04 [40.71–41.24] | 5.13 | 24.19 | 25.48 |
| 1 | 8,192 | 401.81 [397.63–406.69] | 40.51 [39.64–40.96] | 20.43 | 24.45 | 25.92 |
| 2 | 128 | 112.66 [102.48–124.67] | 41.37 [41.23–41.53] | 2.35 / 2.35 | 48.09 | 50.39 |
| 2 | 2,048 | 403.81 [402.65–405.15] | 29.25 [29.12–29.35] | 10.15 / 10.20 | 48.43 | 50.40 |
| 2 | 8,192 | 332.76 [332.19–333.46] | 15.57 [15.52–15.63] | 31.51 / 40.45 | 24.38 | 25.54 |

One-slot decode gains 49.0% over [27.36](#one-b60-with-freed-host-memory).
Two slots execute separate forwards. Aggregate decode includes prompt work
after the first scheduler token. At 2,048 the first stream has one gap of
5.057–5.091 s. At 8,192 the first scheduler tokens are 26.488–26.670 s
apart. Either request can go first. Visible TTFT is 22.55–22.81 s for the
earlier one and 49.18–49.37 s for the later one. The 511 ordinary rows
take 511 steps, versus 256 steps for 511 rows at 2,048. In each case
one more writer shares a prompt run.

Mean ms per scheduler step for ordinary decode, excluding those writers.
GPU experts sum the slower card per layer. Fence time includes GPU execution.
Join is one shared CPU miss worker wait. Neither is an extra charge on top of wall time.

| Slots | Prompt | Wall | Non-MoE | MoE | GPU experts | CPU | Join | Fence | Host syncs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | All | 24.375 | 14.758 | 9.617 | 2.292 | 0.686 | 0.075 | 19.845 | 396.55 |
| 2 | 128 | 48.290 | 28.958 | 19.332 | 4.553 | 1.862 | 0.213 | 39.177 | 799.22 |
| 2 | 2,048 | 48.505 | 29.414 | 19.091 | 4.581 | 1.306 | 0.117 | 39.629 | 791.05 |
| 2 | 8,192 | 24.492 | 14.932 | 9.560 | 2.296 | 0.644 | 0.053 | 20.047 | 396.34 |

The planner and loader place 10,565 experts across both GPUs and 3,771
in host memory for one slot, 10,495 and 3,841 for two. No disk reads.
One slot hits GPU weights for 629,451 of 645,120 decode ranks. The CPU
handles 15,669 misses. For two slots the counts are 1,253,061 and 35,499.
The prompt path stages 612,801 and 1,184,364 missed ranks respectively
for GPU execution, including six packed writers in the two-slot run.

### Per-card decode before chaining

`NANO_BENCH=1 NANO_PAIR_BENCH=1` adds timestamps and barriers to a separate
one-cycle replay. One slot averages 24.931 ms per forward with these probes.
All nine visible response hashes match the corresponding matrix cases.
For the engineers request, hashes differ between one and two slots at
128 and 2,048. The runs use different placements and prompt batches.

Mean ms per scheduler step, with the three lengths weighted equally.
Device timestamps span each list, grouped by whether it runs inside MoE.
Experts, send and peer wait are included in the list times. Send includes
the copy and signal. Peer measures the subsequent event wait. Both include
probe barriers. Each row exchanges 73 times at 128 and 81 at longer lengths.
The host waits on D128 first, so D129 fence time measures only the remainder.

| Slots | Card | Non-MoE | MoE | Experts | Send | Peer | Host fence | Syncs |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | D128 | 11.850 | 7.731 | 2.264 | 0.253 | 0.248 | 19.980 | 198.27 |
| 1 | D129 | 11.803 | 7.651 | 2.269 | 0.253 | 0.151 | 0.171 | 198.27 |
| 2 | D128 | 19.652 | 12.905 | 3.778 | 0.418 | 0.404 | 33.214 | 331.10 |
| 2 | D129 | 19.575 | 12.741 | 3.775 | 0.416 | 0.248 | 0.282 | 331.10 |

The shared worker join takes 0.047 / 0.111 ms for one / two slots.
The host candidate merge takes 0.004 / 0.007 ms. `profile.log` breaks
out each length. The one-slot forward spends 4.780 ms outside host
fence waits, including list construction, submission and CPU joins.

All five launches use `ENGINE_UNLOCKED_ARENA=1` and `--mem-floor 5`.
Each maps 12,884,901,888 B locked on 1 GiB HugeTLB pages, with no
ordinary backing. Minimum available RAM across runs is 31.18 GiB.
Loki finds no copy-engine or binding errors. No foreign activity appears.
Host swap pages in/out including probes:

| Run | In | Out |
|---|---:|---:|
| Matrix, one slot | 39,912 | 168 |
| Matrix, two slots | 56,441 | 440 |
| Profile, missing `gdn_bf16.bin`, no tokens | 638 | 0 |
| Profile, one slot | 1,207 | 37 |
| Profile, two slots | 34,547 | 11 |

Both completed profiles mount the matrix kernel binaries read-only.
`commands.txt`, `binaries.txt` and `review.log` record the launches and checks.

## One B60 with freed host memory

`checks-7b/` under the checkpoint holds the D129 control at `dbfa0f2`.
It uses the [held-out requests](#held-out-routing-comparison), one slot,
8,704 context, eight checkpoints, no draft and the shipped calibrated
profile. The cases and the per-expert prompt and decode counts match
`checks-6c/342-6c-held/` byte for byte. All nine response hashes match.
Each response has 257 tokens and 256 timed decode intervals. The mean
of the nine server rates rises from 14.99 to 27.36 tokens/s (+82.49%).
The archived profile is `checks-6c/342-6c-cal/nemochonk-routing_profile.tsv`.
The empty file in `342-6c-held/` is the mount point under the bind mount.

| Prompt tokens | Prefill tok/s | First visible token (s) | Decode tok/s, three runs | Mean | Mean p95 gap (ms) |
|---:|---:|---:|---|---:|---:|
| 128 | 76.84 | 1.73 | 26.80 / 26.76 / 26.93 | 26.83 | 47.17 |
| 2,048 | 250.51 | 8.23 | 27.82 / 27.59 / 27.63 | 27.68 | 42.47 |
| 8,192 | 247.03 | 33.23 | 27.48 / 27.57 / 27.65 | 27.56 | 42.87 |

The shared planner sees 33,030,565,888 B available and budgets
27,660,714,016 B with `--mem-floor 5`. The loader matches the plan:

| Packed expert bytes | GPU | Host arena | Disk |
|---|---:|---:|---:|
| Smaller arena | 12,844,597,248 | 7,002,193,920 | 28,068,937,728 |
| Freed RAM | 12,844,597,248 | 24,145,035,264 | 10,926,096,384 |

The 7,224 host experts fit 321 to a 1 GiB piece. The allocator budgets
the last partial piece too. Of 34 free, unreserved pages, the arena uses
23. `342-7b-freed/server.log` reports the mappings from `/proc/self/smaps`:

```text
engine: the arena: 0.01 s; locked in memory; resident bytes: HugeTLB 1 GiB 24696061952, HugeTLB 2 MiB 0, THP 0, ordinary 0
```

HugeTLB cannot swap. `ENGINE_UNLOCKED_ARENA=1` permits a fallback.
The Python fit report warns that the arena is unlocked based on that
flag alone (`engine/process.py`). Its 0.00 GiB counts `AnonHugePages`
only (`engine/fit.py`), which excludes explicit HugeTLB.

Mean ms per decode interval, with [overlapping counters](#held-out-routing-comparison):

| Arena | Step | GPU experts | CPU | Disk wait | Overlap | Join | Non-MoE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Smaller | 67.545 | 3.086 | 10.112 | 29.861 | 5.684 | 34.529 | 20.212 |
| Freed RAM | 36.561 | 3.075 | 5.735 | 3.482 | 4.307 | 4.964 | 19.933 |

The worker join accounts for 29.57 ms of the 30.98 ms reduction.
Of 645,120 decode assignments, 489,408 still hit the GPU. Host hits
rise from 71,670 to 143,388 and disk hits fall from 84,042 to 12,324
(13.03% to 1.91%). Aligned decode reads fall from 282,273,546,240 to
41,392,865,280 B. Across 31,104 prompt rows, disk assignments fall from
2,322,492 to 491,556 and aligned reads from 354,257,633,280 to
112,248,422,400 B. Prompt misses still run on the GPU. Arena size,
page backing and host load changed together.

Minimum available RAM is 30.39 GiB. Host swap pages in/out are
13,837/0 from before load through engine exit (163,801/161,325 with
less RAM), or 14,009/0 including the outer checks. Two startup attempts
served no requests: the client check lacked process ancestry (298/0),
then a transient 28,672 B D128 increase stopped startup (449/0).
The completed run checks D129 ancestry and resamples any D128 increase.
The approved Chromium client on D128 reports zero VRAM and execution
cycles. The 53 D128 and wake checks found no sustained increase or
Qwen wake. Both cards returned to 27,267,072 B used. No copy-engine
reset or binding error matched the kernel queries in `342-7b-review.log`.

### Peer copies

Both cards report 25,669,140,480 B total and 25,641,873,408 B free
before the probe. The normal 1 GiB reserve leaves 24,595,398,656 B
per card before model allocations. Level Zero reports peer access in
both directions and no peer atomics. `342-7b-peer.cpp` times 32
synchronous pushes of 64 MiB per direction after warmup and verifies
the destination against the source pattern. D128 (`03:00.0`) to D129
(`08:00.0`) reaches 22.327 GB/s, the reverse 22.428 GB/s.
The probe records 98/0 host swap pages in/out. Bulk transfers do not
measure per-layer synchronization.

## Two B60s and freed host memory (projection)

This is an offline calculation for one slot at context 8,704. The shared
planner uses 25,669,140,480 B for each card, matching the
[two Sysman readings](#peer-copies), with the normal reserve, eight
checkpoint buffers and no draft. `342-6d-plan.log` records the inputs and boundary check.

| Packed expert bytes | Device total | Host arena | Disk |
|---|---:|---:|---:|
| One B60, original benchmark | 12,844,597,248 | 7,002,193,920 | 28,068,937,728 |
| Two B60s, same available host memory | 35,311,779,840 | 7,002,193,920 | 5,601,755,136 |
| Two B60s, enough host memory | 35,311,779,840 | 12,603,949,056 | 0 |

Each expert occupies 3,342,336 B. The split leaves 17,657,312,578 B free
per card for 1,671,168 B expert slices, enough for 10,565 of 14,336 experts across the
pair. The other 3,771 need host storage. The minimum available memory in
the planner is 12,603,949,056 B of experts + 227,278,880 B of checkpoints
plus 67,174,400 B of rings + 3 GiB estimated working set + 5 GiB floor =
21,488,336,928 B (20.013 GiB). This is a placement threshold, not assurance
of residency under memory pressure. A second card alone still leaves a disk
tier at the original host budget.

`checks-6c/342-6d-project.sh` applies the frozen profile's per-layer ranking to the
held-out **decode** counts. This reproduces the measured one-card tier
totals exactly: 489,408 GPU, 71,670 host and 84,042 disk. The two-card
plan would put 628,767 of the same 645,120 assignments on the GPUs
(97.47%) and 16,353 in RAM. The held-out counts measure coverage;
they never select which experts to cache.

Estimate the exposed host tail by replacing the measured worker join.
The smaller-arena step averages 67.545 ms. Removing the 34.529 ms join leaves
33.016 ms, including the resident list. Scale 10.112 ms of CPU work by
`16,353 / (71,670 + 84,042) = 0.1050` and charge all 1.062 ms to the
critical path. Do not subtract disk wait again. With no disk reads:

| Assumed net cost of splitting a token | Estimated step | Estimated tokens/s |
|---:|---:|---:|
| 0 ms | 34.08 ms | 29.34 |
| 5 ms | 39.08 ms | 25.59 |
| 10 ms | 44.08 ms | 22.69 |

These are sensitivity cases, not bounds. The added cost covers transfers,
barriers and the net change in GPU work. The calculation otherwise holds
non-join time and routing fixed. Smaller batches can lose CPU efficiency;
charging the full present CPU time with zero split overhead gives 23.19
tokens/s. Placement can change the generated sequence. The decode
formula does not predict prefill: the prompt path already overlaps reads
with GPU work and reuses one staged expert across many rows.

## Physical split design (proposed)

Keep one engine, scheduler and slot table. Split every layer across both
cards ([ADR-0023](docs/adr/0023-two-cards-tensor-split.md)).

### Shared implementation and ownership

Use `engine/memory_plan.py:plan` and `_layer_experts` with the existing
`SplitKind` rules in `engine/models/{qwen4exp,nemochonk}/split.py`.
The [split load check](#two-card-load-check) uses Nano's `card_slice`.
Qwen `Model::mat`, `load_card` and `load_experts` use the range checks
and gathers in `core/load/split.h`. Nano uses the same column gather
after `DirectReader` reads each tile. Safetensors spans,
BF16 conversion with matching scale groups and separate MXFP4 planes
belong in Nano `load_weights` and `Residency`, outside GGUF conversion.

| Tensor or state | Each card |
|---|---|
| Embedding and output | Gather 1,536 embedding columns from each into both residuals. Project 131,072 vocabulary rows locally. Share Qwen `record_head`/`step`'s `topk_rows` and host merge by logit then token ID. |
| GDP | Own 12 heads with their convolution history, gates and FP32 state per slot. Keep all three ordered updates per head. Offset replicated `o_norm` by `card × 768`. Split O by input columns. |
| Attention | Eight Q heads and corresponding O columns. Both need the single BF16 KV head, so both store it under the same page IDs. Replicate index projections, split index keys by page parity. |
| Dense and shared FFNs | W1 rows and matching W2 columns: 6,144 dense or 2,048 shared channels. Replicate residual streams, norms, shortcut reader, router and latent projections. |
| Routed experts | Same IDs and slots via `apply_placement` and `core/load/routing.h:expert_order`. Split each expert's 4,096 hidden channels equally, W1 rows and W2 columns with corresponding 32-value scale blocks. |

Parameterize `GDP::record` and `gdn_bf16.cl` by local heads, retaining
the shared `gdn_step` recurrence. `Mixers::save/load` gathers/scatters
both shards in canonical head order with one slot position. Use
`SeqState` page classes and Qwen's candidate exchange (`Model::record`,
`prompt_runs`). Extend `MQA::select` and `kernels/include/indexer.h`
for causal **tokens**, not pooled blocks: merge up to 2,048 score/position
pairs per side in logical order with the existing tie rule. Write keys
even for dense prefixes.

Use the same packed slice for `Experts::record` and `Staging::record`.
Stage prompt misses on both GPUs. Card 0 submits each whole decode
miss once through `Misses::submit` and `CpuExperts::compute_many`.
Both cards consume that host result once per rank.

### Exchanges and first measurement

Qwen `Model::record` and `step` share `Exchange`, `submit_step` and
`wait_step` in `core/ze/ze.h` with the exchange benchmark.
One context, per-card queues and submitters. Submit both lists before
waiting, including across the prompt's synchronous mixer and MoE boundaries.
Alternate receive buffers, order reuse after the peer consumes them
and reset events only after both lists finish.
Use peer copies with event signals, no peer atomics
([ADR-0030](docs/adr/0030-exchanges-into-the-other-card.md)).

Per decode row: one embedding gather, 32 GDP and eight attention O sums,
four dense W2 sums and 28 MoE exchanges: **73 bidirectional rounds**,
**81** when the causal prefix exceeds 2,048. The extra eight merge index
candidates before attention. Pack shared W2 and ten 768-wide expert
partials together. Add FP32 halves in card order before BF16 rounding,
per rank before `route_sum`, then `Router::finish`, `route_add` and
the residual write. Count the final host candidate join and CPU miss
waits separately.

The [one-row benchmark](#one-row-exchanges) measures the dependency
chain separately from the model arithmetic.

### Placement and acceptance

Start with the [conservative plan](#two-b60s-and-freed-host-memory-projection):
10,565 split experts, 3,771 whole in 12 HugeTLB pieces, zero disk at the
measured RAM with 5 GiB free. Replan from fresh capacities, charging
local GDP and index keys, replicated KV, alignment and exchange scratch.
Check loader bytes against the new plan before claiming placement.

For parity, cap both runs to the same one-card expert IDs **and tiers**
per layer. Reassemble slices, compare forced then live routes, all 72
residuals, recurrent state, selected cells and full logits on fixed short
and long continuations. Apply the [original HF or independent FP64
rule](#what-the-correctness-checks-establish) to each run. Check checkpoint
restore, page reuse and [slot isolation](#slot-isolation-checks) on both
cards. Run Qwen host and native regressions before and after extracting
shared code. Measure natural placement separately.

### Measurements for the split

1. Measure both cards' usable memory and available host RAM. Compare planner
   and loader bytes, actual page backing, swap deltas, disk reads and kernel
   errors. Confirm that the arena stays resident.
2. Use the [calibrated D129 control](#one-b60-with-freed-host-memory).
   Record prompt and decode routing separately, including CPU misses and
   worker joins. A comparison with the original profile at these larger
   capacities remains unmeasured.
3. Implement and check the physical split before timing it. Verify per-card
   weight slices, page ownership, reductions, GDP state and logits against
   the single-card reference. Measure peer transfer and barrier time.
4. Repeat the served matrix on both cards with 256 decode intervals, at
   least three repetitions, one and two slots and maximum fitting concurrency.
   Record TTFT, token latency tails, packed writer rows and aggregate throughput.
5. Run Qwen3.8 IQ3_S main versus branch end to end on the same hardware.
   Include the short Q8 prompt and streamed-cache cases. The smaller Qwen4
   checkpoint needs a newer model implementation than the spike base.

## Two-card forward check

With two visible cards the planner appends a `card_slice` manifest
after the 28 placement rows. The pool has equal numbers of even and odd
pages. Both lists submit before either host wait. Prompt runs synchronize
at mixer and MoE boundaries. Each ordinary decode row chains the full
forward from embedding to vocabulary candidates on one list per card.
The [exchange benchmark](#two-card-decode-decision) measures peer rounds
in isolation.

Each peer copy signals a distinct event. Alternating mixer buffers protect
the preceding round's input until both sides have reached the next round.
The cards use separate receive space for embedding, dense FFNs and MoEs.
Between two uses of a dense or MoE buffer there is always another exchange.
Both fences complete before `submit_step` resets the events for the next row.

Each card forms MXFP4 groups from the live gate IDs and slot map on the GPU.
Card zero publishes the IDs and projected BF16 input to host memory. While
the lists run, the submitting thread reads the 28 requests in order and
runs missed ranks on the shared CPU pool. The CPU and GPUs use Qwen's
bounded [doorbell](docs/measurements/MEASUREMENTS.md#2026-10-11-doorbell)
protocol. A layer with no misses needs no CPU response. Otherwise both cards
wait for one answer before `route_sum`. Separate host buffers per layer
keep answers live through the final fences. Those fences protect the host
candidate merge before sampling. No intermediate list completion is required,
including for the trace: diagnostic copies are recorded in place and checked
after completion.

Each rank owns 12 GDP heads and eight query heads. Both keep the single
KV head. The physical page parity selects the index-key owner. Each rank
returns up to 2,048 candidates in logical order. Merging by position before
the final selection keeps the tie break independent of card order.
The ranks add FP32 partials in card order before BF16 rounding. A prompt
miss stages both halves from one whole expert. A decode miss runs once
on the shared CPU workers. Both ranks read that result at the missed route
position, without adding it twice.

The shared planner uses the measured 25,669,140,480 bytes per B60,
current available host memory, a 16 GiB host cap and a 5 GiB floor. At
context 4,096 and one slot the one-card profile places 3,857 experts
on GPU, 4,088 in the arena and 6,391 on disk. The paired run uses the
same layer counts and all 512 priority counts per layer. Packed GPU bytes
are 12,891,389,952 on D129 alone and 6,445,694,976 on each card together.
The 13,663,469,568 host bytes occupy 13 locked 1 GiB HugeTLB pieces with
`ENGINE_UNLOCKED_ARENA=1`. Disk payload is 21,360,869,376 bytes.

[`check_nemochonk_parity.py`](tools/check_nemochonk_parity.py) uses fixed
27+7 and 2,338+2 token inputs. Forced runs use the saved HF IDs and weights.
In live runs each trajectory selects its own routes. Each step checks
72 residuals, 32 GDP states, eight sets of causal selections and the
262,144 logits for the next token. The [FP64 rule](#what-the-correctness-checks-establish)
applies independently to each device configuration. The checker reports
the device's own score cutoff separately and retains the HF cutoff test
even when the preceding residuals already differ.

All four checker invocations exit 1. Each cell below gives failures
on D129 alone / both cards. The short run has 576 residual and 256 state
checks per configuration. The long run has 216 and 96. The last column
counts queries with a selection difference outside one BF16 ULP of the
HF cutoff. All 2,336 sparse queries per long run respect the ranking
of the device's own scores. The HF test also reflects upstream drift.

| Input and routes | Residual | GDP state | HF cutoff |
|---|---:|---:|---:|
| Short forced | 50 / 76 | 18 / 20 | 0 / 0 |
| Long forced | 9 / 25 | 7 / 14 | 1,355 / 1,380 |
| Short live | 100 / 103 | 15 / 10 | 0 / 0 |
| Long live | 59 / 16 | 16 / 6 | 1,836 / 1,851 |

All forced failures on residuals and states exceed the FP64 peak limit
alone. Live failures include relative L2. Across both live inputs,
19,572 of 66,472 expert sets differ from HF on D129, 19,983 on the pair,
and 19,747 between the two runs. The forced IDs and weights match HF
bit for bit. All 44 full-logit checks pass, including top token. Maximum
KL(HF‖device) is 0.000866843 on D129 and 0.000339601 on the pair.
`checks-7c3/342-7c3-*-check.log` holds per-step errors and route counts.
The archive includes the GPU traces and hashes for the independent FP64
files. `342-7c3-commands.log` gives the commands to regenerate them.

In forced short decode step 7 the first GDP residual matches HF exactly
on both configurations. The next dense residual fails on both. HF rounds
W1 to BF16 before activation. Native keeps FP32 through activation.
Channel 6,728 gives 192 versus 193 after BF16 rounding. The W2 result at
channel 47 rounds to −115 versus −115.5, and residual `[2,47]` to −8.375
versus −8.4375. The independent FP64 trajectory gives −8.3810554.
`342-7c3-dense-final.log` isolates this difference. It does not account
for all failures.

[`nemochonk_slots`](core/tests/nemochonk_slots.cpp) restores a 2,051-token
prefix, recycles a dirty page and copies partial pages of both parities.
The two continuations run separately, then together in opposite prompt
and decode orders. Checkpoint bytes, full logits and returned candidates
match. All nine peer-state comparisons pass on the two-card model.

The eight forward replays also read the actual cell counts on each card
and compare peer route IDs and weight bits. Each replay reproduces its
own placement, residuals, logits, greedy IDs, routes, GDP states, selected
cells and raw scores byte for byte (`342-7c3-audit.log`).

All 17 GPU runs use `ENGINE_UNLOCKED_ARENA=1`. Native accounting reports
13,958,643,712 locked HugeTLB bytes in 1 GiB pages and zero ordinary,
THP or 2 MiB HugeTLB bytes in each arena. Minimum available host memory
is 29,897,740 KiB. `342-7c3-review.log` shows no copy-engine resets,
binding errors or Qwen wakes. Swap counters are system-wide page deltas
(`pswpin/pswpout`); the CPU reference runs concurrently.

| Input and routes | D129 | Two cards | D129 replay | Two-card replay |
|---|---:|---:|---:|---:|
| Short forced | 815/1 | 862/19098 | 1635/0 | 1128/0 |
| Long forced | 4821/128372 | 2478/0 | 1682/0 | 2325/0 |
| Short live | 5922/0 | 3402/0 | 903/0 | 6661/0 |
| Long live | 7098/0 | 4008/0 | 1524/0 | 1763/0 |
| Slot isolation | — | 7966/0 | — | — |

### Same-input mixer checks

`checks-7c3c/` uses the live routes and matched placement above. The
short prompt has 27 tokens and seven decode steps. The long prompt has
2,338 tokens and two decode steps. The instrumented D129 run reproduces
all seven original trace files for each length. The split records its
own output before loading the corresponding D129 residual on both cards
for the next entry. This also supplies the pre-mixer shortcut to MoE.
The caches start empty and advance on each card.

All 72 normalized inputs, the shortcut inputs, embedding output, latent
down projections and head inputs match byte for byte. So do the GDP
states, route IDs and weights, index scores and full logits. All 4,760
short and 21,569,536 long active cell IDs match. The long cell files
differ in unused positions beyond the row counts. A stable sort of the
scores reproduces all 2,336 sparse selections (`cells.log`).

`342c-check.py` runs HF and independent FP64 on the captured BF16
inputs. Each step checks the embedding, 72 block outputs before the
residual write, 32 GDP states, the shared FFN, down projection and
routed sum at each of 28 MoEs, and the full head. The split runs
1,572 decode ranks on GPU and 661 arena and 287 disk misses on CPU.
All prompt ranks run on GPU. Of 138,291 unequal MoE output elements,
4,868 differ only in the shared branch with identical routed sums.
Every other change is on a row with a changed routed sum (`moe.log`).

Both configurations pass the same 2,029 of 2,090 checks with each FP64
error at most 1.5 times HF's, without a floor. They miss the same 61.
With the L2 floor both pass 2,050. With the strict HF alternative both
pass all 2,090 (`summary.log`, `short-checks.tsv`, `long-checks.tsv`).

The largest split versus D129 relative L2 is 0.001143 at short step 3,
MoE 26. The two errors against FP64 are 0.006287 and 0.006271. The
largest peak/RMS is 0.106424 at long prompt GDP 29. Its peak is one
BF16 step, −15.0625 versus −15.125. The state is identical. Both
peak errors against FP64 are 0.389729. These differences are consistent
with splitting FP32 sums before BF16 rounding (`rounding.log`).

The accumulated residual and state failures above remain diagnostics.
The same-input check tests the split. A trajectory compares different
inputs as soon as the preceding residuals diverge.

The four captures use `ENGINE_UNLOCKED_ARENA=1`, a 5 GiB host floor
and 13 GiB fully locked in 1 GiB HugeTLB pages. System swap in/out
in pages is 7948/0 and 681/0 for short one and two cards, 1592/0
and 6759/115379 for long. Loki shows no copy-engine or binding error.

### Two-card admission

`checks-7c3c/planner.py` calls `open_config` without a split flag.
For the four fixed trajectories it limits the device budget to
14,410,336,958 bytes per card to match the control tiers. The placement
files, tokens, full logits and greedy IDs match the guarded two-card
runs byte for byte. All 44 HF logit checks pass with the archived
one-card controls (`regress.log`, `logits.log`).

With both cards' full budgets and two slots the planner places 10,551
experts on GPU and 3,785 in the arena. Checkpoint restore, page reuse,
slot isolation, logits and all nine peer-state comparisons pass.
`342c-commands.txt` lists the commands. `review.log` covers the runs
and 30 seconds on either side. No copy-engine or binding errors or
Qwen wakes appear. All arenas use locked 1 GiB HugeTLB pages with
`ENGINE_UNLOCKED_ARENA=1` and a 5 GiB host floor.

| Two-card run | Arena GiB | pswpin / pswpout |
|---|---:|---:|
| Short forced | 13 | 1673 / 0 |
| Short live | 13 | 362 / 0 |
| Long forced | 13 | 2790 / 69080 |
| Long live | 13 | 3814 / 2028 |
| Two slots | 12 | 20372 / 721 |

### One-card controls for the split

The [held-out requests](#one-b60-with-freed-host-memory) on D129 give
identical IDs on `27abab3` and `c26f9de`: 2,313 of 2,313. Both match
all nine archived text hash prefixes and the full per-expert counts.
`checks-7c3b/held.log` compares the raw IDs captured at `Tokens.encode`
in the two runs. The earlier archive has no ID stream. Both runs use
the same routing plan hash, 23 GiB arena and expert placement as
`checks-7b`. The client reads the archived request bodies directly.

On D129, `27abab3` with the trace hooks in
`checks-7c3b-handover/342-7c3b-hooks.patch` reproduces the one-card
`925921b` traces byte for byte. This covers both lengths and both
routing modes. The 40 file comparisons include placement, inputs,
residuals, states, routes, cells, scores, logits and greedy IDs
(`checks-7c3b/{short,long}-checks.log`). Each run uses the same
13 GiB arena as the [two-card check](#two-card-forward-check).
The four parity checks still exit 1 with the older one-card traces.
The one-card failures predate the shared kernel changes.

`checks-7c3b/parity.tsv` joins the 2,288 checks by case, routing,
step, schedule entry and output. It gives HF and both native errors
against FP64, their ratios and each decision. The L2 floor does not
apply to peak/RMS. At the [dense example](#two-card-forward-check)
both devices have L2 0.003738 and peak/RMS 0.111948 against FP64;
HF has 0.003705 and 0.040044. Keeping W1 in FP32 still gives 2.796
times the HF peak error **after** the activation, W2 and residual write.

| Output | Checks | D129 HF / fallback / fail | Split HF / fallback / fail | Both fail |
|---|---:|---:|---:|---:|
| Residual | 1,584 | 46 / 1,320 / 218 | 46 / 1,318 / 220 | 86 |
| GDP state | 704 | 30 / 618 / 56 | 29 / 625 / 50 | 16 |

The 102 shared failures leave 172 unique to D129 and 168 unique to
the split. These comparisons measure accumulated trajectories. They
do not isolate the local arithmetic of a mixer on identical inputs.
The [earlier long comparison](#accumulated-error-against-fp64)
covers only the live prompt residuals.

### Sparse selection on the fixed trajectories

`checks-7c3b/342b-ranking.py` sorts each causal prefix of the archived
FP32 scores, with lower logical positions first for ties. All 9,344
sparse selections match the device, including the two-card merge.
HF uses `topk` on its own scores. On each long run 175 HF queries tie
at the boundary. All 175 HF sets differ from a stable sort of HF scores.
The scoring inputs are BF16. The dot products and weighted sums are FP32.

The HF test checks **every changed cell** against the HF cutoff. The
boundary gap is a different quantity: HF score at rank 2,048 minus HF
score at rank 2,049, in BF16 ULPs at the first score. The last three
columns partition the failing queries by that gap (`cut.log`).

| Long run | Same set | Changes all within one ULP | Failed, tie | Failed, gap (0,1] | Failed, gap >1 |
|---|---:|---:|---:|---:|---:|
| Forced D129 | 438 | 543 | 123 | 952 | 280 |
| Forced pair | 439 | 517 | 129 | 968 | 283 |
| Live D129 | 270 | 230 | 162 | 1,336 | 338 |
| Live pair | 270 | 215 | 160 | 1,348 | 343 |

`cutoff.tsv` pairs the highest HF score lost with the lowest HF score
added for each failed query. Recomputing the scores in FP64 from saved
HF queries, keys and weights preserves the HF order in all 1,244 wide
cases. Passing the two preceding residuals through the same CPU indexer
with BF16 tensor boundaries and FP64 scoring reverses 1,228 of these
pairs and gives 15 exact zero ties. Upstream drift can thus move cells
well beyond the original boundary. A narrow boundary alone does not
explain all the changes.

For example, on the live pair at entry 5, row 2,304, HF scores positions
686 and 284 at −0.218449 and −0.238681. Native scores are −0.240081
and −0.223819. The replay from native residuals gives −0.240081 and
−0.223820. On the forced pair at entry 39, row 2,310, positions 942
and 506 go from 0.004654 and zero to zero and 0.017213. The HF gap
is 140.60 ULPs. On D129 alone, positions 1,486 and 147 at the same
row go from 0.007466 and zero to two zeroes. The lower position wins.

The remaining wide pair is at entry 12, row 2,213, forced split.
HF scores positions 1,592 and 2,146 at −1.524925 and −1.579076.
The CPU replay from native residuals narrows the difference to 0.001493
but keeps the order. `replay.log` uses the captured device indexer
operands. With the device's normalized input, FP64 query projection
gives scores −1.545951 and −1.546053. Rounding that query to BF16
matches all 512 device elements and reverses the order to −1.543655
and −1.543086. FP64 scoring on captured operands confirms the device
order for all 283 wide forced split pairs. The extra copies leave all
seven output traces byte-identical. The HF cutoff failures count
trajectory differences even when both selectors rank correctly.

### Control run records

`checks-7c3b/342b-commands.txt` lists the commands. `review.log` gives
the arena lines, system-wide swap deltas and Loki queries. All runs
set `ENGINE_UNLOCKED_ARENA=1` and a 5 GiB floor. All allocated arenas
are fully locked in 1 GiB HugeTLB pages. The completed runs have no
copy-engine reset, binding error or Qwen wake in the query windows.
The CPU replay overlaps some native checks.

| Run | Arena GiB | pswpin / pswpout |
|---|---:|---:|
| Served `27abab3` | 23 | 59145 / 0 |
| Served `c26f9de` | 23 | 9969 / 0 |
| Short forced / live, `27abab3` | 13 | 188 / 0 and 245 / 0 |
| Long forced / live, `27abab3` | 13 | 1904 / 4682 and 3041 / 44293 |
| Long forced split with index operands | 13 | 2397 / 60085 |

Three earlier served attempts are excluded. `base-http` stopped one
host expert short of the plan (23 GiB, 390 / 0). The D128 usage guard
stopped `base-ok` during the second request (23 GiB, 440 / 0) and
`base-held` before arena allocation (5561 / 0). Loki shows a D129
copy-engine memory CAT error at the first of these two stops and a
copy-engine reset at the second. Neither check found another client,
Chromium VRAM use or a Qwen wake. Both devices returned to their
idle usage. The completed controls record client details during up
to ten extra probes of a D128 increase.

Both interrupted D129 runs with copy-engine errors use `27abab3` on
one card (`checks-7c3b/342b-run.py`). That build has no split buffers,
peer mappings or paired event pools. The errors coincide with forced
container stops. Their cause within the one-card stack is unknown.
On normal split exits `Pair::run` waits on both lists. Prompt staging
waits for both transfer lists before releasing source data and for both
compute lists before returning. The lists are destroyed before their
event pools, and the runtime outlives the allocations.

## Two-card load check

[`check_nemochonk_split.py`](tools/check_nemochonk_split.py) uses
`model_memory`, `memory_plan` and `card_slice` with the smaller measured
card capacity and current `MemAvailable`. The native
[readback](core/tests/nemochonk_split.cpp) first captures the one-card
trunk on D129 with no experts staged. It compares both devices in 8 MiB
tiles against that 9,996,280,254-byte file. The checker derives axes from
projection roles and shapes separately from the loader. All 393 row
splits, 73 column splits and 590 replicas match byte for byte.

At context 8,704, one slot, eight checkpoints and no draft, both B60s
report 25,669,140,480 B each. Available host memory is 31,774,392,320 B,
the shared plan uses 16,119,627,808 B and the floor is 5 GiB. This is
the conservative state and index budget, before a split forward.

| Bytes | Plan | Readback |
|---|---:|---:|
| Trunk per card | 5,203,172,286 | 5,203,172,286 |
| Packed GPU experts per card | 17,655,889,920 | 17,655,889,920 |
| Whole host experts | 12,603,949,056 | 12,603,949,056 |
| Disk experts | 0 | 0 |

Payload excludes alignment. Rounding each trunk allocation to 256 B
adds 76,098 B per card. Both device counters match the resulting
22,859,138,304 B. All 12 mapped arena pieces are locked 1 GiB HugeTLB,
with no 2 MiB HugeTLB, THP or ordinary pages in either pass.

The shipped profile places 10,565 experts on both cards and 3,771
whole in the arena. A second load reverses the priority within each
layer for coverage only. Together they check both GPU halves of all
14,336 experts against fresh reads of the four original planes per ID,
including W2 scales by column. Host copies match the whole planes.
The one-card capture and the two placements are load tests only.

Before and after extraction, 530 host tests and 18 native tests pass.
The IQ3_S GGUF test also compares gathers to mapped BF16, F32 and
IQ4_NL bytes. On D129, `hc_test` emits the same 4,547,040 bytes of
labels and checked values for Qwen prompt and decode with one and two
partials. The shared exchange benchmark verifies both receivers in
all six chain cases. Neither check is full Qwen inference. The separate
27 GiB n-gram RAM test exceeds the available budget with the floor.

`checks-7c2/` holds commands, logs, manifests and Qwen outputs. Swap
pages in/out including probes: Qwen before 118/0, after 5/0, exchange
24/0, capture 6,462/77,708, interrupted split 10,889/843, complete
split 1,981/0. The monitor stopped the first attempt on a DNS failure.
Loki shows no wake, copy-engine reset or binding error in the run
windows. The complete split sampled at least 30,669,924 KiB available.

## Two-card decode decision

**Go for implementation.** The estimate below clears 1.15 × the
[27.36 tok/s control](#one-b60-with-freed-host-memory), or 31.464 tok/s
(31.782 ms/step). The main uncertainty is how much time shorter products
save in the real lists. The measured incremental peer exchange costs
0.238 ms for the entire sparse chain.

### One-row exchanges

Build `nemochonk_exchange` and run `core/tests/nemochonk_exchange` from
the build tree with both B60s visible. The [source](core/tests/nemochonk_exchange.cpp)
uses the regular lists of Qwen `Model::record`, with [test kernels](core/tests/nemochonk_exchange.cl)
in place of model products. Both cards produce and consume in schedule
order. Each next producer depends on the preceding receive. The local
control reads its own device buffer twice. Host mode writes each partial
directly into host memory as in Qwen one-row decode. Peer mode copies
into the other card. Both exchanges signal events and wait for the peer.
Every trial checks every received word on both cards against trial,
round, sender and offset. Readback and verification are outside timing.

Wall µs, median / nearest-rank p95 of 120 chains after 20 warmups.
Timing includes event resets, both submissions and both completion waits.
The last column divides each sample by its round count.

| Rounds | Path | Chain µs | Amortized µs/round |
|---:|---|---:|---:|
| 73 | Local | 92.470 / 101.558 | 1.267 / 1.391 |
| 73 | Host | 459.117 / 473.019 | 6.289 / 6.480 |
| 73 | Peer | 312.061 / 322.476 | 4.275 / 4.417 |
| 81 | Local | 101.397 / 107.008 | 1.252 / 1.321 |
| 81 | Host | 502.305 / 515.561 | 6.201 / 6.365 |
| 81 | Peer | 339.659 / 361.271 | 4.193 / 4.460 |

`--single` charges both submissions and waits to **each** exchange.
The chain has one embedding, 44 outputs, 28 MoEs and zero or eight
candidate exchanges. Separate trials run in the order below. Clock
changes can affect comparisons between sizes.

| Payload per direction | Local µs | Host µs | Peer µs |
|---|---:|---:|---:|
| 3 KiB embedding | 10.385 / 11.162 | 13.271 / 14.869 | 14.012 / 15.329 |
| 12 KiB output | 9.603 / 10.951 | 13.211 / 19.858 | 13.035 / 14.569 |
| 42 KiB MoE | 9.679 / 10.410 | 16.728 / 18.125 | 10.786 / 12.785 |
| 16 KiB candidates | 6.883 / 7.304 | 10.961 / 12.925 | 9.609 / 10.521 |

### Split work at long context

`NANO_TRACE_POS=8320` captures one D129 row of the 8,192-token case.
The response hash `b2f7e9ca560cdc8f` matches the control. The 23 GiB
arena is all HugeTLB. Fresh RAM sizing adds six host experts; the traced
row has the same 227 GPU, 51 host and two disk ranks as the control.
Both this trace and [position 256](#steady-decode-and-batching) have
1,192 paired timestamps with zero drops. The table counts logical weight
bytes once per row, not measured bus traffic. Times are one-card device
ms including timestamp overhead. Each `mv_xmx_bf16` is assigned by
schedule entry and launch order.

| Projection | Bytes now | Bytes/card | Pos 256 ms | Pos 8320 ms |
|---|---:|---:|---:|---:|
| GDP heads, gates and O | 3,944,742,912 | 1,972,371,456 | 10.358 | 10.365 |
| Attention Q/O | 402,653,184 | 201,326,592 | 1.055 | 1.066 |
| Dense W1/W2 | 603,979,776 | 301,989,888 | 1.638 | 1.689 |
| Vocabulary | 1,610,612,736 | 805,306,368 | 3.560 | 3.559 |
| K/V | 25,165,824 | 25,165,824 | 0.150 | 0.152 |
| Index projections | 31,653,888 | 31,653,888 | 0.238 | 0.237 |
| Shared W1/W2 inside MoE | 1,409,286,144 | 704,643,072 | 3.533 | 3.548 |
| Router inside MoE | 88,080,384 | 88,080,384 | 0.338 | 0.329 |
| Latent down/up inside MoE | 264,241,152 | 264,241,152 | 0.895 | 0.907 |

Outside `moe.run`, 249 split projections take 16.679 ms and 40 replicated
ones take 0.389 ms. The remaining 3.302 ms bring the long device total
outside MoE to 20.370 ms. Of these remaining launches, 1.311 ms follows
the split heads and channels, 1.512 ms stays replicated (including
residual reads, norms and writes), 0.476 ms scores and selects index
keys, and 0.004 ms embeds one 6,144-byte row. Keep all this time in
the estimate. The selected KV spans 16,777,216 B on each card. Page
owners divide 17,041,408 B of index keys; GDP state and history fall
from 28,409,856 to 14,204,928 B/card per slot.

The 532 launches inside MoE take 10.486 ms. Shared FFN projections are
inside the resident list but outside `gpu_ms`. The 227 GPU ranks read
758,710,272 logical MXFP4 bytes including scales. Their 56 grouped
products take 2.959 ms. The split halves each rank's bytes but adds
more GPU ranks. The following residual write is outside `moe.run`.

### Estimate from the 8,192-token control

Use the three untraced requests for wall time. The trace prices savings
only. For each split BF16 projection except the tiny GDP decay and beta
products, estimate savings as half the time above 8.714 µs, floored at
zero. This fixed-cost proxy is the mean of the 64 decay and beta launches.
For example, the GDP 3,072-row Q and 1,536-row gate at the same input
width take 49.35 and 27.06 µs; the rule predicts 29.03 µs for half Q.
The summed savings are 7.254 ms outside MoE and 1.530 ms for shared W1/W2.

Use the [projected GPU coverage](#two-b60s-and-freed-host-memory-projection)
of 97.465% across all lengths as a proxy for long context (76.860% now).
Charge all scaled CPU time to the new join. Replace the old join only
once; it already includes exposed disk waits.

```text
GPU expert estimate = 3.108 × 0.97465 / 0.76860 / 2 = 1.971 ms
CPU join estimate   = 5.463 × 0.02535 / 0.23140     = 0.598 ms
Peer increment      = (339.659 − 101.397) / 1000    = 0.238 ms
GPU savings         = 7.254 + 1.530 + 3.108 − 1.971 = 9.921 ms
Estimated step      = 36.278 − 4.416 + 0.598 + 0.238 − f × 9.921 ms
```

`f` is the assumed fraction of GPU savings realized on the critical path.
Use half for planning to allow for smaller kernels, load imbalance and
lost overlap. It is a sensitivity choice, not a measured efficiency.
At half, estimated non-MoE time per card before exchanges is 16.743 ms
device (20.370 − 7.254/2), or 16.555 ms on the untraced wall baseline
(20.182 − 7.254/2). The traces include instrumentation; do not add
device and wall times.

| Fraction | Estimated step | Estimated tok/s | Change vs 27.36 |
|---:|---:|---:|---:|
| None | 32.699 ms | 30.58 | +11.8% |
| Half | 27.738 ms | 36.05 | +31.8% |
| All | 22.777 ms | 43.90 | +60.5% |

The half case leaves 4.04 ms for additional costs such as merging
candidates, packing partials, host orchestration and uneven arrivals.
Host exchange instead of peer gives 35.84 tok/s in that case. If the
join stays unchanged and only half the non-MoE savings appear, charging
the full p95 peer chain gives 30.29 tok/s, below the threshold.

`checks-7c1/` holds the commands, samples, traces and calculations.
The first 81-round peer median was 339.349 µs before adding `--single`.
Host swap pages in/out including probes were 1,597/0 for the trace,
62/0 for the first chains, 45/0 for single rounds and 48/0 for the
reported chains. `ENGINE_UNLOCKED_ARENA=1` was set. The D129 trace
minimum was 30.26 GiB available with `--mem-floor 5`. Only the approved
idle Chromium client was visible alongside the runs. Both cards returned
to 27,267,072 B used. Loki found no matching wakes, copy-engine resets
or binding failures for any run with 30 seconds on either side.

## What runs and where it comes from

The original Nano 95B-A7B checkpoint generates text through the same CLI,
frontend, scheduler, native engine and OpenAI stream used by the
[serving check](#serving-text-on-one-card). All 72 schedule entries run.
There is no GGUF conversion or full expert expansion. Serving uses one or two B60s.
The [native load check](#two-card-load-check) and
[forward check](#two-card-forward-check) also run on two.

| Source | Use in the spike |
|---|---|
| [B60 Bible, sections 3–4 and 6–10](https://github.com/avra-m3/flash-next-b60/blob/f496ca8d0ce09eb36ac40ed9771b4f49cf376da5/docs/B60_BIBLE.md) | Hardware guidance for DPAS tiles, grouped expert work, staging, sparse attention and hybrid decode. |
| [c0ven Qwen base](https://github.com/avra-m3/c0ven/tree/bd4b08181f08d9bd8816df87c32a67ab8382a5d4) | Shared Level Zero execution, loader and tier planner, hyper-connections, DeltaNet recurrence, attention, indexer, routing, CPU miss workers, paged sequence state and serving. Nano has its own model schedule, dimensions, MXFP4 products and activation. |
| [Mistral vLLM preview](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3) | MXFP4 unpacking and MXFP8 projection scaling checks in `tools/check_nemochonk_mistral.py` and `tools/nemochonk_qscale.py`. |
| [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/80ca635e13fe0baadbb82861e5937b0400ce7ba2) | Independent C and Python unpackers and repacker. `tools/check_nemochonk_llama.py` checks the conversion between consecutive low-nibble-first codes and ggml's paired halves. |
| [Transformers draft](https://github.com/huggingface/transformers/pull/52217) | Independent eager CPU oracle at `793e698992c59d7ccf369ae999b24f2d3244f957`. `mistral-common` 1.13.1 supplies the independent Tekken chat check. |

The loader matches E4M3FN rounding for 96 projections. Eight indexer query
weights stay BF16. Packed experts use E2M1 codes and one biased E8M0 scale
per 32 values. Prompt misses stage onto the card in alternating groups of
five. Decode misses use the shared CPU worker pool, including aligned disk
reads. The host does no other model arithmetic in served inference.
Placement is static. Text chat excludes vision, tools, speculative decoding
and in-process sleep. FP8 KV and index keys are deferred. The speed defaults
use BF16 XMX for prompt attention and FFN W2, with FP32 accumulation and
FP32 GDP recurrence. The [precision checks](#precision-choices) include the
FP32 alternatives.

## What the correctness checks establish

The tokenizer matches the reference prompt and nine combinations of turns
and reasoning effort. Isolated and chained tests cover the residual streams,
GDP, paged NoPE attention, sparse indexer, dense and shared FFNs and the
router. All 66,472 expert sets match on saved reference inputs. The
[routed replay](#routed-layer-replay) checks both forced and own routes.
These are separate from the [full forward](#full-vocabulary-and-residuals):
all 11 sampled top-1 decisions agree with HF on the fixed continuations,
with worst full-vocabulary KL 0.000760. Free generation answers Paris and
Rome and stops on EOS.

Strict HF limits have exceptions. The fallback requires **both** relative
L2 against independent FP64 ≤ `max(0.015, 1.5 × HF relative L2)` and
peak/RMS ≤ `1.5 × HF peak/RMS` for the complete mixer or state. A passing
aggregate does not imply every row agrees. All 384 GDP mixer/state checks
and all 72 [long prompt trajectory](#accumulated-error-against-fp64)
entries pass; 626 device rows still exceed the individual diagnostic at
entry 71. The [slot checks](#slot-isolation-checks) distinguish changes in
arithmetic from changes to peer state. These tests establish neither FP8
equivalence nor stable long-form greedy outputs across placements.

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
`CpuExperts::compute_many` handles decode misses with A8 and scatters unweighted
products into the assigned ranks. Disk prefetch starts after selection, before the latent
projection. The reader pool reads independent planes concurrently. In the archived
`checks-5h` baseline, prompt misses also use the CPU. One batch holds its leases
through CPU completion while the next batch fills the other staging slots.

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

### Largest routed difference

The long baseline has a peak/RMS of 2.637162 at schedule entry 55, prompt row 9,
latent channel 177 (zero-based). Both routes use GPU FP16 tiles for all ten experts.
The weighted terms in HF accumulation order are in `checks-5i/342-5i-worst.log`.

| Expert | HF BF16 | FP64 with HF gate |
|---:|---:|---:|
| 14 | -18 | -18.065897 |
| 88 | -18.5 | -18.542819 |
| 110 | -14.8125 | -14.864095 |
| 164 | -23.875 | -23.909307 |
| 177 | -13.3125 | -13.316480 |
| 218 | -26.125 | -26.023234 |
| 220 | -25.875 | -25.913956 |
| 234 | -14.1875 | -14.228148 |
| 276 | -16.5 | -16.449677 |
| 331 | -28.125 | -28.235824 |

Summing HF's rounded terms in full precision gives -199.3125. Sequential BF16
addition gives -198. The FP64 products sum to -199.549436 with HF routing and
-199.549452 with GPU routing. Both GPU results are -200, the nearest BF16 value.
The largest individual term error is 0.111. Rounding during addition accounts
for 1.3125 of HF's 1.549436 error.

## Serving text on one card

With one B60 visible, `ENGINE_LIBRARY` pointing at the built library and `MODEL`
the original checkpoint directory:

```bash
ENGINE_UNLOCKED_ARENA=1 python -m frontend --model "$MODEL" --name nano --context 4096 --slots 1
```

The frontend also accepts the index or any of its shards. It reads `tekken.json`
beside the index. The built-in template inserts controls by ID, so their spellings
in user text stay ordinary text. The default effort is `high`. `low` and `max`
are also available. The OpenAI stream puts the text between controls 34 and 35
in `reasoning_content`, the answer in `content` and stops on token 2. This path
accepts text without tools. Sleep exits the engine and wake reloads it.

The shared scheduler assigns each sequence a slot. The slot owns its position,
GDP state and page table. The KV and index keys live in one device pool. By
default it holds a full context per slot. `--kv-tokens` sizes the pool separately.
Context defaults to 131,072 tokens and must be a multiple of four up to that
limit. A checkpoint saves one slot's GDP state and position; seqstate retains
the corresponding pages. Within a step the model runs the slots in order,
reusing the same scratch. It does not batch their matrix products together.

`checks-6a/342-6a-single/low.sse` records the streamed answer `Paris` from
`/v1/chat/completions`. With two slots and `--kv-tokens 4096`, the France
and Italy requests give the same reasoning text, answers (`Paris`, `Rome`)
and token counts alone and together. The pair takes 94 decode rows in 51
steps. Two 84-token system and user prompts share one 168-row prompt chunk
(`342-6a-packed.log` and `342-6a-packed/metrics.json`).

All runs use unlocked arenas on D129, a 5 GiB host floor and the normal
device reserve. Swap counts are host-wide pages.

| Run | Minimum available GiB | Pages in | Pages out |
|---|---:|---:|---:|
| one | 10.16 | 8,204 | 2,789 |
| two | 10.69 | 11,054 | 0 |
| single | 9.86 | 54,722 | 27,996 |
| paired | 9.90 | 42,115 | 12,955 |
| packed | 9.72 | 11,140 | 9,054 |

The `two` and `paired` monitors report unexpected allocation during shutdown:
Sysman still counts memory after the Xe client disappears. Both engine children
exit with status zero and the final probe shows the card idle. The kernel
queries show no copy-engine resets, binding errors or hangs in any interval.

### Routing at launch

The server reads `nemochonk-routing_profile.tsv` in `ENGINE_CACHE_DIR` if
present, otherwise `engine/models/nemochonk/routing_profile.tsv`. Like Qwen's
shipped profile, the file holds layer, expert and count triples. The default
is the [ten-conversation calibration](#held-out-routing-comparison). No cache file is required
or written. Invalid files are skipped with a warning. Without either profile
all counts are zero and ties follow expert ID.

The shared memory planner sets the capacities at each load. The native adapter
passes a private in-memory file through `engine_open`'s `routing_profile` field.
Each of 28 rows gives the checkpoint layer, GPU, arena and disk capacities and
512 counts. The native model ranks the experts once. Adaptive swaps and KV
lending are off. Direct C callers must supply this combined plan, as
`tools.check_nemochonk_load --forward DIR` does.

## Served benchmark method

`tools/check_nemochonk_serve.py` uses `tools.check.Client.together` on the
OpenAI endpoint. The two requests ask for a tutorial for engineers or students.
Their excerpts start at offsets 0 and 500 Tekken tokens from section 1 of
`docs/DESIGN.md`. The sizes include the low-effort template. The harness rejects
prefix reuse, early stops and wrong lengths. Temperature is zero. The first of
257 output tokens comes from prefill, leaving 256 decode intervals per request.

`CHECK_STREAM_TIMING=1` keeps the client's nonempty stream arrivals and usage.
TTFT ends at the first visible delta, including reasoning. `ENGINE_TOKEN_TIMING=1`
records scheduler token events, including controls the frontend consumes.
Their gaps measure per-token latency. Aggregate decode divides all intervals by
the time from the first slot's first token to the last slot's last token.
It includes any remaining prompt work. Per-slot rates use each slot's own span.
Aggregate prefill counts both prompts from first admission to last first token.
Native prompt time alone excludes interleaved decode.

`NANO_BENCH=1` logs a forward per slot, in execution order. Divide the sums of
ordinary decode rows by the core's `steps` delta to price a scheduler step.
Writers packed with prompt runs use GPU staging and count separately. Device
ticks bracket the resident expert products. CPU miss time includes preparing
and computing both arena and disk ranks. Disk wait counts only pending reads
on the miss worker. Overlap is the intersection of the resident GPU list
(including shared FFN) with the union of CPU computation and reads. Join is the
main thread's remaining wait for the miss worker. These intervals overlap.
Non-MoE time is elapsed GPU-path time outside the MoE calls, including launch
and synchronization. Disk GB/s uses aligned bytes over decode forward time;
active GB/s uses the sum of read batch durations.

For chained rows `NANO_CHAIN` reports host list recording, submission and
miss service. `await_ms` is the part of service spent polling for requests.
`NANO_STEP` times the first ordinary row and all subsequent serial rows.
`NANO_BENCH` uses the sum of the slower card's device span per MoE for
`moe_ms`, and the remaining wall time for `non_moe_ms`. The old host
MoE wait and worker overlap fields are inapplicable and stay zero.
`join_ms` spans the device join kernels, including the no-miss check.
`NANO_PAIR` measures non-MoE device time by subtracting each card's
own MoE intervals from its list span.

`NANO_TRACE_POS` adds paired device timestamps around each kernel of the first
matching slot-zero decode. The separate trace run is excluded from the matrix.

### Held-out routing comparison

Qwen's `tools/route_profile.cpp` reads reference prompts and their saved
greedy continuations through the prompt path (45,845 tokens in the shipped
file). It constructs a Qwen model and assumes 48 layers. The Nano version
uses the same count-and-rank method with 28 routed layers. It records actual
prefill and decode selections separately, before placement can be changed
by the new profile. For each expert the TSV stores `prompt + 20 × decode`.
The shared `add_prompt_routing` multiplies by 0.05, giving each decode
assignment weight 1. `expert_order` resolves ties by expert ID.

The inputs are `docs/CACHING.md`, `docs/TESTING.md`, `docs/OPTIONS.md`,
`engine/timing.py`, `core/api/sampling.cpp`, the opening of Jane Austen's
public-domain *Pride and Prejudice*, and four multi-turn chats on gardening,
rail travel, statistics and fiction. The benchmark uses `docs/DESIGN.md`
only. No calibration input shares a 16-word span with the benchmark prompts.
All ten requests use the previous 27-token profile. Their 12,037 prompt
rows and 2,560 decode rows give 4,087,160 routed assignments. Each layer
has `10 × (12037 + 20 × 2560) = 632370` weighted counts.

To collect, point `NANO_ROUTE_COUNTS` at `DIR/routes.tsv` on a fresh
one-slot server and run `python -m tools.route_profile_nemochonk collect DIR`.
Stop the server normally, then run `python -m tools.route_profile_nemochonk
convert DIR`. The converter checks layer totals against HTTP usage. The
tested file has SHA-256 `ea0b31481c57c63b96be459765e770633a49e305048df6dd0bd204959ee6a974`.
The held-out launch reads it through the cache override. The shipped file
without an override produces the identical combined plan digest
`011f885507cdad35e064582ae1f6ef18055f23f11bd755452f74c4cd045ae68b`.

The same `tools/check.py` requests, order, 8,704 context, one slot and
10,517,872,672 B host plan give identical tier capacities to the
[original run](#d129-served-results). The served inputs match byte for
byte. Each length has three 257-token responses with no reuse. The
profile was frozen before evaluation. The new run also tallies selected
IDs already on the host for the two-card estimate. This adds a counter
increment per assignment, with no extra GPU transfers. All nine new decode rates exceed
the best old rate at their respective lengths. Generated text repeats
within each length but changes with placement, so this measures live
greedy traffic, not the same forced token sequence.

| Tokens | Profile | Prefill tok/s | Decode tok/s (range) | GPU / arena / disk % | Disk GB/s (active) |
|---:|---|---:|---:|---:|---:|
| 128 | 27-token | 42.34 | 7.61 (7.40–8.00) | 45.03 / 11.43 / 43.53 | 3.12 (4.52) |
| 128 | New | 41.49 | 13.38 (11.38–14.90) | 73.73 / 11.61 / 14.66 | 1.85 (3.39) |
| 2,048 | 27-token | 171.32 | 7.04 (6.98–7.16) | 42.33 / 11.89 / 45.78 | 3.03 (4.40) |
| 2,048 | New | 187.55 | 16.17 (15.45–17.58) | 77.00 / 10.77 / 12.23 | 1.86 (3.91) |
| 8,192 | 27-token | 182.77 | 7.45 (7.34–7.55) | 45.45 / 11.41 / 43.14 | 3.02 (4.40) |
| 8,192 | New | 187.74 | 15.43 (15.23–15.71) | 76.86 / 10.94 / 12.20 | 1.77 (3.66) |

Mean ms per decode step. The worker join includes exposed CPU and disk
work. Columns overlap as described above.

| Tokens | Profile | Step | GPU experts | CPU | Disk wait | Overlap | Join | Non-MoE |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 128 | 27-token | 131.51 | 2.04 | 20.92 | 83.58 | 6.67 | 98.37 | 20.21 |
| 128 | New | 75.73 | 3.02 | 11.34 | 37.06 | 6.01 | 42.65 | 20.05 |
| 2,048 | 27-token | 141.96 | 1.96 | 24.48 | 89.57 | 6.71 | 107.92 | 20.57 |
| 2,048 | New | 62.08 | 3.12 | 9.06 | 25.55 | 5.46 | 29.35 | 20.13 |
| 8,192 | 27-token | 134.24 | 2.05 | 21.60 | 84.82 | 6.74 | 100.21 | 20.75 |
| 8,192 | New | 64.82 | 3.12 | 9.94 | 26.98 | 5.59 | 31.59 | 20.46 |

The average of nine request rates rises from 7.37 to 14.99 tok/s.
Disk routing falls from 44.15% to 13.03%. Average disk wait falls from
85.99 to 29.86 ms and the worker join from 102.17 to 34.53 ms. GPU
expert time grows by about 1 ms. Lower disk GB/s reflects fewer bytes
needed per token. Short prefill is slightly slower. The two-slot numbers
below still use the original profile.

| Tokens | Repeat | Prefill tok/s | TTFT s | Decode tok/s | Mean / p50 / p95 ms | Swap pages in/out |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1 | 40.73 | 3.33 | 11.38 | 87.86 / 74.37 / 178.11 | 4265/38715 |
| 128 | 2 | 42.81 | 3.10 | 14.90 | 67.12 / 64.20 / 97.91 | 17305/4780 |
| 128 | 3 | 40.92 | 3.25 | 13.85 | 72.20 / 70.30 / 107.56 | 4917/1137 |
| 2,048 | 1 | 187.06 | 11.08 | 15.45 | 64.74 / 60.71 / 97.12 | 7305/11399 |
| 2,048 | 2 | 188.97 | 10.96 | 15.47 | 64.63 / 62.10 / 101.21 | 10647/22311 |
| 2,048 | 3 | 186.60 | 11.09 | 17.58 | 56.87 / 53.95 / 83.56 | 1695/326 |
| 8,192 | 1 | 189.89 | 43.28 | 15.71 | 63.64 / 60.71 / 95.58 | 52190/12584 |
| 8,192 | 2 | 182.88 | 44.95 | 15.35 | 65.16 / 61.21 / 100.12 | 54730/3928 |
| 8,192 | 3 | 190.44 | 43.16 | 15.23 | 65.68 / 62.44 / 100.47 | 9336/47873 |

`checks-6c/` holds the native counters, requests, per-step timings and
planner calculations. All launches use D129, `ENGINE_UNLOCKED_ARENA=1`
and `--mem-floor 5`. Host-wide swap includes startup and shutdown below.

The `engine: the arena:` lines in `checks-6b/`, `checks-6b2/` and
`checks-6c/` report the backing from `/proc/self/smaps`. Every launch
used two 1 GiB HugeTLB pages, no 2 MiB HugeTLB pages and no transparent
hugepages. The rest was ordinary and unlocked. The one-slot matrix and
the calibrated runs report 4,856,414,208 ordinary bytes each. The other
launches used smaller arenas.

| Launch | Minimum available GiB | Swap pages in/out |
|---|---:|---:|
| Calibration | 9.59 | 113232/189658 |
| Read-only cache directory, startup failed | 10.04 | 1942/29640 |
| Unwritable cache directory, startup failed | 10.05 | 1849/2502 |
| Held-out requests | 9.53 | 163801/161325 |

The calibration wrapper exited 127 after conversion because its shell
file changed while it ran. The engine exited zero. Independent checks
match every raw count to the converted file and the layer totals to the
served rows. Both failed startups stopped at the working-memory cache
write, before any benchmark requests. The successful run mounts only the
profile read-only in a writable cache directory. All release probes show
the initial free memory. Kernel queries show no copy-engine reset,
binding error or hang. Swap activity limits the precision of the comparison.

### D129 served results

These baseline runs use the original 27-token profile at `a41d242`.

The records are in `checks-6b/` under the checkpoint. Each slot count has
one server launch, context 8,704, three cycles of 128, 2,048 and 8,192 tokens.
All 27 streams finish at length with zero cached tokens. The two launches
have different available RAM. The planner and loader agree on packed bytes:

| Slots | Available host B | Device B | Arena B | Disk B |
|---:|---:|---:|---:|---:|
| 1 | 15889047552 | 12844597248 | 7002193920 | 28068937728 |
| 2 | 14551302144 | 12727615488 | 5665259520 | 29522853888 |

The B60 reports 25,669,140,480 bytes before the normal reserve. All launches
use `ENGINE_UNLOCKED_ARENA=1` and `--mem-floor 5`. Minimum available GiB and
host-wide swap pages in/out including load and teardown: one slot 9.29,
171382/102479; two slots 10.11, 307705/226264; trace 10.45, 36670/79582.
All three release probes return to 25,641,873,408 free bytes. Kernel log
queries find no copy-engine reset, binding error or hang. Swapping and the
different tier sizes confound a comparison based on slot count alone.

Runs are slots × tokens per request, then repetition. Rates are tokens/s.
Prefill and Decode are aggregate. Native counts only prompt forward time.
Per slot lists scheduler rates in first-token event order. TTFT and HTTP
rates follow request order (engineers, students). HTTP spans visible deltas:
a hidden first control can precede visible text by another prompt chunk.
Latency pools scheduler intervals within each run, with nearest-rank p95.
Swap counts cover just the requests, in pages. The second table gives ms
per ordinary decode step, plus routing shares and decimal disk rates.
Forward sums native row wall times. Writers counts output rows handled by
the prompt path outside these steps.

| Run | Prefill | Native | TTFT s | Decode | Per slot | HTTP per request | Mean ms | p50 | p95 | Swap in/out |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1×128.1 | 43.30 | 43.32 | 3.08 | 8.00 | 8.00 | 8.02 | 124.99 | 122.76 | 155.92 | 10290/2355 |
| 1×128.2 | 42.28 | 42.30 | 3.11 | 7.44 | 7.44 | 7.45 | 134.46 | 133.18 | 169.33 | 12219/8217 |
| 1×128.3 | 41.43 | 41.44 | 3.17 | 7.40 | 7.40 | 7.42 | 135.07 | 134.74 | 169.42 | 10599/4396 |
| 1×2048.1 | 191.08 | 191.10 | 10.80 | 6.98 | 6.98 | 7.00 | 143.23 | 140.19 | 180.09 | 4185/1373 |
| 1×2048.2 | 139.29 | 139.30 | 14.80 | 6.99 | 6.99 | 7.01 | 143.04 | 138.90 | 188.20 | 17294/7512 |
| 1×2048.3 | 183.59 | 183.62 | 11.25 | 7.16 | 7.16 | 7.18 | 139.63 | 136.79 | 176.14 | 70598/3214 |
| 1×8192.1 | 183.78 | 183.80 | 44.66 | 7.55 | 7.55 | 7.57 | 132.42 | 132.79 | 165.27 | 11742/46551 |
| 1×8192.2 | 182.47 | 182.49 | 44.98 | 7.46 | 7.46 | 7.47 | 134.13 | 133.57 | 167.79 | 17615/19769 |
| 1×8192.3 | 182.06 | 182.08 | 45.10 | 7.34 | 7.34 | 7.36 | 136.17 | 136.41 | 167.97 | 10334/2781 |
| 2×128.1 | 41.17 | 41.18 | 6.44/6.44 | 7.07 | 3.53/3.53 | 3.54/3.54 | 283.03 | 284.89 | 334.41 | 65152/52895 |
| 2×128.2 | 41.84 | 41.85 | 6.29/6.29 | 7.38 | 3.69/3.69 | 3.70/3.70 | 271.02 | 269.37 | 318.63 | 19980/5110 |
| 2×128.3 | 40.56 | 40.57 | 6.48/6.48 | 7.60 | 3.80/3.80 | 3.81/3.81 | 263.04 | 260.44 | 315.46 | 14801/21955 |
| 2×2048.1 | 190.27 | 191.19 | 21.54/21.69 | 6.47 | 3.24/3.75 | 3.76/3.76 | 287.33 | 270.17 | 310.49 | 28620/24101 |
| 2×2048.2 | 158.07 | 158.75 | 25.92/26.07 | 6.17 | 3.09/3.76 | 3.77/3.77 | 294.63 | 266.28 | 330.99 | 16897/3442 |
| 2×2048.3 | 191.69 | 192.73 | 21.38/21.52 | 6.29 | 3.15/3.62 | 3.63/3.63 | 296.47 | 255.85 | 521.50 | 17305/990 |
| 2×8192.1 | 109.77 | 144.31 | 149.35/50.12 | 3.82 | 3.60/7.37 | 7.38/3.60 | 206.93 | 134.43 | 183.35 | 83746/35095 |
| 2×8192.2 | 112.20 | 144.86 | 50.82/146.14 | 3.87 | 3.81/6.94 | 3.82/6.96 | 203.21 | 134.48 | 182.22 | 32110/58126 |
| 2×8192.3 | 111.50 | 143.98 | 51.87/147.05 | 3.99 | 3.79/7.69 | 3.79/7.71 | 197.01 | 127.26 | 171.55 | 27821/23075 |

| Run | Steps | Writers | Forward | GPU experts | CPU | Disk wait | Overlap | Join | Non-MoE | GPU/arena/disk % | GB/s | Active |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1×128.1 | 256 | 0 | 124.94 | 2.05 | 20.08 | 77.72 | 6.68 | 91.68 | 20.27 | 45.03/11.43/43.53 | 3.28 | 4.83 |
| 1×128.2 | 256 | 0 | 134.42 | 2.04 | 20.55 | 87.32 | 6.63 | 101.75 | 20.11 | 45.03/11.43/43.53 | 3.05 | 4.35 |
| 1×128.3 | 256 | 0 | 135.02 | 2.04 | 22.13 | 85.71 | 6.69 | 101.68 | 20.26 | 45.03/11.43/43.53 | 3.03 | 4.39 |
| 1×2048.1 | 256 | 0 | 143.17 | 1.96 | 25.46 | 89.72 | 6.77 | 109.00 | 20.58 | 42.33/11.89/45.78 | 3.01 | 4.38 |
| 1×2048.2 | 256 | 0 | 142.97 | 1.96 | 26.02 | 88.35 | 6.79 | 108.18 | 20.76 | 42.33/11.89/45.78 | 3.01 | 4.43 |
| 1×2048.3 | 256 | 0 | 139.58 | 1.96 | 21.95 | 90.65 | 6.58 | 106.58 | 20.37 | 42.33/11.89/45.78 | 3.08 | 4.40 |
| 1×8192.1 | 256 | 0 | 132.37 | 2.05 | 20.16 | 85.05 | 6.65 | 99.10 | 20.57 | 45.45/11.41/43.14 | 3.07 | 4.41 |
| 1×8192.2 | 256 | 0 | 134.08 | 2.06 | 21.76 | 84.27 | 6.75 | 99.79 | 20.83 | 45.45/11.41/43.14 | 3.03 | 4.42 |
| 1×8192.3 | 256 | 0 | 136.11 | 2.06 | 22.87 | 85.13 | 6.81 | 101.74 | 20.85 | 45.45/11.41/43.14 | 2.98 | 4.36 |
| 2×128.1 | 256 | 0 | 282.94 | 3.94 | 43.37 | 185.40 | 13.22 | 216.61 | 40.55 | 42.09/9.60/48.31 | 3.21 | 4.58 |
| 2×128.2 | 256 | 0 | 270.94 | 3.93 | 40.07 | 177.68 | 13.08 | 205.75 | 40.33 | 42.09/9.60/48.31 | 3.35 | 4.79 |
| 2×128.3 | 256 | 0 | 262.97 | 3.90 | 33.50 | 178.04 | 12.84 | 199.54 | 39.88 | 42.09/9.60/48.31 | 3.46 | 4.83 |
| 2×2048.1 | 256 | 1 | 266.29 | 3.97 | 38.54 | 174.20 | 13.06 | 200.91 | 40.58 | 42.87/9.27/47.86 | 3.37 | 4.83 |
| 2×2048.2 | 256 | 1 | 265.66 | 3.97 | 39.59 | 172.61 | 13.05 | 200.11 | 40.77 | 42.87/9.27/47.86 | 3.38 | 4.87 |
| 2×2048.3 | 256 | 1 | 275.82 | 3.93 | 31.41 | 192.75 | 12.85 | 212.05 | 40.24 | 42.87/9.27/47.86 | 3.26 | 4.44 |
| 2×8192.1 | 506 | 6 | 137.19 | 2.06 | 20.40 | 89.47 | 6.66 | 103.76 | 20.67 | 45.08/9.05/45.86 | 3.14 | 4.51 |
| 2×8192.2 | 506 | 6 | 135.83 | 2.06 | 20.65 | 87.62 | 6.69 | 102.21 | 20.71 | 45.29/8.91/45.80 | 3.17 | 4.59 |
| 2×8192.3 | 506 | 6 | 129.12 | 2.08 | 18.35 | 83.75 | 6.62 | 96.12 | 20.57 | 45.35/8.87/45.77 | 3.33 | 4.82 |


The two-slot 128-token requests share all 256 decode steps. At 2,048,
511 rows share 256 steps and one writer joins prefill. At 8,192 the first
stream ends before the second starts emitting. Six writers join prompt
chunks and 506 ordinary steps each carry one row. The second visible TTFT
is 146–149 s. A p95 near 180 ms misses the few multi-second interruptions.
The per-slot rates cannot be added to obtain throughput.

The harness hashes concatenated visible and reasoning text. The one-slot
hashes repeat at all lengths. The engineers request changes hash between
slot counts at 128 and 2,048. At 8,192 it has three hashes across the paired
runs, one matching the single run. Students repeats at each length. The
timings include every run. Placement and prompt scheduling differ; these
records alone cannot isolate the cause of the greedy divergence. See the
[slot isolation checks](#slot-isolation-checks).

### Slot isolation checks

`checks-6b2/` contains the 128-token engineers (A) and students (B) requests
from the served benchmark. `ENGINE_AUDIT_PICKS=1` records the prompt ID
digest at admission, the sampled ID and 64 candidate logits per output row
before detokenization. Nine significant digits round-trip FP32. The `.ids`
files hold little-endian signed 32-bit IDs, including reasoning controls.

The explicit host limit is 8 GiB. A context of 20,184 for one slot offsets
the second slot's GDP state and KV at 8,704 tokens each. Both use the normal
reserve and the same shipped counts. The SHA-256 covers every byte of the
combined routing file passed to native open, including layer capacities.
Expert ID breaks ties. A separate one-slot control at context 8,704 restores
the larger GPU tier without changing the host limit.

`NANO_AUDIT_STATE=1` is a separate diagnostic. It locks the model around
paired snapshots so a legitimate peer update cannot race the comparison.
The hash covers the peer's convolution history and recurrence, physical page
IDs and whole live pages of keys, values and index keys, including the last
partial page. Admission brackets the slot reset. Release brackets the host
`used` flag change. Ordinary equality runs leave this diagnostic off.

The fixed plan SHA-256 is
`7b8db4ab1848b5238f1559290886b2a91785f7ba70d7c48ace39aa1f50a7a219`.
It places 12,727,615,488 expert bytes on the device, 5,073,666,048 in
the arena and 30,114,447,360 on disk. A has the same 257 IDs and all
16,448 candidate ID/logit pairs alone, with the second slot idle, and in
three simultaneous A+B runs. B repeats exactly too. Each pair has one
256-row prompt chunk, no prompt windows and 512 ordinary rows in 256
steps. Neither writer joins prefill.

| ID file | SHA-256 |
|---|---|
| A, five runs | `ef85e7cb87e37b7067f160d2dee36f0b1a4d0934d074298e1958b6cc3e693d8b` |
| B, three runs | `c7640947ef1211ef585c263edc03cec5c4f289dc0b92e18c3f120d174901c80c` |

Both original 128-token text hashes reproduce with **one** slot. The
fixed plan gives `d2e69bb7e23db07d`. Increasing GPU placement to
12,844,597,248 bytes gives `4fea4a806e0df97b`. The first different top-64
scores are at output index 67 (zero-based), input position 194. Both
use A8 decode; GPU/arena/disk assignments are 139/27/114 and 140/27/113.
The first different ID is at index 145. Placement suffices to change the
winner. The counters do not identify a particular arithmetic instruction.

In a separate test B arrives after A starts writing. A's position 143
joins B's prompt as one row. The first different scores are on precisely
that row (output index 16). The prompt path uses FP16 expert tiles with
GPU staging and zero CPU miss time instead of A8 decode. The first
different ID is at index 54. The table gives the top two raw logits.

| Output index | Path | Winner ID:logit | Runner-up ID:logit | Margin |
|---:|---|---|---|---:|
| 145 | Fixed | 25318:17.6674995 | 11077:17.5233517 | 0.1441478 |
| 145 | Larger GPU tier | 11077:17.584383 | 25318:17.4822006 | 0.1021824 |
| 54 | Ordinary decode | 18567:21.6864319 | 6817:21.5908012 | 0.0956307 |
| 54 | One packed writer row | 4106:21.5716515 | 6817:21.5611229 | 0.0105286 |

With B already live, A's admission, prompt, 31 decode rows and release
leave B's hashes unchanged. The two arrival orders give 136 matching
before/after pairs with live peer pages. The other 27 checks cover an
admitted peer before its first prompt. No mismatch occurs. The 8,192-token
records show different first packed positions (8294, 8308, 8309). The
controlled writer case demonstrates the mechanism without replaying those
three long schedules.

All four runs use unlocked D129 with the 5 GiB host floor. Kernel queries
find no copy-engine resets, binding errors or hangs. Swap is host-wide.

| Launch | Minimum available GiB | Swap pages in/out |
|---|---:|---:|
| Fixed solo | 10.85 | 9711/46874 |
| Idle and three pairs | 11.46 | 73091/85882 |
| Live state and packed writer | 11.35 | 32522/105307 |
| Larger GPU tier | 11.74 | 12192/39458 |

Qwen4-35B-A3B UD-Q4_K_XL fits the planner at `2e8589c` (4.44 GiB
host at 8,192 tokens). The spike's Qwen3.8 loader rejects both Q4 and Q6
at `blk.0.hc_attn_down_inject.weight`. The separate Qwen4 implementation
is absent at the spike's base `bd4b081`. These files cannot provide a
main-versus-spike served comparison.

### Steady decode and batching

`342-6b-profile/server.log` at position 256, slot zero, has 1,192 kernel
pairs and zero drops. The 145.87 ms forward spends 124.88 ms inside MoE
and 20.99 ms outside. Of 280 routed ranks, 91 hit the device, 39 the arena
and 150 disk. The worker reads 503,808,000 aligned bytes in 103.06 ms,
waits 95.73 ms for pending batches and spends 23.05 ms on CPU misses.
The resident list overlaps miss work for 6.74 ms. The engine thread spends
112.59 ms joining the worker and 27.06 ms in 221 list waits (8.87 ms within
MoE), leaving 6.21 ms elsewhere. The request alone swaps 22729/11762 pages.

Paired device timestamps total 28.69 ms, including timestamp overhead.
`mv_xmx_bf16` takes 21.77 ms over 429 launches, including 3.56 ms for
the head. Next are `hc_read_norm_bf16` (2.35 ms, 101), `moe_down_g`
(1.37 ms, 56), `hc_write_bf16` (0.40 ms, 72), `route_sigmoid` (0.32 ms,
28) and `gdn_decode` (0.29 ms, 32).

Batching only the grouped resident expert kernels across two slots has
little room to help. An optimistic *estimate* charges two rows the time of
one, saving half the measured 3.92 and 3.96 ms, or 1.96 and 1.98 ms per
ordinary step at 128 and 2,048. That is about 0.7% of 272 and 269 ms before
overlap. If the miss worker still finishes last the saving can be zero.
At 8,192 no ordinary step has two rows to combine. This estimate leaves
the shared branch, CPU work and disk requests unchanged.

The shared planner rejects the Qwen3.8 Flash Next GSQ RCO IQ3_S shards:
even one context token without draft or checkpoints needs 31.80 GiB host
memory against 9.21 GiB after the floor (`342-6b-qwen.log`). No Qwen
server is launched.

## Forward execution

`engine_admit` and `engine_submit` run the text schedule on one or two cards. The 32 GDP
mixers retain convolution and recurrent state. Eight attention mixers share the
engine page table across their separate key, value and index caches. Mixer scratch
holds 64 rows. Each of the 72 entries writes back to the three-stream residual.
The final reader and norm feed the BF16 head with FP32 accumulation. The shared
`topk_rows` kernel returns candidates to the engine sampler.

Qwen's `record_prompt_copy` streams all uncached experts for large chunks.
`fetch_experts` transfers selected misses for smaller ones. Nano uses selected
misses for both sizes: the measured plan budgets ten packed experts for staging,
less than two entire uncached layers. The copy list alternates between two
five-expert halves. A staged event releases the compute list, and a free event
allows reuse after the products. Disk leases last through the transfer. Both
resident and staged prompt products use the same FP16 tiles.

### Full vocabulary and residuals

`nemochonk_forward` admits the prompt and fixed continuation together. It submits
the prompt as one piece and feeds the remaining reference tokens one at a time.
The checker hashes the pinned HF data, verifies the engine candidates against
the full logits and computes KL(HF‖engine) in FP64 over 262,144 entries.
`checks-5i/342-5i-{s2,l}-check.log` has all 792 residual comparisons. The independent
PyTorch audit agrees with NumPy. The first differing residual in both prompts
is entry 0, token 2. Every top token agrees and every KL is below 0.05.

| Input | Step | Top ID | KL | Final residual relative L2 |
|---|---:|---:|---:|---:|
| Short | 0 | 34 | 6.7113e-11 | 0.02372 |
| Short | 1 | 1073 | 2.4843e-5 | 0.02322 |
| Short | 2 | 2731 | 1.1080e-5 | 0.01482 |
| Short | 3 | 14852 | 9.5068e-6 | 0.01070 |
| Short | 4 | 1376 | 1.0040e-4 | 0.01292 |
| Short | 5 | 3236 | 3.5239e-5 | 0.02244 |
| Short | 6 | 1058 | 7.5979e-4 | 0.01768 |
| Short | 7 | 8217 | 6.4692e-4 | 0.01415 |
| Long | 0 | 34 | 1.9001e-9 | 0.19863 |
| Long | 1 | 1073 | 4.5075e-5 | 0.04776 |
| Long | 2 | 2731 | 2.8816e-6 | 0.03810 |

Step 0 compares the last prompt position's logits but the entire prompt's residual.
Long-prompt drift is substantial inside the stack. Relative L2 reaches 0.27960
at entry 67. At entry 71 the median row is 0.07584, the 95th percentile is 0.44958,
the maximum is 0.94240 at row 498 and the final row is 0.06993. The maximum
peak/RMS is 28.47. These measurements (`342-5i-drift.log`) do not establish
the quality of long continuations.

### Where long prompt rows separate

`tools/nemochonk_drift.py` compares each 9,216-value row with its HF residual.
`checks-5j/342-5j-rows.tsv` contains both prompts at every entry. Positions and
entries start at zero. The first sustained change is the first of three entries
where the long quantile is at least 1.5 times the short one. This describes two
different prompts. It is not a numerical acceptance limit.

| Entry | Operation | Short p95 | Long p95 | Worst long row | Row L2 |
|---:|---|---:|---:|---:|---:|
| 7 | GDP | .00504 | .00522 | 1042 | .00875 |
| 8 | MoE | .00665 | .01200 | 1593 | .04552 |
| 30 | attention | .01983 | .10289 | 2266 | .61227 |
| 46 | MoE | .02215 | .24950 | 1679 | 1.15114 |
| 63 | GDP | .03480 | .43158 | 2141 | 1.31720 |
| 67 | MoE | .08796 | .63034 | 950 | 1.11704 |
| 71 | dense | .05480 | .44958 | 498 | .94240 |

The p95 separates at entry 8 and the median at 20. Both cross the ratio at
entry 0 only briefly. The initial outlier at position 1593 ends at .0876.
Position 498 starts at .0046 at entry 8. It reaches .2914 at 46 and .9623
at 63. The maximum using each row's own RMS is 35.74 at entry 65, position
1883. The whole-entry peak uses a different denominator.

At entry 71 the four position quartiles have p95 .3584, .4284, .4448 and
.5330. The 117 rows in the upper tail have median HF norm 874.68 against
853.91 overall. Low norms matter earlier: at 46 the corresponding medians
are 402.49 and 551.21. Token 1046 occurs in 19 of the 117 rows and 134 of
2,338 overall. Of 327 positions that end a repeated eight-token sequence,
63 are in the tail. Even in the last quartile the rates are 41/182 for
repeats and 9/402 otherwise. Across entries the tail rates immediately
before, at and after 64-row boundaries are 5.02%, 3.28% and 2.55%
(`342-5j-drift-focused.log`).

### Long GDP replay

`tools/nemochonk_gdp_reference.py` streams the GDP hooks to `reference-5j-gdp`.
All 336 original dtype, shape and byte hashes match at each of the three steps.
`nemochonk_gdp` uses `Mixers::run` with the production scratch and 64-token
tiles. Each mixer starts with its own saved normalized input. Isolated decode
imports the previous HF state and three convolution samples. Chained decode
keeps the device cache from the preceding call.

The short binary output matches the original 512 checks byte for byte. On
2,338 + 2 tokens, 22 of 192 comparisons exceed peak/RMS .12. These are the
same 11 prompt results in both modes: entries 0, 2, 36, 38, 43, 45, 47, 59,
61, 68 and 70. Both decode steps pass throughout. Maximum mixer relative L2
is .002001 and maximum recurrent state relative L2 is .0001574 rounded up.
The worst peak/RMS (.36532) comes from row 87, channel 47 at entry 38:
HF −39.5, device −39.75. This row also has the largest relative L2 of the
74,816 prompt rows, .005019. The p95 at tile starts is .001341 against
.001369 elsewhere (`342-5j-{long-check,tiles}.log`).

`tools/nemochonk_gdp_fp64.py` recomputes the projections, convolution, three
ordered updates per token, gated norm and output projection in double precision
for all 24 heads. All 384 mixer and state comparisons pass the FP64 rule
(`342-5j-oracle.log`). The largest device/HF error ratios are 1.0123 for L2
and 1.3112 for peak/RMS. At entry 38 the prompt mixer errors against FP64
are .005116/.29210 for HF and .005119/.38299 for the device (L2/peak).

Both replays use unlocked arenas on D129 with a 5 GiB host floor. Minimum
available GiB and system swap pages in/out are 16.71 and 66,563/0 for short,
16.51 and 55,871/269,538 for long. Neither interval nor the wider kernel
log query shows a copy-engine reset, binding error or GPU hang.

### Accumulated error against FP64

`tools/nemochonk_prompt_fp64.py` starts at the original token embeddings and
propagates its own residual through all 72 entries. It uses the checkpoint's
converted projection weights, decodes individual packed experts on demand and
computes its own sparse attention and expert selections. It reads neither HF
nor engine activations as model inputs. The comparison uses the saved long
prompt from `checks-5i`, with no decode steps. `342-5j-double.log` reports
each entire entry against the same FP64 tensor.

| Entry | HF L2 | Device L2 | HF peak/RMS | Device peak/RMS |
|---:|---:|---:|---:|---:|
| 8 | .01035 | .00995 | .527 | .527 |
| 20 | .01718 | .01675 | 1.993 | 2.219 |
| 30 | .05669 | .05601 | 4.811 | 3.126 |
| 46 | .09666 | .09545 | 11.353 | 13.581 |
| 63 | .21179 | .20824 | 24.131 | 24.333 |
| 67 | .27438 | .27522 | 29.443 | 31.321 |
| 70 | .19589 | .19739 | 15.641 | 23.273 |
| 71 | .19649 | .19774 | 25.613 | 19.944 |

All entries satisfy device L2 ≤ max(.015, 1.5 × HF L2) and device peak/RMS
≤ 1.5 × HF peak/RMS. The largest device/HF ratios are 1.00796 at 69 for L2
and 1.48795 at 70 for peak/RMS. The growth also occurs in HF against FP64.
The results support accumulated rounding and sensitivity to discrete choices,
with no evidence of a long GDP recurrence defect.

At entries 6, 8 and 67, saved HF and independent FP64 expert sets differ on
130, 222 and 1,372 rows. Applying the same double-precision router to HF and
device residuals gives 92, 175 and 1,349 rows with different sets. These are
reconstructed decisions, not device ID captures (`342-5j-compare.log`).

The entry criterion does not bound individual rows. At entry 71, applying
both limits per row puts 626 device rows outside one or both limits, or
664 HF rows with the roles reversed. At position 498 the HF and device L2
errors against FP64 are .7052 and .7094. At 1883 they are .3255 and .8072.
At entry 8, position 1593, they are .0463 and .0090. `342-5j-vs64.tsv` holds
both errors and both peaks for all 168,336 long prompt rows.

### First end-to-end timings

Times start at `engine_submit` and end at the completion event. They include
the head, candidate selection and per-layer timing instrumentation. Weight
loading, tokenization and residual and logit dumps are outside the timed runs.
The isolated D129 uses `ENGINE_UNLOCKED_ARENA=1`, `--mem-floor 5`, a 4,096-token
context and the default BF16 XMX paths.

For the same independent long MoE inputs and GPU routing, wall time falls
from 12.681 s with CPU misses to 7.104 s with staging. The planner sees
different available memory: 308,550 disk assignments before, 300,509 after.
The comparison includes both placement and storage variation. The separate
full forward takes 10.810 s for 2,338 tokens, of which 6.595 s is MoE.
Staging waits occupy 3.969 s of device time. The GPU spends 0.562 s on expert
products. A larger staging window could keep more reads outstanding, at the
cost of resident experts. These one-card runs launch and synchronize each mixer separately.

`342-5i-times.log` sums each step's 28 MoE rows. Prompt `gpu_ms` includes staged
products. `stage_wait_ms` measures device waits on transfers. `wait_ms` is the
host wait on disk reads. The submission window for `overlap_ms` includes device
waits, so overlap is not a measure of hidden cost. For decode, GPU work outside
the experts is included only in wall time.

| Run | Prefill ms | Decode rows | Mean ms/row | Tokens/s | GPU experts ms | CPU misses ms | Disk wait ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short free greedy | 215.09 | 63 | 73.80 | 13.55 | 2.91 | 11.13 | 35.92 |
| Short fixed | 227.74 | 7 | 67.00 | 14.92 | 3.10 | 9.51 | 30.47 |
| Long fixed | 10810.08 | 2 | 65.38 | 15.30 | 3.11 | 10.24 | 28.62 |

The free run feeds back the sampled ID for 63 steps. The answer to “What is the
capital of France? Answer in one word.” is `Paris`. EOS is token 52. The fixed
64-token measurement includes twelve tokens after EOS. The raw decode and IDs
are in `342-5i-g-audit.log`.

### Disk order control

In the isolated replay, seven short decode inputs read 1,158,758,400 bytes per
path at 3.603 GB/s forced and 3.923 GB/s GPU-selected. Two long decode inputs
read 285,491,200 bytes at 1.465 and 3.869 GB/s. The order control runs the
GPU gate first, then the forced gate. Each sees the long prompt, its two
decode inputs and the seven independent short decode inputs. These are replay
inputs, not a nine-token continuation. Both read 1,269,596,160 decode bytes.
The GPU gate reaches 2.965 GB/s and forced routing 1.226 GB/s.

Every selected set matches. Rank order can change the order of disk requests.
Even the 117 nonempty batches with identical disk order take 228 ms total
on GPU routing versus 575 ms forced. Six forced batches in the second step
each take over 33 ms. Neither order alone explains the gap. The measured
interval includes reader scheduling. System swap is high during this control.
`342-5i-rates.log` gives the individual rates and identical-order totals.

### Run conditions

Sysman reports 25,669,140,480 bytes. The shared planner keeps the normal
1 GiB reserve and places 12,891,389,952 bytes of experts on the card. The
long timed run starts with 20,542,083,072 available host bytes and assigns
11,621,302,272 expert bytes to the arena and 23,403,036,672 to disk. Each
load measures memory again. System swap deltas are pages. The kernel log
queries for every interval and the wider window find no copy-engine reset,
GPU hang or binding error (`checks-5i/342-5i-*/run.times.kernel.log`).

| Run | Log suffix | In | Out |
|---|---|---:|---:|
| Short isolated | rs | 46884 | 152850 |
| Short load stopped by guard at 5,532,655,616 B | s | 5684 | 74158 |
| Short trace | s2 | 6856 | 67560 |
| Long trace | l | 30299 | 336872 |
| Long timed | lt | 30528 | 51652 |
| Free greedy | g | 15662 | 4395 |
| Long isolated | rl | 116186 | 60062 |
| Short timed | st | 8858 | 58925 |
| Order control | reverse | 352471 | 413598 |
