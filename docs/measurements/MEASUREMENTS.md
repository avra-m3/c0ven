# Measurements

[Serving performance](#serving-performance) and [agreement with references](#agreement-with-references)
describe the builds and workloads shown. The [engine design](#engine-design) tables give the evidence
behind specific choices. Each date links to the first row of that test.

To time your own server, run the [benchmark](../BENCHMARKS.md).

## The test machine

Unless a result names another machine, it uses this one:

- two Intel Arc Pro B60 cards (24 GB each), each on its own PCIe 5.0 x8 link to the CPU;
- an AMD Ryzen 9 7945HX: 16 Zen 4 cores on two CCDs, with AVX-512 (VNNI, VBMI, BF16, IFMA);
- 96 GiB of dual-channel DDR5 at 5200 MT/s, about 90 GiB of it visible to Linux;
- a PCIe 4.0 NVMe SSD, which holds the model files;
- Linux 6.17 with the in-tree `xe` driver, and the engine image's user-space stack: compute-runtime 26.40.40196.8,
  IGC 2.42.6 and the Level Zero loader 1.32.0 ([ADR-0002](../adr/0002-pin-the-toolchain.md)). Rows measured before
  2026-11-06 ran on compute-runtime 26.35.39758.10 and IGC 2.41.5.

## How the numbers were taken

Times and rates are medians of at least five runs or ranges from lowest to highest, unless stated otherwise.
Parentheses give the range after the median. Other programs share the host. Compare results from the same test,
especially for loads and work on the CPU.

A → B gives the result before and after a change. To [judge a speed change](../adr/0016-how-a-change-is-judged.md),
run A, B, B, A in that order for at least three rounds in one sitting. Each run starts a fresh process
with the same inputs. Report the median and range for both builds and note any change in output tokens.
The tables also identify shorter tests and replays. Gains from separate comparisons do not add up.

Kernel timings follow [at least 50 ms of work](#the-clock) to bring the card out of idle.
The [reference prompts](REFERENCE_OUTPUTS.md#the-prompt-set) include `doc-4k-qa` and `doc-32k`.
The prompts `long-4k` to `long-256k`, `s512`, `s1024` and `s4352` are separate inputs named for their length.

## Serving performance

### Single-user benchmark on B60s

C0ven 0.60.4 ([`f98396f7`](https://github.com/avra-m3/c0ven/commit/f98396f75c7c79be541aa0eb1009f6ef0f9d7295)), Release for
`zen4` and `bmg-g21`, on [the test machine](#the-test-machine) with Linux 7.0.0-56.
Each combination of model, card count and drafting setting uses one fresh server for the pair of
whole-answer tasks and another for the short test. Each server starts with one slot, an empty
engine cache, reserved huge pages and no prompt checkpoints. One card means card 0.
The client runs on the same PC. No timed request fails or reuses cached prompt tokens.
[Server and client commands](../BENCHMARKS.md#compare-drafting-settings).

The files are [Qwen4 UD-Q4_K_XL](../MODEL_FILES.md#qwen4-35b-a3b), Flash-Next IQ3_S and
[Nano's indexed MXFP4 checkpoint](../MODEL_FILES.md#nemochonk-nano). MTP uses the
[raw BF16 weights](../MODEL_FILES.md#the-mtp-layer) for each Qwen and the built-in layer for Nano.
The DFlash 2 runs use [model-specific weights](../BENCHMARKS.md#compare-drafting-settings).

On two cards, Nano uses `ENGINE_NO_P2P=1` for every setting. The cards exchange data through host
memory. With direct transfers on this machine, Nano with DFlash 2 rejects the first prompt.
Both Qwen models use direct transfers between cards.
The engine places experts and n-grams automatically. Both tests exclude warm-ups.

#### Whole answers

The [two requests](../BENCHMARKS.md#whole-answers) ask for a weekend plan and a book summary.
Each server uses 49,152 tokens of context. After one warm-up, the client sends the pair five times
in that order. All 180 answers stop naturally, with 203 to 911 output tokens each.
None reaches the 4,096-token limit. System-wide swap writes during a run, including warm-up,
reach 2,982 MiB. On one card, Flash-Next caches 1 GiB of n-grams in RAM with drafting off
and none with either drafter. On two cards, it caches 21 GiB with drafting off and 20 GiB
with either drafter. With MTP on one card, Nano leaves 331.5 MiB of expert weights on disk.

Both times start when the client sends the request. First text is the wait for the first letter
or digit of the answer. Total includes the entire stream. Words count only the visible answer.
Output tokens include any reasoning.

Write and Read are the engine’s [generation and prompt rates](../BENCHMARKS.md#read-the-results).
Each column gives the median and the range of the five runs.
A single value means all five agree at the precision shown.

##### Weekend plan

A 46-word request asks for about 500 words on a two-day trip to Kyoto. With the chat template,
the request takes 82 tokens on Qwen4, 71 on Flash-Next and 73 on Nano.

| Model | B60s | Drafting | First text (s) | Total (s) | Words | Write (tokens/s) | Read (tokens/s) | Output tokens | Measured (UTC) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| <a id="2027-01-02-b60-kyoto"></a>Qwen4-35B-A3B | 1 | Off | 0.11 (0.11–0.12) | 9.47 (8.61–9.84) | 572 (528–604) | 88.0 (87.5–89.6) | 875 (859–876) | 841 (750–859) | [2027-01-02](#2027-01-02-b60-kyoto) |
| Qwen4-35B-A3B | 1 | MTP | 0.12 (0.11–0.12) | 8.16 (7.46–8.41) | 586 (533–630) | 103.6 (102.4–106.3) | 874 (867–875) | 829 (783–863) | [2027-01-02](#2027-01-02-b60-kyoto) |
| Qwen4-35B-A3B | 1 | DFlash 2 | 0.11 (0.11–0.13) | 8.07 (7.89–9.18) | 598 (525–648) | 103.0 (97.4–104.5) | 868 (860–870) | 827 (760–897) | [2027-01-02](#2027-01-02-b60-kyoto) |
| Qwen4-35B-A3B | 2 | Off | 0.07 | 7.21 (7.20–7.24) | 553 | 116.1 (115.7–116.3) | 1,420 (1,390–1,428) | 831 | [2027-01-02](#2027-01-02-b60-kyoto) |
| Qwen4-35B-A3B | 2 | MTP | 0.07 | 5.66 (5.65–5.69) | 553 | 148.4 (147.6–148.6) | 1,425 (1,388–1,429) | 831 | [2027-01-02](#2027-01-02-b60-kyoto) |
| <a id="2027-01-01-b60-kyoto-qwen4"></a>Qwen4-35B-A3B | 2 | DFlash 2 | 0.08 | 5.88 (5.87–5.91) | 553 | 142.6 (141.9–142.9) | 1,408 (1,367–1,413) | 831 | [2027-01-01](#2027-01-02-b60-kyoto) |
| Qwen3.8-Flash-Next | 1 | Off | 0.33 (0.32–0.37) | 17.32 (17.14–18.34) | 585 (572–605) | 45.6 (44.3–46.7) | 219 (197–228) | 788 (749–822) | [2027-01-02](#2027-01-02-b60-kyoto) |
| Qwen3.8-Flash-Next | 1 | MTP | 0.35 (0.33–0.37) | 14.27 (12.91–15.14) | 586 (559–618) | 58.9 (54.7–60.7) | 211 (201–217) | 801 (764–829) | [2027-01-02](#2027-01-02-b60-kyoto) |
| Qwen3.8-Flash-Next | 1 | DFlash 2 | 0.35 (0.34–0.36) | 15.21 (14.64–15.46) | 579 (568–624) | 53.8 (51.7–57.4) | 206 (202–216) | 797 (770–836) | [2027-01-02](#2027-01-02-b60-kyoto) |
| Qwen3.8-Flash-Next | 2 | Off | 0.14 (0.13–0.14) | 11.30 (10.63–13.14) | 603 (552–667) | 71.4 (70.0–71.8) | 540 (531–543) | 796 (750–911) | [2027-01-02](#2027-01-02-b60-kyoto) |
| Qwen3.8-Flash-Next | 2 | MTP | 0.14 | 7.56 (7.46–7.73) | 581 (538–587) | 103.6 (101.6–104.1) | 536 (525–541) | 774 (745–788) | [2027-01-02](#2027-01-02-b60-kyoto) |
| Qwen3.8-Flash-Next | 2 | DFlash 2 | 0.14 | 8.53 (8.01–8.69) | 569 (548–589) | 92.1 (90.2–95.2) | 527 (508–536) | 768 (751–788) | [2027-01-02](#2027-01-02-b60-kyoto) |
| <a id="2027-01-02-b60-kyoto-nano"></a>NemoChonk Nano | 1 | Off | 0.33 (0.33–0.35) | 14.23 (13.98–17.66) | 348 (338–439) | 34.4 (33.8–34.5) | 224 (209–224) | 479 (471–597) | [2027-01-02](#2027-01-02-b60-kyoto) |
| NemoChonk Nano | 1 | MTP | 0.40 (0.38–0.55) | 21.26 (20.41–24.49) | 338 (327–394) | 22.4 (21.7–22.6) | 186 (151–200) | 464 (452–534) | [2027-01-02](#2027-01-02-b60-kyoto) |
| NemoChonk Nano | 1 | DFlash 2 | 0.41 (0.33–0.44) | 19.53 (16.35–24.63) | 336 (282–417) | 24.1 (23.9–25.1) | 183 (172–227) | 457 (400–584) | [2027-01-02](#2027-01-02-b60-kyoto) |
| NemoChonk Nano | 2 | Off | 0.18 (0.17–0.22) | 10.63 (10.46–12.47) | 357 (332–416) | 46.7 (46.1–47.0) | 415 (338–433) | 492 (481–575) | [2027-01-02](#2027-01-02-b60-kyoto) |
| NemoChonk Nano | 2 | MTP | 0.21 (0.21–0.28) | 16.90 (16.39–18.44) | 358 (343–385) | 29.6 (29.2–30.6) | 356 (269–365) | 504 (477–531) | [2027-01-02](#2027-01-02-b60-kyoto) |
| NemoChonk Nano | 2 | DFlash 2 | 0.26 (0.20–0.28) | 15.94 (15.63–17.02) | 383 (367–394) | 33.2 (32.7–34.9) | 290 (270–382) | 534 (512–550) | [2027-01-02](#2027-01-02-b60-kyoto) |

##### Book summary

The request includes all 12 chapters of *Alice’s Adventures in Wonderland* (26,545 words) and
asks for a summary of about 300 words. The request takes 37,859 tokens on Qwen4, 37,848 on Flash-Next and 37,861 on Nano.

| Model | B60s | Drafting | First text (s) | Total (s) | Words | Write (tokens/s) | Read (tokens/s) | Output tokens | Measured (UTC) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| <a id="2027-01-02-b60-book"></a>Qwen4-35B-A3B | 1 | Off | 9.33 (9.19–9.51) | 13.86 (13.76–14.00) | 285 (281–295) | 79.2 (76.3–82.3) | 4,088 (4,007–4,152) | 361 (353–366) | [2027-01-02](#2027-01-02-b60-book) |
| Qwen4-35B-A3B | 1 | MTP | 9.21 (9.20–9.23) | 12.66 (12.64–12.89) | 287 (285–290) | 102.6 (97.3–103.3) | 4,144 (4,135–4,146) | 358 (356–369) | [2027-01-02](#2027-01-02-b60-book) |
| Qwen4-35B-A3B | 1 | DFlash 2 | 9.19 (9.19–9.24) | 12.58 (12.48–12.88) | 286 (276–296) | 101.1 (100.0–107.4) | 4,151 (4,140–4,153) | 349 (346–375) | [2027-01-02](#2027-01-02-b60-book) |
| Qwen4-35B-A3B | 2 | Off | 5.95 (5.94–5.97) | 9.17 (9.16–9.20) | 291 | 109.0 (108.8–109.1) | 6,419 (6,393–6,430) | 353 | [2027-01-02](#2027-01-02-b60-book) |
| Qwen4-35B-A3B | 2 | MTP | 5.95 (5.95–5.98) | 8.49 (8.48–8.52) | 291 | 138.2 (138.0–138.2) | 6,422 (6,386–6,423) | 353 | [2027-01-02](#2027-01-02-b60-book) |
| <a id="2027-01-01-b60-book-qwen4"></a>Qwen4-35B-A3B | 2 | DFlash 2 | 5.98 (5.98–6.01) | 8.48 (8.47–8.51) | 291 | 140.1 (139.5–140.5) | 6,404 (6,369–6,406) | 353 | [2027-01-01](#2027-01-02-b60-book) |
| Qwen3.8-Flash-Next | 1 | Off | 20.24 (20.12–20.75) | 30.71 (29.26–31.19) | 363 (330–365) | 41.9 (41.2–44.3) | 1,874 (1,829–1,887) | 433 (397–438) | [2027-01-02](#2027-01-02-b60-book) |
| Qwen3.8-Flash-Next | 1 | MTP | 20.17 (20.15–20.97) | 28.56 (27.81–29.23) | 356 (355–362) | 53.4 (47.8–55.0) | 1,882 (1,811–1,883) | 429 (423–434) | [2027-01-02](#2027-01-02-b60-book) |
| Qwen3.8-Flash-Next | 1 | DFlash 2 | 20.27 (20.23–21.57) | 28.62 (28.14–30.31) | 328 (322–352) | 49.7 (45.0–50.4) | 1,871 (1,760–1,877) | 394 (393–420) | [2027-01-02](#2027-01-02-b60-book) |
| Qwen3.8-Flash-Next | 2 | Off | 11.65 (11.64–11.77) | 17.71 (17.66–18.48) | 337 (330–345) | 67.8 (64.7–68.2) | 3,262 (3,232–3,265) | 410 (408–435) | [2027-01-02](#2027-01-02-b60-book) |
| Qwen3.8-Flash-Next | 2 | MTP | 11.77 (11.70–12.37) | 16.30 (16.21–16.89) | 342 (329–356) | 94.9 (91.5–97.1) | 3,231 (3,071–3,247) | 430 (408–441) | [2027-01-02](#2027-01-02-b60-book) |
| Qwen3.8-Flash-Next | 2 | DFlash 2 | 11.73 (11.71–11.90) | 16.50 (16.09–16.80) | 333 (316–371) | 91.1 (84.6–93.5) | 3,244 (3,197–3,245) | 410 (390–463) | [2027-01-02](#2027-01-02-b60-book) |
| <a id="2027-01-02-b60-book-nano"></a>NemoChonk Nano | 1 | Off | 40.00 (39.30–40.27) | 52.01 (50.87–53.63) | 213 (186–245) | 21.7 (21.4–21.9) | 948 (941–965) | 268 (230–299) | [2027-01-02](#2027-01-02-b60-book) |
| NemoChonk Nano | 1 | MTP | 43.30 (42.65–44.70) | 59.26 (58.36–61.44) | 226 (206–254) | 17.1 (16.8–17.4) | 876 (848–889) | 283 (258–316) | [2027-01-02](#2027-01-02-b60-book) |
| NemoChonk Nano | 1 | DFlash 2 | 45.65 (40.83–47.44) | 58.51 (53.34–61.24) | 193 (186–206) | 17.8 (16.9–18.3) | 830 (800–929) | 241 (230–258) | [2027-01-02](#2027-01-02-b60-book) |
| NemoChonk Nano | 2 | Off | 24.16 (23.67–25.36) | 33.92 (31.79–34.98) | 218 (186–231) | 28.3 (28.2–28.4) | 1,571 (1,496–1,602) | 272 (230–286) | [2027-01-02](#2027-01-02-b60-book) |
| NemoChonk Nano | 2 | MTP | 26.51 (25.94–27.65) | 39.77 (37.96–41.63) | 201 (165–222) | 18.5 (18.0–19.6) | 1,431 (1,372–1,462) | 246 (203–278) | [2027-01-02](#2027-01-02-b60-book) |
| NemoChonk Nano | 2 | DFlash 2 | 29.80 (26.12–30.14) | 43.75 (40.92–46.61) | 214 (186–244) | 16.4 (15.8–20.5) | 1,274 (1,259–1,452) | 263 (230–299) | [2027-01-02](#2027-01-02-b60-book) |

#### Short replies

The server has 8,192 tokens of context.
With one card, Flash-Next caches 1 GiB of
n-grams in host RAM with drafting off and none with either drafter. With two cards it caches
22 GiB with drafting off, 20 GiB with MTP and 21 GiB with DFlash 2.
With MTP on one card, Nano leaves 60.6 MiB of expert weights on disk.
The host is shared. System-wide swap writes reach 1,489 MiB in one run, including warm-ups.

Four warm-ups precede five passes of [20 prompts](../BENCHMARKS.md#workload).
Of 1,800 timed replies, 1,703 stop at the 128-token limit (`finish_reason: length`).
One more ends naturally at 128 tokens. The last output can be part of an unfinished answer.

Throughput counts output tokens per second over a whole pass, including prompt time. The table gives the
mean and [approximate 95% confidence interval](../BENCHMARKS.md#how-much-to-trust-a-number).
The median comes with the lowest and highest pass rates. First and last are mean times from
sending a request to its first and last output. Warm-ups do not count in any table.

| Model | B60s | Drafting | Mean (tokens/s) | Median (range) | First (ms) | Last (s) | Measured |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| Qwen4-35B-A3B | 1 | Off | 81.1 ± 0.1 | 81.1 (80.9–81.1) | 163 | 1.58 | <a id="2027-01-01-b60-baselines"></a>[2027-01-01](#2027-01-01-b60-baselines) |
| Qwen4-35B-A3B | 1 | MTP | 104.4 ± 2.5 | 104.2 (101.8–106.7) | 167 | 1.22 | [2027-01-01](#2027-01-01-b60-baselines) |
| Qwen4-35B-A3B | 1 | DFlash 2 | 130.8 ± 2.5 | 131.3 (128.1–132.8) | 165 | 0.98 | [2027-01-01](#2027-01-01-b60-baselines) |
| Qwen4-35B-A3B | 2 | Off | 106.5 ± 0.6 | 106.8 (105.6–106.9) | 109 | 1.20 | [2027-01-01](#2027-01-01-b60-baselines) |
| Qwen4-35B-A3B | 2 | MTP | 148.5 ± 0.5 | 148.3 (148.1–149.0) | 111 | 0.86 | [2027-01-01](#2027-01-01-b60-baselines) |
| Qwen4-35B-A3B | 2 | DFlash 2 | 185.6 ± 0.1 | 185.6 (185.5–185.7) | 110 | 0.69 | [2027-01-01](#2027-01-01-b60-baselines) |
| Qwen3.8-Flash-Next | 1 | Off | 29.5 ± 1.3 | 29.7 (28.2–30.6) | 687 | 4.33 | [2027-01-01](#2027-01-01-b60-baselines) |
| Qwen3.8-Flash-Next | 1 | MTP | 32.5 ± 2.8 | 32.5 (29.3–35.1) | 884 | 3.94 | [2027-01-01](#2027-01-01-b60-baselines) |
| Qwen3.8-Flash-Next | 1 | DFlash 2 | 46.3 ± 0.8 | 46.4 (45.6–47.3) | 666 | 2.76 | [2027-01-01](#2027-01-01-b60-baselines) |
| Qwen3.8-Flash-Next | 2 | Off | 61.9 ± 1.4 | 62.3 (59.9–62.5) | 249 | 2.06 | [2027-01-01](#2027-01-01-b60-baselines) |
| Qwen3.8-Flash-Next | 2 | MTP | 83.9 ± 4.3 | 85.7 (79.4–87.4) | 283 | 1.52 | [2027-01-01](#2027-01-01-b60-baselines) |
| Qwen3.8-Flash-Next | 2 | DFlash 2 | 103.3 ± 2.4 | 103.8 (100.2–105.1) | 266 | 1.24 | [2027-01-01](#2027-01-01-b60-baselines) |
| NemoChonk Nano | 1 | Off | 20.5 ± 1.4 | 20.4 (19.3–22.0) | 1,442 | 6.08 | <a id="2027-01-01-b60-baselines-nano"></a>[2027-01-01](#2027-01-01-b60-baselines) |
| NemoChonk Nano | 1 | MTP | 16.5 ± 0.4 | 16.3 (16.2–16.9) | 1,609 | 7.50 | [2027-01-01](#2027-01-01-b60-baselines) |
| NemoChonk Nano | 1 | DFlash 2 | 19.1 ± 0.8 | 19.3 (18.3–19.7) | 1,226 | 6.53 | [2027-01-01](#2027-01-01-b60-baselines) |
| NemoChonk Nano | 2 | Off | 47.0 ± 1.7 | 47.5 (44.7–48.0) | 414 | 2.64 | [2027-01-01](#2027-01-01-b60-baselines) |
| NemoChonk Nano | 2 | MTP | 65.5 ± 1.6 | 65.5 (64.0–67.5) | 489 | 1.90 | [2027-01-01](#2027-01-01-b60-baselines) |
| NemoChonk Nano | 2 | DFlash 2 | 67.1 ± 4.4 | 66.9 (62.7–72.2) | 488 | 1.85 | [2027-01-01](#2027-01-01-b60-baselines) |

Prompt and decode rates are the means of the engine's per-request rates. The drafter and
[lookup](../DESIGN.md#lookup) columns give accepted tokens over verified tokens for model proposals
and copies of earlier text. “Different” counts replies out of 100 whose text hash differs from the
reply with drafting off for the same prompt, pass, model and card count.

The [runs](#2027-01-01-b60-baselines) measure complete configurations. Models can split the same text into
different numbers of tokens. The benchmark does not test answer quality.

| Model | B60s | Drafting | Prompt (tokens/s) | Decode (tokens/s) | Drafter | Lookup | Output tokens | Different |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| <a id="2027-01-01-b60-baselines-engine"></a>Qwen4-35B-A3B | 1 | Off | 1,769 | 89.7 | — | — | 12,799 | — |
| Qwen4-35B-A3B | 1 | MTP | 1,739 | 127.4 | 5,749/8,080 | 1,062/1,094 | 12,792 | 82 |
| Qwen4-35B-A3B | 1 | DFlash 2 | 1,747 | 173.3 | 7,766/12,460 | 945/951 | 12,800 | 81 |
| Qwen4-35B-A3B | 2 | Off | 2,676 | 116.3 | — | — | 12,800 | — |
| Qwen4-35B-A3B | 2 | MTP | 2,651 | 177.5 | 5,935/8,340 | 690/695 | 12,800 | 0 |
| Qwen4-35B-A3B | 2 | DFlash 2 | 2,655 | 241.1 | 7,965/13,157 | 665/665 | 12,800 | 0 |
| Qwen3.8-Flash-Next | 1 | Off | 391 | 35.1 | — | — | 12,781 | — |
| Qwen3.8-Flash-Next | 1 | MTP | 311 | 42.7 | 6,267/8,953 | 1,992/2,092 | 12,769 | 42 |
| Qwen3.8-Flash-Next | 1 | DFlash 2 | 403 | 63.3 | 7,119/12,292 | 2,237/2,331 | 12,783 | 47 |
| Qwen3.8-Flash-Next | 2 | Off | 1,083 | 69.9 | — | — | 12,781 | — |
| Qwen3.8-Flash-Next | 2 | MTP | 967 | 108.3 | 6,199/8,922 | 2,251/2,404 | 12,780 | 46 |
| Qwen3.8-Flash-Next | 2 | DFlash 2 | 1,017 | 144.6 | 7,210/12,468 | 2,230/2,330 | 12,779 | 46 |
| NemoChonk Nano | 1 | Off | 186 | 26.7 | — | — | 12,429 | — |
| NemoChonk Nano | 1 | MTP | 166 | 21.0 | 5,669/8,725 | 1,443/1,449 | 12,433 | 62 |
| NemoChonk Nano | 1 | DFlash 2 | 218 | 23.5 | 5,752/8,110 | 1,731/1,744 | 12,445 | 70 |
| NemoChonk Nano | 2 | Off | 638 | 55.7 | — | — | 12,435 | — |
| NemoChonk Nano | 2 | MTP | 540 | 94.9 | 5,601/8,685 | 1,852/1,890 | 12,446 | 53 |
| NemoChonk Nano | 2 | DFlash 2 | 552 | 102.5 | 5,953/9,344 | 1,768/1,813 | 12,441 | 51 |

Mean seconds from send to last output with the 128-token limit. Each cell covers 25 requests
from the [same runs](#2027-01-01-b60-baselines):

| Model | B60s | Drafting | Writing | Math | Code | Summary |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| <a id="2027-01-01-b60-baselines-tasks"></a>Qwen4-35B-A3B | 1 | Off | 1.50 | 1.51 | 1.55 | 1.75 |
| Qwen4-35B-A3B | 1 | MTP | 1.33 | 1.11 | 0.98 | 1.48 |
| Qwen4-35B-A3B | 1 | DFlash 2 | 1.24 | 0.73 | 0.72 | 1.22 |
| Qwen4-35B-A3B | 2 | Off | 1.15 | 1.15 | 1.17 | 1.33 |
| Qwen4-35B-A3B | 2 | MTP | 0.95 | 0.75 | 0.72 | 1.03 |
| Qwen4-35B-A3B | 2 | DFlash 2 | 0.87 | 0.51 | 0.52 | 0.86 |
| Qwen3.8-Flash-Next | 1 | Off | 3.93 | 3.90 | 4.48 | 5.02 |
| Qwen3.8-Flash-Next | 1 | MTP | 3.82 | 3.28 | 3.86 | 4.81 |
| Qwen3.8-Flash-Next | 1 | DFlash 2 | 2.85 | 2.15 | 2.33 | 3.70 |
| Qwen3.8-Flash-Next | 2 | Off | 1.95 | 1.93 | 2.03 | 2.35 |
| Qwen3.8-Flash-Next | 2 | MTP | 1.73 | 1.26 | 1.16 | 1.95 |
| Qwen3.8-Flash-Next | 2 | DFlash 2 | 1.44 | 0.90 | 0.84 | 1.77 |
| NemoChonk Nano | 1 | Off | 4.84 | 5.44 | 6.14 | 7.90 |
| NemoChonk Nano | 1 | MTP | 6.47 | 6.88 | 6.99 | 9.68 |
| NemoChonk Nano | 1 | DFlash 2 | 5.52 | 6.29 | 6.09 | 8.21 |
| NemoChonk Nano | 2 | Off | 2.16 | 2.57 | 2.66 | 3.18 |
| NemoChonk Nano | 2 | MTP | 1.85 | 1.66 | 1.47 | 2.60 |
| NemoChonk Nano | 2 | DFlash 2 | 1.91 | 1.46 | 1.39 | 2.66 |

### Flash-Next on one and two B60s

C0ven 0.12.2 serves IQ3_S with DFlash 2 and the image encoder. One slot, 262,144 tokens of context,
greedy decoding, up to 512 tokens out. Each case uses six fresh server processes. The client times
`/v1/chat/completions`. Prompt rate divides input tokens by time to first token. Decode rate divides
the remaining output tokens by time from first to last token.

| Prompt | B60s | Prompt (tokens/s) | Decode (tokens/s) | First token (s) | Measured |
| --- | ---: | ---: | ---: | ---: | --- |
| `doc-4k-qa` (4,159 tokens) | 1 | 1,446.5 (1,375.8-1,471.7) | 48.68 (48.28-50.45) | 2.88 (2.83-3.02) | <a id="2026-11-01-against-strata-and-llama-cpp"></a>[2026-11-01](#2026-11-01-against-strata-and-llama-cpp) |
| `doc-4k-qa` | 2 | 2,379.1 (2,356.6-2,386.8) | 102.31 (83.57-105.55) | 1.75 (1.74-1.76) | [2026-11-01](#2026-11-01-against-strata-and-llama-cpp) |
| `doc-32k` (32,010 tokens) | 1 | 1,495.6 (1,356.7-1,497.2) | 53.18 (43.06-54.51) | 21.40 (21.38-23.59) | [2026-11-01](#2026-11-01-against-strata-and-llama-cpp) |
| `doc-32k` | 2 | 2,634.5 (2,608.3-2,637.4) | 99.43 (98.29-129.41) | 12.15 (12.14-12.27) | [2026-11-01](#2026-11-01-against-strata-and-llama-cpp) |
| 255,017 tokens | 1 | 1,102.1 (1,072.1-1,102.9) | 37.27 (36.49-38.17) | 231.39 (231.22-237.86) | [2026-11-01](#2026-11-01-against-strata-and-llama-cpp) |
| 255,017 tokens | 2 | 2,134.7 (2,131.5-2,135.9) | 75.53 (65.69-81.31) | 119.47 (119.39-119.64) | [2026-11-01](#2026-11-01-against-strata-and-llama-cpp) |

On [`doc-32k`](#2026-11-01-against-strata-and-llama-cpp) some replies end at 110 tokens and others at 512.
The two fastest decode runs on two cards both reach 512.

Four simultaneous requests use `--slots 4 --kv-tokens 524288 --default-max-tokens 32768`.
`agent-turn1` to `agent-turn4` share no prefix and stop at tool calls. The aggregate rate counts
all output tokens from the first send to the last reply, including prompt time.

| Load | Aggregate (tokens/s) | All four replies started (s) | All four finished (s) | Measured |
| --- | ---: | ---: | ---: | --- |
| Two B60s, 22,324 input tokens | 40.91 (36.00-43.78) | 13.04 (12.70-13.15) | 16.72 (15.67-18.06) | [2026-11-01](#2026-11-01-against-strata-and-llama-cpp) |

### One Arc Pro B65

[Issue #5](https://github.com/avra-m3/c0ven/issues/5) uses one 32 GB B65 on a PCIe 3.0 x8 link to an
Intel Core i7-7800X (six cores). C0ven `e0ac293` runs IQ3_S with DFlash 2, the image encoder and one slot at
the file's context length. Six fresh server processes. For `doc-4k-qa` the server counts 4,197 prompt
tokens, while the reference has 4,159.

| Prompt | Prompt (tokens/s) | Decode (tokens/s) | First token (s) | Measured |
| --- | ---: | ---: | ---: | --- |
| `doc-4k-qa` | 916.8 (913.3-918.9) | 33.67 (33.41-34.16) | 4.579 (4.567-4.595) | <a id="2026-11-12-arc-pro-b65"></a>[2026-11-12](#2026-11-12-arc-pro-b65) |
| `doc-32k` | 918.6 (917.1-919.1) | 32.77 (31.86-33.94) | 34.849 (34.826-34.902) | [2026-11-12](#2026-11-12-arc-pro-b65) |

### Qwen4

| Qwen4-35B-A3B with DFlash on two B60s | Decode on `long-gen` | Measured |
| --- | --- | --- |
| UD-Q4_K_XL, `cdd110e1` with the patch from `a797938f`, four fresh servers | 143.57 (143.52-143.63) tokens/s for 101 input and 3,870 output tokens. Verification takes 12.095 ms per window with 1.327 drafts accepted. | <a id="2026-12-16-qwen4-q8-decode"></a>[2026-12-16](#2026-12-16-qwen4-q8-decode) |
| UD-Q6_K_XL, `cdd110e1` with the changes through `4effa652`, six fresh servers | 142.36 (142.18-142.55) tokens/s. Five runs produce the same 3,951 tokens; one ends at 3,716. Verification takes 12.072 ms per window with 1.289 drafts accepted. | <a id="2026-12-16-dense-decode-tail-costs-q6"></a>[2026-12-16](#2026-12-16-dense-decode-tail-costs-q6) |

### NemoChonk Nano

C0ven `b053f8c1` runs the BF16 path on two B60s with the cache sizes below, one slot and a context of 8,192 tokens.
Each of six fresh servers per setting handles one uncached greedy request. The server times 2,509
prompt tokens and the last 95 of 96 output tokens.

| Drafting | Experts per layer on the cards | Prompt (tokens/s) | Decode (tokens/s) | Measured |
| --- | ---: | ---: | ---: | --- |
| Off | 333 | 1,349.37 (1,286.89-1,397.44) | 50.75 (50.59-50.85) | <a id="2026-12-28-nano-fp8"></a>[2026-12-28](#2026-12-28-nano-fp8) |
| MTP | 306 | 1,247.82 (1,237.69-1,292.47) | 74.03 (70.32-74.38) | [2026-12-28](#2026-12-28-nano-fp8) |

On one B60, `f98396f7` → [one verification tile](../adr/0145-nano-verification.md).
Linux 7.0.0-56, indexed Nano `734979ee`, built-in MTP or DFlash 2 `9ab9d4aa`. One slot at
8,192 tokens, 34 GiB of huge pages in the plan, deterministic fixed work, no checkpoints.
Three ABBA rounds per drafter. Each fresh server gets the [benchmark](../BENCHMARKS.md)
warm-ups, then the first writing, math, code and summary requests in order, greedy,
128 tokens each. DFlash 2 also gets the fifth request in each category at up to 64 tokens
before the warm-ups. The output rate includes prompts and drafting, from the first send
to the last content delta. Window time covers target verification, sampling and commit.
Accepted drafts include lookup. The responses and acceptance counts match across builds.

| Draft | ms/window | Accepted drafts/window | Output tokens/s | Measured |
| --- | --- | --- | --- | --- |
| MTP | 105.652 (104.039–112.070) → 47.059 (43.798–51.109) | 1.60345 | 19.66 (18.80–20.02) → 32.60 (30.16–33.97) | <a id="2027-01-02-nano-verification"></a>[2027-01-02](#2027-01-02-nano-verification) |
| DFlash 2 | 106.332 (103.739–108.744) → 43.282 (42.579–44.993) | 1.95070 | 21.44 (21.04–21.92) → 34.01 (33.67–34.58) | [2027-01-02](#2027-01-02-nano-verification) |

The [Nano reference inputs](REFERENCE_OUTPUTS.md#the-nemochonk-base) give identical FP32 logits
on both builds at all 4,995 scored positions.

### Other quants

The [Flash-Next file tests](../adr/0038-the-other-quants-load.md) use C0ven `88e81f4` on two B60s,
one slot at 262,144 tokens and MTP drafting. Each file runs against IQ3_S in a separate ABBA series
with six fresh processes per file. Rates are for `doc-4k-qa`, greedy, 512 tokens out.
The last number in each rate column is the IQ3_S median from that series.

| File | Prompt (tokens/s) | Decode (tokens/s) | Greedy agreement with IQ3_S | Measured |
| --- | --- | --- | ---: | --- |
| IQ3_XXS | 2,151.6 (2,141.8-2,152.7) vs 2,008.6 | 98.30 (65.93-98.51) vs 84.84 | 93.60% | <a id="2026-10-19-other-quants"></a>[2026-10-19](#2026-10-19-other-quants) |
| IQ2_XS | 2,251.9 (2,241.7-2,253.9) vs 2,005.5 | 100.79 (100.64-101.01) vs 85.30 | 90.31% | [2026-10-19](#2026-10-19-other-quants) |
| Q2_0 | 2,239.8 (2,233.1-2,245.6) vs 2,014.1 | 104.42 (104.29-104.75) vs 85.83 | 89.93% | [2026-10-19](#2026-10-19-other-quants) |

[Agreement](#2026-10-19-other-quants) covers 1,063 positions on reference prompts up to 512 tokens.
IQ3_S itself matches 98.02% in this test. Peak RAM includes `long-256k` (246,571 tokens).

| File | Experts per layer in VRAM | Expert arena (GiB) | Peak anonymous RAM (GiB) | Measured |
| --- | ---: | ---: | ---: | --- |
| IQ3_S | 307 | 18.73 | 21.77-22.64 | [2026-10-19](#2026-10-19-other-quants) |
| IQ3_XXS | 369 | 11.15 | 14.43-14.62 | [2026-10-19](#2026-10-19-other-quants) |
| IQ2_XS | 460 | 3.35 | 6.71-7.10 | [2026-10-19](#2026-10-19-other-quants) |
| Q2_0 | 481 | 1.91 | Not separable from other processes | [2026-10-19](#2026-10-19-other-quants) |

The same workload on Unsloth's UD-IQ4_XS uses `a4ea069` with the
[UD-IQ4_XS changes](https://github.com/avra-m3/c0ven/pull/54).
The last ABBA round is incomplete. The memory figures include other processes on the host.

| File | Runs | Prompt (tokens/s) | Decode (tokens/s) | Peak anonymous RAM (GiB) | Measured |
| --- | ---: | ---: | ---: | --- | --- |
| UD-IQ4_XS | 4 | 1,916.3 (1,912.7-1,922.1) | 81.48 (81.21-81.80) | 32.06-32.18 | <a id="2026-10-29-ud-iq4xs-speed"></a>[2026-10-29](#2026-10-29-ud-iq4xs-speed) |
| IQ3_S | 5 | 2,054.1 (2,039.9-2,056.7) | 99.74 (99.67-100.15) | 21.19-21.24, one run at 25.75 | [2026-10-29](#2026-10-29-ud-iq4xs-speed) |

## Agreement with references

The engine and the reference read the same tokens from the [KL set](REFERENCE_OUTPUTS.md#the-kl-set).
Lower mean KL means closer next-token probabilities. Top-1 agreement is the share of positions where both
pick the same token. The [test tolerances](../TESTING.md#tolerances) depend on the model.

### Text

| Engine and reference, one token per step | Positions | Mean KL | Top-1 | Measured |
| --- | ---: | ---: | ---: | --- |
| Flash-Next IQ3_S (`54d4170`), BF16 checkpoint | 4,995 | 0.1584 | 84.72% | <a id="2026-10-29-kl-bf16"></a>[2026-10-29](#2026-10-29-kl-bf16) |
| Flash-Next UD-IQ4_XS ([same build as the speed test](#2026-10-29-ud-iq4xs-speed)), same reference | 4,995 | 0.1121 | 87.45% | <a id="2026-10-29-kl-ud-iq4xs"></a>[2026-10-29](#2026-10-29-kl-ud-iq4xs) |
| Qwen4 UD-Q4_K_XL ([#201](https://github.com/avra-m3/c0ven/pull/201)), Qwen4 BF16 checkpoint | 4,995 | 0.1059 | 89.73% | <a id="2026-12-24-kl-qwen4-llamacpp"></a>[2026-12-24](#2026-12-24-kl-qwen4-llamacpp) |
| Nano BF16 (`b053f8c1`), [Nano reference](REFERENCE_OUTPUTS.md#the-nemochonk-base), four text segments | 3,996 | 0.003723 | 97.40% | [2026-12-28](#2026-12-28-nano-fp8) |
| Same Nano build, `agent` segment | 999 | 0.215218 | 85.09% | [2026-12-28](#2026-12-28-nano-fp8) |

The [Nano check](#2026-12-28-nano-fp8) uses 335 experts per layer on the cards. Its inputs fit
in dense attention. They do not test sparse selection.

### What affects the comparison

| Check | Result | Measured |
| --- | --- | --- |
| Flash-Next IQ3_S, one token per step | Mean KL by segment: code 0.148, docs 0.096, English 0.087, four languages 0.102, agent 0.359. Standard error of the overall mean 0.0065. The engine and vLLM each give identical bytes on two passes. | [2026-10-29](#2026-10-29-kl-bf16) |
| IQ3_S, positions 499-998 of each segment | Mean KL against BF16: 0.1775 with the first 499 tokens in one chunk, 0.1755 with decode alone. Between the two paths: 0.035, top-1 agreement 93.4%. | [2026-10-29](#2026-10-29-kl-bf16) |
| llama.cpp `3cf0325` on the same file and [reference](REFERENCE_OUTPUTS.md#llamacpp-on-the-same-file), CPU, AVX2 | One token per step: mean KL 0.1602, top-1 84.78%. One batch per segment: 0.1590, 84.44%. Paired difference in mean KL, engine minus llama.cpp at one token per step: −0.0018 ± 0.0063 (95%). | <a id="2026-10-29-kl-iq3s-llamacpp"></a>[2026-10-29](#2026-10-29-kl-iq3s-llamacpp) |
| CPU levels on Flash-Next IQ3_S | `haswell` and `zen4` give identical bytes and mean KL 0.1584 in 107 and 109 s. The `x64` level with AVX2 multi-row dots gives 0.1629 in 152 s. | <a id="2026-11-01-cpu-levels-check"></a>[2026-11-01](#2026-11-01-cpu-levels-check) |
| llama.cpp `b13597` on an H100, [Qwen4](REFERENCE_OUTPUTS.md#llamacpp-on-the-qwen4-files), one token per step | UD-Q4_K_XL: mean KL 0.1079, top-1 89.17%. UD-Q6_K_XL: 0.0938, 90.41%. | [2026-12-24](#2026-12-24-kl-qwen4-llamacpp) |
| [Nano](REFERENCE_OUTPUTS.md#the-nemochonk-base) against vLLM's first pass, all 4,995 positions | Second vLLM pass on H200: mean KL 0.0372, top-1 95.80%. llama.cpp `b13597` on H100, one token per step: UD-Q8_K_XL 0.0544, 93.93%; UD-Q4_K_XL 0.0554, 93.27%. | <a id="2026-12-24-kl-nemochonk"></a>[2026-12-24](#2026-12-24-kl-nemochonk) |
| Same passes, mean KL on the four text segments vs `agent` | vLLM 0.0029 vs 0.1745; UD-Q8_K_XL 0.0070 vs 0.2440; UD-Q4_K_XL 0.0079 vs 0.2455 | [2026-12-24](#2026-12-24-kl-nemochonk) |

### Flash-Next image and video

The [projector](../spec/MODEL_VISION.md) is `mmproj-Qwen3.8-Flash-Next-BF16.gguf` at `1c04b81`.
These checks cover encoder rows, not the text generated from them.

| Check | Result | Measured |
| --- | --- | --- |
| Projector file | 907,543,008 bytes, 334 tensors, 448,931,056 parameters | <a id="2026-10-17-encoder-reference"></a>[2026-10-17](#2026-10-17-encoder-reference) |
| Image encoder on two B60s against F32, 64, 252 and 4,096 tokens | Mean cosine 0.9998-0.99995, least 0.960-0.998. In both C0ven and llama.cpp, rounding in the last attention layer moves some values by up to 9% of the image's largest value. `encoder_test` checks cosine similarity. | [2026-10-17](#2026-10-17-encoder-reference) |
| llama.cpp `3cf0325` on the CPU against F32, 252 tokens | Least cosine 0.990 without flash attention, 0.843 with it. At 4,096 tokens with flash attention, 2,076 rows fall below 0.99. | [2026-10-17](#2026-10-17-encoder-reference) |
| Video encoder on two B60s against llama.cpp without flash attention, two frame pairs | Mean cosine 0.99991-0.99992, least 0.9962-0.9983 | <a id="2026-10-17-video-pair-reference"></a>[2026-10-17](#2026-10-17-video-pair-reference) |
| llama.cpp video encoder against F64 | Least cosine 0.9991 at 64 tokens, 0.9966 at 252 and 0.34 with the frames swapped | [2026-10-17](#2026-10-17-video-pair-reference) |

## Engine design

Unless named otherwise, these tests use Flash-Next IQ3_S. Each comparison applies to the builds
on its date. For the cost of individual operations see [Level Zero](#level-zero-on-a-b60),
[kernels](#kernels-on-a-b60) and [the host](#the-host).

### Start, load, sleep and wake

| Operation | Value | Measured |
| --- | --- | --- |
| Sleep with the arena in RAM, one slot at 262,144 tokens, no image encoder | 393 ms (376-718); each card retains 0.31-0.32 GiB | <a id="2026-10-17-sleep-and-wake"></a>[2026-10-17](#2026-10-17-sleep-and-wake) |
| Wake with the same arena | 15.0 s (14.2-20.7), including 11.9-18.1 s to read 38.30 GB. Greedy tokens match those before sleep. | [2026-10-17](#2026-10-17-sleep-and-wake) |
| Full start with `O_DIRECT`, same settings | 24.5-64.7 s to `READY`, including 19.9-54.3 s to load 58.95 GB. Page cache growth at most 0.79 GiB. | [2026-10-17](#2026-10-17-sleep-and-wake) |
| Front end and engine process, one slot at 262,144 tokens, before paged KV ([ADR-0033](../adr/0033-paged-kv-kept-by-python.md)) | Front end alone 5.3-5.6 s to serve. Engine RSS 0.40-0.42 GiB at `READY`. Pinned separately: about 20.5 GiB for the arena and 4 GiB per whole-context checkpoint. | <a id="2026-10-16-engine-start-and-quit"></a>[2026-10-16](#2026-10-16-engine-start-and-quit) |
| Cold load through the mapped file, 288 experts per layer on the cards, one slot at 262,144 tokens | 64.4 s (63.2-71.5), including 39.4-46.2 s for one thread to copy the 20.49 GiB arena. The draft layer adds 42.8 s, mostly CPU quantisation. | <a id="2026-10-16-load-phases"></a>[2026-10-16](#2026-10-16-load-phases) |
| Resident arena, three slots at 262,144 tokens, 589,824-token pool | 16,642 MiB at load, 22,080 MiB after two concurrent 255,028-token prompts. Sleep retains it all. Eight threads read experts back with `O_DIRECT` at 2.9-5.2 GB/s. | <a id="2026-10-25-arena-resident-and-tail-drop"></a>[2026-10-25](#2026-10-25-arena-resident-and-tail-drop) |
| Qwen4-35B-A3B UD-Q4_K_XL working memory per card, `c5d26b7`, four slots at 262,144 tokens, 524,288-token pool | One / two B60s: no drafter 3.56 / 2.88 GiB, DFlash 3.64 / 2.93 GiB, MTP 4.62 / 3.41 GiB. Two loads per case agree to the precision shown. | <a id="2026-12-06-qwen4-fit"></a>[2026-12-06](#2026-12-06-qwen4-fit) |
| Fixed working memory per card beyond the reserve and native weights, one / two B60s | *Estimate* from the calibrated residual minus the change in weight bytes computed from GGUF shapes and the upload layout. Qwen4 UD-Q4_K_XL: 1,211,416,576 / 991,420,416 B. Flash-Next IQ3_S: 1,679,810,560 / 1,386,120,970 B. | <a id="2026-12-06-qwen-weight-fit"></a>[2026-12-06](#2026-12-06-qwen-weight-fit) |

### Prompts

| Operation | Value | Measured |
| --- | --- | --- |
| Staging every uncached expert, 64-1,024 tokens | 650-765 ms per chunk, including 166-484 ms waiting for the copies | <a id="2026-10-17-prefill-timings"></a>[2026-10-17](#2026-10-17-prefill-timings) |
| Staging every uncached expert, 4,352 tokens | 1,645-1,680 ms (2,590-2,646 tokens/s) at position 0; 2,748 ms at position 239,360 | [2026-10-17](#2026-10-17-prefill-timings) |
| Time to first token with all uncached experts staged or with decode windows | For 1 token: 465.9 vs 19.7 ms; 16 tokens: 466.4 vs 77.8 ms; 64 tokens: 483.5 vs 330.5 ms | <a id="2026-10-17-prompt-windows"></a>[2026-10-17](#2026-10-17-prompt-windows) |
| Fetching only the uncached experts the router picks, four slots, about 330 experts cached per layer ([ADR-0046](../adr/0046-a-short-chunk-fetches-the-experts-its-router-picks.md)) | First token across five prompts: 0.486 → 0.376 s. GPQA (247-351 tokens): 0.475-0.486 → 0.357-0.380 s; `edit-py` (584 tokens): 0.503 → 0.519 s. The first 64 greedy tokens match with `--deterministic`. | <a id="2026-10-21-short-chunk-fetch"></a>[2026-10-21](#2026-10-21-short-chunk-fetch) |
| Short chunks, one load | 108-127 rows take 199-218 ms and 242-346 take 272-365 ms. Staging every uncached expert takes about 0.43 s in copies alone. For 242-346, 498-577 and 971 rows the router picks 44-70, 58-82 and 84 uncached experts per layer. | [2026-10-21](#2026-10-21-short-chunk-fetch) |
| Reusing the copy list across expert swaps | Time to first token: `s512` 815 → 488 ms, `s4352` 2,418 → 1,549 ms | <a id="2026-10-17-swaps-keep-the-copies"></a>[2026-10-17](#2026-10-17-swaps-keep-the-copies) |
| Reading the next chunk's n-gram rows while the current chunk runs | First token 1.3-1.5% sooner for `long-32k` and `long-128k`; no change for one chunk | <a id="2026-10-17-ngram-ahead"></a>[2026-10-17](#2026-10-17-ngram-ahead) |
| Deferring swaps during a prompt with no writers | `long-32k` 2,088.8 → 2,132.2 tokens/s; `long-4k` unchanged | <a id="2026-10-16-swaps-and-prompts"></a>[2026-10-16](#2026-10-16-swaps-and-prompts) |
| Nano indexed BF16 on one B60 capped at 23 GiB, 115 cached experts per layer, 30 GiB huge-page arena, 12 workers. All prompt misses staged (A, deterministic) or [rare experts on CPU](../adr/0134-shared-card-groups.md) (B). Three fresh-load ABBA rounds without competing builds. Fixed work, full VRAM KV, one slot, context 512, chunk 256, no draft. Admit 64 then 212 tokens: ID 1 then `111+(271*i)%3053` from `i=0`. End at the first greedy token. Sum `NANO_TIMES` expert copy bytes over layers | Same IDs (1,792 and 1,116), no swaps applied. 64 tokens in eight windows: A/B 22,684,434,432 and 4,759,486,464 bytes. Median first-token ms (range): 1,596.49 (1,562.19–1,695.89) and 1,129.78 (1,115.55–1,712.16). One 212-token chunk: 13,238,992,896 and 6,200,033,280 bytes; 959.24 (930.87–998.74) and 731.49 (706.63–807.87) ms | <a id="2026-12-28-nano-rare"></a>[2026-12-28](#2026-12-28-nano-rare) |
| Nano indexed BF16, [Pixtral](../adr/0135-streamed-pixtral.md) on CPU (A) or streamed to one B60 (B). Three fresh-load ABBA rounds. Card cap 23 GiB, 30 GiB huge-page arena, 12 workers, one slot, full VRAM KV, context 1,280, chunk 1,152, no draft, deterministic fixed work. A square PNG of side `s` with RGB `255*x//s`, `255*y//s`, `255*((x//(s//8)+y//(s//8))%2)`. Use `frontend.images.prepare` and Nano's template without thinking: image then “Describe the pattern in this image briefly.” Warm up at 256, then measure 256 and 1,024 (134 and 1,080 tokens). Time from admission to the first token | Median ms (range) A/B: 256: 2,615.40 (2,601.68–2,649.26) and 872.86 (835.97–2,703.18). 1,024: 181,291.68 (180,407.31–182,300.42) and 5,113.39 (5,080.23–5,204.38). All ten greedy IDs match per image. Request wall time, s: 3.006 (2.985–3.050) and 1.265 (1.224–3.085); 181.659 (180.775–182.669) and 5.483 (5.450–5.581) | <a id="2026-12-28-nano-pixtral"></a>[2026-12-28](#2026-12-28-nano-pixtral) |
| Same runs, memory at open and during each image | Both: 3,575 planned experts, 22,664,918,608 device bytes at open. A leaves 1,930,480,048 bytes above reserve. B uses 246,177,792 then 505,430,016 temporary bytes, leaving 1,684,302,256 then 1,425,050,032. Both hold 3,339,231,232 host weight bytes. Peak process RSS after each size, median KiB (range): A 3,657,876 (3,657,572–3,658,576) then 4,053,364 (4,050,192–4,054,160); B 466,058 (465,444–467,772) for both. RSS omits B's driver-host weights. Its pinned image buffers add 819,456 then 8,388,864 bytes | [2026-12-28](#2026-12-28-nano-pixtral) |
| Cosine between corresponding BF16 Pixtral rows on CPU and B60. Same checkerboards; also the square left crop of `reference/vision/img192.u8` resized to 224 and 336 pixels, and patch bytes from Python `Random(325+g).randbytes(g*g*588)` for grid sides `g` = 8, 14, 22 | Checkerboards, mean/minimum: 0.999003/0.936632 and 0.997847/0.753897. Photo: 0.999826/0.994748 and 0.999919/0.996721. Random: 0.999978/0.999939, 0.999670/0.996894 and 0.999605/0.959217 | [2026-12-28](#2026-12-28-nano-pixtral) |

#### Prompts beside writers

| Workload | Value | Measured |
| --- | --- | --- |
| Reading a 228-568-token prompt whole beside three writers ([ADR-0044](../adr/0044-a-short-prompt-is-read-whole.md)) | First token 3.661 (3.053-9.686) → 1.126 (1.077-1.181) s. Writers lose 178 → 65 streamed pieces while the prompt waits. No measurable change alone or with four prompts together. Raising only the budget to 1,200 ms gives 1.46-2.63 s. | <a id="2026-10-20-short-prompt-whole"></a>[2026-10-20](#2026-10-20-short-prompt-whole) |
| Long prompts beside one or three writers | Longest gap between tokens: 0.70-1.01 s before the change, 0.70-0.77 s with a 1,024-row cap, 1.67-1.73 s without a cap | [2026-10-20](#2026-10-20-short-prompt-whole) |
| Prompt pieces of 256-3,072 rows beside one, two or four writers | Up to 1,024 rows per chunk: about 247 ms + 0.31 ms per row. Above that: 316 ms + 0.35 ms per row. Each 100k positions adds 0.19 and 0.07 ms per row respectively. A writer's longest gap is the longest chunk plus 0-85 ms. | <a id="2026-11-01-whole-rows-and-stretch"></a>[2026-11-01](#2026-11-01-whole-rows-and-stretch) |
| Short pieces near the 1,024-row limit, positions 0-16k | 1,000 prompt rows: 550 ms per chunk, 1,036-1,106 tokens/s total. With 1,024 prompt rows plus writers: 667-669 ms, 929-986 tokens/s. In a mixed load at a 1,021-row limit, raising the budget multiplier from 1.6 to 1.7 gives 784.8 vs 778.1 tokens/s. | [2026-11-01](#2026-11-01-whole-rows-and-stretch) |
| Two writers and eight prompts of 651-65,729 tokens. Allow 1.6 times the budget and cap the combined pieces at 1,021 rows. | Total 794.7 → 908.8 tokens/s, writers 44.1 (42.8-44.4) → 43.8 (42.9-44.3) tokens/s. Longest gap 836 (770-949) → 726 (711-865) ms; 99th percentile 532 → 650 ms. | <a id="2026-11-01-full-prompt-pieces"></a>[2026-11-01](#2026-11-01-full-prompt-pieces) |
| Fixed 1.6 multiplier vs pricing one decode token at 30 prompt rows, two writers and eight prompts | Both choose the same pieces. Total 910.3 (905.9-912.0) vs 910.7 (909.6-911.9) tokens/s. Longest gap 734 ms in both. | <a id="2026-11-01-piece-rule-with-a-slow-split"></a>[2026-11-01](#2026-11-01-piece-rule-with-a-slow-split) |
| One to three writers in a prompt chunk, with short runs reading the 8-bit cache ([ADR-0053](../adr/0053-writers-rows-ride-in-a-prompt-chunk.md)) | Added time 7.0-76.3 → 5.6-9.8 ms, against 20.4-58.4 ms for a separate step. Three writers at position 16,400 add 76.3 → 7.4 ms. Writers gain 1-2 tokens per prompt with overlapping ranges. A lone 3,259-row chunk takes 1,344.8 → 1,347.7 ms. | <a id="2026-10-28-writers-rows-in-a-prompt-chunk"></a>[2026-10-28](#2026-10-28-writers-rows-in-a-prompt-chunk) |

### Decode

| Operation | Value | Measured |
| --- | --- | --- |
| Stand-in kernels for a tensor split, one sequence, CPU computes misses ([ADR-0023](../adr/0023-two-cards-tensor-split.md)) | Hit rates 0.931 and 0.973: two cards 10.99-11.28 and 9.76-9.86 ms per token; one card 15.56-15.60 and 14.92-14.97 ms | <a id="2026-10-13-design-inputs"></a>[2026-10-13](#2026-10-13-design-inputs) |
| Peer copies for exchanges of two rows or more | `long-4k` 72.19 → 72.88 tokens/s, `long-256k` 69.55 → 70.98 tokens/s | <a id="2026-10-16-peer-exchange-decode"></a>[2026-10-16](#2026-10-16-peer-exchange-decode) |
| Paged KV, `doc-32k`, one sequence at 64K | 18.48 → 18.62 ms per step, ranges overlap. With drafting, 75.24 → 76.10 tokens/s. Both read 2,243.5 prompt tokens/s and give the same tokens. | <a id="2026-10-17-paged-kv"></a>[2026-10-17](#2026-10-17-paged-kv) |
| Reading each step's n-gram rows together and dequantising on the calling thread | Waking 127 readers for empty work takes 116-132 µs. Layer 0 wait per plan: `long-4k` 0.91 → 0.19 ms, `long-256k` 2.18 → 0.25 ms. | <a id="2026-10-16-host-glue"></a>[2026-10-16](#2026-10-16-host-glue) |
| Four slots at 262,144 tokens, 524,288-token pool, 330 experts cached per layer, every fourth step traced | One writer: 11.53 ms per token, including 0.28 ms of host work. Four writers: 7.49 ms per token, including 0.12 ms of host work. | <a id="2026-10-25-decode-trace-today"></a>[2026-10-25](#2026-10-25-decode-trace-today) |

#### Expert cache and swaps

| Operation | Value | Measured |
| --- | --- | --- |
| More experts on the cards at 262,144 tokens | Without MTP, 288 → 324 per layer and 20.49 → 17.20 GiB of arena; with MTP, 267 → 303 per layer. On `long-4k`, decode 52.55 → 54.76 tokens/s, prompt 2,474.6 → 2,555.4 tokens/s. | <a id="2026-10-16-more-experts-cached"></a>[2026-10-16](#2026-10-16-more-experts-cached) |
| KV streaming with 32,768 cells per attention layer on the cards, one slot at 262,144 tokens | With the draft layer loaded, 307 → 339 experts fit per layer. Without drafting, deterministic decode gains 1.5-3.9%. With drafting, decode falls from 77.32 to 73.97 tokens/s. | <a id="2026-10-17-kv-streaming"></a>[2026-10-17](#2026-10-17-kv-streaming) |
| Lending free KV pages to the cache, four slots at 262,144 tokens, 524,288-token pool ([ADR-0045](../adr/0045-the-kv-pool-and-the-expert-cache-share-each-cards-memory.md)) | Experts per layer 248 → 331 at load, 321 with four 17,580-token prompts. Decode: `gpqa-1` 73.2 → 84.9 tokens/s, `gpqa-4` 83.4 → 93.1, four together 119.8 → 150.8. Output tokens differ. | <a id="2026-10-20-kv-pool-and-expert-cache-share"></a>[2026-10-20](#2026-10-20-kv-pool-and-expert-cache-share) |
| Prompt reading with the same KV loan | First token at 247-351 tokens: 0.681 → 0.484 s. At 3,395-7,570 tokens: 1,502 → 1,670 tokens/s. At 179,969 tokens: 1,660 → 1,713 tokens/s (one run each). | [2026-10-20](#2026-10-20-kv-pool-and-expert-cache-share) |
| Changing the KV split on the engine thread | 14.3-31.7 ms per change, five per run. Returning pages after four requests takes 34.8 ms in one load. | [2026-10-20](#2026-10-20-kv-pool-and-expert-cache-share) |
| Moving the blocks on a separate thread, four slots at 262,144 tokens, 524,288-token pool, seven loads per build | Engine blocked for 1.0-3.6 ms per change instead of 14.5-37.8 ms. Prompt and decode rates stay within the spread of the loads. | <a id="2026-10-25-kv-moves-beside-the-steps"></a>[2026-10-25](#2026-10-25-kv-moves-beside-the-steps) |
| Copying outgoing experts and preparing swaps alongside decode, one GPQA request at a time | Engine blocked per round: 27.5 → 2.87 ms with 248 experts per layer, 15.9 → 2.40 ms with 307. Same swaps and tokens. | <a id="2026-10-20-swap-round-behind-the-steps"></a>[2026-10-20](#2026-10-20-swap-round-behind-the-steps) |
| Swap rounds on the engine thread, one writer, eleven prompts, six alternating runs per build | Swapping every eighth plan instead of every sixteenth raises decode by 2.25%. Every fourth plan lowers it by 22.6%: swap rounds block the thread for 36 of 138 s. | <a id="2026-10-20-swap-cadence-and-fill"></a>[2026-10-20](#2026-10-20-swap-cadence-and-fill) |
| Swapping every fourth plan instead of every eighth, host work alongside decode, one writer, eleven prompts, four alternating runs per build | Misses per row 28.0 → 20.0, round time 26.80 → 25.76 ms. Overall 101.18 → 103.99 tokens/s, mean per-prompt rate −2.7%. Most outputs differ. | <a id="2026-10-28-swaps-every-4th-plan"></a>[2026-10-28](#2026-10-28-swaps-every-4th-plan) |

#### Drafting

| Operation | Value | Measured |
| --- | --- | --- |
| MTP verification without swaps, 267 experts cached per layer, `long-4k` | A plain step takes 18.8 ms with 68 CPU experts. Each extra row costs about 5 ms and 70 more CPU experts. | <a id="2026-10-16-draft-rounds"></a>[2026-10-16](#2026-10-16-draft-rounds) |
| Without and with MTP and adaptive swaps, one slot at 262,144 tokens, six runs per configuration in rotation | Decode: `long-4k` 54.76 vs 65.31 tokens/s, `long-32k` 50.31 vs 66.99 tokens/s. Prompt rates fall 2.1% and 1.6%. Swaps can change the output tokens. | <a id="2026-10-16-drafting-and-swaps"></a>[2026-10-16](#2026-10-16-drafting-and-swaps) |
| Three vs four MTP drafts per round, eight prompts, three processes per setting ([ADR-0041](../adr/0041-drafts-from-the-slots-own-tokens.md)) | The fourth draft is accepted 51-56% of the times it is reached. Greedy decode: 78.45 vs 77.69 tokens/s. Sampled: 80.46 vs 78.70 tokens/s. | <a id="2026-10-19-draft-experts-q8-and-four-drafts"></a>[2026-10-19](#2026-10-19-draft-experts-q8-and-four-drafts) |
| Draft layer on `mv_xmx_bf16` and `hc_up_mix_xmx`, plan on the card | Each pass saves 0.15-0.45 ms. Rounding changes. Decode: `long-32k` 73.54 → 76.67 tokens/s, `long-4k` 70.69 → 69.92. | <a id="2026-10-16-draft-layer-xmx"></a>[2026-10-16](#2026-10-16-draft-layer-xmx) |
| Lookup drafts, one slot, one greedy run | Windows of 1, 4 and 8 rows take 16.02, 25.75 and 64.03 ms. Always taking the longer match slows `doc-4k-summary` by 15.5%. | <a id="2026-10-19-lookup-drafts"></a>[2026-10-19](#2026-10-19-lookup-drafts) |
| Choosing between lookup and MTP by window time, eleven prompts, five runs against six in alternating order | Decode +3.24% overall (each run +2.3% to +3.5%, baseline −0.9% to +0.2%). `edit-py` +21.0%, `doc-32k` +9.5%, `edit-cpp` +6.1%, `doc-4k-qa` +4.0%; others −2.4% to +0.7%. Every lookup round takes three drafts. | <a id="2026-10-20-lookup-drafts-against-main"></a>[2026-10-20](#2026-10-20-lookup-drafts-against-main) |
| Greedy draft acceptance by position on the engine's text, scored offline in BF16 | DFlash 2: 0.889, 0.812, 0.732, 0.670, 0.613, 0.566, 0.525. MTP: 0.872, 0.802, 0.748. | <a id="2026-10-26-dflash2-acceptance"></a>[2026-10-26](#2026-10-26-dflash2-acceptance) |
| MTP vs DFlash 2, one slot at 262,144 tokens, 300 experts cached per layer, six prompts | 103.5 (97.9-104.5) → 107.2 (104.7-109.9) tokens/s. Same tokens. Per window: 2.52 → 3.00 tokens, 24.3 → 27.9 ms; acceptance 0.832 → 0.778. `edit-py` 137.1 → 186.7 tokens/s, GPQA 103.2 → 106.3, `agent-turn1` unchanged. | <a id="2026-10-26-dflash2-on-the-cards"></a>[2026-10-26](#2026-10-26-dflash2-on-the-cards) |
| Verification and DFlash 2 pass, one slot | Four-row window with MTP 23.6 ms; eight rows with DFlash 2 35.8 ms. DFlash pass 4.0 ms per window while serving. In isolation the head takes 1.09 ms and BF16 products about 1.39 ms. | [2026-10-26](#2026-10-26-dflash2-on-the-cards) |
| Qwen4-35B-A3B UD-Q4_K_XL, DFlash 2 with the final chunk's tail vs the [prompt window](../adr/0102-qwen4-dflash-prompt-window.md), four slots, 524,288-token pool | Drafts accepted/verified on fixed outputs: 255,134 input tokens and 256 out, 121/226 vs 138/204; 191 in and 1,396 out, 1,077/1,425 vs 1,091/1,375. | <a id="2026-12-17-qwen4-dflash-prompt-window"></a>[2026-12-17](#2026-12-17-qwen4-dflash-prompt-window) |
| Flash-Next IQ3_S, DFlash 2, one B60. Last eight prompt rows (A, `283d108a`) or [prompt window](../adr/0131-dflash-window.md) (B). Three ABBA rounds, fresh loads, one slot, 4,352 context and chunk, 156 experts per layer, 12 CPU workers. Full device KV, deterministic fixed work. Warm-up `chat-capital`, then `code-cbug` (138 tokens) and `doc-4k-qa` (4,159), 64 greedy tokens each | All output IDs match. Short A/B: accepted/verified 30/52 and 38/50; accepted per DFlash window 2.00 and 3.17. Median ms (range): per window 55.57 (54.45–58.52) and 60.99 (59.70–64.21); first token 758.96 (756.53–791.58) and 757.54 (756.14–758.27); request 1,960 (1,926–2,034) and 1,885 (1,856–1,927). Long A/B: 39/78 and 41/70; 2.44 and 2.93 per window. Per window 68.07 (66.52–69.55) and 71.03 (69.25–73.65); first token 2,106.98 (2,105.63–2,108.35) and 2,090.81 (2,088.60–2,094.66); request 3,532 (3,499–3,557) and 3,362 (3,346–3,401) | <a id="2026-12-28-flash-prompt-window"></a>[2026-12-28](#2026-12-28-flash-prompt-window) |
| DFlash 2, five vs seven predictions requested from the same context (`ac06ecba`, one B60, one slot, 2,048 context, 512 prompt chunk, no swaps). Compare both widths at each of 80 positions per passage on the target's own output. Per model: nine greedy passages, six sampled and six changing templates (three of each sampler). Sampling: temperature 0.85, top-k 20, top-p 0.95, seed 41378. | First picks that differ before the probability stop: Qwen4-35B-A3B UD-Q6_K_XL (causal) 0/1,680; Flash-Next IQ3_S (noncausal) 128/1,680. After the 0.5 stop, the proposals differ when the longer one is capped at five at 0 and 209 positions respectively. | <a id="2027-01-01-dflash-request-prefix"></a>[2027-01-01](#2027-01-01-dflash-request-prefix) |

#### Several writers

| Operation | Value | Measured |
| --- | --- | --- |
| Up to two MTP drafts per writer in one window, no prompt in progress | Four 1,536-token answers 146.0 → 170.0 tokens/s while all write; two writers (`duo`) 91.8 → 116.9; one 81.6 → 81.5 | <a id="2026-10-19-draft-rounds-several-writers"></a>[2026-10-19](#2026-10-19-draft-rounds-several-writers) |
| No swaps, 317 experts cached per layer | One, two and four requests take 15.50, 19.25 and 25.46 ms per step. | <a id="2026-10-19-four-rows-a-step"></a>[2026-10-19](#2026-10-19-four-rows-a-step) |
| Exact widths instead of padding to four and eight rows, distinct slots, 4,096-token context | Three rows 22.93 → 21.93 ms, six rows 36.76 → 34.54 ms. Same tokens. | <a id="2026-10-28-step-widths-3-and-6"></a>[2026-10-28](#2026-10-28-step-widths-3-and-6) |
| Computing only the live rows of a step, three slots, 16 tokens per slot, 30 steps per shape | Eight rows 33.3 → 33.7 ms; nine rows 40.9 → 36.6 ms. Same candidates. | <a id="2026-11-11-products-read-the-steps-rows"></a>[2026-11-11](#2026-11-11-products-read-the-steps-rows) |
| Four slots at 262,144 tokens, 524,288-token pool. Steps up to 8 rows, 16 rows and 16 rows with shared scratch space ([ADR-0078](../adr/0078-a-decode-step-holds-16-rows.md)). | Spare blocks: 16, 12 and 17. Experts cached per layer after refill: 364.0, 363.8 and 364.0. | [2026-11-11](#2026-11-11-products-read-the-steps-rows) |
| Window time by width and number of CPU experts | 3, 8 and 16 rows: about 22.2, 32.2 and 48.1 ms plus 0.026 ms per CPU expert. About 8 misses per row with four essays, 100 with an essay and code. Draft pass: 4.8-5.1 ms at 4-8 rows, 7.0-7.4 ms above 8. | <a id="2026-11-11-step-rows-16-one-draft-count"></a>[2026-11-11](#2026-11-11-step-rows-16-one-draft-count) |
| Three writers on prose, first three draft positions | Share of requested drafts made at each position: 0.81, 0.73, 0.53. Share accepted when checked: 0.83, 0.74, 0.65. Rounds short of requested drafts affect 33-46% of slots on prose, 8-15% on copies and edits. | [2026-11-11](#2026-11-11-step-rows-16-one-draft-count) |
| 8-row steps vs up to 16 rows with spare drafts in turn, four slots, 300 tokens per request, eight ABBA rounds | Total rate: four editing code +11.2% (slowest 34.8 → 39.7 tokens/s), three copying +5.8%; one, two and four writers −2.4% to +0.2%, within the spread. Slowest/fastest rate for three copying 0.890 → 0.991, sampled prose 0.904 → 0.955. | <a id="2026-11-12-spare-drafts-take-turns"></a>[2026-11-12](#2026-11-12-spare-drafts-take-turns) |
| Same comparison on one card, three ABBA rounds | Four editing code +9.8% in total. Slowest writer: 15.1 → 16.9 tokens/s. | [2026-11-12](#2026-11-12-spare-drafts-take-turns) |
| 8-row steps vs giving spare drafts first to slower writers ([ADR-0079](../adr/0079-several-slots-take-more-rows-only-when-the-slowest-writes-no-slower.md)), three requests 20 ms apart in three orders, three ABBA rounds | Total rate: prose +0.6%, sampled +1.8%, copies +2.4%, mixed +0.7%, sampled mixed +0.2%. Slowest mixed writer 35.3 → 35.9 tokens/s (35.2 → 34.6 with turns), sampled 42.3 → 40.6 with shorter answers, level at equal length. Hung loads excluded: two of eight and one of six. | <a id="2026-11-12-spare-drafts-to-the-slowest"></a>[2026-11-12](#2026-11-12-spare-drafts-to-the-slowest) |
| Slower writers first, one card, three simultaneous requests, three ABBA rounds | While all write, copying +16.7% (slowest 15.9 → 20.3 tokens/s), mixed +1.2% (15.6 → 16.2), sampled mixed −0.3% (19.1 → 19.4). Prose +3.7%, sampled +1.6%, both within the spread. Whole answers: copying +15.8%, mixed −0.1%, sampled mixed −1.4%. | [2026-11-12](#2026-11-12-spare-drafts-to-the-slowest) |
| Slower writers first, two cards, three simultaneous requests, three ABBA rounds for prose and copies, five for mixed text | While all write: prose +0.4%, sampled +3.0%, copying +4.8% (slowest 49.5 → 65.4 tokens/s). Mixed text −0.9% ± 2.7, sampled +2.6% ± 2.0 (mean ± standard error); slowest +0.9 and +0.6 tokens/s. | [2026-11-12](#2026-11-12-spare-drafts-to-the-slowest) |
| Giving the second spare draft to the writer who gains most, three mixed requests, two ABBA rounds | Total +2.9%, slowest +0.7 tokens/s. Sampled: total +6.4%, slowest −2.7 tokens/s in every order. | [2026-11-12](#2026-11-12-spare-drafts-to-the-slowest) |
| Extrapolating window times from the two widest measured steps, three writers copying text | Two slow rounds put 16 rows at 162 ms. In 104 of 111 rounds the step stays at 8 rows or fewer: 124.0 tokens/s (slowest 41.1) vs 131.5-134.7 (42.7-44.8) in loads that time 16 rows. With the gentler slope and periodic checks, 50 of 86 and 39 of 77 rounds exceed 8 rows. | <a id="2026-11-12-wide-widths-timed-again"></a>[2026-11-12](#2026-11-12-wide-widths-timed-again) |
| Predicting the time for 16 rows in two of those loads | Measured 111.0 and 126.2 ms. Using 3 and 12 rows predicts 110.0 and 124.5 ms; using 11 and 12 predicts 114.2 and 140.3 ms. | [2026-11-12](#2026-11-12-wide-widths-timed-again) |
| Subtracting the standard error of the fitted CPU miss cost, replay of 2,150 rounds and steps from eight loads | Peak cost per miss 3.50 → 0.14 ms, peak time predicted for eight rows 2,381 → 94 ms. Final costs differ by 0.002-0.006 ms per miss and 0-2.3 ms for eight rows. | <a id="2026-11-13-miss-cost-standard-error"></a>[2026-11-13](#2026-11-13-miss-cost-standard-error) |

### Engine counters

| Operation | Value | Measured |
| --- | --- | --- |
| Overhead of `engine_stats`, four slots at 262,144 tokens, three ABBA rounds | Prompt rates within 0.3%. Decode 0.995-1.043 times baseline on seven of eight prompts; `long-gen` 0.905 in the series, 1.10 alone. Four writers together 93.9 → 93.3 tokens/s. | <a id="2026-10-25-counters-abba"></a>[2026-10-25](#2026-10-25-counters-abba) |
| Four slots, 524,288-token pool, two cards | 331 experts per layer at load, 328 at the end (floor 246); 66 CPU misses per row. Engine thread 99.3% busy. Plain steps 67 tokens/s of card time, draft rounds 112-126. | [2026-10-25](#2026-10-25-counters-abba) |
| Same settings, one card, two runs | 104 experts per layer at load, 101 at the end; 243 CPU misses per row | [2026-10-25](#2026-10-25-counters-abba) |
| C0ven 0.24.1 with DFlash 2 and three slots, ten `/metrics` samples over 721 s; card power over 200 s | Cards average 126 and 117 W against a 220 W cap. Engine thread 99.7% busy, 8.4% of busy time unaccounted for. CPU wait *estimate*: 10.6 ms per 36.7 ms round from a fit to row count and layers with misses. 1.35 drafts per slot-run, acceptance 0.84. | <a id="2026-11-10-serving-feed"></a>[2026-11-10](#2026-11-10-serving-feed) |

### Routing and requests

| Workload | Result | Measured |
| --- | --- | --- |
| Single-sequence replay, 24 layers per card, cache budget of 17,581 experts | The cards serve 89.6% from a static cache and 95.9% with swaps. At three tokens, 26.9% and 46.1% of layers have no miss. | <a id="2026-10-12-expert-hit-rates"></a>[2026-10-12](#2026-10-12-expert-hit-rates) |
| Prefetching likely misses ([ADR-0011](../adr/0011-cpu-gpu-signalling.md)) | Ten guesses cover 54% of misses. The copies slow card kernels by 5-12%. Decode takes 21.83 → 23.88 ms per token. | <a id="2026-10-14-expert-prefetch"></a>[2026-10-14](#2026-10-14-expert-prefetch) |
| Four requests sent within 0.1 ms to an idle engine | With no wait, 10 of 51 runs start planning before all four arrive. Late requests wait 0.55-1.78 s longer for a first token. With a wait of up to 2 ms, all four arrive in time in 24 of 24 runs. | <a id="2026-10-17-requests-sent-together"></a>[2026-10-17](#2026-10-17-requests-sent-together) |
| [Spreading checkpoints](../adr/0051-checkpoints-stay-spread-back-from-each-conversations-end.md) vs least recent use, 37,881 requests from 1,022 sessions | With eight checkpoints, 100.0 M vs 248.4 M prompt tokens read again. Requests that cannot resume at the start of their last turn: 216 vs 4,273. Least recent use with 16 and 64 checkpoints reads 180.8 M and 103.0 M tokens again. | <a id="2026-10-28-checkpoints-spread"></a>[2026-10-28](#2026-10-28-checkpoints-spread) |
| Same rules, 200 turns of 1,000 tokens, rewrite 42,000 tokens back | 47,000 vs 200,000 tokens read again. At 6,000 tokens back the cost reverses: 11,000 vs 6,000. | [2026-10-28](#2026-10-28-checkpoints-spread) |
| [Evict only checkpoints that free pages](../adr/0076-an-admission-evicts-only-checkpoints-that-free-pages.md), replay of 695 requests, three slots, 32 checkpoints | A new 228,249-token prompt evicts 19 checkpoints instead of 24. A 99,104-token conversation resumes at 99,099 instead of reading all 104,154 tokens again. Session total: 1,442,259 instead of 1,526,665 prompt tokens read. | <a id="2026-11-10-admission-evictions"></a>[2026-11-10](#2026-11-10-admission-evictions) |

### One B60

| Condition | Result | Measured |
| --- | --- | --- |
| IQ3_S on `456823a`, one slot at 262,144 tokens, image encoder and MTP, six fresh servers | 78 experts per layer on the card, 39.7 GiB arena, peak anonymous memory 42.5-43.3 GiB | <a id="2026-10-19-one-card"></a>[2026-10-19](#2026-10-19-one-card) |
| Arena leaves 5 GiB of free 2 MiB blocks on the host, one slot at 262,144 tokens | Page migrations per run 186,713-1,104,354 → 0. Compaction stalls 98-1,045 → 0. First token on `doc-32k`: 22.89 (21.66-27.80) → 21.60 (21.58-21.65) s. | <a id="2026-11-04-arena-keeps-free-huge-blocks"></a>[2026-11-04](#2026-11-04-arena-keeps-free-huge-blocks) |
| [Mapped staging buffer](../adr/0065-a-short-chunk-writes-through-a-mapping.md), 137 experts per layer on the card | First token: `long-gen` 0.76 (0.76-0.78) → 0.64 (0.64-0.65) s; `gpqa-1` 1.26 (1.24-1.32) → 1.04 (1.03-1.06) s. Decode unchanged. See [copy costs](#copies-from-the-host). | <a id="2026-11-05-staging-through-a-mapping"></a>[2026-11-05](#2026-11-05-staging-through-a-mapping) |
| [CPU handles uncached experts picked by up to three rows](../adr/0072-on-one-card-the-cpu-computes-a-short-chunks-rarest-experts.md), same setup | First token against mapped copies alone: `long-gen` 0.65 (0.64-0.65) → 0.48 (0.47-0.49) s; `gpqa-1` 1.04 (1.04-1.05) → 0.81 (0.78-0.83) s. Rounding changes the drafts. Mean KL 0.1799 → 0.1798 (difference −0.0070 to +0.0068 at 95%), top-1 84.12% → 83.68% at 500 prompt tokens. | <a id="2026-11-05-rare-experts-on-the-cpu"></a>[2026-11-05](#2026-11-05-rare-experts-on-the-cpu) |
| Uncached experts per layer in a 212-row chunk with 137 experts cached | Of 178 uncached experts, 46 serve one row, 27 serve two and 31 serve three or four. | [2026-11-05](#2026-11-05-rare-experts-on-the-cpu) |
| CPU limit of two, four or six rows, two runs per limit | First token on `long-gen`: 0.50-0.51, 0.54-0.58 and 0.60-0.64 s. On `gpqa-1`: 0.85-0.86, 0.80-0.81 and 0.88-0.90 s. | [2026-11-05](#2026-11-05-rare-experts-on-the-cpu) |

### Results cited by ADR-0056

[ADR-0056](../adr/0056-the-aim-is-the-fastest-performance-on-battlemage.md) cites these earlier
tests of `doc-4k-qa` on two B60s. Each uses one slot at 262,144 tokens, greedy decoding and
six fresh servers. The [archived comparison][comparison] gives the other server's settings and results.

[comparison]: https://github.com/avra-m3/c0ven/blob/e2074c773ba2ea74c658b98f2ce5616279c456ba/docs/measurements/MEASUREMENTS.md#against-llamacpp

| Build | Prompt (tokens/s) | Decode (tokens/s) | Measured |
| --- | ---: | ---: | --- |
| C0ven 0.5.0, DFlash 2 | 2,072.3 (2,022.5-2,078.0) | 102.24 (89.64-103.03) | <a id="2026-10-27-readme-benchmarks"></a>[2026-10-27](#2026-10-27-readme-benchmarks) |
| C0ven `fa77070`, MTP | 2,018.6 (2,011.5-2,021.9) | 85.62 (68.15-86.36) | <a id="2026-10-18-against-llama-cpp"></a>[2026-10-18](#2026-10-18-against-llama-cpp) |

## Level Zero on a B60

[LEVEL_ZERO.md](LEVEL_ZERO.md) lists the calls and driver capabilities. These results are for the B60s on
[the test machine](#the-test-machine).

### Where data moves

| Path | Rate | Measured |
| --- | --- | --- |
| Kernel reads from VRAM | 455 GB/s per card, 909.5 GB/s together | <a id="2026-10-11-device-memory"></a>[2026-10-11](#2026-10-11-device-memory) |
| Kernel reads from one `zeMemAllocHost` allocation in a shared context | 28.3 GB/s per card, about 45 GB/s together | <a id="2026-10-12-host-memory"></a>[2026-10-12](#2026-10-12-host-memory) |
| Copy engine reads from anonymous memory | 28.4 GB/s on either card, the same as from `zeMemAllocHost` | <a id="2026-10-17-anon-arena-under-reclaim"></a>[2026-10-17](#2026-10-17-anon-arena-under-reclaim) |
| Kernel writes to the other card's VRAM | 22.2-22.5 GB/s with stores of at least 64 bytes, 1.9 GB/s with one fp16 per work-item | <a id="2026-10-15-prompt-exchange-stores"></a>[2026-10-15](#2026-10-15-prompt-exchange-stores) |

### Memory

| Operation | Value | Measured |
| --- | --- | --- |
| Largest single `zeMemAllocDevice` allocation | 24,385,683,456 bytes (22.71 GiB); 23.00 GiB with relaxed limits | [2026-10-11](#2026-10-11-device-memory) |
| VRAM used by several allocations | 25.31 GB per card. Further allocations spill into system RAM. Sysman reports the free VRAM. | [2026-10-11](#2026-10-11-device-memory) |
| `zeMemAllocHost` | Exempt from the memory lock limit. The host begins to swap at 26-32 GiB in this test. Importing a 1 GiB anonymous mapping works on the first card but resets the second. | [2026-10-12](#2026-10-12-host-memory) |
| Free and remap 20 GiB of device memory at the same addresses | 3.0-3.6 ms to free, 159-160 ms to remap. Replaying a list recorded before the free crashes the driver above 16 GiB per card. | <a id="2026-10-16-vram-give-back"></a>[2026-10-16](#2026-10-16-vram-give-back) |
| Idle process with the runtime and all kernels loaded | 200 MiB of VRAM per card, 127-129 MiB of host RSS | [2026-10-16](#2026-10-16-vram-give-back) |
| Remap a 2 MB block between the KV pool and expert cache | 60-116 µs (create 32 µs, map 14 µs, unmap 63 µs, destroy 3.6 µs). Recorded lists read the new mapping. Copies reach 197.2-197.4 GB/s through the mapping and 198.0-198.1 GB/s through plain allocations. | [2026-10-20](#2026-10-20-kv-pool-and-expert-cache-share) |
| Move 2 MB blocks on a separate thread while the card works | 55-84 µs per move. Kernels on the affected range keep 98.8-99.0% of their rate and copies 97.5-98.4%. No faults or wrong reads. | <a id="2026-10-24-block-moves-beside-running-work"></a>[2026-10-24](#2026-10-24-block-moves-beside-running-work) |

### Copies from the host

| Operation | Value | Measured |
| --- | --- | --- |
| Copy 330 KB from anonymous memory instead of `zeMemAllocHost` | About 1.3 µs extra per copy. On a 64-token prompt, 17,712 copies per card cost an extra 17-21 ms. Grouping them into about 150 region copies removes the difference. | <a id="2026-10-17-anon-arena-default"></a>[2026-10-17](#2026-10-17-anon-arena-default) |
| Region copy (`zeCommandListAppendMemoryCopyRegion`) | Half the rate of a plain copy | <a id="2026-10-17-staging-half-downs"></a>[2026-10-17](#2026-10-17-staging-half-downs) |
| Record a regular copy list with sources in anonymous memory | The runtime uses a user pointer, not shared system USM. It binds each source on recording (21-46 µs per copy) and unbinds it on release (50-89 µs). | [2026-10-17](#2026-10-17-swaps-keep-the-copies) |
| Copy an expert (1.06 MB) on an immediate list | The CPU can copy while the queue waits on an event. It takes 47.8-56.5 µs with one card active, 49.6-79.0 µs with both. The first copy into a page takes 155-233 µs. The copy engine takes 48.8-48.9 µs with both cards active. | [2026-10-21](#2026-10-21-short-chunk-fetch) |
| Stage experts on one card with 137 experts cached per layer | Copies take 700 of 806 ms at 79 rows, 1,186 of 1,281 ms at 212 rows and 1,456 of 1,559 ms at 550 rows. | [2026-11-05](#2026-11-05-staging-through-a-mapping) |
| Copy a 2.05 MB expert through a DMA-BUF mapping on one card | `memcpy` takes 94 µs (22.4 GB/s), an immediate list 123 µs (16.7 GB/s). The runtime returns the same descriptor on each export and closes it in `zeMemFree`. After eviction to host memory the next two writes fault on every page, costing about 0.75 s once. The bytes stay intact. | [2026-11-05](#2026-11-05-staging-through-a-mapping) |
| Host migrates a 4 KiB page under a copy binding | With VM page faults enabled, the copy engine resets after 1,941 migrations in a 512 MiB loop. With [faults disabled](../adr/0037-the-cards-vms-without-page-faults.md), no reset in 23,518-45,670 migrations. The slowest copy takes 0.076-0.127 s instead of about 0.02 s. | <a id="2026-10-19-vm-fault-mode"></a>[2026-10-19](#2026-10-19-vm-fault-mode) |
| Disable page faults, two cards, IQ3_S, `doc-4k-qa` | Prompt 2,005.8 → 2,013.6 tokens/s, first token 2.074 → 2.065 s. Decode pauses of 0.3-0.9 s occur in both arms. Without pauses, decode is 85.2 → 85.7 tokens/s. Same text. | <a id="2026-10-19-vm-without-fault-mode-speed"></a>[2026-10-19](#2026-10-19-vm-without-fault-mode-speed) |

### Launches and command lists

| Operation | Value | Measured |
| --- | --- | --- |
| Launch 960 small kernels | 1.28 ms individually, 0.83 ms as 48 recorded lists (0.06 ms on the host). Per-token arguments work through memory, mutable lists or indirect launches. | <a id="2026-10-11-launch-cost"></a>[2026-10-11](#2026-10-11-launch-cost) |
| Read a word of host memory at kernel launch | 0.8 µs. Copying the plan to each card instead cuts a `long-4k` decode step without drafting from 19.00 to 18.62 ms. | <a id="2026-10-16-bf16-products-occupancy"></a>[2026-10-16](#2026-10-16-bf16-products-occupancy) |
| Launch independent products together on one list | 17.52 → 16.74 ms per decode step | <a id="2026-10-16-decode-launches-together"></a>[2026-10-16](#2026-10-16-decode-launches-together) |
| Record a list of about 35,000 copies | 45 ms, with 8 ms of waiting when a separate thread records the list | [2026-10-16](#2026-10-16-swaps-and-prompts) |
| Record all command lists at load | 0.19 s (0.18-0.20 s) | [2026-10-16](#2026-10-16-load-phases) |
| Exit without driver teardown just after a copy | Copy engine resets at 3 of 30 exits within 2 ms. With the copy loop kept running, 6 of 10 exits reset the engine and one hangs the next process. Normal teardown: 0 resets in 15 exits. | <a id="2026-11-06-copy-engine-stuck-after-exit"></a>[2026-11-06](#2026-11-06-copy-engine-stuck-after-exit) |

### Signals between the CPU and a card

| Operation | Value | Measured |
| --- | --- | --- |
| Spinning kernel reads a CPU write to host memory | A system-scope acquire fence before each volatile load sees the write in 100 of 100 trials. An atomic acquire load alone sees it in 21-37. | <a id="2026-10-11-doorbell"></a>[2026-10-11](#2026-10-11-doorbell) |
| CPU to card and back through a flag in host memory | 4.54 µs median, 5.88 µs p99. Events take about as long. | [2026-10-11](#2026-10-11-doorbell) |

### Between the two cards

| Operation | Value | Measured |
| --- | --- | --- |
| Exchange partial sums through host memory at 1-4 tokens | 10.0-10.5 µs per exchange, 0.99-1.03 ms for 96 | <a id="2026-10-12-card-to-card"></a>[2026-10-12](#2026-10-12-card-to-card) |
| Exchange 2,560 floats per row with one event per exchange | Through host memory: 3.9-5.0 µs at one row, 10.2-10.3 µs at four. Writing directly to the other card: 2.3-3.4 and 5.1-5.2 µs, with exact results. | <a id="2026-10-16-peer-exchange"></a>[2026-10-16](#2026-10-16-peer-exchange) |
| Replace events with flags in the other card's memory | Over 96 exchanges, flags save 0.20 ms at one row and 0.16 ms at two but cost 0.05 ms more at four. | [2026-10-16](#2026-10-16-peer-exchange-decode) |
| `p_hc_combine_norm` writes partial sums directly to the other card in 64-byte stores | Prompt rate 2,353.5 → 2,427 tokens/s | [2026-10-15](#2026-10-15-prompt-exchange-stores) |
| Send mixed activations to the other card, 4,352 rows | 0.61 ms with 128-byte block stores, 11.7 ms with 2-byte stores | <a id="2026-10-17-hc-split"></a>[2026-10-17](#2026-10-17-hc-split) |
| Split hyper-connections between cards from 2,048 rows | At 4,352 rows, computation takes 0.85 → 0.43 ms, plus 0.61 ms to send. First token on `long-128k`: 53,800 → 51,110 ms. | [2026-10-17](#2026-10-17-hc-split) |

### The clock

| Condition | Value | Measured |
| --- | --- | --- |
| Idle card | Near 1,200 MHz. A kernel timed at idle appears 1.7-2 times slower. About 50 ms of work brings the card out of idle. | <a id="2026-10-11-kernel-spike"></a>[2026-10-11](#2026-10-11-kernel-spike) |
| Decode, Sysman readings every 1.17 ms | 2,400 MHz in 99.74-100% of samples, with no throttling | <a id="2026-10-16-gpu-clock-in-decode"></a>[2026-10-16](#2026-10-16-gpu-clock-in-decode) |

### What the driver reports

| Property | Value | Measured |
| --- | --- | --- |
| Queues and contexts | One context holds both cards. Each has one copy engine at queue group ordinal 1. | <a id="2026-10-11-level-zero-report"></a>[2026-10-11](#2026-10-11-level-zero-report) |
| Host memory atomics | `ATOMIC` but no `CONCURRENT_ATOMIC` | [2026-10-11](#2026-10-11-level-zero-report) |
| Matrix and dot-product units | DPAS and DP4A flags set | [2026-10-11](#2026-10-11-level-zero-report) |
| PCIe link speed through Sysman | not reported | [2026-10-11](#2026-10-11-level-zero-report) |

## Kernels on a B60

The model runs below use Flash-Next IQ3_S and [OpenCL C kernels](../adr/0003-kernel-language.md).

### Decode kernels (1-4 rows)

| Operation | Result | Measured |
| --- | --- | --- |
| Prototype products at one token | Experts read 257-344 GB/s, dense products 370-421 GB/s. The [runs layout](../spec/QUANT_FORMATS.md#wide-loads-a-layout-with-quants-in-one-run-and-scales-in-another) is faster than the file layout: 3.6× on IQ2_S, 4.8× on IQ3_S, 3.2× on IQ4_NL and 8.8× on Q6_K. | [2026-10-11](#2026-10-11-kernel-spike) |
| Fastest lane counts per row in the prototype | 16 for IQ2_S and IQ3 gate and up, 8 for IQ4_XS and Q6_K, 4 for 640-value down rows | [2026-10-11](#2026-10-11-kernel-spike) |
| FP32 products, eight types | [Relative error](../TESTING.md#tolerances) 1.0e-7 to 1.4e-7 against the CPU reference | [2026-10-11](#2026-10-11-kernel-spike) |
| Teacher-forced greedy decode against llama.cpp on two cards, reference prompts up to 512 tokens | 1,044 of 1,063 positions agree (98.21%) | <a id="2026-10-14-decode-expert-kernels"></a>[2026-10-14](#2026-10-14-decode-expert-kernels) |
| Subtract bytes in 32-bit words in `sub_bytes` | Q6_K loop: 299 to 187 instructions. Decode of `doc-4k-qa` without drafting: 17.34 → 17.255 ms per token, ranges overlap. | <a id="2026-10-15-sub-bytes-words"></a>[2026-10-15](#2026-10-15-sub-bytes-words) |
| Split K in 8 instead of 16 for the hyper-connection down product | 19.1 → 18.1 µs at one row. Greedy agreement changes to 1,041 of 1,063. | <a id="2026-10-15-hc-down-split"></a>[2026-10-15](#2026-10-15-hc-down-split) |
| [Correctly rounded FP32 division and square root](../adr/0052-kernels-round-divides-and-sqrt-correctly.md) | Without the compiler option, 4.7% of `x / 127` and 8.2% of `sqrt(x)` differ from correct rounding over 16.8 million inputs. Of a million Q8_0 blocks, 4.3% differ from ggml. With the option, all match. | <a id="2026-10-27-divide-sqrt-rounding"></a>[2026-10-27](#2026-10-27-divide-sqrt-rounding) |
| Same option, `greedy_test` and `doc-4k-qa` | Agreement 843 → 847 of 861 (843 → 844 with 512-token chunks). Decode 15.62 → 15.69 ms per token, prompt 2,967 → 2,957 tokens/s. | [2026-10-27](#2026-10-27-divide-sqrt-rounding) |

### Prompt kernels (chunks of up to 4,352 rows)

| Operation | Result | Measured |
| --- | --- | --- |
| FP16 products on XMX and DeltaNet, 64 sampled outputs | [Relative error](../TESTING.md#tolerances) 1e-7 to 3e-4 against the CPU reference | [2026-10-13](#2026-10-13-design-inputs) |
| Prompt router, one sub-group per token | `doc-4k-qa` (4,159 tokens): 987 → 29.3 µs per launch, 2,087 → 2,135 tokens/s | <a id="2026-10-15-prompt-router"></a>[2026-10-15](#2026-10-15-prompt-router) |
| `p_moe_scatter` scatters each row once instead of gathering expert activations | 2.74 → 2.03 ms | <a id="2026-10-15-prompt-moe-scatter"></a>[2026-10-15](#2026-10-15-prompt-moe-scatter) |
| `p_moe_scatter` uses sub-group block reads and writes | 2.02 → 0.77-0.79 ms (271-276 GB/s) | <a id="2026-10-15-prompt-moe-scatter-blocks"></a>[2026-10-15](#2026-10-15-prompt-moe-scatter-blocks) |
| `dequant_f16` packs words and writes whole lines | 246-501 → 50-113 µs | <a id="2026-10-15-prompt-dequant-stores"></a>[2026-10-15](#2026-10-15-prompt-dequant-stores) |
| BF16 products, four-token tiles for short K or N | Down 1,129 → 884 µs, up 955 → 783-803 µs. Same bits. | <a id="2026-10-15-prompt-gemm-tiles"></a>[2026-10-15](#2026-10-15-prompt-gemm-tiles) |
| Process weights larger than L2 in bands of rows | QKV 2.20 → 1.86 ms, PLE keys 7.66 → 3.82 ms. No gain for weights that fit in L2. | <a id="2026-10-15-prompt-gemm-bands"></a>[2026-10-15](#2026-10-15-prompt-gemm-bands) |
| Low-rank down product, tiles of 32 tokens by 32 rows | 0.911-0.917 → 0.775-0.782 ms at 4,352 rows. Slower at 256 rows or fewer. | <a id="2026-10-17-hc-lowrank"></a>[2026-10-17](#2026-10-17-hc-lowrank) |
| Expert gate and up, one load of the shared fields per block | IQ2_S 7.27 → 5.66 ms, IQ3_S 7.15 → 5.74 ms | <a id="2026-10-15-prompt-expert-block-fields"></a>[2026-10-15](#2026-10-15-prompt-expert-block-fields) |
| Expert down, early loads with block writes and half tiles | IQ4_NL 3.59 → 2.84 ms, Q2_0 2.97 → 2.62 ms | <a id="2026-10-15-prompt-expert-down"></a>[2026-10-15](#2026-10-15-prompt-expert-down) |
| Streamed experts, 4-byte aligned loads instead of 2-byte loads on one card | For a 4,352-row chunk, gate and up take 595.3-595.5 → 550.9-551.2 ms, down 299.1-299.2 → 246.9-247.1 ms. Same bits. | <a id="2026-11-06-file-layout-wide-loads"></a>[2026-11-06](#2026-11-06-file-layout-wide-loads) |
| Gated DeltaNet, one loop and one barrier per token | 2.60 → 2.46 ms. Changing the order of the sums reduces greedy agreement. | <a id="2026-10-15-prompt-gdn-fused-loop"></a>[2026-10-15](#2026-10-15-prompt-gdn-fused-loop) |

### The kernel tests' random blocks

`qgemm_test` checks `silu(gate) * up` on standard normal activations. Its FP16 output overflows from 65,520.
The CPU reference uses ggml to decode the weights and double precision for the products. For the file samples,
it uses expert 7 from the first layer of each type in IQ3_S and UD-IQ4_XS.

| Input | Largest absolute reference value by type | Measured |
| --- | --- | --- |
| Random bytes with FP16 scale exponents from −6 to −2 | 16 of 18 types overflow, with peaks up to 1.96e9 | <a id="2026-11-02-random-blocks"></a>[2026-11-02](#2026-11-02-random-blocks) |
| `test::random_blocks`, each term limited to `2^-5` through `2^-2` | 36.8 to 596 across 19 types, no overflow in 38,400 values per type. Largest absolute weight 0.25 to 0.496. | [2026-11-02](#2026-11-02-random-blocks) |
| Sampled expert weights | 3.10 to 5.81, no overflow. Largest absolute weight 0.0718 to 0.429. | [2026-11-02](#2026-11-02-random-blocks) |

## The host

### CPU costs

| Operation | Value | Measured |
| --- | --- | --- |
| ggml expert products | The i-quants reach 5.0-5.7 GB/s per core and 40-44 GB/s on 16 cores. IQ4_XS and IQ4_NL reach about 50 GB/s on 8 cores. Q2_0 uses scalar code at 2.3 GB/s per core. | <a id="2026-10-11-cpu-bar"></a>[2026-10-11](#2026-10-11-cpu-bar) |
| One expert miss per layer with ggml in a simulated decode step | 88-95 µs median. A competing RAM load slows CPU work by 1.6-2.2 times. | [2026-10-13](#2026-10-13-design-inputs) |
| CPU time for a layer with misses | 20-25 µs plus 60-62 µs per distinct expert and 19-25 µs per additional row for that expert | <a id="2026-10-16-cpu-answer-per-layer"></a>[2026-10-16](#2026-10-16-cpu-answer-per-layer) |
| Card 0 waiting for the CPU in `long-4k` decode | 2.89, 4.31, 6.09 and 8.11 ms per step at 1, 2, 3 and 4 rows | [2026-10-16](#2026-10-16-cpu-answer-per-layer) |
| [Decode missed weights once for all rows](../adr/0040-multi-row-dots-for-the-cpus-misses.md) instead of once per row in ggml | On one core with a 640 × 2,560 matrix, IQ2_S, IQ3_XXS and IQ3_S products run 1.72-1.78× faster at two rows, 2.22-2.35× at three, 2.35-2.66× at four. IQ4_NL down (2,560 × 640): 1.15×, 1.27×, 1.39×. Across eleven prompts, decode gains 2.4-2.6% in two pairs of runs with identical tokens. | <a id="2026-10-19-multi-row-misses"></a>[2026-10-19](#2026-10-19-multi-row-misses) |
| Workers polling for 5 ms between jobs on a busy host, `doc-4k-qa` | The p90 decode step takes 20.45 ms, against 19.30 ms with sleeping workers. | <a id="2026-10-15-cpu-miss-path"></a>[2026-10-15](#2026-10-15-cpu-miss-path) |
| Submit a recorded list of 48 kernels, two runs on card 0 | Python 3.14.4 via `ctypes`: 1.73-2.30 µs, C++: 1.15-1.55 µs. Setting one argument via `ctypes` takes 0.30-0.54 µs. | [2026-10-13](#2026-10-13-design-inputs) |

### Memory pressure and model reads

| Operation | Value | Measured |
| --- | --- | --- |
| Allocate host memory in 256 KiB pieces with 51.5-55.2 GiB available | Free 2 MiB blocks run out after about 12 GiB. The host starts swapping at about 25 GiB. | [2026-10-13](#2026-10-13-design-inputs) |
| First miss on untouched arena pages | 268 µs with about 60 major faults, against 88 µs after touching each page at load | <a id="2026-10-15-arena-touch"></a>[2026-10-15](#2026-10-15-arena-touch) |
| Decode under memory pressure | 0.3-9 s per step, about 60 major faults per expert. Releasing the file's page cache removes most faults. | <a id="2026-10-14-decode-stalls"></a>[2026-10-14](#2026-10-14-decode-stalls) |
| `xe` evicts 12.2 GB of host buffers | Decode stalls for 6.92 s and 2.75 s. The next 5,415 steps incur 566,270 major faults. | <a id="2026-10-17-decode-stalls-eviction"></a>[2026-10-17](#2026-10-17-decode-stalls-eviction) |
| Read 54.8 GB into the page cache during decode | Worst step 48.1 ms with an anonymous arena, 5.75 s with the driver's arena. Same tokens. | [2026-10-17](#2026-10-17-anon-arena-under-reclaim) |
| Read the first GGUF shard with `O_DIRECT` | 6.49-6.64 GB/s on a quiet host with 8 threads reading 1 MiB each. Rearranging expert weights with `to_runs` on 16 threads reaches 12.26-13.04 GB/s. | <a id="2026-10-16-load-read-rates"></a>[2026-10-16](#2026-10-16-load-read-rates) |
| Read 66,544 n-gram rows for `doc-4k-qa` with an empty page cache | 31.2 ms with 256 threads, 33.6 ms with 128. Linux AIO takes 76.9-84.8 ms. | <a id="2026-10-15-ngram-gather"></a>[2026-10-15](#2026-10-15-ngram-gather) |
| N-grams in RAM (22 GiB free) versus in the file. First load, two cards, one slot, 255,017-token prompt | Time to first token 230.83 (220.45-233.38) → 119.49 (119.30-119.53) s. Page migrations: 4.32-5.65 M → 0. Pages swapped out: 68,655-250,153 → 0. Failures: 2 of 4 → 0 of 4. | <a id="2026-11-04-ngram-room"></a>[2026-11-04](#2026-11-04-ngram-room) |
| File-backed n-grams, C0ven 0.20.0, two cards, 3 slots at 262,144, `--hugepages` | The 17.14 GiB arena leaves 17 of 36 reserved 1 GiB pages free. The cache of 1,048,576 rows serves 77% of requests for rows, leaving about 2,860 SSD reads/s at 76 µs each. | <a id="2026-11-08-ngram-cache-in-file"></a>[2026-11-08](#2026-11-08-ngram-cache-in-file) |
