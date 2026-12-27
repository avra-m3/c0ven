# Benchmark prompts

Each file holds six examples. The first five are timed. The last is for warm-up.

## Sources

| File | Source | Licence |
| --- | --- | --- |
| [writing.jsonl](writing.jsonl) | [MT-Bench Human Judgments](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments/blob/f7d2896d2cc5d80f8b55c2bbc722613555233c25/data/human-00000-of-00001-25f4910818759289.parquet), Lianmin Zheng et al., LMSYS | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [math.jsonl](math.jsonl) | [GSM8K](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl), OpenAI | [MIT](gsm8k.LICENSE) |
| [code.jsonl](code.jsonl) | [HumanEval](https://github.com/openai/human-eval/blob/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz), OpenAI | [MIT](human-eval.LICENSE) |
| [summary.jsonl](summary.jsonl) | [BillSum](https://huggingface.co/datasets/FiscalNote/billsum/blob/3d8510441c06a3d9dfb32eb0d7f80151730bcc4f/data/test-00000-of-00001.parquet), FiscalNote, US federal test split | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |

## Selection

Keep the source text unchanged, including whitespace. Row numbers start at zero in the source file, before filtering.

| File | `id` | `text` |
| --- | --- | --- |
| Writing | `question_id` from 81 to 90 inclusive | First user turn of `conversation_a` (`content` only). Keep each distinct ID and text pair once. |
| Math | Row number | `question` |
| Code | `task_id` | `prompt` |
| Summary | Row number | `text` of bills with 5,000 to 6,000 characters inclusive |

Within each file, sort by the SHA-256 digest of the UTF-8 bytes of `text`, lowest first. Keep the first six rows.
Write one UTF-8 JSON object per line with keys `id` and `text`, in that order.

## SHA-256 of the source files

```text
4877bc46a40929f4082c3c79593700fb897b1d6c7f4c473032694a01322f5769  human-00000-of-00001-25f4910818759289.parquet
3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14  test.jsonl
b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef  HumanEval.jsonl.gz
2733cb656a2a6fbff0fc012ca50bbf159615ff6451c0adb229884bbd474780b3  test-00000-of-00001.parquet
```
