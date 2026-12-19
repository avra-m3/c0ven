# Coding histories

From the checkout root, restore the [frozen sample](../../reference/workloads/selection.json) on CPU:

```sh
uv run --locked python -m tools.workloads ../cache ../bundle --restore reference/workloads/selection.json --download
```

The pinned catalog maps the two LFS digests to the source split. Paths in the selection are relative
to `data/<split>/`. The local `manifest.json` includes the resolved split. The command streams the
two Open-SWE-Traces partitions to the cache, checks their SHA-256 digests and
reconstructs `requests.jsonl` in manifest case and turn order. Each line is one OpenAI request body.
Restore checks the digest of each body and the whole file. JSON uses compact UTF-8 with keys in source
order: changing the order of tool properties can change the prompt. The file ends with a newline.
Keep the requests local: histories can contain third-party code whose notices need separate review.
Only the selection and [profiles](../../reference/workloads/profiles.json) ship here.

To repeat the selection and compare the artifacts:

```sh
uv run --locked python -m tools.workloads ../cache ../sample --download
diff -u reference/workloads/selection.json ../sample/selection.json
diff -u reference/workloads/profiles.json ../sample/profiles.json
```

Omit `--download` for a populated cache. Preparation is separate from timing. Use the frozen requests
offline, one cold start per case. Wait for each response before sending the next recorded history. The
delay is synthetic. Never execute archived commands. The second history includes the recorded answer and
tool result, even if a new response differs. This measures fixed histories; it cannot establish task success.

## Selection

The seed in the manifest salts SHA-256 of the case-folded repository. Bucket zero modulo five is held out.
The sampler checks issue assignments across both partitions before reading turns. Per partition it takes the
first 16 development and six held-out trajectories by hash of seed plus trajectory ID. `sessions.jsonl` records
the sample, original outcome (`resolved`) and usable versus total rounds. No patch columns enter a request.
These shards provide call IDs but no result IDs. The sampler links a result to the sole outstanding call.
It stops a history at an ambiguous result, so later turns and parallel-tool workflows are underrepresented.

`pool.jsonl` lists eligible excerpts, which may overlap. For reasoning/edit, require at least 512 output
tokens and reasoning or an edit. Short sequences have two tool responses of at most 256 tokens each,
separated by a tool result under 2,048 tokens. The tail case takes a call and its next turn after a result
of at least 2,048 tokens. Selection excludes held-out repositories. It takes reasoning first, then short,
then tail, without repeating repositories. It prefers terminal text, unseen partitions, outcomes and
categories, then fewer total input tokens and finally case ID. Source outcomes never grade new responses.

Full extraction fetches the first `gguf_header_bytes` bytes of the first [IQ3_S shard](../../docs/MODEL_FILES.md).
The digest for `iq3.header` covers just this range. With the tensor count set to zero in a temporary copy,
`frontend.model.load` reads the same vocabulary, `qwen35` splits, template and defaults as the server.
Extraction checks the IDs for `## Heading` and renders every serialized request again through the OpenAI
parser and `frontend.generate.render` with the teacher's thinking flags. `tokens_sha256` hashes the compact
JSON array of token IDs without a newline. Restore checks the original request bytes and needs only the
catalog and two replay partitions. Original sampling parameters are unknown; the manifest records replay
defaults. Output length counts the separately rendered continuation without the end marker. Draft positions
are possible positions after the first token, not observed proposals. Terminal text is observable, but
the source lacks finish reasons. Leave generation free to end naturally.

## Reading the profiles

`source_rounds` counts all assistant messages. `rounds` counts those profiled; `skipped_rounds` counts the
rest. One ambiguous result in `diagnostics` can exclude many later rounds. `pool` counts excerpts by class.
Each pair is the nearest-rank median and 90th percentile of known rounds. For histories, prefix means the
common input token prefix with the preceding request, zero at a cold start. For TraceLab it means provider
cache accounting. Neither measures engine reuse. The provider tables describe separate populations and
share no keys with the histories. A session counts once regardless of turns. Round spans use the first
and last event by index. Summed spans can overlap and include tool time. Gaps are signed between adjacent
rounds; the summary takes the median of session medians.

The small set misses long contexts and parallel calls. Compare `selected` with `sample`, `held-out` and
each provider before interpreting results. The gaps list checks target classes and upper tails; it does
not certify a usage mix. For a synthetic example covering parallel sessions, nested snapshots, a sequential
history, a wrong call, a cache miss and opposite rate changes, run:

```sh
uv run --locked pytest -qs tests/host/test_workloads.py::test_review
```

The selected histories are fixed timing inputs and have no task-success oracle. A deterministic tool
fixture lives in [`reference/workloads/tool_fixture.json`](../../reference/workloads/tool_fixture.json);
[`tools/workloads/oracle.py`](oracle.py) validates normalized names and arguments, returns saved results only to
matching calls, assembles streamed call deltas and checks the fixture's independent final answer. A wrong call
or an unsupported branch prevents credit; no live tool runs. Its offline checks are:

```sh
uv run --locked pytest -qs tests/host/test_workload_oracle.py
```

Source data: [NVIDIA Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces)
(excerpts with reconstructed result links) and [TraceLab](https://huggingface.co/datasets/UW-SyFI/TraceLab)
© 2026 SyFI Lab, University of Washington (aggregate statistics), both
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Repository licences are the source's SPDX labels.
