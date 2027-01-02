# API

The server speaks the OpenAI and Anthropic APIs, with streaming, on the address and port in its
[options](OPTIONS.md).

| Endpoint | What it is |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI Chat Completions |
| `POST /v1/completions` | OpenAI text completions |
| `POST /v1/responses`, `/v1/responses/input_tokens` | OpenAI Responses, stateless |
| `POST /v1/messages`, `/v1/messages/count_tokens` | Anthropic Messages |
| `GET /v1/models` | The loaded model, its context and modalities |
| `GET /health` | 200 and the engine's context when it is ready; 503 while it loads, sleeps or is stopped, including while a failed engine exits |
| `GET /props` | Chat template, context, generation defaults |
| `GET /slots` | Slots and how many are busy |
| `GET /metrics` | Engine and front end counters, as JSON: requests, the core's steps, misses, drafts and swaps, and the ratios read from them |
| `GET /admin/gpus`, `POST /admin/gpus` | On `--admin-port` only: [inspect or change the active cards](#change-the-active-cards) |
| `POST /admin/wake`, `/admin/sleep`, `/admin/lease` | On `--admin-port` only: load the model, give the cards back, and hold it awake ([Share the cards](guides/share-the-cards.md)) |

The Anthropic endpoints take system instructions in the top-level `system` field. A `system` entry in `messages`
gets a 400 response that lets Claude Code retry with the reminder in user content.

Chat Completions accepts function tools, assistant `tool_calls` and `tool` messages. The server pairs
`tool_call_id` with each call's `id` and renders results in call order. If no result has an ID, supply them in
call order. With `tool_choice: "none"`, the server omits definitions and treats generated calls as text.

After an assistant message with `tool_use` blocks, the next user message must start with one `tool_result` per call.
Each result names the call's `id` in `tool_use_id`. Results may arrive in any order; the prompt places them in call
order. Both Anthropic endpoints return 400 for unmatched or duplicate IDs.

## Change the active cards

Use the [admin port](guides/share-the-cards.md) on a trusted network. Keep every card available
until the server confirms release. The engine must be awake. Start with
`GET /admin/gpus`: `visible` lists the PCI addresses the process can select and their startup
ceilings. `current` lists the active ranks in device order. A request gives the **whole target**,
not the card to remove. For example, to leave only the second card of a pair active:

```bash
curl -s http://127.0.0.1:8081/admin/gpus
curl -s -X POST http://127.0.0.1:8081/admin/gpus -H 'Content-Type: application/json' \
  -d '{"devices":["0000:02:00.0"]}'
```

A `202` reply means accepted. Poll `GET /admin/gpus` for the same `id` and `pid`. **Only a
`committed` result listing the card in `released` lets another workload take it.** A different
ID, a timeout or a process exit does not confirm release. If driver cleanup fails after the
layout changes, the reply says `committed` with an `error` and an empty `released` list.
If an attempted move fails and freeing the proposed layout also fails, the reply says
`failed` with a cleanup warning. The previous layout stays active. In either case, keep
the affected cards unavailable to other workloads. Inference can continue, but the engine
refuses further moves until it restarts.

The front end keeps the last committed device list and limits across a child process exit,
including a wake with `--sleep-mode exit`. If those devices are unavailable, startup fails
instead of taking a released card. Restarting the **front end** uses the startup settings
again. Update [the initial card list](OPTIONS.md#card-groups) before restarting the server
if another workload still owns a released card.

To return a card after a confirmed release, include it in the next target. An optional
`limits` map caps selected cards in **bytes** for this placement.
Here the second card gets at most 16 GiB:

```json
{"devices":["0000:01:00.0","0000:02:00.0"],"limits":{"0000:02:00.0":17179869184}}
```

Use one to eight distinct lowercase PCI addresses, including the domain. A missing limit
uses the [startup ceiling](OPTIONS.md#card-groups); no request can raise that ceiling.
Bad input returns `400`, a concurrent control operation `409`, and an unavailable engine
`503`. Sleep and wake wait for a change in progress. The server keeps the latest operation:

| Phase | Meaning |
| --- | --- |
| `idle` | No change requested in this process |
| `planning` | Checking `requested` and `limits` against the model, host and visible cards |
| `draining` | Settling queued plans and moving weights and state. Streams can pause. `target_limits` holds the capped budgets |
| `committed` | `current` describes the new layout. A request for the same layout needs no drain |
| `failed` | `error` gives the reason. No card is released |
| `unavailable` | No running engine to inspect |

Each native rank reports `pci`, zero-based `group` and `rank`, and `peer` for direct exchange.
The half-open ranges `layers`, `ff`, `keys`, `q`, `kv` and `vocab` have `_first` and `_end`
fields. They count model layers, expert hidden channels, recurrent key groups, attention query
and KV heads, and output rows. An absent projection has an empty range. A replicated KV head
has the same range on both ranks. For an explicit expert cut, `ff_alignment` gives the
step in channels required by all the layer's projections and kernel tiles. Each rank needs
at least `ff_min` channels. A pair with only two such tiles can only split them one each.
An odd number of tiles can require unequal widths even at equal memory limits.

For Qwen, `ff` describes the cached and shared experts. When that split is unequal,
`staged_ff_first` and `staged_ff_end` give the other rank's range. This rank computes
those channels for uncached experts during prompt processing. The two products still
cover each expert once.

Memory fields are bytes. At placement, `limit` includes `reserve`; `allocated` is device memory
the runtime accounts for. `expert_budget` is the card's cache budget. Sum `expert_bytes` and
`host_expert_bytes` across ranks for useful weights in the cache and RAM, without padding or
empty slots. Count `cached_experts` once per group. Adaptive caching can change these figures
after placement.

The estimates at drain include the target and additional host and pinned memory. A completed
move reports `peak_device_bytes` by target address, `peak_extra_host_bytes` and its pinned part
`peak_extra_pinned_bytes` from the allocation ledger. They exclude driver internals.
`direct_bytes` counts direct copies between contexts, including on one device. `peer_bytes`
is the subset written across verified peer links. `bounced_bytes` counts device copies
staged through RAM. `drain_ms` includes the scheduler's page map preparation (`page_map_ms`)
and the engine move. `elapsed_ms` runs from acceptance to the final reply, including planning.
None of these measures a stream's gap between tokens.

The engine can refuse a change even when the new layout alone fits. It needs room for live
pages, reservations and recovery. It keeps the image limit announced at startup so queued
images can still run. It cannot drop the last card or recover a card lost mid-step.
An exit-mode sleep drops the process; the next process uses the startup settings.

## Text completions

Send one string in `prompt`. The server skips the chat template and returns the generated text in
`choices[0].text`. It keeps whitespace and treats reasoning and tool markers as text.
Use `max_tokens`, `stop` and the same sampling options as Chat Completions. With `stream: true`,
`stream_options.include_usage: true` requests a final usage event before `[DONE]`.
The server returns one choice. It does not support `echo`, `logprobs` or selecting among several completions.

[Nano](MODEL_FILES.md#nemochonk-nano) starts a plain prompt with its beginning-of-sequence token.
Supply a string in `suffix` to fill the gap between `prompt` and `suffix`, for example
`{"prompt": "def square(x):\n", "suffix": "\nprint(square(2))"}`. Other models reject `suffix`.

## Responses

The Responses endpoints take a string in `input`, or a list of `message`, `reasoning`, `function_call` and
`function_call_output` items. Message roles are `user`, `assistant`, `system` and `developer`. The `instructions`
field and any system or developer text become the template's system message; later ones are appended to the first.

Replayed `function_call` and `function_call_output` items match by `call_id` and are rendered in call order. Unmatched,
duplicate or missing outputs return 400.

The server stores no responses. `store` must be false or absent; `previous_response_id`, `conversation`, `background`,
`background_options`, `prompt` and `context_management` return 400. `truncation: "auto"` also returns 400: a prompt
that fills the context is refused, never truncated.

Responses accepts only `function` tools; other tool types return 400. `tool_choice` accepts `auto` and `none`.
`reasoning.effort` maps to the nearest level the template accepts. See [reasoning effort](#reasoning-effort).

`include` accepts `reasoning.encrypted_content`; the server returns reasoning as text instead.
With `reasoning.summary` set, each reasoning item also returns its full text as its summary, and streaming adds the
reasoning summary events.
`text.format` accepts `text`, `json_object` and `json_schema`; JSON output is prompted and checked.

The response's `output` holds `reasoning`, `message` and `function_call` items in the order the model wrote them.
Streaming emits typed Responses events with a monotonic `sequence_number`. A token limit ends with `response.incomplete`,
and an engine error with `error` and `response.failed`. Cut-off tool calls are not emitted as `function_call` items.

### Codex CLI

By default, Codex CLI 0.174.0 sends a `namespace` tool for its sub-agents and a `web_search` tool, so every request
gets a 400 response. Two settings in `~/.codex/config.toml` turn both off. The first must come before any table:

```toml
model_provider = "c0ven"
web_search = "disabled"

[agents]
enabled = false

[model_providers.c0ven]
name = "c0ven"
base_url = "http://127.0.0.1:8080/v1"
wire_api = "responses"
```

`[features] multi_agent = false` also turns off the sub-agent tools, but Codex warns that it is deprecated.

## Reasoning effort

To disable thinking, send `reasoning_effort: "off"` or `"none"` in Chat Completions or Messages.
Responses uses `reasoning.effort`. Messages also accepts `thinking: {"type": "disabled"}`.
See [how Nano disables thinking](MODEL_FILES.md#nemochonk-nano).

Chat Completions, Messages and Responses accept `minimal`, `low`, `medium`, `high` and `xhigh`. Nano also
accepts `max`. The server picks the nearest level the template accepts, the higher level on a tie.
Without an effort, the template keeps its default.

On both Messages endpoints, `output_config.effort` accepts `low`, `medium`, `high`, `xhigh` and `max` and
overrides the top-level `reasoning_effort` extension.

All three APIs also accept `chat_template_kwargs`: `enable_thinking`, `preserve_thinking` and
`reasoning_effort`. These override the API fields. The effort goes straight to the template, including
an integer if the template accepts one. The values `off` and `none` switch thinking off.

## Images and video

Images and videos are read from `data:` URLs or base64 only, never fetched from a URL: `image_url` and `video_url`
parts in Chat Completions, `input_image` parts in Responses, and `image` and `video` blocks in the Anthropic API. An
Anthropic `tool_result` or a Responses `function_call_output` can contain images alongside text. They stay in the tool
result, in the order supplied. [Flash-Next](MODEL_FILES.md#the-image-encoder) and
[Qwen4](MODEL_FILES.md#qwen4-35b-a3b) read images and video with their matching encoders.
[Nano](MODEL_FILES.md#nemochonk-nano) reads still images only. `/v1/models` reports the loaded
model's `architecture.input_modalities`. Chat Completions and Responses reject `input_audio` with HTTP 400.

## Client-side tool search

In Anthropic Messages, a tool with `defer_loading: true` stays out of the prompt until a user
`tool_result` names it in a `{"type": "tool_reference", "tool_name": "..."}` content block. The tool
reply includes the tool definition at that block. Earlier messages and the initial tools list stay unchanged.
Send the catalog and the search result again on later turns to keep the tool available. Token counting uses the same rules.

A reference must name a tool in the request's `tools` array. At least one tool must be available
without a reference. A deferred tool cannot carry `cache_control`. The client runs the search; the server does not run Anthropic's hosted tool
search. See [custom tool search](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool#custom-tool-search-implementation)
for the request format.
