<p align="center"><img src="docs/images/logo.svg" alt="C0ven" width="520"></p>

<p align="center"><a href="https://avra-m3.github.io/c0ven/docs/showcase/coven-hollow.html"><img src="docs/showcase/coven-hollow-tour.webp" alt="Coven Hollow: witches, cottages and a cauldron in a woodland clearing at dusk, seen from a camera on a slow tour of the hollow" width="800"></a><br>
<sub><em>Coven Hollow, built using c0ven, in one HTML file. <a href="https://avra-m3.github.io/c0ven/docs/showcase/coven-hollow.html">See it live</a>, or <a href="https://avra-m3.github.io/c0ven/docs/showcase/coven-hollow/#how-to-make-this">how to make this</a>.</em></sub></p>

<p align="center"><a href="https://github.com/avra-m3/c0ven/actions/workflows/ci.yml?query=branch%3Amain"><img src="https://github.com/avra-m3/c0ven/actions/workflows/ci.yml/badge.svg?branch=main" alt="ci"></a> <a href="VERSION"><img src="https://img.shields.io/badge/dynamic/regex?url=https%3A%2F%2Fraw.githubusercontent.com%2Favra-m3%2Fc0ven%2Fmain%2FVERSION&search=%5B0-9.%5D%2B&label=version&color=8b5cf6" alt="version"></a></p>

C0ven is a fast local AI engine built for Intel Arc cards on Linux. It runs
[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next),
[Qwen4-35B-A3B](docs/MODEL_FILES.md#qwen4-35b-a3b) and
[NemoChonk Nano](docs/MODEL_FILES.md#nemochonk-nano) across
[one to eight cards](docs/OPTIONS.md#card-groups), designed for personal use and small setups on a single machine.

Just like witches, GPUs work better together in a coven. C0ven combines your Intel Arc cards with your machine's memory
and processor so large models run at high speed. It connects directly to your chat apps and coding tools through the
OpenAI and Anthropic APIs.

## Benchmarks

In this test on two Intel Arc Pro B60s, Qwen4 with DFlash 2 writes a
[553-word weekend plan in 5.9 seconds](docs/measurements/MEASUREMENTS.md#2027-01-01-b60-kyoto-qwen4).
A [291-word summary takes 8.5 seconds](docs/measurements/MEASUREMENTS.md#2027-01-01-b60-book-qwen4).
The model writes at almost the same speed both times. For the summary, it first reads
*Alice’s Adventures in Wonderland* in full.

**First text** is the wait before you can start reading. **Total** is the time from sending the request
to the end of the answer. **Tokens/s** measures writing speed after the model reads your request.
A token can be part of a word.

<div align="center" markdown="1">

[![Plan a trip to Kyoto: first text, total time, words and output tokens per second on one and two B60s.](docs/images/benchmark-plan.svg)](docs/measurements/MEASUREMENTS.md#2027-01-02-b60-kyoto)
[![Summarize a novel: first text, total time, words and output tokens per second after reading all twelve chapters.](docs/images/benchmark-book.svg)](docs/measurements/MEASUREMENTS.md#2027-01-02-b60-book)

</div>

The tests run one request at a time on a
[Ryzen 9 7945HX PC with 96 GiB of RAM and 24 GB per card](docs/measurements/MEASUREMENTS.md#the-test-machine).
The model is already loaded. It reads each request from scratch and stops on its own.

The charts use [DFlash 2](docs/MODEL_FILES.md#getting-the-files), a helper included in the download
that suggests text for the model to check. On the build used for these charts, Nano writes both the
[plan](docs/measurements/MEASUREMENTS.md#2027-01-02-b60-kyoto-nano) and the
[summary](docs/measurements/MEASUREMENTS.md#2027-01-02-b60-book-nano) faster with drafting off on one or two cards.
The [one-card verification comparison](docs/measurements/MEASUREMENTS.md#2027-01-02-nano-verification)
uses shorter replies and keeps drafting on.
All two-card Nano tests [pass data through the PC’s RAM](docs/BENCHMARKS.md#compare-drafting-settings).

[See the prompts and compare all drafting settings](docs/BENCHMARKS.md#one-or-two-b60s), or
[run the short benchmark](docs/BENCHMARKS.md#run-it). Separate tests cover
[long chats and concurrent requests](docs/measurements/MEASUREMENTS.md#flash-next-on-one-and-two-b60s)
and [one Arc Pro B65](docs/measurements/MEASUREMENTS.md#one-arc-pro-b65).

## Highlights

- Splits layers across one to eight Intel Arc Battlemage or Alchemist [cards of different sizes](docs/OPTIONS.md#card-groups). You can [release a card](docs/API.md#change-the-active-cards) while requests run.
- Runs models larger than your cards' memory. The busiest parts stay on the cards while the rest wait in RAM or on a
  fast drive, and C0ven shifts them automatically as your work changes ([Choosing a model](docs/CHOOSING_A_MODEL.md)).
- Predicts up to seven tokens ahead and checks them in one step, which can shorten the wait for a reply
  ([Model files](docs/MODEL_FILES.md)).
- Handles conversations up to 1,048,576 tokens and reuses earlier parts of long chats so follow-up turns start quickly
  ([Caching](docs/CACHING.md)).
- Understands still images and video alongside text ([API](docs/API.md#images-and-video)).
- Works out of the box with tools that speak OpenAI Chat Completions, OpenAI Responses or Anthropic Messages, with
  streaming ([API](docs/API.md)).
- Frees your cards on request in [under a second](docs/measurements/MEASUREMENTS.md#2026-10-17-sleep-and-wake) so other
  apps can use them, and wakes back up in
  [about 15 seconds](docs/measurements/MEASUREMENTS.md#2026-10-17-sleep-and-wake)
  ([Share the cards](docs/guides/share-the-cards.md)).
- Checks output quality against the original full-precision models
  ([Measurements](docs/measurements/MEASUREMENTS.md#agreement-with-references)).

## What you need

You need a Linux machine with Docker, a 64-bit Intel or AMD processor, a fast local drive, and one to eight Intel Arc
cards (Battlemage or Alchemist) with at least 10 GB of GPU memory in total. C0ven is tested on Arc Pro B60 and B65
cards, and builds for other Battlemage and Alchemist cards as well
([help test them](https://github.com/avra-m3/c0ven/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22)). Memory needs
depend on the model file you choose; see [Choosing a model](docs/CHOOSING_A_MODEL.md).

## Quick start

Run each command below in a terminal on your Linux machine.

### 1. Check your machine

Make sure Docker works. This prints `Hello from Docker!`:

```bash
docker run --rm hello-world
```

If Docker is not installed, [install Docker](https://docs.docker.com/engine/install/). If you see a permission error,
[allow your user to run Docker](https://docs.docker.com/engine/install/linux-postinstall/), then log out and back in.

Check that Intel's Linux GPU driver is active. At least one line should end in `/xe`:

```bash
ls -l /sys/class/drm/renderD*/device/driver
```

If none does, follow [Intel's GPU setup guides](https://dgpu-docs.intel.com/).

### 2. Pick a model

[Choosing a model](docs/CHOOSING_A_MODEL.md) compares the Qwen3.8-Flash-Next files and how much memory each needs. If
you are not sure where to start, pick `IQ3_S` (an 83.6 GB download). For Qwen4-35B-A3B and NemoChonk Nano, see
[MODEL_FILES.md](docs/MODEL_FILES.md).

### 3. Download it

Create a folder for your models and download `IQ3_S` (replace `IQ3_S` with another name if you chose a different file):

```bash
mkdir -p ~/c0ven-models
docker run --rm --user "$(id -u):$(id -g)" -v ~/c0ven-models:/models --entrypoint python ghcr.io/avra-m3/c0ven/serve:main -m tools.model_fetch IQ3_S
```

The download is large, checks every file when it finishes, and picks up where it left off if interrupted. At the end it
prints the command to start the server.

### 4. Start the server

Run the command printed by the download. For `IQ3_S`:

```bash
docker run --rm --device /dev/dri --group-add "$(stat -c %g /dev/dri/renderD128)" --ulimit memlock=-1:-1 --read-only -p 127.0.0.1:8080:8080 -v ~/c0ven-models:/models:ro -v c0ven-cache:/cache -e ENGINE_CACHE_DIR=/cache ghcr.io/avra-m3/c0ven/serve:main --model /models/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf --slots 1 --context 262144 --host 0.0.0.0 --port 8080
```

Leave this terminal open while the server runs (or replace `--rm` with `-d --name c0ven` to run in the background). If
your machine cannot fit the chosen settings, C0ven says so and suggests options that fit. If you set a Docker
`--memory` limit, allow at least the [memory your model needs](docs/CHOOSING_A_MODEL.md).

In a second terminal, wait for the server to finish loading. This prints `200` when it is ready:

```bash
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8080/health
```

### 5. Send a request

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

Point any OpenAI- or Anthropic-compatible app at `http://127.0.0.1:8080`. See [API.md](docs/API.md) for endpoints,
images and video, and [OPTIONS.md](docs/OPTIONS.md) for server options.

## Building from source

Build the serving image locally with Docker:

```bash
docker build --target serve -t c0ven/serve .
```

Use `c0ven/serve` in place of `ghcr.io/avra-m3/c0ven/serve:main` in the [Quick start](#quick-start). See
[DEVELOPING.md](docs/DEVELOPING.md) for the development image, builds and tests.

## Documentation

The full docs are also published as a searchable site at <https://avra-m3.github.io/c0ven/>. Plans and ongoing work live
in [GitHub issues](https://github.com/avra-m3/c0ven/issues).

For users:

- [CHOOSING_A_MODEL.md](docs/CHOOSING_A_MODEL.md): model files and how much memory each needs.
- [MODEL_FILES.md](docs/MODEL_FILES.md): where to get model files and how to lay them out.
- [OPTIONS.md](docs/OPTIONS.md): server options and multi-card configuration.
- [API.md](docs/API.md): endpoints, streaming, images and video.
- [CACHING.md](docs/CACHING.md): how C0ven reuses earlier parts of a prompt.
- [Guides](docs/guides/index.md): step-by-step guides, including [sharing your cards](docs/guides/share-the-cards.md).
- [BENCHMARKS.md](docs/BENCHMARKS.md): how long answers take and how to run the short benchmark.
- [Showcase](docs/showcase/index.md): things built with C0ven and how to make them.

For developers:

- [DESIGN.md](docs/DESIGN.md): system architecture and how inference runs across cards and CPU.
- [DEVELOPING.md](docs/DEVELOPING.md): building, running and testing locally.
- [TESTING.md](docs/TESTING.md): test levels, references and tolerances.
- [MEASUREMENTS.md](docs/measurements/MEASUREMENTS.md): speed measurements, accuracy checks and engineering data.
- [MEMORY_BUDGET.md](docs/measurements/MEMORY_BUDGET.md): memory usage on each card and in RAM.
- [LEVEL_ZERO.md](docs/measurements/LEVEL_ZERO.md): Intel Level Zero behaviour on Arc cards.
- [REFERENCE_OUTPUTS.md](docs/measurements/REFERENCE_OUTPUTS.md): reference outputs used for correctness checks.
- [docs/spec/](docs/spec/): model math and weight formats.
- [The ADRs](docs/adr/README.md): architecture decisions and why they were made.
- [AGENTS.md](AGENTS.md): working rules for contributors.

## License

C0ven is under the [MIT License](LICENSE). Model files are distributed separately under each publisher's own license;
see [MODEL_FILES.md](docs/MODEL_FILES.md).
