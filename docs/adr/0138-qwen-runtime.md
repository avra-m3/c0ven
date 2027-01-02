# ADR-0138: Qwen decoders share the host runtime

**Status:** draft, 2026-12-29. Completes the replacement of
[ADR-0086](0086-isolate-the-qwen4-model.md) item 6 under
[ADR-0107](0107-shared-model-abstractions.md) item 4.
**Revisit when:** a Qwen decoder needs a different card or checkpoint layout.

## Context

Qwen4 and Flash-Next keep the same host state and submit the same kinds of command lists. Their
files differ in how they pack projections. Their kernels expect different miss packets. Compiling
host sources against two private class definitions makes every change depend on both layouts.

## Decision

[The Qwen runtime](../../core/models/shared/qwen-family/runtime.h) owns the cards, weight loading,
prompt runs, draft state and cache lifetimes. Each model binds its file checks, module names, profile
default, draft tap and packet layout at open. It records its own device passes.

Compile the host sources once. Only the [decode loop](../../core/models/shared/qwen-family/decode.h)
needs the concrete miss packet and tiled-list choice. Instantiate it in the model that owns them.
Do not select a model or compute packet strides at run time in that loop.

## Consequences

A change to a shared state layout applies to both models. A change to a launch or its buffers must
still agree with the model's kernel. Other architectures can use the shared policies without taking
on Qwen's card layout.
