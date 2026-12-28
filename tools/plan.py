"""Print the memory plan for a model and a set of options (DESIGN.md, section 6), without starting anything.

    python -m tools.plan --slots 4 --context 262144
    python -m tools.plan --model /models/<file>-00001-of-00002.gguf --slots 1 --context 32768

With a file, --arch must agree with the file. Without a file, --arch selects a
committed tensor table; the default is the Flash-Next IQ3_S table.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import protocol
from engine.api.mock import CARD_MEMORY
from engine.memory_plan import PlanOptions
from engine.process import add_component_args, architecture, component_paths, model_module

ARCH = "qwen4exp"
"""The architecture of the committed tensor table, planned when no --model is given."""


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m tools.plan", description=(__doc__ or "").splitlines()[0])
    p.add_argument("--model", type=Path, help="a GGUF shard or indexed safetensors checkpoint")
    p.add_argument("--arch", help=f"the architecture; default: the --model file's, else {ARCH}")
    p.add_argument("--slots", type=int, default=1)
    p.add_argument("--context", type=int, default=0, help="tokens per slot; default: the model's context length")
    p.add_argument("--checkpoints", type=int, default=8)
    p.add_argument(
        "--kv-tokens", type=protocol.tokens, default=0, help="the KV pool the slots share; default: slots x context"
    )
    add_component_args(p)
    args = p.parse_args(argv)
    options = PlanOptions(
        usable_vram=CARD_MEMORY,
        slots=args.slots,
        context=args.context,
        checkpoints=args.checkpoints,
        kv_tokens=args.kv_tokens,
    )
    try:
        arch = architecture(args.model, args.arch) if args.model is not None else (args.arch or ARCH)
        setup = model_module(arch)
        draft, vision = component_paths(setup, args.model, options.cards, args)
        _, plan = setup.open_config(args.model, replace(options, vision=vision is not None), draft=draft)
    except (OSError, ValueError) as exc:
        print(f"cannot plan: {exc}")
        return 1
    width = max(len(name) for name, _ in plan.rows())
    for name, value in plan.rows():
        print(f"{name:<{width}}  {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
