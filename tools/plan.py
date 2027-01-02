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
from engine.memory_plan import GIB, PlanOptions
from engine.process import add_component_args, add_placement_args, architecture, component_paths, model_module

ARCH = "qwen4exp"
"""The architecture of the committed tensor table, planned when no --model is given."""


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m tools.plan", description=(__doc__ or "").splitlines()[0])
    p.add_argument("--model", type=Path, help="a GGUF shard or indexed safetensors checkpoint")
    p.add_argument("--arch", help=f"the architecture; default: the --model file's, else {ARCH}")
    p.add_argument("--placement", type=Path, help="write the native routing placement for route_profile")
    p.add_argument("--slots", type=int, default=1)
    p.add_argument("--context", type=int, default=0, help="tokens per slot; default: the model's context length")
    p.add_argument("--checkpoints", type=int, default=8)
    p.add_argument(
        "--kv-tokens", type=protocol.tokens, default=0, help="the KV pool the slots share; default: slots x context"
    )
    p.add_argument("--cards", type=int, default=2, help="number of visible cards")
    add_component_args(p)
    add_placement_args(p)
    args = p.parse_args(argv)
    options = PlanOptions(
        usable_vram=CARD_MEMORY,
        cards=args.cards,
        ram_max=round(args.ram_max * GIB) if args.ram_max is not None else None,
        experts_per_layer=args.experts,
        prompt_chunk=args.prompt_chunk,
        kv_resident=args.kv_resident,
        slots=args.slots,
        context=args.context,
        checkpoints=args.checkpoints,
        kv_tokens=args.kv_tokens,
    )
    try:
        arch = architecture(args.model, args.arch) if args.model is not None else (args.arch or ARCH)
        setup = model_module(arch)
        draft, vision = component_paths(setup, args.model, options.cards, args)
        config, plan = setup.open_config(args.model, replace(options, vision=vision or False), draft=draft)
        if args.placement is not None:
            if not config.routing_profile:
                raise ValueError("model has no native routing profile")
            args.placement.write_bytes(config.routing_profile)
    except (OSError, ValueError) as exc:
        print(f"cannot plan: {exc}")
        return 1
    width = max(len(name) for name, _ in plan.rows())
    for name, value in plan.rows():
        print(f"{name:<{width}}  {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
