"""Verify a pinned Nano target, then run one numerical or state check with the native placement.

python -m tools.check_nano --model /models/nano --offline --write-identities checked.json
python -m tools.check_nano --model /models/nano --identities checked.json --dump scores.bin
"""

from __future__ import annotations

import argparse
import filecmp
import hashlib
import json
import os
import struct
import subprocess
import tempfile
from pathlib import Path

from engine import host
from engine.api import native
from engine.api.interface import OpenConfig
from engine.memory_plan import ARENA_PIECE, MIB, PlanOptions
from engine.models.nemochonk import setup
from engine.safetensors import index_path, is_safetensors
from tools import fixtures
from tools.model_fetch import NANO_DRAFTER, NANO_INDEXED, NANO_TARGET

_SET = "nemochonk-kl-set.jsonl"
_BASE = "nemochonk-kl-base.bin"
_ROOT = Path(__file__).resolve().parents[1]
_HISTORY = 2056  # nemochonk_slots crosses the 2,048-row sparse attention boundary.


def _verify(model: Path, reference: Path, digests: fixtures.Digests, case: str, dflash: Path | None) -> Path:
    if is_safetensors(model):
        index = index_path(model)
        if index.name != "consolidated.safetensors.index.json" or (
            model != index.parent and model.name not in {f.name for f in NANO_INDEXED}
        ):
            raise ValueError("expected the indexed Nano checkpoint")
        model = index.parent
        files = NANO_INDEXED
        root = model
    elif model.name == NANO_TARGET.name and case == "kl":
        files = [NANO_TARGET]
        root = model.parent
    else:
        raise ValueError("expected indexed Nano or its pinned MXFP4 GGUF (KL only)")
    if (case == "dflash") != (dflash is not None):
        raise ValueError("--dflash DIR is required only for the dflash case")
    if case in ("kl", "history"):
        pins = fixtures.reference_pins()
        refs = (_SET, _BASE) if case == "kl" else (_SET,)
        fixtures.verify(reference, digests, pins={name: pins[name] for name in refs})
    if dflash:
        fixtures.verify(dflash, digests, pins={f.name: (f.size, f.sha256) for f in NANO_DRAFTER})
    fixtures.verify(root, digests, pins={f.name: (f.size, f.sha256) for f in files})
    return model


def _config(model: Path, build: Path, args: argparse.Namespace) -> OpenConfig:
    devices = native.cards(build / "core/libengine.so")[: args.cards]
    if len(devices) != args.cards:
        raise ValueError(f"requested {args.cards} cards, found {len(devices)}")
    system = host.read()
    vram = tuple(d.memory for d in devices)
    draft = model if args.case in ("mtp", "share", "history") else args.dflash
    pool = system.huge_pages_free or 0
    chunk = {"kl": 512, "history": (_HISTORY + 63) // 64 * 64}.get(args.case, 256)
    options = PlanOptions(
        context=8192 if args.case == "share" else 4096,
        slots=1 if args.case == "kl" else 2,
        cards=len(devices),
        usable_vram=min(vram),
        card_vram=vram,
        vm_blocks=tuple(d.vm_block_bytes or 2 * MIB for d in devices),
        draft=draft is not None,
        prompt_chunk=chunk,
        kv_resident=8 if args.streamed else 0,
        checkpoints=0,
        host_memory=system.memory_limit,
        # Both native checks require complete HugeTLB backing once any arena piece uses it.
        arena_memlock=0 if pool >= ARENA_PIECE else system.memlock,
        hugetlb_pool=pool,
        huge_page=system.huge_page_size or 2 * MIB,
    )
    cfg, _ = setup.open_config(model, options, deterministic=args.case != "share", draft=draft)
    if not cfg.routing_profile or cfg.max_cards != len(devices) or bool(cfg.draft_dir) != bool(draft):
        raise ValueError("unexpected Nano placement")
    return cfg


def _run(model: Path, args: argparse.Namespace, tmp: Path) -> int:
    cfg = _config(model, args.build, args)
    placement = tmp / "placement"
    placement.write_bytes(cfg.routing_profile)
    print("Nano placement SHA256", hashlib.sha256(cfg.routing_profile).hexdigest(), flush=True)
    tests = args.build / "core/tests"
    if args.case == "kl":
        exe = tests / "nemochonk_kl_test"
        refs = [args.reference / _SET, args.reference / _BASE]
        dump = args.dump or tmp / "scores.bin"
        if dump.exists():
            raise ValueError(f"output exists: {dump}")
        cmd = [exe, *refs, model, placement, str(args.cards), str(cfg.arena_huge_pieces), str(args.prefix), dump]
        subprocess.run(cmd, check=True)
        if args.before:
            subprocess.run([exe, "--ab", *refs, args.before, dump], check=True)
            if not filecmp.cmp(args.before, dump, shallow=False):
                raise ValueError("Nano scores changed at matched positions")
        return 0

    env = os.environ | {"NANO_TEST_ARENA_PIECES": str(cfg.arena_huge_pieces)}
    env.pop("NANO_TEST_STREAM", None)
    if args.streamed:
        env["NANO_TEST_STREAM"] = "1"
    mode = [] if args.case == "slots" else [args.case]
    if args.case == "history":
        path = tmp / "tokens"
        lines = (args.reference / _SET).read_text().splitlines()
        ids = [token for line in lines for token in json.loads(line)["tokens"]][:_HISTORY]
        if len(ids) != _HISTORY:
            raise ValueError("not enough Nano history tokens")
        path.write_bytes(struct.pack(f"={_HISTORY}i", *ids))
        mode.insert(0, str(path))
    if args.dflash:
        mode.append(str(args.dflash))
    subprocess.run([tests / "nemochonk_slots", model, placement, str(args.cards), *mode], env=env, check=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Check the Nano files and execute one case from argv (default sys.argv). Return zero only on success.
    Offline verifies inputs without a card. KL scores are diagnostic; --before also requires identical dumps.
    """
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--reference", type=Path, default=_ROOT / "reference")
    p.add_argument("--build", type=Path, default=_ROOT / "build")
    p.add_argument("--cards", type=int, choices=range(1, 9), default=1)
    p.add_argument("--case", choices=("kl", "slots", "mtp", "history", "share", "dflash"), default="kl")
    p.add_argument("--dflash", type=Path, help="pinned DFlash 2 directory")
    p.add_argument("--streamed", action="store_true", help="exercise the host KV bridge in a state test")
    p.add_argument("--prefix", type=int, default=0, help="tokens to consume through the prompt path before scoring")
    p.add_argument("--dump", type=Path, help="write a new KL dump")
    p.add_argument("--before", type=Path, help="require exact agreement with this earlier dump")
    p.add_argument("--offline", action="store_true", help="only verify fixture identities")
    cache = p.add_mutually_exclusive_group()
    cache.add_argument("--write-identities", type=Path, help="save verified file identities during offline preflight")
    cache.add_argument("--identities", type=Path, help="reuse a trusted local identity file")
    args = p.parse_args(argv)
    if args.write_identities and not args.offline:
        p.error("--write-identities requires --offline")
    if args.offline and (args.before or args.dump):
        p.error("--offline does not read or write candidate dumps")
    if args.before and not args.before.is_file():
        p.error("--before must name an existing dump")
    if args.case != "kl" and (args.prefix or args.dump or args.before):
        p.error("--prefix, --dump and --before require --case kl")
    if args.streamed and args.case not in ("slots", "mtp", "dflash"):
        p.error("--streamed requires slots, mtp or dflash")
    if not 0 <= args.prefix < 999:
        p.error("expected 0 to 998 prefix tokens")
    try:
        digests = fixtures.Digests(args.identities)
        model = _verify(args.model, args.reference, digests, args.case, args.dflash)
        if args.offline:
            if args.write_identities:
                with args.write_identities.open("x") as f:
                    json.dump(digests.entries, f)
            print("Nano inputs verified (offline only)")
            return 0
        with tempfile.TemporaryDirectory() as tmp:
            return _run(model, args, Path(tmp))
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        p.exit(1, f"Nano check failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
