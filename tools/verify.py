"""Plan a private quick ABBA comparison offline. Invoke the trusted runner from the candidate checkout.

    ../main/.venv/bin/python -I ../main/tools/verify.py plan --a ../main --model model.gguf --out run

The plan records intent. Only a separate, guarded admission can freeze a resume Comparison.
"""

import argparse
import copy
import fcntl
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import asdict, dataclass, field, replace
from importlib.machinery import PathFinder
from pathlib import Path
from subprocess import PIPE, Popen
from typing import Any, Literal, Protocol, cast

_ROOT = Path(__file__).absolute().parents[1].resolve()
_SOURCES = {
    "protocol": "protocol.py",
    "tools": "tools/__init__.py",
    "engine": "engine/__init__.py",
    "engine.api": "engine/api/__init__.py",
    "engine.api.abi": "engine/api/abi.py",
    "engine.api.interface": "engine/api/interface.py",
    "engine.gguf_files": "engine/gguf_files.py",
    "engine.host": "engine/host.py",
    "engine.memory_plan": "engine/memory_plan.py",
    "engine.models": "engine/models/__init__.py",
    "engine.models.shared": "engine/models/shared/__init__.py",
    "engine.models.shared.banks": "engine/models/shared/banks.py",
    "engine.safetensors": "engine/safetensors.py",
    "tools.verify": "tools/verify.py",
    "tools.check": "tools/check.py",
    "tools.check_child": "tools/check_child.py",
    "tools.check_cases": "tools/check_cases.py",
    "tools.check_ctest": "tools/check_ctest.py",
    "tools.check_long": "tools/check_long.py",
    "tools.check_devices": "tools/check_devices.py",
    "tools.check_evidence": "tools/check_evidence.py",
    "tools.check_metrics": "tools/check_metrics.py",
    "tools.check_coverage": "tools/check_coverage.py",
    "tools.check_pr": "tools/check_pr.py",
    "tools.check_public": "tools/check_public.py",
    "tools.model_fetch": "tools/model_fetch.py",
    "tools.fixtures": "tools/fixtures.py",
    "tools.verify_budget": "tools/verify_budget.py",
    "tools.verify_files": "tools/verify_files.py",
    "tools.verify_final": "tools/verify_final.py",
    "tools.verify_hardware": "tools/verify_hardware.py",
    "tools.verify_history": "tools/verify_history.py",
    "tools.verify_judge": "tools/verify_judge.py",
    "tools.verify_pieces": "tools/verify_pieces.py",
    "tools.verify_probe": "tools/verify_probe.py",
    "tools.verify_metrics": "tools/verify_metrics.py",
    "tools.verify_mock": "tools/verify_mock.py",
    "tools.verify_report": "tools/verify_report.py",
    "tools.verify_resume": "tools/verify_resume.py",
}
_TRACKED = (
    *_SOURCES.values(),
    "tools/verify_worker.py",
    "reference/messages.jsonl",
    "reference/manifest.json",
    "reference/check/long-255k.json",
    "reference/check/prompts-2x240k.json",
    "uv.lock",
)


def _commit(tree: Path, *tracked: str) -> str:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", "--no-optional-locks", "-C", str(tree), *args], text=True).strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != tree:
        raise ValueError("expected checkout root")
    if git("status", "--porcelain", "--untracked-files=normal"):
        raise ValueError(f"dirty checkout: {tree}")
    if tracked:
        entries = git("ls-files", "--stage", "--", *tracked).splitlines()
        regular = {line.split("\t", 1)[1] for line in entries if line.startswith(("100644 ", "100755 "))}
        if regular != set(tracked):
            raise ValueError("linked or untracked runner input")
    return git("rev-parse", "HEAD")


def _check_paths() -> None:
    for name in _TRACKED:
        path = _ROOT / name
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"linked or missing runner input: {name}")
    # Ask the finder directly: importing a child to inspect its origin would first run the package initializer.
    for module, name in _SOURCES.items():
        parent = _ROOT.joinpath(*module.split(".")[:-1])
        spec = PathFinder.find_spec(module, [str(parent)])
        if spec is None or spec.origin != str(_ROOT / name):
            raise ValueError(f"unexpected runner import: {module}")


if not __package__:
    try:
        _check_paths()
        _commit(_ROOT, *_TRACKED)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"invalid runner: {exc}")
    sys.path.insert(0, str(_ROOT))

# Local imports must follow the standalone runner checks.
# ruff: noqa: E402
from engine.gguf_files import shard_paths
from tools import (
    check,
    check_child,
    check_pr,
    fixtures,
    verify_budget,
    verify_final,
    verify_hardware,
    verify_history,
    verify_judge,
    verify_mock,
    verify_pieces,
    verify_probe,
    verify_report,
    verify_resume,
)
from tools.check_devices import Device, device_evidence
from tools.verify_budget import Budget, Case, Setup
from tools.verify_files import (
    create,
    digest,
    draft_cache,
    encode,
    files,
    files_digest,
    mock_host,
    parse,
    publish,
    raw,
    require,
    verified_experts,
)
from tools.verify_resume import Attempt, Boundary, Comparison, Progress, Served, Stream

_SEED = "private copy of the initial scheduler state per leg"
_WARMUP = "one warm-up; settle 10 s after each leg"
_SETUP = Setup("deployed", _SEED, _WARMUP)
_SAME_SETUP = Setup("same-tokens", _SEED, _WARMUP)
_ONE_SLOT_SETUP = Setup("one-slot", _SEED, _WARMUP)
_ONE_CARD_SETUP = Setup("one-card", _SEED, _WARMUP)
_SCENARIOS = (*check.STANDARD, "same-tokens", "long", "long-two", "one-card")
_CASE_REASONS = {
    "short": "quick served regression check",
    "four": "quick served regression check",
    "mixed": "quick served regression check",
    "fixed": "compare wall time at 1% only for matching single-request work",
    "same-tokens": "deterministic configuration; known output divergence is noted",
    "long": "255017-token boundary and long decode",
    "long-two": "near-full capacity with two concurrent requests",
    "one-card": "single-device profile on the selected device",
}
_LONG_FILES = ("check/long-255k.json", "check/prompts-2x240k.json")


def _setup(name: str) -> Setup:
    if name in (*check.QUICK, "long-two"):
        return _SETUP
    if name == "fixed":
        return Setup("fixed", _SEED, _WARMUP)
    if name == "same-tokens":
        return _SAME_SETUP
    if name == "long":
        return _ONE_SLOT_SETUP
    if name == "one-card":
        return _ONE_CARD_SETUP
    raise ValueError(f"unknown scenario {name}")


def _case(name: str, mandatory: bool = True) -> Case:
    """Build one scenario case with its fixed configuration, grouping and reason."""
    return Case(name, _setup(name), mandatory, _CASE_REASONS[name], name in check.QUICK)


def _cases(names: tuple[str, ...], mandatory: frozenset[str]) -> tuple[Case, ...]:
    return tuple(_case(name, name in mandatory) for name in names)


def _select_cases(
    suite: str, claim: str | None, cases: list[str] | None, skips: list[str]
) -> tuple[tuple[str, ...], tuple[str, ...], dict[str, str]]:
    """Return selected scenario names in canonical order, mandatory names and validated skip reasons."""
    wanted: set[str]
    mandatory: set[str]
    if suite == "screen":
        wanted = {"short"}
    elif suite in ("standard", "affected"):
        wanted = set(cast(tuple[str, ...], check.STANDARD))
        if suite == "affected":
            wanted.update(cases or ())
    elif suite == "extended":
        wanted = set(_SCENARIOS)
    elif suite == "investigation":
        if not cases:
            raise ValueError("investigation needs --cases with one or more scenario names")
        wanted = {name.strip() for name in cases if name.strip()}
        if not wanted:
            raise ValueError("investigation needs --cases with one or more scenario names")
    else:
        raise ValueError(f"unknown suite {suite}")
    unknown = sorted(wanted - set(_SCENARIOS))
    if unknown:
        raise ValueError(f"unknown scenario: {', '.join(unknown)}")
    mandatory = set(cast(tuple[str, ...], check.STANDARD)) & wanted
    if claim == "prompt":
        wanted.add("long")
        mandatory.add("long")
    elif claim == "near-full":
        wanted.add("long-two")
        mandatory.add("long-two")
    elif claim == "decode" and not set(check.QUICK) <= wanted:
        raise ValueError("claim decode needs short, four and mixed")
    if suite in ("extended", "affected"):
        mandatory |= wanted
    if suite == "investigation":
        mandatory |= wanted
    skipped: dict[str, str] = {}
    for row in skips:
        name, sep, reason = row.partition("=")
        if not sep or name not in _SCENARIOS or not reason.strip():
            raise ValueError("--skip needs SCENARIO=REASON")
        if name in skipped:
            raise ValueError(f"duplicate skip: {name}")
        skipped[name] = reason.strip()
    wanted -= set(skipped)
    ordered = tuple(name for name in _SCENARIOS if name in wanted)
    if not ordered:
        raise ValueError("no cases selected")
    return ordered, tuple(name for name in ordered if name in mandatory), skipped


_RECHECK = (
    "clean checkouts, runner, model, fixtures, dependencies, toolchain, image and both builds",
    "model profile, draft assets and effective commands; isolated initial cache per leg",
    "visible inventory and mask, ordered physical devices, driver, runtime and executed paths on both arms",
    "production memory plan per device, host offload, KV, draft, checkpoints, ordinary RAM and huge pages",
    "reservation, memory floor, cumulative swap and elapsed limits, prior end state and required GPU tests",
)


@dataclass(frozen=True)
class Selection:
    """Request in visible ordinals, enclosing Level Zero mask, resolved order and saved rows in that order.
    None means unresolved. Driver and runtime are saved observations, never live evidence.
    """

    requested: str
    mask: str | None
    ordinals: tuple[int, ...] | None
    devices: tuple[Device, ...] | None
    driver: str | None
    runtime: str | None


def select(request: str, mask: str | None, description: check.Rec | None) -> Selection:
    """Select auto or one or two comma-separated visible ordinals within the inherited mask.
    A saved device_evidence object must describe the full visible inventory under the same mask.
    Raise ValueError for invalid, unavailable or unsupported selections. Never rewrite the environment.
    """
    if description is not None and mask is None:
        require(type(description.get("affinity_mask")) in (str, type(None)), "invalid affinity mask")
        mask = description.get("affinity_mask")
    if mask is not None:
        entries = mask.split(",")
        require(
            all(re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", entry) for entry in entries) and len(set(entries)) == len(entries),
            "invalid ZE_AFFINITY_MASK",
        )
    order = None
    if request != "auto":
        require(bool(re.fullmatch("[0-9]{1,5}(,[0-9]{1,5})?", request)), "expected one or two visible ordinals")
        order = tuple(map(int, request.split(",")))
        require(len(set(order)) == len(order) and max(order) <= 65535, "invalid or duplicate ordinal")
        if mask is not None:
            require(max(order) < len(mask.split(",")), "ordinal outside ZE_AFFINITY_MASK")
    if description is None:
        return Selection(request, mask, order, None, None, None)

    saved = device_evidence(description)
    require(description.get("affinity_mask") == mask, "saved mask differs from ZE_AFFINITY_MASK")
    rows = saved.observed or ()
    require(bool(rows) and type(description.get("devices")) is list, "expected a nonempty visible inventory")
    require(saved.opened_count in (None, len(rows)), "inconsistent inventory count")
    if mask is not None:
        require(len(rows) <= len(mask.split(",")), "inventory exceeds mask")
    require(all(d.ordinal == i for i, d in enumerate(rows)), "expected consecutive visible ordinals from zero")
    if order is None:
        require(len(rows) <= 2, "select an explicit subset of one or two visible devices")
        order = tuple(range(len(rows)))
    require(max(order) < len(rows), "requested device missing")
    chosen = tuple(rows[i] for i in order)
    require(len({d.family for d in chosen if d.family}) <= 1, "unsupported mixed device families")
    return Selection(request, mask, order, chosen, saved.driver_version, saved.runtime_version)


def _stream(name: str, mode: str, body: check.Body) -> Stream:
    return Stream(name, mode, digest(check.request_bytes(body)))


def _streams(name: str, messages: dict[str, check.Rec], ref_dir: Path) -> tuple[Stream, ...]:
    return tuple(_stream(pid, mode, body) for mode, pid, body in check.scenario_requests(name, messages, ref_dir))


def _cache(inputs: check.Rec) -> tuple[str | None, dict[str, str]]:
    seed = inputs.get("seed")
    seed_files = cast(dict[str, str], inputs.get("seed_files") or {})
    # The reservation can supply the cache even when the offline planner ran elsewhere.
    if seed is None and (inherited := os.environ.get("ENGINE_CACHE_DIR") or os.environ.get("ENGINE_MTP_CACHE_DIR")):
        seed = str(Path(inherited).resolve())
        seed_files = files(Path(seed), inherited=True)
    require(seed is None or bool(seed_files), "empty verification cache")
    return seed, seed_files


@dataclass(frozen=True)
class Plan:
    """Offline inputs, ordered device request, served contracts, budget in seconds and optional local calibration.
    The cases are the budget blocks' cases in order. Keep all fields private.
    """

    input_bytes: bytes
    selection: Selection
    served: Served
    budget: Budget
    contracts: tuple[Served, ...] = ()
    calibration: verify_history.Calibration | None = None
    # Loading history already verifies the local builds. These results never enter offline.json.
    verified_artifacts: bytes | None = field(default=None, compare=False, repr=False)
    seed_identity: str | None = field(default=None, compare=False, repr=False)

    @property
    def inputs(self) -> check.Rec:
        """Fresh copy of the original private settings and identities."""
        return parse(self.input_bytes)

    @property
    def all_served(self) -> tuple[Served, ...]:
        """One served contract per budget block, in block order."""
        return self.contracts or (self.served,)

    @property
    def objective(self) -> str:
        return str(self.inputs.get("objective", "no gain claimed"))

    def serialize(self) -> bytes:
        """Canonical private plan bytes for write-once publication."""
        row: dict[str, Any] = dict(
            version=2,
            kind="offline-quick",
            eligibility="pending",
            recheck=_RECHECK,
            unresolved=("build_a", "build_b", "toolchain", "image", "physical_profile", "floor_gib", "swap_limit"),
            inputs=self.inputs,
            selection=asdict(self.selection),
            served=asdict(self.served),
            budget=asdict(self.budget),
        )
        if len(self.all_served) > 1:
            row["contracts"] = [asdict(contract) for contract in self.all_served]
        if name := self.inputs.get("isolate"):
            grouped = next(
                i for i, block in enumerate(self.budget.blocks, 1) if any(c.workload == name for c in block.cases)
            )
            row["grouping_control"] = dict(
                case=name, grouped=grouped, isolated=len(self.budget.blocks), tolerance=check.SPREAD[name]
            )
        if self.calibration:
            row["history_comparison"] = self.calibration.comparison.plan_id
            row["setup_s"] = self.calibration.setup
        return encode(row)

    @property
    def plan_id(self) -> str:
        """SHA-256 of the canonical private file, distinct from a guarded comparison ID."""
        return digest(self.serialize())

    def admit(
        self, inventory: verify_hardware.Inventory, a: verify_hardware.Arm, b: verify_hardware.Arm
    ) -> verify_hardware.Eligibility:
        """Check the enclosing inventory and both arms under reservation. See verify_hardware.admit for errors."""
        return verify_hardware.admit(self, inventory, a, b)

    def admit_reserved(
        self, guard: verify_probe.Guard, *, prepared: Prepared | None = None
    ) -> verify_hardware.Eligibility:
        """Probe both builds under reservation. Check a trusted preparation or verify inputs from scratch.
        See verify_probe.observe for guard and errors.
        """
        if prepared is None:
            require(_assemble(self.inputs) == self, "offline plan changed")
        if verify_mock.enabled(self.inputs):
            guard()
            return verify_mock.observe(self)
        return verify_probe.observe(self, guard, _commit, prepared=prepared)

    def profile(
        self,
        block: int,
        target: verify_hardware.Target,
        inventory: verify_hardware.Inventory,
        transport: str,
        build: str,
    ) -> verify_budget.Profile:
        """Timing identity for one block's configuration and selected devices."""
        config = self.budget.blocks[block].cases[0].setup.config
        if config == "one-card":
            card = target.cards[0]
            mask = verify_hardware.one_card_mask(target)
            return verify_budget.Profile(
                inventory.host, (card.physical,), inventory.driver, inventory.runtime, mask, transport, build
            )
        return verify_budget.Profile(
            inventory.host,
            tuple(card.physical for card in target.cards),
            inventory.driver,
            inventory.runtime,
            target.mask or "unset",
            transport,
            build,
        )

    def comparison(
        self,
        eligibility: verify_hardware.Eligibility,
        *,
        run_id: str,
        build_a: str,
        build_b: str,
        toolchain: str,
        image: str,
        transport: str,
        build: str,
        limits: str,
        floor_gib: float,
        swap_limit: int,
        prepared: Prepared | None = None,
    ) -> tuple[Comparison, bytes]:
        """Return the planned comparison and its private admission manifest for verify_resume.freeze.

        Supply this plan's fresh eligibility, unique run ID, verified build tree, toolchain and image
        digests, transport and build recipe, policy.json digest, GiB floor and cumulative swap page limit.
        Rebuild with the same ID on resume. Invalid identities raise ValueError.
        """
        require(eligibility.plan_id == self.plan_id, "wrong offline plan")
        require(bool(re.fullmatch("[0-9a-f]{64}", limits)), "expected policy SHA-256")
        draft = eligibility.draft_digest
        require(
            draft is None or (type(draft) is str and bool(re.fullmatch("[0-9a-f]{64}", draft))),
            "invalid draft SHA-256",
        )
        target = eligibility.target
        inventory = target.inventory
        require(verify_hardware.resolve(self, inventory) == target, "different admission target")
        profiles = tuple(
            self.profile(index, target, inventory, transport, build) for index in range(len(self.budget.blocks))
        )
        # Free memory varies between reservations. Only the stable target and fixture identities belong here.
        manifest = encode(dict(version=1, offline_sha256=self.plan_id, target=asdict(target), draft_sha256=draft))
        inputs = self.inputs
        served = self.all_served
        require(len(served) == len(profiles), "missing served contract")
        seed, seed_files = _cache(inputs) if prepared is None else prepared.checked(self)["cache"]
        comparison = Comparison(
            run_id=run_id,
            base=inputs["base"],
            head=inputs["head"],
            runner=inputs["runner"],
            build_a=build_a,
            build_b=build_b,
            toolchain=toolchain,
            dependencies=inputs["dependencies"],
            image=image,
            fixtures=digest(manifest),
            profile=profiles[0],
            cases=tuple(case for block in self.budget.blocks for case in block.cases),
            served=served,
            argv=tuple(inputs["argv"]),
            objective=self.objective,
            limits=limits,
            target=inputs["target"],
            cap=inputs["cap"],
            floor_gib=floor_gib,
            swap_limit=swap_limit,
            profiles=profiles,
            seed=seed,
            seed_files=tuple(sorted(seed_files.items())),
            final=_final_steps(inputs),
        )
        return comparison, manifest

    def make_policy(
        self,
        eligibility: verify_hardware.Eligibility,
        *,
        transport: str,
        build: str,
        simulated: bool = False,
    ) -> bytes:
        """Compile the canonical policy.json bytes this plan's comparison expects."""
        target = eligibility.target
        inputs = self.inputs
        profile = self.profile(0, target, target.inventory, transport, build)
        claim = inputs.get("claim")
        suites = [case.workload for block in self.budget.blocks for case in block.cases]
        row = dict(
            version=1,
            profile=digest(encode(asdict(profile))),
            model=Path(inputs["model"]).name,
            ordinals=list(target.ordinals),
            claim=claim,
            objective=inputs["objective"],
            simulated=simulated or verify_mock.enabled(inputs),
            suites={"cases": suites, "skipped": inputs.get("skips", {})},
            gates=["required-gpu-tests", "fresh-abba", *(["paired-kl"] if inputs.get("rounding") else [])],
            limits={"target": inputs["target"], "cap": inputs["cap"]},
            samples={"blocks": len(self.budget.blocks), "legs": 4 * len(self.budget.blocks)},
            min_gain=inputs.get("min_gain", 0),
            margin=inputs.get("margin", verify_judge.DEFAULT_MARGIN),
            primary=verify_judge.PRIMARY.get(claim or ""),
        )
        if "check" in inputs:
            row["gates"] = ["check.py"]
            row["samples"] = {"adaptive": True, "max_rounds_per_group": 2}
        return encode(row)


def _runner(tree: Path) -> str:
    require(tree == _ROOT, "invoke tools/verify.py from the selected runner checkout")
    _check_paths()
    for module, name in _SOURCES.items():
        source = __file__ if module == "tools.verify" else sys.modules[module].__file__
        require(Path(source or "").resolve() == tree / name, "foreign runner module")
    return _commit(tree, *_TRACKED)


_OBJECTIVES = {
    "no gain claimed",
    "claim decode",
    "claim prompt",
    "claim near-full",
    "developer screen: feedback only",
}


def _final_steps(inputs: check.Rec) -> tuple[str, ...]:
    """Tests to run after the blocks, in order: paired KL if rounding moves, then the CTest edges."""
    if not inputs.get("rounding"):
        return ("edges",)
    return ("kl", "kl-prompt-512", "edges") if inputs.get("claim") == "prompt" else ("kl", "edges")


def _calibration(
    inputs: check.Rec, selection: Selection, cases: tuple[Case, ...], contracts: tuple[Served, ...], verified: check.Rec
) -> verify_history.Calibration | None:
    if not inputs.get("history"):
        return None
    root = Path(inputs["history"])
    saved = parse(raw(root / "offline.json"))
    keys = (
        "base",
        "head",
        "runner",
        "dependencies",
        "profile",
        "model",
        "shards",
        "messages",
        "long",
        "engine_arg",
        "mock_port",
    )
    if encode(saved["selection"]) != encode(asdict(selection)):
        return None
    if any(saved["inputs"].get(key) != inputs.get(key) for key in keys):
        return None
    before = _fingerprint(inputs, [])
    source = verify_history.read(root, mock=verify_mock.enabled(inputs))
    if source is None:
        return None
    old = source.comparison
    verified.update(_artifacts(inputs), identity=before)
    if (
        old.profile.host != verify_probe.host_identity()
        or old.profile.build != ("mock" if verify_mock.enabled(inputs) else "release")
        or not _matches(old, verified)
    ):
        return None
    if old.final != _final_steps(inputs):
        source = replace(source, history=replace(source.history, final=None, suites=()))
    return source.matching(cases, contracts)


def _assemble(inputs: check.Rec) -> Plan:
    for key in ("base", "head", "runner"):
        require(bool(re.fullmatch("[0-9a-f]{40}", inputs[key])), "invalid commit identity")
    require(inputs["runner"] == _runner(Path(inputs["runner_root"])), "runner commit changed")
    require(inputs["dependencies"] == check.sha256(_ROOT / "uv.lock"), "runner dependencies changed")
    require(inputs["profile"] in ("flash-next", "qwen4"), "invalid model profile")
    require(inputs.get("objective") in _OBJECTIVES, "invalid objective")
    require(all(Path(inputs[key]).is_absolute() for key in ("a", "b", "model")), "expected absolute paths")
    require(type(inputs["argv"]) is list and inputs["argv"][:1] == ["plan"], "invalid arguments")
    require(all(type(s) is str for s in inputs["argv"]), "invalid arguments")
    shards = shard_paths(Path(inputs["model"]))
    require(bool(shards) and str(shards[0]) == inputs["model"], "expected first model shard")
    require(type(inputs["shards"]) is list and len(shards) == len(inputs["shards"]), "missing shard identities")
    for sha in (inputs["dependencies"], *inputs["shards"]):
        require(isinstance(sha, str) and bool(re.fullmatch("[0-9a-f]{64}", sha)), "invalid asset digest")
    names = inputs.get("cases", list(check.QUICK))
    require(
        type(names) is list and bool(names) and all(type(name) is str and name in _SCENARIOS for name in names),
        "invalid cases",
    )
    require(
        len(set(names)) == len(names) and names == [name for name in _SCENARIOS if name in set(names)],
        "invalid case order",
    )
    mandatory = inputs.get("mandatory", list(check.QUICK))
    require(type(mandatory) is list and set(mandatory) <= set(names), "invalid mandatory cases")
    cases = _cases(tuple(names), frozenset(mandatory))
    if (isolate := inputs.get("isolate")) is not None:
        require(isolate in check.QUICK, "unknown grouping control")
        grouped = [case for group in verify_budget.groups(cases) if len(group) > 1 for case in group]
        source = next((case for case in grouped if case.workload == isolate), None)
        if source is None:
            raise ValueError(f"--isolate {isolate} must belong to a group of two or more selected cases")
        # The requested control has its own receipt and history key, but exactly the original leg setup.
        cases += (Case(f"isolated:{isolate}", source.setup, True, f"check order/cache effects on {isolate}"),)
    engine_arg = inputs.get("engine_arg", [])
    require(
        type(engine_arg) is list and all(type(flag) is str and flag.strip() for flag in engine_arg),
        "invalid engine arguments",
    )
    long_digests = {name: check.sha256(_ROOT / "reference" / name) for name in _LONG_FILES}
    require(inputs.get("long") == long_digests, "long references changed")
    seed = inputs.get("seed")
    seed_identity = None
    if seed is None:
        require(inputs.get("seed_files") in (None, {}), "unexpected seed files")
    else:
        require(type(seed) is str and Path(seed).is_absolute(), "invalid seed path")
        seed_identity = _seed_identity(Path(seed))
        require(files(Path(seed)) == inputs.get("seed_files"), "seed changed")
    selection = select(inputs["devices"], inputs["mask"], inputs["description"])
    reference = (_ROOT / "reference/messages.jsonl").read_bytes()
    require(digest(reference) == inputs["messages"], "reference messages changed")
    messages: dict[str, check.Rec] = {(row := json.loads(line))["id"]: row for line in reference.splitlines() if line}
    ref_dir = _ROOT / "reference"
    wrapped = [f"--engine-arg={flag}" for flag in engine_arg]
    mock = verify_mock.enabled(inputs)
    if mock:
        require(
            bool(inputs.get("check"))
            or (
                names in (list(check.QUICK), list(check.STANDARD), ["fixed"])
                and not engine_arg
                and not inputs["rounding"]
            ),
            "mock needs quick cases",
        )

    def streams(name: str) -> tuple[Stream, ...]:
        if mock and name in check.STANDARD:
            mode, items = check.quick_requests(name, messages, limit=verify_mock.MockCheck.quick_limit)
            return tuple(_stream(pid, mode, body) for pid, body in items)
        return _streams(name, messages, ref_dir)

    def command(tree: str, config: str) -> tuple[str, ...]:
        if mock:
            return tuple(verify_mock.command(Path(tree), Path(inputs["model"]), int(inputs["mock_port"]), config))
        return tuple(check.server_command(Path(tree), Path(inputs["model"]), 8455, config, wrapped))

    warm = _stream("warm-up", "alone", check.warmup_body())
    contracts = tuple(
        Served(
            command(inputs["a"], group[0].setup.config),
            command(inputs["b"], group[0].setup.config),
            warm,
            tuple(streams(case.scenario) for case in group),
        )
        for group in verify_budget.groups(cases)
    )
    verified: check.Rec = {}
    calibration = _calibration(inputs, selection, cases, contracts, verified)
    plan = _priced(inputs, selection, cases, contracts, calibration)
    return replace(plan, verified_artifacts=encode(verified) if verified else None, seed_identity=seed_identity)


def _priced(
    inputs: check.Rec,
    selection: Selection,
    cases: tuple[Case, ...],
    contracts: tuple[Served, ...],
    calibration: verify_history.Calibration | None,
) -> Plan:
    target, cap = inputs["target"], inputs["cap"]
    require(type(target) is float and (cap is None or type(cap) is float), "invalid budget")
    history = calibration.history if calibration else None
    # Older prebuilt runs include both build checks in the admission time without a per-arm split.
    built: frozenset[verify_budget.Arm] = frozenset(("A", "B")) if history and not history.builds else frozenset()
    budget = verify_budget.plan(
        cases,
        history.profile if history else None,
        history,
        target=target,
        cap=cap,
        elapsed=calibration.setup if calibration else 0,
        built=built,
        final=True,
    )
    if cap is not None and budget.blocks[0].deferred:
        if budget.blocks[0].seconds is None:
            raise ValueError("unknown cost under hard cap: supply matching --history or calibrate without --cap")
        raise ValueError("first block exceeds --cap including setup; increase the limit or choose a smaller suite")
    return Plan(encode(inputs), selection, contracts[0], budget, contracts, calibration)


def load(path: Path, expected_id: str) -> Plan:
    """Read a private offline plan with its separately retained SHA-256 in the original clean runner checkout.
    Reject drift or malformed data with ValueError. I/O errors propagate. Does not admit execution.
    """
    data = raw(path)
    require(digest(data) == expected_id, "offline plan changed")
    try:
        plan = _assemble(parse(data)["inputs"])
        require(plan.serialize() == data, "offline plan does not match its inputs")
        return plan
    except (AttributeError, KeyError, TypeError, OverflowError, RecursionError, subprocess.CalledProcessError) as exc:
        raise ValueError("invalid offline plan") from exc


def _prepare(args: argparse.Namespace, argv: list[str], digests: fixtures.Digests | None = None) -> Plan:
    a, b = args.a.resolve(), args.b.resolve()
    runner = (args.runner or a).resolve()
    revision = _runner(runner)
    base, head = _commit(a), _commit(b)
    model = args.model.absolute()
    shards = shard_paths(model)
    require(bool(shards) and model == shards[0], "expected first model shard")
    description = parse(raw(args.description)) if args.description else None
    mask = os.environ.get("ZE_AFFINITY_MASK")
    # Reject an impossible selection before reading all model shards.
    select(args.devices, mask, description)
    cases_arg = [name for name in args.cases.split(",") if name] if args.cases else None
    options: check.Rec = {}
    require(0 <= args.min_gain < 100 and (not args.min_gain or args.claim), "invalid minimum gain or missing claim")
    require(0 < args.margin < 100, "margin must be between 0 and 100 percent")
    if args.suite == "affected":
        require(not args.cases and not args.check, "affected selects its own cases")
        options["impact"], cases_arg = verify_judge.impact(a, b)
    if args.check:
        require(not (args.history or args.cap or args.isolate or args.cases), "check chooses its own rounds")
        args.suite = "extended"
        options["check"] = dict(
            baselines=args.baselines,
            baseline_key=args.baseline_key,
            vram_cmd=args.vram_cmd,
            qwen4_dflash_dir=args.qwen4_dflash_dir,
            qwen4_mtp_dir=args.qwen4_mtp_dir,
        )
    names, mandatory, skipped = _select_cases(args.suite, args.claim, cases_arg, args.skip)
    if args.check:
        require(not set(skipped).intersection(check.QUICK), "only edges can be skipped")
        # A skipped edge still runs if it decides a claim.
        needed = {"prompt": "long", "near-full": "long-two"}.get(args.claim)
        if needed in skipped:
            names = mandatory = tuple(name for name in _SCENARIOS if name in names or name == needed)
    target = args.target
    if target is None:
        target = {"screen": 240.0, "standard": 900.0, "affected": 1800.0, "extended": 1800.0}.get(args.suite)
        if target is None:
            raise ValueError("investigation needs --target")
    objective = (
        "developer screen: feedback only"
        if args.suite == "screen"
        else f"claim {args.claim}"
        if args.claim
        else "no gain claimed"
    )
    seed = args.seed.resolve() if args.seed else None
    seed_files = files(seed) if seed else None
    require(all(path.is_file() and path.stat().st_size > 0 for path in shards), "missing or empty model shard")
    return _assemble(
        dict(
            argv=argv,
            **options,
            **({"mock_port": args.test_mock_port} if args.test_mock_port else {}),
            a=str(a),
            b=str(b),
            base=base,
            head=head,
            runner_root=str(runner),
            runner=revision,
            objective=objective,
            profile=args.test_profile,
            model=str(model),
            shards=[digests.digest(p.resolve(), p.stat()) if digests else check.sha256(p) for p in shards],
            messages=check.sha256(_ROOT / "reference/messages.jsonl"),
            long={name: check.sha256(_ROOT / "reference" / name) for name in _LONG_FILES},
            dependencies=check.sha256(_ROOT / "uv.lock"),
            devices=args.devices,
            mask=mask,
            description=description,
            target=target,
            cap=args.cap,
            suite=args.suite,
            claim=args.claim,
            min_gain=args.min_gain,
            margin=args.margin,
            rounding=bool(args.rounding),
            skips=skipped,
            cases=list(names),
            mandatory=list(mandatory),
            engine_arg=list(args.engine_arg),
            seed=str(seed) if seed else None,
            seed_files=seed_files,
            history=str(args.history.resolve()) if args.history else None,
            isolate=args.isolate,
        )
    )


class FrozenPolicy(Protocol):
    """Trusted policy output: canonical policy.json bytes, its digest and the comparison objective."""

    @property
    def data(self) -> bytes: ...

    @property
    def sha256(self) -> str: ...

    @property
    def objective(self) -> str: ...


@dataclass(frozen=True, kw_only=True)
class Reservation:
    """Caller-owned exclusive guard with fresh admission, verified builds, toolchain and image hashes,
    transport and build recipe. Supply the compiled policy, preflighted runner and required GPU test result.
    Sample cumulative reservation seconds and swap pages, including prior end checks, against the GiB floor
    and page limit. History is local. Reconcile only a known pending attempt from trusted guard records.
    Finish runs the final tests with logs in the given new directory. A failure raises ValueError or check.Stop.
    Without it they stay "not run".
    """

    eligibility: verify_hardware.Eligibility | None
    build_a: str
    build_b: str
    toolchain: str
    image: str
    transport: str
    build: str
    policy: FrozenPolicy | None
    runner: check.Check
    gpu_passed: bool
    floor_gib: float
    swap_limit: int
    boundary: Callable[[], Boundary]
    history: verify_budget.History | None = None
    reconcile: Callable[[Attempt], tuple[Literal["interrupted", "baseline", "candidate", "guard"], str]] | None = None
    finish: Callable[[Plan, Path], None] | None = None
    prepared: Prepared | None = None


def _admitted(root: Path, offline: Plan, run_id: str, held: Reservation) -> tuple[Comparison, Boundary]:
    require(held.gpu_passed is True, "required GPU tests did not pass")
    return _freeze_live(root, offline, run_id, held)


def _freeze_live(root: Path, offline: Plan, run_id: str, held: Reservation) -> tuple[Comparison, Boundary]:
    eligible = held.eligibility
    if eligible is None:
        raise ValueError("missing guarded admission")
    runner = held.runner
    require(runner.mask == eligible.target.mask == os.environ.get("ZE_AFFINITY_MASK"), "different effective mask")
    mock = verify_mock.enabled(offline.inputs)
    require((held.build == "mock") == mock == runner.mock_backend, "different verification backend")
    require(
        runner.args.test_profile == offline.inputs["profile"] and runner.args.pause == (0 if mock else 10),
        "different quick setup",
    )
    policy = held.policy
    if policy is None:
        raise ValueError("missing frozen policy")
    data = policy.data
    row = parse(data)
    limits = digest(data)
    require(encode(row) == data and policy.sha256 == limits, "invalid policy bytes")
    plan, manifest = offline.comparison(
        eligible,
        run_id=run_id,
        build_a=held.build_a,
        build_b=held.build_b,
        toolchain=held.toolchain,
        image=held.image,
        transport=held.transport,
        build=held.build,
        limits=limits,
        floor_gib=held.floor_gib,
        swap_limit=held.swap_limit,
        prepared=held.prepared,
    )
    require(
        row.get("version") == 1
        and row.get("simulated") is mock
        and row.get("profile") == digest(encode(asdict(plan.profile)))
        and row.get("model") == Path(offline.inputs["model"]).name
        and encode(row.get("ordinals")) == encode(eligible.target.ordinals)
        and policy.objective == plan.objective
        and row.get("claim") == offline.inputs.get("claim")
        and row.get("min_gain", 0) == offline.inputs.get("min_gain", 0)
        and row.get("margin") == offline.inputs.get("margin")
        and all(row.get(key) for key in ("suites", "gates", "limits", "samples")),
        "wrong policy",
    )
    initial = held.boundary()
    path = root / "policy.json"
    frozen = (root / "plan.json").exists(follow_symlinks=False)
    if frozen:
        require(raw(path) == data, "policy changed")
        require(digest(raw(root / "plan.json")) == plan.plan_id, "comparison changed")
        plan = plan.with_budget(root)
        initial.check_host(plan)
    else:
        # Freeze even if the checks used up the cap. Only a frozen comparison can record deferred work.
        initial.check_host(plan)
        require(not any(root.glob("block-*")), "attempt without frozen comparison")
        verify_resume.freeze(root, plan, manifest, policy=data)
    return plan, initial


def _extend_cap(root: Path, tracker: HostGuard, last: verify_budget.Decision, requested: float) -> None:
    plan = verify_history.comparison(root)
    require(plan.swap_limit == tracker.swap_limit and plan.floor_gib == tracker.floor_gib, "comparison changed")
    blocked = "a block has started since the deferral, so the time cap cannot be raised; use resume without --cap"
    require(len(list(root.glob("block-*"))) == last.attempts, blocked)
    state = verify_resume.progress(root, plan, publish=False)
    require(state.pending is None and state.count == last.attempts, blocked)
    prior = tracker.prior
    require(
        prior.elapsed >= max(last.used_s, state.last.elapsed) and prior.pages >= state.last.pages,
        "invalid boundary",
    )
    verify_budget.record(
        root, verify_budget.Decision(state.count, requested, prior.elapsed, requested - prior.elapsed, ())
    )


class _Exhausted(Exception):
    """An earlier reservation used up the time cap. Carries the recorded deferral, or a finished run's progress."""

    def __init__(self, progress: Progress) -> None:
        super().__init__("time cap exhausted")
        self.progress = progress


def _exhausted(
    root: Path, tracker: HostGuard, history: verify_budget.History | None, reconcile_reason: str | None
) -> Progress:
    """Settle a run without time for another reservation, using only its saved records under the run lock."""
    if not (root / "plan.json").exists(follow_symlinks=False):
        raise ValueError("the time cap ran out before the comparison was admitted; make a new plan with a larger --cap")
    plan = verify_history.comparison(root)
    require(plan.swap_limit == tracker.swap_limit and plan.floor_gib == tracker.floor_gib, "comparison changed")
    state = verify_resume.progress(root, plan)
    if state.pending:
        if reconcile_reason is None:
            raise ValueError("unresolved attempt; use --reconcile REASON after a kill")
        verify_resume.finish(root, plan, state.pending, tracker.prior, "interrupted", reason=reconcile_reason.strip())
        state = verify_resume.progress(root, plan)
    return _defer_rest(root, plan, state, tracker.prior, history)


def _check_increase(rows: list[verify_budget.Decision], requested: float) -> None:
    # An earlier increase may have been followed by a failed admission, with no new attempt.
    require(
        any(row.deferred for row in rows),
        "a cap increase requires deferred work; use resume without --cap to record what does not fit",
    )
    limit = rows[-1].cap
    if limit is None:
        raise ValueError("this run has no time cap to raise")
    require(
        math.isfinite(requested) and requested > limit,
        f"the time cap is already {limit:g} seconds; use resume without --cap, or choose a larger total",
    )


def _defer(root: Path, plan: Comparison, state: Progress, current: Boundary, budget: verify_budget.Budget) -> Progress:
    """Record the work that does not fit now and return it with the progress so far."""
    ordered = verify_budget.groups(plan.cases)
    deferred = [
        verify_budget.Deferral(ordered.index(item.cases) + 1, item.deferred, item.seconds)
        for item in budget.blocks
        if item.deferred
    ]
    final = budget.final
    if final and final.deferred:
        deferred.append(verify_budget.Deferral(None, final.deferred, final.seconds))
    cap, used = plan.time_limit, current.elapsed
    verify_budget.record(
        root,
        verify_budget.Decision(state.count, cap, used, None if cap is None else max(0.0, cap - used), tuple(deferred)),
    )
    return Progress(
        state.completed,
        state.count,
        current,
        None,
        budget.uncovered,
        "deferred" if final and final.deferred else "not run",
    )


def _remaining_finals(
    history: verify_budget.History | None, attempts: list[verify_final.Attempt]
) -> verify_budget.History | None:
    # A combined run has no split times. Keep its full estimate rather than guessing a discount.
    if history is None or not history.suites:
        return history
    completed = sum(a.status == "complete" for a in attempts)
    return replace(history, final=sum(history.suites[completed:]))


def _defer_rest(
    root: Path, plan: Comparison, state: Progress, current: Boundary, history: verify_budget.History | None
) -> Progress:
    """Record all outstanding work after the time cap ran out. A finished run has none."""
    attempts = verify_final.read(root, plan.plan_id)
    passed = bool(attempts) and attempts[-1].status == "passed"
    if passed and len(state.completed) == len(verify_budget.groups(plan.cases)):
        return replace(state, final="passed")
    budget = verify_budget.plan(
        plan.cases,
        plan.profile,
        _remaining_finals(history, attempts),
        target=plan.target,
        cap=plan.time_limit,
        elapsed=current.elapsed,
        built=frozenset(("A", "B")),
        completed=state.completed,
        final=not passed,
    )
    return _defer(root, plan, state, current, budget)


def _final_tests(
    root: Path, offline: Plan, plan: Comparison, held: Reservation, state: Progress, *, sample: Callable[[], Boundary]
) -> Progress:
    """Run the outstanding final tests if they fit the cap. Record every attempt and outcome."""
    attempts = verify_final.read(root, plan.plan_id)
    if attempts and attempts[-1].status == "passed":
        return replace(state, final="passed")
    if held.finish is None:
        return state
    start = sample()
    start.check(plan)
    budget = verify_budget.plan(
        plan.cases,
        plan.profile,
        held.history,
        target=plan.target,
        cap=plan.time_limit,
        elapsed=start.elapsed,
        built=frozenset(("A", "B")),
        completed=state.completed,
        final=True,
    )
    if budget.final and budget.final.deferred:
        return _defer(root, plan, state, start, budget)
    directory = verify_final.begin(root, plan.plan_id, start.elapsed)
    try:
        held.finish(offline, directory)
    except (ValueError, OSError, check.Stop) as exc:
        verify_final.finish(directory, plan.plan_id, "failed", str(exc), None)
        raise
    end = sample()
    try:
        end.check(plan)
    except verify_resume.GuardStop as exc:
        verify_final.finish(directory, plan.plan_id, "stopped", str(exc), end.elapsed)
        if not isinstance(exc, verify_resume.CapReached):
            raise
        # Only time ran out. The tests did not fit after all, so a larger explicit cap may repeat them.
        late = verify_budget.Final(end.elapsed - start.elapsed, start.elapsed, "hard cap")
        return _defer(root, plan, state, end, replace(budget, final=late))
    verify_final.finish(directory, plan.plan_id, "passed", "", end.elapsed)
    return replace(state, last=end, final="passed")


def execute_plan(
    root: Path,
    expected_id: str,
    run_id: str,
    reserve: Callable[[Plan], AbstractContextManager[Reservation]],
) -> Progress:
    """Load private offline.json by independent digest. Run or recover every planned ABBA block, then the final tests.

    Supply an absolute run directory. Reuse the unique run ID on restart. Each reserve call must acquire
    exclusive access, recheck inputs and builds, admit the plan, isolate leg seeds and enforce continuous
    guards through cleanup. Return receipt progress only, never a verdict. Work beyond the time cap returns
    as deferred. Unknown interruptions and drift raise ValueError. Candidate failures, reservation, runner and I/O
    errors propagate.
    """
    require(root.is_absolute(), "expected an absolute run directory")
    offline = load(root / "offline.json", expected_id)
    require("check" not in offline.inputs, "use piece for a check")
    with reserve(offline) as held:
        plan, initial = _admitted(root, offline, run_id, held)
        state = verify_resume.progress(root, plan)
        require(initial.elapsed >= state.last.elapsed and initial.pages >= state.last.pages, "guard totals reset")
        if pending := state.pending:
            if held.reconcile is None:
                raise ValueError("unresolved attempt")
            kind, reason = held.reconcile(pending)
            require(
                kind in ("interrupted", "baseline", "candidate", "guard") and bool(reason.strip()),
                "unknown interruption",
            )
            verify_resume.finish(root, plan, pending, initial, kind, reason=reason)
            state = verify_resume.progress(root, plan)

        def sample() -> Boundary:
            current = held.boundary()
            require(current.elapsed >= initial.elapsed and current.pages >= initial.pages, "guard totals reset")
            return current

        optional: tuple[Case, ...] = ()
        for block, cases in enumerate(verify_budget.groups(plan.cases), 1):
            if cases in state.completed:
                continue
            try:
                state = verify_resume.run_block(root, plan, block, held.runner, sample, history=held.history)
            except verify_resume.Deferred as stop:
                state = _defer(root, plan, state, stop.current, stop.budget)
                if any(case.mandatory for case in state.deferred) or state.final == "deferred":
                    return state
                # Leaving out optional work does not excuse the rest.
                optional = state.deferred
            except verify_resume.CapReached:
                # Time ran out before this block or inside it. A partial attempt is saved but does not count.
                current = sample()
                current.check_host(plan)
                state = verify_resume.progress(root, plan)
                return _defer_rest(root, plan, state, current, held.history)
        try:
            state = _final_tests(root, offline, plan, held, state, sample=sample)
        except verify_resume.CapReached:
            return _defer_rest(root, plan, state, sample(), held.history)
        return replace(state, deferred=state.deferred or optional)
    raise ValueError("reservation suppressed execution failure")


class _BytesPolicy:
    def __init__(self, data: bytes, objective: str) -> None:
        self.data = data
        self.objective = objective

    @property
    def sha256(self) -> str:
        return digest(self.data)


def _available_gib() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / (1 << 20)
    raise ValueError("missing MemAvailable")


def _swap_pages() -> int:
    for line in Path("/proc/vmstat").read_text().splitlines():
        if line.startswith("pswpout "):
            return int(line.split()[1])
    raise ValueError("missing pswpout")


@dataclass
class HostGuard:
    """Portable host reservation guard: a MemAvailable floor and a cumulative swap-page limit."""

    floor_gib: float
    swap_limit: int
    started_ns: int
    started_pages: int
    prior: Boundary
    simulated: bool = False

    @classmethod
    def start(cls, floor_gib: float, swap_limit: int, inputs: check.Rec | None = None) -> HostGuard:
        """Start accounting at the current host counters. Only matching mock inputs select test samples."""
        require(floor_gib > 0 and swap_limit >= 0, "invalid host guard")
        simulated = verify_mock.enabled(inputs or {})
        started = time.monotonic_ns()
        pages = mock_host()[0] if simulated else _swap_pages()
        return cls(floor_gib, swap_limit, started, pages, Boundary(True, 0, 0), simulated)

    def guard(self) -> int:
        pages, available = mock_host() if self.simulated else (_swap_pages(), _available_gib())
        if available < self.floor_gib:
            raise ValueError("host memory floor")
        if not 0 <= pages - self.started_pages <= self.swap_limit - self.prior.pages:
            raise ValueError("host swap limit")
        return int(self.floor_gib * (1 << 30))

    def boundary(self) -> Boundary:
        elapsed = (time.monotonic_ns() - self.started_ns) / 1e9
        current, available = mock_host() if self.simulated else (_swap_pages(), _available_gib())
        pages = current - self.started_pages
        require(elapsed >= 0 and pages >= 0, "guard totals reset")
        eligible = available >= self.floor_gib and pages <= self.swap_limit - self.prior.pages
        return Boundary(eligible, self.prior.elapsed + elapsed, self.prior.pages + pages)


def _recover_reservation(directory: Path, tracker: HostGuard) -> Boundary:
    start = parse(raw(directory / "start.json"))
    require(start.get("host") == verify_probe.host_identity(), "cannot recover reservation on a different host or boot")
    pages = start.get("pswpout")
    if type(pages) is not int or not 0 <= pages <= tracker.started_pages:
        raise ValueError("reservation swap counter reset")
    now = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    detection = directory / "detected.json"
    stop_pages = tracker.started_pages
    if detection.exists(follow_symlinks=False):
        observed = parse(raw(detection))
        detected = observed.get("boot_ns")
        if type(detected) is not int or not 0 <= detected <= now:
            raise ValueError("invalid reservation stop time")
        now = detected
        if "piece" in start:
            stop_pages = observed.get("pswpout")
            require(type(stop_pages) is int and pages <= stop_pages <= tracker.started_pages, "invalid stop counter")
    elapsed = 0.0
    total = 0
    checkpoints = [start, *(parse(raw(path)) for path in directory.glob("sample-*.json"))]
    for row in checkpoints:
        then = row.get("boot_ns")
        if type(then) is not int or not 0 <= then <= now:
            raise ValueError("reservation clock reset")
        try:
            boundary = Boundary(**row["boundary"])
        except (KeyError, TypeError) as exc:
            raise ValueError("invalid reservation checkpoint") from exc
        boundary.check_totals(tracker.swap_limit, None)
        elapsed = max(elapsed, boundary.elapsed + (now - then) / 1e9)
        total = max(total, boundary.pages)
    charged = start["boundary"]["pages"] + stop_pages - pages
    require(charged >= total, "reservation swap counter reset")
    if not detection.exists(follow_symlinks=False) and charged > tracker.swap_limit:
        raise ValueError("total swap exceeds the limit; start a new check")
    return Boundary(False, elapsed, charged)


@contextmanager
def _standalone_guard(
    root: Path,
    floor_gib: float,
    swap_limit: int,
    cap: float | None,
    reconcile_reason: str | None,
    *,
    lock_fd: int,
    resume_cap: float | None,
    history: verify_budget.History | None,
    build_ns: int,
    piece: check.Rec | None = None,
    started: tuple[int, HostGuard],
) -> Generator[tuple[HostGuard, Callable[[], Boundary], Path]]:
    # Include the cost of cleanup and interruptions outside the leg boundaries.
    # Matching timing history verifies both builds during load, before opening the accounting log.
    boot_ns, tracker = started
    boot_ns -= build_ns
    tracker.started_ns -= build_ns
    rows = verify_budget.decisions(root)
    if resume_cap is not None:
        _check_increase(rows, resume_cap)
        cap = resume_cap
    elif rows:
        cap = rows[-1].cap
    if reconcile_reason is not None:
        require(bool(reconcile_reason.strip()), "empty reconciliation reason")
    count = len(list(root.glob("reservation-*")))
    if count:
        previous = root / f"reservation-{count}"
        require(previous.is_dir() and not previous.is_symlink(), "invalid reservation directory")
        require(("piece" in parse(raw(previous / "start.json"))) == (piece is not None), "different execution mode")
        end = previous / "end.json"
        recovering = piece is not None and not (previous / "piece.seal").exists(follow_symlinks=False)
        if recovering:
            require(bool(reconcile_reason), "unresolved piece")
            if not (previous / "piece.json").exists(follow_symlinks=False):
                verify_pieces.record(previous, "", "interrupted", str(reconcile_reason))
        if end.exists(follow_symlinks=False):
            if piece is None:
                prior, _ = verify_resume.read_standalone_end(end)
            else:
                prior = Boundary(**parse(raw(end)))
            if recovering:
                for path in (previous / "start.json", *previous.glob("sample-*.json")):
                    sample_row = Boundary(**parse(raw(path))["boundary"])
                    sample_row.check_totals(swap_limit, None)
                    require(
                        prior.elapsed >= sample_row.elapsed and prior.pages >= sample_row.pages, "piece totals reset"
                    )
        else:
            require(reconcile_reason is not None, "reservation missing end.json; use --reconcile REASON after a kill")
            prior = _recover_reservation(previous, tracker)
            row = asdict(prior)
            if piece is None:
                row["recovered"] = True
            publish(end, encode(row))
        prior.check_totals(swap_limit, resume_cap)
        if recovering:
            verify_pieces.seal(previous, interruption=reconcile_reason)
        tracker.prior = prior
        if cap is not None and prior.elapsed >= cap:
            require(resume_cap is None, "the larger cap does not cover the time already used")
            raise _Exhausted(_exhausted(root, tracker, history, reconcile_reason))
    else:
        require(not any(root.glob("block-*")), "missing reservation accounting")
    if resume_cap is not None:
        # Admission and GPU tests spend time even when they fail or the process is killed.
        _extend_cap(root, tracker, rows[-1], resume_cap)
    directory = root / f"reservation-{count + 1}"
    start = dict(
        host=verify_probe.host_identity(),
        boot_ns=boot_ns,
        pswpout=tracker.started_pages,
        boundary=asdict(tracker.prior),
    )
    if piece is not None:
        start["piece"] = piece
    create(directory, "start.json", encode(start))
    samples = 0

    def sample() -> Boundary:
        nonlocal samples
        stamp = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
        boundary = tracker.boundary()
        samples += 1
        publish(directory / f"sample-{samples}.json", encode(dict(boot_ns=stamp, boundary=asdict(boundary))))
        return boundary

    # Inheriting the lock prevents a fast resume from racing the observer's final timestamp.
    observer = "mock-piece" if tracker.simulated else "piece"
    with (
        check_child.worker_lock.set(lock_fd),
        Popen(
            [sys.executable, "-I", "-S", _ROOT / "tools/verify_files.py", directory, *([observer] if piece else [])],
            stdin=PIPE,
            pass_fds=(lock_fd,),
            start_new_session=True,
        ),
    ):
        try:
            tracker.guard()
            yield tracker, sample, directory
        except BaseException as exc:
            if piece and not (directory / "piece.json").exists(follow_symlinks=False):
                interrupted = isinstance(exc, (KeyboardInterrupt, SystemExit, check.PortBusy))
                if piece.get("check"):
                    # Admission and blocked checks can be retried. A verdict against either arm stands.
                    interrupted = isinstance(exc, check.Blocked) or not isinstance(
                        exc, (check.Stop, verify_hardware.CapacityRegression)
                    )
                status = "interrupted" if interrupted else "failed"
                verify_pieces.record(directory, "", status, f"{type(exc).__name__}: {exc}")
            raise
        finally:
            end_boundary = tracker.boundary()
            publish(directory / "end.json", encode(asdict(end_boundary)))
            if piece and (directory / "piece.json").exists(follow_symlinks=False):
                # A guard can trip between the last sample and the final accounting write.
                blocked = piece.get("check") and not end_boundary.eligible
                verify_pieces.seal(directory, interruption="host guard" if blocked else None)
        if piece is None:
            # Reject a late guard failure without replacing any failure from the work itself.
            end_boundary.check_totals(swap_limit, None)
            if not end_boundary.eligible:
                raise verify_resume.GuardStop("ineligible host boundary")


def _build_files(tree: Path, *, mock: bool = False) -> tuple[Path, ...]:
    build = tree / "build"
    require(build.is_dir() and not build.is_symlink(), "missing build directory")
    require((tree / ".venv/bin/python").is_file(), "missing checkout environment")
    # CMake links libengine.so to one CPU variant. Hash the selected bytes and every selectable variant.
    core = build / "core"
    libraries = list(core.glob("libengine*.so"))
    require(bool(libraries) or mock, "missing engine library")
    tests = (path for path in (core / "tests").iterdir() if path.is_file() and os.access(path, os.X_OK))
    kernels = (path for path in (build / "kernels").rglob("*") if path.suffix in {".bin", ".spv", ".options"})
    paths = (*libraries, *tests, *kernels)
    for path in paths:
        require(path.is_file() and path.resolve().is_relative_to(build.resolve()), "invalid build artifact")
    return paths


def _build_digest(tree: Path, *, mock: bool = False) -> str:
    return files_digest(
        {path.relative_to(tree / "build").as_posix(): check.sha256(path) for path in _build_files(tree, mock=mock)}
    )


def _tool_version(command: list[str]) -> str:
    try:
        out = subprocess.check_output(command, text=True, stderr=subprocess.STDOUT)
    except OSError, subprocess.CalledProcessError:
        return "missing"
    return out.splitlines()[0].strip() if out.splitlines() else "missing"


def _toolchain_digest() -> str:
    return digest(
        encode(
            {
                "python": platform.python_version(),
                "cmake": _tool_version(["cmake", "--version"]),
                "ninja": _tool_version(["ninja", "--version"]),
                "cxx": _tool_version(["c++", "--version"]),
                "ocloc": _tool_version(["ocloc", "--version"]),
            }
        )
    )


def _image_digest() -> str:
    return digest(
        encode(
            {
                "os": platform.system(),
                "release": platform.release(),
                "machine": platform.machine(),
                "container": os.environ.get("C0VEN_VERIFY_IMAGE", "host"),
            }
        )
    )


def _check_args(
    offline: Plan, out: Path, target: verify_hardware.Target | None, floor_gib: float
) -> argparse.Namespace:
    inputs = offline.inputs
    skips = [f"{name}={reason}" for name, reason in sorted(inputs.get("skips", {}).items())]
    options = inputs.get("check", {})
    return argparse.Namespace(
        a=Path(inputs["a"]),
        out=out,
        model=Path(inputs["model"]),
        devices=len(target.cards) if target else 0,
        test_profile=inputs["profile"],
        skip=skips,
        engine_arg=list(inputs.get("engine_arg", [])),
        baseline_key=("mock:" if verify_mock.enabled(inputs) else "") + options.get("baseline_key", ""),
        claim=inputs.get("claim"),
        min_gain=inputs.get("min_gain", 0),
        margin=inputs.get("margin", verify_judge.DEFAULT_MARGIN),
        rounding=bool(inputs.get("rounding")),
        baselines=Path(options["baselines"]) if options.get("baselines") else None,
        port=int(inputs.get("mock_port", 8455)),
        mem_floor=floor_gib,
        pause=0 if verify_mock.enabled(inputs) else 10,
        qwen4_dflash_dir=options.get("qwen4_dflash_dir"),
        qwen4_mtp_dir=options.get("qwen4_mtp_dir"),
        no_served=False,
        identities=None,
        fixture_manifest=None,
        fixture_root=None,
        fixture_case=None,
        vram_cmd=options.get("vram_cmd"),
    )


@contextmanager
def _locked(path: Path) -> Generator[int]:
    with path.open("a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield handle.fileno()
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _final_suite(runner: check.Check, step: str) -> None:
    if step == "edges":
        runner.ctest(step, ["-R", check.QWEN4_EDGE_TESTS if runner.qwen4 else check.EDGE_TESTS])
    else:
        runner.kl_ab(prompt=512 if step == "kl-prompt-512" else 0)


def run_final_tests(out: Path, runner: check.Check, plan: Plan) -> None:
    """Run the paired numerical and CTest edges required by the plan with logs in `out`. Failure raises ValueError."""
    runner = copy.copy(runner)
    runner.out = out
    try:
        for step in _final_steps(plan.inputs):
            _final_suite(runner, step)
    except (check.Stop, OSError) as exc:
        raise ValueError(f"required final tests failed: {exc}") from exc


def _artifacts(inputs: check.Rec) -> check.Rec:
    started = time.monotonic_ns()
    mock = verify_mock.enabled(inputs)
    build_a = _build_digest(Path(inputs["a"]), mock=mock)
    middle = time.monotonic_ns()
    build_b = _build_digest(Path(inputs["b"]), mock=mock)
    finished = time.monotonic_ns()
    return dict(
        build_a=build_a,
        build_b=build_b,
        toolchain=_toolchain_digest(),
        image=_image_digest(),
        cache=_cache(inputs),
        build_ns=finished - started,
        seconds={"A": (middle - started) / 1e9, "B": (finished - middle) / 1e9},
    )


def _matches(old: Comparison, verified: check.Rec) -> bool:
    return (old.build_a, old.build_b, old.toolchain, old.image) == (
        verified["build_a"],
        verified["build_b"],
        verified["toolchain"],
        verified["image"],
    ) and dict(old.seed_files) == verified["cache"][1]


def _identity(path: Path) -> tuple[str, int, int, int, int, int]:
    info = path.stat()
    return str(path.resolve()), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _seed_identity(seed: Path) -> str:
    return digest(encode({str(p): _identity(p) for p in seed.rglob("*") if not p.is_dir()}))


def _fingerprint(inputs: check.Rec, extra: list[str], drafts: dict[str, str | None] | None = None) -> str:
    """Check membership as well as inode metadata: adding a kernel or an encoder answer changes the run."""
    a, b, model = (Path(inputs[key]) for key in ("a", "b", "model"))
    paths = set(shard_paths(model))
    paths.update(Path(name) for name in extra)
    paths.update(_ROOT / name for name in _TRACKED)
    for tree in (a, b):
        paths.update(_build_files(tree, mock=verify_mock.enabled(inputs)))
        if (tree / "build/CMakeCache.txt").exists():
            paths.add(tree / "build/CMakeCache.txt")
        paths.add(tree / ".venv/bin/python")
    directories = {b / "reference", Path(os.environ.get("FLASH_REF_DIR", b / "reference"))}
    directories.update(Path(d) for d in (drafts or {}).values() if d and Path(d) != model)
    for key in ("history", "seed"):
        if inputs.get(key):
            directories.add(Path(inputs[key]))
    inherited = os.getenv("ENGINE_CACHE_DIR") or os.getenv("ENGINE_MTP_CACHE_DIR")
    if inherited and not inputs.get("seed"):
        directories.add(Path(inherited))
    for directory in directories:
        paths.update(path for path in directory.rglob("*") if not path.is_dir())
    tools = {name: shutil.which(name) for name in ("cmake", "ninja", "c++", "ocloc", "ctest")}
    paths.update(Path(name) for name in tools.values() if name)
    env = {key: value for key, value in os.environ.items() if key.startswith(("FLASH_", "QWEN4_"))}
    for key in (
        "CHECK_MODEL",
        "ENGINE_CACHE_DIR",
        "ENGINE_MTP_CACHE_DIR",
        "C0VEN_VERIFY_IMAGE",
        "ENGINE_UNLOCKED_ARENA",
    ):
        env[key] = os.environ.get(key, "")
    return digest(
        encode(
            dict(
                host=verify_probe.host_identity(),
                python=platform.python_version(),
                env=env,
                paths={str(p): _identity(p) for p in paths},
            )
        )
    )


@dataclass(frozen=True)
class Prepared:
    """Private CPU results for one loaded plan. A separate process must receive the digest independently.
    No live device observation or authorization is retained. Recheck before each use.
    """

    data: bytes
    sha256: str

    def restore(self, offline: Path) -> Plan:
        """Reopen the bound offline.json in a worker without repeating preflight, hashes or history replay.
        Supply the original path and a separately trusted preparation digest. Drift raises ValueError or OSError.
        """
        require(digest(self.data) == self.sha256, "preparation changed")
        row = parse(self.data)
        data = raw(offline)
        require(digest(data) == row["plan"], "offline plan changed")
        saved = parse(data)
        inputs = saved["inputs"]
        require(_runner(Path(inputs["runner_root"])) == inputs["runner"], "runner commit changed")
        selection = select(inputs["devices"], inputs["mask"], inputs["description"])
        contracts = tuple(verify_history.served(s) for s in saved.get("contracts", [saved["served"]]))
        budget = saved["budget"]
        for block in budget["blocks"]:
            block["cases"] = tuple(Case(**(case | {"setup": Setup(**case["setup"])})) for case in block["cases"])
            block["legs"] = tuple(verify_budget.Leg(**leg) if leg else None for leg in block["legs"])
            block["builds"] = tuple(tuple(pair) for pair in block["builds"])
        budget["blocks"] = tuple(verify_budget.Block(**block) for block in budget["blocks"])
        if budget["final"]:
            budget["final"] = verify_budget.Final(**budget["final"])
        history = row["history"]
        calibration = verify_history.Calibration.restore(Path(inputs["history"]), history) if history else None
        plan = Plan(encode(inputs), selection, contracts[0], Budget(**budget), contracts, calibration)
        self.checked(plan)
        return plan

    def checked(self, plan: Plan) -> check.Rec:
        """Return a fresh copy after cheap identity checks. Raise ValueError or OSError on drift."""
        require(digest(self.data) == self.sha256, "preparation changed")
        row = parse(self.data)
        require(row["plan"] == plan.plan_id, "prepared for a different plan")
        require(
            _fingerprint(plan.inputs, row["extra"], row["model"]["drafts"]) == row["identity"],
            "prepared inputs changed",
        )
        return row


def prepare(offline: Plan, directory: Path, floor_gib: float, *, digests: fixtures.Digests | None = None) -> Prepared:
    """Preflight a freshly loaded plan from B without device access. Use a private output directory.
    Reuse trusted local planning digests when supplied. Return input identities, not admission.
    Invalid inputs raise check.Stop, ValueError or OSError.
    """
    started = time.monotonic_ns()
    inputs = offline.inputs
    b = Path(inputs["b"])
    require(Path.cwd().resolve() == b, "run from the candidate checkout")
    before = _fingerprint(inputs, [])
    if seed := inputs.get("seed"):
        require(_seed_identity(Path(seed)) == offline.seed_identity, "seed changed since loading")
    if offline.verified_artifacts:
        artifacts = parse(offline.verified_artifacts)
        require(artifacts.pop("identity") == before, "inputs changed after history verification")
    else:
        artifacts = _artifacts(inputs)
    runner_type = verify_mock.MockCheck if verify_mock.enabled(inputs) else check.Check
    runner = runner_type(_check_args(offline, directory, None, floor_gib))
    if digests is None:
        runner.preflight()
    else:
        runner.preflight(digests)
    state = runner.preflight_state()
    drafts = {tree: config["configured_draft_path"] for tree, config in state["configured"].items()}
    model = verify_probe.model_identity(offline, drafts, runner.input_digests)
    if offline.calibration:
        require(_matches(offline.calibration.comparison, artifacts), "build or cache differs from timing history")
    extra = sorted(runner.input_digests.entries)
    source, manifest = artifacts["cache"]
    experts = {
        str(Path(source) / key): (_identity(Path(source) / key)[1:], sha)
        for key, sha in manifest.items()
        if draft_cache(key)
    }
    identity = _fingerprint(inputs, extra, drafts)
    for path, entry in runner.input_digests.entries.items():
        require(
            cast(check.Rec, entry)["identity"] == list(_identity(Path(path))[1:]), "asset changed during preparation"
        )
    require(before == _fingerprint(inputs, []), "inputs changed during preparation")
    data = encode(
        dict(
            plan=offline.plan_id,
            identity=identity,
            extra=extra,
            preflight=state,
            experts=experts,
            model=model,
            history=offline.calibration.snapshot() if offline.calibration else None,
            preparation_ns=time.monotonic_ns() - started + (artifacts["build_ns"] if offline.verified_artifacts else 0),
            **artifacts,
        )
    )
    return Prepared(data, digest(data))


def _standalone_gpu(directory: Path, offline: Plan, status: str, reason: str = "") -> None:
    # Standalone runs have no piece seal. The GPU tests can fail before admission is published.
    row = dict(status=status, reason=reason, start=digest(raw(directory / "start.json")), offline=offline.plan_id)
    publish(directory / "gpu-tests.json", encode(dict(row, sha256=digest(encode(row)))))


@contextmanager
def _standalone_run(
    root: Path,
    offline: Plan,
    *,
    floor_gib: float,
    swap_limit: int,
    reconcile_reason: str | None,
    resume_cap: float | None,
) -> Generator[Reservation]:
    with (
        _locked(root / ".lock") as lock_fd,
        _standalone_guard(
            root,
            floor_gib,
            swap_limit,
            offline.inputs["cap"],
            reconcile_reason,
            lock_fd=lock_fd,
            resume_cap=resume_cap,
            history=offline.calibration.history if offline.calibration else None,
            build_ns=parse(offline.verified_artifacts)["build_ns"] if offline.verified_artifacts else 0,
            started=(
                time.clock_gettime_ns(time.CLOCK_BOOTTIME),
                HostGuard.start(floor_gib, swap_limit, offline.inputs),
            ),
        ) as held,
    ):
        tracker, sample, directory = held
        try:
            prepared = prepare(offline, directory, floor_gib)
        except check.Stop as exc:
            _standalone_gpu(directory, offline, "failed", str(exc))
            raise ValueError(f"required GPU tests failed: {exc}") from exc
        with _standalone_reservation(
            offline, prepared, tracker, sample, directory, reconcile_reason=reconcile_reason
        ) as reservation:
            yield reservation


@contextmanager
def _standalone_reservation(
    offline: Plan,
    prepared: Prepared,
    tracker: HostGuard,
    sample: Callable[[], Boundary],
    directory: Path,
    *,
    reconcile_reason: str | None,
    run_gpu: bool = True,
) -> Generator[Reservation]:
    floor_gib, swap_limit = tracker.floor_gib, tracker.swap_limit
    eligible = offline.admit_reserved(tracker.guard, prepared=prepared)
    target = eligible.target
    transport = "staged" if all(card.host_flag_polling for card in target.cards) else "peer"
    build = "mock" if verify_mock.enabled(offline.inputs) else "release"
    calibration = offline.calibration
    if calibration:
        require(
            calibration.target == encode(asdict(target))
            and calibration.draft == eligible.draft_digest
            and calibration.history.profile == offline.profile(0, target, target.inventory, transport, build),
            "live hardware or draft differs from timing history",
        )
    previous_mask = os.environ.get("ZE_AFFINITY_MASK")
    if target.mask is not None:
        os.environ["ZE_AFFINITY_MASK"] = target.mask
    try:
        saved = prepared.checked(offline)
        # CTest refuses to reuse a result file, so each reservation keeps its own GPU test logs.
        runner_type = verify_mock.MockCheck if verify_mock.enabled(offline.inputs) else check.Check
        runner = runner_type(_check_args(offline, directory, target, floor_gib))
        runner.use_preflight(saved["preflight"])
        runner.key["selection"] = digest(
            encode([asdict(target), eligible.draft_digest, saved["cache"], saved["build_a"]])
        )
        if run_gpu:
            try:
                runner.step2()
            except check.Stop as exc:
                _standalone_gpu(directory, offline, "failed", str(exc))
                raise ValueError(f"required GPU tests failed: {exc}") from exc
            _standalone_gpu(directory, offline, "passed")
        runner.build_seconds = saved["seconds"]
        data = offline.make_policy(eligible, transport=transport, build=build)
        data = encode(dict(parse(data), impact=runner.impact, paired=runner.paired))
        reconcile: Callable[[Attempt], tuple[Literal["interrupted", "candidate", "guard"], str]] | None = None
        if reconcile_reason is not None:
            reason = reconcile_reason.strip()

            def interrupted(_attempt: Attempt) -> tuple[Literal["interrupted", "candidate", "guard"], str]:
                return ("interrupted", reason)

            reconcile = interrupted
        yield Reservation(
            eligibility=eligible,
            build_a=saved["build_a"],
            build_b=saved["build_b"],
            toolchain=saved["toolchain"],
            image=saved["image"],
            prepared=prepared,
            transport=transport,
            build=build,
            policy=_BytesPolicy(data, offline.objective),
            runner=runner,
            gpu_passed=run_gpu,
            floor_gib=floor_gib,
            swap_limit=swap_limit,
            boundary=sample,
            history=calibration.history if calibration else None,
            reconcile=reconcile,
            finish=lambda plan, out: run_final_tests(out, runner, plan),
        )
    finally:
        if previous_mask is None:
            os.environ.pop("ZE_AFFINITY_MASK", None)
        else:
            os.environ["ZE_AFFINITY_MASK"] = previous_mask


def _pieces(plan: Plan) -> tuple[str, ...]:
    gpu = ("gpu", "matvec") if plan.inputs["profile"] == "qwen4" else ("gpu",)
    blocks = tuple(f"block:{index}" for index in range(1, len(plan.budget.blocks) + 1))
    return (*gpu, *blocks, *_final_steps(plan.inputs))


def _next_piece(root: Path, offline: Plan, journal: verify_pieces.Journal) -> str | None:
    if offline.inputs.get("check"):
        if (root / "plan.json").exists():
            verify_resume.check_replay(root, verify_history.comparison(root))
        return verify_pieces.check_next(journal)
    done = set(journal.done)
    if (root / "plan.json").exists(follow_symlinks=False):
        plan = verify_history.comparison(root)
        state = verify_resume.progress(root, plan)
        for index, group in enumerate(verify_budget.groups(plan.cases), 1):
            name = f"block:{index}"
            if group in state.completed:
                require(name in done or name == journal.unresolved, "missing block piece")
            elif group[0].mandatory or name not in journal.skipped:
                require(name not in done, "missing block evidence")
        attempts = verify_final.read(root, plan.plan_id)
        if attempts:
            require(attempts[-1].status != "failed", "failed final tests")
            if attempts[-1].status == "passed":
                require(plan.final[-1] in done or plan.final[-1] == journal.unresolved, "missing final piece evidence")
        if plan.final[-1] in journal.done:
            require(bool(attempts) and attempts[-1].status == "passed", "missing final outcome")
    names = _pieces(offline)
    require(done == set(names[: len(done)]), "out-of-order piece evidence")
    upcoming = names[len(done)] if len(done) < len(names) else None
    require(journal.unresolved in (None, upcoming), "unexpected interrupted piece")
    return upcoming


def next_piece(root: Path, prepared: Prepared, *, reconcile_reason: str | None = None) -> str | None:
    """Outside a hold, return the next required worker name or None after completion. Use an absolute run directory.
    Supply a reason only after confirming an interrupted worker. Replay may finish publishing an intact receipt.
    Failed evidence or drift raises ValueError; I/O errors propagate.
    """
    require(root.is_absolute(), "expected an absolute run directory")
    with _locked(root / ".lock"):
        offline = prepared.restore(root / "offline.json")
        if offline.inputs.get("check"):
            verify_report.write(root)
            runner_type = verify_mock.MockCheck if verify_mock.enabled(offline.inputs) else check.Check
            runner = runner_type(_check_args(offline, root, None, 0))
            verify_pieces.report_check(runner, verify_pieces.for_report(root, prepared.sha256))
        journal = verify_pieces.read(root, prepared.sha256, reconcile=reconcile_reason)
        with verified_experts(prepared.checked(offline)["experts"]):
            return _next_piece(root, offline, journal)


def _piece_suite(root: Path, plan: Comparison, held: Reservation, name: str, start: Boundary) -> None:
    runner = held.runner
    directory = runner.out
    runner.out = directory / "suite"
    runner.out.mkdir(mode=0o700)
    attempt = None
    if name in plan.final:
        attempt = verify_final.begin(root, plan.plan_id, start.elapsed, suite=name, logs=runner.out)
    try:
        if attempt is not None:
            _final_suite(runner, name)
        else:
            runner.gpu_suite(name)
    except (check.Stop, OSError, ValueError) as exc:
        if attempt is not None:
            verify_final.finish(attempt, plan.plan_id, "failed", str(exc), None)
        else:
            publish(directory / "gpu-tests.json", encode(dict(status="failed", reason=str(exc))))
        raise ValueError(f"required suite {name} failed: {exc}") from exc
    end = held.boundary()
    try:
        end.check(plan)
    except verify_resume.GuardStop as exc:
        if attempt is not None:
            verify_final.finish(attempt, plan.plan_id, "stopped", str(exc), end.elapsed)
        raise
    if attempt is not None:
        verify_final.finish(attempt, plan.plan_id, "passed" if name == plan.final[-1] else "complete", "", end.elapsed)
    elif not runner.qwen4 or name == "matvec":
        publish(directory / "gpu-tests.json", encode(dict(status="passed", reason="")))


def _one_piece(root: Path, plan: Comparison, held: Reservation, name: str, reason: str | None) -> str:
    state = verify_resume.progress(root, plan)
    current = held.boundary()
    require(current.elapsed >= state.last.elapsed and current.pages >= state.last.pages, "guard totals reset")
    if state.pending:
        require(bool(reason and reason.strip()), "unresolved attempt")
        verify_resume.finish(root, plan, state.pending, current, "interrupted", reason=str(reason))
        state = verify_resume.progress(root, plan)
    try:
        current.check(plan)
        if name.startswith("block:"):
            block = int(name.split(":")[1])
            verify_resume.run_block(root, plan, block, held.runner, held.boundary, history=held.history)
        else:
            if name in plan.final:
                budget = verify_budget.plan(
                    plan.cases,
                    plan.profile,
                    _remaining_finals(held.history, verify_final.read(root, plan.plan_id)),
                    target=plan.target,
                    cap=plan.time_limit,
                    elapsed=current.elapsed,
                    built=frozenset(("A", "B")),
                    completed=state.completed,
                    final=True,
                )
                if budget.final and budget.final.deferred:
                    _defer(root, plan, state, current, budget)
                    return "deferred"
            _piece_suite(root, plan, held, name, current)
    except verify_resume.Deferred as stop:
        deferred = _defer(root, plan, state, stop.current, stop.budget)
        return (
            "deferred"
            if any(case.mandatory for case in deferred.deferred) or deferred.final == "deferred"
            else "skipped"
        )
    except verify_resume.CapReached:
        _defer_rest(root, plan, verify_resume.progress(root, plan), held.boundary(), held.history)
        return "deferred"
    return "passed"


def run_piece(
    root: Path,
    prepared: Prepared,
    name: str,
    *,
    run_id: str | None = None,
    floor_gib: float = 22.0,
    swap_limit: int = 1 << 18,
    reconcile_reason: str | None = None,
    resume_cap: float | None = None,
) -> str:
    """Under one external reservation run exactly the next named suite or whole one-based block from B.
    Pass an absolute run directory, independently pinned preparation, stable run ID (default offline digest),
    RAM floor in GiB and cumulative swap page limit. Confirm a kill with reconcile_reason. Only a deferred
    run may raise its total cap in seconds. Return passed, skipped (optional), deferred or the final speed verdict
    (failed or needs a decision). Stop on any exception.
    Evidence, admission and guard errors raise ValueError; I/O and arm failures propagate.
    """
    require(root.is_absolute(), "expected an absolute run directory")
    with _locked(root / ".lock") as lock_fd:
        # Include preparation checks in hardware accounting. Validate the pinned port before reading test data.
        boot_ns = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
        started_ns = time.monotonic_ns()
        tracker = None if "C0VEN_TEST_MOCK_PORT" in os.environ else HostGuard.start(floor_gib, swap_limit)
        offline = prepared.restore(root / "offline.json")
        if verify_mock.enabled(offline.inputs):
            tracker = HostGuard.start(floor_gib, swap_limit, offline.inputs)
            tracker.started_ns = started_ns
        if tracker is None:
            raise ValueError("missing host guard")
        require(Path.cwd().resolve() == Path(offline.inputs["b"]), "run from the candidate checkout")
        journal = verify_pieces.read(root, prepared.sha256, reconcile=reconcile_reason)
        saved = prepared.checked(offline)
        with verified_experts(saved["experts"]):
            require(name == _next_piece(root, offline, journal), "not the next verification piece")
        metadata: check.Rec = dict(index=journal.count + 1, name=name, preparation=prepared.sha256)
        if offline.inputs.get("check"):
            require(resume_cap is None, "check has no cap")
            metadata["check"] = True
        elif name.startswith("block:"):
            metadata["attempt"] = f"block-{name.split(':')[1]}-attempt-{len(list(root.glob('block-*'))) + 1}"
        elif name in _final_steps(offline.inputs):
            metadata["attempt"] = f"final-{len(list(root.glob('final-*'))) + 1}"
        preparation_ns = 0 if journal.count else saved["preparation_ns"]
        try:
            with (
                verified_experts(saved["experts"]),
                _standalone_guard(
                    root,
                    floor_gib,
                    swap_limit,
                    offline.inputs["cap"],
                    reconcile_reason,
                    lock_fd=lock_fd,
                    resume_cap=resume_cap,
                    history=offline.calibration.history if offline.calibration else None,
                    build_ns=preparation_ns,
                    piece=metadata,
                    started=(boot_ns, tracker),
                ) as (tracker, sample, directory),
                _standalone_reservation(
                    offline, prepared, tracker, sample, directory, reconcile_reason=reconcile_reason, run_gpu=False
                ) as held,
            ):
                plan, _ = _freeze_live(root, offline, run_id or offline.plan_id, held)
                if offline.inputs.get("check"):
                    if held.eligibility is None:
                        raise ValueError("missing check admission")
                    out = directory / "suite"
                    out.mkdir(mode=0o700)
                    runner = held.runner.for_attempt(
                        out,
                        plan.plan_id,
                        journal.count + 1,
                        None,
                        seed=Path(plan.seed) if plan.seed else None,
                        seed_files=dict(plan.seed_files),
                        one_card_mask=verify_hardware.one_card_mask(held.eligibility.target),
                    )
                    verify_pieces.run_check(runner, journal.passed, name)
                    sample().check(plan)
                    status = "passed"
                else:
                    status = _one_piece(root, plan, held, name, reconcile_reason)
                prepared.checked(offline)
                verify_pieces.record(directory, plan.plan_id, status)
        except _Exhausted:
            return "deferred"
        end = Boundary(**parse(raw(directory / "end.json")))
        end.check_host(plan)
        if status != "deferred" and plan.time_limit is not None and end.elapsed > plan.time_limit:
            state = _defer_rest(root, plan, verify_resume.progress(root, plan), end, held.history)
            if state.final != "passed":
                return "deferred"
        if offline.inputs.get("check"):
            if parse(raw(directory / "suite/check.json"))["verdict"].startswith("needs a decision"):
                return "needs a decision"
        elif (
            status == "passed"
            and name == plan.final[-1]
            and (code := verify_report.fixed_code(root, plan.plan_id, journal))
        ):
            return "failed" if code == 1 else "needs a decision"
        return status


def _run_root(path: Path) -> tuple[Path, Path]:
    # Servers and tests start in other directories. Keep links visible to the later checks.
    path = path.absolute()
    if path.is_dir():
        return path, path / "offline.json"
    if path.name in ("offline.json", "plan.json"):
        return path.parent, path.parent / "offline.json"
    raise ValueError("expected a run directory, offline.json or plan.json")


def run_standalone(
    path: Path,
    *,
    plan_id: str | None = None,
    run_id: str | None = None,
    floor_gib: float = 22.0,
    swap_limit: int = 1 << 18,
    reconcile_reason: str | None = None,
    resume_cap: float | None = None,
) -> Progress:
    """Run or resume a planned comparison in a private run directory without a wrapper.
    After a deferral, resume_cap may raise the cumulative time limit in seconds. Invalid increases raise ValueError.
    """
    root, offline_path = _run_root(path)
    expected_id = plan_id or digest(raw(offline_path))
    try:
        return execute_plan(
            root,
            expected_id,
            run_id or expected_id,
            lambda plan: _standalone_run(
                root,
                plan,
                floor_gib=floor_gib,
                swap_limit=swap_limit,
                reconcile_reason=reconcile_reason,
                resume_cap=resume_cap,
            ),
        )
    except _Exhausted as stop:
        return stop.progress
    finally:
        # Failed checks before the first block have a report too.
        if any(root.glob("reservation-*")) or (root / "plan.json").exists(follow_symlinks=False):
            verify_report.write(root)


def main(argv: list[str] | None = None) -> None:
    """Parse plan arguments (default sys.argv[1:]). Publish once or exit with a usage error."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="command")
    p = sub.add_parser("plan", help="freeze a served comparison offline")
    p.add_argument("--a", type=Path, required=True, help="clean baseline checkout")
    p.add_argument("--b", type=Path, default=Path.cwd(), help="clean candidate checkout (default: current directory)")
    p.add_argument(
        "--runner", type=Path, help="clean checkout executing this planner and supplying inputs (default: A)"
    )
    p.add_argument("--model", type=Path, required=True, help="first GGUF shard")
    p.add_argument("--test-mock-port", help=argparse.SUPPRESS)
    p.add_argument("--check", action="store_true", help="prepare the adaptive check.py sequence for piece workers")
    p.add_argument("--baselines", help="check: directory of stored baseline runs")
    p.add_argument("--baseline-key", default="", help="check: extra baseline identity")
    p.add_argument("--vram-cmd", help="check: command to read free device memory")
    p.add_argument("--qwen4-dflash-dir", help="check: Qwen4 DFlash test data")
    p.add_argument("--qwen4-mtp-dir", help="check: Qwen4 MTP test data")
    p.add_argument("--test-profile", choices=("flash-next", "qwen4"), default="flash-next")
    p.add_argument("--devices", default="auto", help="auto or visible ordinals in order, e.g. 1,0")
    p.add_argument("--description", type=Path, help="saved JSON with devices in visible order and affinity_mask")
    p.add_argument(
        "--suite", choices=("screen", "standard", "affected", "extended", "investigation"), default="standard"
    )
    p.add_argument("--cases", help="comma-separated scenarios for investigation or an explicit subset")
    p.add_argument("--claim", choices=("decode", "prompt", "near-full"), help="the speed-up the change claims")
    p.add_argument("--min-gain", type=float, default=0, help="minimum useful improvement, percent")
    p.add_argument("--margin", type=float, default=verify_judge.DEFAULT_MARGIN, help="material group loss, percent")
    p.add_argument("--rounding", action="store_true", help="the change moves rounding: paired KL is required")
    p.add_argument("--skip", action="append", default=[], metavar="SCENARIO=REASON", help="leave out a scenario")
    p.add_argument("--engine-arg", action="append", default=[], help="engine flag for both arms; use --engine-arg=FLAG")
    p.add_argument("--seed", type=Path, help="initial cache directory (defaults to the server cache at admission)")
    p.add_argument("--history", type=Path, help="private completed run directory for matching local time estimates")
    p.add_argument("--isolate", choices=check.QUICK, help="repeat a grouped case in a fresh ABBA block")
    p.add_argument(
        "--target", type=float, default=None, help="soft target in seconds (screen 240, standard 900, extended 1800)"
    )
    p.add_argument("--cap", type=float, help="hard limit in seconds, including checks of both builds")
    p.add_argument("--out", type=Path, required=True, help="new private run directory")
    for name in ("run", "resume", "piece", "next"):
        q = sub.add_parser(
            name, help="run or resume a planned comparison" + ("" if name == "run" else " in a directory")
        )
        if name == "run":
            q.add_argument("--plan", type=Path, required=True, help="run directory, offline.json or plan.json")
        else:
            q.add_argument("run_dir", type=Path, help="run directory")
            q.add_argument("--cap", type=float, help="raise the total time limit in seconds after a deferral")
        if name == "piece":
            q.add_argument("piece", help="the exact operation printed by next")
        if name in ("piece", "next"):
            q.add_argument("--prepared", type=Path, required=True, help="private preparation bytes")
            q.add_argument("--prepared-id", required=True, help="independently retained preparation SHA-256")
        q.add_argument("--plan-id", help="retained SHA-256 of offline.json")
        q.add_argument("--run-id", help="stable run identity (default: the offline plan digest)")
        q.add_argument("--mem-floor", type=float, default=22.0, help="GiB MemAvailable floor (default 22)")
        q.add_argument("--swap-limit", type=int, default=1 << 18, help="cumulative swapped-out page limit")
        q.add_argument("--reconcile", metavar="REASON", help="confirm an interruption and charge any unrecorded gap")
    r = sub.add_parser("report", help="render report.json and summary.md offline")
    r.add_argument("run_dir", type=Path, help="run directory")
    r.add_argument("--format", choices=("summary", "pr"), default="summary")
    r.add_argument("--head", help="full PR commit to check for a stale comparison")
    args = sys.argv[1:] if argv is None else argv
    options = parser.parse_args(args)
    if options.command in ("piece", "next"):
        try:
            prepared = Prepared(raw(options.prepared), options.prepared_id)
            if options.plan_id is not None:
                require(digest(raw(options.run_dir / "offline.json")) == options.plan_id, "offline plan changed")
            if options.command == "next":
                print(next_piece(options.run_dir.absolute(), prepared, reconcile_reason=options.reconcile) or "done")
                return
            status = run_piece(
                options.run_dir.absolute(),
                prepared,
                options.piece,
                run_id=options.run_id,
                floor_gib=options.mem_floor,
                swap_limit=options.swap_limit,
                reconcile_reason=options.reconcile,
                resume_cap=options.cap,
            )
        except check.Regression as exc:
            parser.exit(1, f"Failed: {exc}\n")
        except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError, check.Stop) as exc:
            parser.error(str(exc))
        print(f"{options.piece}: {status}")
        if status == "deferred":
            parser.exit(3)
        if status in ("failed", "needs a decision"):
            parser.exit(1 if status == "failed" else verify_judge.NEEDS_DECISION)
        return
    if options.command in ("run", "resume"):
        path = options.plan if options.command == "run" else options.run_dir
        try:
            state = run_standalone(
                path,
                plan_id=options.plan_id,
                run_id=options.run_id,
                floor_gib=options.mem_floor,
                swap_limit=options.swap_limit,
                reconcile_reason=options.reconcile,
                resume_cap=getattr(options, "cap", None),
            )
            required = [case.workload for case in state.deferred if case.mandatory]
            if state.final == "deferred":
                required.append("final tests")
            if required:
                parser.exit(3, f"Required work deferred by the time cap: {', '.join(required)}. See summary.md.\n")
            root, _ = _run_root(path)
            result = parse(raw(root / "report.json"))["verification"]
            if code := result["exit_code"]:
                parser.exit(code, "Failed. See pr.md.\n" if code == 1 else "Needs a decision. See pr.md.\n")
        except RecursionError:
            parser.error("invalid nested JSON input")
        except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            parser.error(str(exc))
        return
    if options.command == "report":
        try:
            report = verify_report.write(options.run_dir, head=options.head)
            if options.format == "pr" or report["plan"].get("check"):
                summary = check_pr.verification(report, options.head)
            else:
                summary = (options.run_dir / "summary.md").read_text()
        except RecursionError:
            parser.error("invalid nested JSON input")
        except (ValueError, OSError, subprocess.CalledProcessError) as exc:
            parser.error(str(exc))
        print(summary, end="")
        return
    try:
        started = time.monotonic_ns()
        digests = fixtures.Digests() if options.check else None
        plan = _prepare(options, args, digests)
        options.out.mkdir(mode=0o700, parents=True)
        # A private run inside the checkout must leave its tracked and untracked status clean.
        publish(options.out / ".gitignore", b"*\n")
        publish(options.out / "offline.json", plan.serialize())
        if options.check:
            prepared = prepare(plan, options.out / "cpu", 22, digests=digests)
            data = encode(dict(parse(prepared.data), preparation_ns=time.monotonic_ns() - started))
            publish(options.out / "prepared", data)
            print(digest(data))
            return
    except RecursionError:
        parser.error("invalid nested JSON input")
    except (ValueError, OSError, subprocess.CalledProcessError, check.Stop) as exc:
        parser.error(str(exc))
    inputs = plan.inputs
    print(f"{options.out / 'offline.json'} SHA-256 {plan.plan_id}")
    print(f"Runner: {inputs['runner']} at {_ROOT}")
    print(
        f"Visible ordinals within ZE_AFFINITY_MASK={plan.selection.mask or '<unset>'}: "
        f"{plan.selection.ordinals or 'auto (pending)'}; eligibility pending on both arms"
    )
    print(f"Suite {inputs['suite']}; claim {inputs.get('claim') or 'none'}; rounding {bool(inputs.get('rounding'))}")
    print(f"Target {inputs['target']:g} s; cap {inputs['cap'] if inputs['cap'] is not None else 'none'} (seconds)")
    if plan.calibration:
        print(f"Local history: {inputs['history']}; setup {plan.calibration.setup:g} s; recheck hardware on admission.")
    else:
        print("Assumptions: no verified timing profile; unknown costs stay visible until measured on this profile.")
    if inputs.get("skips"):
        for name, reason in sorted(inputs["skips"].items()):
            print(f"Skipped {name}: {reason}")
    for index, block in enumerate(plan.budget.blocks, 1):
        estimate = "unknown" if block.seconds is None else f"{block.seconds:g} s"
        cumulative = "unknown" if block.cumulative is None else f"{block.cumulative:g} s"
        builds = (
            ", ".join(f"{arm} {'unknown' if cost is None else f'{cost:g} s'}" for arm, cost in block.builds) or "none"
        )
        print(
            f"ABBA block {index} ({block.cases[0].setup.config}): estimate {estimate}; cumulative {cumulative}; "
            f"builds {builds}; {block.deferred or 'planned'}"
        )
        for case in block.cases:
            kind = "mandatory" if case.mandatory else "optional"
            print(f"  {case.workload}: {kind}, {case.reason}")
    final = plan.budget.final
    if final:
        estimate = "unknown" if final.seconds is None else f"{final.seconds:g} s"
        cumulative = "unknown" if final.cumulative is None else f"{final.cumulative:g} s"
        print(
            f"Final tests ({', '.join(_final_steps(inputs))}): estimate {estimate}; cumulative {cumulative}; "
            f"{final.deferred or 'planned'}"
        )
    overrun = "unknown" if plan.budget.overrun is None else f"{plan.budget.overrun:g} s"
    remaining = "unknown" if plan.budget.remaining is None else f"{plan.budget.remaining:g} s"
    print(f"Mandatory overrun: {overrun}; uncovered work: {remaining}")
    uncovered = [case.workload for case in plan.budget.uncovered]
    if final and final.deferred:
        uncovered.append("final tests")
    if uncovered:
        print("Uncovered: " + ", ".join(uncovered))


if __name__ == "__main__":
    main()
