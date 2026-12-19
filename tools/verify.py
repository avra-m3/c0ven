"""Plan a private quick ABBA comparison offline. Invoke the trusted runner from the candidate checkout.

    ../main/.venv/bin/python -I ../main/tools/verify.py plan --a ../main --model model.gguf --out run

The plan records intent. Only a separate, guarded admission can freeze a resume Comparison.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from importlib.machinery import PathFinder
from pathlib import Path

_ROOT = Path(__file__).absolute().parents[1].resolve()
_SOURCES = {
    "tools": "tools/__init__.py",
    "engine": "engine/__init__.py",
    "engine.api": "engine/api/__init__.py",
    "engine.api.interface": "engine/api/interface.py",
    "engine.gguf_files": "engine/gguf_files.py",
    "engine.host": "engine/host.py",
    "engine.memory_plan": "engine/memory_plan.py",
    "tools.verify": "tools/verify.py",
    "tools.check": "tools/check.py",
    "tools.check_ctest": "tools/check_ctest.py",
    "tools.check_devices": "tools/check_devices.py",
    "tools.check_evidence": "tools/check_evidence.py",
    "tools.fixtures": "tools/fixtures.py",
    "tools.verify_budget": "tools/verify_budget.py",
    "tools.verify_files": "tools/verify_files.py",
    "tools.verify_hardware": "tools/verify_hardware.py",
    "tools.verify_probe": "tools/verify_probe.py",
    "tools.verify_metrics": "tools/verify_metrics.py",
    "tools.verify_resume": "tools/verify_resume.py",
}
_TRACKED = (
    *_SOURCES.values(),
    "tools/verify_worker.py",
    "reference/messages.jsonl",
    "reference/manifest.json",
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
from tools import check, verify_budget, verify_hardware, verify_probe
from tools.check_devices import Device, device_evidence
from tools.verify_budget import Budget, Case, Setup
from tools.verify_files import digest, encode, parse, publish, raw, require
from tools.verify_resume import Comparison, Served, Stream

_SETUP = Setup("deployed", "empty private scheduler cache per leg", "one warm-up; settle 10 s after each leg")
_CASES = tuple(Case(name, _SETUP, True, "quick served regression check", True) for name in check.QUICK)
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


def _quick(name: str, messages: dict[str, check.Rec]) -> tuple[Stream, ...]:
    mode, requests = check.quick_requests(name, messages)
    return tuple(_stream(pid, mode, body) for pid, body in requests)


@dataclass(frozen=True)
class Plan:
    """Offline inputs, ordered device request, served contract and uncalibrated budget in seconds.
    The cases are the budget blocks' cases in order. Keep all fields private.
    """

    input_bytes: bytes
    selection: Selection
    served: Served
    budget: Budget

    @property
    def inputs(self) -> check.Rec:
        """Fresh copy of the original private settings and identities."""
        return parse(self.input_bytes)

    def serialize(self) -> bytes:
        """Canonical private plan bytes for write-once publication."""
        return encode(
            dict(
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
        )

    @property
    def plan_id(self) -> str:
        """SHA-256 of the canonical private file, distinct from a guarded comparison ID."""
        return digest(self.serialize())

    def admit(
        self, inventory: verify_hardware.Inventory, a: verify_hardware.Arm, b: verify_hardware.Arm
    ) -> verify_hardware.Eligibility:
        """Check the enclosing inventory and both arms under reservation. See verify_hardware.admit for errors."""
        return verify_hardware.admit(self, inventory, a, b)

    def admit_reserved(self, guard: verify_probe.Guard) -> verify_hardware.Eligibility:
        """Probe both builds under the caller's reservation. See verify_probe.observe for guard and errors."""
        require(_assemble(self.inputs) == self, "offline plan changed")
        return verify_probe.observe(self, guard, _commit)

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
    ) -> tuple[Comparison, bytes]:
        """Return the quick comparison and its private admission manifest for verify_resume.freeze.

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
        profile = verify_budget.Profile(
            inventory.host,
            tuple(card.physical for card in target.cards),
            inventory.driver,
            inventory.runtime,
            target.mask or "unset",
            transport,
            build,
        )
        # Free memory varies between reservations. Only the stable target and fixture identities belong here.
        manifest = encode(dict(version=1, offline_sha256=self.plan_id, target=asdict(target), draft_sha256=draft))
        inputs = self.inputs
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
            profile=profile,
            cases=tuple(case for block in self.budget.blocks for case in block.cases),
            served=(self.served,),
            argv=tuple(inputs["argv"]),
            objective="no gain claimed",
            limits=limits,
            target=inputs["target"],
            cap=inputs["cap"],
            floor_gib=floor_gib,
            swap_limit=swap_limit,
        )
        return comparison, manifest


def _runner(tree: Path) -> str:
    require(tree == _ROOT, "invoke tools/verify.py from the selected runner checkout")
    _check_paths()
    for module, name in _SOURCES.items():
        source = __file__ if module == "tools.verify" else sys.modules[module].__file__
        require(Path(source or "").resolve() == tree / name, "foreign runner module")
    return _commit(tree, *_TRACKED)


def _assemble(inputs: check.Rec) -> Plan:
    for key in ("base", "head", "runner"):
        require(bool(re.fullmatch("[0-9a-f]{40}", inputs[key])), "invalid commit identity")
    require(inputs["runner"] == _runner(Path(inputs["runner_root"])), "runner commit changed")
    require(inputs["dependencies"] == check.sha256(_ROOT / "uv.lock"), "runner dependencies changed")
    require(inputs["profile"] in ("flash-next", "qwen4"), "invalid model profile")
    require(inputs["objective"] == "quick served regression check", "invalid objective")
    require(all(Path(inputs[key]).is_absolute() for key in ("a", "b", "model")), "expected absolute paths")
    require(type(inputs["argv"]) is list and inputs["argv"][:1] == ["plan"], "invalid arguments")
    require(all(type(s) is str for s in inputs["argv"]), "invalid arguments")
    shards = shard_paths(Path(inputs["model"]))
    require(bool(shards) and str(shards[0]) == inputs["model"], "expected first model shard")
    require(type(inputs["shards"]) is list and len(shards) == len(inputs["shards"]), "missing shard identities")
    for sha in (inputs["dependencies"], *inputs["shards"]):
        require(isinstance(sha, str) and bool(re.fullmatch("[0-9a-f]{64}", sha)), "invalid asset digest")
    selection = select(inputs["devices"], inputs["mask"], inputs["description"])
    target, cap = inputs["target"], inputs["cap"]
    require(type(target) is float and (cap is None or type(cap) is float), "invalid budget")
    budget = verify_budget.plan(_CASES, None, None, target=target, cap=cap)
    reference = (_ROOT / "reference/messages.jsonl").read_bytes()
    require(digest(reference) == inputs["messages"], "reference messages changed")
    messages: dict[str, check.Rec] = {(row := json.loads(line))["id"]: row for line in reference.splitlines() if line}

    def command(tree: str) -> tuple[str, ...]:
        return tuple(check.server_command(Path(tree), Path(inputs["model"]), 8455, _SETUP.config, ()))

    served = Served(
        command(inputs["a"]),
        command(inputs["b"]),
        _stream("warm-up", "alone", check.warmup_body()),
        tuple(_quick(name, messages) for name in check.QUICK),
    )
    return Plan(encode(inputs), selection, served, budget)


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


def _prepare(args: argparse.Namespace, argv: list[str]) -> Plan:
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
    require(all(path.is_file() and path.stat().st_size > 0 for path in shards), "missing or empty model shard")
    return _assemble(
        dict(
            argv=argv,
            a=str(a),
            b=str(b),
            base=base,
            head=head,
            runner_root=str(runner),
            runner=revision,
            objective="quick served regression check",
            profile=args.test_profile,
            model=str(model),
            shards=[check.sha256(path) for path in shards],
            messages=check.sha256(_ROOT / "reference/messages.jsonl"),
            dependencies=check.sha256(_ROOT / "uv.lock"),
            devices=args.devices,
            mask=mask,
            description=description,
            target=args.target,
            cap=args.cap,
        )
    )


def main(argv: list[str] | None = None) -> None:
    """Parse plan arguments (default sys.argv[1:]). Publish once or exit with a usage error."""
    parser = argparse.ArgumentParser(description=__doc__)
    p = parser.add_subparsers(required=True).add_parser("plan", help="freeze a quick served comparison offline")
    p.add_argument("--a", type=Path, required=True, help="clean baseline checkout")
    p.add_argument("--b", type=Path, default=Path.cwd(), help="clean candidate checkout (default: current directory)")
    p.add_argument(
        "--runner", type=Path, help="clean checkout executing this planner and supplying inputs (default: A)"
    )
    p.add_argument("--model", type=Path, required=True, help="first GGUF shard")
    p.add_argument("--test-profile", choices=("flash-next", "qwen4"), default="flash-next")
    p.add_argument("--devices", default="auto", help="auto or visible ordinals in order, e.g. 1,0")
    p.add_argument("--description", type=Path, help="saved JSON with devices in visible order and affinity_mask")
    p.add_argument("--target", type=float, default=900.0, help="soft target in seconds (default 900)")
    p.add_argument("--cap", type=float, help="hard limit in seconds, including builds")
    p.add_argument("--out", type=Path, required=True, help="new private run directory")
    args = sys.argv[1:] if argv is None else argv
    options = parser.parse_args(args)
    try:
        plan = _prepare(options, args)
        options.out.mkdir(mode=0o700, parents=True)
        # A private run inside the checkout must leave its tracked and untracked status clean.
        publish(options.out / ".gitignore", b"*\n")
        publish(options.out / "offline.json", plan.serialize())
    except RecursionError:
        parser.error("invalid nested JSON input")
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(f"{options.out / 'offline.json'} SHA-256 {plan.plan_id}")
    print(f"Runner: {plan.inputs['runner']} at {_ROOT}")
    print(
        f"Visible ordinals within ZE_AFFINITY_MASK={plan.selection.mask or '<unset>'}: "
        f"{plan.selection.ordinals or 'auto (pending)'}; eligibility pending on both arms"
    )
    print(f"Target {options.target:g} s; cap {options.cap if options.cap is not None else 'none'} (seconds)")
    for block in plan.budget.blocks:
        print("ABBA: estimate unknown, cumulative unknown (no verified timing profile);", block.deferred or "planned")
        for case in block.cases:
            print(f"  {case.workload}: mandatory, {case.reason}")


if __name__ == "__main__":
    main()
