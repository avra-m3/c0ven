"""Reservation-only adapters for a private quick plan. No discovery on import."""

import os
import re
import subprocess
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from engine import host
from engine.api.interface import Rank
from engine.gguf_files import shard_paths
from engine.memory_plan import MemoryPlan, PlanError, PlanOptions, SplitPlan
from engine.models.shared.banks import BankLayout, ExpertBank
from tools import check, check_child, fixtures
from tools.verify_files import digest, encode, parse, require
from tools.verify_hardware import Arm, Card, Eligibility, Inventory, Resources, resolve

if TYPE_CHECKING:
    from tools.verify import Plan, Prepared

type Guard = Callable[[], int]
_MASK = "ZE_AFFINITY_MASK"
_WORKER = Path(__file__).resolve().with_name("verify_worker.py")


@dataclass(frozen=True)
class _Checkout:
    tree: Path
    mask: str | None
    guard: Guard

    def call(self, request: check.Rec) -> check.Rec:
        _floor(self.guard)
        env = os.environ.copy()
        inherited = env.get(_MASK)
        if inherited is not None:
            require(
                self.mask is not None and set(self.mask.split(",")) <= set(inherited.split(",")),
                "cannot widen affinity",
            )
        if self.mask is not None:
            env[_MASK] = self.mask
        env["ENGINE_LIBRARY"] = str(self.tree / "build/core/libengine.so")
        if "probe" in request:
            # The worker calls zesInit separately. Do not ask zeInit for legacy Sysman handles.
            env.pop("ZES_ENABLE_SYSMAN", None)
        run = subprocess.run if check_child.worker_lock.get() is None else check_child.run
        result = run(
            [self.tree / ".venv/bin/python", "-I", "-B", _WORKER],
            input=encode(request),
            cwd=self.tree,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120,
            check=False,
        )
        if result.returncode:
            raise ValueError(f"engine probe or setup failed: {result.stderr.decode(errors='replace')}")
        return parse(result.stdout)

    def probe(self) -> tuple[Inventory, tuple[int, ...]]:
        data = self.call({"probe": True})
        require(data["mask"] == self.mask, "worker affinity changed")
        cards: list[Card] = []
        free: list[int] = []
        addresses: set[str] = set()
        for row in data["rows"]:
            pci = row.pop("pci")
            uuid = row.pop("uuid")
            require(bool(re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]", pci)), "missing PCI address")
            require(pci not in addresses, "duplicate PCI address")
            addresses.add(pci)
            require(bool(re.fullmatch("[0-9a-f]{32}", uuid)) and int(uuid, 16) != 0, "unknown device UUID")
            free.append(row.pop("free"))
            cards.append(Card(physical=f"{pci}/{uuid}", root=-1, **row))
        return Inventory(host_identity(), data["driver"], data["runtime"], self.mask, tuple(cards)), tuple(free)


def host_identity() -> str:
    """Private boot, kernel and CPU affinity key without probing GPUs. Missing boot ID raises ValueError."""
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    require(bool(boot), "missing host identity")
    return f"{boot}/{os.uname().release}/{sorted(os.sched_getaffinity(0))}"


def _inventory(checkout: _Checkout) -> Inventory:
    inventory, _ = checkout.probe()
    rows = inventory.visible
    require(bool(rows), "no visible GPU")
    roots = checkout.mask.split(",") if checkout.mask else [str(i) for i in range(len(rows))]
    require(len(roots) == len(rows), "ambiguous masked inventory")
    mapping: dict[str, int] = {}
    for root in roots:
        single, _ = replace(checkout, mask=root).probe()
        (card,) = single.visible
        require(card in rows and card.physical not in mapping, "ambiguous root identity")
        require(single == replace(inventory, visible=(card,), mask=root), "root profile changed")
        mapping[card.physical] = int(root)
    return replace(inventory, visible=tuple(replace(c, root=mapping[c.physical]) for c in rows))


def _floor(guard: Guard) -> int:
    value = guard()
    require(type(value) is int and value >= 0, "reservation or RAM floor unavailable")
    return value


def resources(free: tuple[int, ...], floor: int, root: Path = Path("/")) -> Resources:
    """Combine ordered available GPU bytes and the reserved RAM floor in bytes with Linux readings under root.
    Missing or inconsistent limits raise ValueError or OSError. Admission checks the resulting budget.
    """
    facts = host.read(root)
    total, available, limit = facts.mem_total, facts.mem_available, facts.memory_limit
    huge, page = facts.huge_pages_free, facts.huge_page_size
    if total is None or available is None or limit is None or huge is None or not page:
        raise ValueError("unknown host RAM or huge page budget")
    mi = host.meminfo(root / "proc/meminfo")
    require("HugePages_Rsvd" in mi, "unknown huge page reservations")
    require(host.huge_pages_free(mi) == huge, "huge page availability changed")
    mount = root / "sys/fs/cgroup"
    group = host.cgroup_dir(root / "proc/self/cgroup", mount)
    if group is None or not group.resolve().is_relative_to(mount):
        raise ValueError("unknown cgroup v2")
    ordinary = limit
    while True:
        path = group / "memory.max"
        if group == mount and not path.exists():
            require((mount / "cgroup.controllers").is_file(), "unknown cgroup mount")
            break
        maximum = path.read_text().strip()
        if maximum != "max":
            current = (group / "memory.current").read_text().strip()
            require(maximum.isdecimal() and current.isdecimal(), "invalid cgroup RAM")
            ordinary = min(ordinary, int(maximum) - int(current))
        if huge:
            label = f"{page >> 30}GB" if page >= 1 << 30 else f"{page >> 20}MB"
            for kind in ("", ".rsvd"):
                prefix = group / f"hugetlb.{label}{kind}"
                cap = Path(f"{prefix}.max")
                if cap.exists() and (bound := cap.read_text().strip()) != "max":
                    used = Path(f"{prefix}.current").read_text().strip()
                    require(bound.isdecimal() and used.isdecimal(), "invalid cgroup huge pages")
                    require(int(bound) - int(used) >= huge, "cgroup limits the engine's huge page pool")
        if group == mount:
            break
        group = group.parent
    return Resources(free, total, limit, ordinary - floor, huge, page)


@dataclass(frozen=True)
class _Setup:
    checkout: _Checkout
    profile: str
    flags: list[str]

    def _read(self, model: Path, options: PlanOptions | None, deterministic: bool = False) -> check.Rec:
        data = self.checkout.call(
            dict(
                model=str(model),
                options=asdict(options) if options else None,
                deterministic=deterministic,
                flags=self.flags,
            )
        )
        require(data["profile"] == self.profile, "model profile changed")
        return data

    def draft_dir(self, model: Path) -> Path | None:
        draft = self._read(model, None)["draft"]
        return Path(draft) if draft is not None else None

    def open_config(
        self, model: Path, options: PlanOptions, *, deterministic: bool, draft: Path | None
    ) -> tuple[None, MemoryPlan]:
        data = self._read(model, options, deterministic)
        require(data["draft"] == (str(draft) if draft is not None else None), "drafter changed")
        if "error" in data:
            raise PlanError(data["error"])
        row = data["plan"]
        require(encode(row["options"]) == encode(asdict(options)), "checkout changed planning options")
        require(row["tiers"] is None, "unsupported storage tier")
        raw = row.get("banks")
        require(isinstance(raw, dict), "missing expert bank layout")
        banks = BankLayout(
            tuple(ExpertBank(**b) for b in raw["target"]),
            tuple(raw["cuts"]),
            tuple(ExpertBank(**b) for b in raw["draft"]),
        )
        require(
            banks.offsets == tuple(raw["offsets"])
            and len(banks.target) == row["layers"]
            and banks.offsets[-1] == row["experts_total"],
            "inconsistent expert bank layout",
        )
        row["banks"] = banks
        row["options"] = options
        for key in ("card_weights", "card_free"):
            row[key] = tuple(row[key])
        layers: list[list[int]] = row["card_layer_experts"]
        row["card_layer_experts"] = tuple(tuple(values) for values in layers)
        if "widths" in row:
            row["widths"] = tuple(Rank(**width) for width in row["widths"])
            row["spans"] = tuple((lo, hi) for lo, hi in row.get("spans", []))
            for key in ("widths", "spans"):
                require(len(row[key]) in (0, options.cards), f"invalid placement {key}")
            return None, SplitPlan(**row)
        return None, MemoryPlan(**row)


def _draft(path: Path | None, model: Path, shards: tuple[str, ...], digests: fixtures.Digests) -> str | None:
    if path is None:
        return None
    if path == model:
        return digest(encode(shards))
    require(path.is_dir() and path.parent == model.parent, "unsupported drafter path")
    files: dict[str, str] = {}
    for child in path.rglob("*"):
        require(not child.is_symlink(), "linked draft asset")
        if not child.is_dir():
            require(child.is_file(), "invalid draft asset")
            files[str(child.relative_to(path))] = digests.digest(child.resolve(), child.stat())
    require(bool(files), "empty drafter")
    return digest(encode(files))


def model_identity(plan: Plan, drafts: dict[str, str | None], digests: fixtures.Digests) -> check.Rec:
    """Verify model and per-checkout draft paths on CPU. Relative paths must select matching bytes."""
    inputs = plan.inputs
    model = Path(inputs["model"])
    shards = tuple(digests.digest(path.resolve(), path.stat()) for path in shard_paths(model))
    require(list(shards) == inputs["shards"], "model shards changed")
    hashes: set[str | None] = set()
    for name in set(drafts.values()):
        draft = Path(name) if name else None
        if "check" in inputs and draft and draft.is_dir():
            # Check preflight pins loose tensors, including links into an external model store.
            assets = {p.name: digests.digest(p.resolve(), p.stat()) for p in draft.iterdir() if p.is_file()}
            require(bool(assets), "empty drafter")
            hashes.add(digest(encode(assets)))
        else:
            hashes.add(_draft(draft, model, shards, digests))
    require(len(hashes) <= 1, "drafter changed")
    return dict(shards=shards, drafts=drafts, draft_sha256=next(iter(hashes), None))


def observe(
    plan: Plan, guard: Guard, commit: Callable[[Path], str], *, prepared: Prepared | None = None
) -> Eligibility:
    """Sample private eligibility inside an existing reservation. guard must raise on loss of the reservation
    or a failed safety check and return the ordinary RAM floor in bytes. commit checks a clean tree and returns
    its SHA. A trusted preparation replaces file hashing, never probes or memory planning.
    Raise ValueError on drift or unsupported observations; I/O, guard and subprocess errors propagate.
    """
    inputs = plan.inputs
    a, b, model = (Path(inputs[key]) for key in ("a", "b", "model"))
    inherited = os.environ.get(_MASK)
    mask = plan.selection.mask
    # A saved inventory can supply a narrower mask when the planner inherited none.
    require(inherited in (inputs["mask"], mask), "inherited affinity changed")
    if mask is not None:
        require(all(re.fullmatch("0|[1-9][0-9]*", s) for s in mask.split(",")), "unsupported root mask")
    floor = _floor(guard)

    def recheck() -> int:
        require(_floor(guard) == floor and os.environ.get(_MASK) == inherited, "reservation changed")
        return floor

    base, head = commit(a), commit(b)
    require((base, head) == (inputs["base"], inputs["head"]), "checkout changed")
    identity = prepared.checked(plan)["model"] if prepared is not None else model_identity(plan, {}, fixtures.Digests())
    shards = tuple(identity["shards"])
    require(list(shards) == inputs["shards"], "model shards changed")
    inventory = _inventory(_Checkout(a, mask, recheck))
    target = resolve(plan, inventory)
    roots = {card.physical: card.root for card in target.cards}
    samples: list[tuple[int, ...]] = []
    arms: list[tuple[str, _Setup, Path | None, str | None, Inventory]] = []
    for tree, revision in ((a, base), (b, head)):
        checkout = _Checkout(tree, target.mask, recheck)
        effective, free = checkout.probe()
        cards = tuple(replace(c, root=roots.get(c.physical, -1)) for c in effective.visible)
        require(cards == target.cards, "effective device identity or order changed")
        require(all(type(n) is int and 0 <= n <= c.memory for n, c in zip(free, cards, strict=True)), "unknown VRAM")
        samples.append(free)
        setup = _Setup(checkout, inputs["profile"], inputs.get("engine_arg", []))
        if prepared is None:
            draft = setup.draft_dir(model)
            draft_sha = _draft(draft, model, shards, fixtures.Digests())
        else:
            # open_config checks each checkout's actual draft against this path.
            path = identity["drafts"].get(str(tree))
            draft = Path(path) if path else None
            draft_sha = identity["draft_sha256"]
        arms.append((revision, setup, draft, draft_sha, replace(effective, visible=cards)))
    # Both planners get one host snapshot and the lower measured availability on each card.
    ram = resources(tuple(map(min, *samples, strict=True)), floor)
    left, right = (
        Arm(plan.plan_id, revision, setup.profile, shards, draft, sha, setup, effective, ram)
        for revision, setup, draft, sha, effective in arms
    )
    result = plan.admit(inventory, left, right)
    recheck()
    return result
