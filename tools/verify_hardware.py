"""Private hardware admission for a loaded quick plan. All observations come from the reservation owner."""

import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from engine.api.interface import CORE_RESERVE
from engine.memory_plan import GIB, MIB, MemoryPlan, PlanError, PlanOptions
from tools import check
from tools.verify_files import require

if TYPE_CHECKING:
    from tools.verify import Plan


@dataclass(frozen=True)
class Card:
    """One visible GPU. Physical ID and Level Zero root index must be independently known.
    Vendor is the PCI vendor ID, ip the dotted architecture, memory the engine's reported bytes.
    Discrete and host_flag_polling are observed device and runtime properties.
    vm_block_bytes is the device allocation granularity; old probes assume 2 MiB.
    """

    physical: str
    root: int
    vendor: int
    ip: str
    memory: int
    discrete: bool
    host_flag_polling: bool
    vm_block_bytes: int = 2 * MIB

    @property
    def family(self) -> str:
        """Supported family, or ValueError for an unknown target."""
        require(self.vendor == 0x8086 and self.discrete is True, "expected a discrete Intel GPU")
        if re.fullmatch(r"20\.[12]\.[0-9]+", self.ip):
            return "Xe2"
        if re.fullmatch(r"12\.5[567]\.[0-9]+", self.ip):
            return "Xe-HPG"
        raise ValueError("unsupported GPU IP")


@dataclass(frozen=True)
class Inventory:
    """Private host identity, driver and runtime versions, inherited mask and full visible list in probe order."""

    host: str
    driver: str
    runtime: str
    mask: str | None
    visible: tuple[Card, ...]


@dataclass(frozen=True)
class Target:
    """Enclosing inventory, requested visible indices and effective mask to verify in a fresh process."""

    inventory: Inventory
    ordinals: tuple[int, ...]
    mask: str | None

    @property
    def cards(self) -> tuple[Card, ...]:
        """Selected cards in requested order."""
        return tuple(self.inventory.visible[i] for i in self.ordinals)


def one_card_mask(target: Target) -> str:
    """Narrow an admitted target to its first visible card without using mask text order.

    With no inherited mask, the root index names a subset of the visible inventory. Otherwise require
    exactly one existing mask entry for that root; aliases are ambiguous. Raise ValueError instead of
    selecting another card or widening the effective mask.
    """
    card = target.cards[0]
    if target.mask is None:
        return str(card.root)
    entries = target.mask.split(",")
    require(
        len(entries) == len(target.cards) and set(entries) == {str(c.root) for c in target.cards},
        "cannot bind the one-card mask to the selected GPU",
    )
    return str(card.root)


def resolve(plan: Plan, inventory: Inventory) -> Target:
    """Resolve the loaded plan against a trusted inventory. Raise ValueError on ambiguity or drift.
    A mask filters roots; its text order does not establish either visible order or execution order.
    """
    selection = plan.selection
    rows = inventory.visible
    require(bool(rows), "no visible GPU")
    require(all(s.strip() for s in (inventory.host, inventory.driver, inventory.runtime)), "missing host or version")
    require(selection.mask == inventory.mask, "inherited affinity changed")
    require(
        selection.driver in (None, inventory.driver) and selection.runtime in (None, inventory.runtime),
        "saved driver or runtime changed",
    )
    roots = {c.root for c in rows}
    require(all(type(c.root) is int and c.root >= 0 and c.physical.strip() for c in rows), "missing GPU identity")
    require(len(roots) == len({c.physical for c in rows}) == len(rows), "ambiguous GPU identity")
    if inventory.mask is not None:
        entries = inventory.mask.split(",")
        require(len(entries) == len(rows) and set(entries) == {str(i) for i in roots}, "ambiguous root mask")
    if (saved_inventory := plan.inputs["description"]) is not None:
        require(len(saved_inventory["devices"]) == len(rows), "visible inventory changed")
    order = selection.ordinals or tuple(range(len(rows)))
    require(1 <= len(order) <= 2, "select an explicit subset of one or two GPUs")
    require(max(order) < len(rows), "requested GPU missing")
    # The core takes zeDeviceGet order. Filtering can omit roots but cannot permute them.
    selected = {rows[i].root for i in order}
    observed = tuple(i for i, card in enumerate(rows) if card.root in selected)
    require(order == observed, "requested GPU order is not representable by Level Zero affinity filtering")
    mask = inventory.mask
    if len(selected) < len(rows):
        entries = mask.split(",") if mask is not None else [str(card.root) for card in rows]
        mask = ",".join(entry for entry in entries if int(entry) in selected)
    target = Target(inventory, order, mask)
    require(len({c.family for c in target.cards}) == 1, "unsupported mixed GPU families")
    for card in target.cards:
        require(type(card.memory) is int and card.memory > 0, "missing GPU capacity")
        require(type(card.vm_block_bytes) is int and card.vm_block_bytes > 0, "missing VM block size")
        require(type(card.host_flag_polling) is bool, "unknown KV staging path")
    if selection.devices:
        for saved, card in zip(selection.devices, target.cards, strict=True):
            require(saved.family in (None, card.family) and saved.ip in (None, card.ip), "saved GPU changed")
            # engine.fit.gib writes two decimal places. Live inventories still compare integer bytes.
            gib = card.memory / GIB
            require(saved.capacity_gib in (None, gib, round(gib, 2)), "saved capacity changed")
    return target


@dataclass(frozen=True)
class Resources:
    """Available bytes in effective GPU order, MemTotal, production host limit, ordinary RAM after
    reservation guards and cgroup headroom, free reserved huge pages in bytes and page size in bytes.
    """

    free: tuple[int, ...]
    total: int
    limit: int
    ordinary: int
    huge: int
    page: int


class _Setup(Protocol):
    def draft_dir(self, model: Path) -> Path | None: ...

    def open_config(
        self, model: Path, options: PlanOptions, *, deterministic: bool, draft: Path | None
    ) -> tuple[object, MemoryPlan]: ...


@dataclass(frozen=True)
class Arm:
    """Trusted inputs for one checkout: offline plan ID, commit, verified model profile and shard digests,
    resolved draft path and content digest (both None if absent), and that checkout's production model setup.
    Effective is a second inventory under the narrowed mask. Resources are observed before loading.
    """

    plan_id: str
    commit: str
    profile: str
    shards: tuple[str, ...]
    draft: Path | None
    draft_digest: str | None
    setup: _Setup
    effective: Inventory
    resources: Resources


@dataclass(frozen=True)
class Eligibility:
    """Private planning result for the planned workloads and physical target. A and B are estimates,
    not executed paths. `a` and `b` describe the first block's configuration; `fits` names each one.
    Keep the resource sample separate from the target when rechecking the reservation.
    """

    plan_id: str
    target: Target
    draft_digest: str | None
    resources: Resources
    a: MemoryPlan
    b: MemoryPlan
    fits: tuple[tuple[str, MemoryPlan, MemoryPlan], ...] = ()


class CapacityRegression(ValueError):
    """A fits and B's planner reports a capacity shortfall under the same conditions."""


def _capacity(arm: Arm, model: Path, config: str, engine_args: list[str]) -> MemoryPlan:
    from engine import process  # noqa: PLC0415
    from frontend import __main__ as frontend  # noqa: PLC0415

    try:
        server = frontend.parse_args(["--model", str(model), *check.CONFIGS[config][0], *engine_args])
        args = process.parse_args(frontend.engine_argv(server)[3:])
    except SystemExit as exc:
        raise ValueError("invalid engine arguments") from exc
    require(args.model == model and args.backend == "native", "engine model or backend changed")
    require(arm.setup.draft_dir(model) == arm.draft, "automatic drafter changed")
    cards, ram = arm.effective.visible, arm.resources
    limit = round(args.card_memory * GIB) if args.card_memory is not None else None
    sizes = tuple(min(c.memory, limit) if limit is not None else c.memory for c in cards)
    if config == "one-card":
        require(len(cards) == 1, "one-card needs one selected device")
    options = PlanOptions(
        cards=len(cards),
        card_vram=sizes,
        vm_blocks=tuple(c.vm_block_bytes for c in cards),
        experts_per_layer=args.experts,
        prompt_chunk=args.prompt_chunk,
        kv_resident=args.kv_resident,
        usable_vram=min(sizes),
        slots=args.slots,
        context=args.context,
        kv_tokens=args.kv_tokens,
        checkpoints=args.checkpoints,
        ram_max=round(args.ram_max * GIB) if args.ram_max is not None else None,
        draft=arm.draft is not None,
        host_memory=ram.limit,
        hugetlb_pool=ram.huge,
        huge_page=ram.page,
    )

    def compute(o: PlanOptions) -> MemoryPlan:
        _, result = arm.setup.open_config(model, o, deterministic=args.deterministic, draft=arm.draft)
        require(result.options == o and result.cards == len(cards), "planner changed quick workload or devices")
        return result

    # Match engine.process: the initial probe can exceed ordinary RAM before slabs move to huge pages.
    probe = compute(replace(options, host_memory=None, ram_max=None) if ram.huge else options)
    in_ram, huge = process.ngram_placement(args.ngram_ram, replace(probe, options=options), ram.total)
    options = replace(options, ngram_in_ram=in_ram, ngram_hugetlb=huge)
    if ram.huge:
        pages = replace(probe, options=options).host_page_budget()
        options = replace(options, kv_hugetlb=pages.kv, checkpoint_hugetlb=pages.checkpoints)
    result = compute(options) if options != probe.options else probe
    if result.host_bytes > ram.ordinary:
        raise PlanError(f"ordinary RAM budget exceeded: need {result.host_bytes} bytes, have {ram.ordinary}")
    return result


def admit(plan: Plan, inventory: Inventory, a: Arm, b: Arm) -> Eligibility:
    """Check both trusted production setups against one loaded offline plan and enclosing inventory.
    Raise CapacityRegression for a stable candidate shortfall, ValueError for drift or blocked admission.
    Setup and I/O errors propagate. No device access, environment changes or execution authorization.
    """
    target = resolve(plan, inventory)
    inputs = plan.inputs
    expected = replace(inventory, mask=target.mask, visible=target.cards)
    model = Path(inputs["model"])
    engine_args = [f"--engine-arg={flag}" for flag in inputs.get("engine_arg", [])]
    contracts = plan.all_served
    require(len(contracts) == len(plan.budget.blocks), "missing served contract")
    configs = tuple(dict.fromkeys(block.cases[0].setup.config for block in plan.budget.blocks))
    for config in configs:
        require(config in check.CONFIGS, "unknown configuration")
    for block, contract in zip(plan.budget.blocks, contracts, strict=True):
        config = block.cases[0].setup.config
        for tree, command in ((inputs["a"], contract.command_a), (inputs["b"], contract.command_b)):
            expected_command = tuple(check.server_command(Path(tree), model, 8455, config, engine_args))
            require(
                command == expected_command and command[9:] == (*check.CONFIGS[config][0], *engine_args),
                "workload changed",
            )
    for arm, key in ((a, "base"), (b, "head")):
        require(arm.plan_id == plan.plan_id and arm.commit == inputs[key], "wrong plan or checkout")
        require(arm.profile == inputs["profile"] and arm.shards == tuple(inputs["shards"]), "model changed")
        require(
            tuple(c.physical for c in arm.effective.visible) == tuple(c.physical for c in target.cards),
            "observed GPU order changed or does not match the request",
        )
        require(arm.effective == expected, "effective GPU capacity, affinity or host profile changed")
        require((arm.draft is None) == (arm.draft_digest is None), "missing draft identity")
        if arm.draft is not None:
            require(
                arm.draft.is_absolute() and bool(re.fullmatch("[0-9a-f]{64}", arm.draft_digest or "")),
                "invalid draft identity",
            )
    require(a.draft_digest == b.draft_digest, "drafter changed")
    ram = a.resources
    require(ram == b.resources, "host resources changed")
    require(
        all(type(n) is int and n >= 0 for n in (*ram.free, ram.total, ram.limit, ram.ordinary, ram.huge, ram.page)),
        "unknown resource budget",
    )
    require(
        0 < ram.ordinary <= ram.limit <= ram.total
        and ram.page > 0
        and ram.huge % ram.page == 0
        and ram.limit + ram.huge <= ram.total,
        "invalid host budget",
    )
    for card, free in zip(target.cards, ram.free, strict=True):
        require(0 < free <= card.memory and card.memory - free <= CORE_RESERVE, "insufficient free GPU memory")
    fits: list[tuple[str, MemoryPlan, MemoryPlan]] = []
    for config in configs:
        if config == "one-card":
            first = target.cards[0]
            left_arm = replace(a, effective=replace(a.effective, visible=(first,)))
            right_arm = replace(b, effective=replace(b.effective, visible=(first,)))
        else:
            left_arm, right_arm = a, b
        left = _capacity(left_arm, model, config, engine_args)
        try:
            right = _capacity(right_arm, model, config, engine_args)
        except PlanError as exc:
            if str(exc).startswith(("the cards are ", "the engine needs ", "ordinary RAM budget exceeded:")):
                raise CapacityRegression(f"candidate capacity regression: {exc}") from exc
            raise
        fits.append((config, left, right))
    return Eligibility(plan.plan_id, target, a.draft_digest, ram, fits[0][1], fits[0][2], tuple(fits))
