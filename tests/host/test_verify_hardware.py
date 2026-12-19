"""Synthetic reservations and model sizes. No native backend or device enumeration."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from engine.memory_plan import GIB, MIB, PlanError, PlanOptions, plan
from engine.models.qwen4exp import setup
from engine.models.qwen4exp.draft import COMMITTED
from engine.models.qwen4exp.memory import model_memory
from engine.models.qwen4exp.tensors import from_tsv
from tools import check, verify
from tools.verify_files import encode
from tools.verify_hardware import Arm, CapacityRegression, Card, Inventory, Resources, resolve
from tools.verify_resume import Served, Stream

FIRST = Card("left", 7, 0x8086, "20.1.0", 16 * GIB, True, True)
SECOND = replace(FIRST, physical="right", root=2, memory=48 * GIB)
HOST = Inventory("local", "driver", "runtime", "2,7", (FIRST, SECOND))
RAM = Resources((SECOND.memory, FIRST.memory), 512 * GIB, 256 * GIB, 240 * GIB, 0, 2 * MIB)
MODEL = Path("/model.gguf")
TABLE = from_tsv()


def _quick(requested: str = "1,0", host: Inventory = HOST, description: check.Rec | None = None) -> verify.Plan:
    selection = verify.select(requested, host.mask, description)
    inputs = dict(
        base="a",
        head="b",
        a="/tree",
        b="/tree",
        profile="flash-next",
        shards=["file"],
        model=str(MODEL),
        description=description,
    )
    command = tuple(check.server_command(Path("/tree"), MODEL, 8455, "deployed", ()))
    warm = Stream("warm-up", "alone", "0" * 64)
    served = Served(command, command, warm, ((warm,),))
    case = verify.Case("quick", verify.Setup("deployed", "empty", "warm"), True, "check")
    budget = verify.verify_budget.plan((case,), None, None, target=60)
    return verify.Plan(encode(inputs), selection, served, budget)


def _arm(quick: verify.Plan, host: Inventory = HOST, ram: Resources = RAM) -> Arm:
    target = resolve(quick, host)
    effective = replace(host, visible=target.cards, mask=target.mask)
    return Arm(quick.plan_id, "a", "flash-next", ("file",), None, None, setup, effective, ram)


def test_selection_is_in_probe_order_not_mask_order():
    third = replace(FIRST, physical="third", root=9)
    host = replace(HOST, mask="2,7,9", visible=(*HOST.visible, third))
    with pytest.raises(ValueError, match="explicit subset"):
        resolve(_quick("auto", host), host)
    target = resolve(_quick("2,0", host), host)
    assert target.mask == "9,7"
    assert target.cards == (third, FIRST)
    with pytest.raises(ValueError, match="missing"):
        resolve(_quick("0,1", replace(HOST, mask=None)), replace(HOST, mask=None, visible=(FIRST,)))


@pytest.mark.parametrize(
    ("host", "reason"),
    [
        (replace(HOST, visible=()), "no visible"),
        (replace(HOST, visible=(FIRST, FIRST)), "ambiguous"),
        (replace(HOST, mask="2,8"), "root mask"),
        (replace(HOST, mask="2,7.0"), "root mask"),
        (replace(HOST, visible=(FIRST, replace(SECOND, vendor=0))), "Intel"),
        (replace(HOST, visible=(FIRST, replace(SECOND, ip="unknown"))), "unsupported"),
        (replace(HOST, visible=(FIRST, replace(SECOND, ip="12.55.8"))), "mixed"),
    ],
)
def test_unsupported_inventory(host: Inventory, reason: str):
    with pytest.raises(ValueError, match=reason):
        resolve(_quick("auto", host), host)


def test_saved_facts_constrain_the_probe():
    saved = {"devices": [{"ordinal": 0}, {"ordinal": 1, "capacity_gib": 1}], "affinity_mask": HOST.mask}
    with pytest.raises(ValueError, match="saved capacity"):
        resolve(_quick(description=saved), HOST)
    with pytest.raises(ValueError, match="affinity"):
        resolve(_quick(), replace(HOST, mask=None))


@pytest.mark.parametrize("ip", ["20.1.0", "12.55.8"])
def test_one_nonzero_ordinal(ip: str):
    host = replace(HOST, visible=(FIRST, replace(SECOND, ip=ip, host_flag_polling=ip == "20.1.0")))
    quick = _quick("1", host)
    a = _arm(quick, host, replace(RAM, free=(SECOND.memory,), huge=192 * GIB))
    with patch.object(setup, "table_of", return_value=TABLE):
        result = quick.admit(host, a, replace(a, commit="b"))
    assert result.target.mask == "2"
    assert result.a.options.card_vram == (SECOND.memory,)
    assert result.a.options.cards == 1
    assert result.a.options.checkpoint_hugetlb > 0
    assert bool(result.a.options.kv_hugetlb) == (ip == "20.1.0")


def test_deployed_plan_preserves_asymmetry_and_ordinary_backing():
    quick = _quick()
    a = replace(_arm(quick), draft=COMMITTED, draft_digest="d" * 64)
    with patch.object(setup, "table_of", return_value=TABLE), patch.object(setup, "draft_dir", return_value=COMMITTED):
        result = quick.admit(HOST, a, replace(a, commit="b"))
    assert result.plan_id == quick.plan_id
    assert result.a == result.b
    assert result.b.options.card_vram == (48 * GIB, 16 * GIB)
    assert result.b.options.usable_vram == 16 * GIB
    assert result.b.options.slots == 4
    assert result.b.options.context == 262144
    assert result.b.options.kv_tokens == 524288
    assert result.b.options.checkpoints == 8
    assert result.b.draft_per_card > 0
    assert result.b.arena_bytes > 0
    assert result.b.checkpoint_bytes > 0
    assert result.b.streamed_kv_bytes > 0
    assert result.b.host_bytes >= result.b.pinned_bytes


def test_small_card_cannot_borrow_from_large_card():
    host = replace(HOST, visible=(replace(FIRST, memory=2 * GIB), SECOND))
    quick = _quick()
    a = _arm(quick, host, replace(RAM, free=(SECOND.memory, 2 * GIB)))
    with patch.object(setup, "table_of", return_value=TABLE), pytest.raises(PlanError, match="cards are"):
        quick.admit(host, a, replace(a, commit="b"))


def test_candidate_shortfall_requires_stable_resources():
    quick = _quick()
    a = _arm(quick)
    candidate = MagicMock()
    candidate.draft_dir.return_value = None

    def larger(model: Path, options: PlanOptions, *, draft: Path | None):
        assert model == MODEL
        assert draft is None
        sizes = model_memory(TABLE, options.cards, {}, card_vram=options.card_vram)
        return None, plan(replace(sizes, card_weights=(GIB, 17 * GIB)), options)

    candidate.open_config.side_effect = larger
    b = replace(a, commit="b", setup=candidate)
    with pytest.raises(ValueError, match="resources changed"):
        quick.admit(HOST, a, replace(b, resources=replace(RAM, huge=GIB)))
    candidate.open_config.assert_not_called()
    with patch.object(setup, "table_of", return_value=TABLE), pytest.raises(CapacityRegression, match="cards are"):
        quick.admit(HOST, a, b)
    candidate.open_config.side_effect = PlanError("incompatible draft")
    with patch.object(setup, "table_of", return_value=TABLE), pytest.raises(PlanError, match="incompatible draft"):
        quick.admit(HOST, a, b)


def test_insufficient_guarded_ram_or_free_vram():
    quick = _quick()
    for ram, reason in (
        (replace(RAM, ordinary=GIB), "ordinary RAM"),
        (replace(RAM, free=(GIB, FIRST.memory)), "free GPU"),
    ):
        a = _arm(quick, ram=ram)
        with patch.object(setup, "table_of", return_value=TABLE), pytest.raises(ValueError, match=reason):
            quick.admit(HOST, a, replace(a, commit="b"))


def test_recheck_identity_before_planning():
    quick = _quick()
    a = _arm(quick)
    b = replace(a, commit="b")
    for other in (
        replace(b, effective=HOST),
        replace(b, effective=replace(b.effective, driver="new")),
        replace(b, effective=replace(b.effective, mask=None)),
        replace(b, draft=MODEL, draft_digest="d" * 64),
        replace(b, plan_id=_quick("auto").plan_id),
        replace(b, profile="qwen4"),
        replace(b, shards=("other",)),
        replace(b, commit="a"),
    ):
        with pytest.raises(ValueError, match=r"changed|wrong plan"):
            quick.admit(HOST, a, other)
