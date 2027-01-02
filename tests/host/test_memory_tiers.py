"""The memory plan's tiers: a model with an SSD tier plans VRAM, arena and SSD as sizes, unequal cards are exact, and
Flash-Next's plan and report are held to literal values."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from engine import fit
from engine.api.interface import EngineFacts
from engine.host import Card, Host
from engine.memory_plan import GIB, SSD_TIER_HEADROOM, ModelMemory, PlanError, PlanOptions, plan
from engine.models.qwen4exp.memory import model_memory
from engine.models.qwen4exp.tensors import from_tsv
from engine.models.shared.banks import BankLayout, ExpertBank
from engine.process import report
from tests.helpers import plan_options

MIB = 2**20
TABLE = from_tsv()

# Flash-Next on two cards with one 32K slot. Each case below gives the fields that differ.
PLAN_32K = {
    "cards": 2,
    "usable_vram": 24385683456,
    "layers": 48,
    "weights_per_card": 2845525248,
    "draft_per_card": 831015936,
    "working_per_card": 2558428938,
    "reserve_per_sequence": 317677568,
    "reserve_per_card": 317677568,
    "free_per_card": 17833035766,
    "experts_cached": 16992,
    "experts_total": 24576,
    "arena_bytes": 15519897600,
    "streamed_kv_bytes": 0,
    "checkpoint_bytes": 947257344,
    "pages": 8192,
    "kv_resident_cells": 0,
    "ngram_bytes": 28800138240,
}
GOLDEN = [
    (
        plan_options(),
        PLAN_32K
        | {
            "working_per_card": 3373172490,
            "reserve_per_sequence": 504848384,
            "reserve_per_card": 504848384,
            "free_per_card": 16831121398,
            "experts_cached": 15936,
            "arena_bytes": 17680896000,
            "streamed_kv_bytes": 3422552064,
            "pages": 65536,
            "kv_resident_cells": 32768,
        },
    ),
    (plan_options(slots=1, context=32768), PLAN_32K),
    (
        plan_options(slots=4, context=32768),
        PLAN_32K
        | {
            "working_per_card": 2640217866,
            "reserve_per_card": 1270710272,
            "free_per_card": 16798214134,
            "experts_cached": 15936,
            "arena_bytes": 17680896000,
            "pages": 32768,
        },
    ),
    (
        plan_options(slots=4, context=262144),
        PLAN_32K
        | {
            "working_per_card": 4401825546,
            "reserve_per_sequence": 504848384,
            "reserve_per_card": 2019393536,
            "free_per_card": 14287923190,
            "experts_cached": 13344,
            "arena_bytes": 22985164800,
            "streamed_kv_bytes": 13690208256,
            "pages": 262144,
            "kv_resident_cells": 32768,
        },
    ),
    (
        plan_options(slots=2, context=65536, draft=False),
        PLAN_32K
        | {
            "draft_per_card": 0,
            "working_per_card": 2675869450,
            "reserve_per_sequence": 344416256,
            "reserve_per_card": 688832512,
            "free_per_card": 18175456246,
            "experts_cached": 17328,
            "arena_bytes": 14832307200,
            "streamed_kv_bytes": 1711276032,
            "pages": 32768,
            "kv_resident_cells": 32768,
        },
    ),
    (
        plan_options(slots=4, context=32768, kv_tokens=262144),
        PLAN_32K
        | {
            "working_per_card": 2856224522,
            "reserve_per_card": 1270710272,
            "free_per_card": 16582207478,
            "experts_cached": 15696,
            "arena_bytes": 18172032000,
            "streamed_kv_bytes": 3422552064,
            "pages": 65536,
            "kv_resident_cells": 32768,
        },
    ),
    (
        plan_options(slots=1, context=32768, cards=1),
        PLAN_32K
        | {
            "cards": 1,
            "weights_per_card": 4176540160,
            "draft_per_card": 1593527296,
            "working_per_card": 2950684672,
            "reserve_per_sequence": 634986496,
            "reserve_per_card": 634986496,
            "free_per_card": 15029944832,
            "experts_cached": 6336,
            "arena_bytes": 37326336000,
            "checkpoint_bytes": 944308224,
        },
    ),
    (
        plan_options(slots=1, context=262144, usable_vram=34359738368),
        PLAN_32K
        | {
            "usable_vram": 34359738368,
            "working_per_card": 3373172490,
            "reserve_per_sequence": 2002214912,
            "reserve_per_card": 2002214912,
            "free_per_card": 25307809782,
            "experts_cached": 24576,
            "arena_bytes": 0,
            "streamed_kv_bytes": 0,
            "pages": 65536,
            "kv_resident_cells": 0,
        },
    ),
    (plan_options(slots=1, context=32768, ngram_in_ram=True, host_memory=68719476736, ram_max=51539607552), PLAN_32K),
    (
        plan_options(slots=1, context=32768, working_per_card=570077184, checkpoints=0),
        PLAN_32K
        | {
            "working_per_card": 570077184,
            "free_per_card": 19821387520,
            "experts_cached": 19056,
            "arena_bytes": 11296128000,
            "checkpoint_bytes": 0,
        },
    ),
]
GOLDEN_ROWS = [
    ("sequences x context", "1 x 262,144"),
    ("cards", "2"),
    ("usable VRAM per card", "24,385,683,456 B (22.71 GiB)"),
    ("weights per card", "2,845,525,248 B (2.65 GiB)"),
    ("draft layer per card", "831,015,936 B (0.77 GiB)"),
    ("working memory per card (estimate)", "3,373,172,490 B (3.14 GiB)"),
    ("reserve per sequence per card", "504,848,384 B (0.47 GiB)"),
    ("free for experts per card", "16,831,121,398 B (15.68 GiB)"),
    ("experts cached", "15,936 of 24,576"),
    ("host arena", "17,680,896,000 B (16.47 GiB)"),
    ("streamed KV", "3,422,552,064 B (3.19 GiB)"),
    ("checkpoints", "8 x 118,407,168 B"),
    ("pinned host memory", "22,050,705,408 B (20.54 GiB)"),
    ("n-gram table", "28,800,138,240 B (26.82 GiB), read from the file"),
    ("host memory with working set (estimate)", "25,271,930,880 B (23.54 GiB)"),
    ("KV pages", "65,536 of 4 cells"),
]

GOLDEN_FIT = {
    "fit_card0": "Arc_Pro_B60,22.71GiB,IP_20.1.0,20_Xe_cores,PCIe_4.0_x8/22.71GiB/-",
    "fit_card1": "Arc_Pro_B60,22.71GiB,IP_20.1.0,20_Xe_cores,PCIe_4.0_x8/22.71GiB/-",
    "fit_experts": "-/332/389",
    "fit_working": "-/3.14GiB/3.14GiB",
    "fit_mem_available": "64.00GiB/23.54GiB/1.00GiB",
    "fit_memory_max": "-/-/-",
    "fit_ram_max": "-/-/-",
    "fit_arena": "-/16.47GiB/13.00GiB",
    "fit_pinned": "-/20.54GiB/-",
    "fit_swap": "8.00GiB,cgroup:-/-/-",
    "fit_memlock": "unlimited/-/-",
    "fit_cpu": "Test_CPU,32_CPUs,16_cores,quota:none/16_workers_by_cores/16_workers",
    "fit_host_read": "-/-/32.7GB/s",
    "fit_loader": "6.50GB/s/-/8_threads",
    "fit_ngram": "80us_a_4KiB_read/file/file",
    "fit_copy0": "-/-/19.0GB/s",
    "fit_copy1": "-/-/19.0GB/s",
}


@pytest.mark.parametrize(("options", "expected"), GOLDEN)
def test_qwen4exps_plan_is_what_it_was(options: PlanOptions, expected: dict[str, int]):
    p = plan(model_memory(TABLE, options.cards), options)
    assert {name: getattr(p, name) for name in expected} == expected
    assert p.tiers is None
    assert p.card_layer_experts == ()
    assert p.host_caches_bytes == 0


def test_qwen4exps_plan_rows_are_what_they_were():
    assert plan(model_memory(TABLE), plan_options()).rows() == GOLDEN_ROWS


def test_qwen4exps_fit_report_is_what_it_was():
    p = plan(model_memory(TABLE), plan_options(host_memory=64 * GIB))
    the_host = Host(
        mem_total=90 * GIB,
        mem_available=64 * GIB,
        swap_total=8 * GIB,
        cgroup_memory_max=None,
        cgroup_swap_max=None,
        memlock=None,
        cpus=32,
        cpu_quota=None,
        physical_cores=16,
        cpu_flags=frozenset(),
        cpu_model="Test CPU",
    )
    card = Card("Arc Pro B60", "0000:03:00.0", 24_385_683_456, 0xE20B, (20 << 22) | (1 << 14), 20, 4, 8, 16 * 10**9)
    facts = EngineFacts(
        cards=2,
        slots=1,
        max_context=262_144,
        pages=65_536,
        checkpoints=8,
        experts_cached=389,
        vram_used=(),
        host_pinned=13 * GIB,
        version="t",
        host_read_bytes_per_s=32.7e9,
        loader_threads=8,
        loader_bytes_per_s=6.5e9,
        ngram_read_us=80.0,
        copy_bytes_per_s=(19e9, 19e9),
        expert_budget=(p.free_per_card, p.free_per_card),
    )
    rows = (
        fit.card_rows([card, card], p, 389, p.working_per_card)
        + fit.host_rows(the_host, p, 13 * GIB, GIB)
        + fit.cpu_rows(the_host, 16, 32.7e9)
        + fit.storage_rows(p, facts)
        + fit.tier_rows(p, 389, GIB)
    )
    assert fit.info(rows) == GOLDEN_FIT


def _banks(count: int) -> BankLayout:
    target = tuple(ExpertBank(i, i, 100, 6, 8, 32, 8) for i in range(count))
    return BankLayout(target, tuple(range(count + 1)))


def three_tiers(**more: object) -> ModelMemory:
    """Four layers of 100 experts, 8 MiB each in the first two layers and 12 MiB in the last two; 3 GiB of weights and
    working memory leave each 4 GiB card 1 GiB for experts. The host's other figures are 1 GiB of rings and caches."""
    sizes = {
        "cards": 2,
        "weights_per_card": 2 * GIB,
        "draft_per_card": 0,
        "working_per_card": GIB,
        "banks": _banks(4),
        "packed_cache": True,
        "expert_bytes": 10 * MIB,
        "kv_cell_per_card": 0,
        "indexer_cell_per_card": 0,
        "state_per_card": 0,
        "draft_kv_per_card": 0,
        "resident_cells": 0,
        "kv_cell_host": 0,
        "draft_kv_host": 0,
        "checkpoint_bytes": 0,
        "max_context": 4096,
        "trained_context": 4096,
        "ngram_bytes": 0,
        "layer_expert_bytes": (8 * MIB, 8 * MIB, 12 * MIB, 12 * MIB),
        "ssd_tier": True,
        "engram_cache": 256 * MIB,
        "ssd_staging_ring": 256 * MIB,
        "prompt_host_ring": 512 * MIB,
    }
    return ModelMemory(**{**sizes, **more})  # pyright: ignore[reportArgumentType]


def options(host_gib: float | None) -> PlanOptions:
    limit = None if host_gib is None else round(host_gib * GIB)
    return plan_options(usable_vram=4 * GIB, context=4096, checkpoints=0, host_working=GIB, host_memory=limit)


def test_three_tiers_from_what_the_host_has():
    """1 GiB beside the working set, the rings and the headroom: 256 MiB a layer, in whole experts."""
    assert SSD_TIER_HEADROOM == 24 * GIB
    p = plan(three_tiers(), options(24 + 1 + 1 + 1))
    t = p.tiers
    assert t is not None
    assert t.vram == (64, 64, 42, 43)
    assert t.arena == (32, 32, 21, 21)
    assert t.ssd == (4, 4, 37, 36)
    assert p.card_layer_experts == (t.vram, t.vram)
    assert p.experts_cached == sum(t.vram)
    assert p.arena_bytes == t.bytes_of(t.arena) == 1016 * MIB
    assert t.bytes_of(t.ssd) == 940 * MIB
    assert p.host_bytes == p.arena_bytes + GIB + GIB
    assert any(name == "SSD tier, experts a layer" and value.startswith("4-37,") for name, value in p.rows())


@pytest.mark.parametrize("limit", [0, 17, 100])
def test_fixed_expert_cap_moves_the_rest_to_the_lower_tiers(limit: int):
    p = plan(three_tiers(), replace(options(27), experts_per_layer=limit))
    t = p.tiers
    assert t is not None
    assert t.vram == tuple(min(limit, count) for count in (64, 64, 42, 43))
    assert t.arena == (32, 32, 21, 21)
    assert all(g + h + d == 100 for g, h, d in zip(t.vram, t.arena, t.ssd, strict=True))


@pytest.mark.parametrize("limit", [-1, 101])
def test_invalid_expert_cap(limit: int):
    with pytest.raises(PlanError, match="--experts"):
        plan(three_tiers(), replace(options(27), experts_per_layer=limit))


def test_the_arena_is_capped_by_what_is_left_to_hold():
    p = plan(three_tiers(), options(100))
    t = p.tiers
    assert t is not None
    assert t.ssd == (0, 0, 0, 0)
    assert t.arena == (36, 36, 58, 57)
    assert p.arena_bytes == 1956 * MIB


def test_the_streamed_kv_and_checkpoints_come_out_of_the_arena():
    """512 MiB of KV (1,024 pages of 4 cells, 128 KiB a cell) and 512 MiB of checkpoints, on top of the host above."""
    m = three_tiers(kv_cell_host=128 * 1024, checkpoint_bytes=256 * MIB)
    o = plan_options(
        usable_vram=4 * GIB, context=4096, checkpoints=2, host_working=GIB, host_memory=(24 + 1 + 1 + 1 + 1) * GIB
    )
    p = plan(m, o)
    assert p.streamed_kv_bytes + p.checkpoint_bytes == GIB
    assert p.arena_bytes == 1016 * MIB


@pytest.mark.parametrize("host_gib", [24 + 2, 3.0, 2.0, None])
def test_an_arena_that_does_not_fit_is_a_plan_with_all_on_the_ssd(host_gib: float | None):
    p = plan(three_tiers(), options(host_gib))
    t = p.tiers
    assert t is not None
    assert p.arena_bytes == 0
    assert t.arena == (0, 0, 0, 0)
    assert t.ssd == (36, 36, 58, 57)


def test_a_host_short_of_the_memory_outside_the_arena_is_still_refused():
    with pytest.raises(PlanError, match=r"Engram cache and staging rings 1\.0"):
        plan(three_tiers(), options(1.5))


def test_the_ram_max_limit_sizes_the_arena():
    o = plan_options(
        usable_vram=4 * GIB, context=4096, checkpoints=0, host_working=GIB, host_memory=100 * GIB, ram_max=27 * GIB
    )
    assert plan(three_tiers(), o).arena_bytes == 1016 * MIB


def test_the_ngram_table_in_ram_comes_out_of_the_arena():
    o = plan_options(
        usable_vram=4 * GIB, context=4096, checkpoints=0, host_working=GIB, host_memory=27 * GIB, ngram_in_ram=True
    )
    assert plan(three_tiers(ngram_bytes=GIB), o).arena_bytes == 0


def test_the_headroom_applies_only_with_an_ssd_tier():
    """Without an SSD tier the arena holds every expert VRAM does not, on a host under the headroom too."""
    p = plan(three_tiers(ssd_tier=False, engram_cache=0, ssd_staging_ring=0, prompt_host_ring=0), options(20))
    assert p.tiers is None
    assert p.card_layer_experts[0] == (64, 64, 42, 43)
    assert p.arena_bytes == 1956 * MIB


@pytest.mark.parametrize("fuller", [0, 1])
def test_unequal_cards_get_exact_weights(fuller: int):
    """One card has 512 MiB more for experts, in either position; a layer caches what the fuller card can hold."""
    weights = (2 * GIB, GIB + 512 * MIB) if fuller == 0 else (GIB + 512 * MIB, 2 * GIB)
    free = (GIB, GIB + 512 * MIB) if fuller == 0 else (GIB + 512 * MIB, GIB)
    held = ((64, 64, 42, 43), (96, 96, 64, 64)) if fuller == 0 else ((96, 96, 64, 64), (64, 64, 42, 43))
    p = plan(three_tiers(card_weights=weights), options(27))
    t = p.tiers
    assert t is not None
    assert p.card_weights == weights
    assert p.weights_per_card == 2 * GIB
    assert p.card_free == free
    assert p.free_per_card == GIB
    assert p.card_layer_experts == held
    assert t.vram == (64, 64, 42, 43)
    assert (f"weights on card {1 - fuller}", f"{GIB + 512 * MIB:,} B (1.50 GiB)") in p.rows()


@pytest.mark.parametrize("free", [(28 * MIB, 27 * MIB), (27 * MIB, 28 * MIB), (27 * MIB, 27 * MIB)])
def test_a_roomier_card_never_costs_vram_experts(free: tuple[int, int]):
    """The fill runs on the smallest budget: 1 MiB more on one card does not lose an expert that both cards can hold."""
    sizes = {"banks": _banks(2), "layer_expert_bytes": (14 * MIB, 16 * MIB)}
    p = plan(three_tiers(card_weights=(3 * GIB - free[0], 3 * GIB - free[1]), **sizes), options(None))
    assert p.card_free == free
    t = p.tiers
    assert t is not None
    assert t.vram == (1, 2)
    assert t.bytes_of(t.vram) // 2 <= min(free)


@pytest.mark.parametrize("weights", [(2 * GIB, GIB), (GIB, 2 * GIB)])
def test_unequal_cards_with_one_count(weights: tuple[int, int]):
    """A uniform cache uses the count from the fuller card."""
    m = three_tiers(
        card_weights=weights,
        layer_expert_bytes=(),
        uniform_cache=True,
        ssd_tier=False,
        engram_cache=0,
        ssd_staging_ring=0,
    )
    p = plan(m, options(None))
    assert p.card_layer_experts == ()
    assert p.experts_cached == GIB // (5 * MIB)
    assert p.arena_bytes == (400 - p.experts_cached) * 10 * MIB


@pytest.mark.parametrize("weights", [(3 * GIB, GIB), (GIB, 3 * GIB)])
def test_a_card_short_names_the_fullest_cards_weights_and_prompt_staging(weights: tuple[int, int]):
    m = three_tiers(card_weights=weights, prompt_staging_per_card=GIB)
    with pytest.raises(PlanError, match=r"the weights take 3.00.*prompt staging 1.00"):
        plan(m, options(27))


@pytest.mark.parametrize(
    "more", [{"card_weights": (GIB,)}, {"layer_expert_bytes": (MIB,)}], ids=["card_weights", "layer_expert_bytes"]
)
def test_figures_of_the_wrong_length_are_an_error(more: dict[str, object]):
    with pytest.raises(ValueError, match=" for "):
        three_tiers(**more)


def test_memory_requires_a_bank_layout():
    with pytest.raises(ValueError, match="expert bank layout"):
        three_tiers(banks=None)


def test_the_report_at_uniform_routing():
    p = plan(three_tiers(), options(27))
    rows = {r.key: r for r in fit.tier_rows(p)}
    assert rows["tier_vram"].plan == "42-64_a_layer,2.00GiB"
    assert rows["tier_arena"].plan == "21-32_a_layer,0.99GiB"
    assert rows["tier_ssd"].plan == "4-37_a_layer,0.92GiB"
    # 6 x (0.04 + 0.04 + 0.37 + 0.36) reads, of 8 MiB in the first two layers and 12 MiB in the others.
    assert rows["ssd_token"].plan == f"4.9_reads,{fit.gib(round(56.4 * MIB))},uniform_routing"
    assert rows["process_huge"].host == ""
    assert rows["tier_vram"].core == ""


def test_the_report_from_a_hit_curve():
    """Half the experts serve 75% of routings: each tier's share follows the curve, and SSD reads shrink."""
    p = plan(three_tiers(hit_curve=((0.5, 0.75),)), options(27))
    t = p.tiers
    assert t is not None
    shares = t.routing_shares()
    assert shares is not None
    vram_at = [0.75 + (n / 100 - 0.5) * 0.5 if n >= 50 else n / 100 * 1.5 for n in t.vram]
    held_at = [0.75 + ((v + a) / 100 - 0.5) * 0.5 for v, a in zip(t.vram, t.arena, strict=True)]
    assert shares[0] == pytest.approx(sum(vram_at) / 4)
    assert shares[1] == pytest.approx((sum(held_at) - sum(vram_at)) / 4)
    assert shares[2] == pytest.approx(1 - sum(held_at) / 4)
    assert sum(shares) == pytest.approx(1)
    rows = {r.key: r for r in fit.tier_rows(p)}
    assert rows["tier_ssd"].plan.endswith(f",{shares[2]:.1%}_of_routings")
    assert "uniform" not in rows["ssd_token"].plan
    reads, _ = t.ssd_per_token()
    assert reads == pytest.approx(6 * 4 * shares[2])


def test_the_cores_mean_does_not_determine_any_tier_size():
    p = plan(three_tiers(), options(27))
    t = p.tiers
    assert t is not None
    assert t.bytes_of((48, 48, 32, 32)) != t.bytes_of((32, 32, 48, 48))
    for mean in (40, sum(t.vram) // 4):
        rows = {row.key: row for row in fit.tier_rows(p, mean)}
        assert rows["tier_vram"].plan.startswith("42-64_a_layer")
        assert rows["tier_vram"].core == f"{mean}_a_layer,mean"
        assert not any(rows[key].core for key in ("tier_arena", "tier_ssd", "ssd_token"))


def test_huge_pages_are_reported_as_the_whole_process():
    """More huge pages than arena is no coverage figure: an n-gram table in RAM counts too."""
    p = plan(three_tiers(), options(27))
    row = next(r for r in fit.tier_rows(p, 50, 2 * GIB) if r.key == "process_huge")
    assert row.name == "process memory in huge pages"
    assert row.host == "2.00GiB"


def test_the_report_after_a_load_holds_the_tiers(monkeypatch: pytest.MonkeyPatch):
    """The core caches 40 a layer, and the process has 3 GiB in huge pages."""
    monkeypatch.setattr(fit, "anon_huge_pages", lambda: 3 * GIB)
    p = plan(three_tiers(), options(27))
    the_host = Host(
        mem_total=90 * GIB,
        mem_available=64 * GIB,
        swap_total=0,
        cgroup_memory_max=None,
        cgroup_swap_max=None,
        memlock=None,
        cpus=4,
        cpu_quota=None,
        physical_cores=2,
        cpu_flags=frozenset(),
        cpu_model="Test CPU",
    )
    card = Card("Arc Pro B60", "0000:03:00.0", 4 * GIB, 0xE20B, (20 << 22) | (1 << 14), 20, 4, 8, 16 * 10**9)
    facts = EngineFacts(
        cards=2,
        slots=1,
        max_context=4096,
        pages=1024,
        checkpoints=0,
        experts_cached=40,
        vram_used=(),
        host_pinned=GIB,
        version="t",
    )
    rows = {r.key: r for r in report(the_host, [card, card], p, 2, facts)[0]}
    assert rows["tier_vram"].core == "40_a_layer,mean"
    assert rows["process_huge"].host == "3.00GiB"


def test_prompt_staging_reports_device_and_host_bytes():
    m = three_tiers(prompt_staging_per_card=400 * MIB)
    rows = {r.key: r for r in fit.tier_rows(plan(m, options(27)))}
    assert rows["prompt_staging"].plan == "0.39GiB_VRAM,0.50GiB_arena"
    assert plan(m, options(27)).free_per_card == GIB - 400 * MIB


def test_anon_huge_pages(tmp_path: Path):
    rollup = tmp_path / "smaps_rollup"
    rollup.write_text("Rss:   1024 kB\nAnonHugePages:   2048 kB\n")
    assert fit.anon_huge_pages(rollup) == 2 * MIB
    assert fit.anon_huge_pages(tmp_path / "none") is None


def test_flash_next_only_allocates_the_ring_when_experts_spill():
    m = model_memory(TABLE)
    assert m.ssd_tier
    assert len(set(m.layer_expert_bytes)) > 1
    assert sum(m.layer_expert_bytes) * (m.experts // m.layers) == m.expert_bytes * m.experts
    assert {b.used for b in m.banks.target} == {TABLE.field(f"{TABLE.architecture}.expert_used_count")}
    full = plan(m, plan_options(host_memory=64 * GIB))
    assert not full.ssd_staging_bytes
    assert full.tiers is None
    cold = plan(m, plan_options(ram_max=12 * GIB))
    assert cold.tiers
    assert cold.ssd_staging_bytes == m.ssd_staging_ring > 0
    assert cold.host_bytes <= 12 * GIB
    assert cold.experts_cached == sum(cold.tiers.vram)
    assert sum(cold.tiers.arena) > 0
    assert sum(cold.tiers.ssd) > 0
    for v, h, s in zip(cold.tiers.vram, cold.tiers.arena, cold.tiers.ssd, strict=True):
        assert v + h + s == m.experts // m.layers


def test_exact_piece_memlock_excludes_trimmed_alignment_padding():
    model = model_memory(TABLE)
    opts = plan_options(host_memory=100 * GIB, hugetlb_pool=0)
    assert not plan(model, replace(opts, arena_memlock=GIB - 1)).arena_bytes
    assert 0 < plan(model, replace(opts, arena_memlock=GIB)).arena_bytes <= GIB


@pytest.mark.parametrize("pieces", [0, 3])
def test_memlock_limits_ordinary_not_reserved_arena_pieces(pieces: int):
    m = model_memory(TABLE)
    p = plan(m, plan_options(host_memory=100 * GIB, arena_memlock=8 * MIB, hugetlb_pool=pieces * GIB))
    assert p.tiers
    assert sum(p.tiers.ssd)
    assert p.arena_bytes <= pieces * GIB
    assert p.arena_hugetlb_claim == pieces * GIB
    assert p.arena_bytes >= pieces * GIB - 4 * max(m.layer_expert_bytes)


def bank_ledger(counts: tuple[int, int]) -> ModelMemory:
    target = (ExpertBank(12, 1, counts[0], 4, 8, 64, 8), ExpertBank(19, 4, counts[1], 8, 8, 32, 8))
    draft = (ExpertBank(20, 0, 16, 2, 4, 16, 4),)
    return three_tiers(
        cards=1,
        packed_cache=False,
        banks=BankLayout(target, (0, 3, 6), draft),
        weights_per_card=0,
        working_per_card=0,
        expert_bytes=0,
        layer_expert_bytes=(MIB, 2 * MIB),
        engram_cache=0,
        ssd_staging_ring=0,
        prompt_host_ring=0,
    )


@pytest.mark.parametrize(
    ("counts", "size", "vram"),
    [((160, 160), 480, (160, 160)), ((64, 256), 576, (64, 218)), ((256, 64), 384, (256, 64))],
)
def test_bank_ledgers(counts: tuple[int, int], size: int, vram: tuple[int, int]):
    model = bank_ledger(counts)
    opts = replace(options(None), cards=1, usable_vram=500 * MIB)
    for limit in (None, 0, 128):
        placed = plan(model, replace(opts, experts_per_layer=limit))
        t = placed.tiers
        assert t is not None
        assert t.bytes_of(counts) == size * MIB
        assert t.bytes_of(t.vram) <= 500 * MIB
        assert t.vram == (vram if limit is None else tuple(min(n, limit) for n in counts))
        assert t.arena == (0, 0)
        assert t.ssd == tuple(e - g for e, g in zip(counts, t.vram, strict=True))
        assert placed.experts_cached == sum(t.vram)
        assert placed.experts_total == sum(counts)
    disk = plan(model, replace(opts, experts_per_layer=0)).tiers
    assert disk is not None
    assert disk.ssd_per_token() == (12, 20 * MIB)
    with pytest.raises(PlanError, match="--experts"):
        plan(model, replace(opts, experts_per_layer=max(counts) + 1))


def test_different_k_weights_the_profile_and_traffic():
    model = replace(bank_ledger((64, 256)), hit_curve=((0.5, 0.75),))
    p = plan(model, replace(options(None), cards=1, usable_vram=320 * MIB))
    t = p.tiers
    assert t is not None
    assert t.vram == (64, 128)
    assert t.routing_shares() == pytest.approx((10 / 12, 0, 2 / 12))
    assert t.ssd_per_token() == (2, 4 * MIB)
    assert next(r for r in fit.tier_rows(p) if r.key == "ssd_token").plan.startswith("2.0_reads")


def test_rank_slices_round_each_bank_before_the_next():
    model = replace(
        bank_ledger((64, 256)), cards=2, rank_slot_bytes=((MIB // 4, 3 * MIB // 4), (MIB // 2, 3 * MIB // 2))
    )
    opts = replace(
        options(None), cards=2, usable_vram=144 * MIB, card_vram=(144 * MIB, 448 * MIB), vm_blocks=(8 * MIB, 32 * MIB)
    )
    for delta in (-1, 0, 1):
        p = plan(model, replace(opts, card_vram=(144 * MIB, 448 * MIB + delta)))
        t = p.tiers
        assert t is not None
        assert t.vram[0] == 64
        assert t.vram[1] == (234 if delta < 0 else 256)
        for rank, block in enumerate(opts.vm_blocks):
            payload = (n * row[rank] for n, row in zip(t.vram, model.rank_slot_bytes, strict=True))
            assert sum(-(-n // block) * block for n in payload) <= p.card_free[rank]
    empty = plan(model, replace(opts, card_vram=(144 * MIB, 1))).tiers
    assert empty is not None
    assert empty.vram == (0, 0)
    with pytest.raises(ValueError, match="each rank"):
        replace(model, rank_slot_bytes=((1,), (1, 2)))
    with pytest.raises(ValueError, match="coupled"):
        replace(model, uniform_cache=True)


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("stage", [20 * MIB, 21 * MIB])
def test_cache_can_be_cheaper_than_staging(grouped: bool, stage: int):
    m = three_tiers(
        uniform_cache=True,
        staging_per_uncached=stage,
        groups=((0, 1),) if grouped else (),
        group_layers=((0, 4),) if grouped else (),
    )
    budget = 3 * GIB + 2000 * MIB
    full = replace(options(None), usable_vram=budget)
    p = plan(m, full)
    assert p.experts_cached == m.experts
    assert not p.prompt_staging_per_card
    with pytest.raises(PlanError, match="prompt staging"):
        plan(m, replace(full, usable_vram=budget - 1))
    if stage > 20 * MIB:
        with pytest.raises(PlanError, match="--experts"):
            plan(m, replace(full, experts_per_layer=99))


@pytest.mark.parametrize("ranked", [False, True])
def test_full_cache_still_rejects_more_experts_than_the_bank(ranked: bool):
    m = three_tiers(uniform_cache=True, staging_per_uncached=2 * MIB, ssd_tier=False)
    if ranked:
        m = replace(m, rank_slot_bytes=tuple((size // 2, size // 2) for size in m.expert_sizes))
    opts = replace(options(None), usable_vram=8 * GIB, experts_per_layer=100)
    full = plan(m, opts)
    assert full.experts_cached == m.experts
    assert full.prompt_staging_per_card == 0
    assert full.arena_bytes == 0
    with pytest.raises(PlanError, match="--experts must be between 0 and 100"):
        plan(m, replace(opts, experts_per_layer=200))


def test_uniform_plan_counts_only_whole_cache_columns():
    m = three_tiers(uniform_cache=True, staging_per_uncached=2 * MIB, ssd_tier=False)
    p = plan(m, options(None))
    width = (GIB - 100 * 2 * MIB) // (18 * MIB)
    assert p.experts_cached == width * 4
    assert p.prompt_staging_per_card == (100 - width) * 2 * MIB
    assert p.arena_bytes == (100 - width) * 40 * MIB


def test_ranked_cache_uses_the_shared_staging_rate_when_no_card_overrides_it():
    model = replace(
        bank_ledger((32, 32)),
        cards=2,
        uniform_cache=True,
        rank_slot_bytes=((MIB // 4, 3 * MIB // 4), (MIB // 2, 3 * MIB // 2)),
        ssd_tier=False,
    )
    opts = replace(options(None), cards=2, usable_vram=24 * MIB, card_vram=(24 * MIB, 58 * MIB), vm_blocks=(MIB, MIB))
    # Rank 1 fits 25 columns without staging. At 24, 54 MiB of weights and 4 MiB of staging fit exactly.
    assert plan(model, opts).experts_cached == 50
    scalar = replace(model, staging_per_uncached=MIB // 2)
    cards = replace(model, uniform_cache=False, card_staging_per_uncached=(MIB // 2,) * 2)
    p = plan(scalar, opts)
    assert p == plan(cards, opts)
    assert p.experts_cached == 48
    assert p.prompt_staging_per_card == 4 * MIB
    assert p.arena_bytes == 24 * MIB
    with pytest.raises(ValueError, match="staging"):
        replace(model, card_staging_per_uncached=(MIB,))


def test_smaller_common_cache_must_still_fit_both_staging_slots():
    model = replace(
        bank_ledger((32, 32)),
        cards=2,
        uniform_cache=True,
        rank_slot_bytes=((MIB // 4, 3 * MIB // 4), (MIB // 2, 3 * MIB // 2)),
        card_staging_per_uncached=(MIB // 2, MIB // 4),
    )
    opts = replace(
        options(None), cards=2, usable_vram=24 * MIB, card_vram=(24 * MIB, 69 * MIB), vm_blocks=(8 * MIB, MIB)
    )
    # Rank 0 fits 32, but rank 1 fits only 30. Until 16 the first rank
    # cannot drop a block, so it has no free space to stage the difference.
    result = plan(model, opts)
    assert result.experts_cached == 2 * 16
    reverse = replace(
        model,
        rank_slot_bytes=tuple(row[::-1] for row in model.rank_slot_bytes),
        card_staging_per_uncached=model.card_staging_per_uncached[::-1],
    )
    swapped = replace(opts, card_vram=opts.card_vram[::-1], vm_blocks=opts.vm_blocks[::-1])
    assert plan(reverse, swapped).experts_cached == result.experts_cached


def test_bank_counts_set_full_kv_boundary():
    m = replace(
        bank_ledger((64, 256)),
        host_kv_only_if_streamed=True,
        kv_cell_per_card=1024,
        kv_cell_host=1024,
        resident_cells=64,
        min_stream_pages=4,
    )
    opts = replace(options(None), cards=1, context=4096, vm_blocks=(2 * MIB,))
    minimum = (576 + 4) * MIB
    for delta in (-1, 0, 1):
        p = plan(m, replace(opts, usable_vram=minimum + delta))
        assert p.kv_resident_cells == (64 if delta < 0 else 0)
        assert p.streamed_kv_bytes == (4 * MIB if delta < 0 else 0)
    with pytest.raises(PlanError, match="resident pages"):
        plan(m, replace(opts, kv_resident=12))
    assert plan(m, replace(opts, kv_resident=16)).kv_resident_cells == 16
