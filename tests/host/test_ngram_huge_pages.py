"""The n-gram table in the reserved huge pages the arena leaves (ADR-0070): the plan, `--ngram-ram`'s modes and the fit
report, on a host read from a made-up /proc/meminfo."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from engine import fit, host
from engine.api.interface import EngineFacts
from engine.memory_plan import (
    ARENA_PIECE,
    GIB,
    NGRAM_CACHE_ROWS,
    MemoryPlan,
    PlanError,
    PlanOptions,
    ngram_auto,
    ngram_fits,
    plan,
)
from engine.models.qwen4exp.memory import model_memory
from engine.models.qwen4exp.tensors import from_tsv
from engine.process import ngram_placement
from tests.helpers import plan_options

MODEL = model_memory(from_tsv())
ROW = MODEL.ngram_row_bytes + 8
"""A cache row and its tag, bytes."""
MEM_TOTAL = 125 * GIB


def a_host(tmp_path: Path, free_pages: int = 36, page_kib: int = 1024 * 1024, available_gib: int = 20) -> host.Host:
    (tmp_path / "proc/self").mkdir(parents=True)
    (tmp_path / "proc/meminfo").write_text(
        f"MemTotal: {MEM_TOTAL // 1024} kB\nMemAvailable: {available_gib * 1024 * 1024} kB\n"
        f"HugePages_Total: {free_pages}\nHugePages_Free: {free_pages}\nHugePages_Rsvd: 0\n"
        f"Hugepagesize: {page_kib} kB\n"
    )
    return host.read(tmp_path, affinity={0})


def options_for(h: host.Host, hugepages: bool = True, **more: object) -> PlanOptions:
    """Three slots of 262,144 positions on cards whose arena is about 17 GiB at the plan's count."""
    o = plan_options(
        slots=3,
        context=262_144,
        usable_vram=24 * GIB,
        host_memory=h.memory_limit,
        hugetlb_pool=(h.huge_pages_free or 0) if hugepages else None,
        huge_page=h.huge_page_size or 2 * 2**20,
    )
    return replace(o, **more)  # pyright: ignore[reportArgumentType]


def placed(o: PlanOptions, mode: str = "auto") -> MemoryPlan:
    in_ram, huge = ngram_placement(mode, plan(MODEL, o), MEM_TOTAL)
    return plan(MODEL, replace(o, ngram_in_ram=in_ram, ngram_hugetlb=huge))


def test_the_model_gives_the_tables_rows():
    assert MODEL.ngram_row_bytes == 90
    assert MODEL.ngram_bytes == 320_001_536 * 90


def test_the_host_gives_the_huge_page_size(tmp_path: Path):
    h = a_host(tmp_path)
    assert h.huge_pages_free == 36 * GIB
    assert h.huge_page_size == GIB


def test_the_arena_keeps_its_pieces_at_its_largest(tmp_path: Path):
    p = plan(MODEL, options_for(a_host(tmp_path)))
    assert p.arena_bytes == (512 - 326) * 48 * MODEL.expert_bytes
    # The bound: 16 experts a layer (5% of 326, rounded) fewer cached than the plan's count.
    assert p.experts_per_layer == 326
    assert p.arena_bound_bytes == (512 - 310) * 48 * MODEL.expert_bytes
    assert p.arena_hugetlb_claim == (-(-p.arena_bound_bytes // ARENA_PIECE) + 1) * ARENA_PIECE == 20 * GIB
    assert p.hugetlb_left == 16 * GIB


def test_the_cache_fills_the_pages_the_arena_leaves(tmp_path: Path):
    p = placed(options_for(a_host(tmp_path)))
    assert not p.options.ngram_in_ram
    assert p.options.ngram_hugetlb == 16 * GIB
    assert p.ngram_cache_rows == 16 * GIB // ROW > 160_000_000
    assert p.arena_hugetlb_claim + p.options.ngram_hugetlb <= 36 * GIB
    # The cache's pages are outside MemAvailable: the host total is as with the table in the file.
    assert p.host_bytes == plan(MODEL, options_for(a_host(tmp_path / "b"))).host_bytes


def test_the_whole_table_goes_in_huge_pages_when_they_hold_it(tmp_path: Path):
    p = placed(options_for(a_host(tmp_path, free_pages=60)))
    assert p.options.ngram_in_ram
    assert p.options.ngram_hugetlb == 27 * GIB
    assert p.ngram_host_bytes == 0
    assert p.ngram_cache_rows == 0
    assert p.host_bytes == plan(MODEL, options_for(a_host(tmp_path / "b", free_pages=60))).host_bytes


def test_the_table_is_split_when_the_host_holds_the_rest_under_the_margin(tmp_path: Path):
    h = a_host(tmp_path, available_gib=100)
    p = placed(options_for(h))
    assert p.options.ngram_in_ram
    assert p.options.ngram_hugetlb == 16 * GIB
    assert p.ngram_host_bytes == MODEL.ngram_bytes - 16 * GIB
    assert p.ngram_cache_rows == 0
    # The margin covers only the part outside the reserved pages: the whole table would not fit in ordinary memory.
    assert not ngram_fits(plan(MODEL, options_for(h)), MEM_TOTAL)


def test_two_mib_pages_round_to_whole_pages(tmp_path: Path):
    p = placed(options_for(a_host(tmp_path, free_pages=36 * 512 + 3, page_kib=2048)))
    # The arena's claim is whole pieces; the three pages past them go to the cache.
    assert p.options.ngram_hugetlb == 16 * GIB + 3 * 2 * 2**20


def test_too_few_pages_for_more_than_the_default_cache_take_none(tmp_path: Path):
    p = plan(MODEL, options_for(a_host(tmp_path, free_pages=20)))
    assert p.hugetlb_left == 0
    assert ngram_auto(p, MEM_TOTAL) == (False, 0)
    assert p.ngram_cache_rows == NGRAM_CACHE_ROWS


@pytest.mark.parametrize("available_gib", [40, 100, 120])
def test_without_hugepages_auto_is_as_before(tmp_path: Path, available_gib: int):
    p = plan(MODEL, options_for(a_host(tmp_path, available_gib=available_gib), hugepages=False))
    assert ngram_placement("auto", p, MEM_TOTAL) == (ngram_fits(p, MEM_TOTAL), 0)
    assert p.hugetlb_left == 0
    assert p.arena_hugetlb_claim == 0


@pytest.mark.parametrize("hugepages", [False, True])
def test_on_and_off_take_no_huge_pages(tmp_path: Path, hugepages: bool):
    p = plan(MODEL, options_for(a_host(tmp_path, available_gib=40), hugepages=hugepages))
    assert ngram_placement("on", p, MEM_TOTAL) == (True, 0)
    assert ngram_placement("off", p, MEM_TOTAL) == (False, 0)


def facts(**more: object) -> EngineFacts:
    base = EngineFacts(
        cards=2,
        slots=3,
        max_context=262_144,
        pages=196_608,
        checkpoints=8,
        experts_cached=326,
        vram_used=(),
        vram_free=(),
        host_pinned=17 * GIB,
        timing_fd=-1,
        version="t",
        ngram_read_us=76.0,
        ngram_cache_rows=NGRAM_CACHE_ROWS,
    )
    return replace(base, **more)  # pyright: ignore[reportArgumentType]


def test_the_fit_report_says_where_the_table_went(tmp_path: Path):
    p = placed(options_for(a_host(tmp_path)))
    budget = p.host_page_budget()
    p = replace(
        p,
        options=replace(p.options, kv_hugetlb=budget.kv, checkpoint_hugetlb=budget.checkpoints),
    )
    rows = fit.info(
        fit.storage_rows(
            p,
            facts(
                ngram_cache_rows=p.ngram_cache_rows,
                arena_huge_bytes=p.arena_hugetlb_claim,
                ngram_huge_bytes=16 * GIB,
            ),
        )
    )
    assert (
        rows["fit_ngram"]
        == "76us_a_4KiB_read/file,cache_175.3M_rows,16.00GiB_huge/file,cache_175.3M_rows,16.00GiB_huge"
    )
    assert (
        rows["fit_hugetlb"] == "36.00GiB/arena_20.00GiB,ngram_16.00GiB,kv_0.00GiB,ckpt_0.00GiB/"
        "arena_20.00GiB,ngram_16.00GiB,kv_0.00GiB,ckpt_0.00GiB"
    )
    whole = placed(options_for(a_host(tmp_path / "b", free_pages=60)))
    assert fit.info(fit.storage_rows(whole, facts(ngram_in_ram=True, ngram_huge_bytes=27 * GIB)))["fit_ngram"] == (
        "76us_a_4KiB_read/RAM,27.00GiB_huge/RAM,27.00GiB_huge"
    )


def test_the_fit_report_without_hugepages_is_as_before(tmp_path: Path):
    p = placed(options_for(a_host(tmp_path, available_gib=40), hugepages=False))
    rows = fit.info(fit.storage_rows(p, facts()))
    assert rows["fit_ngram"] == "76us_a_4KiB_read/file/file"
    assert "fit_hugetlb" not in rows


def test_the_plan_rows_name_both_claims(tmp_path: Path):
    p = placed(options_for(a_host(tmp_path)))
    rows = dict(p.rows())
    assert rows["n-gram cache"] == f"{p.ngram_cache_rows:,} rows"
    assert rows["reserved huge pages kept for the arena at its largest"].endswith("(20.00 GiB)")
    assert rows["n-gram table or cache in reserved huge pages"].endswith("(16.00 GiB)")
    without = plan(MODEL, options_for(a_host(tmp_path / "b", available_gib=40), hugepages=False))
    assert "n-gram cache" not in dict(without.rows())


def test_host_page_budget_strict_adr0070_order(tmp_path: Path):
    """Arena and n-gram take priority over KV and checkpoints (ADR-0070)."""
    # Pool 36 GiB: arena keeps 20 GiB, n-gram cache fills all remaining 16 GiB -> kv & checkpoints get 0.
    p = placed(options_for(a_host(tmp_path, free_pages=36)))
    budget = p.host_page_budget()
    assert (budget.arena, budget.ngram, budget.kv, budget.checkpoints, budget.unassigned) == (
        20 * GIB,
        16 * GIB,
        0,
        0,
        0,
    )

    # Pool 48 GiB with n-gram cache capped at 14 GiB -> 14 GiB remains for KV and checkpoints.
    p48 = plan(MODEL, replace(options_for(a_host(tmp_path / "c", free_pages=48)), ngram_hugetlb=14 * GIB))
    b48 = p48.host_page_budget()
    assert b48.arena == 20 * GIB
    assert b48.ngram == 14 * GIB
    assert b48.kv > 0
    assert b48.kv == -(-p48.streamed_kv_bytes // GIB) * GIB
    assert b48.checkpoints > 0
    assert b48.checkpoints == -(-p48.checkpoint_bytes // GIB) * GIB
    assert b48.arena + b48.ngram + b48.kv + b48.checkpoints + b48.unassigned == 48 * GIB

    # Partial fit refusal: leave enough huge pages for checkpoints (1 GiB), not enough for full KV (10 GiB).
    ckpt_only = plan(
        MODEL,
        replace(
            options_for(a_host(tmp_path / "d", free_pages=21)),
            ngram_hugetlb=0,
        ),
    )
    b_partial = ckpt_only.host_page_budget()
    assert b_partial.kv == 0
    assert b_partial.checkpoints == GIB
    assert b_partial.unassigned == 0


def test_kv_slab_packs_buffers_without_padding() -> None:
    from engine.models.qwen4 import setup as qwen4_setup  # noqa: PLC0415

    page = 2 << 20
    opts = plan_options(
        cards=2, slots=1, context=32_768, kv_tokens=34_888, kv_resident=32_768, hugetlb_pool=64 * GIB, huge_page=page
    )
    _, p = qwen4_setup.open_config(None, opts, draft=None)
    assert p.host_page_budget().kv == 181 * page


def test_host_page_budget_qwen4_streamed_pool_saves_ordinary_ram(tmp_path: Path):
    from engine.models.qwen4 import setup as qwen4_setup  # noqa: PLC0415

    h = a_host(tmp_path, free_pages=35, available_gib=25)
    opts = PlanOptions(
        cards=2,
        usable_vram=16 * GIB,
        slots=4,
        context=262_144,
        kv_tokens=524_288,
        checkpoints=4,
        hugetlb_pool=h.huge_pages_free,
        huge_page=h.huge_page_size or GIB,
    )
    _, base = qwen4_setup.open_config(None, opts, draft=None)
    budget = base.host_page_budget()
    assert budget.kv == 6 * GIB  # ~5.31 GiB rounded up to 1 GiB huge pages
    assert budget.checkpoints == GIB  # ~0.39 GiB rounded up to 1 GiB huge pages
    cfg, with_budget = qwen4_setup.open_config(
        None,
        replace(opts, kv_hugetlb=budget.kv, checkpoint_hugetlb=budget.checkpoints),
        draft=None,
    )
    assert cfg.hugetlb_vision
    tight, _ = qwen4_setup.open_config(
        None,
        replace(
            opts,
            hugetlb_pool=base.arena_hugetlb_claim + budget.kv + budget.checkpoints,
            kv_hugetlb=budget.kv,
            checkpoint_hugetlb=budget.checkpoints,
        ),
        draft=None,
    )
    assert not tight.hugetlb_vision
    saved = base.host_bytes - with_budget.host_bytes
    assert with_budget.checkpoint_staging_bytes == with_budget.checkpoint_bytes // opts.checkpoints
    assert saved == with_budget.streamed_kv_bytes + with_budget.checkpoint_bytes - with_budget.checkpoint_staging_bytes
    assert 5.5 * GIB < saved + with_budget.checkpoint_staging_bytes < 6.0 * GIB
    # Verify payload-only subtraction: never subtract page-rounded padding from host_bytes.
    assert with_budget.kv_reserved_bytes == with_budget.streamed_kv_bytes < budget.kv
    assert with_budget.checkpoint_reserved_bytes == with_budget.checkpoint_bytes < budget.checkpoints
    loaded = facts(kv_huge_bytes=with_budget.kv_reserved_bytes, checkpoint_huge_bytes=with_budget.checkpoint_bytes)
    row = fit.info(fit.storage_rows(with_budget, loaded))["fit_hugetlb"]
    assert row.endswith("kv_6.00GiB,ckpt_1.00GiB")


def test_host_page_budget_2mib_rounding_and_validation(tmp_path: Path):
    from engine.memory_plan import MIB  # noqa: PLC0415

    h = a_host(tmp_path, free_pages=30 * 512, page_kib=2048, available_gib=40)
    opts = options_for(h, slots=1, context=65_536, checkpoints=2, hugetlb_pool=30 * GIB, huge_page=2 * MIB)
    p = plan(MODEL, opts)
    b = p.host_page_budget()
    target_kv = p.streamed_kv_bytes - p.draft_kv_bytes
    assert b.kv == -(-target_kv // (2 * MIB)) * (2 * MIB)
    assert b.checkpoints == -(-p.checkpoint_bytes // (2 * MIB)) * (2 * MIB)
    assert b.kv % (2 * MIB) == 0
    assert b.checkpoints % (2 * MIB) == 0

    bad = replace(p, options=replace(p.options, ngram_hugetlb=p.hugetlb_left + GIB))
    with pytest.raises(ValueError, match="ngram_hugetlb"):
        bad.host_page_budget()


def test_reused_slab_budgets_must_still_fit_the_payload_and_pool():
    opts = plan_options(context=65_536, slots=1, checkpoints=4, huge_page=GIB, hugetlb_pool=64 * GIB)
    base = plan(MODEL, opts)
    placed = replace(opts, kv_hugetlb=GIB, checkpoint_hugetlb=GIB)
    assert plan(MODEL, placed).kv_reserved_bytes > 0
    with pytest.raises(PlanError, match="kv_hugetlb"):
        plan(MODEL, replace(placed, kv_tokens=524_288))
    with pytest.raises(PlanError, match="checkpoint_hugetlb"):
        plan(MODEL, replace(placed, checkpoints=16))
    with pytest.raises(PlanError, match="checkpoint_hugetlb"):
        plan(MODEL, replace(placed, hugetlb_pool=base.arena_hugetlb_claim + GIB))
    with pytest.raises(PlanError, match="kv_hugetlb"):
        plan(MODEL, replace(placed, kv_hugetlb=GIB - 1))


def test_resident_flash_next_kv_leaves_the_last_page_for_checkpoints():
    o = plan_options(context=16_384, slots=1, checkpoints=4, huge_page=GIB)
    claim = plan(MODEL, replace(o, hugetlb_pool=64 * GIB)).arena_hugetlb_claim
    p = plan(MODEL, replace(o, hugetlb_pool=claim + GIB))
    assert p.streamed_kv_bytes == p.draft_kv_bytes
    assert p.host_page_budget().kv == 0
    assert p.host_page_budget().checkpoints == GIB


def test_grouped_flash_next_rounds_to_page_classes():
    grouped = model_memory(from_tsv(), cards=3, widths=(2, 1))
    p = plan(grouped, plan_options(cards=3, context=32_768, kv_tokens=32_769, kv_resident=32_768))
    assert p.streamed_kv_bytes - p.draft_kv_bytes == 8194 * 4 * grouped.kv_cell_host


def test_disabling_staging_leaves_kv_in_ordinary_ram():
    o = plan_options(context=65_536, slots=1, checkpoints=4, huge_page=GIB)
    claim = plan(MODEL, replace(o, hugetlb_pool=64 * GIB)).arena_hugetlb_claim
    p = plan(MODEL, replace(o, hugetlb_pool=claim + GIB))
    assert p.host_page_budget().kv == GIB
    budget = p.host_page_budget(kv_staged=False)
    assert budget.kv == 0
    assert budget.checkpoints == GIB
    placed = plan(MODEL, replace(p.options, checkpoint_hugetlb=budget.checkpoints))
    assert placed.host_bytes == p.host_bytes - p.checkpoint_bytes + MODEL.checkpoint_bytes
    with pytest.raises(ValueError, match="host memory"):
        plan(MODEL, replace(placed.options, ram_max=placed.host_bytes - 1))


def test_ram_capped_qwen_can_reclaim_huge_pages_after_an_unbounded_probe():
    # The server probes before it knows which pinned slabs will fit in the reserved page pool.
    options = plan_options(
        slots=1,
        context=65_536,
        kv_tokens=1_048_576,
        kv_resident=32_768,
        checkpoints=0,
        huge_page=GIB,
        hugetlb_pool=16 * GIB,
    )
    probe = plan(MODEL, options)
    assert probe.tiers is None
    assert probe.hugetlb_left == 0
    limited = replace(probe, options=replace(options, ram_max=10 * GIB))
    assert limited.host_page_budget(kv_staged=False).kv == 0
    budget = limited.host_page_budget()
    assert budget.kv == options.slab_bytes(probe.streamed_kv_bytes - probe.draft_kv_bytes) > 0
    actual = plan(MODEL, replace(limited.options, kv_hugetlb=budget.kv))
    assert actual.tiers
    assert any(actual.tiers.ssd)
    assert actual.host_bytes <= 10 * GIB
    assert actual.arena_hugetlb_claim + budget.kv <= 16 * GIB


def test_spare_ordinary_ram_after_kv_reassignment_does_not_restore_the_arena_claim():
    options = plan_options(
        slots=1,
        context=65_536,
        kv_tokens=1_048_576,
        kv_resident=32_768,
        checkpoints=0,
        huge_page=GIB,
        hugetlb_pool=64 * GIB,
    )
    probe = plan(MODEL, options)
    need = options.slab_bytes(probe.streamed_kv_bytes - probe.draft_kv_bytes)
    pool = probe.arena_hugetlb_claim + need - 2 * GIB
    capped = replace(options, hugetlb_pool=pool, ram_max=14 * GIB)
    budget = replace(probe, options=capped).host_page_budget()
    assert budget.kv == need
    actual = plan(MODEL, replace(capped, kv_hugetlb=budget.kv))
    assert actual.tiers is None
    assert actual.arena_hugetlb_claim + budget.kv <= pool
    assert actual.host_bytes <= 14 * GIB
