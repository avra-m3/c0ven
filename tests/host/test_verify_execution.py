"""Offline observations from synthetic server logs, metrics and private events."""

from dataclasses import replace

import pytest

from engine.host import Card
from tools.check_devices import device_evidence
from tools.verify_execution import inventory, metrics, observe, server_log
from tools.verify_metrics import Event, Gaps, Json, Kind


def _event(kind: Kind, **payload: Json) -> Event:
    stream = kind in ("warm-up", "request")
    return Event(
        version=1,
        kind=kind,
        plan_id="plan",
        attempt=0,
        block=3,
        leg=2,
        arm="B",
        config="test",
        scenario="turn",
        sequence=17,
        utc="2026-01-01T00:00:00Z",
        monotonic_ns=10,
        request_instance="turn:2" if stream else None,
        mode="alone" if stream else None,
        payload=payload,
    )


def test_visibility_does_not_identify_the_opened_card():
    cards = [Card("same", pci, 8 << 30, 1, 0, 8, -1, -1, -1) for pci in ("second", "first")]
    seen = inventory("probe", cards)
    cards.reverse()
    assert [c.pci for c in seen.cards] == ["second", "first"]
    result = metrics(
        "before",
        {
            "engine": {
                "cards": "1",
                "fit_card1": "Y,8.00GiB,IP_12.55.8,8_Xe_cores,unknown/unused/-",
                "fit_card0": "X,16.00GiB,IP_20.1.0,8_Xe_cores,unknown/15.00GiB/-",
                "requested": [1],
            }
        },
    )
    assert result.devices.opened_count == 1
    assert result.devices.requested is None
    assert result.devices.observed
    a, b = result.devices.observed
    assert (a.ordinal, a.capacity_gib, b.ordinal, b.capacity_gib) == (0, 16, 1, 8)
    assert a.usable_gib is a.kernel_path is b.exchange is None


def test_missing_native_ip_keeps_ordinal_capacity_and_order():
    missing = "X,4.00GiB,IP_unknown,8_Xe_cores,unknown"
    engine = {"fit_card1": "Y,8.00GiB,IP_20.1.0,8_Xe_cores,unknown/unused/-", "fit_card0": f"{missing}/3.00GiB/-"}
    shared = device_evidence(engine).observed
    assert shared
    assert shared[0].usable_gib == 3
    assert shared[0].ip is shared[0].family is None
    snap = metrics("metrics", {"engine": engine})
    assert [(c.ordinal, c.ip, c.capacity_gib) for c in snap.devices.observed or ()] == [(0, None, 4), (1, "20.1.0", 8)]
    log = server_log("server", f"engine:   card 0  {missing} / 3.00GiB / -")
    assert log.visible[0].device.ordinal == 0
    assert log.visible[0].device.capacity_gib == 4
    assert log.visible[0].device.ip is None
    assert log.visible[0].device.usable_gib is None


def test_log_preserves_loads_and_changes_in_expert_capacity():
    prefix = "2026-01-01 00:00:00,001 engine.native core open: 1 card(s), 6 experts per layer, prompt chunk 64, "
    log = server_log(
        "server",
        "\n".join(
            [
                "frontend.engine starting the engine: --draft-dir=mtp --hugepages",
                prefix + "drafting 1, images up to 0 tokens, swaps 1, 1.0 s",
                "engine:   card 0  Label,8.00GiB,IP_12.55.8,8_Xe_cores,unknown / 7.00GiB / -",
                "engine:   reserved huge pages  4GiB / arena_3GiB / arena_1GiB",
                "engine: loaded: KV pages 4 backed, 0 in use; "
                "experts cached a layer 6.0 (6-6, at least 2); 1 blocks spare",
                "engine: the cache gave memory to the KV in 0.2 ms: KV pages 9 backed, 8 in use; "
                "resident ring 2 of 4 pages, 3 wanted; experts cached a layer 3.0 (2-4, at least 2); 0 blocks spare",
                prefix + "drafting 0, images up to 0 tokens, swaps 0, 1.2 s",
            ]
        ),
    )
    assert [(load.line, load.drafter) for load in log.loads] == [(2, None), (7, "off")]
    assert log.visible[0].device.family == "Xe-HPG"
    assert log.visible[0].device.usable_gib is None
    assert log.backing[0].value == "arena_1GiB"
    assert [(p.line, p.backed, p.minimum, p.maximum) for p in log.placements] == [(5, 4, 6, 6), (6, 9, 2, 4)]
    assert not log.routes


def test_only_explicit_route_decisions_count():
    log = server_log(
        "server",
        """engine: no peer access between cards 0 and 1 (probe failed)
engine: card 1: ENGINE_KERNEL_TARGET=spirv, its kernels are compiled at load
engine: card 0 (X, IP not reported): no kernels are built for this chip, which is untested; \
its kernels are compiled from SPIR-V at load
engine: 4 cards in 2 groups: g0[0,1] layers 0-3 (host), g1[2,3] layers 4-7 (p2p)
engine: 2 cards in 2 groups: g0[0] layers 0-3
engine: no peer access between cards 0 and 1 (probe failed); exchanges go through host memory""",
    )
    forced, fallback, first, second, staged = log.routes
    assert (forced.line, forced.cards, forced.kernel_target) == (2, (1,), "spirv")
    assert (fallback.cards, fallback.kernel_target) == ((0,), "spirv")
    assert (first.exchange, second.exchange, second.layers) == ("host-staged", "peer", (4, 7))
    assert (staged.line, staged.exchange) == (6, "host-staged")


@pytest.mark.parametrize(
    "groups",
    [
        "3 cards in 2 groups: g0[0,1] layers 0-3 (host), g1[2] layers 3-7",
        "3 cards in 2 groups: g0[0,1] layers 0-3 (host), g1[2] layers 5-7",
        "3 cards in 2 groups: g0[0,1] layers 1-3 (host), g1[2] layers 4-7",
        "3 cards in 2 groups: g0[1,0] layers 0-3 (host), g1[2] layers 4-7",
        "4 cards in 2 groups: g0[0,1,2] layers 0-3 (p2p), g1[3] layers 4-7",
        "4 cards in 2 groups: g0[1,2] layers 0-3 (p2p), g1[0,3] layers 4-7 (host)",
        "2 cards in 2 groups: g0[1] layers 0-3, g1[0] layers 4-7",
    ],
)
def test_reject_impossible_partition_as_a_whole(groups: str):
    assert not server_log("log", f"engine: {groups}").routes


def test_nonadjacent_pairs_and_independent_single_order():
    text = "engine: 5 cards in 3 groups: g0[1,4] layers 0-0 (p2p), g1[0] layers 1-3, g2[2,3] layers 4-7 (host)"
    assert [r.cards for r in server_log("log", text).routes] == [(1, 4), (0,), (2, 3)]


def test_page_and_mean_bounds_allow_rounded_endpoints():
    rows = [
        f"engine: loaded: KV pages 5 backed, {used} in use; "
        f"experts cached a layer {mean} (6-9, at least 5); 0 blocks spare"
        for used, mean in [(6, "7.0"), (2, "5.9"), (2, "9.1"), (5, "6.0"), (0, "9.0")]
    ]
    placements = server_log("log", "\n".join(rows)).placements
    assert [(p.line, p.mean) for p in placements] == [(4, 6.0), (5, 9.0)]


def test_sequence_resets_do_not_alias_event_provenance():
    event = _event("request")
    first = observe("events", event)
    second = observe("events", replace(event, attempt=1))
    assert first != second
    assert (first.kind, first.plan_id, first.attempt, first.block, first.leg) == ("request", "plan", 0, 3, 2)
    assert (first.arm, first.config, first.scenario, first.mode) == ("B", "test", "turn", "alone")
    assert (first.utc, first.monotonic_ns, first.sequence) == ("2026-01-01T00:00:00Z", 10, 17)
    assert first != observe("events", replace(event, kind="warm-up"))


@pytest.mark.parametrize(
    ("first", "last", "pid", "same"),
    [
        ("5:11", "5:21", 5, False),
        ("5:11", "5:11", 6, False),
        ("7:11", "7:11", 5, False),
        ("5:11", "5:11", 5, True),
        (None, None, 5, None),
        (None, None, 6, False),
    ],
)
def test_snapshot_lifetimes(first: str | None, last: str | None, pid: int, same: bool | None):
    event = _event(
        "scenario_counters",
        process_before=first,
        process_after=last,
        before={"engine": {"pid": "5"}, "totals": {"cached_tokens": 2}},
        after={"engine": {"pid": pid}, "totals": {"cached_tokens": 6}},
        prompt_pieces=[1, 3],
    )
    result = observe("events", event)
    assert (result.process_before, result.process_after) == (first, last)
    assert result.same_process is same
    assert [(s.pid, s.cached_tokens) for s in result.snapshots] == [(5, 2), (pid, 6)]
    if same is False:
        assert result.prompt_pieces is None
    if same is True:
        assert result.prompt_pieces == (1, 3)
    assert observe("events", _event("end", engine={"pid": "9"})).snapshots[0].pid == 9


def test_do_not_promote_configuration_or_client_arrivals():
    start = observe("events", _event("start", configured_drafter="mtp", host={"devices": [{}]}))
    assert not start.snapshots
    assert start.actual_drafter is None
    end = observe("events", _event("end", drafting_enabled=True, requested_drafter="mtp"))
    assert end.drafting_enabled
    assert end.actual_drafter is None
    request = observe("events", _event("request", arrivals_ns=[4, 5], completion_tokens=2, cache_hit=True))
    assert request.cached_tokens is request.emissions_ns is None


def test_real_cache_hit_is_observed_from_usage_not_a_flag():
    event = _event(
        "request",
        usage={"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 80}},
        completion_tokens=1,
    )
    observed = observe("events", event)
    assert observed.cached_tokens == 80
    assert observed.snapshots == ()
    assert observe("events", _event("request", usage={"prompt_tokens": 100}, completion_tokens=1)).cached_tokens is None


def test_receive_gaps_are_labelled_and_validated():
    good: Json = {"count": 2, "p50_ns": 4, "p95_ns": 6, "p99_ns": 7, "max_ns": 7}
    event = _event("request", completion_tokens=3, receive_gaps_ns=good)
    assert observe("events", event).receive_gaps_ns == Gaps(2, 4, 6, 7, 7)
    assert observe("events", _event("request", receive_gaps_ns={"count": 0})).receive_gaps_ns == Gaps(
        0, None, None, None, None
    )
    bad_values: tuple[Json, ...] = (
        {"count": 2, "p50_ns": 5, "p95_ns": 4, "p99_ns": 7, "max_ns": 7},
        {"count": 2, "p50_ns": 4, "p95_ns": 6, "p99_ns": 7},
        {"count": -1, "p50_ns": 1, "p95_ns": 1, "p99_ns": 1, "max_ns": 1},
        "emissions",
    )
    for bad in bad_values:
        assert observe("events", _event("request", receive_gaps_ns=bad)).receive_gaps_ns is None


def test_cache_and_emissions_are_request_scoped():
    event = _event(
        "request",
        usage={"prompt_tokens": 8, "prompt_tokens_details": {"cached_tokens": 3}},
        completion_tokens=3,
        arrivals_ns=[7, 9],
        emissions_ns=[20, 20, 26],
    )
    request = observe("events", event)
    assert (request.sequence, request.request_instance, request.cached_tokens) == (17, "turn:2", 3)
    assert request.emissions_ns == (20, 20, 26)
    invalid: list[Json] = [[2], [2, 1], [True, 3], [-1, 0]]
    for times in invalid:
        bad = _event(
            "warm-up",
            usage={"prompt_tokens": 2, "prompt_tokens_details": {"cached_tokens": 3}},
            emissions_ns=times,
            completion_tokens=2,
        )
        assert observe("events", bad).emissions_ns is None
        assert observe("events", bad).cached_tokens is None


def test_snapshots_do_not_fill_in_piece_order_or_per_request_hits():
    event = _event(
        "scenario_counters",
        before={"totals": {"cached_tokens": 0}},
        after={
            "engine": {"experts_cached": "9", "fit_hugetlb": "-/arena_2GiB/-", "fit_ngram": "-/ram/file"},
            "core": {"window_pieces": 3, "prompt_chunks": 4, "experts_cached": 7, "experts_floor": 5},
            "totals": {"cached_tokens": 21},
        },
    )
    result = observe("events", event)
    before, after = result.snapshots
    assert (before.cached_tokens, after.cached_tokens, result.cached_tokens) == (0, 21, None)
    assert after.source == "events#17.after"
    assert (after.loaded_experts, after.experts_cached, after.experts_floor) == (9, 7, 5)
    assert (after.huge_pages, after.ngram) == (None, "file")
    assert after.window_pieces == 3
    assert result.prompt_pieces is None
    assert observe("events", _event("scenario_counters", prompt_pieces=[5, 2])).prompt_pieces == (5, 2)
    assert observe("events", _event("scenario_counters", prompt_pieces=[5, 0])).prompt_pieces is None
