"""Offline observations from synthetic server logs, metrics and private events."""

from engine.host import Card
from tools.verify_execution import inventory, metrics, observe, server_log
from tools.verify_metrics import Event, Json, Kind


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


def test_do_not_promote_configuration_or_client_arrivals():
    start = observe("events", _event("start", configured_drafter="mtp", host={"devices": [{}]}))
    assert not start.snapshots
    assert start.actual_drafter is None
    end = observe("events", _event("end", drafting_enabled=True, requested_drafter="mtp"))
    assert end.drafting_enabled
    assert end.actual_drafter is None
    request = observe("events", _event("request", arrivals_ns=[4, 5], completion_tokens=2, cache_hit=True))
    assert request.cached_tokens is request.emissions_ns is None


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
