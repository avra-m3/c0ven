"""Hand-computed scenario counters and independent client and source clocks."""

import json
from dataclasses import replace

import pytest

from tools.verify_metrics import (
    Acceptance,
    Chunk,
    ClientStream,
    Event,
    Gaps,
    Snapshot,
    Stream,
    diagnose_work,
    group_timing,
    scenario_work,
    stream_timing,
)

BEFORE = Snapshot(
    "one",
    {
        "layer_drafts": 10,
        "layer_accepted": 3,
        "lookup_drafts": 4,
        "lookup_accepted": 2,
        "rounds": 5,
        "round_ns": 100_000_000,
        "steps": 2,
        "step_ns": 700,
        "swaps": 10,
        "swap_ns": 500,
        "prompt_ns": 600,
        "prompt_rows": 10,
        "prompt_chunks": 1,
    },
)
AFTER = Snapshot(
    "one",
    {
        "layer_drafts": 210,
        "layer_accepted": 133,
        "lookup_drafts": 24,
        "lookup_accepted": 12,
        "rounds": 75,
        "round_ns": 1_500_000_000,
        "steps": 5,
        "step_ns": 800,
        "swaps": 18,
        "swap_ns": 900,
        "prompt_ns": 660,
        "prompt_rows": 42,
        "prompt_chunks": 3,
    },
)


def test_shared_windows():
    work = scenario_work(BEFORE, AFTER)
    assert not work.reasons
    # (133-3)/(210-10) and (12-2)/(24-4).
    assert work.layer == Acceptance(130, 200, 0.65)
    assert work.lookup == Acceptance(10, 20, 0.5)
    assert work.accepted_per_window == 2  # (130+10)/70
    assert work.wall_ms_per_window == 20  # 1400/70
    assert work.deltas == {
        "layer_drafts": 200,
        "layer_accepted": 130,
        "lookup_drafts": 20,
        "lookup_accepted": 10,
        "rounds": 70,
        "round_ns": 1_400_000_000,
        "steps": 3,
        "step_ns": 100,
        "swaps": 8,
        "swap_ns": 400,
        "prompt_ns": 60,
        "prompt_rows": 32,
        "prompt_chunks": 2,
    }


def test_restart_despite_increasing_counters():
    work = scenario_work(BEFORE, replace(AFTER, process="two"))
    assert all(v is None for v in work.deltas.values())
    assert all("process" in work.reasons[k] for k in BEFORE.core)
    assert work.layer.rate is work.lookup.rate is work.wall_ms_per_window is work.accepted_per_window is None


def test_counter_reset_and_missing_counter():
    core = dict(AFTER.core)
    del core["lookup_accepted"]
    core["round_ns"] = 10
    work = scenario_work(BEFORE, Snapshot("one", core))
    assert work.reasons == {"lookup_accepted": "missing counter", "round_ns": "counter decreased"}
    assert work.lookup == Acceptance(None, 20, None)
    assert work.wall_ms_per_window is work.accepted_per_window is None
    assert work.layer.rate == 0.65


@pytest.mark.parametrize("accepted", [23, 25])
def test_invalid_acceptance(accepted: int):
    # 23 is below the cumulative 24, but 23-2 > 24-4. 25 also breaks the lifetime bound.
    work = scenario_work(BEFORE, Snapshot("one", dict(AFTER.core, lookup_accepted=accepted)))
    assert work.reasons["lookup_accepted"] == "accepted exceeds verified"
    assert work.lookup.rate is work.accepted_per_window is None
    assert work.wall_ms_per_window == 20
    assert work.layer.rate == 0.65


def test_no_drafts():
    work = scenario_work(BEFORE, BEFORE)
    assert work.layer == work.lookup == Acceptance(0, 0, None)
    assert work.wall_ms_per_window is work.accepted_per_window is None


def test_cheaper_windows_with_fewer_accepted_tokens_is_not_a_swap_stall():
    before = scenario_work(
        Snapshot(
            "one",
            {
                "layer_drafts": 0,
                "layer_accepted": 0,
                "lookup_drafts": 0,
                "lookup_accepted": 0,
                "rounds": 0,
                "round_ns": 0,
                "swap_ns": 100,
                "swaps": 1,
            },
        ),
        Snapshot(
            "one",
            {
                "layer_drafts": 140,
                "layer_accepted": 140,
                "lookup_drafts": 0,
                "lookup_accepted": 0,
                "rounds": 70,
                "round_ns": 1_400_000_000,
                "swap_ns": 100,
                "swaps": 1,
            },
        ),
    )
    after = scenario_work(
        Snapshot(
            "one",
            {
                "layer_drafts": 0,
                "layer_accepted": 0,
                "lookup_drafts": 0,
                "lookup_accepted": 0,
                "rounds": 0,
                "round_ns": 0,
                "swap_ns": 100,
                "swaps": 1,
            },
        ),
        Snapshot(
            "one",
            {
                "layer_drafts": 150,
                "layer_accepted": 150,
                "lookup_drafts": 0,
                "lookup_accepted": 0,
                "rounds": 88,
                "round_ns": 1_500_000_000,
                "swap_ns": 100,
                "swaps": 1,
            },
        ),
    )
    assert before.accepted_per_window == 2
    assert after.accepted_per_window is not None
    assert before.wall_ms_per_window is not None
    assert after.wall_ms_per_window is not None
    assert after.accepted_per_window < 2
    assert after.wall_ms_per_window < before.wall_ms_per_window
    finding = diagnose_work(before, after, same_output=False, elapsed_before_s=10, elapsed_after_s=10)
    assert finding.cheaper_windows_fewer_accepted
    assert not finding.same_answer_swap_stall


def test_same_answer_swap_stall_is_separate_from_window_cost():
    before = scenario_work(
        Snapshot(
            "one",
            {
                "layer_drafts": 0,
                "layer_accepted": 0,
                "lookup_drafts": 0,
                "lookup_accepted": 0,
                "rounds": 0,
                "round_ns": 0,
                "swap_ns": 100,
                "swaps": 1,
            },
        ),
        Snapshot(
            "one",
            {
                "layer_drafts": 70,
                "layer_accepted": 60,
                "lookup_drafts": 0,
                "lookup_accepted": 0,
                "rounds": 35,
                "round_ns": 700_000_000,
                "swap_ns": 100,
                "swaps": 1,
            },
        ),
    )
    after = scenario_work(
        Snapshot(
            "one",
            {
                "layer_drafts": 0,
                "layer_accepted": 0,
                "lookup_drafts": 0,
                "lookup_accepted": 0,
                "rounds": 0,
                "round_ns": 0,
                "swap_ns": 100,
                "swaps": 1,
            },
        ),
        Snapshot(
            "one",
            {
                "layer_drafts": 70,
                "layer_accepted": 60,
                "lookup_drafts": 0,
                "lookup_accepted": 0,
                "rounds": 35,
                "round_ns": 700_000_000,
                "swap_ns": 500_000_000,
                "swaps": 2,
            },
        ),
    )
    finding = diagnose_work(before, after, same_output=True, elapsed_before_s=10, elapsed_after_s=12)
    assert not finding.cheaper_windows_fewer_accepted
    assert finding.same_answer_swap_stall
    assert not diagnose_work(
        before, after, same_output=False, elapsed_before_s=10, elapsed_after_s=12
    ).same_answer_swap_stall
    assert not diagnose_work(
        before, after, same_output=True, elapsed_before_s=12, elapsed_after_s=10
    ).same_answer_swap_stall


S = 1_000_000_000


def test_client_group_uses_usage_even_when_one_stream_has_no_gap():
    one = ClientStream(0, [S], 3 * S, 4)
    many = ClientStream(S, [2 * S, 4 * S], 5 * S, 6)
    group = group_timing([one, many])
    assert group.makespan_ns == 5 * S
    assert group.tokens_per_s == 2
    assert group.timings[0].decode_tokens_per_s is None
    assert group.timings[1].decode_tokens_per_s == 2.5
    assert group_timing([one, replace(many, completion_tokens=None)]).tokens_per_s is None


@pytest.mark.parametrize(
    "bad",
    [
        ClientStream(-S, [S], 3 * S, 6),
        ClientStream(0, [True], 3 * S, 6),
        ClientStream(S, [4 * S, 2 * S], 5 * S, 6),
        ClientStream(4 * S, [], 3 * S, 6),
    ],
)
def test_bad_client_clock_invalidates_the_entire_group(bad: ClientStream):
    group = group_timing([ClientStream(0, [S], 3 * S, 4), bad])
    assert group.makespan_ns is group.tokens_per_s is None


def test_simultaneous_streams():
    a = Stream(S, [Chunk(S, 0), Chunk(2 * S, 2), Chunk(4 * S, 1), Chunk(5 * S, 0)], 6 * S, [10, 14, 21])
    b = Stream(0, [Chunk(S, 3)], 3 * S)
    group = group_timing([a, b])
    # Earliest send 0, latest finish 6; six tokens in six seconds.
    assert group.makespan_ns == 6 * S
    assert group.tokens_per_s == 1
    first, second = group.timings
    assert first.ttft_ns == second.ttft_ns == S
    assert first.decode_tokens_per_s == 1  # (3-1)/(4-2)
    assert first.chunk_gaps_ns == Gaps(1, 2 * S, 2 * S, 2 * S, 2 * S)
    assert first.emission_gaps_ns == Gaps(2, 4, 7, 7, 7)  # 14-10, 21-14
    assert second.decode_tokens_per_s is second.emission_gaps_ns is None
    assert second.chunk_gaps_ns == Gaps(0, None, None, None, None)


def test_nearest_rank_and_incomplete_emissions():
    # Consecutive triangular numbers differ by 1..100, so rank k has value k.
    chunks = [Chunk(i * (i + 1) // 2, 1) for i in range(101)]
    timing = stream_timing(Stream(0, chunks, 5050, [1, 2]))
    assert timing.chunk_gaps_ns == Gaps(100, 50, 95, 99, 100)
    assert timing.emission_gaps_ns is None


def test_invalid_or_zero_spans():
    reversed_chunks = Stream(0, [Chunk(5, 1), Chunk(4, 1)], 6)
    group = group_timing([reversed_chunks])
    assert group.tokens_per_s is group.makespan_ns is None
    assert group.timings[0].decode_tokens_per_s is group.timings[0].chunk_gaps_ns is None
    tied = group_timing([Stream(0, [Chunk(0, 1), Chunk(0, 1)], 0, [4, 3])])
    assert tied.makespan_ns == tied.timings[0].ttft_ns == 0
    assert tied.tokens_per_s is tied.timings[0].decode_tokens_per_s is tied.timings[0].emission_gaps_ns is None
    assert stream_timing(Stream(0, [], 1)).ttft_ns is None


REQUEST = Event(
    version=1,
    kind="request",
    plan_id="plan",
    attempt=1,
    block=2,
    leg=3,
    arm="A",
    config="default",
    scenario="repeat",
    sequence=7,
    utc="2026-01-01T00:00:00Z",
    monotonic_ns=800,
    request_instance="second",
    mode="served",
    payload={"cache_hit": True, "output_ids": [8, 9]},
)


@pytest.mark.parametrize("kind", ["start", "warm-up", "request", "scenario_counters", "end", "failure", "guard"])
def test_event_round_trip(kind: str):
    record = json.loads(REQUEST.to_json())
    record["kind"] = kind
    if kind != "request":
        record.update(request_instance=None, mode=None, payload={})
    event = Event.from_json(json.dumps(record))
    assert json.loads(event.to_json()) == record
    if kind == "request":
        assert event == REQUEST
        assert event.payload["cache_hit"] is True


@pytest.mark.parametrize(
    "bad",
    [{"version": 2}, {"kind": "other"}, {"mode": None}, {"request_instance": ""}, {"utc": "2026-01-01"}],
)
def test_bad_event(bad: dict[str, object]):
    with pytest.raises(ValueError, match=r"version|stream|UTC"):
        Event.from_json(json.dumps(json.loads(REQUEST.to_json()) | bad))
