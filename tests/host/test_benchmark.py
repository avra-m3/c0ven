"""Exercise the optional benchmark through the served check's HTTP client, without a card."""

import hashlib
import json
import signal
import sys
from unittest.mock import MagicMock, patch

import pytest

from tools import benchmark, check


def _reply(*, tokens: int = 4, cached: object = 0, done: bool = True, finish: str = "stop") -> MagicMock:
    usage = {"prompt_tokens": 27, "completion_tokens": tokens, "prompt_tokens_details": {"cached_tokens": cached}}
    chunks: list[check.Rec] = [
        {"choices": [{"delta": {"role": "assistant", "content": ""}}]},
        {"choices": [{"delta": {"reasoning_content": "private reasoning"}}]},
        {"choices": [{"delta": {"content": "a few tokens"}}]},
        {"choices": [{"delta": {}, "finish_reason": finish}]},
        {"choices": [], "usage": usage},
    ]
    response = MagicMock(status=200)
    response.__iter__.return_value = [b"data: " + json.dumps(chunk).encode() for chunk in chunks]
    if done:
        response.__iter__.return_value.append(b"data: [DONE]")
    return response


def _server(*, checkpoints: int = 0, requests: int = 10):
    engine = dict(pid="17", arch="test", backend="mock", cards="0", slots="1", checkpoints=str(checkpoints))
    return [
        (200, {"engine": engine, "context": 4096, "model_path": "/private/test.gguf"}),
        (200, {"engine": engine, "busy": 0, "totals": {"requests": 3}}),
        (200, {"engine": engine, "busy": 0, "totals": {"requests": 3 + requests}}),
    ]


def test_serial_workload_and_client_timing(capsys: pytest.CaptureFixture[str]):
    with (
        patch.object(sys, "argv", ["benchmark", "--port", "8099", "--json"]),
        patch.object(check.Client, "get", side_effect=_server()),
        patch.object(check.http.client, "HTTPConnection") as connection,
        patch.object(check, "time") as clock,
    ):
        # Send, empty role, two outputs, finish, usage, end. Frames need not correspond to tokens.
        clock.monotonic_ns.side_effect = [
            (100 * i + offset) * 1_000_000 for i in range(10) for offset in (0, 1, 2, 8, 20, 25, 30)
        ]
        connection.return_value.getresponse.side_effect = [_reply(tokens=1)] + [_reply() for _ in range(9)]
        benchmark.main()

    output = capsys.readouterr().out
    assert all(text not in output for text in ("/private", "private reasoning", "a few tokens"))
    report = json.loads(output)
    assert report["model"] == "test.gguf"
    assert report["seconds"] == pytest.approx(0.808)
    assert report["output_tps"] == pytest.approx(36 / 0.808)
    samples = report["samples"]
    assert [s["case"] for s in samples] == [
        "follow-up",
        "code",
        "summary",
        "code",
        "summary",
        "follow-up",
        "summary",
        "follow-up",
        "code",
    ]
    assert len({s["input_sha256"] for s in samples}) == 3
    for s in samples:
        assert s["output_sha256_16"] == hashlib.sha256(b"private reasoninga few tokens").hexdigest()[:16]
        assert (s["ttft_ms"], s["tpot_ms"], s["e2e_ms"], s["decode_tps"]) == (2, 2, 8, 500)
        assert (s["prompt_tokens"], s["output_tokens"], s["finish"]) == (27, 4, "stop")
    assert connection.call_args.args == ("127.0.0.1", 8099)
    calls = connection.return_value.request.call_args_list
    assert all(call.args[:2] == ("POST", "/v1/chat/completions") for call in calls)
    bodies = [json.loads(call.args[2]) for call in calls]
    assert [b["max_tokens"] for b in bodies] == [16] + [128] * 9
    assert all(b["temperature"] == 0 and b["stream"] and b["stream_options"]["include_usage"] for b in bodies)
    assert [m["role"] for m in bodies[1]["messages"]] == ["user", "assistant", "user"]
    assert "busy_periods" in bodies[2]["messages"][0]["content"]
    assert "The Lighthouse Keeper's Ledger" in bodies[3]["messages"][0]["content"]


def test_markdown_reports_per_case_median_and_range(capsys: pytest.CaptureFixture[str]):
    with (
        patch.object(sys, "argv", ["benchmark"]),
        patch.object(check.Client, "get", side_effect=_server()),
        patch.object(check.http.client, "HTTPConnection") as connection,
    ):
        connection.return_value.getresponse.side_effect = [_reply()] + [_reply(tokens=n) for n in (4, 6, 12) * 3]
        benchmark.main()
    table = capsys.readouterr().out
    assert table.count("| 27 | 6 (4-12) |") == 3
    assert "warm-up" not in table
    assert "9 requests" in table


@pytest.mark.parametrize(
    ("failure", "why"),
    [
        ({"cached": 1}, "zero cached"),
        ({"cached": None}, "zero cached"),
        ({"tokens": 1}, "two tokens"),
        ({"tokens": 0}, "invalid token"),
        ({"finish": "length"}, "cut short"),
        ({"finish": "error"}, "finish error"),
        ({"done": False}, "incomplete"),
    ],
)
def test_invalid_stream_stops_without_a_report(failure: check.Rec, why: str, capsys: pytest.CaptureFixture[str]):
    with (
        patch.object(sys, "argv", ["benchmark", "--json"]),
        patch.object(check.Client, "get", side_effect=_server()),
        patch.object(check.http.client, "HTTPConnection") as connection,
    ):
        connection.return_value.getresponse.side_effect = [_reply(), _reply(**failure)]
        with pytest.raises(SystemExit) as error:
            benchmark.main()
    result = capsys.readouterr()
    assert error.value.code == 1
    assert not result.out
    assert why in result.err


def test_no_shared_server_or_prefix_cache(capsys: pytest.CaptureFixture[str]):
    with (
        patch.object(sys, "argv", ["benchmark"]),
        patch.object(check.Client, "get", side_effect=_server(checkpoints=1)),
        patch.object(check.http.client, "HTTPConnection") as connection,
        pytest.raises(SystemExit),
    ):
        benchmark.main()
    assert "--checkpoints=0" in capsys.readouterr().err
    connection.assert_not_called()
    with (
        patch.object(sys, "argv", ["benchmark"]),
        patch.object(check.Client, "get", side_effect=_server(requests=11)),
        patch.object(check.http.client, "HTTPConnection") as connection,
    ):
        connection.return_value.getresponse.return_value = _reply()
        with pytest.raises(SystemExit):
            benchmark.main()
    result = capsys.readouterr()
    assert not result.out
    assert "other traffic" in result.err


def test_deadline_includes_warmup(capsys: pytest.CaptureFixture[str]):
    with (
        patch.object(sys, "argv", ["benchmark"]),
        patch.object(check.Client, "get", side_effect=_server()),
        patch.object(check.http.client, "HTTPConnection") as connection,
    ):
        connection.return_value.getresponse.side_effect = lambda: signal.raise_signal(signal.SIGALRM)
        with pytest.raises(SystemExit):
            benchmark.main()
    result = capsys.readouterr()
    assert not result.out
    assert "exceeded 120 seconds" in result.err
