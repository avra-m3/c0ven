"""Exercise the optional benchmark through the served check's HTTP client, without a card."""

import hashlib
import json
import signal
import sys
from unittest.mock import MagicMock, patch

import pytest

from tools import benchmark, check


def _reply(
    *, tokens: int = 4, cached: object = 0, done: bool = True, finish: str = "stop", prompt_rate: object = None
) -> MagicMock:
    usage: check.Rec = {
        "prompt_tokens": 27,
        "completion_tokens": tokens,
        "prompt_tokens_details": {"cached_tokens": cached},
        "completion_tokens_per_sec": 400,
    }
    if prompt_rate is not None:
        usage["prompt_tokens_per_sec"] = prompt_rate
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


def _server(*, checkpoints: int = 0, requests: int = 104):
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
            (100 * i + offset) * 1_000_000 for i in range(104) for offset in (0, 1, 2, 8, 20, 25, 30)
        ]
        replies = [_reply(tokens=1)] * 4
        for rate in (100, 200, 300, 400, 500):
            replies.extend([_reply(prompt_rate=rate)] * 20)
        connection.return_value.getresponse.side_effect = replies
        benchmark.main()

    output = capsys.readouterr().out
    assert all(text not in output for text in ("/private", "private reasoning", "a few tokens"))
    report = json.loads(output)
    assert report["model"] == "test.gguf"
    assert report["repetitions"] == 5
    assert report["seconds"] == pytest.approx(9.908)
    assert report["output_tps"] == pytest.approx(400 / 9.908)
    assert report["pass_output_tps"] == pytest.approx([80 / 1.908] * 5)
    assert report["throughput"]["ci95"] == pytest.approx([80 / 1.908] * 2)
    samples: list[check.Rec] = report["samples"]
    assert len(samples) == 100
    assert [s["id"] for s in samples[:4]] == ["88", "796", "HumanEval/0", "649"]
    hashes = {s["input_sha256"] for s in samples}
    assert len(hashes) == 20
    for rep in range(1, 6):
        batch = [s for s in samples if s["pass"] == rep]
        assert {s["input_sha256"] for s in batch} == hashes
        for i in range(0, 20, 4):
            assert {s["case"] for s in batch[i : i + 4]} == {"writing", "math", "code", "summary"}
    for group in range(5):
        assert len({s["input_sha256"] for i, s in enumerate(samples) if i % 20 // 4 == group}) == 20
    for metrics in report["tasks"].values():
        # Five pass means, not 25 independent observations per task.
        rate = metrics["engine_prompt_tps"]
        assert rate["mean"] == 300
        assert rate["sd"] == pytest.approx(158.113883)
        assert rate["ci95"] == pytest.approx([103.675691, 496.324309])
        assert metrics["engine_decode_tps"]["mean"] == 400
        assert metrics["decode_tps"]["mean"] == 500
    for s in samples:
        assert s["output_sha256_16"] == hashlib.sha256(b"private reasoninga few tokens").hexdigest()[:16]
        assert (s["ttft_ms"], s["tpot_ms"], s["e2e_ms"], s["decode_tps"]) == (2, 2, 8, 500)
        assert (s["prompt_tokens"], s["output_tokens"], s["finish"]) == (27, 4, "stop")
    assert connection.call_args.args == ("127.0.0.1", 8099)
    calls = connection.return_value.request.call_args_list
    assert all(call.args[:2] == ("POST", "/v1/chat/completions") for call in calls)
    assert all("/" not in call.args[3]["X-C0ven-Request-Id"] for call in calls)
    bodies = [json.loads(call.args[2]) for call in calls]
    assert [b["max_tokens"] for b in bodies] == [16] * 4 + [128] * 100
    assert all(b["temperature"] == 0 and b["stream"] and b["stream_options"]["include_usage"] for b in bodies)
    assert all(b["chat_template_kwargs"] == {"enable_thinking": False} for b in bodies)
    prompts = [b["messages"][0]["content"] for b in bodies]
    assert len(set(prompts)) == 24
    assert set(prompts[:4]).isdisjoint(prompts[4:])
    assert "Craft an intriguing" in prompts[4]
    assert "20 new employees" in prompts[5]
    assert "def has_close_elements" in prompts[6]
    assert "Autofill Act" in prompts[7]


@pytest.mark.parametrize("reps", [1, 10, 20])
def test_markdown_intervals_only_for_repeated_passes(reps: int, capsys: pytest.CaptureFixture[str]):
    with (
        patch.object(sys, "argv", ["benchmark", "-r", str(reps)]),
        patch.object(check.Client, "get", side_effect=_server(requests=4 + 20 * reps)),
        patch.object(check.http.client, "HTTPConnection") as connection,
    ):
        connection.return_value.getresponse.side_effect = [_reply()] * 4 + (
            [_reply(tokens=4)] * 4 + [_reply(tokens=12, prompt_rate=200)] * 16
        ) * reps
        benchmark.main()
    table = capsys.readouterr().out
    assert table.count("| 27 | 4-12 |") == 4
    assert table.count("| - | 400.0") == 4
    assert "warm-up" not in table
    assert f"{20 * reps} requests" in table
    if reps == 1:
        assert "No confidence intervals" in table
        assert "±" not in table
    else:
        assert f"95% CI half-width across {reps} passes" in table
        assert "% of the mean" in table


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
        ({"prompt_rate": float("nan")}, "invalid prompt_tokens_per_sec"),
        ({"prompt_rate": True}, "invalid prompt_tokens_per_sec"),
        ({"prompt_rate": -5}, "invalid prompt_tokens_per_sec"),
    ],
)
def test_invalid_stream_stops_without_a_report(failure: check.Rec, why: str, capsys: pytest.CaptureFixture[str]):
    with (
        patch.object(sys, "argv", ["benchmark", "--json"]),
        patch.object(check.Client, "get", side_effect=_server()),
        patch.object(check.http.client, "HTTPConnection") as connection,
    ):
        connection.return_value.getresponse.side_effect = [_reply()] * 4 + [_reply(**failure)]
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
        patch.object(sys, "argv", ["benchmark", "-r", "1"]),
        patch.object(check.Client, "get", side_effect=_server(requests=25)),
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
    assert "exceeded 600 seconds" in result.err
