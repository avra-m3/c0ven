"""The public report, from independent synthetic archives through the command line."""

import json
from pathlib import Path

import pytest

from tools.check_evidence import Record
from tools.check_report import main

_START = "<!-- verification:start -->\n## Verification\n\nArchived comparison of saved results: "
_END = "\n</details>\n<!-- verification:end -->\n"
_GLOSS = (
    "Higher decode speed (tokens per second after the first token) is better. "
    "Lower time to first token (TTFT) and total time (longest request) are better.\n\n"
)
_TABLE = """### Performance

Medians across runs. Changes use unrounded values.

| Workload | Metric | Base | Candidate | Change |
| --- | --- | ---: | ---: | ---: |
"""
_DETAILS = """
<details>
<summary>Details</summary>

"""
_GPU = "GPUs: 1 observed, 1 opened, Xe2 16 GiB class aot, runtime 1.2.3."
_COUNTS = "Long: check rounds, single run per side; tokens per request: 50 in, 20 out."
_TAIL = "TTFT (s) 1.000 → 1.000; total (s) 3.000 → 3.000. Shared hashes: 1; full matches: 1."
_CLEAN = (
    "`aaaaaaa` → `bbbbbbb`. Saved verdict: pass. Coverage: complete. "
    "Correctness: not reassessed. Regression: not established. Benefit: not assessed."
)


def _archive(root: Path, speed: float = 11, family: str = "Xe2", *, skip: bool = False):
    root.mkdir()
    (root / "server-run.log").write_text(
        "frontend.engine starting the engine: engine --model /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf\n"
    )
    (root / "summary.md").write_text("# Check of `bbbbbbb change` against `aaaaaaa base`\nVerdict: **pass**.\n")
    (root / "ctest-gpu.log").write_text("1/1 Test #1: ze_smoke_test ... Passed 0.01 sec\n")
    status = "***Skipped" if skip else "Passed"
    (root / "ctest-edges.log").write_text(f"1/1 Test #2: encoder_test ... {status} 0.01 sec\n")
    card = {"family": family, "capacity_gib": 15.9, "kernel_path": "aot"}
    (root / "host.json").write_text(json.dumps({"devices": [card], "cards": 1, "runtime_version": "1.2.3"}))
    with (root / "results.jsonl").open("w") as stream:
        for run, arm in enumerate("BA", 1):
            process = {"arm": arm, "run": run, "config": "one-slot"}
            request = process | {
                "scenario": "long",
                "mode": "alone",
                "id": "prompt",
                "sha": "a" * 16,
                "prompt_tokens": 50,
                "tokens": 20,
                "ttft": 1,
                "seconds": 3,
                "decode_tps": 10 if arm == "A" else speed,
            }
            stream.write(json.dumps(request) + "\n")
            stream.write(json.dumps(process | {"scenario": "end", "failures": []}) + "\n")
    inventory = root.parent / "inventory.json"
    inventory.write_text('{"gpu":["ze_smoke_test"],"edges":["encoder_test"]}')
    return [str(root), "--inventory", str(inventory)]


def _print(args: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    main([*args, "--format", "pr"])
    result = capsys.readouterr()
    assert not result.err
    return result.out


def test_clean_gain(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    args = _archive(tmp_path / "run")
    expected = (
        _START
        + "coverage complete. No new pass.\n\n- "
        + _CLEAN
        + "\n\n"
        + _GLOSS
        + f"""### Red flags

None detected in the tested scope.

### Tested on

- {_GPU}
- Model: `Qwen4-35B-A3B UD-Q4_K_XL`.

### What ran

- Edges: 1 passed.
- GPU: 1 passed.
- Check rounds: long.

"""
        + _TABLE
        + """| Long (check rounds) | decode speed (tok/s) | 10.000 | 11.000 | +10.00% |
| Long (check rounds) | TTFT (s) | 1.000 | 1.000 | unchanged |
| Long (check rounds) | total (s) | 3.000 | 3.000 | unchanged |
"""
        + _DETAILS
        + f"""- Edges passed: `encoder_test`.
- GPU passed: `ze_smoke_test`.
- {_COUNTS}
- Long ranges: decode speed (tok/s) 10.000 → 11.000; {_TAIL}
"""
        + _END
    )
    assert _print(args, capsys) == expected
    assert _print([*args, "--head", "b" * 40], capsys) == expected
    out = tmp_path / "report"
    main([*args, "--out", str(out)])
    assert (out / "pr.md").read_bytes() == expected.encode()
    stale = _print([*args, "--head", "ccccccc"], capsys)
    assert "stale;" in stale
    assert "None detected" not in stale
    assert "ccccccc" not in stale


def test_loss_and_skip(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    args = _archive(tmp_path / "run", 9, skip=True)
    expected = (
        _START + "Long decode \N{MINUS SIGN}10.00%; coverage incomplete. No new pass.\n\n"
        "- `aaaaaaa` → `bbbbbbb`. Saved verdict: pass. Coverage: incomplete. "
        "Correctness: not reassessed. Regression: slowdown observed. Benefit: not assessed.\n\n"
        + _GLOSS
        + f"""### Red flags

- Long: decode speed (tok/s) \N{MINUS SIGN}10.00%. Repeat the comparison to check the slowdown.
- Edges: `encoder_test` skipped (reason unavailable). Run the test.

### Tested on

- {_GPU}
- Model: `Qwen4-35B-A3B UD-Q4_K_XL`.

### What ran

- Edges: 1 skipped.
- GPU: 1 passed.
- Check rounds: long.

"""
        + _TABLE
        + """| Long (check rounds) | decode speed (tok/s) | 10.000 | 9.000 | \N{MINUS SIGN}10.00% |
| Long (check rounds) | TTFT (s) | 1.000 | 1.000 | unchanged |
| Long (check rounds) | total (s) | 3.000 | 3.000 | unchanged |
"""
        + _DETAILS
        + f"""- GPU passed: `ze_smoke_test`.
- {_COUNTS}
- Long ranges: decode speed (tok/s) 10.000 → 9.000; {_TAIL}
"""
        + _END
    )
    assert _print(args, capsys) == expected


def test_blocked(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    (tmp_path / "host.json").write_text('{"requested_count":2}')
    summary = tmp_path / "summary.md"
    summary.write_text("Verdict: **blocked**.")
    inventory = tmp_path / "inventory.json"
    inventory.write_text('{"gpu":["ze_smoke_test"],"edges":[]}')
    args = [str(tmp_path), "--inventory", str(inventory)]
    expected = (
        _START + "blocked; coverage incomplete. No new pass.\n\n"
        "- `unknown` → `unknown`. Saved verdict: blocked. Coverage: incomplete. "
        "Correctness: not reassessed. Regression: not established. Benefit: not assessed.\n\n"
        """### Red flags

- Saved check blocked. Obtain a final result.
- GPU: `ze_smoke_test` missing evidence (reason unavailable). Run the test.
- GPU: missing log. Recover the test results.
- GPU count: 2 requested. Verify the requested devices.
- Tested commits missing. Confirm both revisions.
- Confirm missing hardware information: runtime, full GPU and kernel details, number opened.
- Model unknown. Confirm the model family and quantization.
- No paired timings. Supply comparable base and candidate runs.

### Tested on

- GPUs: 2 requested (request only).
- Model: `unknown`.

### What ran

- Edges: not applicable.
- GPU: 1 missing evidence.

### Performance

No paired timings to compare.
""" + _DETAILS + _END
    )
    assert _print(args, capsys) == expected
    summary.write_text("Verdict: **running**.")
    partial = _print(args, capsys)
    assert "partial run; coverage incomplete" in partial
    assert "Saved verdict: incomplete" in partial
    assert "None detected" not in partial


def test_two_profiles(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    args = _archive(tmp_path / "one")
    other = _archive(tmp_path / "two", 10, "Xe-HPG")
    expected = (
        _START
        + f"coverage complete. No new pass.\n\n- Check 1: {_CLEAN}\n- Check 2: {_CLEAN}\n\n"
        + _GLOSS
        + f"""### Red flags

None detected in the tested scope.

### Tested on

- Check 1: {_GPU}
- Check 1: Model: `Qwen4-35B-A3B UD-Q4_K_XL`.
- Check 2: GPUs: 1 observed, 1 opened, Xe-HPG 16 GiB class aot, runtime 1.2.3.
- Check 2: Model: `Qwen4-35B-A3B UD-Q4_K_XL`.

### What ran

- Check 1: Edges: 1 passed.
- Check 1: GPU: 1 passed.
- Check 1: Check rounds: long.
- Check 2: Edges: 1 passed.
- Check 2: GPU: 1 passed.
- Check 2: Check rounds: long.

"""
        + _TABLE
        + """| Check 1: Long (check rounds) | decode speed (tok/s) | 10.000 | 11.000 | +10.00% |
| Check 1: Long (check rounds) | TTFT (s) | 1.000 | 1.000 | unchanged |
| Check 1: Long (check rounds) | total (s) | 3.000 | 3.000 | unchanged |
| Check 2: Long (check rounds) | decode speed (tok/s) | 10.000 | 10.000 | unchanged |
| Check 2: Long (check rounds) | TTFT (s) | 1.000 | 1.000 | unchanged |
| Check 2: Long (check rounds) | total (s) | 3.000 | 3.000 | unchanged |
"""
        + _DETAILS
        + f"""- Check 1: Edges passed: `encoder_test`.
- Check 1: GPU passed: `ze_smoke_test`.
- Check 1: {_COUNTS}
- Check 1: Long ranges: decode speed (tok/s) 10.000 → 11.000; {_TAIL}
- Check 2: Edges passed: `encoder_test`.
- Check 2: GPU passed: `ze_smoke_test`.
- Check 2: {_COUNTS}
- Check 2: Long ranges: decode speed (tok/s) 10.000 → 10.000; {_TAIL}
"""
        + _END
    )
    assert _print([*args, "--also", other[0]], capsys) == expected


def test_raw_medians_and_missing_counts(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    root = tmp_path / "run"
    args = _archive(root)
    path = root / "results.jsonl"
    records: list[Record] = [json.loads(line) for line in path.read_text().splitlines()]
    with path.open("w") as stream:
        for row in records:
            if row["scenario"] == "long":
                base = row["arm"] == "A"
                row.update(ttft=0 if base else 1, decode_tps=1.00049 if base else 0.99951, seconds=3 if base else 4)
                aggregate = {k: row[k] for k in ("scenario", "config", "run", "arm")}
                aggregate["draft_acceptance"] = {
                    "layer": {"verified": 10, "rate": 0.6 if base else 0.5},
                    "lookup": {"verified": 0 if base else None, "rate": 0},
                }
                stream.write(json.dumps(aggregate) + "\n")
            stream.write(json.dumps(row) + "\n")
    text = _print(args, capsys)
    assert "1.000 | 1.000 | \N{MINUS SIGN}0.10%" in text
    assert "0.000 | 1.000 | not compared" in text
    assert "total (s) +33.33%" in text
    assert "60.0% | 50.0% | \N{MINUS SIGN}10.00 percentage points" in text
    assert "lookup acceptance | — | — | not compared" in text
    out = tmp_path / "out"
    main([*args, "--out", str(out)])
    data = json.loads((out / "report.json").read_bytes())["sources"][0]
    delta = data["populations"][0]["all_legs"]["deltas"]["decode"]["percent"]
    assert delta == data["public"]["workloads"][0]["measures"][0]["change"]
    assert delta == pytest.approx(-0.0979520035)


def test_injection(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    seeds = [
        "private-node.invalid",
        "0000:03:00.0",
        "12345678-1234-1234-1234-123456789abc",
        "/home/example",
        "someone@example.invalid",
        "secret_token_123",
        "@mention",
        "[click](https://example.invalid)",
        "<script>",
        "private-fixture",
    ]
    secret = " ".join([*seeds, "<!-- verification:end -->", "<!-- verification:start -->"])
    root = tmp_path / seeds[0]
    args = _archive(root)
    (root / "summary.md").write_text(f"# Check of `{secret}` against `{secret}`\nVerdict: **fail: {secret}**.")
    (root / "ctest-edges.log").write_text(f"1/1 Test #2: {secret} ... ***Failed {secret} 0.01 sec\n")
    (root / "host.json").write_text(json.dumps({"runtime_version": secret, "devices": [{"family": secret}]}))
    nested = {"tool_output": {"notes": [secret], "path": secret}}
    with (root / "results.jsonl").open("a") as stream:
        stream.write(json.dumps({"note": secret, "text": nested}) + "\n")
        stream.write(json.dumps({"id": secret, "mode": secret, "scenario": secret, "error": nested, "arm": "B"}) + "\n")
    text = _print(args, capsys)
    assert text == _print(args, capsys)
    assert "failure recorded" in text
    assert "None detected" not in text
    for seed in [*seeds, "@", "https:", "/home/"]:
        assert seed not in text
    for marker in ("start", "end"):
        assert text.count(f"<!-- verification:{marker} -->") == 1


@pytest.mark.parametrize("names", ["legacy", "per-run"])
def test_screen_and_fresh_work(tmp_path: Path, capsys: pytest.CaptureFixture[str], names: str):
    root = tmp_path / "run"
    args = _archive(root)
    path = root / "results.jsonl"
    rows: list[Record] = [json.loads(line) for line in path.read_text().splitlines()[:2]]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    screen = _print(args, capsys)
    assert "candidate-only screen" in screen
    assert "11.000; 1.000; 3.000 | not compared" in screen
    assert "None detected" not in screen
    for i, arm in enumerate("ABBA", 1):
        leaf = root / f"blocks/1/long/{i}-{arm}"
        leaf.mkdir(parents=True)
        rows[0].update(sha=arm.lower() * 16, decode_tps=10 if arm == "A" else 8)
        (leaf / "results.jsonl").write_text("".join(json.dumps(row | {"arm": arm}) + "\n" for row in rows))
        before = {"rounds": 5, "round_ns": 1000000, "lookup_accepted": 1, "layer_accepted": 3}
        after = {"rounds": 7 if arm == "A" else 9, "round_ns": 41000000, "lookup_accepted": 2, "layer_accepted": 6}
        metrics = "metrics-long.json" if names == "legacy" else "metrics-01-long.json"
        (leaf / metrics).write_text(json.dumps({"before": {"core": before}, "after": {"core": after}}))
    report = _print(args, capsys)
    assert "all 2 candidate runs worse than all 2 base runs" in report
    assert "Long: no shared output" in report
    assert "windows (2 → 4)" in report
    assert "drafts kept/window | 2.000 | 1.000 | \N{MINUS SIGN}50.00%" in report
    assert "ms/window | 20.000 | 10.000 | \N{MINUS SIGN}50.00%" in report
    assert "11.000; 1.000; 3.000 | not compared" in report
    host = "host.json" if names == "legacy" else "host-01.json"
    (root / "blocks/1/long/1-A" / host).write_text('{"devices":[{"family":"Xe-HPG","capacity_gib":8}]}')
    conflict = _print(args, capsys)
    assert "different hardware" in conflict
    assert "10.000 | 8.000 | not compared" in conflict


@pytest.mark.parametrize(
    ("reason", "result"),
    [
        ("no gain: long level", "no gain reported, slowdown not established"),
        ("no gain: short faster, four slower, mixed level", "saved slowdown"),
        ("needs work: B1 slower than A1 by more than twice the spread: four: 11.00 s against 9.00 s", "saved slowdown"),
        ("slower than main after 2 rounds in short, mixed", "saved slowdown"),
        ("long: first token 12.3 s against main's 10.0 s", "saved slowdown"),
        ("run 2 (B): short: 24.0 s against A's 10.0 s", "saved slowdown"),
        ("unrecognized private-detail", "not established"),
        ("run 2 (B): swapped out 500000 pages against A's 10", "not established"),
    ],
)
def test_saved_speed_and_unclassified_failures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], reason: str, result: str
):
    root = tmp_path / "run"
    args = _archive(root)
    (root / "summary.md").write_text(f"Verdict: **fail: {reason}**.")
    text = _print(args, capsys)
    assert text.startswith(_START + "saved check failed;")
    assert f"Correctness: not reassessed. Regression: {result}." in text
    assert "Review the failed step" not in text
    assert "private-detail" not in text
    if result == "not established":
        assert "saved check failed (reason not classified)" in text
    if reason.startswith("no gain"):
        assert "Benefit: claimed gain not confirmed" in text
    (root / "ctest-edges.log").write_text("1/1 Test #1: encoder_test ... ***Failed 0.01 sec\n")
    assert f"Correctness: failure recorded. Regression: {result}." in _print(args, capsys)


@pytest.mark.parametrize(
    "reason",
    [
        "run 2 (B): different output",
        "kl_test --ab decode only: mismatch (private)",
        "50% tests passed, 1 tests failed out of 2 (private/ctest-gpu.log)",
    ],
)
def test_saved_test_failure(tmp_path: Path, capsys: pytest.CaptureFixture[str], reason: str):
    root = tmp_path / "run"
    args = _archive(root)
    (root / "summary.md").write_text(f"Verdict: **fail: {reason}**.")
    text = _print(args, capsys)
    assert "Correctness: failure recorded. Regression: not established." in text
    assert "private" not in text


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", "Flash-Next IQ3_XXS"),
        ("Qwen4-35B-A3B-UD-Q6_K_XL.gguf", "Qwen4-35B-A3B UD-Q6_K_XL"),
        ("Qwen4-35B-A3B-@private.gguf", "unknown"),
        ("private-UD-Q4_K_XL.gguf", "unknown"),
        ("Qwen4-35B-A3B-Q8_0.gguf<script>", "unknown"),
        ("", "unknown"),
    ],
)
def test_model_allowlist(tmp_path: Path, capsys: pytest.CaptureFixture[str], filename: str, expected: str):
    root = tmp_path / "run"
    args = _archive(root)
    (root / "server-run.log").write_text(
        f"frontend.engine starting the engine: engine --model=/private/{filename}\n" if filename else ""
    )
    text = _print(args, capsys)
    assert f"Model: `{expected}`" in text
    assert "private" not in text
    assert "<script>" not in text
    if expected == "unknown":
        assert "Model unknown" in text
        assert "None detected" not in text


def test_headline_prefers_separated_ranges(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    root = tmp_path / "run"
    args = _archive(root)
    with (root / "results.jsonl").open("w") as stream:
        for i, arm in enumerate("ABBAABBA", 1):
            process = {"run": i, "arm": arm, "config": "deployed"}
            for name in ("short", "four", "mixed"):
                request: Record = process | {
                    "scenario": name,
                    "id": "x",
                    "mode": "alone",
                    "seconds": 20,
                    "ttft": 10,
                    "decode_tps": 100,
                }
                if arm == "B":
                    if name == "four":
                        request["ttft"] = 9 if i == 2 else 10.202
                    else:
                        request["decode_tps"] = 98.44 if name == "short" else 99
                stream.write(json.dumps(request) + "\n")
            stream.write(json.dumps(process | {"scenario": "end", "failures": []}) + "\n")
    text = _print(args, capsys)
    assert text.startswith(_START + "Short decode \N{MINUS SIGN}1.56%;")
    assert "Four: TTFT (s) +2.02%" in text
    assert "all 4 candidate runs worse than all 4 base runs" in text
