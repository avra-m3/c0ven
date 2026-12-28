"""The runner's required CTest cases and the evidence for one invocation."""

import json
import math
import re
import subprocess
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tools import check_child

_SHARED = """ze_smoke moe step_rows topk gemm qgemm swiglu_limit dflash_attn attn yarn_kernel kv16"""
_FLASH = """matvec gdn_chunk qwen4exp_hugetlb_kv_ckpt batch pack mtp_provider_gpu
            dflash_provider_gpu dflash kl nemochonk_kernels pixtral_gpu"""
_QWEN = """qwen4_gdn qwen4_features qwen4_hc qwen4_prompt_p2p qwen4_qsa_selection qwen4_gdn_chunk
           qwen4_dflash_provider_gpu qwen4_dflash qwen4_mtp_provider_gpu qwen4_kl hugetlb_kv_ckpt"""


def _names(stems: str) -> list[str]:
    return [f"{stem}_test" for stem in stems.split()]


REQUIRED = {
    "flash-next": {"gpu": _names(f"{_SHARED} {_FLASH}"), "edges": _names("api vision encoder")},
    "qwen4": {
        "gpu": _names(f"{_SHARED} {_QWEN}"),
        "matvec": _names("matvec"),
        "edges": _names("qwen4_api qwen4_encoder"),
    },
}
QWEN4_GPU_TESTS = "^(" + "|".join(f"{_SHARED} {_QWEN}".split()) + ")_test$"
_Row = dict[str, Any]


def _selection(data: bytes) -> dict[str, bool]:
    info: _Row = json.loads(data)
    if info["kind"] != "ctestInfo" or info["version"]["major"] != 1:
        raise ValueError("expected CTest json-v1")
    selected: dict[str, bool] = {}
    for test in info["tests"]:
        name = test["name"]
        if not isinstance(name, str) or not name or name in selected:
            raise ValueError(f"invalid or duplicate test: {name!r}")
        selected[name] = any(p["name"] == "DISABLED" and p["value"] for p in test.get("properties", []))
    return selected


def kl_cards(output: str) -> int | None:
    """Return the model's loaded card count from a KL dump log, or None without evidence."""
    match = re.search(r"^loaded in [\d.]+ s: (\d+) card\(s\),", output, re.MULTILINE)
    return int(match[1]) if match else None


def encoder(profile: str, required: list[str], output: str) -> _Row:
    """Judge one encoder's JUnit output against the verified embedding stems. Missing evidence blocks."""
    results: dict[str, _Row] = {}
    gaps: list[str] = []
    ended = False
    for line in output.splitlines():
        if not line.startswith("SUBCASE"):
            continue
        if line == "SUBCASES END" and not ended:
            ended = True
            continue
        fields = line.split()
        if ended or len(fields) < 3 or fields[0] != "SUBCASE":
            gaps.append(f"invalid record: {line}")
            continue
        _, name, status, *values = fields
        if status == "run" and not values and name not in results:
            results[name] = {"status": "run"}
            continue
        if name not in results or results[name]["status"] != "run":
            gaps.append(f"unexpected record: {line}")
            continue
        if status == "skipped":
            results[name] = {"status": status, "reason": " ".join(values)}
        elif status in ("passed", "failed"):
            try:
                mean, minimum = map(float, values)
            except ValueError:
                if status == "failed":
                    results[name] = {"status": status, "reason": " ".join(values)}
                else:
                    gaps.append(f"invalid record: {line}")
                continue
            if not math.isfinite(mean) or not math.isfinite(minimum):
                results[name] = {"status": "failed", "reason": "non-finite cosine"}
                continue
            if mean < 0.999 or minimum < 0.95:
                status = "failed"
            results[name] = {"status": status, "mean_cos": mean, "min_cos": minimum}
        else:
            gaps.append(f"invalid record: {line}")
    if not required or not ended or "Test output truncated" in output or "test output was removed" in output:
        gaps.append("incomplete encoder output")
    for name in sorted(results.keys() - set(required)):
        gaps.append(f"unlisted: {name}")
    for name in required:
        result = results.setdefault(name, {"status": "missing"})
        if result["status"] != "passed":
            gaps.append(f"{name}: {result['status']} {result.get('reason', '')}".strip())
    failed = any(result["status"] == "failed" for result in results.values())
    return {
        "event": "encoder",
        "note": "encoder",
        "v": 1,
        "profile": profile,
        "required": required,
        "results": results,
        "verdict": "fail" if failed else "blocked" if gaps else "pass",
        "summary": "; ".join(gaps) or f"{len(required)} encoder subcases passed",
    }


def _outcome(case: ET.Element) -> _Row:
    status = case.get("status")
    output = case.findtext("system-out") or ""
    for tag in ("failure", "error", "skipped"):
        child = case.find(tag)
        if child is not None:
            reason = child.get("message") or child.text or tag
            if tag != "skipped":
                return {"status": "failed", "reason": reason}
            if reason.startswith("Unable to find executable"):
                return {"status": "not run", "reason": reason}
            return {"status": "skipped", "reason": f"{reason}: {output.strip()}" if output.strip() else reason}
    if status == "fail":
        return {"status": "failed"}
    if status != "run":
        return {"status": "not run", "reason": status or "no status"}
    result: _Row = {"status": "passed"}
    if case.get("name") == "ze_smoke_test":
        match = re.search(r"^PASS: (\d+) card\(s\)$", output, re.MULTILINE)
        result["cards"] = int(match[1]) if match else None
    if case.get("name") in ("kl_test", "qwen4_kl_test"):
        result["cards"] = kl_cards(output)
    return result


def _reconcile(xml: Path, selected: dict[str, bool], results: dict[str, _Row]) -> None:
    seen: set[str] = set()
    for case in ET.parse(xml).iter("testcase"):
        name = case.attrib["name"]
        if name in seen:
            raise ValueError(f"duplicate JUnit result: {name}")
        seen.add(name)
        if not selected.get(name):
            results[name] = _outcome(case)
            if name in ("encoder_test", "qwen4_encoder_test"):
                results[name]["output"] = case.findtext("system-out") or ""


def run(build: Path, out: Path, profile: str, step: str, args: Sequence[str], *, env: dict[str, str]) -> _Row:
    """Discover and run the same filters in build. Keep logs in out and return a versioned invocation record."""
    required = REQUIRED[profile][step]
    devices = int(env["ENGINE_EXPECT_GPUS"])
    results: dict[str, _Row] = {}
    if profile == "flash-next" and step == "gpu":
        results["hugetlb_kv_ckpt_test"] = {"status": "not_applicable", "reason": "Qwen4 test; Flash profile"}
    # Older evidence readers keep notes without treating them as command results.
    row: _Row = {
        "note": "ctest",
        "event": "ctest",
        "v": 1,
        "profile": profile,
        "suite": step,
        "devices": devices,
        "required": required,
        "selected": [],
        "results": results,
        "returncode": None,
        "verdict": "blocked",
    }
    log = out / f"ctest-{step}.log"
    xml = log.with_suffix(".xml")
    cmd = ["ctest", *args]
    try:
        with log.open("wb") as stream:
            show = check_child.run(
                [*cmd, "--show-only=json-v1"], cwd=build, env=env, stdout=subprocess.PIPE, stderr=stream, check=True
            )
            selected = _selection(show.stdout)
            row["selected"] = list(selected)
            for name, disabled in selected.items():
                results[name] = {"status": "not run", "reason": "disabled" if disabled else "not started"}
            missing = sorted(set(required) - selected.keys())
            if missing:
                for name in missing:
                    results[name] = {"status": "missing"}
                raise ValueError(f"missing from discovery: {', '.join(missing)}")
            if xml.exists():
                raise ValueError(f"refusing stale JUnit file: {xml}")
            rc = check_child.run(
                [
                    *cmd,
                    "--no-tests=error",
                    "--output-junit",
                    str(xml),
                    "--output-on-failure",
                    "--test-output-size-passed",
                    "1048576",
                    "--test-output-size-failed",
                    "1048576",
                ],
                cwd=build,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            ).returncode
            row["returncode"] = rc
        for name, disabled in selected.items():
            if not disabled:
                results[name] = {"status": "missing"}
        _reconcile(xml, selected, results)
    except (OSError, ValueError, TypeError, KeyError, ET.ParseError, subprocess.CalledProcessError) as exc:
        row["summary"] = f"{step}: {exc} ({log})"
        return row
    failed = [name for name, result in results.items() if result["status"] == "failed"]
    gaps: list[str] = []
    for name in required:
        result = results[name]
        if result["status"] != "passed":
            gaps.append(f"{name}: {result['status']} {result.get('reason', '')}".strip())
        elif "cards" in result and result["cards"] != devices:
            gaps.append(f"{name}: expected {devices} cards, observed {result['cards']}")
    if failed:
        row.update(verdict="fail", summary=f"failed: {', '.join(failed)} ({log})")
    elif gaps:
        row["summary"] = "; ".join(gaps)
    elif rc:
        row["summary"] = f"ctest rc {rc} ({log})"
    else:
        row.update(verdict="pass", summary=f"{len(required)} required tests passed")
    return row
