"""The runner's required CTest cases and the evidence for one invocation."""

import json
import re
import subprocess
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_SHARED = """ze_smoke moe step_rows topk gemm qgemm swiglu_limit dflash_attn attn yarn_kernel kv16"""
_FLASH = """matvec gdn_chunk hugetlb_kv_ckpt qwen4exp_hugetlb_kv_ckpt batch pack mtp_provider_gpu
            dflash_provider_gpu dflash kl"""
_QWEN = """qwen4_features qwen4_hc qwen4_prompt_p2p qwen4_qsa_selection qwen4_gdn_chunk
           qwen4_dflash_provider_gpu qwen4_terminal_fork qwen4_dflash qwen4_mtp_provider_gpu qwen4_kl"""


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


def _outcome(case: ET.Element) -> _Row:
    status = case.get("status")
    output = case.findtext("system-out") or ""
    if status == "fail" and (mismatch := re.search(r"(no GPU found|\d+ cards ran), ENGINE_EXPECT_GPUS=\d+", output)):
        return {"status": "failed", "reason": mismatch[0], "topology_missing": True}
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


def run(build: Path, out: Path, profile: str, step: str, args: Sequence[str], *, env: dict[str, str]) -> _Row:
    """Discover and run the same filters in build. Keep logs in out and return a versioned invocation record."""
    required = REQUIRED[profile][step]
    devices = int(env["ENGINE_EXPECT_GPUS"])
    results: dict[str, _Row] = {}
    row: _Row = {
        "schema_version": 1,
        "kind": "ctest",
        "profile": profile,
        "step": step,
        "devices": devices,
        "required": required,
        "selected": [],
        "results": results,
        "rc": None,
        "verdict": "blocked",
    }
    log = out / f"ctest-{step}.log"
    xml = log.with_suffix(".xml")
    cmd = ["ctest", *args]
    try:
        with log.open("wb") as stream:
            show = subprocess.run(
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
            rc = subprocess.run(
                [*cmd, "--no-tests=error", "--output-junit", str(xml), "--output-on-failure"],
                cwd=build,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            ).returncode
            row["rc"] = rc
        for name, disabled in selected.items():
            if not disabled:
                results[name] = {"status": "missing"}
        _reconcile(xml, selected, results)
    except (OSError, ValueError, TypeError, KeyError, ET.ParseError, subprocess.CalledProcessError) as exc:
        row["summary"] = f"{step}: {exc} ({log})"
        return row
    failed: list[str] = []
    gaps: list[str] = []
    for name in required:
        result = results[name]
        if result["status"] == "failed" and not result.get("topology_missing"):
            failed.append(name)
        elif result["status"] != "passed":
            gaps.append(f"{name}: {result['status']} {result.get('reason', '')}".strip())
        elif "cards" in result and result["cards"] != devices:
            gaps.append(f"{name}: expected {devices} cards, observed {result['cards']}")
    if failed:
        row.update(verdict="fail", summary=f"failed: {', '.join(failed)} ({log})")
    elif gaps:
        row["summary"] = "; ".join(gaps)
    # CTest exits 8 for a failed test, including a candidate-only case.
    elif rc and not (rc == 8 and any(results[n]["status"] == "failed" for n in selected.keys() - set(required))):
        row["summary"] = f"ctest rc {rc} ({log})"
    else:
        row.update(verdict="pass", summary=f"{len(required)} required tests passed")
    return row
