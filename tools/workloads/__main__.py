"""Build a pool once, or restore only the selected histories from pinned public partitions."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from math import ceil
from pathlib import Path

import duckdb

from frontend.model import Model
from tools.workloads.extract import (
    CLASSES,
    SEED,
    Row,
    attempts,
    excerpts,
    linked,
    packed,
    request,
    sample,
    verify_tokens,
)
from tools.workloads.profile import providers
from tools.workloads.sources import CATALOG, FILES, METADATA_BYTES, PARTITIONS, prepare, served_model


def select(pool: list[Row]) -> list[Row]:
    """Prefer terminal answers, diverse partitions, outcomes and tasks, then small inputs. Exclude held-out repos."""
    selected: list[Row] = []
    for kind in ("reasoning-edit", "short-tools", "large-result"):
        eligible = [
            c
            for c in pool
            if c["class"] == kind and c["role"] != "held-out" and c["repo"] not in {s["repo"] for s in selected}
        ]
        if eligible:
            selected.append(
                min(
                    eligible,
                    key=lambda c: (
                        not c["turns"][-1]["terminal_text"],
                        c["partition"] in {s["partition"] for s in selected},
                        c["resolved"] in {s["resolved"] for s in selected},
                        c["category"] in {s["category"] for s in selected},
                        sum(t["input_tokens_total"] for t in c["turns"]),
                        c["id"],
                    ),
                )
            )
    return selected


def _profile(rows: list[Row]) -> Row:
    result: Row = {
        "rounds": len(rows),
        "types": Counter(r["response_type"] for r in rows),
        "multi_call_rounds": sum(len(r["tools"]) > 1 for r in rows),
    }
    for key in ("input_tokens_total", "prefix_tokens", "newly_append_tokens", "output_tokens"):
        values = sorted(r[key] for r in rows if r[key] is not None)
        result[key] = {
            "known": len(values),
            "p50_p90": [values[ceil(len(values) * q) - 1] for q in (0.5, 0.9)] if values else None,
        }
    return result


def _build(db: duckdb.DuckDBPyConnection, cache: Path, out: Path, model: Model) -> Row:
    pool: list[Row] = []
    profiles: Row = {"providers": providers(db, cache)}
    grouped: dict[str, list[Row]] = {"sample": [], "held-out": []}
    skips: dict[str, Counter[str]] = {key: Counter() for key in grouped}
    sessions: list[Row] = []
    for row in sample(db, cache):
        group = "held-out" if row["holdout"] else "sample"
        start = len(grouped[group])
        pool.extend(excerpts(model, row, skips[group], grouped[group]))
        sessions.append(
            {k: v for k, v in row.items() if k not in ("tools", "messages")}
            | {
                "observed": len(grouped[group]) - start,
                "rounds": sum(m["role"] == "assistant" for m in row["messages"]),
            }
        )
    selected = select(pool)
    for group, turns in grouped.items():
        held = group == "held-out"
        subset = [s for s in sessions if s["holdout"] == held]
        total = sum(s["rounds"] for s in subset)
        profiles[group] = _profile(turns) | {
            "source_rounds": total,
            "skipped_rounds": total - len(turns),
            "diagnostics": skips[group],
            "sessions": len(subset),
            "pool": Counter(c["class"] for c in pool if (c["role"] == "held-out") == held),
        }
    profiles["selected"] = _profile([t for c in selected for t in c["turns"]])
    profiles["selected"]["sessions"] = len(selected)
    profiles["gaps"] = [k for k in CLASSES if not any(c["class"] == k for c in selected)]
    profiles["gaps"].extend(["observed timing", "measured cache reuse", "task success oracle"])
    for name, source in {
        **profiles["providers"],
        "sample": profiles["sample"],
        "held-out": profiles["held-out"],
    }.items():
        for metric in ("input_tokens_total", "prefix_tokens", "newly_append_tokens", "output_tokens"):
            levels = source[metric]["p50_p90"]
            if levels and not any(
                t[metric] is not None and t[metric] >= levels[1] for c in selected for t in c["turns"]
            ):
                profiles["gaps"].append(f"{name} {metric} at or above p90")
    for name, items in (("pool", pool), ("sessions", sessions)):
        (out / f"{name}.jsonl").write_bytes(b"".join(packed(item) + b"\n" for item in items))
    (out / "profiles.json").write_text(json.dumps(profiles, indent=2) + "\n")
    return {
        "version": 1,
        "seed": SEED,
        "recipe": "python -m tools.workloads CACHE OUT --download",
        "sources": FILES,
        "gguf_header_bytes": METADATA_BYTES,
        "tokens_sha256_format": "SHA-256 of compact JSON array of input token IDs, no trailing newline",
        "config": "v2.0",
        "catalog": CATALOG,
        "attribution": "Excerpts adapted from NVIDIA Open-SWE-Traces and aggregate statistics from "
        "TraceLab © 2026 SyFI Lab, University of Washington. CC BY 4.0 https://creativecommons.org/licenses/by/4.0/",
        "settings": asdict(model.defaults),
        "original_sampling": None,
        "state": "cold per case, sequential fixed history",
        "timing": "synthetic zero delay after completion",
        "tool_schema": "request.tools",
        "linkage": "Infer missing result IDs only for one outstanding call; stop at ambiguous histories.",
        "assertions": ["no truncation", "validate calls against request.tools"],
        "task_success_oracle": None,
        "cases": selected,
    }


def _restore(db: duckdb.DuckDBPyConnection, cache: Path, out: Path, manifest: Row, model: Model | None) -> None:
    cases: list[Row] = manifest["cases"]
    ids = {p: [c["trajectory_id"] for c in cases if c["partition"] == path] for p, path in PARTITIONS.items()}
    rows = {r["trajectory_id"]: r for r in attempts(db, cache, ids)}
    bodies: list[bytes] = []
    for case in cases:
        row = rows[case["trajectory_id"]]
        indices = linked(row["messages"])
        for turn in case["turns"]:
            i = turn["index"]
            if i not in indices:
                raise ValueError(f"{case['id']}: expected assistant at {i}")
            body = packed(request(row, i))
            if hashlib.sha256(body).hexdigest() != turn["input_sha256"]:
                raise ValueError(f"{case['id']}: request hash mismatch at {i}")
            bodies.append(body + b"\n")
    data = b"".join(bodies)
    if model is not None:
        verify_tokens(model, data, cases)
    digest = hashlib.sha256(data).hexdigest()
    if manifest.setdefault("requests_sha256", digest) != digest:
        raise ValueError("requests.jsonl digest mismatch")
    (out / "requests.jsonl").write_bytes(data)
    (out / "selection.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"{len(cases)} cases, {len(bodies)} requests, SHA-256 {digest}")


def main() -> None:
    """Read cache and write a bundle to the output directory. Network access requires --download."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--restore", type=Path, help="frozen manifest; skip profiling and selection")
    args = parser.parse_args()
    split = prepare(args.cache, args.download, args.restore is not None)
    args.out.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(config={"threads": 1, "memory_limit": "3GB"}) as db:
        model = None
        if args.restore:
            manifest = json.loads(args.restore.read_text())
            if manifest.get("version") != 1 or not manifest.get("cases") or not manifest.get("requests_sha256"):
                raise ValueError("invalid frozen workload manifest")
        else:
            model = served_model(args.cache)
            manifest = _build(db, args.cache, args.out, model)
        _restore(db, args.cache, args.out, manifest, model)
        manifest["split"] = split
        (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
