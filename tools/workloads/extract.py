"""Sample coding histories and count tokens through the OpenAI front end."""

import hashlib
import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import duckdb

from frontend import generate, openai_api
from frontend.model import Model
from frontend.tokenizer import encode
from tools.workloads.sources import PARTITIONS

type Row = dict[str, Any]
SEED = "coding-1"
CLASSES = ("short-tools", "reasoning-edit", "large-result")


def packed(value: object) -> bytes:
    """UTF-8 JSON for storage and hashing. Object order affects the model's tool descriptions."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def held_out(repo: str) -> bool:
    """Reserve one hash bucket of five. Every issue and every attempt in a repository stays together."""
    return int(hashlib.sha256(f"{SEED}:{repo.casefold()}".encode()).hexdigest(), 16) % 5 == 0


def sample(db: duckdb.DuckDBPyConnection, cache: Path) -> Iterator[Row]:
    """Yield seeded attempts from pinned Parquet in cache, with a separate held-out quota. Reject split conflicts."""
    issues: dict[str, bool] = {}
    chosen: dict[str, list[str]] = {}
    for part in PARTITIONS:
        counts: Counter[bool] = Counter()
        chosen[part] = []
        for repo, issue, attempt in db.execute(
            """
            select repo, instance_id, trajectory_id from read_parquet(?)
            order by sha256(? || trajectory_id),trajectory_id
        """,
            [str(cache / f"{part}.parquet"), SEED],
        ).fetchall():
            reserve = held_out(repo)
            if issues.setdefault(issue, reserve) != reserve:
                raise ValueError("issue crosses the repository split")
            if counts[reserve] < (6 if reserve else 16):
                counts[reserve] += 1
                chosen[part].append(attempt)
    yield from attempts(db, cache, chosen)


def attempts(db: duckdb.DuckDBPyConnection, cache: Path, chosen: dict[str, list[str]]) -> Iterator[Row]:
    """Read chosen trajectory IDs per partition key from cache using db. Omits patch fields."""
    for part, ids in chosen.items():
        rows = db.execute(
            """
            select repo,instance_id,trajectory_id,language,license,resolved,metadata.category as category,
                   metadata.teacher_model as teacher,messages,tools from read_parquet(?)
            where trajectory_id in (select unnest(?)) order by trajectory_id
        """,
            [str(cache / f"{part}.parquet"), ids],
        )
        keys = [col[0] for col in rows.description]
        for values in rows.fetchall():
            row = dict(zip(keys, values, strict=True))
            yield dict(row, partition=PARTITIONS[part], holdout=held_out(row["repo"]))


def linked(messages: list[Row]) -> Iterator[int]:
    """Yield assistant indices. Link missing result IDs in place only for one outstanding call; reject ambiguity."""
    pending: set[str] = set()
    seen: set[str] = set()
    for i, m in enumerate(messages):
        if m["role"] == "tool":
            call = m.get("tool_call_id")
            if call is None and len(pending) == 1:
                call = m["tool_call_id"] = next(iter(pending))
            if call not in pending:
                raise ValueError("ambiguous or orphan tool result")
            pending.remove(call)
        elif pending:
            raise ValueError("missing tool result")
        elif m["role"] == "assistant":
            calls: list[Row] = m.get("tool_calls") or []
            for c in calls:
                if not c.get("id") or c["id"] in seen:
                    raise ValueError("missing or duplicate call ID")
                seen.add(c["id"])
                pending.add(c["id"])
            yield i
    if pending:
        raise ValueError("missing tool result")


def request(row: Row, index: int) -> Row:
    """Build the fixed-history body before message index. Invalid tool JSON raises ValueError."""
    teacher = row["teacher"]
    return {
        "messages": row["messages"][:index],
        "tools": [json.loads(t) for t in row["tools"]],
        "chat_template_kwargs": {
            k: teacher[k] for k in ("enable_thinking", "reasoning_effort") if teacher.get(k) is not None
        },
    }


def verify_tokens(model: Model, data: bytes, cases: list[Row]) -> None:
    """Re-render stored JSONL in manifest order. Reject mismatched counts, token digests or line counts."""
    turns = (turn for case in cases for turn in case["turns"])
    for line, turn in zip(data.splitlines(), turns, strict=True):
        req, _ = openai_api.parse(json.loads(line), model.defaults, model.template.efforts)
        ids = generate.render(model, req).ids
        if len(ids) != turn["input_tokens_total"] or hashlib.sha256(packed(ids)).hexdigest() != turn["tokens_sha256"]:
            raise ValueError(f"stored request token mismatch: {turn['input_sha256']}")


def _turn(model: Model, row: Row, i: int, previous: list[int]) -> tuple[Row, list[int]]:
    body = request(row, i)
    req, _ = openai_api.parse(body, model.defaults, model.template.efforts)
    prompt = generate.render(model, req)
    shared = next(
        (j for j, (a, b) in enumerate(zip(previous, prompt.ids, strict=False)) if a != b),
        min(len(previous), len(prompt.ids)),
    )
    # Render the archived answer separately. Never return the completed conversation as a request.
    answer = row["messages"][i]
    full, _ = openai_api.parse(request(row, i + 1), model.defaults, model.template.efforts)
    text = model.template.render(replace(full.conversation, add_generation_prompt=False))
    output = None
    if text.startswith(prompt.text) and text.endswith("<|im_end|>\n"):
        output = len(encode(model.tokenizer, text[len(prompt.text) :].removesuffix("<|im_end|>\n")))
    calls: list[Row] = answer.get("tool_calls") or []
    return {
        "index": i,
        "input_sha256": hashlib.sha256(packed(body)).hexdigest(),
        "tokens_sha256": hashlib.sha256(packed(prompt.ids)).hexdigest(),
        "input_tokens_total": len(prompt.ids),
        "prefix_tokens": shared,
        "newly_append_tokens": len(prompt.ids) - shared,
        "output_tokens": output,
        "draft_positions": max(0, output - 1) if output is not None else None,
        "tools": [c["function"]["name"] for c in calls],
        "response_type": "tool_calls" if calls else "text",
        "finish_reason": answer.get("finish_reason"),
        "terminal_text": not calls and bool(answer.get("content")) and i == len(row["messages"]) - 1,
    }, prompt.ids


def excerpts(model: Model, row: Row, skips: Counter[str], observed: list[Row]) -> Iterator[Row]:
    """Yield classified requests, append usable turns to observed and count broken histories in skips. Links IDs."""
    previous: list[int] = []
    prior: Row | None = None
    messages = row["messages"]
    try:
        for i in linked(messages):
            turn, previous = _turn(model, row, i, previous)
            observed.append(turn)
            length = turn["output_tokens"]
            if length is None:
                skips["unknown output"] += 1
            elif length >= 512 and (messages[i].get("reasoning_content") or "edit" in turn["tools"]):
                yield _case(row, "reasoning-edit", [turn])
            if prior and i == prior["index"] + 2 and messages[i - 1]["role"] == "tool" and length:
                size = len(encode(model.tokenizer, messages[i - 1]["content"] or ""))
                if size >= 2048:
                    yield _case(row, "large-result", [prior, turn], size)
                elif prior["tools"] and turn["tools"] and 0 < (prior["output_tokens"] or 0) <= 256 and length <= 256:
                    yield _case(row, "short-tools", [prior, turn], size)
            prior = turn
    except ValueError as exc:
        skips[str(exc) if type(exc) is ValueError else type(exc).__name__] += 1


def _case(row: Row, kind: str, turns: list[Row], result_tokens: int | None = None) -> Row:
    first = turns[0]
    turns = [dict(first, prefix_tokens=0, newly_append_tokens=first["input_tokens_total"]), *turns[1:]]
    return {
        k: row[k]
        for k in (
            "repo",
            "license",
            "language",
            "instance_id",
            "trajectory_id",
            "partition",
            "category",
            "teacher",
            "resolved",
        )
    } | {
        "id": f"{row['trajectory_id']}:{kind}:{first['index']}",
        "class": kind,
        "role": "held-out" if row["holdout"] else ("tail" if kind == "large-result" else "routine"),
        "result_tokens": result_tokens,
        "turns": turns,
    }
