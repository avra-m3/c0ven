"""Tiny histories with hand-counted tokens and rounds. No downloads or engine process."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import duckdb
import gguf
import pytest
from tokenizers import Tokenizer, models

import protocol
from frontend.model import Model
from frontend.template import ChatTemplate
from frontend.tokenizer import encode
from tools.workloads.__main__ import select
from tools.workloads.extract import Row, excerpts, linked, packed, request, sample, verify_tokens
from tools.workloads.profile import providers
from tools.workloads.review import review
from tools.workloads.sources import FILES, PARTITIONS, REPLAY, REVISION, SWE, prepare, served_model


def test_replay_sources_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    entries: list[Row] = []
    for key, path in PARTITIONS.items():
        name = f"{key}.parquet"
        data = key.encode()
        (tmp_path / name).write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        for mapping in (FILES, REPLAY):
            monkeypatch.setitem(mapping, name, (SWE, digest))
        entries.append({"rfilename": f"data/example/{path}", "lfs": {"sha256": digest}})
    (tmp_path / "catalog.json").write_bytes(packed({"sha": REVISION, "siblings": entries}))
    assert prepare(tmp_path, download=False, restore=True) == "example"


def test_served_heading(tmp_path: Path):
    # Pad the small BPE table to the real IDs. No downloaded tokenizer or tensor data.
    tokens = [f"unused{i}" for i in range(49623)]
    word = "ĠHeading"
    tokens[:11] = ["a", "b", "#", *word]
    tokens[550] = "##"
    for i in range(2, len(word)):
        tokens[100 + i] = word[:i]
    tokens[49622] = word
    writer = gguf.GGUFWriter(tmp_path / "iq3.header", "qwen4exp")
    writer.add_tokenizer_pre("qwen35")
    writer.add_token_list(tokens)
    writer.add_token_types([1] * len(tokens))
    writer.add_token_merges(["# #", *(f"{word[:i]} {word[i]}" for i in range(1, len(word)))])
    writer.add_chat_template("{{ messages[0].content }}")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    model = served_model(tmp_path)
    assert encode(model.tokenizer, "## Heading") == [550, 49622]


def test_wrong_split_and_corrupt_cache(tmp_path: Path):
    catalog = tmp_path / "catalog.json"
    entries: list[Row] = [
        {"rfilename": f"data/{key}/{path}", "lfs": {"sha256": FILES[f"{key}.parquet"][1]}}
        for key, path in PARTITIONS.items()
    ]
    catalog.write_bytes(packed({"sha": REVISION, "siblings": entries}))
    with pytest.raises(ValueError, match="split"):
        prepare(tmp_path, download=False, restore=True)
    entries[0]["rfilename"] = f"data/medium/{PARTITIONS['default']}"
    catalog.write_bytes(packed({"sha": REVISION, "siblings": entries}))
    (tmp_path / "default.parquet").write_bytes(b"broken")
    with pytest.raises(ValueError, match=r"default\.parquet: SHA-256 mismatch"):
        prepare(tmp_path, download=False, restore=True)


def _table(db: duckdb.DuckDBPyConnection, path: Path, query: str) -> None:
    db.execute(f"copy ({query}) to ? (format parquet)", [str(path)])


def test_children_do_not_multiply_rounds(tmp_path: Path):
    with duckdb.connect() as db:
        _table(
            db,
            tmp_path / "rounds.parquet",
            """
            select * from (values (1,'x','s',0,10,0,10,4),(2,'x','s',1,15,10,5,NULL),(3,'y','s',0,8,0,8,2))
            t(round_pk,provider,session_id,round_index,input_tokens_total,prefix_tokens,newly_append_tokens,output_tokens)
        """,
        )
        _table(
            db,
            tmp_path / "tool_calls.parquet",
            """
            select * from (values (1,12,true),(1,7,NULL)) t(round_pk,tool_wall_latency_ms,is_error)
        """,
        )
        _table(
            db,
            tmp_path / "timing_events.parquet",
            """
            select * from (values (1,2,to_timestamp(9)),(1,1,to_timestamp(10)),(1,3,to_timestamp(12)),
            (2,1,to_timestamp(15))) t(round_pk,event_index,timestamp)
        """,
        )
        profiles = providers(db, tmp_path)
    x = profiles["x"]
    assert x["sessions"] == profiles["y"]["sessions"] == 1
    assert x["rounds"] == 2
    assert x["calls"] == 2
    assert x["calls_with_known_status"] == x["reported_tool_errors"] == 1
    assert x["tools"]["p50_p90"] == [0, 2]
    assert x["span_ms"]["p50_p90"] == [0, 2000]
    assert x["median_session_median_gap_ms"] == 3000
    assert profiles["y"]["span_ms"]["known"] == 0
    assert x["output_tokens"] == {"known": 1, "p50_p90": [4, 4]}


def _history() -> list[Row]:
    return [
        {"role": "user", "content": "aa"},
        {
            "role": "assistant",
            "content": "b",
            "tool_calls": [{"id": "first", "function": {"name": "read", "arguments": "{}"}}],
        },
        {"role": "tool", "content": "ccc"},
        {
            "role": "assistant",
            "content": "dd",
            "tool_calls": [{"id": "second", "function": {"name": "read", "arguments": "{}"}}],
        },
        {"role": "tool", "content": "e"},
    ]


def test_fixed_history_and_real_dependency(tmp_path: Path):
    messages = _history()
    with duckdb.connect() as db:
        for part in ("default", "medium"):
            path = tmp_path / f"{part}.json"
            path.write_bytes(
                packed(
                    {
                        "instance_id": "issue",
                        "trajectory_id": part,
                        "repo": "planetlabs/gpq",
                        "language": "go",
                        "license": "MIT",
                        "resolved": 1,
                        "metadata": {
                            "category": "bug",
                            "teacher_model": {"enable_thinking": True},
                            "reference_patch": "secret",
                        },
                        "messages": messages,
                        "tools": ['{"type":"function","function":{"name":"read","parameters":{}}}'],
                    }
                )
            )
            db.execute(
                "copy (select * from read_json_auto(?)) to ? (format parquet)",
                [str(path), str(path.with_suffix(".parquet"))],
            )
        rows = list(sample(db, tmp_path))
    assert len(rows) == 2
    assert rows[0]["holdout"] == rows[1]["holdout"]
    model = Model(
        "toy",
        Tokenizer(models.BPE({c: i for i, c in enumerate("abcde")}, [])),
        ChatTemplate(
            "{% for m in messages %}{{m.content}}{% endfor %}"
            "{% if not add_generation_prompt %}{{ '<|im_end|>\\n' }}{% endif %}"
        ),
        frozenset(),
        protocol.Settings(),
    )
    turns: list[Row] = []
    cases = list(excerpts(model, rows[0], Counter(), turns))
    assert len(cases) == 1
    assert cases[0]["class"] == "short-tools"
    assert [
        (t["input_tokens_total"], t["prefix_tokens"], t["newly_append_tokens"], t["output_tokens"]) for t in turns
    ] == [(2, 0, 2, 1), (6, 2, 4, 2)]
    assert turns[1]["finish_reason"] is None
    data = b"".join(packed(request(rows[0], i)) + b"\n" for i in (1, 3))
    verify_tokens(model, data, cases)
    for field, value in (("input_tokens_total", 3), ("tokens_sha256", "wrong")):
        bad = dict(turns[0], **{field: value})
        with pytest.raises(ValueError, match="stored request token mismatch"):
            verify_tokens(model, data, [{"turns": [bad, turns[1]]}])
    body = request(rows[0], 3)
    assert body["tools"][0]["function"]["name"] == "read"
    assert body["messages"][-1]["tool_call_id"] == "first"
    assert b"secret" not in packed(body)
    assert b"second" not in packed(body)
    assert select([dict(cases[0], role="held-out")]) == []


def test_ambiguous_or_wrong_result():
    messages = _history()
    messages[2]["tool_call_id"] = "second"
    with pytest.raises(ValueError, match="orphan"):
        list(linked(messages))
    messages = _history()
    messages[1]["tool_calls"].append({"id": "parallel"})
    with pytest.raises(ValueError, match="ambiguous"):
        list(linked(messages))


def test_review():
    source = Path(__file__).parents[2] / "reference/messages.jsonl"
    histories = {r["id"]: r["messages"] for r in map(json.loads, source.read_text().splitlines())}
    events: list[Row] = [
        {"session": str(i), "start_ms": 0, "end_ms": 10, "messages": [i], "class": "routine"} for i in range(4)
    ]
    independent = review(events)
    assert independent["shape"] == "concurrent sessions"
    for i, e in enumerate(events):
        e["messages"] = histories[f"agent-turn{i + 1}"]
    forks = review(events)
    assert forks["shape"] == "concurrent snapshots"
    for i, e in enumerate(events):
        e.update(session="one", start_ms=10 * i, end_ms=10 * (i + 1), a=100, b=90)
    events[0].update(expected_call=["read", {"path": "x"}], observed_call=["read", {"path": "y"}])
    events[1]["reused_tokens"] = 0
    sequential = review(events)
    assert sequential["shape"] == "sequential session"
    assert sequential["checks"][0]["call_ok"] is False
    assert sequential["checks"][1]["followup_hit"] is False
    assert sequential["checks"][2]["followup_hit"] is None
    forced = review(
        [{"session": "stress", "start_ms": 0, "end_ms": 8, "messages": [], "class": "forced", "a": 100, "b": 110}]
    )
    assert forced["rate_delta_tok_s"] == {"forced": 10}
    assert sequential["rate_delta_tok_s"] == {"routine": -10}
    print(json.dumps([independent, forks, sequential, forced]))
