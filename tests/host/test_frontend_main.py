"""The front end's command line, and the engine's that it builds."""

from __future__ import annotations

import contextlib
import re
import tempfile
from pathlib import Path

import pytest

from engine import process
from frontend.__main__ import engine_argv, parse_args, table_cache, version
from frontend.model import first_shard, load
from tests.helpers import write_gguf


def test_version_prints_the_projects_version(capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit) as e:
        parse_args(["--version"])
    assert e.value.code == 0
    assert capsys.readouterr().out == f"c0ven {version()}\n"
    assert re.fullmatch(r"\d+\.\d+\.\d+", version())


def test_the_native_engine_gets_the_architecture_and_the_table_cache():
    """So the engine reads the GGUF's tensor table once per front end, and its header never."""
    args = parse_args(["--model", "/models/m-00001-of-00002.gguf", "--slots", "2"])
    assert (args.context, args.sleep_mode) == (0, "keep")
    argv = engine_argv(args, "qwen4exp", Path("/tmp/cache"))
    assert argv[argv.index("--model") + 1] == "/models/m-00001-of-00002.gguf"
    assert argv[argv.index("--arch") + 1] == "qwen4exp"
    assert argv[argv.index("--table-cache") + 1] == "/tmp/cache"


@pytest.mark.parametrize("limit", ["nan", "-2", "0", "inf", str(1 << 34)])
def test_ram_limit_must_fit_before_starting_engine(limit: str):
    with pytest.raises(SystemExit):
        parse_args(["--ram-max", limit])


@pytest.mark.parametrize("arch", ["qwen4", "qwen4exp", "nemochonk"])
def test_placement_flags_reach_engine(arch: str, tmp_path: Path):
    opts = ["--model", str(tmp_path), "--experts", "0", "--prompt-chunk", "0", "--kv-resident", "0", "--ram-max", "12"]
    parsed = process.parse_args(engine_argv(parse_args([*opts, "--no-vision"]), arch)[3:])
    assert parsed.no_vision
    assert (parsed.experts, parsed.prompt_chunk, parsed.kv_resident, parsed.ram_max) == (0, 0, 0, 12.0)
    other = parse_args(["--model", str(tmp_path), "--vision", str(tmp_path), "--kv-resident", "32k"])
    parsed = process.parse_args(engine_argv(other, arch)[3:])
    assert (parsed.vision, parsed.no_vision, parsed.kv_resident) == (tmp_path, False, 32768)


def test_nano_cli(tmp_path: Path):
    for path in (tmp_path, tmp_path / "consolidated.safetensors.index.json", tmp_path / "a.safetensors"):
        args = parse_args(["--model", str(path)])
        assert (args.context, args.sleep_mode) == (0, "keep")
        argv = engine_argv(args, "nemochonk")
        assert argv[argv.index("--model") + 1] == str(path)
        assert argv[argv.index("--arch") + 1] == "nemochonk"
        assert argv[argv.index("--context") + 1] == "0"
    base = ["--model", str(tmp_path)]
    assert "--no-draft" in engine_argv(parse_args([*base, "--no-draft"]), "nemochonk")
    assert parse_args([*base, "--context", "4096", "--sleep-mode", "exit"]).context == 4096
    assert parse_args([*base, "--context", "1048576"]).context == 1_048_576
    args = parse_args([*base, "--sleep-mode", "keep", "--kv-disk", "/tmp/kv", "--kv-disk-gib", "5"])
    forwarded = process.parse_args(engine_argv(args, "nemochonk")[3:])
    assert (args.sleep_mode, forwarded.kv_disk, forwarded.kv_disk_gib) == ("keep", Path("/tmp/kv"), 5.0)


@pytest.mark.parametrize(
    "forwarded", [["--engine-arg=--kv-disk=/tmp/kv"], ["--engine-arg=--kv-disk", "--engine-arg=/tmp/kv"]]
)
def test_nano_accepts_forwarded_disk_kv(tmp_path: Path, forwarded: list[str]):
    args = parse_args(["--model", str(tmp_path), "--start", "asleep", *forwarded])
    forwarded_args = process.parse_args(engine_argv(args, "nemochonk")[3:])
    assert forwarded_args.arch == "nemochonk"
    assert forwarded_args.kv_disk == Path("/tmp/kv")


def test_the_mock_engine_has_no_model_file():
    args = parse_args(["--engine-backend", "mock", "--arch", "qwen4exp"])
    argv = engine_argv(args, "", Path("/tmp/cache"))
    assert argv[argv.index("--arch") + 1] == "qwen4exp"
    assert "--model" not in argv
    assert "--table-cache" not in argv


def test_without_a_writable_directory_the_engine_reads_its_own_table(monkeypatch: pytest.MonkeyPatch):
    """A container with a read-only root has no temporary directory: the front end still starts."""

    def nowhere(*_: object, **__: object) -> tempfile.TemporaryDirectory[str]:
        raise FileNotFoundError("No usable temporary directory found")

    monkeypatch.setattr(tempfile, "TemporaryDirectory", nowhere)
    with contextlib.ExitStack() as stack:
        cache = table_cache(stack)
    assert cache is None
    args = parse_args(["--model", "/models/m-00001-of-00002.gguf"])
    assert "--table-cache" not in engine_argv(args, "qwen4exp", cache)


def test_the_kv_pool_reaches_the_engine_only_when_set():
    args = parse_args(["--engine-backend", "mock", "--slots", "4", "--kv-tokens", "512k"])
    argv = engine_argv(args, "", None)
    assert argv[argv.index("--kv-tokens") + 1] == "524288"
    assert "--kv-tokens" not in engine_argv(parse_args(["--engine-backend", "mock"]), "", None)


def test_the_default_limit_takes_a_token_count():
    assert parse_args(["--default-max-tokens", "32k"]).default_max_tokens == 32_768
    assert parse_args([]).default_max_tokens == 0


def test_metrics_are_not_logged_unless_asked():
    assert parse_args([]).metrics_log == 0
    assert parse_args(["--metrics-log", "60"]).metrics_log == 60


def test_the_model_is_read_from_the_first_shard_given_any(tmp_path: Path):
    write_gguf(tmp_path / "m-00001-of-00003.gguf", "testarch", "{{ messages }}")
    (tmp_path / "m-00003-of-00003.gguf").write_bytes(b"")
    assert first_shard(tmp_path / "m-00003-of-00003.gguf") == tmp_path / "m-00001-of-00003.gguf"
    assert first_shard(tmp_path / "m.gguf") == tmp_path / "m.gguf"
    model = load(tmp_path / "m-00003-of-00003.gguf")
    assert model.arch == "testarch"
    assert model.path == str(tmp_path / "m-00003-of-00003.gguf")


def test_kv_disk_flags_reach_the_engine_and_reject_non_positive_cap(tmp_path: Path):
    args = parse_args(["--engine-backend", "mock", "--kv-disk", str(tmp_path), "--kv-disk-gib", "12.5"])
    argv = engine_argv(args)
    assert argv[argv.index("--kv-disk") + 1] == str(tmp_path)
    assert argv[argv.index("--kv-disk-gib") + 1] == "12.5"
    with pytest.raises(SystemExit):
        parse_args(["--kv-disk-gib", "0"])
    for bad in ("-1", "nan", "inf"):
        with pytest.raises(SystemExit):
            parse_args(["--kv-disk-gib", bad])
