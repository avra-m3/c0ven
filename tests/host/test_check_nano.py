"""Nano preflight verifies the files used by the requested check before loading any device library."""

import hashlib
import json
import struct
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from engine.memory_plan import PlanOptions
from tools import check_nano as nano
from tools.model_fetch import RemoteFile


def _pin(path: Path) -> RemoteFile:
    data = path.name.encode()
    path.write_bytes(data)
    return RemoteFile("", path.name, len(data), hashlib.sha256(data).hexdigest())


@pytest.fixture
def assets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "indexed"
    root.mkdir()
    index = [_pin(root / f.name) for f in nano.NANO_INDEXED]
    draft = tmp_path / "draft"
    draft.mkdir()
    monkeypatch.setattr(nano, "NANO_INDEXED", index)
    monkeypatch.setattr(nano, "NANO_DRAFTER", [_pin(draft / f.name) for f in nano.NANO_DRAFTER])
    gguf = tmp_path / nano.NANO_TARGET.name
    monkeypatch.setattr(nano, "NANO_TARGET", _pin(gguf))
    refs = [_pin(tmp_path / f) for f in ("nemochonk-kl-set.jsonl", "nemochonk-kl-base.bin")]
    monkeypatch.setattr(nano.fixtures, "reference_pins", lambda: {f.name: (f.size, f.sha256) for f in refs})
    return root, gguf, draft


def test_offline_identity_cache_rechecks_changed_shard(assets: tuple[Path, Path, Path], tmp_path: Path):
    root, gguf, _ = assets
    cache = str(tmp_path / "cache.json")
    args = ["--reference", str(tmp_path), "--offline", "--model"]
    assert nano.main([*args, str(gguf)]) == 0
    assert nano.main([*args, str(root), "--write-identities", cache]) == 0
    shard = root / nano.NANO_INDEXED[0].name
    assert nano.main([*args, str(shard), "--identities", cache]) == 0
    shard.write_bytes(b"X" * shard.stat().st_size)
    with pytest.raises(SystemExit, match="1"):
        nano.main([*args, str(root), "--identities", cache])


def test_wrong_gguf_or_reference(assets: tuple[Path, Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    root, gguf, _ = assets
    args = ["--offline", "--reference", str(tmp_path), "--model"]
    for target, case in [(gguf, "slots"), (tmp_path / "mixed-Q2_K.gguf", "kl")]:
        with pytest.raises(SystemExit, match="1"):
            nano.main([*args, str(target), "--case", case])
        assert "MXFP4" in capsys.readouterr().err
    (tmp_path / "nemochonk-kl-base.bin").write_bytes(b"another model")
    with pytest.raises(SystemExit, match="1"):
        nano.main([*args, str(root)])
    assert "wrong size" in capsys.readouterr().err


def test_state_prerequisites(assets: tuple[Path, Path, Path], capsys: pytest.CaptureFixture[str]):
    root, _, draft = assets
    args = ["--offline", "--model", str(root), "--case"]
    assert nano.main([*args, "mtp"]) == 0
    assert nano.main([*args, "share"]) == 0
    dflash = [*args, "dflash", "--dflash", str(draft)]
    assert nano.main(dflash) == 0
    with pytest.raises(SystemExit, match="1"):
        nano.main([*args, "dflash"])
    assert "--dflash" in capsys.readouterr().err
    (draft / "config.json").unlink()
    with pytest.raises(SystemExit, match="1"):
        nano.main(dflash)
    assert "missing file" in capsys.readouterr().err
    (root / "tekken.json").unlink()
    with pytest.raises(SystemExit, match="1"):
        nano.main([*args, "slots"])
    assert "missing file" in capsys.readouterr().err


def test_share_uses_the_whole_pool_and_reported_devices(
    assets: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
):
    root, _, _ = assets
    capacities = (24 << 30, 32 << 30)
    cards = [SimpleNamespace(memory=n, vm_block_bytes=2 << 20) for n in capacities]
    system = SimpleNamespace(memory_limit=None, memlock=None, huge_pages_free=4 << 30, huge_page_size=1 << 30)
    monkeypatch.setattr(nano.native, "cards", Mock(return_value=cards))
    monkeypatch.setattr(nano.host, "read", Mock(return_value=system))
    cfg = SimpleNamespace(max_cards=2, draft_dir=str(root), routing_profile=b"placement", arena_huge_pieces=3)
    plan = Mock(return_value=(cfg, None))
    run = Mock()
    monkeypatch.setattr(nano.setup, "open_config", plan)
    monkeypatch.setattr(nano.subprocess, "run", run)
    monkeypatch.setenv("NANO_TEST_STREAM", "1")
    assert nano.main(["--model", str(root), "--case", "share", "--cards", "2"]) == 0
    model, options = plan.call_args.args
    assert model == root
    assert isinstance(options, PlanOptions)
    assert options.card_vram == capacities
    assert options.usable_vram == min(capacities)
    assert (options.context, options.slots, options.kv_resident) == (8192, 2, 0)
    assert options.arena_memlock == 0
    assert plan.call_args.kwargs == {"deterministic": False, "draft": root}
    run.assert_called_once()
    assert run.call_args.args[0][-2:] == ["2", "share"]
    env = run.call_args.kwargs["env"]
    assert env["NANO_TEST_ARENA_PIECES"] == "3"
    assert "NANO_TEST_STREAM" not in env


def test_history_uses_verified_tokens_and_reserves_the_full_prompt(
    assets: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    root, _, _ = assets
    inputs = tmp_path / "nemochonk-kl-set.jsonl"
    inputs.write_text("".join(json.dumps({"tokens": list(range(i, i + 1000))}) + "\n" for i in (0, 1000, 2000)))
    pin = (inputs.stat().st_size, hashlib.sha256(inputs.read_bytes()).hexdigest())
    monkeypatch.setattr(nano.fixtures, "reference_pins", lambda: {inputs.name: pin})
    args = ["--case", "history", "--model", str(root), "--reference", str(tmp_path)]
    device = SimpleNamespace(memory=24 << 30, vm_block_bytes=2 << 20)
    system = SimpleNamespace(memory_limit=None, memlock=1 << 30, huge_pages_free=0, huge_page_size=None)
    monkeypatch.setattr(nano.native, "cards", Mock(return_value=[device]))
    monkeypatch.setattr(nano.host, "read", Mock(return_value=system))
    cfg = SimpleNamespace(max_cards=1, draft_dir=str(root), routing_profile=b"placement", arena_huge_pieces=0)
    plan = Mock(return_value=(cfg, None))
    monkeypatch.setattr(nano.setup, "open_config", plan)

    def verify(cmd: list[Path | str], **_: object):
        assert cmd[-3] == "1"
        assert cmd[-1] == "history"
        assert Path(cmd[-2]).read_bytes() == struct.pack("=2056i", *range(2056))

    run = Mock(side_effect=verify)
    monkeypatch.setattr(nano.subprocess, "run", run)
    assert nano.main(args) == 0
    run.assert_called_once()
    options = plan.call_args.args[1]
    assert (options.prompt_chunk, options.slots, options.draft) == (2112, 2, True)
    assert options.arena_memlock == system.memlock
    assert plan.call_args.kwargs == {"deterministic": True, "draft": root}
    inputs.write_text("changed")
    with pytest.raises(SystemExit, match="1"):
        nano.main([*args, "--offline"])


@pytest.mark.parametrize(
    "flags",
    [["--case", "slots", "--dump", "file"], ["--streamed"], ["--case", "share", "--streamed"], ["--prefix", "999"]],
)
def test_wrong_case_flags(flags: list[str]):
    with pytest.raises(SystemExit, match="2"):
        nano.main(["--model", "unused", *flags])
