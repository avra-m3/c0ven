"""Nano preflight verifies the files used by the requested check before loading any device library."""

import hashlib
from pathlib import Path

import pytest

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


@pytest.mark.parametrize("flags", [["--case", "slots", "--dump", "file"], ["--streamed"], ["--prefix", "999"]])
def test_wrong_case_flags(flags: list[str]):
    with pytest.raises(SystemExit, match="2"):
        nano.main(["--model", "unused", *flags])
