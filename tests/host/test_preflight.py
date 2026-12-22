"""Admission uses the paths selected for CTest and for the two servers."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import gguf
import numpy as np
import pytest

from tools import check, fixtures, verify_judge


def _model(path: Path, width: int, *, embedded: bool = False, tensor: str = "output.weight") -> None:
    writer = gguf.GGUFWriter(path, "qwen4exp")
    writer.add_embedding_length(width)
    writer.add_block_count(2)
    writer.add_tokenizer_model("gpt2")
    writer.add_tensor(tensor, np.zeros((4, 4), dtype=np.float32))
    if embedded:
        writer.add_nextn_predict_layers(1)
        writer.add_tensor("blk.1.nextn.eh_proj.weight", np.zeros((4, 8), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@pytest.fixture
def assets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    for key in ("FLASH_MODEL", "QWEN4_MTP_DIR", "QWEN4_DFLASH_DIR", "QWEN4_35B_GGUF"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("CHECK_MODEL", "flash.gguf")
    monkeypatch.setattr(check, "_quantization", _default_quantization)
    monkeypatch.setenv("FLASH_REF_DIR", str(tmp_path))
    monkeypatch.setenv("FLASH_MODEL_DIR", str(tmp_path / "models"))
    (tmp_path / "models").mkdir()
    for key in ("FLASH_DFLASH_DIR", "FLASH_MTP_DIR"):
        monkeypatch.delenv(key, raising=False)
    df = tmp_path / "models/dflash"
    df.mkdir()
    (df / "config.json").write_text("{}")
    (df / "model.safetensors").write_bytes(b"weights")
    mtp = tmp_path / "models/mtp"
    mtp.mkdir()
    (mtp / "mtp.weight").write_bytes(b"\x80\x3f")

    # Independent tiny checkpoints stand in for the two public download records.
    def pin(value: bytes) -> dict[str, object]:
        return {"size": len(value), "sha256": hashlib.sha256(value).hexdigest()}

    heads: dict[str, dict[str, object]] = {}
    files: dict[str, dict[str, object]] = {}
    for family, prefix, tensor_name, value, shape in (
        ("flash-next", "", "mtp.weight", b"\x80\x3f", [1]),
        ("qwen4", "qwen4/", "mtp.fc_embedding.weight", b"\x00\x00", [1, 1]),
    ):
        files[prefix + "dflash/config.json"] = pin(b"{}")
        files[prefix + "dflash/model.safetensors"] = pin(b"weights")
        tensor = {"dtype": "BF16", "shape": shape, "bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}
        manifest = tmp_path / f"{family}.json"
        manifest.write_text(json.dumps({tensor_name: tensor}))
        heads[family] = {"manifest": str(manifest), **pin(manifest.read_bytes())}
    (tmp_path / "models/mtp/mtp-manifest.json").write_bytes((tmp_path / "flash-next.json").read_bytes())
    monkeypatch.setattr(fixtures, "downloads", lambda: {"files": files, "mtp": heads})
    (tmp_path / "models/mmproj-Qwen3.8-Flash-Next-BF16.gguf").write_bytes(b"projector")
    monkeypatch.setattr(check, "FLASH_CPU_PROJECTOR", (9, hashlib.sha256(b"projector").hexdigest()))
    _model(tmp_path / "flash.gguf", 2560)
    _model(tmp_path / "qwen.gguf", 2048)
    _model(tmp_path / "embedded.gguf", 2560, embedded=True)
    _model(tmp_path / "second.gguf", 2560, tensor="token_embd.weight")
    files["flash.gguf"] = pin((tmp_path / "flash.gguf").read_bytes())
    files["qwen4/qwen.gguf"] = pin((tmp_path / "qwen.gguf").read_bytes())
    files["embedded.gguf"] = pin((tmp_path / "embedded.gguf").read_bytes())
    files["Model-00001-of-00002.gguf"] = files["flash.gguf"]
    files["Model-00002-of-00002.gguf"] = pin((tmp_path / "second.gguf").read_bytes())
    (tmp_path / "reference").mkdir()
    for name in ("messages.jsonl", "prompts.jsonl", "kl-set.jsonl", "qwen4-kl-base-bf16.bin", "kl-base-bf16.bin"):
        root = tmp_path if name == "kl-base-bf16.bin" else tmp_path / "reference"
        data = b'{"id":"example"}'
        (root / name).write_bytes(data)
        monkeypatch.setitem(check.PINS, name, (len(data), hashlib.sha256(data).hexdigest()))
    (tmp_path / "check").mkdir()
    for scenario, data in (("long", b'{"text":"a"}'), ("long-two", b'[{"text":"b"},{"text":"c"}]')):
        name = check.LONG_FILES[scenario][0]
        (tmp_path / name).write_bytes(data)
        monkeypatch.setitem(check.LONG_FILES, scenario, (name, len(data), hashlib.sha256(data).hexdigest()))
    (tmp_path / "vision").mkdir()
    # Hand-computed row for the one-dimensional identity projection of 3.
    data = b"\x03"
    (tmp_path / "vision/img8.emb").write_bytes(data)
    monkeypatch.setattr(check, "FLASH_VISION", {"img8.emb": (1, hashlib.sha256(data).hexdigest())})
    return tmp_path


def _default_quantization(profile: str, model: Path) -> str:
    del model
    return "IQ3_S" if profile == "flash-next" else "UD-Q4_K_XL"


def _q6_quantization(profile: str, model: Path) -> str:
    del profile, model
    return "UD-Q6_K_XL"


def _run(monkeypatch: pytest.MonkeyPatch, *args: str) -> int:
    monkeypatch.setattr(sys, "argv", ["check.py", "--a", ".", "--out", "out", "--mem-floor", "0", *args])
    with pytest.raises(SystemExit) as stop:
        check.main()
    assert isinstance(stop.value.code, int)
    return stop.value.code


def test_preflight_only(assets: Path, monkeypatch: pytest.MonkeyPatch):
    assert _run(monkeypatch, "--preflight-only") == 0


@pytest.mark.parametrize("selection", ["ctest", "served"])
def test_changed_gguf(
    assets: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], selection: str
):
    path = assets / "flash.gguf"
    args = ("--preflight-only", "--no-served")
    if selection == "served":
        path = assets / "embedded.gguf"
        args = ("--preflight-only", "--model", path.name, "--engine-arg=--no-draft")
    assert _run(monkeypatch, *args) == 0
    data = path.read_bytes()
    path.write_bytes(data.replace(b"gpt2", b"gpt3"))
    assert _run(monkeypatch, *args) == 1
    assert f"{path}: wrong sha256" in capsys.readouterr().out


def test_unpinned_model(assets: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    shutil.copyfile(assets / "flash.gguf", assets / "unknown.gguf")
    assert _run(monkeypatch, "--preflight-only", "--model", "unknown.gguf") == 1
    assert "--model: unpinned model shard" in capsys.readouterr().out


@pytest.mark.parametrize("explicit", [True, False])
def test_served_projector(
    assets: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], explicit: bool
):
    path = assets / ("other.gguf" if explicit else "mmproj-other.gguf")
    args = ["--preflight-only"]
    if explicit:
        args.append(f"--engine-arg=--vision={path.name}")
    path.write_bytes(b"projector")
    assert _run(monkeypatch, *args) == 0
    path.write_bytes(b"corrupted")
    assert _run(monkeypatch, *args) == 1
    assert f"{path}: wrong sha256" in capsys.readouterr().out
    assert _run(monkeypatch, *args, "--engine-arg=--no-vision") == 0


@pytest.mark.parametrize(
    "name", ["dflash/model.safetensors", "dflash/config.json", "mtp/mtp.weight", "mtp/mtp-manifest.json"]
)
def test_changed_drafter(assets: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], name: str):
    path = assets / "models" / name
    cache = assets / "identities.json"
    digests = fixtures.Digests()
    digests.digest(path, path.stat())
    cache.write_text(json.dumps(digests.entries))
    args = ("--preflight-only", "--no-served", "--identities", str(cache))
    assert _run(monkeypatch, *args) == 0
    original = path.read_bytes()
    path.write_bytes(
        original.replace(b'"bytes": 2', b'"bytes": 4') if name.endswith("manifest.json") else b"x" * len(original)
    )
    assert _run(monkeypatch, *args) == 1
    assert f"{path}: wrong sha256" in capsys.readouterr().out


def test_changed_served_drafter(assets: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    shutil.copytree(assets / "models/dflash", assets / "served")
    args = ("--preflight-only", "--engine-arg=--draft-dir=served")
    assert _run(monkeypatch, *args) == 0
    shutil.copytree(assets / "models/dflash", assets / "base/served")
    (assets / "base/served/model.safetensors").write_bytes(b"changed")
    assert _run(monkeypatch, *args, "--a", "base") == 1
    assert "base/served/model.safetensors: wrong sha256" in capsys.readouterr().out
    (assets / "served/model.safetensors").write_bytes(b"changed")
    assert _run(monkeypatch, *args) == 1
    assert "served/model.safetensors: wrong sha256" in capsys.readouterr().out


def test_different_drafters_require_long_pairs_on_matching_builds(assets: Path, monkeypatch: pytest.MonkeyPatch):
    a, b = assets / "a", assets / "b"
    for tree, kind in ((a, "mtp"), (b, "dflash")):
        shutil.copytree(assets / "reference", tree / "reference")
        shutil.copytree(assets / "models" / kind, tree / "served")
        (tree / ".gitignore").write_text("build/\nserved/\nout/\n")
        (tree / "build/core").mkdir(parents=True)
        (tree / "build/core/libengine.so").write_bytes(b"same")
        (tree / "build/CMakeCache.txt").write_text("CMAKE_BUILD_TYPE:STRING=Release\n")
        for cmd in (
            ["init", "-q"],
            ["add", "."],
            ["-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "-qm", "test"],
        ):
            subprocess.run(["git", *cmd], cwd=tree, check=True)
    monkeypatch.chdir(b)
    monkeypatch.setenv("CHECK_MODEL", str(assets / "flash.gguf"))
    with patch.object(check.Check, "main", autospec=True, return_value=0) as start:
        assert _run(monkeypatch, "--a", str(a), "--engine-arg=--draft-dir=served") == 0
    runner: check.Check = start.call_args.args[0]
    runner.preflight()
    assert verify_judge.impact(a, b) == (verify_judge.IDENTICAL, [])
    assert runner.impact == verify_judge.DRAFT
    assert runner.paired == ("long", "long-two")


@pytest.mark.parametrize(
    ("flags", "requested", "configured", "relative", "states", "enabled", "actual"),
    [
        ((), "auto", "dflash", "dflash", (), None, None),
        (("--no-draft",), "off", "off", None, (), None, None),
        (("--draft-dir=models/mtp",), "models/mtp", "mtp", "models/mtp", (1,), True, None),
        (("--draft-dir=models/dflash",), "models/dflash", "dflash", "models/dflash", (0,), False, "off"),
        ((), "auto", "dflash", "dflash", (0, 1), None, None),
    ],
)
def test_verified_selection_is_not_a_runtime_observation(
    assets: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    flags: tuple[str, ...],
    requested: str,
    configured: str,
    relative: str | None,
    states: tuple[int, ...],
    enabled: bool | None,
    actual: str | None,
):
    shutil.copytree(assets / "models/dflash", assets / "dflash")
    with patch.object(check.Check, "main", autospec=True, return_value=0) as start:
        assert _run(monkeypatch, "--pause", "0", *(f"--engine-arg={f}" for f in flags)) == 0
    runner: check.Check = start.call_args.args[0]
    runner.preflight()

    def launch(*args: object, **kwargs: Any):
        for flag in states:
            kwargs["stdout"].write(
                (
                    "2026-01-01 00:00:00,012 engine.native core open: 2 card(s), 32 experts per layer, "
                    f"prompt chunk 256, drafting {flag}, images up to 0 tokens, swaps 1, 1.0 s\n"
                ).encode()
            )
        proc = MagicMock()
        proc.poll.return_value = None
        return proc

    with (
        patch.object(subprocess, "Popen", side_effect=launch),
        patch.object(check, "client_ready", return_value=True),
        patch.object(check, "stop_tree"),
        patch.object(check.Client, "get", return_value=(200, {"engine": {"cards": "2"}})),
        patch.object(check.Client, "send"),
        patch.object(runner, "summary"),
    ):
        runner.served("B", "deployed", ())
    first, last = [json.loads(line)["payload"] for line in (runner.out / "events.jsonl").read_text().splitlines()]
    assert first["requested_drafter"] == requested
    assert first["configured_drafter"] == configured
    assert first["configured_draft_path"] == (str(assets / relative) if relative else None)
    assert first["configuration_source"] == "served preflight"
    assert last["actual_drafter"] == actual
    assert last["drafting_enabled"] is enabled
    assert last["drafting_source"] == ("engine.native core open" if enabled is not None else None)


def test_snapshot_shard_paths(assets: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    snapshot = assets / "snapshot"
    snapshot.mkdir()
    first = snapshot / "Model-00001-of-00002.gguf"
    second = snapshot / "Model-00002-of-00002.gguf"
    (assets / "flash.gguf").rename(assets / "abc123")
    first.symlink_to("../abc123")
    monkeypatch.setenv("FLASH_MODEL", str(first.relative_to(assets)))
    assert _run(monkeypatch, "--preflight-only") == 1
    assert str(second) in capsys.readouterr().out

    shutil.copyfile(assets / "second.gguf", assets / "def456")
    second.symlink_to("../def456")
    with patch.object(check.Check, "main", autospec=True, return_value=0) as start:
        assert _run(monkeypatch, "--model", str(first.relative_to(assets))) == 0
    runner: check.Check = start.call_args.args[0]
    runner.preflight()
    assert runner.test_env["ENGINE_ENCODER_REF_DIR"] == str(assets / "vision")
    assert runner.encoder_cases == ["img8"]
    ok = subprocess.CompletedProcess[str]([], 0, stdout="", stderr="")
    with (
        patch.object(
            check.check_ctest, "run", return_value={"returncode": 0, "summary": "ok", "verdict": "pass"}
        ) as ctest,
        patch.object(check.check_ctest, "kl_cards", return_value=2),
        patch.object(subprocess, "run", return_value=ok) as launch,
    ):
        runner.ctest("gpu", ["-L", "gpu"])
        runner.kl_ab()
    a, b, _ = launch.call_args_list
    for call in (ctest.call_args, a, b):
        assert call.kwargs["env"]["FLASH_MODEL"] == str(first)
    with (
        patch.object(subprocess, "Popen", side_effect=FileNotFoundError("no server")) as server,
        pytest.raises(FileNotFoundError, match="no server"),
    ):
        runner.served("B", "deployed", ())
    cmd = server.call_args.args[0]
    assert cmd[cmd.index("--model") + 1] == str(first)
    data = second.read_bytes()
    second.write_bytes(data[:-1] + b"X")
    assert _run(monkeypatch, "--preflight-only", "--no-served") == 1
    assert f"{assets}/def456: wrong sha256" in capsys.readouterr().out


def test_isolated_entry_point(assets: Path):
    script = Path(__file__).resolve().parents[2] / "tools/check.py"
    cmd = [sys.executable, "-I", "-S", str(script)]
    help_text = subprocess.run([*cmd, "--help"], capture_output=True, text=True, check=True)
    assert "--preflight-only" in help_text.stdout


def test_symlinked_vision(assets: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    vision = assets / "vision"
    vision.rename(assets / "rows")
    vision.symlink_to("rows")
    assert _run(monkeypatch, "--preflight-only") == 0
    (vision / "copy.emb").write_bytes(b"\x03")
    assert _run(monkeypatch, "--preflight-only") == 1
    assert "unlisted encoder reference" in capsys.readouterr().out


@pytest.mark.parametrize("profile", ["flash-next", "qwen4"])
def test_ctest_projector_snapshot(
    assets: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], profile: str
):
    target = assets / "blob"
    args = ["--preflight-only", "--test-profile", profile]
    if profile == "flash-next":
        args.append("--no-served")
        projector = assets / "models/mmproj-Qwen3.8-Flash-Next-BF16.gguf"
        projector.rename(target)
    else:
        # Exercise the encoder edge independently of server projector discovery.
        args.extend(["--model", "models/qwen.gguf", "--engine-arg=--no-vision", "--engine-arg=--no-draft"])
        shutil.copyfile(assets / "qwen.gguf", assets / "models/qwen.gguf")
        monkeypatch.setenv("QWEN4_DFLASH_DIR", "models/dflash")
        monkeypatch.setenv("QWEN4_MTP_DIR", "mtp")
        (assets / "mtp").mkdir()
        shutil.copyfile(assets / "qwen4.json", assets / "mtp/mtp-manifest.json")
        (assets / "mtp/mtp.fc_embedding.weight").write_bytes(b"\x00\x00")
        shutil.copytree(assets / "vision", assets / "reference/qwen4/vision")
        monkeypatch.setattr(check, "QWEN4_VISION", check.FLASH_VISION)
        monkeypatch.setattr(check, "QWEN4_CPU_PROJECTOR", (9, hashlib.sha256(b"qwen4proj").hexdigest()))
        projector = assets / "models/mmproj-BF16.gguf"
        target.write_bytes(b"qwen4proj")
    projector.symlink_to("../blob")
    assert _run(monkeypatch, *args) == 0
    target.write_bytes(b"corrupted")
    assert _run(monkeypatch, *args) == 1
    assert f"{target}: wrong sha256" in capsys.readouterr().out


def test_flash_projector(assets: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    projector = assets / "models/mmproj-Qwen3.8-Flash-Next-BF16.gguf"
    projector.rename(assets / projector.name)
    assert _run(monkeypatch, "--preflight-only") == 1
    assert f"encoder projector: missing or not a regular file: {projector}" in capsys.readouterr().out
    # pack_test also reads the projector when served runs are omitted.
    assert _run(monkeypatch, "--preflight-only", "--no-served") == 1
    projector.write_bytes(b"candidate")
    assert _run(monkeypatch, "--preflight-only") == 1
    assert f"{projector}: wrong sha256" in capsys.readouterr().out


def test_changed_kl_override(assets: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    base = assets / "kl-base-bf16.bin"
    base.write_bytes(b"x" * base.stat().st_size)
    assert _run(monkeypatch, "--preflight-only", "--no-served") == 1
    assert f"{base}: wrong sha256" in capsys.readouterr().out


def test_long_size(assets: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    path = assets / "check/prompts-2x240k.json"
    path.write_bytes(b"[]")
    assert _run(monkeypatch, "--preflight-only") == 1
    assert f"{path}: wrong size" in capsys.readouterr().out


def test_abbreviated_draft(assets: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    args = ("--preflight-only", "--engine-arg=--draft=bad")
    assert _run(monkeypatch, *args) == 1
    assert f"--draft-dir: missing or not a directory: {assets}/bad" in capsys.readouterr().out
    assert _run(monkeypatch, *args, "--engine-arg=--no-draft") == 0


def test_automatic_draft(assets: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    (assets / "mtp").mkdir()
    (assets / "mtp/mtp-manifest.json").write_text("{}")
    assert _run(monkeypatch, "--preflight-only") == 1
    assert "mtp-manifest.json: expected a nonempty map" in capsys.readouterr().out
    args = ("--preflight-only", "--model", "embedded.gguf")
    assert _run(monkeypatch, *args) == 1
    assert "missing embedded MTP tensor" in capsys.readouterr().out
    (assets / "dflash").mkdir()
    (assets / "dflash/dflash-manifest.json").write_text("{}")
    assert _run(monkeypatch, *args) == 1
    assert "dflash" in capsys.readouterr().out
    (assets / "dflash/config.json").write_text("{}")
    (assets / "dflash/model.safetensors").write_bytes(b"weights")
    assert _run(monkeypatch, *args) == 0


def test_wrong_model_family(assets: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    assert _run(monkeypatch, "--preflight-only", "--model", "qwen.gguf") == 1
    assert "--model: expected flash-next" in capsys.readouterr().out
    args = ("--preflight-only", "--test-profile", "qwen4", "--model")
    assert _run(monkeypatch, *args, "flash.gguf") == 1
    assert "QWEN4_35B_GGUF: expected qwen4" in capsys.readouterr().out
    shutil.copyfile(assets / "qwen.gguf", assets / "copy.gguf")
    monkeypatch.setenv("FLASH_MODEL", "copy.gguf")
    assert _run(monkeypatch, *args, "qwen.gguf") == 1
    assert "FLASH_MODEL (CHECK_MODEL): expected flash-next" in capsys.readouterr().out


def test_missing_vision(assets: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    (assets / "vision/img8.emb").rename(assets / "aside")
    assert _run(monkeypatch, "--preflight-only") == 1
    assert "vision/img8.emb: missing file" in capsys.readouterr().out
    (assets / "vision").rename(assets / "unused")
    assert _run(monkeypatch, "--preflight-only") == 1
    assert f"missing encoder reference directory: {assets}/vision" in capsys.readouterr().out


@pytest.mark.parametrize("missing", [True, False])
def test_long_failure_precedes_ctest(
    assets: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], missing: bool
):
    path = assets / "check/long-255k.json"
    if missing:
        path.rename(assets / "aside")
    else:
        path.write_bytes(b'{"text":"z"}')
    with patch.object(check.Check, "step2") as step:
        assert _run(monkeypatch) == 1
        step.assert_not_called()
    output = capsys.readouterr().out
    assert str(path) in output
    assert ("missing file" if missing else "wrong sha256") in output
    skip = ("--preflight-only", "--skip", "long=excluded")
    assert _run(monkeypatch, *skip) == 0
    assert _run(monkeypatch, *skip, "--claim", "prompt") == 1


def test_extra_embedding(assets: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    (assets / "vision/img64.emb").write_bytes(b"candidate")
    assert _run(monkeypatch, "--preflight-only") == 1
    assert f"unlisted encoder reference: {assets}/vision/img64.emb" in capsys.readouterr().out
    assert _run(monkeypatch, "--preflight-only", "--no-served", "--engine-arg=--draft-dir=missing") == 0


def test_qwen4_drafters(assets: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    monkeypatch.setenv("QWEN4_35B_GGUF", "qwen.gguf")
    monkeypatch.setenv("QWEN4_DFLASH_DIR", "df")
    monkeypatch.setenv("QWEN4_MTP_DIR", "mtp")
    (assets / "df").mkdir()
    (assets / "df/config.json").write_text("{}")
    (assets / "df/model.safetensors").write_bytes(b"weights")
    (assets / "mtp").mkdir()
    (assets / "reference/qwen4").mkdir()
    vision = Path(__file__).resolve().parents[2] / "reference/qwen4/vision"
    shutil.copytree(vision, assets / "reference/qwen4/vision")
    args = ("--preflight-only", "--test-profile", "qwen4")
    assert _run(monkeypatch, *args) == 1
    assert f"{assets}/mtp/mtp-manifest.json" in capsys.readouterr().out
    (assets / "mtp/mtp-manifest.json").write_bytes((assets / "qwen4.json").read_bytes())
    (assets / "mtp/mtp.fc_embedding.weight").write_bytes(b"\x00\x00")
    bad = "--engine-arg=--draft-dir=missing"
    assert _run(monkeypatch, *args, bad) == 1
    assert f"--draft-dir: missing or not a directory: {assets}/missing" in capsys.readouterr().out
    (assets / "models/mmproj-BF16.gguf").write_bytes(b"wrong directory")
    assert _run(monkeypatch, *args) == 1
    assert f"encoder projector: missing or not a regular file: {assets}/mmproj-BF16.gguf" in capsys.readouterr().out
    (assets / "mmproj-BF16.gguf").write_bytes(b"projector")
    assert _run(monkeypatch, *args) == 1
    assert "mmproj-BF16.gguf: wrong size" in capsys.readouterr().out
    monkeypatch.setattr(check, "QWEN4_CPU_PROJECTOR", (9, hashlib.sha256(b"projector").hexdigest()))
    assert _run(monkeypatch, *args, "--engine-arg=--draft-dir=df") == 0
    model = assets / "qwen.gguf"
    data = model.read_bytes()
    model.write_bytes(data[:-1] + b"X")
    assert _run(monkeypatch, *args, "--no-served") == 1
    assert f"{model}: wrong sha256" in capsys.readouterr().out
    model.write_bytes(data)
    (assets / "df/model.safetensors").write_bytes(b"changed")
    assert _run(monkeypatch, *args, "--no-served") == 1
    assert "df/model.safetensors: wrong sha256" in capsys.readouterr().out
    (assets / "df/model.safetensors").write_bytes(b"weights")
    (assets / "reference/qwen4/vision/vid64.emb").write_bytes(b"candidate")
    assert _run(monkeypatch, *args) == 1
    assert "reference/qwen4/vision/vid64.emb" in capsys.readouterr().out
    assert _run(monkeypatch, *args, "--no-served") == 0
    monkeypatch.setenv("FLASH_MODEL", "qwen.gguf")
    assert _run(monkeypatch, *args) == 1
    assert "FLASH_MODEL (CHECK_MODEL): expected flash-next" in capsys.readouterr().out
    monkeypatch.delenv("FLASH_MODEL")
    monkeypatch.setattr(check, "_quantization", _q6_quantization)
    assert _run(monkeypatch, *args, "--engine-arg=--draft-dir=df") == 1
    assert "api_test.c has no greedy reference for UD-Q6_K_XL" in capsys.readouterr().out


def test_check_blockers_apply_declared_case_gaps():
    assert check.check_blockers("flash-next", "IQ3_S") == []
    assert check.check_blockers("qwen4", "UD-Q4_K_XL") == []
    assert check.check_blockers("qwen4", "UD-Q6_K_XL") == [
        "qwen4_api_test: api_test.c has no greedy reference for UD-Q6_K_XL"
    ]
    assert check.check_blockers("qwen4", "UD-Q6_K_XL", no_served=True) == []


def test_encoder_bundle(assets: Path, monkeypatch: pytest.MonkeyPatch):
    selected = assets / "bundle"
    (assets / "vision").rename(selected)
    (selected / "img64.emb").write_bytes(b"\x05")

    def entry(name: str) -> dict[str, object]:
        data = (assets / name).read_bytes()
        return {"path": name, "size": len(data), "dimensions": [len(data)], "sha256": hashlib.sha256(data).hexdigest()}

    (assets / "pixels").write_bytes(b"\x03\x05")
    case = {
        "id": "identity",
        "model_family": "flash-next",
        "quantization": "u8",
        "model_shards": [entry("flash.gguf")],
        "source_model": None,
        "projector": [entry("models/mmproj-Qwen3.8-Flash-Next-BF16.gguf")],
        "tokenizer": [],
        "template": [],
        "drafter": [],
        "inputs": [entry("pixels")],
        "input_provenance": "handwritten",
        "licence": None,
        "preprocessing": "none",
        "reference_implementation": "hand arithmetic",
        "reference_revision": None,
        "build_flags": None,
        "seed": None,
        "positions": [0, 1],
        "expected_files": [entry("bundle/img64.emb")],
        "tolerance_source": "exact integer arithmetic",
    }
    (assets / "manifest.json").write_text(json.dumps({"schema_version": 1, "cases": [case]}))
    with patch.object(check.Check, "main", autospec=True, return_value=0) as start:
        assert _run(monkeypatch, "--fixture-manifest", "manifest.json") == 0
    runner: check.Check = start.call_args.args[0]
    runner.preflight()
    assert runner.test_env["ENGINE_ENCODER_REF_DIR"] == str(selected)
    assert runner.encoder_cases == ["img64", "img8"]
