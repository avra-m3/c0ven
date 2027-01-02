"""tools/plan.py: the plan printed, for the architecture of the model file or the committed table's."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from engine.memory_plan import GIB
from engine.models import ModelSetup
from engine.models.nemochonk import setup as nano
from engine.models.nemochonk.tensors import _NANO, TensorTable  # pyright: ignore[reportPrivateUsage]
from tests.helpers import write_gguf
from tools.plan import main


def test_without_a_model_the_committed_table_is_planned(capsys: pytest.CaptureFixture[str]):
    assert main(["--slots", "1", "--context", "32768"]) == 0
    assert "experts cached" in capsys.readouterr().out


def test_planner_shows_cold_experts_for_an_ordinary_ram_cap(capsys: pytest.CaptureFixture[str]):
    assert main(["--context", "65536", "--ram-max", "12", "--kv-resident", "32k"]) == 0
    report = capsys.readouterr().out
    assert "SSD tier, experts a layer" in report
    assert "SSD staging ring" in report


@pytest.mark.parametrize("amount", ["0", "-1", "nan", "inf", str(1 << 34)])
def test_ram_max_must_fit_bytes(amount: str):
    with pytest.raises(SystemExit):
        main(["--ram-max", amount])


def test_the_architecture_is_the_model_files(tmp_path: Path):
    write_gguf(tmp_path / "m-00001-of-00002.gguf", "testarch")
    with pytest.raises(SystemExit, match="'testarch' is not supported"):
        main(["--model", str(tmp_path / "m-00002-of-00002.gguf")])


def test_arch_names_the_architecture_without_a_model():
    with pytest.raises(SystemExit, match="'testarch' is not supported"):
        main(["--arch", "testarch"])


@pytest.mark.parametrize(
    ("flag", "value", "error"),
    [
        ("--context", "4097", "multiple of 4"),
        ("--slots", "9", "at most 8 slots"),
        ("--context", "4", "at least 64"),
    ],
)
def test_qwen4_plan_rejects_unservable_options(flag: str, value: str, error: str, capsys: pytest.CaptureFixture[str]):
    assert main(["--arch", "qwen4", "--context", "4096", flag, value]) == 1
    assert error in capsys.readouterr().out


def test_serve_image_can_plan_qwen4_without_a_model(tmp_path: Path):
    root = Path(__file__).resolve().parents[2]
    serve = (root / "Dockerfile").read_text().split(" AS serve\n", 1)[1]
    model_dir = tmp_path / "docs/model"
    model_dir.mkdir(parents=True)
    for line in serve.replace("\\\n", " ").splitlines():
        words = line.split()
        if words[:1] == ["COPY"] and words[-1] == "docs/model/":
            for source in words[1:-1]:
                shutil.copy(root / source, model_dir)

    for source in ("engine", "tools"):
        shutil.copytree(root / source, tmp_path / source)
    shutil.copy(root / "protocol.py", tmp_path)
    result = subprocess.run(
        [sys.executable, "-m", "tools.plan", "--arch", "qwen4", "--context", "4096"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_arch_does_not_override_a_file(tmp_path: Path):
    path = tmp_path / "model.gguf"
    write_gguf(path, "qwen4exp")
    with pytest.raises(SystemExit, match="expected qwen4exp"):
        main(["--model", str(path), "--arch", "qwen4"])


def test_planner_uses_server_component_selection(tmp_path: Path) -> None:
    model = tmp_path / "text.gguf"
    setup = Mock(spec=ModelSetup)
    setup.draft_dir.return_value = tmp_path / "mtp.gguf"
    setup.vision_file.return_value = tmp_path / "mmproj.gguf"
    setup.draft_dir.return_value.touch()
    setup.vision_file.return_value.touch()
    setup.open_config.return_value = None, Mock(rows=lambda: [("total", "1")])
    with patch("tools.plan.model_module", return_value=setup), patch("tools.plan.architecture", return_value="test"):
        base = ["--model", str(model)]
        assert main(base) == 0
        setup.draft_dir.assert_called_once_with(model, None, cards=2)
        setup.vision_file.assert_called_once_with(model)
        assert setup.open_config.call_args.args[1].vision
        assert setup.open_config.call_args.kwargs["draft"] == tmp_path / "mtp.gguf"

        setup.reset_mock()
        encoder, custom = tmp_path / "encoder", tmp_path / "custom"
        encoder.mkdir()
        custom.mkdir()
        explicit = [*base, "--vision", str(encoder), "--draft-dir", str(custom)]
        assert main(explicit) == 0
        assert setup.open_config.call_args.args[1].vision
        assert setup.open_config.call_args.kwargs["draft"] == custom
        disabled = [*base, "--vision", "missing", "--draft-dir", "absent", "--no-vision", "--no-draft"]
        assert main(disabled) == 0
        assert not setup.open_config.call_args.args[1].vision
        assert setup.open_config.call_args.kwargs["draft"] is None
        setup.draft_dir.assert_not_called()
        setup.vision_file.assert_not_called()


@pytest.mark.parametrize("flag", ["--vision", "--draft-dir"])
def test_missing_component_is_a_file_error(flag: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    model, missing = tmp_path / "nano.gguf", tmp_path / "missing"
    write_gguf(model, "nemochonk")
    disable_other = "--no-draft" if flag == "--vision" else "--no-vision"
    assert main(["--model", str(model), flag, str(missing), disable_other]) == 1
    message = capsys.readouterr().out
    assert str(missing) in message
    assert "does not fit" not in message


def test_nano_projector_adds_host_working_memory(tmp_path: Path):
    model = tmp_path / "nano.gguf"
    write_gguf(model, "nemochonk")
    projector = tmp_path / "mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
    table = TensorTable((model,), (), {**_NANO, "max_position_embeddings": 1048576})
    args = ["--model", str(model), "--context", "4096", "--no-draft"]
    with (
        patch.object(nano, "read_table", return_value=table),
        patch("engine.models.nemochonk.memory._expert_sizes", return_value=(3_342_336, 3_342_336 + 4 * 4096)),
        patch.object(nano, "memory_plan", wraps=nano.memory_plan) as plan,
    ):
        assert main(args) == 0
        baseline = plan.call_args.args[1].host_working
        projector.touch()
        assert main(args) == 0
        assert plan.call_args.args[1].host_working == baseline + 4 * GIB
        assert main([*args, "--no-vision"]) == 0
        assert plan.call_args.args[1].host_working == baseline
