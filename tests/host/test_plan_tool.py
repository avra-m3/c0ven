"""tools/plan.py: the plan printed, for the architecture of the model file or the committed table's."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from engine.models import ModelSetup
from tests.helpers import write_gguf
from tools.plan import main


def test_without_a_model_the_committed_table_is_planned(capsys: pytest.CaptureFixture[str]):
    assert main(["--slots", "1", "--context", "32768"]) == 0
    assert "experts cached" in capsys.readouterr().out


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
    setup.open_config.return_value = None, Mock(rows=lambda: [("total", "1")])
    with patch("tools.plan.model_module", return_value=setup), patch("tools.plan.architecture", return_value="test"):
        base = ["--model", str(model)]
        assert main(base) == 0
        setup.draft_dir.assert_called_once_with(model, None, cards=2)
        setup.vision_file.assert_called_once_with(model)
        assert setup.open_config.call_args.args[1].vision
        assert setup.open_config.call_args.kwargs["draft"] == tmp_path / "mtp.gguf"

        setup.reset_mock()
        explicit = [*base, "--vision", "encoder", "--draft-dir", "custom"]
        assert main(explicit) == 0
        assert setup.open_config.call_args.args[1].vision
        assert setup.open_config.call_args.kwargs["draft"] == Path("custom")
        assert main([*explicit, "--no-vision", "--no-draft"]) == 0
        assert not setup.open_config.call_args.args[1].vision
        assert setup.open_config.call_args.kwargs["draft"] is None
        setup.draft_dir.assert_not_called()
        setup.vision_file.assert_not_called()
