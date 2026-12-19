"""Real checkout planners with synthetic model metadata, devices and Linux resource files."""

import io
import os
import runpy
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import gguf
import pytest

from engine.memory_plan import GIB, MIB
from tools import check, verify, verify_probe
from tools.verify_files import digest, encode, parse


def _arm(tree: Path, extra: int):
    shutil.copytree("engine", tree / "engine", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("docs", "protocol.py"):
        (tree / name).symlink_to(Path(name).absolute())
    (tree / ".venv").symlink_to(sys.prefix)
    # Supply the published tensor metadata in place of the multi-shard model payload.
    with (tree / "engine/models/qwen_family.py").open("a") as file:
        file.write("\nfrom engine.models.qwen4exp.tensors import from_tsv\nfile_table = lambda *_: from_tsv()\n")
    with (tree / "engine/models/qwen4exp/memory.py").open("a") as file:
        file.write(f"\nWORKING_BY_CARDS[1] += {extra}\n")
    (tree / "tools").mkdir()
    (tree / "tools/__init__.py").write_text("raise AssertionError('checkout runner imported')")


def _host(root: Path):
    (root / "proc/self").mkdir(parents=True)
    (root / "proc/meminfo").write_text(
        f"MemTotal: {512 * GIB}\nMemAvailable: {400 * GIB}\n"
        "HugePages_Free: 0\nHugePages_Rsvd: 0\nHugepagesize: 2048 kB\n"
    )
    (root / "proc/self/cgroup").write_text("0::/outer/job\n")
    mount = root / "sys/fs/cgroup"
    group = mount / "outer/job"
    group.mkdir(parents=True)
    (mount / "cgroup.controllers").write_text("memory")
    (group / "memory.max").write_text("max")
    (group.parent / "memory.max").write_text(str(360 * GIB))
    (group.parent / "memory.current").write_text(str(20 * GIB))


def _plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, saved: bool = False) -> verify.Plan:
    model = tmp_path / "test.gguf"
    writer = gguf.GGUFWriter(model, "qwen4exp")
    writer.add_embedding_length(2560)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    args = ["plan", "--a", str(tmp_path / "a"), "--b", str(tmp_path / "b"), "--runner", ".", "--devices", "1"]
    if saved:
        monkeypatch.delenv("ZE_AFFINITY_MASK", raising=False)
        description = tmp_path / "description.json"
        description.write_text('{"affinity_mask":"2,7","devices":[{"ordinal":0},{"ordinal":1}]}')
        args.extend(["--description", str(description)])
    else:
        monkeypatch.setenv("ZE_AFFINITY_MASK", "2,7")
    path = tmp_path / "run/plan.json"
    with patch("tools.verify._commit", return_value="a" * 40):
        verify.main([*args, "--model", str(model), "--out", str(path.parent)])
        return verify.load(path, digest(path.read_bytes()))


def _probe(mask: str, free: int | None) -> check.Rec:
    rows = [
        dict(
            pci=f"0000:0{i}:00.0",
            uuid=str(i) * 32,
            vendor=0x8086,
            ip="20.1.0",
            discrete=True,
            host_flag_polling=True,
            memory=48 * GIB,
            free=free,
        )
        for i in (7, 2)
        if str(i) in mask.split(",")
    ]
    return dict(mask=mask, driver="123", runtime="runtime", rows=rows)


@pytest.mark.parametrize("saved", [True, False])
def test_reserved_admission(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, saved: bool):
    plan = _plan(tmp_path, monkeypatch, saved=saved)
    _arm(tmp_path / "a", 0)
    _arm(tmp_path / "b", MIB)
    _host(tmp_path)
    probes: list[tuple[str, str]] = []
    original = subprocess.run

    def dispatch(args: list[str | Path], **kwargs: Any):
        tree: Path = kwargs["cwd"]
        env = kwargs["env"]
        assert args == [tree / ".venv/bin/python", "-I", "-B", Path("tools/verify_worker.py").resolve()]
        assert env["ENGINE_LIBRARY"] == str(tree / "build/core/libengine.so")
        mask = env["ZE_AFFINITY_MASK"]
        if "probe" not in parse(kwargs["input"]):
            assert mask == "2"
            return original(args, input=kwargs["input"], cwd=tree, env=env, capture_output=True, timeout=120)
        assert env["ZES_ENABLE_SYSMAN"] == "1"
        probes.append((tree.name, mask))
        data = _probe(mask, 48 * GIB - (MIB if tree.name == "b" else 0))
        return subprocess.CompletedProcess(args, 0, encode(data))

    with (
        patch("tools.verify._commit", return_value="a" * 40),
        patch("subprocess.run", dispatch),
        patch.object(verify_probe, "resources", partial(verify_probe.resources, root=tmp_path)),
    ):
        result = plan.admit_reserved(lambda: 8 * GIB)
    assert probes == [("a", "2,7"), ("a", "2"), ("a", "7"), ("a", "2"), ("b", "2")]
    assert os.environ.get("ZE_AFFINITY_MASK") == (None if saved else "2,7")
    assert result.target.mask == "2"
    assert result.target.cards[0].physical == "0000:02:00.0/" + "2" * 32
    assert result.resources.ordinary == 332 * GIB
    assert result.resources.limit == 400 * GIB
    assert result.resources.huge == 0
    assert result.resources.free == (48 * GIB - MIB,)
    assert result.a.options.card_vram == (48 * GIB,)
    assert result.b.working_per_card - result.a.working_per_card == MIB


@pytest.mark.parametrize(("free", "reason"), [(None, "unknown VRAM"), (0, "insufficient free GPU")])
def test_free_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, free: int | None, reason: str):
    plan = _plan(tmp_path, monkeypatch)
    _host(tmp_path)

    def dispatch(args: list[str], **kwargs: Any):
        request = parse(kwargs["input"])
        if "probe" in request:
            data = _probe(kwargs["env"]["ZE_AFFINITY_MASK"], free)
        else:
            assert request["options"] is None
            data = dict(profile="flash-next", draft=None)
        return subprocess.CompletedProcess(args, 0, encode(data))

    with (
        patch("tools.verify._commit", return_value="a" * 40),
        patch("subprocess.run", dispatch),
        patch.object(verify_probe, "resources", partial(verify_probe.resources, root=tmp_path)),
        pytest.raises(ValueError, match=reason),
    ):
        plan.admit_reserved(lambda: 0)


@pytest.mark.parametrize("saved", [True, False])
def test_guard_and_drift_precede_probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, saved: bool):
    plan = _plan(tmp_path, monkeypatch, saved=saved)
    with patch("tools.verify._commit", return_value="a" * 40), patch("subprocess.Popen") as launch:
        with pytest.raises(ValueError, match="reservation"):
            plan.admit_reserved(lambda: -1)
        with pytest.raises(ValueError, match="reservation changed"):
            plan.admit_reserved(MagicMock(side_effect=[0, GIB]))
        (tmp_path / "test.gguf").write_bytes(b"changed")
        with pytest.raises(ValueError, match="shards changed"):
            plan.admit_reserved(lambda: 0)
        monkeypatch.setenv("ZE_AFFINITY_MASK", "2")
        with pytest.raises(ValueError, match="affinity"):
            plan.admit_reserved(lambda: 0)
        if not saved:
            monkeypatch.delenv("ZE_AFFINITY_MASK")
            with pytest.raises(ValueError, match="affinity"):
                plan.admit_reserved(lambda: 0)
        launch.assert_not_called()


def test_missing_reservations_and_group_usage_block(tmp_path: Path):
    _host(tmp_path)
    current = tmp_path / "sys/fs/cgroup/outer/memory.current"
    current.write_text("unknown")
    with pytest.raises(ValueError, match="cgroup RAM"):
        verify_probe.resources((GIB,), 0, tmp_path)
    info = tmp_path / "proc/meminfo"
    info.write_text(info.read_text().replace("HugePages_Rsvd: 0\n", ""))
    with pytest.raises(ValueError, match="reservations"):
        verify_probe.resources((GIB,), 0, tmp_path)


@pytest.mark.parametrize("address", ["0000:02:00.0", "0000:07:00.0"])
def test_native_join(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], address: str):
    monkeypatch.setenv("ZE_AFFINITY_MASK", "2")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    card = SimpleNamespace(pci=address, device_id=11, memory=16 * GIB, ip="12.55.8", host_flag_polling=False)
    maps = ""
    for name in ("libze_loader.so.1", "libze_intel_gpu.so.1"):
        path = tmp_path / name
        path.write_bytes(name.encode())
        maps += f"mapping {path}\n"

    def handles(*args: Any):
        count, out = args[-2:]
        count._obj.value = 1
        if out is not None:
            out[0] = 3
        return 0

    def properties(handle: object, out: Any):
        row = out._obj
        if not hasattr(row, "stype"):
            row.value = 65537
        elif row.stype == 1:
            row.version = 42
        elif row.stype == 3:
            row.kind, row.vendor, row.device, row.uuid[0] = 1, 0x8086, 11, 5
        elif row.stype == 0x10008:
            row.address[1] = 2
        else:
            assert row.stype == 0x1E
            row.free = 15 * GIB
        return 0

    ze = MagicMock()
    ze.zeDriverGet = ze.zeDeviceGet = ze.zesDeviceEnumMemoryModules = handles
    ze.zeDriverGetProperties = ze.zeDriverGetApiVersion = ze.zeDeviceGetProperties = properties
    ze.zeDevicePciGetPropertiesExt = ze.zesMemoryGetState = properties
    with (
        patch("engine.api.native.cards", return_value=[card]) as discover,
        patch("ctypes.CDLL", return_value=ze),
        patch.object(Path, "read_text", return_value=maps),
        patch("sys.stdin", io.StringIO('{"probe":true}')),
    ):
        if address != "0000:02:00.0":
            with pytest.raises(ValueError, match="root GPU"):
                runpy.run_path("tools/verify_worker.py", run_name="__main__")
            return
        runpy.run_path("tools/verify_worker.py", run_name="__main__")
    discover.assert_called_once_with()
    data = parse(capsys.readouterr().out.encode())
    assert data["driver"] == "42"
    assert data["runtime"].startswith("1.1:")
    assert data["mask"] == "2"
    assert data["rows"] == [
        dict(
            pci=address,
            uuid="05" + "00" * 15,
            vendor=0x8086,
            ip="12.55.8",
            discrete=True,
            host_flag_polling=False,
            memory=16 * GIB,
            free=15 * GIB,
        )
    ]
