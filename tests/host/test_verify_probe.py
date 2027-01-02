"""Real checkout planners with synthetic model metadata, devices and Linux resource files."""

import ctypes as ct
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

from engine.memory_plan import GIB, MIB, PlanOptions
from tools import check, fixtures, verify, verify_probe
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
    path = tmp_path / "run/offline.json"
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


@pytest.mark.parametrize(("sizes", "asymmetric"), [((24, 16), True), ((64, 48), False)])
def test_mixed_card_plan_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sizes: tuple[int, int], asymmetric: bool
):
    _plan(tmp_path, monkeypatch)
    monkeypatch.delenv("ENGINE_EQUAL_SPLIT", raising=False)
    tree = tmp_path / "a"
    _arm(tree, 0)
    checkout = verify_probe._Checkout(tree, "2,7", lambda: 0)  # pyright: ignore[reportPrivateUsage]
    setup = verify_probe._Setup(checkout, "flash-next", ["--no-draft"])  # pyright: ignore[reportPrivateUsage]
    limits = tuple(gib * GIB for gib in sizes)
    options = PlanOptions(cards=2, card_vram=limits, usable_vram=min(limits), context=8192, draft=False)
    _, result = setup.open_config(tmp_path / "test.gguf", options, deterministic=True, draft=None)
    assert result.options == options
    assert bool(result.ranks) == asymmetric
    if asymmetric:
        assert result.ranks[0].ff > result.ranks[1].ff > 0
        forced = options.placed(devices=((0, 1),), equal=True)
        _, balanced = setup.open_config(tmp_path / "test.gguf", forced, deterministic=True, draft=None)
        assert balanced.options == forced
        assert not balanced.ranks


@pytest.mark.parametrize("saved", [True, False])
def test_reserved_admission(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, saved: bool):
    plan = _plan(tmp_path, monkeypatch, saved=saved)
    monkeypatch.setenv("ZES_ENABLE_SYSMAN", "1")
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
        assert "ZES_ENABLE_SYSMAN" not in env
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
    assert os.environ["ZES_ENABLE_SYSMAN"] == "1"
    assert result.target.mask == "2"
    assert result.target.cards[0].physical == "0000:02:00.0/" + "2" * 32
    assert result.resources.ordinary == 332 * GIB
    assert result.resources.limit == 400 * GIB
    assert result.resources.huge == 0
    assert result.resources.free == (48 * GIB - MIB,)
    assert result.a.options.card_vram == (48 * GIB,)
    assert result.a.banks == result.b.banks
    assert result.a.banks.offsets[-1] == result.a.experts_total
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


def test_prepared_admission_reuses_inputs_but_probes_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    plan = _plan(tmp_path, monkeypatch)
    with patch("tools.verify._commit", return_value="a" * 40):
        inputs = plan.inputs | {"check": {"baseline_key": ""}, "engine_arg": ["--draft-dir=local"]}
        plan = verify._assemble(inputs)  # pyright: ignore[reportPrivateUsage]
    configured = {}
    for name in ("a", "b"):
        tree = tmp_path / name
        _arm(tree, 0)
        (tree / "local").mkdir()
        (tree / "local/weights").write_bytes(b"identical")
        configured[str(tree)] = {"configured_draft_path": str(tree / "local")}
        with (tree / "engine/models/qwen4exp/setup.py").open("a") as file:
            file.write("\nread_draft_shapes = lambda *_: ({}, None)\n")
        (tree / "build/core/tests").mkdir(parents=True)
        (tree / "build/core/libengine.so").write_bytes(b"test")
    (tmp_path / "b/reference").symlink_to(Path.cwd() / "reference")
    _host(tmp_path)
    monkeypatch.chdir(tmp_path / "b")
    original = subprocess.run
    probes: list[str] = []
    free = 48 * GIB

    def dispatch(args: list[str], **kwargs: Any):
        if "probe" not in parse(kwargs["input"]):
            return original(
                args, input=kwargs["input"], cwd=kwargs["cwd"], env=kwargs["env"], capture_output=True, timeout=120
            )
        mask = kwargs["env"]["ZE_AFFINITY_MASK"]
        probes.append(mask)
        return subprocess.CompletedProcess(args, 0, encode(_probe(mask, free)))

    with (
        patch.object(check, "git", return_value="a" * 40),
        patch.object(check.Check, "preflight") as preflight,
        patch.object(check.Check, "preflight_state", return_value={"configured": configured}),
        patch.object(verify, "_tool_version", return_value="test"),
        patch.object(verify_probe, "resources", partial(verify_probe.resources, root=tmp_path)),
        patch.object(verify, "_commit", return_value="a" * 40),
    ):
        with patch("subprocess.run", side_effect=AssertionError("device worker during preparation")):
            prepared = verify.prepare(plan, tmp_path / "cpu", 18)
        with (
            patch("subprocess.run", dispatch),
            patch.object(fixtures.Digests, "digest", side_effect=AssertionError("rehash during admission")),
            patch.object(check, "sha256", side_effect=AssertionError("rehash during admission")),
        ):
            with pytest.raises(ValueError, match="reservation"):
                plan.admit_reserved(lambda: -1, prepared=prepared)
            for free in (48 * GIB, 48 * GIB - MIB):
                handoff = verify.Prepared(prepared.data, prepared.sha256)
                result = plan.admit_reserved(lambda: 8 * GIB, prepared=handoff)
                assert result.resources.free == (free,)
            extra = tmp_path / "a/local/extra"
            extra.write_bytes(b"changed")
            with pytest.raises(ValueError, match="prepared inputs changed"):
                plan.admit_reserved(lambda: 8 * GIB, prepared=prepared)
            extra.unlink()
            (tmp_path / "test.gguf").write_bytes(b"changed")
            with pytest.raises(ValueError, match="prepared inputs changed"):
                plan.admit_reserved(lambda: 8 * GIB, prepared=prepared)
    preflight.assert_called_once()
    assert probes == ["2,7", "2", "7", "2", "2"] * 2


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


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("", ""),
        ("wrong compute order", "root GPU"),
        ("no GPUs", "no visible compute GPU"),
        ("missing", "missing Sysman"),
        ("duplicate", "ambiguous Sysman"),
        ("host only", "device-local"),
        ("no modules", "device-local"),
        ("repeated module", "ambiguous enumeration"),
        ("over capacity", "device-local"),
        ("unknown size", "memory state"),
        ("free exceeds size", "memory state"),
        ("init failed", "zesInit failed"),
    ],
)
def test_native_join(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], fault: str, reason: str
):
    monkeypatch.setenv("ZE_AFFINITY_MASK", "2,7")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    cards = [
        SimpleNamespace(pci=f"0000:0{i}:00.0", device_id=11, memory=16 * GIB, ip="12.55.8", host_flag_polling=False)
        for i in (2, 7)
    ]
    maps = ""
    for name in ("libze_loader.so.1", "libze_intel_gpu.so.1"):
        path = tmp_path / name
        path.write_bytes(name.encode())
        maps += f"mapping {path}\n"

    def handles(choices: dict[int, list[int]]):
        def enumerate_handles(*args: Any):
            key = args[0].value if len(args) == 3 else 0
            values = choices[key]
            count, out = args[-2:]
            if out is not None:
                assert count._obj.value == len(values)
                out[:] = values
            count._obj.value = len(values)
            return 0

        return enumerate_handles

    def zesInit(flags: int):  # noqa: N802
        assert flags == 0
        return int(fault == "init failed")

    def properties(handle: ct.c_void_p, out: Any):
        key = handle.value
        assert key is not None
        row = out._obj
        if not hasattr(row, "stype"):
            assert key == 12
            row.value = 65537
        elif row.stype == 1:
            assert key == 12
            row.version = 42
        elif row.stype == 0x20006:
            row.kind = 1 if key in (22, 27) else 2
            row.vendor, row.device, row.uuid[0] = 0x8086, 11, key
        elif row.stype == 0x10008:
            row.address[1] = {22: 2, 27: 7}[key]
        elif row.stype == 2:
            assert ct.sizeof(row) == 56
            bus = {31: 9, 32: 2, 37: 7}[key]
            if key == 32 and fault == "missing":
                return 1
            if key == 31 and fault == "duplicate":
                bus = 7
            ct.c_uint32.from_buffer(row, 20).value = bus
        elif row.stype == 0xB:
            assert ct.sizeof(row) == 48
            ct.c_uint32.from_buffer(row, 28).value = int(key != 40 and fault != "host only")
        else:
            assert row.stype == 0x1E
            assert ct.sizeof(row) == 40
            free, size = {41: (7, 8), 42: (8, 8), 47: (0, 16)}[key]
            if key == 41:
                if fault == "unknown size":
                    free = size = 0
                if fault == "free exceeds size":
                    free = 9
                if fault == "over capacity":
                    size = 9
            ct.c_uint64.from_buffer(row, 24).value = free * GIB
            ct.c_uint64.from_buffer(row, 32).value = size * GIB
        return 0

    ze = MagicMock()
    ze.zeDriverGet = handles({0: [10, 11] if fault == "no GPUs" else [10, 11, 12, 13]})
    order = [27, 21, 22] if fault == "wrong compute order" else [22, 21, 27]
    ze.zeDeviceGet = handles({10: [], 11: [20], 12: order})
    ze.zesInit = zesInit
    ze.zesDriverGet = handles({0: [14, 15]})
    ze.zesDeviceGet = handles({14: [37, 31], 15: [32]})
    modules = {"no modules": [], "repeated module": [41, 41]}.get(fault, [41, 40, 42])
    ze.zesDeviceEnumMemoryModules = handles({32: modules, 37: [47]})
    ze.zeDriverGetProperties = ze.zeDriverGetApiVersion = ze.zeDeviceGetProperties = properties
    ze.zeDevicePciGetPropertiesExt = ze.zesDevicePciGetProperties = properties
    ze.zesMemoryGetProperties = ze.zesMemoryGetState = properties
    with (
        patch("engine.api.native.cards", return_value=cards) as discover,
        patch("ctypes.CDLL", return_value=ze),
        patch.object(Path, "read_text", return_value=maps),
        patch("sys.stdin", io.StringIO('{"probe":true}')),
    ):
        if reason:
            with pytest.raises(ValueError, match=reason):
                runpy.run_path("tools/verify_worker.py", run_name="__main__")
            return
        runpy.run_path("tools/verify_worker.py", run_name="__main__")
    discover.assert_called_once_with()
    data = parse(capsys.readouterr().out.encode())
    assert data["driver"] == "42"
    assert data["runtime"].startswith("1.1:")
    assert data["mask"] == "2,7"
    assert data["rows"] == [
        dict(
            pci=f"0000:0{bus}:00.0",
            uuid=uuid + "00" * 15,
            vendor=0x8086,
            ip="12.55.8",
            discrete=True,
            host_flag_polling=False,
            vm_block_bytes=2 * 2**20,
            memory=16 * GIB,
            free=free,
        )
        for bus, uuid, free in ((2, "16", 15 * GIB), (7, "1b", 0))
    ]
