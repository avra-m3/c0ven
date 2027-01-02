"""Private child of verify_probe. Only the engine comes from the working directory.

Each call starts a new interpreter: Level Zero reads affinity at initialization and
Python caches modules by name across checkouts. Only JSON crosses back to the runner.
"""

import ctypes as ct
import hashlib
import json
import os
import sys
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))

from engine.api import native
from engine.memory_plan import PlanError, PlanOptions
from engine.process import architecture, model_module

_U = ct.c_uint32
_HEADER = [("stype", _U), ("next", ct.c_void_p)]


# ze_api.h and zes_api.h. Retain the full layout even for fields we do not read.
class _Driver(ct.Structure):
    _fields_ = [*_HEADER, ("uuid", ct.c_ubyte * 16), ("version", _U)]


class _Device(ct.Structure):
    _fields_ = [
        *_HEADER,
        ("kind", _U),
        ("vendor", _U),
        ("device", _U),
        ("flags", _U),
        ("subdevice", _U),
        ("clock", _U),
        ("allocation", ct.c_uint64),
        ("topology", _U * 7),
        ("timer", ct.c_uint64),
        ("timestamp_bits", _U * 2),
        ("uuid", ct.c_ubyte * 16),
        ("name", ct.c_char * 256),
    ]


class _Pci(ct.Structure):
    _fields_ = [*_HEADER, ("address", _U * 4), ("speed", ct.c_int32 * 2), ("bandwidth", ct.c_int64)]

    def bdf(self) -> str:
        domain, bus, slot, function = self.address
        return f"{domain:04x}:{bus:02x}:{slot:02x}.{function:x}"


class _SysPci(_Pci):
    _fields_ = [("counters", ct.c_uint8 * 3)]


class _Module(ct.Structure):
    _fields_ = [
        *_HEADER,
        ("kind", _U),
        ("on_subdevice", ct.c_uint8),
        ("subdevice", _U),
        ("location", _U),
        ("physical_size", ct.c_uint64),
        ("bus_width", ct.c_int32),
        ("channels", ct.c_int32),
    ]


class _Memory(ct.Structure):
    _fields_ = [*_HEADER, ("health", _U), ("free", ct.c_uint64), ("size", ct.c_uint64)]


def _call(fn: Callable[..., int], *args: object) -> None:
    status = fn(*args)
    if status:
        raise ValueError(f"{fn.__name__} failed: {status:#x}")


def _handles(fn: Callable[..., int], *args: object) -> list[ct.c_void_p]:
    n = _U()
    _call(fn, *args, ct.byref(n), None)
    if not n.value:
        return []
    if n.value > 65536:
        raise ValueError(f"invalid count from {fn.__name__}")
    result = (ct.c_void_p * n.value)()
    _call(fn, *args, ct.byref(n), result)
    if len(result) != n.value or not all(result) or len(set(result)) != n.value:
        raise ValueError(f"ambiguous enumeration from {fn.__name__}")
    return [ct.c_void_p(handle) for handle in result]


def _compute(ze: ct.CDLL) -> tuple[ct.c_void_p, list[tuple[ct.c_void_p, _Device]]]:
    # Runtime takes the first driver with GPUs, preserving zeDeviceGet order within that driver.
    for driver in _handles(ze.zeDriverGet):
        gpus: list[tuple[ct.c_void_p, _Device]] = []
        for dev in _handles(ze.zeDeviceGet, driver):
            props = _Device(0x20006)  # ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2
            _call(ze.zeDeviceGetProperties, dev, ct.byref(props))
            if props.kind == 1:
                gpus.append((dev, props))
        if gpus:
            return driver, gpus
    raise ValueError("no visible compute GPU")


def _sysman(ze: ct.CDLL, wanted: set[str]) -> dict[str, ct.c_void_p]:
    # Sysman may see more devices than the masked compute driver. Only read memory on matched roots.
    _call(ze.zesInit, 0)
    devices: dict[str, ct.c_void_p] = {}
    for driver in _handles(ze.zesDriverGet):
        for dev in _handles(ze.zesDeviceGet, driver):
            pci = _SysPci(2)
            if ze.zesDevicePciGetProperties(dev, ct.byref(pci)) != 0:
                continue
            address = pci.bdf()
            if address in wanted:
                if address in devices:
                    raise ValueError("ambiguous Sysman PCI address")
                devices[address] = dev
    if devices.keys() != wanted:
        raise ValueError("missing Sysman device for compute GPU")
    return devices


def _free(ze: ct.CDLL, device: ct.c_void_p, capacity: int) -> int:
    total = free = 0
    for module in _handles(ze.zesDeviceEnumMemoryModules, device):
        props = _Module(0xB)
        _call(ze.zesMemoryGetProperties, module, ct.byref(props))
        if props.location != 1:  # ZES_MEM_LOC_DEVICE
            continue
        state = _Memory(0x1E)
        _call(ze.zesMemoryGetState, module, ct.byref(state))
        if not state.size or state.free > state.size:
            raise ValueError("invalid Sysman device memory state")
        total += state.size
        free += state.free
    if not 0 < total <= capacity:
        raise ValueError("missing or inconsistent device-local memory")
    return free


def _probe() -> dict[str, Any]:
    cards = native.cards()
    ze = ct.CDLL("libze_loader.so.1")
    driver, gpus = _compute(ze)
    props, api = _Driver(1), _U()
    _call(ze.zeDriverGetProperties, driver, ct.byref(props))
    _call(ze.zeDriverGetApiVersion, driver, ct.byref(api))
    if not props.version or not api.value:
        raise ValueError("unknown Level Zero driver or API version")
    rows: list[dict[str, Any]] = []
    addresses: set[str] = set()
    for card, (dev, p) in zip(cards, gpus, strict=True):
        pci = _Pci(0x10008)
        _call(ze.zeDevicePciGetPropertiesExt, dev, ct.byref(pci))
        address = pci.bdf()
        if p.flags & 2 or not any(p.uuid) or address != card.pci or p.device != card.device_id:
            raise ValueError("cannot identify the engine's root GPU")
        if address in addresses:
            raise ValueError("ambiguous compute PCI address")
        addresses.add(address)
        rows.append(
            dict(
                pci=address,
                uuid=bytes(p.uuid).hex(),
                vendor=p.vendor,
                discrete=not (p.flags & 1),
                ip=card.ip,
                memory=card.memory,
                host_flag_polling=card.host_flag_polling,
                vm_block_bytes=getattr(card, "vm_block_bytes", 0) or 2 * 2**20,
            )
        )
    devices = _sysman(ze, addresses)
    for row in rows:
        row["free"] = _free(ze, devices[row["pci"]], row["memory"])
    # API compatibility alone does not identify an installed loader or compute runtime.
    paths = {Path(line.split()[-1]) for line in Path("/proc/self/maps").read_text().splitlines()}
    versions: list[str] = []
    for prefix in ("libze_loader.so", "libze_intel_gpu.so"):
        (path,) = (path for path in paths if path.name.startswith(prefix))
        with path.open("rb") as file:
            versions.append(hashlib.file_digest(file, "sha256").hexdigest())
    return dict(
        driver=str(props.version),
        runtime=f"{api.value >> 16}.{api.value & 65535}:" + ":".join(versions),
        mask=os.environ.get("ZE_AFFINITY_MASK"),
        rows=rows,
    )


def _setup(model: Path, options: dict[str, Any] | None, deterministic: bool, flags: list[str]) -> dict[str, Any]:
    from engine import process  # noqa: PLC0415

    args = process.parse_args(["--model", str(model), *flags])
    arch = architecture(model)
    profile = {"qwen4exp": "flash-next", "qwen4": "qwen4"}[arch]
    setup = model_module(arch)
    draft = None if args.no_draft else args.draft_dir or setup.draft_dir(model)
    if draft is not None:
        draft = draft.resolve()
    result: dict[str, Any] = dict(profile=profile, draft=str(draft) if draft is not None else None)
    if options is not None:
        options["card_vram"] = tuple(options["card_vram"])
        try:
            groups = tuple(tuple(group) for group in options.pop("assignment", []))
            equal = options.pop("force_equal", False)
            request = PlanOptions(**options)
            if groups or equal:
                if not hasattr(request, "placed"):
                    raise PlanError("checkout does not support selected tensor placements")
                request = request.placed(devices=groups, equal=equal)
            _, plan = setup.open_config(model, request, deterministic=deterministic, draft=draft)
        except PlanError as exc:
            result["error"] = str(exc)
        else:
            result["plan"] = asdict(plan)
    return result


if __name__ == "__main__":
    request = json.load(sys.stdin)
    if request == {"probe": True}:
        response = _probe()
    else:
        response = _setup(Path(request["model"]), request["options"], request["deterministic"], request["flags"])
    print(json.dumps(response, allow_nan=False))
