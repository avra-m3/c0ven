"""Private child of verify_live. Only the engine comes from the working directory.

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


class _Memory(ct.Structure):
    _fields_ = [*_HEADER, ("health", _U), ("free", ct.c_uint64), ("size", ct.c_uint64)]


def _call(fn: Callable[..., int], *args: object) -> None:
    status = fn(*args)
    if status:
        raise ValueError(f"{fn.__name__} failed: {status:#x}")


def _handles(fn: Callable[..., int], *args: object) -> list[ct.c_void_p]:
    n = _U()
    _call(fn, *args, ct.byref(n), None)
    if not 0 < n.value <= 65536:
        raise ValueError(f"missing or invalid count from {fn.__name__}")
    result = (ct.c_void_p * n.value)()
    _call(fn, *args, ct.byref(n), result)
    if len(result) != n.value or not all(result) or len(set(result)) != n.value:
        raise ValueError(f"ambiguous enumeration from {fn.__name__}")
    return [ct.c_void_p(handle) for handle in result]


def _probe() -> dict[str, Any]:
    # native.cards initializes the loader. Use those same masked compute handles for Sysman.
    cards = native.cards()
    ze = ct.CDLL("libze_loader.so.1")
    (driver,) = _handles(ze.zeDriverGet)
    props, api = _Driver(1), _U()
    _call(ze.zeDriverGetProperties, driver, ct.byref(props))
    _call(ze.zeDriverGetApiVersion, driver, ct.byref(api))
    if not props.version or not api.value:
        raise ValueError("unknown Level Zero driver or API version")
    rows: list[dict[str, Any]] = []
    for card, dev in zip(cards, _handles(ze.zeDeviceGet, driver), strict=True):
        p, pci = _Device(3), _Pci(0x10008)
        _call(ze.zeDeviceGetProperties, dev, ct.byref(p))
        _call(ze.zeDevicePciGetPropertiesExt, dev, ct.byref(pci))
        domain, bus, slot, function = pci.address
        address = f"{domain:04x}:{bus:02x}:{slot:02x}.{function:x}"
        if p.kind != 1 or p.flags & 2 or not any(p.uuid) or address != card.pci or p.device != card.device_id:
            raise ValueError("cannot identify the engine's root GPU")
        (module,) = _handles(ze.zesDeviceEnumMemoryModules, dev)
        state = _Memory(0x1E)
        _call(ze.zesMemoryGetState, module, ct.byref(state))
        rows.append(
            dict(
                pci=address,
                uuid=bytes(p.uuid).hex(),
                vendor=p.vendor,
                discrete=not (p.flags & 1),
                ip=card.ip,
                memory=card.memory,
                host_flag_polling=card.host_flag_polling,
                free=state.free,
            )
        )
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


def _setup(model: Path, options: dict[str, Any] | None) -> dict[str, Any]:
    arch = architecture(model)
    profile = {"qwen4exp": "flash-next", "qwen4": "qwen4"}[arch]
    setup = model_module(arch)
    draft = setup.draft_dir(model)
    result: dict[str, Any] = dict(profile=profile, draft=str(draft) if draft is not None else None)
    if options is not None:
        options["card_vram"] = tuple(options["card_vram"])
        try:
            _, plan = setup.open_config(model, PlanOptions(**options), draft=draft)
        except PlanError as exc:
            result["error"] = str(exc)
        else:
            result["plan"] = asdict(plan)
    return result


if __name__ == "__main__":
    request = json.load(sys.stdin)
    response = _probe() if request == {"probe": True} else _setup(Path(request["model"]), request["options"])
    print(json.dumps(response, allow_nan=False))
