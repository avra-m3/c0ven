"""Compare the offline split draft capture to eager and FP64 checkpoint forwards."""

import argparse
import os
import threading
from pathlib import Path

import numpy as np
import torch

from tools.check_nemochonk_hc import _error
from tools.nemochonk_mtp_reference import _inputs, _Reference
from tools.nemochonk_reference import _memory, _swap

_Trace = dict[str, torch.Tensor]


def _capture(path: Path, n: int) -> list[_Trace]:
    parts = []
    with (path / "residuals.bin").open("rb") as f:
        for rows, end in ((n - 1, n - 1), (1, n), (1, n + 1), (1, n + 2)):
            data = {}

            def read(
                key: str,
                width: int = 3072,
                dtype: torch.dtype = torch.bfloat16,
                *,
                count: int = rows,
                part: _Trace = data,
            ) -> None:
                size = count * width * dtype.itemsize
                part[key] = torch.frombuffer(bytearray(f.read(size)), dtype=dtype).reshape(count, width)

            for name in ("embedding", "target", "norm_e"):
                read(name)
            for name in ("partial_h", "partial_e"):
                read(name, dtype=torch.float)
            for name in ("linear", "norm_h", "attn_input"):
                read(name)
            read("cells", 2048, torch.int32)
            if end > 2048:
                read("scores", end, torch.float)
                data["scores"] = torch.nn.functional.pad(data["scores"], (0, max(0, n - end)))
            elif n > 2048:
                data["scores"] = torch.zeros(rows, n)
            for name in ("attention", "post", "shortcut", "shared_input"):
                read(name)
            read("gate", 512, torch.float)
            read("ids", 10, torch.int32)
            read("weights", 10, torch.float)
            for name in ("down", "sum", "latent"):
                read(name, 768)
            for name in ("up", "shared", "ffn", "final", "normalized"):
                read(name)
            parts.append(data)
        assert not f.read(1)
    chain = [{name: torch.cat([part[name] for part in parts[:2]]) for name in parts[0]}, *parts[2:]]
    logits = torch.from_numpy(np.fromfile(path / "logits.bin", "<f4")).reshape(3, 262144)
    for i, got in enumerate(chain):
        got["logits"] = logits[i : i + 1]
        for key, value in got.items():
            assert value.isfinite().all(), key
        if i:
            assert torch.equal(got["target"], chain[i - 1]["normalized"][-1:])
    return chain


def _decisions(got: _Trace, eager: _Trace, double: _Trace) -> int:
    n = len(got["ids"])
    visible = torch.zeros_like(eager["visible"])
    start = visible.size(1) - n
    for i, row in enumerate(got["cells"]):
        pos = start + i
        cells = row[: min(pos + 1, 2048)].long()
        assert cells.min() >= 0
        assert cells.max() <= pos
        assert len(cells.unique()) == len(cells)
        visible[i, cells] = True
        if pos >= 2048:
            ranked = got["scores"][i, : pos + 1].argsort(descending=True, stable=True)[:2048]
            assert torch.equal(cells.sort().values, ranked.sort().values)
    sparse = max(0, 2048 - start)
    print("causal cells", int(visible.sum()), "ranked sparse rows", max(n - sparse, 0))
    ids = got["ids"].long()
    assert ids.min() >= 0
    assert ids.max() < 512
    assert (ids.sort().values.diff() > 0).all()
    for name, ref in (("eager", eager), ("fp64", double)):
        changed = visible ^ ref["visible"]
        changed_ids = (ids.sort().values != ref["ids"].sort().values).any(1)
        print(
            name,
            "different cells rows",
            int(changed.any(1).sum()),
            "omitted",
            int(changed.sum()) // 2,
            "different routes rows",
            int(changed_ids.sum()),
            "last cell/route swaps",
            int(changed[-1].sum()) // 2,
            int(changed_ids[-1]),
        )
    wide = 0
    if n > sparse:
        scores = eager["scores"]
        active = scores.isfinite()
        raw = got["scores"][sparse:][active]
        oracle = double["scores"][active]
        print("sparse scores eager/device vs FP64", _error(oracle, scores[active]), _error(oracle, raw))
        cut = scores.topk(2048).values[:, -1:]
        ulp = torch.where(cut == 0, 2.0**-133, torch.exp2((cut.frexp().exponent - 8).clamp_min(-133).float()))
        changed = (visible ^ eager["visible"])[sparse:]
        wide = int((changed & ((scores - cut).abs() > ulp)).any(1).sum())
        print("outside one BF16 ULP", wide)

    def dense(d: _Trace) -> torch.Tensor:
        return torch.zeros(n, 512, dtype=torch.double).scatter_(1, d["ids"].long(), d["weights"].double())

    delta = (dense(eager) - dense(got)).abs().amax(1)
    print("router max weight error", float(delta.max()), "rows >1e-4", int((delta > 1e-4).sum()))
    print("dense router eager/device vs FP64", _error(dense(double), dense(eager)), _error(dense(double), dense(got)))
    swaps = (ids.sort().values != eager["ids"].sort().values).any(1)
    return wide + int(((delta > 1e-4) | swaps).sum())


def _candidates(path: Path, step: int, got: _Trace, eager: _Trace, double: _Trace) -> bool:
    top = np.fromfile(path / "candidates.bin", dtype=[("id", "<i4"), ("value", "<f4")]).reshape(3, 64)[step]
    logits = got["logits"][0]
    order = logits.argsort(descending=True, stable=True)[:64].numpy()
    assert np.array_equal(top["id"], order)
    assert np.array_equal(top["value"], logits[order].numpy())
    assert np.fromfile(path / "greedy.bin", "<i4").reshape(3)[step] == order[0]
    print("native candidates exactly match full sort", len(top), "greedy", order[0])
    agree = True
    for name, ref in (("eager", eager), ("fp64", double)):
        scores = ref["logits"][0].double()
        expected = scores.argsort(descending=True, stable=True)[:64].numpy()
        kl = (scores.softmax(0) * (scores.log_softmax(0) - logits.double().log_softmax(0))).sum()
        print(
            name,
            "greedy",
            expected[0],
            "top64 overlap",
            len(set(expected) & set(order)),
            "same rank",
            int((expected == order).sum()),
            "KL",
            float(kl),
        )
        agree &= bool(expected[0] == order[0])
    return agree


def _check(path: Path, step: int, got: _Trace, eager: _Trace, double: _Trace) -> list[str | tuple[str, int]]:
    fails = []
    if _decisions(got, eager, double):
        fails.append("decisions")
    if not _candidates(path, step, got, eager, double):
        fails.append("greedy")
    print("field rows eager_vs_fp64_L2_peak device_vs_fp64_L2_peak device_vs_eager_L2_peak verdict")
    for key, x in got.items():
        if key in ("cells", "ids", "weights", "scores"):
            continue
        limits = (0.005, 0.04)
        if key == "attention":
            limits = (0.015, 0.12)
        elif key == "shared":
            limits = (0.02, 0.15)
        elif key in ("down", "sum", "latent", "up", "ffn"):
            limits = (0.035, 0.18)
        for sl in [slice(None, -1), slice(-1, None)] if len(x) > 1 else [slice(None)]:
            cpu, oracle, gpu = eager[key][sl], double[key][sl], x[sl]
            assert oracle.dtype == torch.double
            assert oracle.shape == cpu.shape == gpu.shape
            h, g, d = _error(oracle, cpu), _error(oracle, gpu), _error(cpu, gpu)
            assert np.isfinite([h, g, d]).all()
            direct = d.rel_l2 <= limits[0] and d.peak_rms <= limits[1]
            within = g.rel_l2 <= max(0.015, 1.5 * h.rel_l2) and g.peak_rms <= 1.5 * h.peak_rms
            print(key, len(gpu), *h[:2], *g[:2], *d[:2], "direct" if direct else "FP64" if within else "FAIL")
            if not (direct or within):
                fails.append((key, len(gpu)))
    return fails


@torch.inference_mode()
def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("case", choices=("short", "long"))
    parser.add_argument("--prefix", type=int)
    parser.add_argument("--mem-floor", type=int, required=True)
    args = parser.parse_args()
    low = _memory()
    floor = args.mem_floor << 30
    assert floor >= 5 << 30
    assert low > floor + (8 << 30)
    assert torch.version.cuda is None
    before = _swap()

    def guard() -> None:
        nonlocal low
        while not threading.Event().wait(0.05):
            low = min(low, _memory())
            if low < floor + (1 << 30):
                print("memory guard", low, _swap(), flush=True)
                os._exit(2)

    threading.Thread(target=guard, daemon=True).start()
    prompt = 27 if args.case == "short" else 2338
    n = prompt if args.prefix is None else args.prefix
    ref = _Reference(*_inputs(args.target, prompt, n))
    chain = _capture(args.capture, n)
    failed = False
    for isolated in (False, True):
        label = "same-input" if isolated else "trajectory"
        previous: dict[torch.dtype, _Trace] = {}
        history: dict[torch.dtype, list[torch.Tensor]] = {torch.bfloat16: [], torch.double: []}
        for step, got in enumerate(chain):
            print(args.case, n, label, "depth", step + 1)
            results = {}
            for dtype, rows in history.items():
                result = ref.forward(
                    dtype, got if isolated else None, previous.get(dtype), torch.cat(rows) if rows else None
                )
                results[dtype] = result
                previous[dtype] = got if isolated else result
                rows.append(previous[dtype]["attn_input"].to(dtype))
                if isolated:
                    assert torch.equal(result["embedding"], got["embedding"])
            fails = _check(args.capture, step, got, results[torch.bfloat16], results[torch.double])
            print(label, "exceptions", fails)
            failed |= bool(fails) and (isolated or "greedy" in fails)
    print("min_available_B", low, "swap delta", [a - b for a, b in zip(_swap(), before, strict=True)])
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    _main()
