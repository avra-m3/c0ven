"""Load one CPU module at a time from a native NemoChonk Nano checkpoint."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import torch
from transformers.integrations.finegrained_fp8 import Fp8Dequantize
from transformers.models.mistral5_nemochonk import convert_mistral5_nemochonk_to_hf as hf


class _Experts:
    def __init__(self, weights: Weights, packed: hf.Conversion, scales: hf.Conversion) -> None:
        self.weights = weights
        self.packed = packed
        self.scales = scales

    def __getitem__(self, expert_idx: torch.Tensor) -> torch.Tensor:
        # Keep the converter's numeric source order and stack just one expert.
        def one(item: hf.Conversion) -> torch.Tensor:
            single = replace(item, sources=(item.sources[expert_idx],), shapes=((1, *item.shapes[0][1:]),))
            return self.weights._execute(single)[0][0]

        return self.weights._dequantize(one(self.packed), one(self.scales), torch.bfloat16)


class Weights:
    """Read native files under root. Expose the eager, unquantized HF text config as config.

    Keep only checkpoint metadata between loads. File and converter errors propagate.
    """

    def __init__(self, root: Path) -> None:
        self._params = hf.read_json(root / "params.json")
        index = hf.read_json(root / "consolidated.safetensors.index.json")["weight_map"]
        records = {}
        for shard in sorted(set(index.values())):
            path = root / shard
            with path.open("rb") as f:
                size = int.from_bytes(f.read(8), "little")
                header = json.loads(f.read(size))
            header.pop("__metadata__", None)
            for name, record in header.items():
                if name in records or index.get(name) != shard:
                    raise ValueError(f"Unexpected or duplicate tensor {name} in {shard}")
                record.update(name=name, path=path, offset=8 + size + record["data_offsets"][0])
                records[name] = record

        config = hf.convert_config(self._params)
        layout = dict(
            repo_id=hf.REPO_ID,
            params=self._params,
            tensors=records.values(),
            tensor_count=len(index),
            duplicate_keys={},
            index_mismatches={},
        )
        # build_plan expects the JSON representation (block size as a list).
        plan, self._metadata = hf.build_plan(json.loads(config.to_json_string(use_diff=False)), layout)
        self._plan = {item.targets[0]: item for item in plan}
        self._dequantize = Fp8Dequantize(None)._dequantize_one
        self.config = config.text_config
        self.config._attn_implementation = "eager"

    def _read(self, key: str, first: int = 0, rows: int | None = None) -> torch.Tensor:
        record = self._metadata[key]
        shape = record["shape"]
        if rows is not None:
            shape = (rows, shape[1])
        value = torch.empty(shape, dtype=hf.DTYPES[record["dtype"]], device="cpu")
        # Positional reads directly into tensor storage avoid a second embedding table.
        buf = memoryview(value.reshape(-1).view(torch.uint8).numpy())
        start, end = record["data_offsets"]
        if rows is None and len(buf) != end - start:
            raise ValueError(f"Invalid byte count for {key}")
        offset = record["offset"]
        if rows is not None:
            offset += first * value.stride(0) * value.element_size()
        with record["path"].open("rb") as f:
            pos = 0
            while pos < len(buf):
                n = os.preadv(f.fileno(), [buf[pos:]], offset + pos)
                if not n:
                    raise EOFError(key)
                pos += n
        return value

    def _execute(self, item: hf.Conversion) -> tuple[torch.Tensor, ...]:
        return hf.execute(item, self._read, self._params, "cpu")

    def _head(self, item: hf.Conversion) -> torch.Tensor:
        # Convert in blocks so the BF16 source never coexists in full with FP32.
        result = torch.empty(item.shapes[0], dtype=item.dtypes[0], device="cpu")
        for first in range(0, len(result), 4096):
            block = result[first : first + 4096]
            source = self._read(item.sources[0], first, len(block))
            block.copy_(hf.execute(item, lambda key, src=source: src, self._params, "cpu")[0])
        return result

    def load(self, module: torch.nn.Module, prefix: str) -> None:
        """Assign CPU weights in place to a meta module, also after to_empty(device='meta').

        prefix is embed_tokens, layers.N, norm, hc_head or lm_head. The module owns
        the tensors; routed projections retain this reader and fetch each matrix on
        indexing. Unknown prefixes or mismatched module state raise ValueError or
        RuntimeError. Checkpoint I/O and converter errors propagate.
        """
        base = ("" if prefix == "lm_head" else hf.TEXT_PREFIX) + prefix + "."
        state = {}
        for target, item in self._plan.items():
            if not target.startswith(base) or item.operation == "fp4_scale":
                continue
            name = target[len(base) :]
            if item.operation == "fp4":
                path, attr = name.rsplit(".", 1)
                experts = module.get_submodule(path)
                delattr(experts, attr)
                setattr(experts, attr, _Experts(self, item, self._plan[target + "_scale_inv"]))
            elif prefix == "lm_head":
                state[name] = self._head(item)
            else:
                values = self._execute(item)
                state[name] = self._dequantize(*values, torch.bfloat16) if item.operation == "fp8" else values[0]
        if not state:
            raise ValueError(f"Unknown module: {prefix}")
        module.load_state_dict(state, assign=True)
