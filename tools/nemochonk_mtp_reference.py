"""Sequential Nano draft, Mistral 16916ca8 nvidia/mtp.py:170-192,271-297.

HF omits the block. Bind its text primitives to the original draft tensors.
The double path keeps its own activations, attention mask and routes.
"""

from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as fn
from transformers.models.mistral5_nemochonk import modeling_mistral5_nemochonk as hf

from tools.nemochonk_hf_weights import Weights
from tools.nemochonk_inventory import ROOT
from tools.nemochonk_readback import checkpoint_reader
from tools.nemochonk_routed_fp64 import _matrix

_LAYER = "mtp_layers.0."
_ATTN = _LAYER + "attention."
_INDEX = _ATTN + "indexer."


def _inputs(path: Path, prompt: int, n: int) -> tuple[Tensor, Tensor]:
    assert 2 <= n <= prompt
    tokens = torch.from_file(str(path / "tokens.bin"), dtype=torch.int32, size=prompt)
    if n == prompt:
        logits = torch.from_file(str(path / "logits.bin"), size=262144)
        next_id = torch.from_file(str(path / "greedy.bin"), dtype=torch.int32, size=1)
        assert logits.argmax() == next_id[0]
    else:
        next_id = tokens[n : n + 1]
    with (path / "residuals.bin").open("rb") as f:
        size = n * 3 * 3072 * 2
        f.seek(71 * prompt * 3 * 3072 * 2)
        residual = torch.frombuffer(bytearray(f.read(size)), dtype=torch.bfloat16).view(n, 3, 3072)
    return residual, torch.cat((tokens[1:n], next_id))


class _Bank:
    def __init__(self, name: str) -> None:
        self.read = checkpoint_reader(ROOT)
        self.name = name

    def __getitem__(self, i: Tensor) -> Tensor:
        shape = (4096, 768) if self.name == "w1" else (768, 4096)
        return _matrix(self.read, f"{_LAYER}experts.{int(i)}.{self.name}", *shape).bfloat16()


class _Reference:
    def __init__(self, residual: Tensor, tokens: Tensor) -> None:
        self.w = Weights(ROOT)
        self.w.config._experts_implementation = "eager"
        self.residual = residual
        self.embedding = torch.cat([self.w._read("tok_embeddings.weight", int(i), 1) for i in tokens])
        self.params = {}
        with torch.device("meta"):
            self.moe = hf.Mistral5NemochonkTextMoE(self.w.config).eval()
        del self.moe.experts.up_proj, self.moe.experts.down_proj
        self.moe.experts.up_proj = _Bank("w1")
        self.moe.experts.down_proj = _Bank("w2")
        self.moe.gate.load_state_dict(
            {
                "weight": self.weight(_LAYER + "gate").float(),
                "e_score_correction_bias": self.w._read(_LAYER + "router_biases"),
            },
            assign=True,
        )

    def weight(self, key: str) -> Tensor:
        if key not in self.params:
            value = self.w._read(key + ".weight")
            if key + ".qscale_weight" in self.w._metadata and not key.startswith(_INDEX):
                scale = self.w._read(key + ".qscale_weight").reshape(-1, 1)
                q = (value.float().view(-1, 32) / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
                value = (q.float() * scale).view_as(value).bfloat16()
            self.params[key] = value
        return self.params[key]

    def attention(self, x: Tensor, out: dict[str, Tensor], history: Tensor | None) -> Tensor:
        dtype = x.dtype
        acc = torch.double if dtype == torch.double else torch.float

        def linear(z: Tensor, name: str) -> Tensor:
            return fn.linear(z, self.weight(_ATTN + name).to(dtype))

        def ln(z: Tensor, name: str) -> Tensor:
            return fn.layer_norm(
                z,
                z.shape[-1:],
                self.weight(_INDEX + name).to(dtype),
                self.w._read(_INDEX + name + ".bias").to(dtype),
                1e-6,
            )

        # Rebuild K, V and index keys from this trajectory's inputs, independent of device paging.
        keys = x if history is None else torch.cat([history, x])
        start_pos = len(keys) - len(x)
        visible = torch.ones(len(x), len(keys), dtype=torch.bool).tril_(start_pos)
        if len(keys) > 2048:
            sparse = max(0, 2048 - start_pos)
            tail = x[sparse:]
            q = linear(ln(tail, "q_input_norm"), "indexer.wq_b").view(-1, 4, 128)
            k = ln(linear(keys, "indexer.wk"), "k_norm")
            weights = linear(tail, "indexer.weights_proj").to(acc) * 0.5
            dots = (q.to(acc) @ k.to(acc).T * 128**-0.5).relu()
            scores = (weights[:, None] @ dots).squeeze(1).masked_fill(~visible[sparse:], -torch.inf)
            out["scores"] = scores
            picks = scores.topk(2048).indices
            visible[sparse:].zero_().scatter_(1, picks, True)
        out["visible"] = visible
        q = linear(x, "wq").view(-1, 16, 256)
        k, v = linear(keys, "wk"), linear(keys, "wv")
        chunks = []
        for start in range(0, len(x), 64):
            rows = slice(start, start + 64)
            scores = (q[rows] @ k.T / 16).masked_fill(~visible[rows, None], -torch.inf)
            context = scores.softmax(-1, dtype=acc).to(dtype) @ v
            chunks.append(linear(context.flatten(1), "wo"))
        return torch.cat(chunks)

    def experts(self, x: Tensor, ids: Tensor, weights: Tensor) -> Tensor:
        if x.dtype != torch.double:
            return self.moe.experts(x, ids, weights)
        read = checkpoint_reader(ROOT)
        result = torch.zeros_like(x)
        for i in ids.unique().tolist():
            rows, ranks = torch.where(ids == i)
            key = f"{_LAYER}experts.{i}."
            hidden = x[rows] @ _matrix(read, key + "w1", 4096, 768).T
            y = _activate(hidden) @ _matrix(read, key + "w2", 768, 4096).T
            result[rows] += weights[rows, ranks, None] * y
        return result

    def forward(
        self,
        dtype: torch.dtype,
        inputs: dict[str, Tensor] | None = None,
        previous: dict[str, Tensor] | None = None,
        history: Tensor | None = None,
    ) -> dict[str, Tensor]:
        # Isolated replay seeds the mixer boundaries only. All choices are recomputed.
        assert (previous is None) == (history is None)
        if previous is None:
            embedding = self.embedding
        else:
            token = int(previous["logits"].argmax())
            embedding = self.w._read("tok_embeddings.weight", token, 1)
        out = {"embedding": embedding.to(dtype)}

        def source(name: str) -> Tensor:
            return out[name] if inputs is None else inputs[name].to(dtype)

        def norm(x: Tensor, key: str) -> Tensor:
            z = x if dtype == torch.double else x.float()
            return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-5) * self.weight(key)).to(dtype)

        def proj(x: Tensor, key: str) -> Tensor:
            return fn.linear(x, self.weight(_LAYER + key).to(dtype))

        if previous is None:
            reader = (
                self.w._read("wide_residual_readout.read_logit")
                .to(torch.double if dtype == torch.double else torch.float)
                .sigmoid()
                .reshape(3)
            )
            out["target"] = norm(reader.to(dtype) @ self.residual.to(dtype), "norm")
        else:
            out["target"] = previous["normalized"][-1:].to(dtype)
        e = out["norm_e"] = norm(out["embedding"], "mtp_norm_e")
        h = out["norm_h"] = norm(source("target"), "mtp_norm_h")
        w = self.weight("mtp_linear").to(dtype)
        acc = torch.double if dtype == torch.double else torch.float
        out["partial_e"] = fn.linear(e.to(acc), w[:, :3072].to(acc))
        out["partial_h"] = fn.linear(h.to(acc), w[:, 3072:].to(acc))
        out["linear"] = fn.linear(torch.cat([e, h], dim=1), w)
        x = source("linear")
        out["attn_input"] = norm(x, _LAYER + "attention_norm")
        out["attention"] = self.attention(source("attn_input"), out, history)
        out["post"] = x + source("attention")
        out["shortcut"] = norm(x, _LAYER + "shortcut_moe_pre_norm")
        out["shared_input"] = norm(source("post"), _LAYER + "ffn_norm")
        g = source("shortcut")
        if dtype == torch.double:
            logits = proj(g, "gate")
            prob = logits.sigmoid()
            ids = (prob + self.w._read(_LAYER + "router_biases")).topk(10).indices
            selected = prob.gather(1, ids)
            weights = 3.16 * selected / (selected.sum(1, keepdim=True) + 1e-20)
        else:
            logits, weights, ids = self.moe.gate(g)
        out.update(gate=logits, ids=ids, weights=weights)
        down = out["down"] = proj(g, "routed_expert_down_proj")
        routed = out["sum"] = self.experts(down, ids, weights)
        latent = out["latent"] = norm(routed, _LAYER + "routed_expert_norm")
        up = out["up"] = proj(latent, "routed_expert_up_proj")
        hidden = proj(source("shared_input"), "shared_experts.w1")
        act = _activate(hidden) if dtype == torch.double else self.moe.shared_experts.act_fn(hidden)
        shared = out["shared"] = proj(act, "shared_experts.w2")
        out["ffn"] = up + shared
        out["final"] = source("post") + source("ffn")
        out["normalized"] = norm(source("final"), "mtp_norm")
        out["logits"] = self.head(source("normalized")[-1:], acc)
        return out

    def head(self, x: Tensor, dtype: torch.dtype) -> Tensor:
        return torch.cat(
            [
                fn.linear(x.to(dtype), self.w._read("output.weight", start, 4096).to(dtype))
                for start in range(0, 262144, 4096)
            ],
            dim=1,
        )


def _activate(x: Tensor) -> Tensor:
    return (16 * (x / 16).tanh()).relu().square()
