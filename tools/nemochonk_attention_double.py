"""CPU FP64 reference for NemoChonk Nano's NoPE sparse multi-query attention."""

import torch


def _visible(indexer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    n = x.shape[0]
    budget = indexer.index_topk
    visible = torch.ones((n, n), device=x.device, dtype=torch.bool).tril_()
    # Until the prefix exceeds the budget, every causal key is selected.
    if n <= budget:
        return visible

    selector = indexer.selector
    keys = indexer.k_norm(indexer.wk(x))
    tail = x[budget:]
    queries = indexer.wq_b(indexer.q_norm(tail)).view(-1, indexer.n_heads, indexer.head_dim)
    weights = selector.weights_proj(tail) * indexer.n_heads**-0.5
    for start in range(0, len(tail), 64):
        rows = slice(start, start + 64)
        causal = visible[budget:][rows]
        # Keep the full key width so topk sees the same tie candidates as HF.
        dots = queries[rows] @ keys.T
        dots.mul_(selector.softmax_scale).relu_()
        scores = (weights[rows, None, :] @ dots).squeeze(1)
        scores.masked_fill_(~causal, -torch.inf)
        picks = scores.topk(budget, dim=-1).indices
        causal.zero_().scatter_(1, picks, True)
    return visible


@torch.no_grad()
def _attention(module: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Return the FP64 output projection for one unpadded causal prompt, before residual addition.

    module is a Nano Mistral5NemochonkTextAttention from Weights.load, converted
    with .double(). x is the normalized CPU FP64 input [tokens, 3072]. The result
    has the same shape and dtype. Neither input is modified. No cache is used.
    """
    if x.dtype != torch.float64:
        raise TypeError("Expected FP64 attention input")
    visible = _visible(module.indexer, x)
    keys = module.k_proj(x)
    values = module.v_proj(x)
    queries = module.q_proj(x)
    result = torch.empty_like(x)
    # One KV head and one selection per token are shared by all query heads.
    for start in range(0, len(x), 64):
        stop = min(start + 64, len(x))
        q = queries[start:stop].reshape(-1, module.head_dim)
        scores = (q @ keys[:stop].T).view(stop - start, -1, stop)
        scores.mul_(module.scaling).masked_fill_(~visible[start:stop, None, :stop], -torch.inf)
        context = scores.softmax(-1).flatten(0, 1) @ values[:stop]
        result[start:stop] = module.o_proj(context.view(stop - start, -1))
    return result
