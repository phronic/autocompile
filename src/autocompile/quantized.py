"""Eager PyTorch math for block-scaled weights; no packed copy of the model."""

import torch
from torch.nn import functional as F


def _to_fnuz_(weight, scale):
    """Rebase owned E4M3FN storage for native MI300 loads, without requantizing."""
    if weight.dtype != torch.float8_e4m3fn or scale.abs().amax().item() > torch.finfo(scale.dtype).max / 2:
        return weight, scale
    # Finite FN codes are twice as large as FNUZ with the same bits.
    # Clear FN's negative zero before mapping both FN NaNs to FNUZ NaN.
    bits = weight.view(torch.uint8)
    bits.masked_fill_(bits == 128, 0)
    bits.masked_fill_((bits & 127) == 127, 128)
    return bits.view(torch.float8_e4m3fnuz), scale.mul_(2)


def fp8_linear(x, weight, scale, block_n=128, block_k=128):
    """BF16 projection with a row-major FP8 weight and FP32 block scales."""
    n, k = weight.shape
    if block_n != 1:
        scale = scale.repeat_interleave(block_n, 0)[:n]
    blocks = weight.float().view(n, k // block_k, block_k)
    return F.linear(x, (blocks * scale.unsqueeze(-1)).view(n, k).to(x.dtype))


def _unpack(packed, scale):
    # OCP MXFP4: the first value occupies the low nibble. Exponent code 0
    # means 2**-127 (not zero); all-ones is reserved for NaN.
    values = packed.new_tensor([0., .5, 1., 1.5, 2., 3., 4., 6.,
                                -0., -.5, -1., -1.5, -2., -3., -4., -6.], dtype=torch.float32)
    indices = torch.stack((packed & 15, packed >> 4), -1).int()
    blocks = values[indices].reshape(*scale.shape, 32)
    multipliers = torch.exp2(scale.float() - 127).masked_fill(scale == 255, float('nan'))
    return (blocks * multipliers.unsqueeze(-1)).flatten(-2).bfloat16()


@torch.compiler.allow_in_graph
def mxfp4_linear(x, weight, scale, indices):
    """Apply each selected E2M1 matrix to a token or a per-route activation.

    ``indices`` is [tokens, routes], in [0, experts). ``x`` is BF16 with
    shape [tokens, K] or [tokens, routes, K]. Weights are [experts, N, K/2]
    packed bytes, scales are [experts, N, K/32] E8M0 bytes. Only this codec is
    opaque to Dynamo; routing, gating and combining remain PyTorch operators.
    """
    rows, routes = indices.shape
    if x.ndim == 2:
        x = x.unsqueeze(1).expand(rows, routes, -1)
    # Bound temporary memory even for prefill. Never dequantize the bank.
    chunk = max(1, (1 << 26) // (weight.size(1) * x.size(-1)))
    pieces = []
    for a, ids in zip(x.flatten(0, 1).split(chunk), indices.flatten().split(chunk)):
        w = _unpack(weight.index_select(0, ids), scale.index_select(0, ids))
        pieces.append(torch.bmm(w, a.unsqueeze(-1)))
    return torch.cat(pieces).view(rows, routes, -1)


def mxfp4_moe(x, router, correction, gate_up, gu_scale, down, down_scale, top):
    """Sigmoid top-k routed experts. The correction affects selection only."""
    scores = F.linear(x.float(), router.float()).sigmoid()
    indices = (scores + correction).topk(top, dim=-1).indices
    selected = scores.gather(-1, indices)
    probs = selected / (selected.sum(-1, keepdim=True) + 1e-20)
    gate, up = mxfp4_linear(x, gate_up, gu_scale, indices).chunk(2, -1)
    branch = mxfp4_linear(F.silu(gate) * up, down, down_scale, indices)
    return (branch.float() * probs.unsqueeze(-1)).sum(1).bfloat16()
