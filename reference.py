"""Torch reference for attention.attn_epilogue on Ascend950.

Semantics (grouped BF16 GEMM -> MXFP8 quantization -> MXFP8 GEMM):

    y[t, g*1024 + n] = sum_k x[t, g*4096 + k] * woa[g*1024 + n, k]      (BF16, FP32 accum)
    yq, ysc          = quantize_mxfp8(y, group_size=32)
    out[t, j]        = sum_k dequant(yq, ysc)[t, k] * wob[j, k] * descale[j, k // 32]
    out              = cast_bf16(out)

Both GEMMs accumulate in FP32. The first GEMM rounds its result to BF16 before
quantization, matching the operator contract.
"""

import torch

HEADS_PER_GROUP = 8
HEAD_DIM = 512
N1 = 1024
N2 = 5120
MX = 32


def quantize_mxfp8(y):
    """Return (payload_e4m3, e8m0-style FP32 scale) with saturating casts."""
    groups = y.float().reshape(*y.shape[:-1], y.shape[-1] // MX, MX)
    amax = groups.abs().amax(dim=-1)
    exponent = torch.frexp(amax).exponent - 1
    scale = torch.exp2((exponent - 8).float())
    scale = torch.where(amax == 0, torch.ones_like(scale), scale)
    payload = (groups / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return payload, scale


def reference(x, woa, wob, descale_wob):
    t, heads, head_dim = x.shape
    ng = heads // HEADS_PER_GROUP
    k1 = HEAD_DIM * HEADS_PER_GROUP
    k2 = ng * N1
    woa2 = woa.reshape(k2, k1)

    xg = x.reshape(t, ng, k1).float()
    y = torch.empty((t, k2), dtype=torch.float32, device=x.device)
    for group in range(ng):
        weight = woa2[group * N1:(group + 1) * N1].float()
        y[:, group * N1:(group + 1) * N1] = torch.matmul(xg[:, group, :], weight.t())
    y = y.to(torch.bfloat16)

    payload, scale = quantize_mxfp8(y)
    deq = (payload.float() * scale.unsqueeze(-1)).reshape(t, k2)
    wob_f = wob.to(torch.float32)
    # E8M0 stores the biased exponent only; torch's dtype conversion is not
    # guaranteed to expand it, so decode 2**(v - 127) explicitly.
    raw = descale_wob.view(torch.uint8).view(N2, k2 // MX)
    dsc = torch.exp2(raw.to(torch.float64).to(torch.float32) - 127.0)

    out = torch.zeros((t, N2), dtype=torch.float32, device=x.device)
    for chunk in range(k2 // MX):
        lo = chunk * MX
        hi = lo + MX
        out += torch.matmul(deq[:, lo:hi], wob_f[:, lo:hi].t()) * dsc[:, chunk].unsqueeze(0)
    return out.to(torch.bfloat16)
