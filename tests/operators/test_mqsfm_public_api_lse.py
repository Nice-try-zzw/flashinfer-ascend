"""公开 API 的 lse 暴露验证（Ascend950 NPU）。

对齐 FlashMLA：公开入口
``flashinfer.mixed_quant_sparse_flash_mla_catlass(...)`` 返回 ``(out, lse)``，
lse 形状 [s_q, h_q] fp32，与主线 ops.mixed_quant_sparse_flash_mla 的
(out, lse) 契约一致。
"""
import os

import pytest
import torch

from flashinfer.catlass_dsl.attention.mixed_quant_sparse_flash_mla_catlass import kernels as K
from tests.operators.test_key_scenarios_coverage import build_case

KERNEL_ID = "catlass_dsl/attention/mixed_quant_sparse_flash_mla_catlass/Ascend950"


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("T,mode,ori_mask", [
    (4, "swa_dsa", 4),      # decode
    (65, "swa_dsa", 4),     # prefill
    (4, "swa", 0),          # draft / noncausal
])
def test_public_api_returns_out_and_lse(T, mode, ori_mask, monkeypatch):
    import flashinfer
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)
    args, options, ctx = build_case(
        device, torch.bfloat16, T, 128, 2 if mode == "swa_dsa" else 1,
        mode, ori_mask, 3 if mode == "swa_dsa" else 0)

    result = flashinfer.mixed_quant_sparse_flash_mla_catlass(
        args[0],
        ori_kv=args[1], cmp_kv=args[2],
        ori_sparse_indices=args[3], cmp_sparse_indices=args[4],
        ori_block_table=args[5], cmp_block_table=args[6],
        cu_seqlens_q=args[7], cu_seqlens_ori_kv=args[8], cu_seqlens_cmp_kv=args[9],
        seqused_q=args[10], seqused_ori_kv=args[11], seqused_cmp_kv=args[12],
        cmp_residual_kv=args[13], ori_topk_length=args[14], cmp_topk_length=args[15],
        sinks=args[16], metadata=args[17],
        **options,
    )
    torch.npu.synchronize()
    assert isinstance(result, (tuple, list)) and len(result) == 2, \
        "公开 API 必须返回 (out, lse)"
    out, lse = result
    heads = int(args[0].shape[1])
    assert tuple(out.shape) == tuple(args[0].shape)
    assert tuple(lse.shape) == (T, heads), f"lse {tuple(lse.shape)} != {(T, heads)}"
    assert lse.dtype == torch.float32
    assert bool(torch.isfinite(lse).all().item())
