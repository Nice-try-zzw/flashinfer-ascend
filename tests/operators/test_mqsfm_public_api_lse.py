"""公开 API 的可选 lse 输出验证（Ascend950 NPU）。

公开入口 ``flashinfer.mixed_quant_sparse_flash_mla(...)``：
- 默认（return_softmax_lse=False）只返回 out；
- 显式 return_softmax_lse=True 返回 (out, lse)，lse 形状 [s_q, h_q] fp32。
"""
import os

import pytest
import torch

from flashinfer.catlass_dsl.attention.mixed_quant_sparse_flash_mla import kernels as K
from tests.operators.test_key_scenarios_coverage import build_case

KERNEL_ID = "catlass_dsl/attention/mixed_quant_sparse_flash_mla/Ascend950"


def _call(api, args, options, *, want_lse, metadata=None):
    return api(
        args[0],
        ori_kv=args[1], cmp_kv=args[2],
        ori_sparse_indices=args[3], cmp_sparse_indices=args[4],
        ori_block_table=args[5], cmp_block_table=args[6],
        cu_seqlens_q=args[7], cu_seqlens_ori_kv=args[8], cu_seqlens_cmp_kv=args[9],
        seqused_q=args[10], seqused_ori_kv=args[11], seqused_cmp_kv=args[12],
        cmp_residual_kv=args[13], ori_topk_length=args[14], cmp_topk_length=args[15],
        sinks=args[16], metadata=metadata,
        return_softmax_lse=want_lse,
        **options,
    )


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
    api = flashinfer.mixed_quant_sparse_flash_mla

    # 默认：只返回 out
    out_default = _call(api, args, options, want_lse=False)
    torch.npu.synchronize()
    assert isinstance(out_default, torch.Tensor), "默认必须只返回 out（Tensor）"

    # 显式请求：返回 (out, lse)
    result = _call(api, args, options, want_lse=True)
    torch.npu.synchronize()
    assert isinstance(result, (tuple, list)) and len(result) == 2, \
        "return_softmax_lse=True 必须返回 (out, lse)"
    out, lse = result
    assert tuple(out.shape) == tuple(out_default.shape) == tuple(args[0].shape)
    assert torch.equal(out, out_default), "开关 lse 不应改变 out 数值"
    heads = int(args[0].shape[1])
    assert tuple(lse.shape) == (T, heads), f"lse {tuple(lse.shape)} != {(T, heads)}"
    assert lse.dtype == torch.float32
    assert bool(torch.isfinite(lse).all().item())


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_public_api_accepts_reserved_metadata(monkeypatch):
    """metadata 作为预留可选输入，传入后不影响数值。"""
    import flashinfer
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)
    args, options, _ = build_case(device, torch.bfloat16, 4, 64, 1, "swa", 4, 0)
    api = flashinfer.mixed_quant_sparse_flash_mla

    out_no_meta = _call(api, args, options, want_lse=True)
    reserved = torch.zeros((1024,), dtype=torch.int32, device=device)
    out_with_meta = _call(api, args, options, want_lse=True, metadata=reserved)
    torch.npu.synchronize()
    assert torch.equal(out_no_meta[0], out_with_meta[0]), "预留 metadata 不应改变输出"
    assert torch.equal(out_no_meta[1], out_with_meta[1]), "预留 metadata 不应改变 lse"
