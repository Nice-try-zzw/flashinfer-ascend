"""mqsfm 接口契约(host 侧，无需 NPU)。

覆盖本次接口调整的三条语义：
  * FlashMLA 对齐：ori_mask_mode=0 全量可见、=3 causal 时窗口参数无效（归一到 -1），
    只有 mode=4 才保留窗口边界；
  * lse 形状契约：TND / BSND 都归一到 [total_rows, heads]，与 FlashMLA [s_q,h_q] 一致；
  * 对外 API 形态：rope_head_dim / quant_mode 仍暴露（接口对齐优先），值恒为 64 / 1。

设备侧的真实 lse 数值与三场景（decode/prefill/draft）覆盖见
tests/operators/test_mqsfm_scenarios_npu.py（requires_soc Ascend950）。
"""
import inspect

import pytest

from flashinfer.catlass_dsl.attention.mixed_quant_sparse_flash_mla import kernels as K
from flashinfer.attention import catlass_mqsfm as API


def test_resolve_ori_window_mode0_ignores_window():
    """mode=0（全量可见）即便透传了窗口边界也必须归一为 -1。"""
    assert K.resolve_ori_window(0, 127, 0) == (0, -1, -1)
    assert K.resolve_ori_window(0, -1, -1) == (0, -1, -1)


def test_resolve_ori_window_mode3_ignores_window():
    """mode=3（causal）同样不吃窗口边界。"""
    assert K.resolve_ori_window(3, 127, 0) == (3, -1, -1)


def test_resolve_ori_window_mode4_keeps_window():
    """只有 mode=4（右对齐滑窗）保留并校验边界。"""
    assert K.resolve_ori_window(4, 127, 0) == (4, 127, 0)
    with pytest.raises(ValueError):
        K.resolve_ori_window(4, -1, 0)
    with pytest.raises(ValueError):
        K.resolve_ori_window(4, 127, -1)


def test_resolve_ori_window_rejects_bad_mode():
    with pytest.raises(ValueError):
        K.resolve_ori_window(1, -1, -1)


def test_normalize_mask_reuses_same_semantics():
    """host plan 的 normalize_mask 与执行入口共用同一窗口语义。"""
    assert K.normalize_mask(0, 3, 127, 0) == (0, 3, -1, -1)
    assert K.normalize_mask(4, 3, 127, 0) == (4, 3, 127, 0)


def test_lse_shape_contract_is_flat_rows_by_heads():
    """lse 分配处必须是 [total_rows, heads]，不再带长度为 1 的 batch 维。"""
    src = inspect.getsource(K.attention_run)
    assert "lse_shape = (total_rows, heads)" in src
    assert "(1, total_rows, heads)" not in src
    assert "(batch, 1, s1_len, heads)" not in src


def test_flashmla_aligned_options_still_exposed():
    """接口对齐优先：rope_head_dim / quant_mode 仍是对外参数。"""
    params = inspect.signature(API.mixed_quant_sparse_flash_mla).parameters
    assert "rope_head_dim" in params
    assert "quant_mode" in params
    assert params["rope_head_dim"].default == 64
    assert params["quant_mode"].default == 1


def test_metadata_reserved_optional_and_lse_flag():
    """metadata 作为预留可选输入保留（CATLASS 不消费）；lse 默认关闭。"""
    params = inspect.signature(API.mixed_quant_sparse_flash_mla).parameters
    assert "metadata" in params
    assert params["metadata"].default is None
    assert "return_softmax_lse" in params
    assert params["return_softmax_lse"].default is False
    src = inspect.getsource(API.mixed_quant_sparse_flash_mla)
    assert "metadata," in src
    assert "return_softmax_lse" in src


def test_adapter_forwards_window_only_for_mode4():
    """adapter 源码里窗口透传受 ori_mask_mode==4 保护。"""
    import os
    adapter_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
        "..", "..", "mqsfm_catlass_adapter.py",
    )
    # 测试位于仓库 tests/operators 下；adapter 在使用时由集成侧提供，
    # 这里只检查同目录副本（若存在）。
    candidates = [
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "mqsfm_catlass_adapter.py")),
        "/d/code/agent-work/fix-pr46/mqsfm_catlass_adapter.py",
    ]
    for path in candidates:
        if os.path.exists(path):
            src = open(path, encoding="utf-8").read()
            assert "if ori_mask_mode == 4:" in src
            return
    pytest.skip("adapter 文件不在测试环境内")
