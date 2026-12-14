"""Regression: seqused_* 原地递增后的 graph replay 必须读到新长度。

约束（优化后）：
- cu 重算算子只在 capture 期录进 ACLGraph，eager 复用路径零新增设备算子；
- runner（Prepared.run）与 attention_run 命中 plan 两条路径共用 plan[4]；
- capture 内不得触发 tla.compile。
"""
import os

import pytest
import torch

from flashinfer.runtime import get_global_registry
from tests.operators.test_catlass_mqsfm import KERNEL_ID, _device_arguments_records


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_seqused_inplace_increment_replay_rebuilds_cu(monkeypatch):
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "0")
    from flashinfer.catlass_dsl.attention.mixed_quant_sparse_flash_mla_catlass import (
        kernels as K,
    )

    device = torch.device("npu", int(os.environ.get("FLASHINFER_TEST_NPU_DEVICE", "0")))
    torch.npu.set_device(device)
    runner = get_global_registry().get(KERNEL_ID).runner
    stream = torch.npu.Stream(device=device)
    with torch.npu.stream(stream):
        args, options = _device_arguments_records(device)
        prepared = runner.prepare(*args, **options)
        inner = getattr(prepared, "_inner", prepared)
        plan = inner._plan
        assert len(plan) == 5 and plan[4], "cu_replay 未挂到 launch plan"

        # eager 复用路径不得执行 cumsum 等重算小算子
        calls = [0]
        orig_cumsum = torch.cumsum

        def spy(*a, **kw):
            calls[0] += 1
            return orig_cumsum(*a, **kw)

        torch.cumsum = spy
        try:
            prepared.run()
            stream.synchronize()
        finally:
            torch.cumsum = orig_cumsum
        assert calls[0] == 0, "eager 路径仍执行了 cu 重算小算子"

        dst, used = plan[4][0]
        cu_before = dst.tolist()

        compiled = []
        orig_compile = K.tla.compile

        def compile_spy(fn, *a, **kw):
            compiled.append(getattr(fn, "__name__", str(fn)))
            return orig_compile(fn, *a, **kw)

        K.tla.compile = compile_spy
        try:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=False):
                captured = runner(*args, **options)
            stream.synchronize()
        finally:
            K.tla.compile = orig_compile
        assert not compiled, "capture 内触发了 JIT 编译"
        assert captured is prepared.output

        # 原地递增 seqused_ori_kv：tensor 对象不变（runner._matching 仍为真）
        args[11].add_(1)
        graph.replay()
        stream.synchronize()

        expect = [0]
        for value in used.tolist():
            expect.append(expect[-1] + value)
        assert dst.tolist() != cu_before, "replay 未重算 cu（仍是捕获时的长度）"
        assert dst.tolist() == expect, "replay 的 cu 与 seqused 不一致"
