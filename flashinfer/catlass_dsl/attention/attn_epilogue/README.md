# AttentionEpilogue

分组 attention 输出融合 BF16 矩阵乘、MXFP8 动态量化和 MXFP8 矩阵乘的
Ascend950 CATLASS Python 算子。一次 launch 完成：

```text
x[T, NG*8, 512]
  -> grouped BF16 GEMM with WoA[NG*1024, 4096]
  -> BF16 round and MXFP8 quantize
  -> GEMM with WoB[5120, NG*1024]
  -> out[T, 5120]
```

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Atlas A3 系列产品 | × |
| Atlas A2 系列产品 | × |
| Ascend950 系列 | √ |

本算子依赖 CATLASS Python 2.3.0。在独立的算子运行环境中安装：

```bash
python -m pip install "ascend-catlass-dsl==2.3.0"
```

## 接口

```python
from flashinfer.catlass_dsl.attention.attn_epilogue.attn_epilogue import run

out = run(
    x,
    woa,
    wob,
    descale_wob,
)
```

框架注册的算子 ID 为 `attention.attn_epilogue`，后端实现 ID 为
`catlass_dsl/attention/attn_epilogue/Ascend950`。实现使用 JIT，注册为
`CAPTURE_SAFE`。

## 形状与约束

- `NG` 仅支持 1、2、8；展平 token 数 `T` 为正整数，可运行范围受设备显存约束。
- 输入均为同设备上的连续 ND tensor。
- `woa` 同时接受分组 `[NG,1024,4096]` 和展平 `[NG*1024,4096]` 两种布局。
- `descale_wob` 按每 32 个 K lane 一个 E8M0 scale 解释。

## 功能说明

```text
y = cast_bf16(mx_matmul(x, woa))
yq, yscale = quantize_mxfp8(y, group_size=32)
out = cast_bf16(mx_matmul(yq, yscale, wob, descale_wob))
```

第一级矩阵乘直接使用 BF16 激活和 BF16 WoA，不执行反 RoPE 或激活量化。
两级矩阵乘均沿完整归约维在 FP32 中累加。

## 参数说明

### 输入

| 参数 | 形状 | 数据类型 | 说明 |
| --- | --- | --- | --- |
| `x` | `[T, NG*8, 512]` | BF16 | 分组 attention 输出 |
| `woa` | `[NG, 1024, 4096]` 或 `[NG*1024, 4096]` | BF16 | 第一级 BF16 权重 |
| `wob` | `[5120, NG*1024]` | E4M3FN | 第二级 MXFP8 权重 |
| `descale_wob` | `[5120, NG*32]` | E8M0 | WoB 每 32 个 K lane 一个 scale |

### 输出

| 参数 | 形状 | 数据类型 | 说明 |
| --- | --- | --- | --- |
| `out` | `[T, 5120]` | BF16 | 第二级投影结果 |

直接调用 kernel 时每次返回新分配的输出，不与输入共享存储。

## 图模式

图录制前先用固定输入完成 prepared 创建和一次 warmup，再在调用方的
`torch.npu.graph` 中仅录制 launch：

```python
from flashinfer.catlass_dsl.attention.attn_epilogue.attn_epilogue import (
    prepare_attn_epilogue,
)

prepared = prepare_attn_epilogue(
    x, woa, wob, descale_wob
)
graph = torch.npu.NPUGraph()
with torch.npu.graph(graph, stream=capture_stream, auto_dispatch_capture=False):
    out = prepared.run()

graph.replay()
torch.npu.synchronize()
```

`prepared.run()` 复用固定输入绑定、私有 workspace、编译 artifact 和输出
存储。图重放只重新执行 device kernel，不执行 Python 侧 planning、tiling、
DLPack 绑定或 allocation。重放复用同一输入地址和输出地址；调用方可在
capture 后原地更新这些固定 tensor 的内容再 replay。

也可通过注册的 runner 使用同一计划：

```python
runner.prepare(*inputs)
with torch.npu.graph(graph):
    out = runner(*inputs)
```

图模式注册能力为 `CAPTURE_SAFE`，不需要 replay 参数更新。输入 tensor
地址、shape、dtype 和 stream 设备必须在 capture 与 replay 间保持不变。

## 执行与内存

- T=1 和短 token 场景使用窄 M tile，减少 padding 与无效计算。
- T=48 到 336 使用 32-Cube group-prefix 调度。
- T=336 到 672 使用行流水；更长的行沿用 group-prefix 调度。
- W1 panel 可在长行 activation 就绪前预取；W1 head panel 可跨 row slab 保留。
- 编译 artifact、tiling 与私有 scratch 使用有界缓存；不缓存调用方
  tensor 或其 DLPack binding。
- 行流水可能把 M padding 到固定 tile；返回结果只包含有效的 `T` 行。
- 输出始终新分配，连续调用之间不会发生输出别名。
