# MlaEpilogue

MLA（Multi-head Latent Attention）decode 阶段的尾部融合算子。一次 launch 对每个
head 的最后 64 维执行 interleave partial RoPE，随后完成 8 批 GEMM 和一次 B 转置
GEMM，减少独立小算子链中的中间 TensorMove 和 kernel 间衔接开销。

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Atlas A3 系列产品 | √ |
| Atlas A2 系列产品 | × |
| Ascend950 系列 | × |

## 接口

```python
from flashinfer.attention import mla_epilogue

y = mla_epilogue(
    x, cos, sin, w1, w2,
    *,
    out=None,
    backend=None,
    kernel_id=None,
)
```

## 形状与约束

- 固定维度：

  - `HEAD_NUM = 64`
  - `HEAD_DIM = 512`
  - `ROPE_DIM = 64`
  - `GROUP_NUM = 8`
  - `HEADS_PER_GROUP = 8`
  - `GEMM1_K = 4096`
  - `GEMM1_N = 1024`
  - `GEMM2_K = 8192`
  - `OUT_DIM = 5120`

- `S` 为动态轴，`1 ≤ S ≤ 131072`，支持任意整数，包括非 16 对齐的取值。
- 输入和输出均为连续 ND Tensor；`x/w1/w2/y` 为 BF16，`cos/sin` 为 FP32。
- 矩阵乘使用 FP32 累加和固定 K 维累加顺序，不使用 Split-K 或 AtomicAdd。
- 当前实现为 `NOT_CAPTURABLE`，不支持图 capture/replay。

## 功能说明

伪代码如下：

```text
mla_epilogue(x, cos, sin, w1, w2):
    # 仅最后 64 维做 interleave RoPE，cos/sin 在 head 维广播。
    rope = partial_rope_interleave_fp32(x, cos, sin)
    a = rope.to(bf16, CAST_RINT).reshape(S, 8, 4096)

    # 每个 batch 处理连续的 8 个 head。
    for g in range(8):
        c[:, g, :] = gemm_fp32(a[:, g, :], w1[g])  # [S,4096] @ [4096,1024]

    c = c.to(bf16, CAST_RINT).reshape(S, 8192)
    y = gemm_fp32(c, w2.T)                        # [S,8192] @ [8192,5120]
    return y.to(bf16, CAST_RINT)
```

## 参数说明

### 输入

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `x` | `[S, 1, 64, 512]` | BF16 | ND | 隐状态；每个 head 的 `[448,512)` 切片执行 RoPE，其余维度原样保留 |
| `cos` | `[S, 1, 1, 64]` | FP32 | ND | RoPE 余弦系数，在 head 维广播 |
| `sin` | `[S, 1, 1, 64]` | FP32 | ND | RoPE 正弦系数，在 head 维广播 |
| `w1` | `[8, 4096, 1024]` | BF16 | ND | 第一段 8 批 GEMM 权重，batch `g` 对应连续的 8 个 head |
| `w2` | `[5120, 8192]` | BF16 | ND | 第二段 GEMM 权重，按 B 转置使用 |

### 输出

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `y` | `[S, 5120]` | BF16 | ND | 融合计算结果；如提供 `out`，直接写入并返回该 Tensor |

### 属性

本算子没有语义属性。RoPE 模式固定为 `interleave`，RoPE 区间固定为 `[448,512)`。

公共入口的 `out`、`backend` 和 `kernel_id` 均为 keyword-only 可选参数。`out` 如提供，
必须为 `[S,5120]` 的 BF16 连续 ND Tensor，且不得与输入重叠。
