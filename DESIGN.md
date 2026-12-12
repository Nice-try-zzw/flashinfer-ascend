# attention.attn_epilogue（Ascend950）设计说明

分组 attention 输出融合算子：一次 launch 完成 BF16 分组投影、MXFP8 动态量化和 MXFP8 输出投影。

```text
x[T, NG*8, 512]
  -> grouped BF16 GEMM with WoA[NG*1024, 4096]        # 无逆 RoPE、无激活量化
  -> BF16 舍入 + MXFP8 量化（group_size = 32）
  -> MXFP8 GEMM with WoB[5120, NG*1024]
  -> out[T, 5120] (BF16)
```

## 冻结信息

- 算子 ID：`attention.attn_epilogue`
- 目标 SoC：Ascend950（DAV_3510，`--npu-arch 3510`）
- DSL 版本：ascend-catlass-dsl 2.3.0（远端 zzw311 conda 环境实测版本）
- 执行模式：remote-connected
- 性能要求：requested
- merge_required: false
- 含 MMAD：是
- 包含的 matmul 阶段：`W1 / W2`
- 骨架清单：`tools/skeleton_spec.json`（W1、W2 各自独立评测）
- 交付物摘要（SHA-256）
  - `reference.py`：319603a9ba2789f0e77ee2a6b853733a7dc53f09116861caf90e1e1f6d6d17d9
  - `definition.json`：15c374af5900faeac1ef246d1f60c1f1514b241896e6a5bac12f264ea813943f
  - `workload.jsonl`：40c13ff3a7c79b76692ff04c0531117fa7a438e697f716aeb85ca3a693d6c02b
  - 主实现 `flashinfer/catlass_dsl/attention/attn_epilogue/attn_epilogue.py`：ff7776d97ebee377806035f2e5e6fe589d5b3652b11fa51a6763b6b12dd18bdd

## 全部 matmul 阶段清单

W1 / attn_epilogue.py 单 kernel 内 stage-1 / 44.4% / for g in NG: [T,4096]x[4096,1024] bf16 累加 fp32 ; W2 / attn_epilogue.py 单 kernel 内 stage-2 / 55.6% / [T,NG*1024]x[NG*1024,5120] MXFP8 累加 fp32

## 输入输出

| 参数 | 形状 | 数据类型 | 说明 |
| --- | --- | --- | --- |
| `x` | `[T, NG*8, 512]` | BF16 | 分组 attention 输出 |
| `woa` | `[NG, 1024, 4096]` 或 `[NG*1024, 4096]` | BF16 | 第一级 BF16 权重 |
| `wob` | `[5120, NG*1024]` | E4M3FN | 第二级 MXFP8 权重 |
| `descale_wob` | `[5120, NG*32]` | E8M0 | WoB 每 32 个 K lane 一个 scale |
| `out` | `[T, 5120]` | BF16 | 两级投影结果 |

## 约束

- `NG ∈ {1, 2, 8}`；`T` 为正整数，上限受显存约束。
- 输入为同设备连续 ND tensor；`woa` 接受分组与展平两种布局。
- 两级 GEMM 均沿完整归约维在 FP32 中累加，stage-1 输出先舍入到 BF16 再量化。
- 支持的 core 数：设备实际 cube 核数（当前平台 32；产品形态可为 28 / 32 / 36）。

## Reference

`reference.py::reference` 为 Torch 版 golden：分组 FP32 累加 GEMM → BF16 舍入 → MXFP8 量化
（E8M0 共享指数，E4M3 饱和）→ 分块反量化 GEMM。`definition.json` 登记 `atol=0.02, rtol=0.02`；
`tests/operators/test_attn_epilogue.py` 另外用 one-hot 稀疏权重做逐位精确校验。

## 测试与基准命令

- focused test：`python3 -m pytest tests/operators/test_attn_epilogue.py -k "sparse" -x -q`
- full test：`python3 -m pytest tests/operators/test_attn_epilogue.py -q`
- skeleton：`python3 tools/skeleton_gemm.py --cases 1536x1,768x2 --output evidence/design/skeleton.json`
- benchmark：`python3 tools/bench.py --workload workload_dev.jsonl --output <result.json>`
- profiling：`msprof op --aic-metrics=Default --replay-mode=kernel --launch-count=N ...`

运行环境（remote-connected，远端 177.31.24.1）：

```bash
source /home/z00981887/env/921pkg/cann/set_env.sh
conda activate zzw311
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export PYTHONPATH=<workspace>:/root/miniconda3/envs/zzw311/lib/python3.11/site-packages:$PYTHONPATH
env -u LD_LIBRARY_PATH <command>
```

## 性能目标（用户指定）

- MFU ≥ 80%（分母口径 432 TFLOPS，`total_flops / (432e12 * t)`）。
- `T=768, NG=2` 单次耗时 < 85 us。
- 优化不得绑定核数：28 / 32 / 36 cube 核都要可用且性能可接受。
