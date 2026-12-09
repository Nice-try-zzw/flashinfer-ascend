# MLA QKV Prolog 验收

Ascend910B3 实机使用 CANN 9.3.0、Torch/TorchNPU 2.10.0 和 CATLASS v2.2.0。设备自检返回 `True 1 Ascend910B3`，该自检进程可见一张卡。最终 AOT 共构建 10 份，Ascend910B 和 Ascend910C 各 5 份。Ascend910C 仅完成交叉编译，设备精度和性能证据均来自 Ascend910B3。[构建与回放](DESIGN.md#构建与回放)

## 数值验收

AR 使用外部 `glm-image2-ar-mla-prolog-case1-samples.zip` 的真实激活、历史 K/V 和 golden 固定种子 317 生成的 BF16 权重。归档 SHA-256 为 `64e700ba17ea205ab5065385578127b830f05c42deded344247b5debdfb8083b`。DiT 用例使用已归一化的合成 BF16 输入。[回放入口](replay.py)

| 用例 | T / P | Q / K / V 相对 L2 | Q / K / V 最大绝对误差 |
| --- | --- | --- | --- |
| AR prefill | 91 / 0 | 1.589e-4 / 2.500e-5 / 4.158e-5 | 0.015625 / 0.0078125 / 0.015625 |
| AR 首步 decode | 1 / 91 | 7.521e-4 / 8.667e-5 / 2.923e-4 | 0.015625 / 0.0078125 / 0.0078125 |
| DiT 合成例 | 4096 / 163 | 1.818e-4 / 1.225e-4 / 1.396e-4 | 0.015625 / 0.015625 / 0.015625 |

两个 AR 样例在上一轮流水线优化前后的 Q/K/V 逐位一致。相对于独立 CPU golden，decode 新行 K/V 相对 L2 分别为 3.264e-4 和 2.963e-4。decode 的 91 行和 DiT 的 163 行历史 K/V 均逐位保留。最终公开入口也通过 T=128、129、255、256、1023、1024、4096 的路由及参考精度检查。

### 原生累加顺序对照

Ascend910B3、CANN 9.3.0 上，完整融合在 `T=1/83/89/91/94/97` 每种长度对比 5 组
输入和 BF16 权重。30 组 Q/K/V 均与同输入的原生拆分逐位一致。权重使用固定种子，输入
使用回放激活及合成数据。原始样本回放的 10 项精度检查通过，decode 历史 K/V 逐位一致。
1,024 次 T1 KV RMSNorm 对比有相同输入和逐位相同输出。T91 上另验证了禁用 K 轴错峰和
强一致性两种配置的 KV-A 路径。

本次 A2 专项回归通过 34 项，0 失败、0 跳过。使用 5 次活跃设备采样，Latent MIX 的
T1/T91/T4096 均值为 10.51/20.24/98.22 µs。T91 上一版同口径记录为 17.35 µs，新增
原生遍历后该阶段增加约 2.89 µs。Ascend910B 和 Ascend910C 的 Latent AOT 均已重编，
Ascend910C 的设备二进制与上一版逐字节一致。原始模型权重、完整采样和 Ascend910C
真机运行有待验证。[分块与归约](DESIGN.md#arch22-的数值对齐)

## 实机性能

短序列在同一张 910B3 上用同一 Python runner、同一 TorchNPU 环境和同样的预分配输出加载已校验的五个 AOT。各进程对每种形状记录 5 次 Level1 活跃调用。表中时间为四个设备任务的耗时和，按进程等权取均值，单位为 µs。

| ZIP 用例 | 长序列调优前 | 分块共用设备入口 | 仅 Latent 独立入口 | Latent 与 Q-B 独立入口 |
| --- | ---: | ---: | ---: | ---: |
| AR prefill，T91/P0 | 48.62 | 58.92 | 50.98 | 49.78 |
| AR decode，T1/P91 | 31.56 | 34.48 | 33.65 | 32.60 |

T91 的输入 RMSNorm、Latent MIX、Q-B、KV-B MIX 分别从 12.62 / 17.24 / 13.55 / 15.51 µs 变为 6.56 / 17.39 / 10.47 / 15.36 µs。仅替换 Latent MIX 二进制即可复现回退。共用设备入口时，短序列下的输入 RMSNorm 和 Q-B 出现取指缓存缺失。最终用静态 tiling key 为不同分块编译独立入口，T91 的输入 RMSNorm AIV 和 Q-B AIC 缺失率分别从 15.58% 和 1.32% 降到计数器显示精度下的 0。相对于共用入口，设备任务和分别降低 15.5% 和 5.5%。[Latent 实现](../../csrc/kernels/attention/mla_qkv_prolog_latent/op_kernel/latent.cpp) · [Q-B 实现](../../csrc/kernels/attention/mla_qkv_prolog/op_kernel/project.cpp)

另一张 910B3 上的最终公开入口采到四个任务，prefill/decode 的设备任务和分别为 47.23/30.64 µs。短序列的 Python stream event P50 波动高于设备任务改善量。对于预归一化的 DiT T4096/P163，同卡公开入口对照中，静态分派前后的三个设备任务耗时和分别为 410.67 和 401.36 µs，31 次 stream event 的 P50 为 1291.02 和 1285.32 µs。最终 Latent、Q-B、KV-B MIX 分别为 103.76、125.79、171.81 µs。

### 与 ZIP 小算子对照

原始 `golden.py::prolog` 可以作为小算子参考。回放工具在同卡独立采集原始 golden 和公开融合入口，按原始 Cube 任务耗时加一半 Vector 任务耗时计算目标。一次同卡对照中，启用短序列 Latent MIX 与 KV-B MIX 的版本在 T91/P0 的设备任务和为 50.67 µs，目标为 216.67 µs。T1/P91 为 33.50 µs，目标为 108.70 µs。两组均达到设备任务目标。对新构建可重新采集相同口径，结合工具单独给出的公开入口 stream P50 查看提交开销。[采集命令](DESIGN.md#构建与回放) · [对照脚本](profile_zip.py)

### Cube 与 Vector 流水

`msprof op simulator` 的指令时间轴在 KV-B MIX 的 T91/P0 上采了六组代表核，MMAD 与 AIV 算术区间有 2.316 µs 交集，计入业务搬运后为 8.189 µs。T1/P91 覆盖 20 个 AIC 和 40 个 AIV，算术交集为 0，计入业务搬运后为 5.661 µs。独立 Latent MIX 的 T1025 仿真在四个代表 AIC 和八个 AIV 上记录到 6.131 µs 的 MMAD/RMS 算术交集，三组行都能看到 FIX 就绪点。仿真时间用于分析各采样核内的并行区间，设备任务耗时采用前述 Level1 实机采集口径。[流水与同步设计](DESIGN.md#执行与分块)

## 构建与回归

先按设计页构建 AOT 和 ACLNN bridge，并导出 `FLASHINFER_AOT_PATHS`、`FLASHINFER_ACLNN_ADAPTER_PATH`。下列命令选择最终发布时实际执行的 A2 回归范围。[构建命令](DESIGN.md#构建与回放)

```bash
export FLASHINFER_OPERATOR_TEST_RELEASE="$FLASHINFER_AOT_PATHS"
export FLASHINFER_OPERATOR_TEST_ADAPTER="$FLASHINFER_ACLNN_ADAPTER_PATH"
python -B tools/run_regression.py --profile full --soc A2 \
  -k 'mla_qkv_prolog or mla_qkv_prolog_latent' \
  tests/operators/test_mla_qkv_prolog.py \
  tests/operators/test_declared_implementations.py \
  tests/packaging/test_operator_packages_real.py
```

最终版 A2 定向回归 37 项通过，0 失败、0 跳过，其中 32 项为 `real_compile`。覆盖独立 golden、公开接口与 AOT 路由、`out` 身份、非默认流、队列模式 0/1/2，以及 AOT 的缺失和损坏处理。最终组合包的全仓回归、该轮公共入口 ACLGraph capture/replay、原始训练权重下的捕获对拍和 Ascend910C 实机运行均未验证。[算子专项测试](../../tests/operators/test_mla_qkv_prolog.py) · [AOT 通用测试](../../tests/packaging/test_operator_packages_real.py)

## TP 本地头数验收

本次在 Ascend910B3 实机验证。设备自检返回 `True 1 Ascend910B3`。重新构建了
Ascend910B 和 Ascend910C 的各 5 份 AOT。A2 定向回归通过 83 项，其中 53 项为
`real_compile`，0 失败、0 跳过。原始 AR 样本包继续按 H=20 重放，10 项精度检查全部通过。

```bash
python -B tools/run_regression.py --profile full --soc A2 \
  -k 'mla_qkv_prolog' \
  tests/operators/test_mla_qkv_prolog.py \
  tests/operators/test_declared_implementations.py
python -B -m tools.mla_qkv_prolog.replay --stage both
```

每种切分覆盖两组输入。一组是 `T=1,P=91`、含 residual 的 decode，使用 64 列
RoPE 输入和预分配输出。另一组是 `T=257,P=0`、已归一化的 prefill，使用 32 列
RoPE 输入。每组都对拍独立 CPU golden 和同输入的 H=20 算子输出，历史 K/V 逐位检查。
验证脚本在 CPU 上拼接各 rank 的输出。

| TP | 每 rank H | A2 同一设备逐 rank 回归 | A2 多设备逐 rank 对拍 |
| ---: | ---: | --- | --- |
| 1 | 20 | 通过 | 单 rank 场景 |
| 2 | 10 | 通过 | 2 卡，逐位一致 |
| 4 | 5 | 通过 | 4 卡，逐位一致 |
| 5 | 4 | 通过 | 5 卡，逐位一致 |
| 10 | 2 | 逐位一致 | 待验证 |
| 20 | 1 | 逐位一致 | 待验证 |

独立 AOT 后处理和仅加载投影 AOT 的回退路径，各通过 6 种 H × 2 种 T/P 对拍。
复现实卡验证时，先按上文设置 AOT 和 ACLNN bridge 环境，再按当前可见设备编号为每个
rank 指定一张卡，例如 `python -B -m tests.operators.run_mla_qkv_prolog_tp --devices 0 1`。
本次范围为算子的 TP 切分精度，模型端通信、模型性能及 Ascend910C 实机运行待验证。
[对拍用例](../../tests/operators/test_mla_qkv_prolog.py) · [实卡验证入口](../../tests/operators/run_mla_qkv_prolog_tp.py)

## A3 Latent RMSNorm 对齐

CANN 9.3 平台探针在 Ascend910B3、Ascend910_9391 和 Ascend910_9392 均返回
ASCEND910B 枚举。结合 CANN RMSNorm 的 BF16 MergeN 选型条件，Ascend910C 的短序列与
分批路径采用和 Ascend910B 相同的归约顺序。

Ascend910B 和 Ascend910C 的 Latent AOT 均构建通过。Ascend910_9391 24 核仿真下，
T=1 和 T=129 的 BF16 midpoint 用例逐项对比 CPU golden，packed A、Q latent 和 KV latent
的最大绝对误差均为 0。T=91 随机输入的三路误差分别为 0.00390625、0.0078125 和 0.001953125。
原始 decode 捕获的完整 A3 仿真通过，历史 K/V 逐位一致。原始 prefill 的完整仿真达到
单例 60 秒上限，未生成精度结果。宿主专项通过 30 项。
A3 原生 RMSNorm 和 MatMulV2 的仿真环境缺少
相应原生算子产物，原生逐位对拍和 Ascend910C 真机验证仍待完成。

## ACLGraph 验收

Ascend910B 和 Ascend910C 的公开入口共用 `CAPTURE_SAFE` 声明和固定形状图路径，分别加载对应
SoC 的 AOT。统一声明后重新冻结并导出 A2/A3 各 5 个 AOT 包。实机回归使用 Ascend910B3、
CANN 9.3.0、TorchNPU 2.10.0，设备自检返回 `True 1 Ascend910B3`。

| 环境 | 结果 |
| --- | --- |
| 默认队列，A2 MLA 专项 | 112 项通过，0 失败、0 跳过，含 26 个图用例 |
| `TASK_QUEUE_ENABLE=0`，A2 图专项 | 26 项通过，0 失败、0 跳过 |
| Ascend910C 交叉编译和用例收集 | 5 个 AOT 包构建通过，同一组 26 个图用例可收集 |
| 此前 A2 双卡 TP2，每卡一个进程、H=10 | 32 次 rank 重放与各自 eager 逐位一致，按头拼接的 Q/K/V 与 H=20 eager 逐位一致 |
| 独立环境安装统一 A2/A3 wheel | 两个目标的图声明一致，内置 AOT 在 A2 上的 `T=1,P=91,H=4` 和 `T=257,P=0,H=10` 重放通过 |

合入算子重命名和 A3 归一化修复后，重新构建 A2/A3 各 5 个 AOT 包及 wheel。A2 默认队列
专项回归 113 项通过，0 失败、0 跳过。`TASK_QUEUE_ENABLE=0` 的 26 项图回放全部通过。

覆盖全部 6 种本地头数的 `T=1/P=91` decode 和 `T=257/P=0` prefill，另含
`H=5,T=1025,P=17` 的长 prefill。每种用例测试功能式和预分配 `out` 两种入口。
每张图原位交替更新输入、RoPE 和历史数据，清空输出后重放 4 次。结果与对应 eager Q/K/V
逐位一致，eager 输出通过独立 CPU golden 精度校验，历史 K/V 逐位保留。

```bash
python -B tools/run_regression.py --profile full --soc A2 \
  -k 'mla_qkv_prolog' tests/operators/test_mla_qkv_prolog.py \
  tests/operators/test_declared_implementations.py
TASK_QUEUE_ENABLE=0 python -B tools/run_regression.py --profile full --soc A2 \
  -k 'public_fixed_shape_graph_replay' tests/operators/test_mla_qkv_prolog.py
```

Ascend910C 实机重放使用同一个图专项入口，将 `--soc A2` 改为 `--soc A3`。Ascend910C
ACLGraph、模型端到端入图和原始训练权重对拍仍待实机验证。
[调用约束](DESIGN.md#固定形状-aclgraph) · [专项测试](../../tests/operators/test_mla_qkv_prolog.py)
