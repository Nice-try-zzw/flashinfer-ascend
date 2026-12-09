# MLA QKV Prolog

目标为 Ascend910B 与 Ascend910C，Cube kernel 使用 CATLASS Ascend C `Arch::AtlasA2`，
输入、归一化 latent 和输出为 BF16。支持 TP 头分片，每次调用处理当前 rank 的 Q/K/V。
Ascend910B3 已实机验证，Ascend910C 已完成交叉编译。
调用入口和边界见
[Attention 接口](../../docs/operators/attention.md#mla-qkv-prolog)。

## 样本与计算边界

回放 `glm-image2-ar-mla-prolog-case1-samples.zip` 中 decoder block 1 的真实激活，样本为 TP1（H=20）。
回放器校验样本文件摘要，并以样本 `golden.py` 的计算顺序独立在 CPU 上生成期望输出。

| 场景 | T / P | RoPE cos、sin | 输出 Q / K / V |
| --- | --- | --- | --- |
| Prefill | 91 / 0 | 各 [91,32] | 各 [91,20,256] |
| 首步 decode | 1 / 91 | 各 [1,64] | [1,20,256] / [92,20,256] / [92,20,256] |

两路 A 权重按出通道拼接，样本的 KV-B 使用原始 `kv_b_proj[8960,512]`。Q、KV latent 分别按
768 和 512 维归一化。Q 和 K 的 64 维尾部按相邻偶奇维以 FP32 旋转，回写 BF16。
输入 RMSNorm 在乘 gamma 前舍入为 BF16，latent RMSNorm 在乘 gamma 后舍入。
已有 K/V 按 BF16 原样复制到输出头部。样本的 decode position=91 与历史长度一致。
输出只覆盖有效的 92 行，样本的物理缓存容量 4163 由调用方管理。

从样本提供方取得归档并将其路径传给 `--archive`。回放用真实激活、已有 K/V 和 golden 固定种子
317 的 BF16 权重。若有相同层的原始权重，可通过 `--model-weights` 与捕获的 FA 输入比对。
精度阈值为相对 L2 ≤ 0.01、余弦 ≥ 0.9999、最大绝对误差 ≤ max(0.03×参考峰值, 1e-5)。
decode 新增的 K、V 行独立检查，历史行做逐位比较。

### TP 本地头数

每次 Prolog 调用在一个 rank 的 NPU 上执行。对于总计 20 个头的均匀 TP 切分，
第 `rank` 份投影和缓存使用头区间 `[rank*H,(rank+1)*H)`。

| TP 宽度 | 每 rank H | Q-B 权重 | KV-B 权重 |
| ---: | ---: | --- | --- |
| 1 | 20 | `[5120,768]` | `[8960,512]` |
| 2 | 10 | `[2560,768]` | `[4480,512]` |
| 4 | 5 | `[1280,768]` | `[2240,512]` |
| 5 | 4 | `[1024,768]` | `[1792,512]` |
| 10 | 2 | `[512,768]` | `[896,512]` |
| 20 | 1 | `[256,768]` | `[448,512]` |

A 投影和两路归一化在各 rank 保持相同的输入和形状。共享 K RoPE 尾在每个 rank
内扩到 H 个头，本地 Q/K/V 供同一 rank 的 attention 使用。Q-B 依局部宽度分派 Cube
任务，KV-B 以每头两个 Cube tile 的方式直接写入展开的本地 K/V。独立后处理和
KV-B MIX 的 GM 行距均使用本地 H，历史行保持 BF16 位模式。跨 rank 的头拼接或
输出投影归约由模型执行。

## 执行与分块

完整 AOT 部署在调用方当前流依次提交各阶段。AR 首先在一个 AIV kernel 中完成
残差相加和 RMSNorm，在乘 gamma 前后各舍入一次到 BF16。已归一化的 DiT 输入直接进入 A 投影。

* A 投影与两路 latent RMSNorm 共用一个 AIC 搭配两个 AIV 的 MIX kernel。T≤128
  时一次发布 latent 就绪。T>128 时按行组发布 FIX 就绪，AIV 等组内所需分块齐备后
  从 [T,1344] 直接批量读取并归一化，AIC 可以开始写下一组。129≤T<512 使用每组
  256 行和 M64/N128 分块，T≥512 使用每组 512 行和 M128/N256 分块，两路 RMSNorm
  均按最多 16 行在 UB 内归约。共享 K 尾由 AIC 在 latent 行组之后计算。Host 默认按三个
  T 区间选择独立 tiling key，CANN 为每个 key 编译专用的 MIX 设备入口。
* Q-B 直接写 Q 输出。KV-B MIX 对每个头使用宽度 192 和 256 的两个有效 N 块。
  AIC 通过 Fixpipe 直接写最终 K 内容和 V。同时 AIV 在互不相交的地址上完成
  Q RoPE、共享 K RoPE 和历史 K/V 复制。T≤32 使用 M32，其余使用 M128。
  两个 MIX kernel 按 CANN 平台接口申请系统 workspace。

| Cube 阶段 | N / K | 物理 GM 形状 |
| --- | --- | --- |
| 合并 A | 1344 / 2048 | 激活 [T,2048]，权重 [1344,2048]，输出 [T,1344] |
| Q-B | H×256 / 768 | 激活 [T,768]，权重 [H×256,768]，输出 [T,H×256] |
| KV-B | H×448 / 512 | 激活 [T,512]，权重 [H×448,512]，直接写入 K/V 的新行 |

基础投影的分块为 M64、N128、L1 K256、L0 K64，使用 `MmadAtlasA2Pingpong<true>` 和
`GemmIdentityBlockSwizzle<3,0>`。当 T≥256 且宽块数足以覆盖可用 Cube 核时，Q-B 使用独立 tiling key 和 M128/N256，
保持相同的两级 K 和 swizzle。宽分块使用 384 KiB L1 双缓冲和 128 KiB FP32 L0C。基础投影 ABI 的
工作区为零。KV-B MIX 省去 [T,H×448] 的 BF16 中间结果。

实现入口见 [A 投影与 Latent RMSNorm](../../csrc/kernels/attention/mla_qkv_prolog_latent/op_kernel/latent.cpp)、
[Q-B 分块](../../csrc/kernels/attention/mla_qkv_prolog/op_kernel/project.cpp) 和
[Python 调度](../../flashinfer/ascendc/attention/mla_qkv_prolog/runner.py)。

### Arch22 的数值对齐

20 核 Ascend910B3 在 CANN 默认 K 轴遍历下，对 `T=83/89/91/94` 使用 M48×N64 的 KV-A
分块，对 `T=97` 使用 M64×N64。Q-A 与 KV-A 仍从原有权重读取并写入同一个
`[T,1344]` 缓冲。KV-A 按原生 576 列的 N 块确定四段 K512 的遍历顺序，奇数 N 块反向
遍历，各段内部按 K128 正序累加。每个 AIC 在完成自己的 latent 写回后发布一次信号，随后
可以继续写共享 RoPE 尾块。其他形状、禁用原生 K 轴错峰或启用强一致性时，使用默认的
合并投影调度。

Ascend910B 和 Ascend910C 的 latent RMSNorm 共用 MergeN 归约顺序。CANN 9.3 的平台接口把
Ascend910B3、Ascend910_9391 和 Ascend910_9392 映射到同一 ASCEND910B 平台枚举，
512 和 768 列的 BF16 输入走 MergeN。短序列与分批归约都先顺序汇总各 64 列块的同一 lane，
再做水平归约，沿用 FP32 归一化和 BF16 舍入。上述 KV-A 错峰遍历仍依据 20 核 910B3 的
MatMulV2 tiling 选择。 [Host tiling](../../csrc/kernels/attention/mla_qkv_prolog_latent/op_host/latent.cpp)

### 20 核和 24 核的负载均衡

Cube 按实际启动核数轮转领取 tile。以 T129 的 Q-B 为例，120 块分给 24 核时每核恰有 5 块，改用 23 核轮转后有些核需要处理 6 块。仿真中这类轮转重新分配了 M 尾块，Q-B 和 KV-B 的耗时均增加。Cube 分核继续采用实际可用核数，包括 T257 的 128 行 tile 路径。

24 个 AIC 和 48 个 AIV 的配置从 40 token 起按整 token 分配 RoPE。T40–47 时，每个 Vector 任务处理一个 token 的全部 20 个头，每个 token 的共享 K 尾旋转一次。以 T40 为例，RoPE 任务数从 160 降到 40。20 个 AIC 和 40 个 AIV 的配置原本就使用 40 token 阈值。[KV-B Host tiling](../../csrc/kernels/attention/mla_qkv_prolog_kv_epilogue/op_host/kv_epilogue.cpp)

## 构建与回放

从仓库根目录运行。先加载 CANN，将 `FLASHINFER_CATLASS_ROOT` 指向仓库固定版本的
CATLASS checkout，并准备 ACLNN bridge。将 `MLA_QKV_SAMPLE_ARCHIVE` 设为外部样本
归档的路径。依赖和 ACLNN bridge 构建步骤见 [编译与交付](../../docs/ascendc_aot.md)。

```bash
ids=()
for stage in mla_qkv_prolog/catlass mla_qkv_prolog_input_norm/native mla_qkv_prolog_latent/catlass \
             mla_qkv_prolog_kv_epilogue/catlass mla_qkv_prolog_postprocess/native; do
  for soc in Ascend910B Ascend910C; do
    ids+=(--kernel-id "ascendc/attention/${stage}/${soc}")
  done
done
python -B -m flashinfer.operators build "${ids[@]}" --output-dir build/mla-qkv-aot

export FLASHINFER_AOT_PATHS="$PWD/build/mla-qkv-aot"
export FLASHINFER_NPU_JIT_DISABLE=1
python -B -m tools.mla_qkv_prolog.replay \
  --archive "${MLA_QKV_SAMPLE_ARCHIVE:?Set the path to the case1 sample ZIP}" \
  --device npu:0 --benchmark --output build/mla-qkv-case1.json
```

部署时将同一 SoC 的五个包放入同一个搜索路径。仅提供基础投影包时，归一化和后处理走 CANN。
KV-B MIX 包缺失时，独立 AIV 后处理包可处理基础 KV-B 投影之后的 RoPE、拆分和历史行复制。

回放器的投影对照固定相同捕获输入、权重和预分配 Q/K/V。TorchNPU 对照使用三个
BF16 `torch.mm(out=...)`，latent 归一化与 KV 后处理分开执行。每组预热 5 次，交替测量 21 次，同时报告
NPU stream event 和含同步的 host wall 中位数。独立的 `--profile-dir` 采集设备 kernel
耗时。使用 `FLASHINFER_OPERATOR_TEST_RELEASE` 和 `FLASHINFER_OPERATOR_TEST_ADAPTER`
可在仓库 real_compile 测试里复用预编译产物。

原始 ZIP 小算子与公开融合入口的对照使用同卡 5 次预热、5 次活跃的 Level1 profiler 和
41 次交替延迟采样。输出目录需要是新的目录。

```bash
python -B -m tools.mla_qkv_prolog.profile_zip \
  --archive "${MLA_QKV_SAMPLE_ARCHIVE:?Set the path to the case1 sample ZIP}" \
  --output build/mla-qkv-case1-profile
```

运行结果见 [验证报告](RESULTS.md)。

## 固定形状 ACLGraph

Ascend910B 和 Ascend910C 的公开接口共用 `CAPTURE_SAFE` 路径。捕获使用当前 SoC 的投影、Latent MIX 和 KV-B MIX AOT，启用残差相加和输入归一化时还使用输入 RMSNorm AOT。独立后处理包用于 eager 回退。Ascend910B3 已进行实机捕获和重放，Ascend910C 已交叉编译，真机图回归待完成。

每个 rank 在图外用最终参数完成一次 eager 预热，再在该 rank 的 NPU 上 capture。图支持功能式返回和预分配 `out`。重放沿用捕获时的输入和输出地址、T/P/H、dtype、布局和 host 侧 epsilon。每次重放前可在相同地址原位更新输入、RoPE 或历史 K/V 张量的数据。形状、缓冲区绑定或标量参数改变时重新捕获。固定容量 KV 缓存若切换新行输出切片，也要为新的输出地址重新捕获。模型负责跨 rank 通信和图调度。[图测试](../../tests/operators/test_mla_qkv_prolog.py)

双卡验收采用每 rank 一个进程。进程内切换设备时，TorchNPU 的默认 capture stream 会复用首次创建的 stream。单进程管理多张卡时，为每张卡创建自己的 capture stream，并在对应设备上下文中重放。
