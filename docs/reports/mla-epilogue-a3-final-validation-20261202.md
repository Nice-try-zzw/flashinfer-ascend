> **状态：最终验证**——以下结果仅对应最终提交实现；功能与性能对照均使用同输入、同协议的未融合小算子链。

## 1. 关联与背景

**MlaEpilogue** 是 MLA（Multi-head Latent Attention）decode 阶段的尾部融合算子，将部分 RoPE、8 批 GEMM 和一次 B 转置 GEMM 融合为一次调用，减少原四算子链中的 TensorMove 整块拷贝及 kernel 间衔接开销。

本 PR 将该算子按 FlashInfer 的 schema / Ascend C v2 框架接入，目标平台为 **Atlas A3（Ascend910C / dav-2201）**。源实现来自 CANN ops-transformer PR [#15819](https://gitcode.com/cann/ops-transformer/pull/15819)，源提交为 `c7eeacdfc34f9e8ce984222aa5acce64799655c0`；本 PR 不是直接 cherry-pick，而是保留核心计算实现并完成框架适配。

- **公共语义**：`attention.mla_epilogue`
- **接口**：`x[S,1,64,512]`、`cos/sin[S,1,1,64]`、`w1[8,4096,1024]`、`w2[5120,8192]`，输出 `y[S,5120]`
- **支持范围**：`S ∈ [1,131072]`，ND 连续布局；`x/w1/w2/y` 为 BF16，`cos/sin` 为 FP32
- **计算语义**：每个 head 的最后 64 维执行 interleave RoPE，随后执行 8 批 GEMM1 和 B 转置 GEMM2；中间累加使用 FP32，RoPE 与 GEMM1 输出以 `CAST_RINT` 舍入到 BF16
- **确定性**：固定 K 维累加顺序，不使用 Split-K 或 AtomicAdd

## 2. 实现概览

- **公共定义**：新增 `OperatorDefinition`，声明输入输出、shape/dtype 约束、输出元数据和 MLA attention 语义。
- **原生声明**：新增 `AscendCImplementation`，仅声明 `Ascend910C` target；通过 `NativeBinding` 固定 `x, cos, sin, w1, w2, y` 的参数顺序、dtype 和 shape。
- **runner**：复用标准 `package_tensor_runner`，由框架负责 workspace、executor、当前 stream 和原生调用生命周期。
- **设备实现**：arch22 单 MIX kernel，AIC:AIV = 1:2；AIV 执行 RoPE 和设备内布局转换，AIC 执行两段 Matmul；阶段间使用 `SyncAll<true>()` 与 pair-local cross-core flag。
- **host/tiling**：保留原 infershape 和动态 workspace 公式，按 S=131072 声明并复核 workspace 上界。
- **框架适配**：OpDef 使用 `FI_COMPUTE_UNIT`，统一 `FiMlaEpilogue`、`fi_mla_epilogue` 和 `TilingMlaEpilogue` 注册入口；ACLNN 适配和 ABI 校验由框架生成，不搬入手写 `op_api`。
- **独立 golden**：基础 ST 保留稀疏权重路径，商用 L0 使用稠密固定种子权重和完整 FP64 `einsum + matmul` 参考；目标 runner 或厂商链不作为 golden。

### 2.1 当前优化实现

- **RoPE 行主任务化**：每个 AIV 一次处理完整一行，cos/sin 每行只加载一次；保持 group/head/d 顺序、FP32 中间计算和 BF16 `CAST_RINT`。
- **内部 c 改 NZ**：GEMM1 直接写 NZ workspace，GEMM2 直接读 NZ；保持 paddedM 物理布局，调用方仍为 ND。
- **GEMM2 分核与流水**：22×N224 + 2×N96 repartition、K panel 256、L1B stages 3，并使用 Rotate11 平衡 mode2/mode3。
- **设备内权重转换**：S≥481 启用 W1-only，S≥16385 启用 full-NZ；采用 per-AIC-pair private ND→NZ，不跨调用缓存、不要求外部预打包。
- **mode3 重叠**：AIC 在 AIV RoPE 期间自转换本核 W1 panel；仅 x/cos/sin 读路径使用既有 L2 策略。
- **小 S M128 门控**：large-ND 的选择由 `S>128` 调整为 `S>96`，只影响 S=97–128。
- **event-ID 修复**：CATLASS unit-flag 分支的 `l0CEventList[0]` 由 `UnitFlagEventInitBlock` 初始化为 0，消除 MTE1_M 使用未初始化 event ID 的未定义行为；不修改外部 CATLASS 或 ABI。
- **不包含外部 NZ dual / host prepare 和 OPT-LAYOUT-V5**：这些需要调用方改动或依赖不同布局语义。

## 3. 通用前置

### 3.1 硬件与构建环境

- 设备：Ascend 910_9382（Atlas A3），24 AIC + 48 AIV / die，主要验证使用 device 2。
- CANN：9.2.0。
- torch：2.10.0+cpu；torch_npu：2.10.0。
- CATLASS：v2.2.0，`6c0a3242b2effd861ac91aab1999f2226b643614`。
- 构建目标：`ascendc/attention/mla_epilogue/native/Ascend910C`。

### 3.2 精度契约

- RoPE 与两段 GEMM 使用 FP32 中间计算，RoPE 和 GEMM1 输出以 `CAST_RINT` 舍入到 BF16。
- BF16 验收判据：`rtol = atol = 1.5625e-2`、`matched_ratio ≥ 0.99`、`max_abs_error ≤ 1.0`。
- `x` 保持只读；同一输入多次调用结果逐位一致。
- workspace 尾部哨兵不得被改写，输入不可变性和输出有限性纳入 ST 检查。

### 3.3 最终构建与实现一致性

- 最终 spec：`963df47d4bd0a916baf5c755cda708496dcc334287349defc0a1726f80395809`。
- kernel SHA256：`6a665fc2dad202827369c43d865083d80590a9140e268721c1f1ef0c4b52ee46`。
- op-package SHA256：`6a6ef20b1e3264dc9a06a39a8132d328773f8402cd771a00a22ba8cec0007df1`。
- fresh generate / check / build 和 manifest 校验均通过；最终补丁已在干净父提交 worktree 独立应用，源码逐字节一致。

## 4. 变更范围与不含范围

相对同步基线 `f2dbc1e`，本 PR 当前共修改 **23 个文件，2284 insertions / 8 deletions**（submodule 内部不计）：

- 新增 `flashinfer/operators/attention/mla_epilogue/`：公共定义和独立 cases。
- 新增 `flashinfer/ascendc/attention/mla_epilogue/`：实现声明和标准 runner。
- 新增 `csrc/kernels/attention/mla_epilogue/`：OpDef、infershape、arch22 tiling、kernel 及 CMake hooks。
- 更新 production inventory、精确测试断言和 `THIRD_PARTY_NOTICES.md`，未放宽集合或数量检查。
- 最终优化增量修改 6 个既有产品文件，并新增 `mla_epilogue_catlass_unit_flag_event_fix.h`；验证报告单独位于 `docs/reports/mla-epilogue-a3-final-validation-20261202.md`。

**明确不包含**：

- 不改变公共输入输出语义、K 顺序、FP32 累加或 BF16 舍入方式。
- 不搬入 ops-transformer 的手写 `op_api`、独立工程构建脚本或临时报告。
- 不包含图 capture/replay 能力声明；保持 `NOT_CAPTURABLE`，仅验证拒绝路径。
- 不包含外部 NZ dual / host prepare、跨调用权重缓存或 OPT-LAYOUT-V5。
- 不运行 S=1M。

## 5. 最新验证结果

在本文覆盖的合法输入、值域和调用规模下，最终实现相对未融合小算子链未发现新增功能正确性问题。以下只列最终实现对应的结果；各套件不合并成单一总 PASS：

| 验证项 | 最终结果 |
|---|---|
| 商用 L0 主验证 | **5000/5000 shapes、250,000 次融合调用、127,948,800 个采样点**；50 次/例全输出逐位确定 |
| 统计复检 | 6 个初始双标杆离群 shape 均完成 1000-seed 复检；双方均满足功能容差，ErrorCount=0 |
| C++ ST 正向 | **52/52 PASS**（全部 L0/L1，含 S=131071/131072），sentinel 和输入不可变通过 |
| C++ ST raw ACL 负例 | **20/20 可执行负例均以预期错误码通过**；1 个负维度 descriptor 无法创建，保持未验证 |
| 公共入口负例 | **20/20 可执行负例均在设备前拒绝**；真实 NPU 非连续输入也明确拒绝 |
| mssanitizer | 有效插桩下普通及 memcheck/racecheck/initcheck/synccheck 数值校验均 REAL_PASS；最终实现 S=96 initcheck **No error detected** |
| 特殊值 | **80/80 PASS**，240 次融合调用 |
| ATK native | 31/31 执行成功；30 个 MARE 失败由相同输入的未融合链 30/30 复现，不是融合新增 |
| ATK mixed | **31/31 执行与精度通过** |

CATLASS unit-flag 的 `l0CEventList[0]` 由最终实现的 `UnitFlagEventInitBlock` 初始化，不修改外部 CATLASS 或 ABI。其余 sanitizer 诊断属于同 PIPE_V 潜在依赖、通用 FFTS 寄存器、冗余 wait 和 padding/无效 M 行跟踪；fresh workspace 下有效输出逐位一致，未观察到诊断影响有效输出。

**当前提交未额外执行仓级 full / real_compile**；这里不把独立 fresh AOT 构建冒充仓级全量构建。

## 6. 最新性能结果

### 6.1 最终实现 vs 同路径小算子链（cold-L2）

仅展示最终实现与未融合链的同输入结果。每个 S 3 轮，单 shape 单元执行全机 strict-idle3 和 after-check，只聚合有效单元；下表为原始三轮 CSV 重算的中位数。最终 raw ACL 前置校验只增加 host 检查，device kernel 与实测实现逐字节相同，不冒充新的 kernel 性能测量。

| S | 小算子链(us) | 最终实现(us) | 链/最终 |
|---:|---:|---:|---:|
| 1 | 129.965 | 150.426 | 0.8640 |
| 70 | 175.327 | 161.006 | 1.0889 |
| 96 | 170.607 | 161.266 | 1.0579 |
| 100 | 185.407 | 167.267 | 1.1085 |
| 102 | 186.027 | 171.447 | 1.0850 |
| 128 | 180.907 | 168.367 | 1.0745 |
| 150 | 275.211 | 203.268 | 1.3539 |
| 229 | 265.411 | 249.010 | 1.0659 |
| 384 | 390.436 | 348.654 | 1.1198 |
| 481 | 478.739 | 429.937 | 1.1135 |
| 482 | 481.479 | 429.497 | 1.1210 |
| 512 | 482.099 | 433.457 | 1.1122 |
| 768 | 527.641 | 578.703 | 0.9118 |
| 1024 | 798.592 | 731.309 | 1.0920 |
| 1536 | 945.038 | 1017.621 | 0.9287 |
| 2048 | 1263.791 | 1313.513 | 0.9621 |
| 2304 | 1391.976 | 1460.778 | 0.9529 |
| 2560 | 1796.972 | 1593.044 | 1.1280 |
| 4095 | 2545.382 | 2515.801 | 1.0118 |
| 4096 | 2447.778 | 2496.940 | 0.9803 |
| 8190 | 5134.085 | 4938.237 | 1.0397 |
| 8191 | 5123.725 | 4927.517 | 1.0398 |
| 8192 | 5020.601 | 4929.717 | 1.0184 |
| 9216 | 5582.963 | 5584.604 | 0.9997 |
| 10239 | 6470.659 | 6138.306 | 1.0541 |
| 10240 | 6328.633 | 6142.726 | 1.0303 |
| 12288 | 7504.860 | 7366.615 | 1.0188 |
| 16384 | 10197.108 | 9720.789 | 1.0490 |
| 16385 | 10186.008 | 9826.553 | 1.0366 |
| 24576 | 15350.114 | 14478.260 | 1.0602 |
| 32768 | 20779.210 | 19150.285 | 1.0851 |
| 32769 | 20805.073 | 19193.969 | 1.0839 |
| 65536 | 42127.267 | 39159.965 | 1.0758 |
| 131071 | 86726.269 | 79094.164 | 1.0965 |
| 131072 | 84704.852 | 79037.047 | 1.0717 |

### 6.2 汇总

- 几何平均 **链/最终实现 = 1.051056×**，最终实现相对未融合链整体约快 **5.11%**。
- 最终实现相对链 **28 个 shape 更快、7 个较慢**；慢点为 S=1/768/1536/2048/2304/4096/9216。
- 按整体收益评价，不以每个 S 必须 >1.0 为硬门槛；上述局部回退不隐藏。

## 7. 已知限制与风险

1. **当前提交未额外执行仓级 full / real_compile**；最终独立 AOT 构建和实机结果不冒充仓级全量构建。
2. **Sanitizer 数值校验通过**，但零报告不作为结论；残余结构化诊断未观察到影响有效输出，原始日志保留。
3. **性能局部回退**：S=1/768/1536/2048/2304/4096/9216 慢于同路径链；整体收益与局部回退分开披露。
4. 不运行 S=1M；不操作外部 NPU 进程，外部污染和无效 attempt 不纳入统计。

## 8. 证据索引

| 交付件 | 路径 / 值 |
|---|---|
| 最终代码提交 | `5ce8dd7eb755c0b58e314fe93d9d0f63ecf12970` |
| 源实现 | CANN ops-transformer PR #15819，`c7eeacdfc34f9e8ce984222aa5acce64799655c0` |
| 最终 spec | `963df47d4bd0a916baf5c755cda708496dcc334287349defc0a1726f80395809` |
| 仓内验证报告 | `docs/reports/mla-epilogue-a3-final-validation-20261202.md` |
| 商用 L0 原始证据 | `FINAL_L0_20261201.tar.gz`，SHA256 `cac343fbe9ccdf05b2b249829d44c46dc161d127e4118bc48a2616b0335a6418` |
| 补充 ST / 特殊值 / ATK 证据 | `FINAL_SUPPLEMENTAL_20261201.tar.gz`，SHA256 `ac2f45d361a6e847b4b2af9a13267f969aeded99df220640af828e0939be287a` |
| 35-shape cold-L2 证据 | `FINAL_COLD_L2_20261202.tar.gz`，SHA256 `4989f697ccad953b7cde37523a47e7fd84149ecb3a6995785b2e449ff35e947c` |

验证报告随仓提交；大规模原始日志和 op-package 保留在独立哈希归档中。

## 类型标签

- [ ] 🐛 Bug修复
- [x] ✨ 新特性
- [x] ⚡ 性能优化
- [ ] ♻️ 重构
- [ ] 🧪 测试
- [ ] 📦 构建/CI
- [ ] 🔧 配置变更
- [ ] 📝 文档更新
- [ ] ⬆️ 依赖升级
- [ ] 🔒 安全修复
- [ ] 🧹 代码清理
- [ ] ❓ 其他，请描述：
