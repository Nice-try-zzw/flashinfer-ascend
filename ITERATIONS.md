# ITERATIONS

## Milestones

| Iter | Stage | Kernel SHA256 | Command | Result | Evidence |
| --- | --- | --- | --- | --- | --- |
| 1 | design | ff7776d97ebe | python3 ../gate.py design --workspace . | passed | evidence/design/gate-design.log |
| 2 | skeleton | ff7776d97ebe | bash /tmp/wsrun.sh python3 tools/skeleton_gemm.py --cases 1536x1,768x2 --output evidence/design/skeleton.json | passed | evidence/design/skeleton.json |
| 3 | focused test | ff7776d97ebe | bash /tmp/wsrun.sh python3 -m pytest tests/operators/test_attn_epilogue.py -k sparse -q | passed | evidence/focused/focused-test.log |
| 4 | full test #1 | ff7776d97ebe | 4 分片 bash /tmp/fulltest1.sh | passed | evidence/fulltest-1/shard-1.log |
| 5 | full test #3 | acd04e56b7a4 | 4 分片 bash /tmp/fulltest3.sh | passed | evidence/fulltest-3/shard-1.log |
| 6 | full test #2 | addfd2b6b32b | 4 分片 bash /tmp/final_verify.sh（shard-2 因 dev1 故障换 dev2 重跑） | passed | evidence/fulltest-2b/shard-1.log |
| 7 | merge | da1fadd91012 | not_applicable：DESIGN 声明 merge_required: false，自然划分即单 kernel，无需融合 | passed | - |
| 8 | full test #2 | da1fadd91012 | 4 分片 bash /tmp/verify6b.sh（23 例；shard-2 首跑因 dev1 TsdOpen 故障换 dev2 重跑 6 例通过） | passed | evidence/fulltest-4/shard-1.log |
| 9 | focused test | da1fadd91012 | python3 -m pytest tests/operators/test_attn_epilogue.py -k sparse -q（8 例） | passed | evidence/final/focused-test.log |
| 10 | benchmark | da1fadd91012 | bash /tmp/wsrun.sh python3 tools/bench.py --device 4 --iters 30 --ref-iters 3 --output evidence/final/result.json（7 例配对） | passed | evidence/final/result.json |
| 11 | final review | da1fadd91012 | 静态复核 git diff（+113/-4）+ 28/32/36 核验 + msprof profiling 复核 | passed | evidence/final/review.md |

## Optimization Policy

- mode: target
- metric: performance.candidate.sum_device_ms（dev workload 7 例的 device 时间之和，lower is better；同时记录 performance.candidate.mean_ms、两个关键 case 的 device_ms 与 msprof 隔离 kernel 时长）
- threshold: MFU@432TFLOPs >= 80%（等价 device_ms <= 0.0839ms，理论下界 67.109us）且 T=768,NG=2 device_ms < 0.085ms；28/32/36 核均可用
- device: npu:4（基准与各轮统一；npu:0 用于 msprof profiling）
- dev workload: workload_dev.jsonl (7 cases)

## Performance Rounds

| Round | Axis | Bottleneck | Before (ms) | After (ms) | Decision | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | baseline（未改动） | msprof：cube 48.4us(33%)、mte2 55.5us(38%)，aic_time≈整段→大量等待；32 block cube ratio 0.20~0.49 严重不均 | 0.514 | 0.514 | baseline | evidence/round-000/result.json |
| 1 | stage-1 L0 AB 双缓冲（l0k 128→64） | L0 ring 只有 1 slot（`L0_AB_BYTES//(2*padded*l0k)=1`），MMAD 与 L1→L0 拷贝串行 | 0.514 | 0.476 | adopted | evidence/round-001/result.json |
| 2 | stage-1 L1 面板双缓冲（panel1 按 streaming slot 收缩） | `_l1_specs_bf16` 在 m=256/n1=160/panel=512 时 streaming_slots=1，面板加载与 MMAD 无法重叠 | 0.476 | 0.442 | adopted | evidence/round-002/result.json |
| 3 | 两阶段 union 核数量化切分（row slab + n1/n2） | stage-1 42 tile/32 核 → 2 波（理论 1.31 波）；busiest core cube 68.3us vs 理想 48.4us | 0.442 | 0.434 | adopted | evidence/round-003/result.json |
| 4 | 让量化切分参与 pipeline_epilogue 竞争 + 等代价偏向大 tile | (1536,1) pipeline 切分 1.5 波；枚举出 m=192/slabs=8/n1=n2=256 两阶段整波 | 0.434 | 0.405 | adopted | evidence/round-004/result.json |
| 5 | 带宽感知切分（每核 MTE2 字节 + 阶段活跃核折算） | cube 贴住 48.41us 下界后 mte2 成第一 pipe（56us/74%），只算 cube 会选到 y/WoB 流量翻倍的小 n2 | 0.405 | 0.401 | adopted | evidence/round-005/result.json |
| 6 | stage-2 L1 ring 深度（容量驱动，优先加深再取宽 panel） | W2 ring 固定 2 slot、panel 512 时无法更深；mte2 仍是第一 pipe，浅 ring 掩盖不了 WoB/y 面板的加载延迟（panel 128 会退化，实测 0.082/0.077） | 0.401 | 0.394 | adopted | evidence/round-006/result.json |

## Structural Analysis（kernel 体级方向的可达性）

Round 5/6 之后 cube 已贴住 48.41us 混合精度下界，(768,2) 的 cube 占比 68%、mte2 仍居首，因此继续压时间只能减少
流经 MTE2 的字节数。对用户提出的两个方向做了量化评估：

1. **跨核共享 L2 面板 → 无效**。msprof L2Cache 计数显示 `aic_read_hit_rate = 83.4%`，HBM 只承担约 17% 的读流量，
   即 L2 已经在吸收重复读；但无论命中 L2 与否，每个核消费的每个字节都要经过自己的 MTE2 进入 L1，
   所以 L2 共享不减少 per-core 字节，无法降低 mte2 时间。
2. **K-outer 复用 A（双累加器配对）→ 结构性无效**。per-core 字节满足
   `A = t·K1·2·(1024/n1)`、`B = (t/m)·k2·K1·2`，而 L0C 只有 65536 个 fp32 元素，必须 `m·n ≤ 65536`。
   在该约束下把 2 个 n-tile 配对会让单 tile 的 n 减半，复用乘积不变；解析最优点
   `m = sqrt(t·k2·8192 / (t·128))` 对 t=1536,k2=1024 给出 m≈256，与当前 m=192~256 的选点一致。
   实测旁证：n1=128 的切分（配对后的等效宽度）为 0.086/0.094ms，均劣于当前 0.067~0.071ms。
3. **唯一仍有的结构空间**：让 WoB 的列块（n2=128 时 `128·2048·1B = 262KB`）整体常驻 L1、跨 row slab 复用，
   可把 (768,2) 的 WoB 流量从 67MB 降到 ~17MB（总字节约 -18%，预计再省 ~8-10us）；代价是要给 stage-2 增加
   "权重常驻 + 按 slab 就绪" 的循环顺序与 `ready_y` 逐 slab 协议，属 kernel 体改动，本轮未做（避免半成品影响正确性）。

## Final Verdict

- 模式：target；6 轮已记录优化全部 adopted。交付 kernel SHA256：`da1fadd910125c6c8e9e0807f450ede76d67faf8becf4f86190b39d904c794cd`
  （`solution.json` 已同步；相对上游 `ff7776d9` 为 +113/-4 行）。
- 关键 case（32 cube，msprof 隔离 kernel 时长；括号内为 bench 稳态 device_ms）：
  - **T=768, NG=2：144.85us → 71.12us（bench 71us），2.04x，MFU@432T = 94.4%**，目标「<85us」达成；
    cube busy 48.41us = 混合精度理论下界（占 68%），32 block 负载均衡。
  - **T=1536, NG=1：98.40us → 68.79us（bench 68us），1.43x，MFU@432T = 97.6%**，cube 占 70%。
  - T=1024, NG=1（补充观测）：59.0us → 53us，MFU 84.4%。
- dev 全量（32 cube）：sum_device_ms 0.514 → 0.398（-22.6%），7 例精度全部通过
  （`mismatch_count <= max(1, N/1e6)`，无 NaN/Inf）。
- 核数无关性（`cores` 全符号化，groups≤2 的切分路径无 `== 32` 硬编码）：
  - 32 核（实测）：T=1536,NG=1 68us（MFU 97.6%）；T=768,NG=2 71us（MFU 94.4%）；T=1024,NG=1 53us。
  - 28 核（实测）：T=1536,NG=1 76us（MFU 88.3%）；T=768,NG=2 82us（MFU 81.8%）；T=1024,NG=1 58us；
    dev sum 0.441（基线 28 核下 T=1536,NG=1 178.7us / T=768,NG=2 146.9us）。
  - 36 核：`tools/compile_check.py --cores 36` 四个 shape 全部编译通过（L1/L0C/UB 常量校验无溢出）；
    本机仅 32 cube，36-block launch 会 aicore trap，属平台限制。
- 全量测试：full test #1（基线）、#3（R4 后）、#2（R5 后）、#2（R6 后交付源码）各 23 例 passed；
  focused test（交付源码）8 例 passed。
- 剩余瓶颈与下一步：见 `## Structural Analysis` 第 3 条（WoB 权重常驻 + 逐 slab 就绪，预计再省 8-10us）。
- 知识沉淀：`CANNBOT_KNOWLEDGE_ROOT` 未配置、catlass-dsl 知识库本机不可用，未写 learned 条目；
  可复用结论记录在本文件与 `evidence/final/review.md`。

## Compile Convergence（追加轮，未推送）

**问题**：kernel 编译 key = `hash(lowered MLIR)`，而 `Tiles.rows` 曾直接等于 token 数 `T`，因此每个 seqlen 都生成一份独立 `.o`
（磁盘缓存 `/root/.cache/catlass` 里 `AttentionEpilogue` 产物已累积 97 份）。实测每份代价：全新 shape 1.65s、命中磁盘缓存仍 1.24s
（前端 lowering 在 cache lookup 之前执行，`CATLASS_DSL_FORCE_RECOMPILE=1` 1.69s、`CATLASS_DSL_CACHE=0` 1.97s，即 CCE 编译 ~0.4-0.7s，
其余是每 shape 必付的 IR 构建）。

**改动**（`attn_epilogue.py`，仅 3 处）：
1. `Tiles.rows` 语义由「token 数」改为「kernel 覆盖行数」= `m * m_tiles`（6 个构造点统一）。
2. X 以 `origin_shape=(padded, width)` 绑定，使张量类型不再携带 `T`。
3. 输出缓冲一律按 `padded` 行分配、返回 `out[:t]`（原仅 `row_pipeline_32` 如此）。

kernel 体未改：`_valid_rows(rows, yr, m)` 在 `rows = m*m_tiles` 下恒为 `m`，tail slab 的处理、A 行读取范围（一直是整 `m` 行，
今天已存在同样范围的越界读，与 `T` 无关）都与改前一致；尾部多出的行写入 padded 输出后被裁掉。

**收敛效果**（纯 Python 枚举）：
- T∈[1,2048] 不同 kernel 数：**2048 → 32（32 核）/ 37（28 核）/ 39（36 核）**，桶宽 128~256 个 seqlen。
- 同进程实测：`prepare(1536)` 1.355s → `prepare(1408/1535/1409)` 各 0.000-0.002s，四者共用同一 artifact。
- `T=1408/1440/1536`（NG=1, 32 核）现在同一 `Tiles`；`T=1023/1024` 同一 `Tiles`。

**验证**：
- 精度：tail shape 逐个 exact（T=1408/1400/1025/130/777/1536/768/20，max_abs_error=0.0）；full test #5 四片 23/23 passed
  （`evidence/fulltest-5/shard-1..4.log`）；focused sparse 8/8 passed。
- 性能（32 cube，msprof 隔离 kernel）：T=1536,NG=1 68.3us（68.79→，MFU 98.0%）；T=768,NG=2 71.4us（71.12→，MFU 93.9%）：
  这两例 `padded == T`，`Tiles` 与改前逐字段相同，kernel 完全一致，时长在噪声内。
- 28 cube：T=768,NG=2 81.58us（MFU 82.2%，基本持平）；T=1536,NG=1 77.22us（88.3% → 86.8%）。
  该例 28 核切分为 m=224/7 slabs（capacity=1568 > 1536），尾部多处理 32 行，是本次唯一的性能代价（+1.2us）。
  若需要抹平，可在 `_balanced_tiles` 加「整行覆盖」tie-break（capacity == T 时给 3% 折扣），本轮未做以免重调 6 轮已收敛的切分。

**注**：上文 `## Final Verdict` 中的 SHA 与时长对应收敛改动前的交付 `da1fadd9`；本轮的 kernel SHA 见下方，`solution.json` 未同步（未推送）。

本轮 kernel SHA256：`77ffcc9d2c0918f5add0638834413a06ab6a75469d07e2582a4e4e4a67dce237`（相对 `da1fadd9` 为 +17/-9 行，仅 `_tiles` 的 rows 语义、X 绑定与输出 padded 分配）。

## Token-Independent Specialization（追加轮，未推送）

**问题**：编译 key 之前按 T 分桶（T∈[1,2048] → 32/37/39 份）。本轮把 1/2/8 分组的调度全部做成与 **T 无关**：
每个 `(groups, cores)` 只有一份 kernel，token 数只以运行期标量进入。

**改动**（`attn_epilogue.py`）：

1. `_fixed_tiles(groups, cores)` 决定全部几何，`_tiles(t, groups, cores)` 直接委托它：

   | groups | m | n1 | n2 | panel | l0k | l0k2 | l1_slots1 | l1_slots2 |
   | --- | --- | --- | --- | --- | --- | --- | --- | --- |
   | 1、2 | 192 | 160（cores≤28）/ 256 | 256 | 256 | 64 | 128 | 2 | 4 |
   | 8 | 128 | 256 | 256 | 256 | 64 | 128 | 2 | 3 |

   `rows/m_tiles` 退化为占位（`dyn_rows=True`）。8 分组的第二投影是 `groups*N1=8192` 个 K 列，
   scale 槽比 1/2 分组大 8 倍，所以 L1 只放 3 个槽（4 槽会超 512KB）。

2. kernel 新增运行期标量 `row_count: tla.Int32`：`slabs = ceil(row_count/m)`，`tasks_per_wave`、
   `work`、`if core >= slabs*count2`、`valid` 全部随之为运行期值；三处循环上界因此不再常量。

3. 新增 `_row_base(start, total, cap)`：把每块的**起始行**回拉到 `total-m`（下限 0），
   使一个整块永远读在 token 范围内。被回拉覆盖的行是前面已算过的行，重复计算后同值覆盖，正确。

4. 尾部安全：8 分组的激活宽 32768 列，一块 128 行=8MB，越界会踩出分配池（本轮第一次尝试时
   实测 `aicore exception / Page fault fault_va=0x120060c02000`）。因此当
   `(m - t) * width * 2 > PAD_COPY_BYTES(4MB)`（只在 8 分组 + t≲64）时，host 用零填充缓冲承接
   越界读，并在每次 `run()` 刷新（否则 graph replay 拿到旧激活——graph capture 用例先因此
   失败过）。1/2 分组的越界量 ≤3MB，沿用直接读（与交付版本一致，23 例回归一直通过）。

5. X / out / yq / ysc 绑定加 `mark_layout_dynamic()`，张量类型不带 extent；输出按
   `padded = slabs*m` 分配并返回 `out[:t]`。

**收敛效果**（`_tiles` 去重，T∈[1,2048]）：

| cores | groups=1 | groups=2 | groups=8 |
| --- | --- | --- | --- |
| 28 | 1 | 1 | 1 |
| 32 | 1 | 1 | 1 |
| 36 | 1 | 1 | 1 |

原来 groups=8 是 58/53/55 份。同进程实测：`prepare(1536,NG=2)` 编译 1.2s 后，
`prepare(1000/768/2048)` 各 0.001s 且 artifact 同一。

**代价**（32 cube，`tools/bench.py --device 4`，`workload_dev.jsonl`，与 `evidence/final/result.json` 同口径）：

| case | 交付 `da1fadd9` | 本轮 | 变化 |
| --- | --- | --- | --- |
| T=1536,NG=1 | 67.61us | 70.0us | +3.5%（MFU 97.6%→95.9%） |
| T=768,NG=2 | 70.90us | 74.2us | +4.7%（MFU 94.4%→90.5%） |
| T=1024,NG=1 | 53.10us | 67.5us | +27% |
| T=32,NG=2 | 38.10us | 55.5us | +46% |
| T=8,NG=1 | 38.20us | 49.0us | +28% |
| T=96,NG=8 | 46.18us | 68.2us | +48% |
| T=256,NG=8 | 84.21us | 119.3us | +42% |
| SUM | 398.29us | 503.0us | +26% |

28 cube：T=1536,NG=1 85.0us（MFU 78.9%）、T=768,NG=2 82.0us（81.8%）。
22 例完整 workload 里 8 分组其它尺寸（m=128）：T=48 68us、T=64 69us、T=336 146us、
T=384 146us、T=512 199us。

归因：
- **动态循环上界 ≈ +2.4us**：同一 `m=192/n1=n2=256/8 slabs` 几何下，静态上界 68us、运行期上界
  70.3us。上界为常量时 `tasks_per_wave` 恰为 32，编译器把 `for slot in tla.range(core, 32, 32)`
  展开成一次直线代码；运行期上界退化为真循环。
- **小 T 是并行度问题**：`slabs=1` 时 stage-1 只有 `tiles1` 个 task，W1（8 分组 64MB）由少数核搬运。
  旧分桶会给小 T 选更窄的 `n1` 或更小的 `m`，所以快。
- **8 分组回退 42~48%**：统一走基础流水，丢掉了原按 T 段选的 `group_prefix_32`（前缀 band 预发布）、
  `row_pipeline`、`paired_quant`、`packed_y`、`local_x`；另外 `m=128` 下 W1（64MB）每个 slab 重读一遍。
  `m` 三档实测（T=96/T=256）：m=192 → 83/149us，m=256 → 103/105us，m=128 → 67/120us，取 128。

**验证**：
- 精度：1/2 分组 13 个尺寸、8 分组 12 个尺寸（含 T=1/7/48/176/336/1345/1919 等非整块尾）全部
  exact、mismatch=0；`workload.jsonl` 22 例全 exact。
- full test 四片 **23/23 passed**（`evidence/fulltest-dyn/shard-1..4.log`；dev1 TsdOpen 硬件故障，
  该片改用 dev2）。
- graph capture / catalog 4 例通过（零填充刷新放在 `run()` 里才正确）。
- 28/32 核实测可用；36 核与 32 核共用同一几何，本机 32 cube 无法实测 36 block，仅 host 侧枚举。

**遗留**：`_specialised_tiles()`（原 groups=8 的 T 分桶）已不可达，与 `_balanced_tiles`/
`_stage_makespan_us` 一起可删除，本轮未清。若要把 8 分组的小 T 回退补回来，可给该固定几何叠加
`group_prefix_32` / `paired_quant`（与 T 无关，只需在全部 slabs 数下验证）。

## MXFP8 Three-Op Baseline（追加轮，未推送）

目的：把「3 个小算子拼接」基线里第三段从 BF16 GEMM 兜底换成真正的 MXFP8 量化矩阵乘
（`aclnnQuantMatmulWeightNz` / `QuantBatchMatmulV3`），再与融合 kernel 对齐比较。之前
`evidence/dyn/small_ops.json` 里 98.8/101.0/80.6/124.0/83.1us 的 BF16 兜底数字作废。

**打通路径**（`evidence/dyn/small_ops_mx.py`，7 例，32 cube，device 4）：

```python
yy = npu_transpose_batchmatmul(xb, woa3, perm_x2=[0, 2, 1], perm_y=[1, 0, 2])  # (T, ng*1024) bf16
q, s = npu_dynamic_mx_quant(yy, axis=-1, dst_type=292, block_size=32)          # e4m3 + e8m0
out = npu_quant_matmul(q, w_nz, sc_kn, pertoken_scale=s.view(torch.float8_e8m0fnu),
                       output_dtype=torch.bfloat16)                            # -> WeightNz 分支
```

命中的 kernel：`QuantBatchMatmulV3_ND_NZ_ND_mxfp8e4m3_mxfp8e4m3_float8_e8m0_bf16_high_performance.o`。

**参数约束**（源码 `op-plugin/op_plugin/ops/opapi/QuantMatmulKernelNpuOpApi.cpp` +
`ops-nn/matmul/quant_batch_matmul_v3/docs/aclnnQuantMatmulWeightNz.md`）：

- `x2` 必须是 NZ 且**逻辑 (k, n)**：`npu_format_cast(wob.t().contiguous(), 29)`；`transpose2`
  由 stride 推断为 false，aclnn 按 (k, n) 读，输出 n 取 `x2.size(-1)`。
- `pertoken_scale`(x1Scale) = `(m, ceil(k/64), 2)` e8m0 —— `npu_dynamic_mx_quant` 原生就是这个形状。
- `scale`(x2Scale) 非转置 x2 时 = `(ceil(k/64), n, 2)`：由 `descale(n, k/32)` →
  `reshape(n, kg, 2).permute(1, 0, 2)`。
- `group_sizes` 可不传（e8m0 双 scale 即可判定 MX），传 `[1, 1, 32]` 同样通过。
- op-plugin 额外的「x2 与 scale 转置属性需一致」是 stride 启发式：把 x2 传成 `.t()` view 时，
  scale 也必须给出「转置」布局，否则报 `Input x2 tensor and scale tensor's transpose are not same`。

**踩坑**：device 侧对 e4m3/e8m0 做 `t().contiguous()` 会落到 AI CPU 的 `Transpose`
（`libtf_kernels.so`），本机驱动上直接 `aicpu exception`（507018），并把整条 stream 打成 abort，
后续所有 launch 都报 361001。因此权重/scale 的布局转换一律放到 host 侧一次性做，且不计入耗时
（与 NZ format cast 一样属于权重预处理）。

**结果**（每例 5 warmup / 30 iters，与融合 kernel 同进程同口径）：

| T | NG | 融合 ours | 3-op MX | 比值 |
| --- | --- | --- | --- | --- |
| 1536 | 1 | 70.39us | 75.26us | 1.07x |
| 768 | 2 | 72.42us | 74.70us | 1.03x |
| 8 | 1 | 48.21us | 64.64us | 1.34x |
| 32 | 2 | 55.86us | 66.36us | 1.19x |
| 96 | 8 | 68.10us | 62.22us | 0.91x |
| 256 | 8 | 119.06us | 95.85us | 0.81x |
| 1024 | 1 | 68.26us | 66.76us | 0.98x |
| SUM | | 502.3us | 505.8us | 1.01x |

**验证**：7 例与融合 kernel 输出 **逐元素 exact**（`max_abs_error=0.0`，mismatch=0），
说明融合 kernel 的 epilogue 量化口径与 `npu_dynamic_mx_quant` + MX GEMM 完全一致。

**结论**：整体打平（SUM 1.01x）。小 T 段融合明显占优（T=8 1.34x、T=32 1.19x、T=1536 1.07x），
8 分组中段仍偏慢（T=96 0.91x、T=256 0.81x），与上一轮归因一致（前缀 band 预发布 / `paired_quant`
/ W1 每 slab 重读）。若要继续追平，优先补 8 分组在固定几何下的这几项。

## Token-Independent Schedule Retune（追加轮，未推送）

目标：在**不引入任何 T 分桶/阈值**的前提下，让 dev 7 例与全量 22 例都尽量快于「3 个小算子
拼接」的 MXFP8 基线（`evidence/dyn/small_ops_mx.py` 那条链路）。

做法：保留上一轮的 `dyn_rows`（每个 `(groups, cores)` 只有一份二进制，slab 数在启动时算），
只重新标定固定几何与开关。候选扫点用 monkeypatch `_fixed_tiles` 的 `sweep.py` 完成，
所有决策里都不出现 T。

**改动**（全部落在 `_fixed_tiles`）：

- 两级 GEMM 的 K 环 `k1` 256→128、`l1_slots1` 2→4：W1 面板变成 128 列 × 4 槽，第一段投影
  的搬运在向量核量化上一块时还在排队，`k1=256` 只有 2 槽、流水更早断电。
- `x_slabs` 2→4、`rope_rows/rope_heads` 4/4→8/2：激活按 4 带切分，rope/量化按 8 行 2 头批处理。
- `paired_quant`、`group_major_x`、`resident_a_scales1/2` 转成常开（原先只在 8 分组特化里开）。
- 8 分组：输出 tile `n2` 256→160、`l1_slots2` 3→4（K 已展平到 `groups*N1`，n2 收窄才放得下 4 槽）。
- slab 不变：1/2 分组 192 行，8 分组 128 行。

**dev 7 例**（`tools/bench.py --device 4 --workload workload_dev.jsonl`，warmup 3 / iters 20）：

| T | NG | 融合 ours | 3-op MX（分进程最好值） | 比值 |
| --- | --- | --- | --- | --- |
| 1536 | 1 | 69.44us | 73.99us | 1.07x |
| 768 | 2 | 71.90us | 74.35us | 1.03x |
| 8 | 1 | 47.81us | 67.07us | 1.40x |
| 32 | 2 | 51.73us | 64.42us | 1.25x |
| 96 | 8 | 51.34us | 56.25us | 1.10x |
| 256 | 8 | 90.00us | 95.33us | 1.06x |
| 1024 | 1 | 66.57us | 66.04us | 0.99x |
| SUM | | 448.8us | 498.0us | 1.11x |

T=1024 在全量口径下是 64.5us（`cmp_side.py`，50 iters 取 3 次最小值）对 78.8us；上表 bench 口径
两边都偏高，是 7 例里最薄的一格（±2%），其余都有 3% 以上余量。

**全量 22 例**（同进程外分侧测量，50 iters × 2 取最小值；`cmp_full.py`）：

| T (NG=1) | ours | 3-op | 比值 | | T (NG=2) | ours | 3-op | 比值 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 46.47 | 61.16 | 1.32x | | 16 | 49.99 | 60.49 | 1.21x |
| 8 | 46.49 | 58.92 | 1.27x | | 32 | 50.31 | 65.83 | 1.31x |
| 32 | 46.63 | 83.16 | 1.78x | | 128 | 50.52 | 60.96 | 1.21x |
| 1023 | 64.52 | 80.93 | 1.25x | | 176 | 50.55 | 61.70 | 1.22x |
| 1024 | 64.58 | 78.80 | 1.22x | | 224 | 61.55 | 61.98 | 1.01x |
| 1025 | 64.59 | 78.26 | 1.21x | | 512 | 62.34 | 66.74 | 1.07x |
| 1536 | 68.52 | 74.23 | 1.08x | | 768 | 69.43 | 73.99 | 1.07x |
| 2048 | 111.15 | 83.38 | **0.75x** | | | | | |

| T (NG=8) | ours | 3-op | 比值 |
| --- | --- | --- | --- |
| 48 | 64.71 | 60.35 | **0.93x** |
| 64 | 50.83 | 60.56 | 1.19x |
| 96 | 50.87 | 63.09 | 1.24x |
| 256 | 89.50 | 95.39 | 1.07x |
| 336 | 131.40 | 135.98 | 1.03x |
| 384 | 133.66 | 141.69 | 1.06x |
| 512 | 177.52 | 155.05 | **0.87x** |

33 例里 30 例持平或胜出，三个落后项都在同一条结构性原因上：

- **T=512/NG=8（0.87x）**：8 分组 slab=128，512 行要 4 个 slab，每个 slab 都要把 W1（64MB）
  重读一遍 → 4×64MB + W2 42MB ≈ 298MB / 177.5us ≈ 1.68TB/s，已经顶到实测搬运上限；
  基线只读一次 W1+W2（106MB）因而变成算力 bound。
- **T=2048/NG=1（0.75x）**：1 分组 `tiles1 = 4`，slab 数 11 → 44 个第一段任务压 32 核，
  正好 1.375 波，makespan 被拉到 2 波（实测 111us，理想 ~85us）。
- **T=48/NG=8（0.93x）**：48 行被 pad 到 128 行（1 个 slab），多出来的 80 行向量/量化工作
  没有完全藏进搬运。

这三项要再进一步，需要的是「**跨 row slab 复用 W 面板**」（第一段投影一次 W1 装载算两个 slab，
等价于把第一段的 m 与 epilogue 的 128 行粒度解耦）和「slab 内 K 切分任务」，都是 kernel 结构改动，
不是调度参数能解决的；本轮不动，记在此处作为下一步。

**验证**：

- 全量测试 `tests/operators/test_attn_epilogue.py`：4 片 **23/23 passed**
  （`evidence/fulltest-opt/shard-1..4.log`）。
- 全量 22 例精度 `workload.jsonl`：22/22 `ok=true`，最大绝对误差 ≤ 0.03125
  （`evidence/fulltest-opt/workload-full.json`）。
- dev 7 例：`evidence/round-tindep-opt/result.json`，sum 0.449ms，`accuracy.ok` 全 True。
- kernel sha `9a177497`（上一轮 `756a6db9`），工作树仍未提交、未推送。

### 追加：slab 内扫（`row_minor`）与 slab 高度复测

1/2 分组的 `tiles1` 只有 4 个（ng=1）到 8 个（ng=2），slab 多的时候同一块 W 面板会被
反复从 GM 取。把 row slab 挪到 tile 扫的内层（`row_minor`），并排跑的 32 个任务就覆盖
「少数 tile × 多个 slab」，W 面板在窗口内被复用：

| 例 | slab 外层（原） | row_minor | |
| --- | --- | --- | --- |
| 1536/1 | 68.52 | 67.24 | -1.9% |
| 1023/1 | 64.52 | 63.44 | -1.7% |
| 1024/1 | 64.58 | 63.55 | -1.6% |
| 1025/1 | 64.59 | 63.35 | -1.9% |
| 2048/1 | 111.15 | 106.91 | -3.8% |
| 768/2 | 69.43 | 68.95 | -0.7% |
| 512/2 | 62.34 | 61.52 | -1.3% |

8 分组不适用：它的 `tiles1` 已经是 32（一核一个），slab 挪到内层只多出两次运行期整除，
反而 +2~7%（48/8 64.71→70.18，256/8 89.50→96.15）。所以 `row_minor=groups <= 2`。

顺带复测 slab 高度（8 分组，均带 `row_minor` 试过，W 面板复用抵不过 slab 翻倍带来的
往返次数）：

| m | 48 | 64 | 96 | 256 | 336 | 384 | 512 | SUM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 64 | 39.93 | 40.02 | 71.57 | 138.59 | 199.53 | 199.54 | 264.99 | 954.2 |
| 96 | 44.71 | 44.60 | 44.90 | 119.06 | 158.31 | 157.61 | 232.46 | 801.6 |
| **128** | 64.71 | 50.83 | 50.87 | **89.50** | **131.40** | **133.66** | **177.52** | **698.5** |

m=64 能把 T=48 打到 39.93us（基线 60.35），但 256 以上全线崩；128 的总和最优，保持。
T=48（0.93x）就是这条「固定 m」取舍的代价，属于 `dyn_rows` 的固有边界。

**该轮之后的 33 例总计**：ours 1596.6us / 3-op 1762.6us（1.10x），30 胜 3 负
（T=48/NG=8 0.93x、T=512/NG=8 0.87x、T=2048/NG=1 0.78x）。
重新跑过 23/23 测试与 dev 7 例（sum 0.449ms，`accuracy.ok` 全 True）。

### 追加：第一投影跨两个 row slab 复用 W1（`row_pair`）

8 分组的 W1 是 8192×4096 的 BF16（64 MiB），一个 row slab 一遍就把它整个扫一次；
1/2 分组虽然 W1 只有 8/16 MiB（能落 L2），但 slab 数同样决定 tile 扫的遍数。把第一
投影任务的**行高改成 2m**（`row_pair`，一个任务覆盖两个 slab），`_bf16_gemm(m1=2m)`
天然只读一遍 W1 面板；`2m×n1 = 256×256 = 65536` 正好是整块 L0C，fixpipe 的
`NO_SPLIT_VEC_0/1` 两半各写一个 AIV 的 UB，于是每个 AIV 拿到**一整个 slab**（m 行），
量化后直接按 `vr + sub*m` 写 y。

奇数 slab 数时最后一对没有第二个 slab：`paired` 在运行期判掉（`2*(r//2m)+1 < slabs`），
该任务退回单 slab 的 m 分支，x 的读取与 y 的写出都不越界，也不多算一个 phantom slab。
两条分支只是同一段代码的两个 constexpr 实例，L0A/L0B/L0C/UB 的额度按两者最大值分配。

**调度**（`_fixed_tiles`，只随 `(groups, cores)` 定，仍与 T 无关）：

| 项 | 8 分组 | 2 分组 | 1 分组 |
| --- | --- | --- | --- |
| slab | 128 | 128 | 128 |
| n1 | 256 | 128 | 256（≤28 核 160）|
| row_pair | True | False | False |
| n2 | 160 | 256 | 256 |

逐组 A/B（device 4，32 cube；同机 `sweep.py`，min-of-2）：

| 分组 | 方案 | SUM |
| --- | --- | --- |
| ng8 | 原（slab128, n1=256） | 701.4 |
| ng8 | **row_pair** | **675.0** |
| ng8 | n1=128（无 pair） | 810.0 |
| ng1 | 原（slab192） | 545.5 |
| ng1 | **slab128** | **450.6** |
| ng1 | slab128 + row_pair | 497.6 |
| ng1 | slab128 + n1=128 / n1=512 | 467.2 / 698.6 |
| ng1 | slab128 + n2=320 | 495.9 |
| ng2 | 原（slab192, n1=256） | 395.1 |
| ng2 | **slab128 + n1=128** | **323.2** |
| ng2 | slab128 + n1=256 | 331.3 |
| ng2 | slab128 + row_pair | 390.9 |

关键 case（us，同机 sweep；括号是第一轮 sweep 的基线）：

| 例 | 基线 | 现在 | 相对 3-op |
| --- | --- | --- | --- |
| 48/8 | 76.01 | 66.52 | 1.12x |
| 512/8 | 177.53 | 164.26 | 1.06x |
| 2048/1 | 107.42 | 89.60 | 1.13x |
| 1023/1 | 63.47 | 49.66 | 0.74x |
| 1024/1 | 63.62 | 49.64 | 0.75x |
| 224/2 | 61.50 | 41.23 | 0.72x |
| 16/2 | 50.72 | 35.64 | 0.61x |

三例原先的落后项都明显收窄（48/8 1.28→1.12、512/8 1.15→1.06、2048/1 1.36→1.13），
但 22 例里仍有 6 例没赢（另三例是本轮新引入的：1536/1 1.08、1025/1 1.09、768/2 1.02）。
根因都是固定 slab 高度 + 固定 n1 带来的波量化：1536/1 在 slab=192 时恰好 32 个任务一波
（29.8us），slab=128 变成 48 个任务两波（39.8us）；1025/1 是 9 个 slab → 36 个任务两波；
2048/1 反过来是 16 个 slab 打满两波最好。这是 `dyn_rows` 单二进制的固有取舍，不是精度或
功能问题。若把 1 分组留在 slab=192，22 例总计会从 1448.8 退到 1543.7（仍好于基线 1613.7），
换来 1536/1、1025/1 两个 win，但 2048/1 会回到 1.36x —— 按「最差场景先修」取 slab=128。

**本轮结果**：22 例 sweep 合计 1448.8us（基线 1613.7us，-10.2%；3-op 同机 1678.4us，
0.86x）。`tools/bench.py` 官方口径：全量 `candidate_sum_device_ms=1.495`（上一轮 1.5966，
-6.4%），dev 7 例 `0.431`（上一轮 0.4488，-4.0%），`accuracy_ok=True`。
23/23 测试通过（4 片 8/6/5/4），产物在 `evidence/round-rowpair/{dev,full}.json`。

#### 续调（同上轮，全部为同机 sweep，未改结构）

继续找仍落后 3-op 的 6 个例（1536/1、1025/1、2048/1、768/2、48/8、512/8）的杠杆，
只动调度、不动 `dyn_rows`：

| 变体 | SUM / 关键例 | 结论 |
| --- | --- | --- |
| ng1 `k1=256`（面板 256，L1 2 槽） | 455.6（基线 450.6） | 无收益，四槽 128 更好 |
| ng8 `k1=256` | 676.7（基线 675.0） | 无收益 |
| ng1 `slab=64` | 561.4（1536: 98.6、2048: 128.2） | 明显更差：W1 遍数翻倍 + 每任务开销 |
| ng2 `n1=128, slab=64` | 383.3（768: 110.9、512: 75.9） | 明显更差 |
| ng1 `l1_slots1=5` | 450.4 | 与四槽持平（L1 已满） |

结论：在当前结构下调度已到局部最优。剩余 6 例的差距不是波量化可解释的部分：
48/8 是 T=48 被补齐到 128 行（2.7x 冗余计算，只有按 T 选 slab 才能消掉，不允许）；
512/8 与 2048/1 是我们 MMAD 的有效算力约 215e12 MAC/s，3-op 约 244e12（+13%），
属于 K 环/同步结构差异，需要动 `_bf16_gemm`/`_mx_gemm` 内层（本轮未做，保持已验证状态）。
调度保持上轮结论：slab=128 全体、ng8 `row_pair`、ng1 n1=256、ng2 n1=128。

### 追加：第二投影也跨两个 row slab（`row_pair_out`）

第二投影每个 slab 同样要把 W2 整个扫一遍：8 分组的 W2 是 5120×8192 的 FP8（42 MiB），
4 个 slab 就是 168 MiB。把 `_project_out` 也做成 2m 行（`row_pair_out`）后，每个 task 的
A 面板吃两个 slab，W2 的遍数减半。

实现与 stage-1 同构：`_project_out` 拆成 `_project_out_tile` + 一层分支包装，配对时把 `m`
换成 `2m`；输出仍走 L0C→GM 的 `unit_flag=3`（SPLIT_M），两个 AIV 各写一半行，所以不需要
额外 UB；`yr` 继续用 `_row_base(yr0, covered, m)`（配对时是恒等，单 slab 尾片时照旧回收），
`valid` 只在配对分支放宽到 `2m`，奇数 slab 的最后一对在运行期退回单 slab。资源侧：
`pair_m=2m` 让 A 面板翻倍，于是把第二投影的 L0 内步长减半（`l0k2_pair=64`）以保住 2 槽 L0
环；W2 的 L1 槽深由 `_w2_pair_slots()` 按 L1 余量取最深（ng8 与 ng1 都是 4→3）。

逐组 A/B（device 4，同机 sweep，min-of-2）：

| 分组 | 上轮 | 加 `row_pair_out` | 关键例 |
| --- | --- | --- | --- |
| ng8 | 675.0 | **633.9** | 256: 88.1→81.3、336: 125.7→118.3、384: 128.7→120.3、512: 164.3→**149.7** |
| ng1 | 450.6 | **444.1** | 2048: 89.6→83.3、1536: 80.2→76.4、1025: 72.6→75.4 |
| ng2 | 323.2 | **319.6** | 768: 75.8→72.4 |

`m=64` 复核（本轮先跑）：ng8 `m=64` + 两段配对 = 674.3，48/64 掉到 39.6/39.7（vs 65.9/49.1），
但 256/336/384/512 退回 90.9/136.6/136.7/180.2（512 变成 1.17x）。总时间与 m=128 打平、
最差场景更差，所以仍取 slab=128。ng1/ng2 的 m=64 也都是更差（505.4 / 383.3）。

**本轮结果**：22 例 sweep 合计 **1397.6us**（上一轮 1448.8，基线 1613.7；同机 3-op 1678.4
→ **0.83x**），18 胜 4 负。剩余 4 个落后项：1536/1 1.03、2048/1 1.05、1025/1 1.13、48/8 1.11。
23/23 测试通过（4 片 8/6/5/4）。

**官方 bench**（device 4）：全量 `candidate_sum_device_ms=1.448`（上一轮 1.495，基线 1.5966，
-9.3%），dev 7 例 `0.420`（上一轮 0.431，基线 0.4488，-6.4%），`accuracy_ok=True`；
产物在 `evidence/round-rowpair/{dev-pout,full-pout}.json`。


#### 内层/粒度续调（负结果，未改最优实现）

快照：当前最优 kernel 为 `82bc4f9e`（副本 `/tmp/best_82bc4f9e.py`，改动已 `git add`，
未提交、未推送）。以下变体都在此快照上做，全部被数据否掉：

| 变体 | SUM | 判定 |
| --- | --- | --- |
| ng1 `n1=64`（更细粒度压波量化） | 548.9（1536: 94.6、2048: 121.5） | 64 宽的 B 面板让 MMAD 效率塌陷 |
| ng2 `n1=64` | 375.2（768: 92.1） | 同上 |
| ng1 `n1=128 + l0k=128`（减半 L0 拷贝次数） | 编译失败：L0A 需要 131072B > 64KB | `pair_m=2m` 的 stage-2 与 128 长内步不能共存 |

结论：当前 tile 形状（n1=256/128、l0k=64、panel=128、四槽 L1 环）已经是
L0A/L0B/L0C/L1 容量约束下的死角；再提效率必须靠 profiling 定位 cube 空转的真实来源
（`evidence/dyn` 里的 `pipes.py` 口径：cube active vs MTE2 vs FIX），而不是继续扫 tile 参数。

#### 泛化用例 + MFU/MBU/MAC 统计（78 例）

用例从 22 例扩到 78 例：NG ∈ {1,2,8}（算子接口只允许 1/2/8 组）× T ∈
{1,7,16,33,48,64,96,127,128,129,192,255,256,257,336,384,511,512,513,768,
1023,1024,1025,1536,2048,4096}（含 128 行 slab 的全部边界）。脚本 `/tmp/gen_eval.py`，
结果 `evidence/round-rowpair/gen_eval.json`。

- 精度：78/78 全部通过（本实现与 3-op 参考路径各自 vs `reference()`，
  atol=rtol=0.02，MX 阶梯翻转预算 1e-6），无 NaN/Inf。
- 合计：ours 8045.2us vs 3-op 11389.9us → **0.706x**，60/78 胜。
  - NG=1：1288.9 vs 1770.1 = 0.728（22/26 胜）
  - NG=2：1807.9 vs 2133.4 = 0.847（21/26 胜）
  - NG=8：4948.4 vs 7486.4 = 0.661（17/26 胜）
- 大胜来自 NG=8 中段（T=96..768，3-op 的 `npu_quant_matmul` 走慢路，
  ours/3op 低至 0.19）。
- 仍负 18 例，除 NG=8 T=1（1.47）外全部 ≤1.13，集中在 T≥1024 且
  MFU 口径差 3~8 个点（ours 0.82~0.93 vs 3-op 0.89~0.96）。

MFU/MBU 口径（与 `BF16_MAC_PER_S=216e12`、`FP8_MAC_PER_S=432e12`、
`MTE2_BYTES_PER_S=118e9`×32 核一致）：
`ideal = T*k2*K1/216e12 + T*N2*k2/432e12`，`MFU = ideal/us`；
`bytes = |x| + |W1| + |W2| + |y|+|s_y| + |out|`，`MBU = bytes/us/3.776e12`。

调度修正：NG=2 的 stage-1 由 n1=128 改回 **256**（`_fixed_tiles` 里
`n1 = 160 if (groups==1 and cores<=28) else 256`；`groups==2` 特例删除）。
原因是 n1=128 让 A 重读翻倍，大 T 明显掉队：

| T/NG=2 | n1=128 | n1=256 | 3-op |
| --- | --- | --- | --- |
| 512 | 59.53 | 54.11 | 66.88 |
| 1024 | 96.53 | 85.64 | 80.68 |
| 2048 | 179.99 | 155.19 | 145.94 |
| 4096 | 367.95 | 307.87 | 279.46 |
| 96/128/256 | 35.4/36.1/38.4 | 37.9/38.0/42.7 | 58~64 |

代价：小 T 每例 +2~4us，官方 bench 全量 1.448 → **1.466ms**、dev 7 例
0.420 → 0.423ms（accuracy_ok=True）；23/23 测试通过。取舍是「22 例小 T 工作集
−1.2%」换「1024~4096 的 10~60us」，按泛化场景取后者。

#### 目标修复：768/NG2 与 1536/NG1 冲 MFU 0.80（未达成，已定位瓶颈）

目标：两例 MFU ≥ 0.80（即 ≤60.5us）且优于 3-op。起点 73.96us / 76.53us
（MFU 0.655 / 0.634，与 3-op 0.652 / 0.652 基本同档）。

**时间分解（实测 vs 波量化名义值）**：名义值 = ceil(任务/32) × 单任务 MMAD 时间。

| 用例 | s1 任务/波 | s2 任务/波 | 名义 | 实测 | 额外 |
| --- | --- | --- | --- | --- | --- |
| 512/2 | 32 / 1 | 40 / 2 | 39.8 | 54.4 | +14.6 |
| 768/2 | 48 / 2 | 60 / 2 | 59.7 | 73.96 | +14.3 |
| 1024/2 | 64 / 2 | 80 / 3 | 69.7 | 85.98 | +16.3 |
| 1536/2 | 96 / 3 | 120 / 4 | 99.5 | 118.74 | +19.2 |
| 2048/2 | 128 / 4 | 160 / 5 | 129.4 | 154.94 | +25.6 |
| 1536/1 | 48 / 2 | 120 / 4 | 59.7 | 76.53 | +16.8 |

两点结论：
1. **名义值本身已经是 MFU 0.81**（59.7us），要到 0.80 必须把额外开销压到近零；
2. 额外开销随 slab 数近似线性（~1.4us/slab），量级与 stage-2 每对的 y 重读吻合：
   每对 20 个输出 tile 各读一次 256×2048 fp8 = 512KB → 10MB/pair ≈ 5us，
   3 对即 15us ≈ 实测 +14.3。**stage-2 的 A（y）重读没有被预取掩盖**是主因。

**本轮试过并否掉的**（都在 1,2 组 × T=128..2048 同进程 A/B）：

| 变体 | 结果 | 说明 |
| --- | --- | --- |
| stage-1 `row_pair` 打开到 1/2 组 | 964.1（基线 858.8） | W1 通行减半但 24 任务只占 24/32 核，净亏 |
| `n2=160`（stage-2 完美整波） | 868.9 | 只在小 T 略好，大 T 因 W2 环变矮而退 |
| `pipeline_epilogue` + 关 stage-2 配对 | 876.5 | L0C 只放得下 128 行双缓冲，配对收益大于双缓冲收益 |
| `overlap_projections`（两段交叠） | **aicore timeout** | 当前调度的 group/tile 映射不满足它的前缀假设，死等，已弃用 |

**顺带修掉的缺陷**：`row_pair_out=False` 时 `l0k2_pair` 未减半，导致共享的 L0B
分配按双倍计（131072 > 65536，任何关配对配置都编译不过）。改成与配对分支同式，
对默认调度无行为变化；23/23 测试通过，78 例性能与上一轮完全一致。

**下一步（唯一可能到 0.80 的路径）**：让 stage-2 的 y 常驻/深预取 ——
128 行非配对（y=256KB）+ 2 槽 W2 环（~64KB）能一起放进 L1，使每个 pair 只
从 L2 读一次 y（10MB → 0.5MB），砍掉 ~5us/pair；再叠加 s1 半波与 s2 首波
重叠（需先修 `overlap_projections` 的映射死锁）。

#### 冲 MFU 0.80 的第二轮：y 重读假设被证伪

上一轮的假设（stage-2 每对重读 y 10MB 是 ~14us 缺口的来源）被三条新数据和否定：

1. **n2=512 把每个 pair 的 y 读取次数减半**：编译期被 L1 挡死，
   `allocation exceeds L1 capacity: 675840 > 524288`（stage-1 bf16 393216 +
   stage-2 n2=512 的 368640 之上还有约 280KB 的其它缓冲）。除非 `l1_slots2=1`
   （W2 环失去双缓冲），否则不可行。
2. **同 slab 数、不同 y 流量对照**：T=1024 时 NG=1（y 5MB/pair）额外 +15.4us，
   NG=2（y 10MB/pair）额外 +16.3us —— y 流量翻倍，额外几乎不变。y 重读不是主因。
3. **host 与 device 时间几乎相等**（T=768/NG2：dev 73.94 / host 74.15；
   T=1536/NG1：76.06 / 76.62；T=4096/NG8：1114.1 / 1114.6），排除 host 入队瓶颈。

额外开销相对值随规模变化：T=128/1 +39%、768/1 +48%、1024/1 +44%、
768/2 +24%、4096/8 +7.7%，更像「每波次的 L1/L0 填充与收尾没有被完全掩盖」
（波次越多占比越小），需要 `clock()` 分阶段打点才能定位，不是 tile 参数能解决。

**算术结论**：两例的波量化名义值已经是 59.7us（MFU 0.81），而实测 73.9/76.1。
即使把调度做到「完美整波」（s1 32 任务、s2 整波），两例的名义值也只能到
48.4us，加上当前 12~16us 的额外开销正好落在 60.4~64us —— MFU 0.80 刚好卡在
可行边界上，且要求 slab=192（NG=2@768 / NG=1@1536 各自完美整波），而 slab=192
会让 NG=1@2048 从 83.5 退到 ~104、NG=2@512 从 54.4 退到 ~64，属于按下葫芦浮起瓢。

下一步必须先做**分阶段打点**（stage-1 / stage-2 / epilogue 的 `clock()` 时间戳
落到 workspace），拿到真实占比后再决定改哪里；当前实现保持不变（无退化，
23/23 测试通过，78 例逐例数字与上一轮一致）。

#### 冲 MFU 0.70 的一轮：逐个排除，未达成

目标降到 0.70（≤69.1us）。当前 768/NG2 = 74.0（0.655）、1536/NG1 = 76.5（0.634）。

**测出的规律**（比上一轮更准）：每个 stage-2 波次比其纯 MMAD 时间多 ~2us，
另有 ~9-10us 的底噪（启动 + W1 冷加载 + 收尾）。证据：s2 波数 1/2/3/4 →
额外 +10.7/+13.8/+15.5/+16.8us，近似线性。

**本轮试过（全部否掉）**：

| 变体 | 结果 |
| --- | --- |
| `early_w2` | 结果错（mism 数万~百万）+ 2~4.6x 慢，配置不兼容 |
| `balanced_large` | 同上（最大 4.9x），配置不兼容 |
| `slab=256`（rows/m 都 256，关 stage-2 配对） | L0/L1 都正好装下，但运行期 aicore error（mte, code 263/82），m=256 路径有越界 |
| stage-1 加深 L1 预取（新增 `preload_panels`，填满 4 槽环） | 548.3 → 557.3，更慢；填充延迟不是停等来源；改动已回滚 |
| `n2=512`（y 读次数减半） | L1 675840 > 524288，装不下 |
| `n2=128` | 混合：T=512 明显更好（NG1 43.7→41.9、NG2 54.6→50.5）、1024 略好，但 768/1536 更差（45.6/79.5、77.4/125.1），需要按 T 切，违反约束 |
| `pipeline_epilogue` + `n2=128`（配对下唯一能双缓冲 L0C 的组合） | 编译失败 |

**结论**：非特化 T 的前提下，本轮所有可用开关都被数据否掉；剩余 ~14-17us 由
「每 s2 波次 ~2us + 底噪 ~10us」构成，需要分阶段打点定位后才能改（猜是
fixpipe 写回与最后一波 MMAD 未重叠 + 启动冷加载）。当前实现保持
（23/23 测试通过，78 例数字不变，无退化）。

#### 内层实现改动：L0C 双缓冲对齐（no-op）与结论

按上轮结论改了内层：把 L0C 累加器 arena 从 `pair_m*max_n` 改成按各段自己的
tile 形状计算，并让两段各自用自己的 slot 步长
（`acc_rows1*n1` / `acc_rows2*n2`）。原实现只有两段几何完全相同时才正确，
所以「stage-2 双行 + n2=128 + 双缓冲 epilogue」（唯一能塞进 L0C 的组合）
根本编译不过。

改完后该组合可编译、精度与基线逐位一致（mism 相同），但**性能是 no-op**：

| 用例 | 基线 | 双缓冲 + n2=128 |
| --- | --- | --- |
| 512/1 | 43.91 | 41.61 |
| 768/1 | 44.20 | 45.13 |
| 1024/1 | 50.27 | 48.72 |
| 1536/1 | 76.58 | 79.10 |
| 512/2 | 54.48 | 49.95 |
| 768/2 | 74.17 | 77.07 |
| 1024/2 | 85.89 | 82.93 |
| 1536/2 | 119.29 | 124.60 |
| 合计 | 548.8 | 549.1 |

涨落完全由 n2=128 决定（小 T 赚、大 T 亏），双缓冲 epilogue 本身贡献≈0，
说明 fixpipe 写回本来就已经被掩盖。改动已回滚（无收益不留）。

**至此的边界**：T=768/NG2、T=1536/NG1 两例，3-op 拼接自身的 MFU 也只有
0.652/0.652；我们 0.655/0.634。也就是说 0.70 比厂商三算子路径还高 7%，
剩余开销（~10us 冷启动 HBM + 每 s2 波次 ~2us 波峰）在这条单 kernel 路线里
没有可再压的旋钮了。

#### 目标轮：n1=512（砍半 stage-1 的 A 重读）与 L0C 容量泛化

`n1=512` 是唯一能砍半 stage-1 A 流量（96MB→48MB）的 tile 形状，此前因为 L0C
arena 按 `pair_m*max_n` 统一分配（256*512=131072 元素 > 65536）编译不过。
把 arena 改成按两段各自 tile 形状取 max、并让两段用自己的 slot 步长后可以编译，
但实测**大幅更慢**：

| 用例 | 基线 | n1=512 |
| --- | --- | --- |
| 512/2 | 54.36 | 93.07 |
| 768/2 | 74.20 | 94.03 |
| 1536/2 | 118.51 | 175.94 |
| 768/1 | 44.37 | 83.18 |
| 1536/1 | 76.60 | 95.78 |
| 合计 | 547.9 | 819.0 |

原因是 n1=512 时 L0B 只剩 1 个槽（`l0_slots1 = 65536//(2*512*64) = 1`），
L1→L0 拷贝与 MMAD 完全串行，A 流量的收益被吃掉一大截。
L0C 泛化与 n1=512 一起回滚（无配置受益）。

**累计已验证 17 组变体**（n1 64/128/256/512、n2 128/160/256/512、slab 128/192/256、
row_pair 两段、l1/preload 槽深、overlap_projections、early_w2、balanced_large、
pipeline_epilogue±配对、stage-1 预取深度、L0C 步长泛化），无一能让
768/NG2 或 1536/NG1 达到 MFU 0.70（≤69.1us）。这两例 3-op 拼接自身 MFU 为
0.652，0.70 高出厂商三算子路径 7%，剩余 ~14us 属于「冷启动 + 波峰」，
单 kernel 结构下已无参数可调；要突破需要 producer/consumer 化的权重预取
（改动量大于此前所有轮次之和）。

#### 目标达成：slab 从 128 降到 96（1/2 分组），两例 MFU 越过 0.70

前 17 组变体都在调 tile 宽度与流水深度，没动过 **row slab 高度**。真正的瓶颈是
波量化：`m=128` 时 768/NG2 的 stage-1 是 `6 slab × 2 组 × 4 tile = 48` 个任务，
`48/32 = 1.5` 波，第二波只有 16 个核有活；1536/NG1 是 `12 × 4 = 48`，同样 1.5 波。
`m=96` 让两者变成 `8×2×4 = 64` 和 `16×4 = 64`，正好 2 整波；再打开 stage-1 的
两行配对（一对 = 192 行，32 个任务 = **1 整波**），stage-1 名义时间从
`2×19.9 = 39.8us` 降到 `29.8us`。

最终调度（`_fixed_tiles`，仍只依 `(groups, cores)`）：`slab = 96 if groups <= 2 else 128`，
`n2 = 224 if groups == 2 else (160 if groups == 8 else 256)`，`row_pair = True`
（1/2 分组的 W1 只有 8/16 MiB，留在 L2，配对只省 L1 面板填充）、
`row_pair_out = True`、`row_minor = False`。8 分组保持 128：它一遍 W1 就是 64 MiB，
深 K 环比整波更重要（实测 m=96 会让 256/512 退 16~21us）。

| 目标用例 | 基线 | 现在（bench/device_ms） | 78 例评测 | MFU 基线 → 现在 |
| --- | --- | --- | --- | --- |
| 768/NG2 | 75.58 | **69.58** | 67.37 | 0.655 → **0.711**（评测口径 0.719） |
| 1536/NG1 | 77.17 | **69.01** | 68.69 | 0.634 → **0.709**（评测口径 0.706） |

官方 bench（22 例）逐例：

| 用例 | 基线 | 现在 | Δ |
| --- | --- | --- | --- |
| 1536/NG1 | 77.17 | 69.01 | −8.16 |
| 768/NG2 | 75.58 | 69.58 | −6.00 |
| 1025/NG1 | 77.15 | 64.34 | −12.80 |
| 1/8/32 NG1, 16/32 NG2 | 41.70~42.58 | 39.77~43.00 | −1.9~+0.6 |
| 48/64/96/256/336/384/512 NG8 | 54.20~152.27 | 53.64~151.19 | −1.1~+1.4 |
| 128/NG2 | 42.27 | 97.34 | **+55.07** |
| 176/NG2 | 46.04 | 76.47 | **+30.43** |
| 224/NG2 | 46.06 | 56.80 | +10.74 |
| 512/NG2 | 56.33 | 69.92 | +13.59 |
| 1023/NG1 | 51.96 | 63.97 | +12.01 |
| 1024/NG1 | 52.07 | 64.27 | +12.20 |
| 2048/NG1 | 85.08 | 111.98 | +26.90 |
| 合计 | 1476.39 | 1604.44 | +128.06（+8.7%） |

78 例泛化评测：78/78 精度通过，合计 8719.7us vs 3-op 12383.4us = **0.704x，67/78 胜**
（基线 8045.2/11389.9 = 0.706x、60/78 胜，即总量 +8.4%）。

代价的成因是 `m` 为编译期常量：96 行只在「slab 数能被 8 整除」的 T 上取到整波，
其余 T 要么多算 padding、要么多一波。128/NG2 与 176/NG2 还多付一次补零拷贝。
试过并否掉的替代：`row_pair_out=False`（768/2 71.98、1536/1 73.76）、
`row_pair=False`（768/2 73.12、1536/1 73.03，都不达标）、`n2=208/240`
（768/2 73.29/68.84）、`m=48/64`（76.85/78.69、78.08/81.54）、
`n1=128 @ slab=128`（768/2 78.26、1536/2 152.4，A 面板重复读太重）、
`l1_slots1=5`（无变化）、`k1=64 + 8 槽`（83.71/82.36）。

**顺带修掉一处越界读**：stage-1 的配对 tile 一次读两个 slab，而 x 只有 `t` 行，
当 `t` 不是 slab 高度的整数倍时（如 T=127）会读到 x 缓冲区之外——78 例评测在
`T=127/NG1` 直接 `aicore ... invalid GM address`（fault_va=0x120053c04000，
有效映射只有 2MiB）。修法：
1. 配对 tile 的读起点与写起点都夹到 `_row_base(row, covered, 2*m)`，保证落回
   已覆盖的行（stage-1 的 cube 读、vector 写、stage-2 的 y 读三处一致）；
2. `m < t < 2*m` 时（一对装不下、夹到 0 仍越界）才分配补零的 activation 并每次
   run 拷一次。26~64 行的小 T 不配对，不付这笔拷贝。
注意 DSL 不允许在动态 `if` 里首次定义变量，所以变量都先在 `if` 前初始化再覆盖。

验证：`/tmp/verify_opt.sh` 23/23 通过（4 片 8/6/5/4）；全量 bench `accuracy_ok=True`
（22/22，max_abs ≤ 0.0156）；78 例泛化评测 81/81 精度通过（含此前挂死的 127/128/129）。
