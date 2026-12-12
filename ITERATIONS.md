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
