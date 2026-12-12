# ITERATIONS

## Milestones

| Iter | Stage | Kernel SHA256 | Command | Result | Evidence |
| --- | --- | --- | --- | --- | --- |
| 1 | design | ff7776d97ebe | python3 ../gate.py design --workspace . | passed | evidence/design/gate-design.log |
| 2 | skeleton | ff7776d97ebe | bash /tmp/wsrun.sh python3 tools/skeleton_gemm.py --cases 1536x1,768x2 --output evidence/design/skeleton.json | passed | evidence/design/skeleton.json |
| 3 | focused test | ff7776d97ebe | bash /tmp/wsrun.sh python3 -m pytest tests/operators/test_attn_epilogue.py -k sparse -q | passed | evidence/focused/focused-test.log |
| 4 | full test #1 | ff7776d97ebe | 4 分片 bash /tmp/fulltest1.sh（pytest -k sparse / nondefault_stream or full_cube_grid / generic_pipeline / graph_capture or catalog） | passed | evidence/fulltest-1/shard-1.log |
| 5 | merge | addfd2b6b32b | not_applicable：DESIGN 声明 merge_required: false，自然划分即单 kernel，无需融合 | passed | - |
| 6 | full test #3 | acd04e56b7a4 | 4 分片 bash /tmp/fulltest3.sh（同 #1 的分片表达式，23 例） | passed | evidence/fulltest-3/shard-1.log |
| 7 | focused test | acd04e56b7a4 | python3 -m pytest tests/operators/test_attn_epilogue.py -k sparse -q（8 例） | passed | evidence/final/focused-test.log |
| 8 | benchmark | acd04e56b7a4 | bash /tmp/wsrun.sh python3 tools/bench.py --device 4 --iters 30 --ref-iters 3 --output evidence/final/result.json | passed | evidence/final/result.json |
| 9 | final review | acd04e56b7a4 | 静态复核 git diff + profiling 复核 + 精度复核 | passed | evidence/final/review.md |
| 10 | full test #2 | addfd2b6b32b | 4 分片 bash /tmp/final_verify.sh（23 例；shard-2 首次因 dev1 TsdOpen 设备故障 rc=3，换 dev2 重跑 6 例通过） | passed | evidence/fulltest-2b/shard-1.log |
| 11 | focused test | addfd2b6b32b | python3 -m pytest tests/operators/test_attn_epilogue.py -k sparse -q（8 例） | passed | evidence/final/focused-test.log |
| 12 | benchmark | addfd2b6b32b | bash /tmp/wsrun.sh python3 tools/bench.py --device 4 --iters 30 --ref-iters 3 --output evidence/final/result.json（7 例配对） | passed | evidence/final/result.json |
| 13 | final review | addfd2b6b32b | 静态复核 git diff（+95/-4）+ 28/32/36 核验 + msprof profiling 复核 | passed | evidence/final/review.md |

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
| 2 | stage-1 L1 面板双缓冲（panel1 按 streaming slot 收缩） | `_l1_specs_bf16` 在 m=256/n1=160/panel=512 时 streaming_slots=1，面板加载与 MMAD 无法重叠；mte2 为第一 pipe(43%) | 0.476 | 0.442 | adopted | evidence/round-002/result.json |
| 3 | 两阶段 union 核数量化切分（row slab + n1/n2） | stage-1 42 tile/32 核 → 2 波（理论 1.31 波）；busiest core cube 68.3us vs 理想 48.4us | 0.442 | 0.434 | adopted | evidence/round-003/result.json |
| 4 | 让量化切分参与 pipeline_epilogue 竞争 + 等代价偏向大 tile | (1536,1) pipeline 切分 48 tile/32 核 → 1.5 波；枚举出 m=192/slabs=8/n1=n2=256 两阶段整波 | 0.434 | 0.405 | adopted | evidence/round-004/result.json |
| 5 | 带宽感知切分（每核 MTE2 字节 + 阶段活跃核折算） | cube 已到 48.41us 下界后 mte2 成第一 pipe（56us/74%），切分代价只算 cube 会选到 y/WoB 流量翻倍的小 n2 | 0.405 | 0.401 | adopted | evidence/round-005/result.json |

## Final Verdict

- 模式：target；5 轮已记录优化全部 adopted。交付 kernel SHA256：`addfd2b6b32b05ac3539259a944b91981e3fb18be98a98b7bc9e6d8e2eb9c66e`
  （`solution.json` 已同步；相对上游 `ff7776d9` 为 +95/-4 行）。
- 关键 case（32 cube，msprof 隔离 kernel 时长；括号内为 bench 稳态 device_ms）：
  - **T=768, NG=2：144.85us → 72.78us（bench 72us），1.99x，MFU@432T = 92.2%（bench 93.2%）**，
    目标「< 85us」达成；cube busy 48.41us = 混合精度理论下界，32 个 block 负载均衡。
  - **T=1536, NG=1：98.40us → 72.26us（bench 71us），1.36x，MFU@432T = 92.9%（bench 94.5%）**。
  - T=1024, NG=1（补充观测）：59.0us → 53us，MFU 84.4%。
- dev 全量（32 cube）：sum_device_ms 0.514 → 0.401（-22.0%），mean_end2end_ms 0.075 → 0.061（-18.7%），
  7 例精度全部通过（`mismatch_count <= max(1, N/1e6)`，无 NaN/Inf）。
- 核数无关性（同一份代码，`cores` 全符号化，无 `== 32` 硬编码进入本算子 groups≤2 的切分路径）：
  - 32 核（实测）：T=1536,NG=1 71us（MFU 94.5%）；T=768,NG=2 72us（MFU 93.2%）；T=1024,NG=1 53us。
  - 28 核（实测）：T=1536,NG=1 80us（MFU 83.9%）；T=768,NG=2 84us（MFU 79.9%）；T=1024,NG=1 58us；
    dev sum 0.445（基线 28 核下 T=1536,NG=1 178.7us / T=768,NG=2 146.9us）。
  - 36 核：`tiling` 与编译全通过（`tools/compile_check.py --cores 36`，4 个 shape 均 compiled，
    L1/L0C/UB 常量校验无溢出）；本机仅 32 个 cube，实测 36-block launch 会 aicore trap，属平台限制。
- 全量测试：full test #1（基线）、#3（R4 后）、#2（R5 后交付源码）各 23 例 passed；
  focused test（交付源码）8 例 passed。
- 剩余瓶颈与下一步：cube 已贴住 48.41us 混合精度下界，mte2 占比 66~75% 成为唯一约束；
  再提升需削减 stage-1 的 A 读放大（x 被 `1024/n1` 个 tile 重复读）或 woa 的 slab 重复读，
  例如跨核共享 L2 面板 / K-outer 复用 A 的 kernel 体级改造（本阶段只动 tiling 与 buffer 环深度）。
- 知识沉淀：`CANNBOT_KNOWLEDGE_ROOT` 未配置、catlass-dsl 知识库本机不可用，未写 learned 条目；
  可复用结论记录在本文件与 `evidence/final/review.md`。
