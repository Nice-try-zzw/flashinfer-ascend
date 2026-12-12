# Final review（attn_epilogue 优化交付）

Kernel SHA256：`addfd2b6b32b05ac3539259a944b91981e3fb18be98a98b7bc9e6d8e2eb9c66e`（R5 后交付版；R4 中间版为 acd04e56）
上游基线：`ff7776d97ebee377806035f2e5e6fe589d5b3652b11fa51a6763b6b12dd18bdd`
（branch `develop/atten_epilogue_v1`，37edfd4）

## 改动范围

`git diff --stat`：`attn_epilogue.py` +95/-4，`tests/operators/test_attn_epilogue.py` +7/-3。

1. **L0 AB 环深度（`_l0_ab_slots` + `inner1`）**：128 深 K 步只能放下 1 个 L0 AB slot 时改用 64，
   让 MMAD 与 L1→L0 拷贝重叠。`l0_slots` 仍由 kernel 内的 `p.l0k` 推出，kernel 体未改。
2. **L1 面板双缓冲（`panel1` 收缩条件）**：`_l1_specs_bf16(...)[0] < 2` 时继续减半 panel，
   保证 stage-1 至少 2 个 streaming slot。
3. **核数量化切分（`_stage_makespan_us` / `_balanced_tiles`）**：在 (slabs, n1, n2) 网格上按
   「两阶段各自 round-up 到整波的 per-core makespan」选切分，取代固定 `row_cap` 经验值；
   优于原切分 3% 以上才替换（并关闭 `pipeline_epilogue`）。
4. **带宽感知代价项（R5）**：在 cube makespan 之外加入 per-core MTE2 流量，并按
   「该阶段实际活跃核数」折算（tile 数少于核数时只有活跃核发流量），修掉了
   「cube 已到界却仍选小 n2、导致 y/WoB 流量翻倍」的错选。

## 不变量复核

- 未改任何同步原语（`tla.mutex` / `cross_flag` 用法不变），未改 kernel 体、数据流与数值语义。
- 未改 reference、workload、容差口径或计时边界。
- `rows = ceil(t/(32*slabs))*32`：32 的倍数（保住 `bf16_fixpipe` 路径），`rows*slabs >= t`。
- `rows <= 256` 且 `rows*max(n1,n2) <= L0C_ELEMENTS`；L1 由既有收缩循环兜底，`panel1 > 64` 下界。
- 作用域 `groups <= 2 and t >= 256 and not row_pipeline`：groups=8 的专门调度不受切分改动影响，
  只共享 L0/L1 环深度修正（(96,8) 52→46us、(256,8) 101→84us，无回退）。
- 核数无关：`cores` 全符号化；28/32 核实测，36 核 `tools/compile_check.py` 编译通过
  （L1/L0C/UB 常量校验无溢出）。本机仅 32 cube，36-block launch 会 aicore trap（平台限制）。

## 精度复核

- `tests/operators/test_attn_epilogue.py` 全量 23 例 passed（one-hot 稀疏权重逐位精确）。
- Torch reference 配对：7 个 dev 用例全部在容差内（`mismatch_count <= max(1, N/1e6)`，无 NaN/Inf）。
- 上游测试的 `_quantize_mxfp8_reference` 缺饱和：amax∈[0.25,0.5) 时 payload 达 508 > 448，
  torch CPU cast 出 NaN（基线 kernel 必失败）。已按 OCP MX 语义补 `clamp(-448, 448)`
  （kernel 侧本就是 `SatMode.SAT`），并把关键 case (768,2) 加入稀疏精确校验参数表。

## 环境备注

- 本机 `npu-smi`：dev0 Alarm（UB_PORT link down + AIC RAS 不可修复）、dev2/3/4 Warning（UB_PORT）。
  一次 full test 分片在 dev1 上 `TsdOpen failed`（rc=3），换 dev2 后同分片 6 例全通过，
  判定为设备态问题而非 kernel 问题；基准统一在 dev4，各轮数字可复现（±2%）。
