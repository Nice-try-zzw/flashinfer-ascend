# Final review（attn_epilogue 优化交付）

Kernel SHA256：`da1fadd910125c6c8e9e0807f450ede76d67faf8becf4f86190b39d904c794cd`（R6 后交付版）
上游基线：`ff7776d97ebee377806035f2e5e6fe589d5b3652b11fa51a6763b6b12dd18bdd`
（branch `develop/atten_epilogue_v1`，37edfd4）

## 改动范围

`git diff --stat`：`attn_epilogue.py` +113/-4，`tests/operators/test_attn_epilogue.py` +7/-3。

1. **L0 AB 环深度（`_l0_ab_slots` + `inner1`）**：128 深 K 步只能放下 1 个 L0 AB slot 时改用 64。
2. **L1 面板双缓冲（`panel1` 收缩条件）**：`_l1_specs_bf16(...)[0] < 2` 时继续减半 panel。
3. **核数量化切分（`_stage_makespan_us` / `_balanced_tiles`）**：按「两阶段各自整波后的 per-core makespan」
   在 (slabs, n1, n2) 网格上选切分，取代固定 `row_cap`；优于原切分 3% 才替换。
4. **带宽感知代价项**：加入 per-core MTE2 字节，并按该阶段实际活跃核数折算。
5. **stage-2 L1 ring 深度（R6）**：在 `panel2 ∈ {512,256}` 与 `slots ∈ {4,3,2}` 中按「有效深度
   `min(slots, K/panel)` 优先、同深度取更宽 panel」挑最大可行 ring；panel 128 会退化，故排除。

## 不变量复核

- 未改同步原语（`tla.mutex` / `cross_flag` 用法不变）、未改 kernel 体、数据流与数值语义，只改
  tiling 与 buffer-ring 选择。
- 未改 reference、workload、容差口径或计时边界。
- `rows = ceil(t/(32*slabs))*32`：32 的倍数（保住 `bf16_fixpipe` 路径），`rows*slabs >= t`；
  `rows <= 256` 且 `rows*max(n1,n2) <= L0C_ELEMENTS`；panel1 有 `> 64` 下界。
- R6 的 ring 搜索用 `_l1_bytes(...) <= L1_BYTES` 逐档验证，且必须放在 `l1_slots2` 最终赋值之后
  （否则会被 `l1_slots2 = 3 if wide_rows else 2` 覆盖）。
- 作用域 `groups <= 2`：groups=8 的专门调度只共享 L0/L1 环深度修正（(96,8) 52→46us、(256,8) 101→84us，无回退）。

## 精度复核

- `tests/operators/test_attn_epilogue.py` 全量 23 例 passed（one-hot 稀疏权重逐位精确）。
- Torch reference 配对：7 个 dev 用例全部在容差内（`mismatch_count <= max(1, N/1e6)`，无 NaN/Inf）。
- 上游测试 `_quantize_mxfp8_reference` 缺饱和（amax∈[0.25,0.5) 时 payload 508 > 448，torch CPU cast 出 NaN），
  已按 OCP MX 语义补 `clamp(-448, 448)`，并把关键 case (768,2) 加入稀疏精确校验参数表。

## 环境备注

- 本机 `npu-smi`：dev0 Alarm（UB_PORT link down + AIC RAS 不可修复）、dev1 多次 `TsdOpen failed`、
  dev2/3/4 Warning（UB_PORT）。两轮 full test 的 shard-2 都在 dev1 上失败、换 dev2 后同分片全通过，
  判定为设备态问题而非 kernel 问题；基准统一在 dev4，各轮数字可复现（±2%）。
