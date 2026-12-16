# mqsfm 接口评审说明（mixed_quant_sparse_flash_mla）

> 用途：为在 flashinfer 仓新增 `mixed_quant_sparse_flash_mla` **torch 接口**提供评审材料。
> **评审口径**：本文评审的对象是注册到 `torch.ops.flashinfer.mixed_quant_sparse_flash_mla` 的 torch schema 本身——
> 其**全部参数**（18 个张量（含预留的 `metadata`）+ 14 个 keyword-only 属性，含 `backend`/`kernel_id`/`return_softmax_lse`）与返回 `(Tensor out, Tensor? lse)`；
> `lse` 是可选输出：schema 固定返回两个槽位，`return_softmax_lse=False`（默认）时 `lse=None`，仅 `True` 时为有效 `[s_q,h_q]` fp32 张量；
> 框架分发参数 `backend`/`kernel_id` 虽不参与算子语义校验，但属于 torch 接口正式参数，纳入评审范围。
> 本文描述的是当前 `catlass/mqsfm` 分支已实现并验证的接口，代码来源：
> - 公开封装 `flashinfer/attention/catlass_mqsfm.py`
> - 算子声明与 host 契约 `flashinfer/operators/attention/mixed_quant_sparse_flash_mla/operator.py`
> - 执行入口 `flashinfer/catlass_dsl/attention/mixed_quant_sparse_flash_mla/kernels.py`
> - runner `flashinfer/catlass_dsl/attention/mixed_quant_sparse_flash_mla/runner.py`

---

## 1. 定位与职责边界

本算子是 Ascend950 上的**混合量化稀疏 Flash MLA**（Core Attention）算子，负责 DeepSeek-V4.1 解码/预填链路中的 Core Attn 段。它与另外两个 CATLASS 算子组成完整替换链：

```
attn_prologue (Q Norm/Q RoPE + KV cache write, 528B)
    -> mixed_quant_sparse_flash_mla (本算子, Core Attn, 输出 bf16 + lse)
    -> attn_epilogue (inverse RoPE + 两路 MXFP8 Wo)
```

**与被替换算子组合的关系**：主线 FlashMLA `fused_norm_rope_attn_rope_cast_decode` 是单算子融合
Q Norm + Q RoPE + Core Attn + O RoPE + O Cast(FP8)。本算子只承担其中的 Core Attn：
- Q 的 Norm/RoPE 在 prologue 完成，本算子吃**已 RoPE 的 q**；
- O 的 inverse RoPE 与 FP8 量化在 epilogue 完成，本算子输出 **bf16** 而非 `out_fp8/out_sf`；
- lse 语义与 FlashMLA decode/prefill 对齐（`[s_q,h_q]` fp32，标准 log-sum-exp，含 sink 项）。

因此组合级数学等价，但不是逐 tensor 相同的接口（详见第 8 节）。

---

## 2. 接口原型

### 2.1 公开 Python API

```python
def mixed_quant_sparse_flash_mla(
    q,                       # Tensor, 必需
    ori_kv,                  # Tensor, 必需
    cmp_kv=None,
    ori_sparse_indices=None,
    cmp_sparse_indices=None,
    ori_block_table=None,
    cmp_block_table=None,
    cu_seqlens_q=None,
    cu_seqlens_ori_kv=None,
    cu_seqlens_cmp_kv=None,
    seqused_q=None,
    seqused_ori_kv=None,
    seqused_cmp_kv=None,
    cmp_residual_kv=None,
    ori_topk_length=None,
    cmp_topk_length=None,
    sinks=None,
    metadata=None,           # 预留可选输入（CATLASS 不消费）
    *,
    quant_mode=1,
    cmp_ratio=1,
    ori_mask_mode=0,
    cmp_mask_mode=0,
    ori_win_left=-1,
    ori_win_right=-1,
    layout_q="TND",
    layout_kv="PA_BBND",
    softmax_scale=None,
    rope_head_dim=64,
    topk_value_mode=1,
    return_softmax_lse=False,
    backend="auto",
    kernel_id=None,
)
# 默认 -> Tensor(out)
# return_softmax_lse=True -> tuple[Tensor(out), Tensor(lse)]
```

### 2.2 Torch schema

```
flashinfer::mixed_quant_sparse_flash_mla(
    Tensor q, Tensor ori_kv, Tensor? cmp_kv=None,
    Tensor? ori_sparse_indices=None, Tensor? cmp_sparse_indices=None,
    Tensor? ori_block_table=None, Tensor? cmp_block_table=None,
    Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_ori_kv=None,
    Tensor? cu_seqlens_cmp_kv=None, Tensor? seqused_q=None,
    Tensor? seqused_ori_kv=None, Tensor? seqused_cmp_kv=None,
    Tensor? cmp_residual_kv=None, Tensor? ori_topk_length=None,
    Tensor? cmp_topk_length=None, Tensor? sinks=None, Tensor? metadata=None,
    *, int quant_mode=1, int cmp_ratio=1, int ori_mask_mode=0,
    int cmp_mask_mode=0, int ori_win_left=-1, int ori_win_right=-1,
    str layout_q="TND", str layout_kv="PA_BBND", float? softmax_scale=None,
    int rope_head_dim=64, int topk_value_mode=1, bool return_softmax_lse=False,
    str? backend="auto", str? kernel_id=None,
) -> (Tensor, Tensor?)
```

> 共 18 个张量参数（前 2 个必需，含预留的 `metadata`）+ 14 个关键字属性（含 `return_softmax_lse`）。

### 2.3 torch 接口参数总览（评审口径）

以 `_SCHEMA` 为准，torch 接口共暴露 **32 个入参 + 2 个返回槽位**：

| 段 | 参数（按 schema 顺序） | 数量 |
|---|---|---|
| 张量位置参数（必需） | `q`, `ori_kv` | 2 |
| 张量位置参数（可选 `Tensor?`） | `cmp_kv`, `ori_sparse_indices`, `cmp_sparse_indices`, `ori_block_table`, `cmp_block_table`, `cu_seqlens_q`, `cu_seqlens_ori_kv`, `cu_seqlens_cmp_kv`, `seqused_q`, `seqused_ori_kv`, `seqused_cmp_kv`, `cmp_residual_kv`, `ori_topk_length`, `cmp_topk_length`, `sinks`, `metadata`（预留，CATLASS 不消费） | 16 |
| keyword-only 属性（`*` 之后，均有默认值） | `quant_mode`, `cmp_ratio`, `ori_mask_mode`, `cmp_mask_mode`, `ori_win_left`, `ori_win_right`, `layout_q`, `layout_kv`, `softmax_scale`, `rope_head_dim`, `topk_value_mode`, `return_softmax_lse`, `backend`, `kernel_id` | 14 |
| 返回槽位 | `(Tensor out, Tensor? lse)`；`lse` 仅 `return_softmax_lse=True` 时有效 | 2 |

> `backend`/`kernel_id` 为框架分发参数（选择 kernel 实现、graph capture 绑定），不参与 `_contract()` 校验，
> 但作为 torch schema 的正式参数列入本节与字段表（分组 ATTR(OPTIONAL)）。
> `metadata` 作为预留可选张量输入接受（ABI 占位），不进入 kernel/signature；`return_softmax_lse` 控制可选 `lse` 输出。

---

## 3. 输入与输出

### 3.1 输入张量

| 参数 | 必需 | 形状 | dtype | 说明 |
|---|---|---|---|---|
| `q` | 是 | TND `[T,N1,512]` / BSND `[B,S1,N1,512]` | bf16/fp16 | 已做 Q Norm/Q RoPE 的 query；`N1`=1..128；最后一维恒 512 |
| `ori_kv` | 是 | PA_BBND `[pages,page,1,528]`；非分页 `[rows,1,528]` | uint8 | 原始滑动窗口 KV 记录：512B E4M3 数据 + 16B packed E8M0 scale |
| `cmp_kv` | 否 | PA_BBND `[pages,page,1,288]`；非分页 `[rows,1,288]` | uint8 | 压缩长上下文 KV 记录：256B E2M1(FP4) + 32B E4M3 scale |
| `ori_sparse_indices` | 否 | `[T,topk]` int32 | int32 | 原始侧稀疏索引（OS 路由）；`topk>=1` |
| `cmp_sparse_indices` | 否 | `[T,topk]` int32 | int32 | 压缩侧 top-k 索引；`topk>=1` |
| `ori_block_table` | PA_BBND 时必需 | `[batch,pages]` | int32 | 原始侧逻辑页→物理页映射 |
| `cmp_block_table` | 有 cmp_kv 且 PA_BBND 时必需 | `[batch,pages]` | int32 | 压缩侧页表 |
| `cu_seqlens_q` | TND 时与 seqused_q 二选一 | `[batch+1]` | int32 | query 累计序列长度 |
| `cu_seqlens_ori_kv` | TND-KV 时二选一 | `[batch+1]` | int32 | 原始 KV 累计长度 |
| `cu_seqlens_cmp_kv` | TND-KV 且有 cmp 时二选一 | `[batch+1]` | int32 | 压缩 KV 累计长度 |
| `seqused_q` | TND 时与 cu_seqlens_q 二选一 | `[batch]` | int32 | query 有效长度 |
| `seqused_ori_kv` | PA_BBND 时必需 | `[batch]` | int32 | 原始 KV 有效长度 |
| `seqused_cmp_kv` | PA_BBND 且有 cmp 时必需 | `[batch]` | int32 | 压缩 KV 有效长度 |
| `cmp_residual_kv` | 否 | `[batch]` | int32 | 压缩侧尾部残差长度（causal cmp 时参与边界计算） |
| `ori_topk_length` | 否 | `[total_rows]` | int32 | 每个 query 原始侧实际有效 topk 数 |
| `cmp_topk_length` | 否 | `[total_rows]` | int32 | 每个 query 压缩侧实际有效 topk 数 |
| `sinks` | 否 | `[N1]` | fp32 | per-head attention sink 偏置；参与 softmax 与 lse |
| `metadata` | 否（预留） | 任意（当前 `int32 [1024]` 约定） | 任意 | 预留可选输入（ABI 占位）；接受但不被 CATLASS kernel 消费，不进入 signature/缓存键 |

关于长度语义：`total_rows = T`（TND）或 `B*S1`（BSND）；所有 `*topk_length` 与索引张量的行数必须等于 `total_rows`。

### 3.2 输出张量

| 输出 | 形状 | dtype | 说明 |
|---|---|---|---|
| `out` | 与 q 同形 `[T,N1,512]` / `[B,S1,N1,512]` | 与 q 同 dtype | Core Attn 输出（bf16/fp16）；**非 FP8**，FP8 cast 在 epilogue；始终返回 |
| `lse`（可选） | `[total_rows, N1]` = `[s_q,h_q]` | fp32 | 标准 log-sum-exp（含 sink 项）；**仅 `return_softmax_lse=True` 时返回有效值，默认返回 `None`** |

**可选输出语义**：torch schema 返回槽位固定为 `(Tensor out, Tensor? lse)`；`return_softmax_lse=False`（默认）时公开 Python API 只返回 `out`，为 `True` 时返回 `(out, lse)`。schema 层第二槽位为 `Tensor?`（None 占位），以兼容静态返回类型。

**输出对象语义（评审注意）**：底层 `attention_run` 用按形状轮转的 4 缓冲池（`_OUT_POOL_SLOTS=4`）
分配 out/lse；但经公开 runner 调用时，相同参数会命中 `_matching` 并复用同一个 `prepared`，
返回对象地址稳定（`captured is prepared.output`），graph capture 依赖此稳定性。
只有参数变化触发重新 prepare 时才会取池中另一个缓冲。调用方若跨不同参数集保留结果，仍建议 clone。

**边界值下的输出**：若一个 query 不 attend 任何 KV（全空），`out=0`、`lse=sink`
（此点与 FlashMLA 文档 `lse=+inf` 不同，见第 8 节未对齐项）。

---

## 4. 参数描述（属性）

| 属性 | 默认 | 取值域 | 说明 |
|---|---|---|---|
| `quant_mode` | 1 | 仅 1 | 量化模式；当前只实现 1（528B FP8 / 288B FP4 混合量化） |
| `cmp_ratio` | 1 | ≥1 | 压缩比，压缩 KV 长度相对原始长度的倍率 |
| `ori_mask_mode` | 0 | 0/3/4 | 原始侧 mask：0=全量可见，3=causal，4=右对齐滑窗 |
| `cmp_mask_mode` | 0 | 0/3 | 压缩侧 mask：0=按 topk，3=causal；为 3 时要求 `ori_mask_mode∈{3,4}` |
| `ori_win_left` | -1 | mode=4 时 ≥0 | 滑窗左界；仅 mode=4 使用，其余模式被忽略并归一为 -1 |
| `ori_win_right` | -1 | mode=4 时 ≥0 | 滑窗右界；同上 |
| `layout_q` | "TND" | TND/BSND | query 布局 |
| `layout_kv` | "PA_BBND" | TND/BSND/PA_BBND | KV 布局；非分页时必须与 layout_q 相同 |
| `softmax_scale` | None | >0 或 None | SDPA 缩放；None 时取 `512**-0.5` |
| `rope_head_dim` | 64 | 仅 64 | RoPE 头维度；为对齐 FlashMLA 对外暴露，但实现仅支持 64 |
| `topk_value_mode` | 1 | 1/2 | 1=索引为逻辑 token 序号（查页表），2=索引为物理 KV 行号（直读） |
| `return_softmax_lse` | False | True/False | 可选 lse 输出开关；False 只返回 out，True 返回 (out, lse) |
| `backend` | "auto" | auto/指定后端 | 后端选择 |
| `kernel_id` | None | - | 指定 kernel id（用于 prepare/graph capture 绑定） |

记录格式常量：`GM_ORI_BYTES=528`、`GM_CMP_BYTES=288`；UB 内原始记录行 stride 为 `ORI_REC_BYTES=544`（32B 对齐），GM 语义宽度仍为 528。

---

## 5. 接口约束（host API 校验）

公开入口在分配输出之前执行契约校验（失败抛出 `ValueError`，消息即下表内容），按类别：

### 5.1 q 与布局
- q 必须是 `[T,N1,512]` 或 `[B,S1,N1,512]`；`N1∈[1,128]`；dtype 为 bf16/fp16
- `layout_q∈{TND,BSND}`；`layout_kv∈{TND,BSND,PA_BBND}`
- 非分页时 `layout_q` 必须等于 `layout_kv`
- TND 需 `cu_seqlens_q` 或 `seqused_q`；BSND 需 q 为 4 维

### 5.2 KV 记录
- `ori_kv` 必需；528 字节记录；uint8；`shape[-2]==1`（单 KV head）
- `cmp_kv` 若提供：288 字节记录、uint8、单 KV head
- 无 `cmp_kv` 时不得传 `cmp_sparse_indices`，且 `cmp_mask_mode` 必须为 0
- 只支持单 KV head（`num_kv_heads==1`）

### 5.3 索引与长度
- `ori_sparse_indices`/`cmp_sparse_indices`：int32 `[T,topk]`，行数=`total_rows`，`topk>=1`
- `ori_topk_length`/`cmp_topk_length`：int32 `[total_rows]`
- `ori_sparse_indices` 与 `cmp_kv` 同时存在时必须也提供 `cmp_sparse_indices`
- `sinks`：float32 `[N1]`，非 contiguous 报错

### 5.4 页表与长度缓冲
- PA_BBND：需 `ori_block_table`（int32 `[batch,pages]`）、`seqused_ori_kv`；有 cmp 时还需 `cmp_block_table`、`seqused_cmp_kv`
- `cu_seqlens_*` 长度=`batch+1`，`seqused_*`/`cmp_residual_kv` 长度=`batch`，均为 int32

### 5.5 属性组合
- `quant_mode==1`；`cmp_ratio>=1`
- `ori_mask_mode∈{0,3,4}`，`cmp_mask_mode∈{0,3}`
- `cmp_mask_mode==3` 要求 `ori_mask_mode∈{3,4}`
- `ori_mask_mode==4` 要求 `ori_win_left/right>=0`
- `topk_value_mode∈{1,2}`；为 2 时强制 `layout_q=TND`、`layout_kv=PA_BBND` 且必须有稀疏索引
- `rope_head_dim==64`；`softmax_scale>0`（或 None）

### 5.6 mask/窗口语义修复（本次新增约束）
仅 `ori_mask_mode=4` 消费窗口边界。`resolve_ori_window()` 统一执行入口与 host plan 的语义：
mode=0（全量）/3（causal）时无论调用方传入何值，`ori_win_left/right` 都被归一为 `-1`，
避免无关窗口值污染 plan 缓存键与 host 窄页裁剪。

---

## 6. 低性能场景说明

| 场景 | 原因 | 规避/建议 |
|---|---|---|
| `topk_value_mode=2`（物理行号直读） | 需整表物化 KV，无法按索引紧凑反量化 | 仅在确有物理 slot 索引时使用；否则用 mode=1 |
| FP4 压缩记录（288B）特定调度 | 需命中 bulk prefetch / 批量 CSA decode 路径，否则内核拒绝 | 大 T 自动合成 0 长度压缩侧转批量 kernel；极端形态退回稠密反量化路径（正确但更慢） |
| 小 batch decode 长度归约 | 判断全空 KV 需长度归约，已用 D2H 取 max 省掉 ReduceSum kernel，但仍有约 4µs 主机同步 | 稀疏索引路径可跳过该归约 |
| `heads<4`（如 N1=1） | cube 的 M 无法落入 16 行分形，实测 heads=1 触发 CUBE 指令非法 | host 侧把 head 维补零到 16 计算，再回写真实 head；有额外 padding 开销 |
| 非 PA_BBND KV / 非 TND q | 走通用 kernel 分块逻辑，不复用批量 decode 流水 | 优先使用 TND q + PA_BBND KV（主线配置） |
| 长 q span / 超窗口 | 批量 kernel 每 query 只装一个 ≤KV_BLOCK 的 ORI tile，更大窗口转通用 kernel 分块 | 窗口 ≤KV_BLOCK(128) 时可走快速批量路径 |
| 显式 `cu_seqlens_*` 而非 seqused | replay 时无法由设备算子重算，需调用方自行原地更新 | 传 NPU 上的 `seqused_*`，让 cu 在 launch 前设备侧重算 |
| 图模式未 prepare | capture 时参数地址未绑定会报错 | capture 前用 `runner.prepare(...)` 绑定固定参数 |

---

## 7. 未支持类型 / 明确拒绝的场景

- **dtype**：q 仅 bf16/fp16；KV 记录仅 uint8（内部可 int8）；sinks 仅 fp32；索引/长度/页表仅 int32
- **head_dim**：仅 512
- **num_kv_heads**：仅 1
- **quant_mode**：仅 1
- **rope_head_dim**：仅 64
- **mask 模式**：ori∈{0,3,4}，cmp∈{0,3}；其它值拒绝
- **`ori_mask_mode` 取值含义**：0=全量、3=causal、4=右对齐滑窗；不支持其它 mask 编码
- **布局组合**：非分页时 q/kv 布局必须一致；`topk_value_mode=2` 仅 TND+PA_BBND
- **metadata(plan)**：作为预留可选输入接受，但任意取值均被忽略（CATLASS 自带 launch plan，不消费该 plan）

---

## 8. 边界值场景说明

| 边界 | 行为 |
|---|---|
| 全空 KV（ori/cmp 可见长度均 0 且无稀疏索引） | host 侧短路返回 `out=0`、`lse=sink`；避免空任务触发 SyncAll 跨核栅栏挂死 |
| `total_rows==0` | 从池分配 query 形状的 out/lse 直接返回 |
| `heads<4` | 补零到 16 计算，回写真实 head（兼容 N1=1..3） |
| `heads==1` | 同上，避免 cube 非法指令 |
| 稀疏索引路径 | 跳过全空 KV 的长度归约（不可能全空） |
| `ori_mask_mode=0` | 全量可见，`pre_tok=q_len,next_tok=kv_len`，窗口参数被忽略 |
| `ori_mask_mode=3` | causal，`next_tok=kv_len-q_len` |
| `ori_mask_mode=4` | 右对齐滑窗，`left/right` 裁剪，窗口越界按 clamp 处理 |
| `sinks=None` | 内部以 0 填充参与计算；lse 语义相应不含 sink 偏置 |
| `topk_length` 小于索引宽度 | 仅前 `topk_length` 个索引生效，其余忽略 |
| 页大小为 1 / 1024 | 均支持（`kv_pages` 可配），非分页与分页路径分别处理 |
| 输出缓冲 | 相同参数命中 runner matching，返回对象地址稳定；不同参数重新 prepare 时取 4 缓冲池另一槽，跨参数集保留结果需 clone |

**与 FlashMLA 的已知数值差异**：FlashMLA 文档称 no-KV 时 `lse=+inf`；本算子为 `lse=sink`。
若评审要求逐值对齐，需在全空 KV 短路分支改为 `+inf`（当前为保持已验证行为未改）。

---

## 9. Host API 异常处理

### 9.1 校验层级与失败时机
1. **契约校验（dispatch 前）**：`metadata_reason()` → `_contract()` 逐条返回错误消息，
   `_mqsfm_meta()` 遇非 "supported" 抛 `ValueError(reason)`；失败发生在**输出分配之前**，无显存副作用。
2. **内核入口校验**：`attention_run`/`run`/`run_records` 再次校验张量 contiguous、dtype、维度、route 所需 topk_length，
   抛 `ValueError` / `NotImplementedError`。
3. **调度失败**：不支持的记录格式/调度组合抛 `ValueError`（如 FP4 记录需要 bulk prefetch 调度）。

### 9.2 典型异常消息示例
- `mixed-quant sparse MLA requires q [T, N1, 512] or [B, S1, N1, 512]`
- `mixed-quant sparse MLA requires 1..128 query heads`
- `mixed-quant sparse MLA implements quant_mode=1`
- `cmp_mask_mode=3 requires ori_mask_mode=3 or 4`
- `ori_mask_mode=4 requires non-negative window bounds`
- `topk_value_mode=2 requires TND queries and PA_BBND KV`
- `mixed-quant sparse MLA implements rope_head_dim=64`
- `FP4 compressed records need the bulk prefetch schedule`
- graph capture 未 prepare：`mixed-quant sparse MLA must be prepared with the captured arguments before graph capture`

### 9.3 图模式（ACLGraph）异常
- capture 期间调用未 prepare 的参数集 → `RuntimeError`
- 在 capture 期间调用 `prepare()` → `RuntimeError`
- 由 `seqused_*` 派生的 `cu_seqlens_*` 若源不在 NPU：capture 抛 `RuntimeError`；eager 复用抛 `RuntimeWarning`

### 9.4 长度原地更新的告警
eager 复用检测到 `seqused_*` 原地变化、`cu_*` 需在 launch 前重算时，会发出 `RuntimeWarning`
（告知派生 cu 已重算；显式传入的 cu 需调用方自行更新）。

### 9.5 metadata(plan) 预留说明
`metadata` 张量作为**预留可选输入**保留在公开 schema 中（`Tensor? metadata=None`），但内核从不读取 CANNBotDSL 的 A5 smla plan：
- `attention_run` 原仅将其用于 `id(metadata)` 缓存键与 dtype/ndim 校验；
- `run` 原将其 reshape/contiguous 成 1024 长度 buffer 后传入即被丢弃。
CATLASS 自带 launch plan，故该参数不参与计算。当前实现中它进入 schema 与公开 API 签名以预留 ABI 兼容性，
但**不进入 signature/缓存键、不传给 kernel**。adapter 侧透传 `task_metadata`，并保留 plan 查找作为
`wait_for_device_metadata(ATTENTION, ...)` 的 id 锚点。

---

## 10. 评审检查清单（建议）

- [ ] 可选 lse 输出（schema `(Tensor, Tensor?)` + `return_softmax_lse` 开关）是否与 flashinfer 其它 MLA 算子风格一致
- [ ] lse 全空 KV 语义（sink vs +inf）是否需与 FlashMLA 逐值对齐
- [ ] out 为 bf16 而非 FP8+scale 是否在组合级文档中被接受
- [ ] 18 张量参数（含预留 metadata）+ 14 属性的接口规模是否可简化
- [ ] 算子名去除 `_catlass` 后缀（`flashinfer::mixed_quant_sparse_flash_mla`）是否与其它算子命名一致
- [ ] 输出对象语义（runner matching 稳定 / 底层 4 缓冲池）是否需在公开文档显著标注
- [ ] graph capture 的 prepare 前置要求是否纳入接口文档
