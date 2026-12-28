"""Fused BF16 grouped projection + MXFP8 dynamic quant + W2-NZ MXFP8 projection (BF16 output).

Drop-in fused replacement for the exact 3-op chain (zero host transdata / repack, single binary):
  1. aclnnTransposeBatchMatmul: x [T, 16, 4096] (or [T, 128, 512]) x woa [16, 4096, 1024] -> [T, 16384] BF16
  2. DynamicMxQuant:            [T, 16384] BF16 -> (yq FP8, ysc E8M0)
  3. aclnnQuantMatmulWeightNz:  yq x wob ([16384, 7168] FRACTAL_NZ / [224, 1024, 16, 32])
                                with descale_wob [256, 7168, 2] E8M0 -> [T, 7168] BF16

Dedicated to ND WoA (BF16) + FRACTAL_NZ WoB (FP8 E4M3FN) on Ascend950 (32 Cube / 64 Vector).
"""

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from threading import Lock

import catlass.tla as tla
import torch
import torch_npu
from catlass.tla.runtime import from_dlpack


HEAD_DIM = 512
HEADS_PER_GROUP = 8
K1 = HEAD_DIM * HEADS_PER_GROUP
N1 = 1024
MX = 32
L1_BYTES = 512 * 1024

FP8 = tla.Float8E4M3FN
E8 = tla.Float8E8M0
BF16 = tla.BFloat16
F32 = tla.Float32
RNE = tla.params.RoundMode.CAST_RINT
QUANT_FP8 = tla.params.CastParams(
    reg_slot=tla.params.RegSlot.ZERO, round_mode=RNE, sat_mode=tla.params.SatMode.SAT
)
QUANT_FP8_ODD = tla.params.CastParams(
    reg_slot=tla.params.RegSlot.ONE, round_mode=RNE, sat_mode=tla.params.SatMode.SAT
)
LOAD_INTERLEAVED_BF16 = tla.params.NormalLoadParams(
    load_dist=tla.params.LoadDist.DIST_DINTLV_B16,
    post_mode=tla.params.PostMode.POST_MODE_UPDATE,
)
LOAD_INTERLEAVED_F32 = tla.params.NormalLoadParams(
    load_dist=tla.params.LoadDist.DIST_DINTLV_B32,
    post_mode=tla.params.PostMode.POST_MODE_UPDATE,
)
STORE_SCALE = tla.params.UnalignStoreParams()


@dataclass(frozen=True)
class Tiles:
    groups: int
    n2: int
    dim: int
    cores: int


@tla.jit
def _row(ptr, m, n, stride):
    return tla.make_tensor(
        ptr, tla.make_layout(tla.make_shape(m, n), tla.make_stride(stride, 1))
    )


@tla.jit
def _tile(ptr, m, n, tag):
    return tla.make_tensor(ptr, tla.make_layout_with_tag((m, n), ptr.dtype, tag))


@tla.jit
def _sub(tensor, r, c, m, n):
    return tla.get_tile(tensor, tla.make_coord(r, c), tla.make_shape(m, n))


@tla.jit
def _linear(ptr, extent):
    return tla.make_tensor(ptr, tla.make_layout(tla.make_shape(extent), tla.make_stride(1)))


@tla.jit
def _mx256_scale(even, odd):
    mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.UInt16)
    maximum = tla.max(even, odd).reduce(
        tla.ReductionOp.MAX, mode=tla.ReduceMode.INTRA_BLOCK, mask=mask
    )
    exponent = tla.shift_right(maximum, 7)
    emax = tla.full(8, dtype=tla.UInt16)
    scale = tla.sub(tla.max(exponent, emax), emax)
    inverse = tla.shift_left(tla.sub(tla.full(254, dtype=tla.UInt16), scale), 7)
    return maximum, scale, inverse


@tla.jit
def _mx_scale_bytes(maximum, scale):
    nan = tla.cmp(maximum, tla.full(0x7F80, dtype=tla.UInt16), "gt")
    scale = tla.where(nan, tla.full(255, dtype=tla.UInt16), scale)
    scale_bytes, _ = tla.deinterleave(scale.bitcast(tla.UInt8), scale.bitcast(tla.UInt8))
    return scale_bytes


@tla.jit
def _mx256_interleaved(even, odd, groups, payload, scales):
    abs_mask = tla.full(0x7FFF, dtype=tla.UInt16)
    abs_even = tla.bitwise_and(even.bitcast(tla.UInt16), abs_mask)
    abs_odd = tla.bitwise_and(odd.bitcast(tla.UInt16), abs_mask)
    maximum, scale, inverse = _mx256_scale(abs_even, abs_odd)
    gain = tla.gather(inverse, groups).bitcast(BF16)
    q_even = tla.mul(even, gain).to(FP8, QUANT_FP8).bitcast(tla.UInt8)
    q_odd = tla.mul(odd, gain).to(FP8, QUANT_FP8_ODD).bitcast(tla.UInt8)
    payload.store(tla.bitwise_or(q_even, q_odd))
    scales.store(_mx_scale_bytes(maximum, scale), params=STORE_SCALE)


@tla.jit
def _quantize_activations(src, payload, scales, count: tla.Constexpr[int]):
    q = _row(tla.recast_ptr(payload, dtype=tla.UInt8), 1, count, count)
    sc = _row(tla.recast_ptr(scales, dtype=tla.UInt8), 1, count // MX, count // MX)
    with tla.vec.func(mode="simd"):
        lanes = tla.arange(dtype=tla.Int16).bitcast(tla.UInt16)
        groups = tla.shift_right(lanes, 4)
        src_window = _linear(src, 256)
        for j in tla.range(0, count, 256):
            pair, src_window = src_window.load(params=LOAD_INTERLEAVED_BF16)
            _mx256_interleaved(
                pair[0], pair[1], groups,
                _sub(q, 0, j, 1, 256), _sub(sc, 0, j // MX, 1, 8),
            )


@tla.jit
def _a_scales(ptr, m, n, pitch):
    return tla.make_tensor(
        ptr,
        tla.make_layout(
            tla.make_shape((1, m), (2, n // 2)),
            tla.make_stride((1, pitch), (1, 2)),
            layoutTag=tla.arch.RowMajorMxScaleA,
            origin_shape=tla.make_shape(m, n),
        ),
    )


@tla.jit
def _b_scales_kn2(ptr, k_blocks: tla.Constexpr[int], n: tla.Constexpr[int],
                  dim: tla.Constexpr[int]):
    """Read [K//64, dim, 2] K-major pair-interleaved E8M0 scales directly into L1 nNMxScale."""
    return tla.make_tensor(
        ptr,
        tla.make_layout(
            tla.make_shape((2, k_blocks // 2), (1, n)),
            tla.make_stride((1, dim * 2), (1, 2)),
            layoutTag=tla.arch.RowMajorMxScaleB,
            origin_shape=tla.make_shape(k_blocks, n),
        ),
    )


@tla.jit
def _store_scales(gm, ub, row, col, rows, cols, stride):
    target = tla.recast_ptr(gm + row * stride + col, dtype=tla.UInt8)
    source = tla.recast_ptr(ub, dtype=tla.UInt8)
    tla.copy(
        _row(target, rows, cols, stride),
        _row(source, rows, cols, cols),
        tla.params.CopyUbToGmParams(compact=True),
    )


@tla.jit
def _copy_w2_nz_kn(dst, b, seq, col, panel: tla.Constexpr[int],
                   n: tla.Constexpr[int], k2: tla.Constexpr[int],
                   disable_l2: tla.Constexpr[bool] = True):
    """Copy a (panel, n) FP8 panel directly from [N2/32, K2/16, 16, 32] FRACTAL_NZ ([K2, N2]) into L1 zN."""
    nstrip_bytes = (k2 // 16) * 512
    base = b + (col // 32) * nstrip_bytes + (seq * (panel // 16)) * 512
    src = tla.make_tensor(
        base,
        tla.make_layout(
            tla.make_shape((16, panel // 16), (32, n // 32)),
            tla.make_stride((32, 512), (1, nstrip_bytes)),
            layoutTag=tla.arch.zN,
        ),
    )
    if tla.const_expr(disable_l2):
        tla.copy(dst, src, cache_policy=tla.params.CachePolicy.DISABLE)
    else:
        tla.copy(dst, src)


CAST_BF16_EVEN = tla.params.CastParams(
    reg_slot=tla.params.RegSlot.ZERO, round_mode=RNE, sat_mode=tla.params.SatMode.NOSAT
)
CAST_BF16_ODD = tla.params.CastParams(
    reg_slot=tla.params.RegSlot.ONE, round_mode=RNE, sat_mode=tla.params.SatMode.NOSAT
)


@tla.jit
def _zero_ub_f32(ptr, count: tla.Constexpr[int]):
    t = _row(ptr, 1, count, count)
    with tla.vec.func(mode="simd"):
        z = tla.full(0, dtype=F32)
        for j in tla.range(0, count, 64):
            _sub(t, 0, j, 1, 64).store(z)


@tla.jit
def _cast_f32_to_bf16(src, dst, count: tla.Constexpr[int]):
    d = _row(tla.recast_ptr(dst, dtype=tla.UInt16), 1, count, count)
    with tla.vec.func(mode="simd"):
        src_win = _linear(src, 128)
        for j in tla.range(0, count, 128):
            pair, src_win = src_win.load(params=LOAD_INTERLEAVED_F32)
            b_even = pair[0].to(BF16, CAST_BF16_EVEN).bitcast(tla.UInt16)
            b_odd = pair[1].to(BF16, CAST_BF16_ODD).bitcast(tla.UInt16)
            _sub(d, 0, j, 1, 128).store(tla.bitwise_or(b_even, b_odd))


@tla.jit
def _publish(flag):
    tla.sync_all_aiv(tla.pipes.MTE3, tla.pipes.MTE3)
    tla.cross_core_set_flag(flag, tla.pipes.MTE3)


# ---------------------------------------------------------------------------
# Fast M=96 Dual-Die Split-K path (FP32 AtomicMode.ADD + 4-chunk pipelined F32->BF16 cast)
# ---------------------------------------------------------------------------

@tla.jit
def _fast_w2nz_vec(ub_acc, ub_z, scratch, f8, e8, l1a_v, a_ptr, out_f32_base, out_base, yq, ysc,
                   x_rdy, x_free, vx_flags, zv_early, r_flags, fix_flags0, fix_flags1, dma_flags,
                   local_y, ready_y, out_rdy, s2_done, sub, core, ncol, valid_rows,
                   m: tla.Constexpr[int], k2: tla.Constexpr[int],
                   width: tla.Constexpr[int], dim: tla.Constexpr[int]):
    """Vector side (M=96): 2-slot P1=256 X load + 3x16 pipelined MXFP8 quant + FP32 zero + 4-chunk F32->BF16."""
    half = m // 2
    p1 = 256
    p2 = 128
    panels1 = K1 // p1  # 16
    lp0 = core * 4
    vid = core * 2 + sub
    r_cnt = (m * dim) // 64
    ux0 = _row(ub_acc, half, p1, p1)
    ux1 = _row(ub_acc + half * p1, half, p1, p1)
    a_tiles_v = [_tile(l1a_v + s * m * p1, m, p1, tla.arch.zN)
                 for s in tla.range_constexpr(2)]
    vr0, vr1, vf0, vf1 = vx_flags
    tla.set_flag(vf0)
    tla.set_flag(vf1)
    row_off = sub * half
    if valid_rows == m:
        for base_v in tla.range(0, panels1, 2):
            for sv in tla.range_constexpr(2):
                pv = base_v + sv
                if pv >= 2:
                    tla.cross_core_wait_flag(x_free[sv], tla.pipes.MTE3)
                if tla.const_expr(sv == 0):
                    tla.wait_flag(vf0)
                    tla.copy(ux0, _row(a_ptr + row_off * width + pv * p1, half, p1, width))
                    tla.set_flag(vr0)
                    tla.wait_flag(vr0)
                    tla.copy(_sub(a_tiles_v[0], row_off, 0, half, p1), ux0)
                    tla.set_flag(vf0)
                else:
                    tla.wait_flag(vf1)
                    tla.copy(ux1, _row(a_ptr + row_off * width + pv * p1, half, p1, width))
                    tla.set_flag(vr1)
                    tla.wait_flag(vr1)
                    tla.copy(_sub(a_tiles_v[1], row_off, 0, half, p1), ux1)
                    tla.set_flag(vf1)
                tla.cross_core_set_flag(x_rdy[sv], tla.pipes.MTE3)
    else:
        sub_valid = valid_rows - row_off
        if sub_valid < 0:
            sub_valid = tla.as_numeric(0)
        if sub_valid > half:
            sub_valid = tla.as_numeric(half)
        for base_v in tla.range(0, panels1, 2):
            for sv in tla.range_constexpr(2):
                pv = base_v + sv
                if pv >= 2:
                    tla.cross_core_wait_flag(x_free[sv], tla.pipes.MTE3)
                if tla.const_expr(sv == 0):
                    tla.wait_flag(vf0)
                    if sub_valid > 0:
                        tla.copy(_sub(ux0, 0, 0, sub_valid, p1),
                                 _row(a_ptr + row_off * width + pv * p1, sub_valid, p1, width))
                    tla.set_flag(vr0)
                    tla.wait_flag(vr0)
                    tla.copy(_sub(a_tiles_v[0], row_off, 0, half, p1), ux0)
                    tla.set_flag(vf0)
                else:
                    tla.wait_flag(vf1)
                    if sub_valid > 0:
                        tla.copy(_sub(ux1, 0, 0, sub_valid, p1),
                                 _row(a_ptr + row_off * width + pv * p1, sub_valid, p1, width))
                    tla.set_flag(vr1)
                    tla.wait_flag(vr1)
                    tla.copy(_sub(a_tiles_v[1], row_off, 0, half, p1), ux1)
                    tla.set_flag(vf1)
                tla.cross_core_set_flag(x_rdy[sv], tla.pipes.MTE3)
    tla.wait_flag(vf0)
    tla.wait_flag(vf1)

    # Half 0 (cols 0..255): 3x16 pipelined quant while Cube computes h_t=31 (res1_1)
    fchunks = half // 16  # 3
    cr_v = 16
    cc_h = cr_v * 256     # 4096 BF16 per 16x256 chunk
    for ci_v in tla.range_constexpr(fchunks):
        tla.cross_core_wait_flag(fix_flags0[ci_v], tla.pipes.VECTOR)
        _quantize_activations(ub_acc + ci_v * cc_h, f8 + ci_v * cc_h,
                              e8 + ci_v * (cc_h // MX), cc_h)
        tla.set_flag(dma_flags[ci_v])
        tla.wait_flag(dma_flags[ci_v])
        r_cur = row_off + ci_v * cr_v
        for p_c in tla.range_constexpr(2):
            pbase = yq.ptr + (lp0 + p_c) * (m * p2) + r_cur * p2
            tla.copy(_row(pbase, cr_v, p2, p2),
                     _row(f8 + ci_v * cc_h + p_c * p2, cr_v, p2, 256))
        _store_scales(ysc.ptr, e8 + ci_v * (cc_h // MX), r_cur, ncol // MX,
                      cr_v, 256 // MX, k2 // MX)

    # Half 1 (cols 256..511): 3x16 pipelined quant as soon as res1_1 chunks arrive
    ub_acc1 = ub_acc + half * 256
    f8_1 = f8 + half * 256
    e8_1 = e8 + (half * 256) // MX
    for ci_v in tla.range_constexpr(fchunks):
        tla.cross_core_wait_flag(fix_flags1[ci_v], tla.pipes.VECTOR)
        _quantize_activations(ub_acc1 + ci_v * cc_h, f8_1 + ci_v * cc_h,
                              e8_1 + ci_v * (cc_h // MX), cc_h)
        tla.set_flag(dma_flags[ci_v])
        tla.wait_flag(dma_flags[ci_v])
        r_cur = row_off + ci_v * cr_v
        for p_c in tla.range_constexpr(2):
            pbase = yq.ptr + (lp0 + 2 + p_c) * (m * p2) + r_cur * p2
            tla.copy(_row(pbase, cr_v, p2, p2),
                     _row(f8_1 + ci_v * cc_h + p_c * p2, cr_v, p2, 256))
        _store_scales(ysc.ptr, e8_1 + ci_v * (cc_h // MX), r_cur, (ncol + 256) // MX,
                      cr_v, 256 // MX, k2 // MX)
    tla.cross_core_set_flag(local_y, tla.pipes.MTE3)
    _publish(ready_y)

    # Zero FP32 accumulation buffer during Stage 2 idle window (0ns on critical path)
    _zero_ub_f32(ub_z, r_cnt)
    tla.set_flag(zv_early)
    tla.wait_flag(zv_early)
    tla.copy(_row(out_f32_base + vid * r_cnt, 1, r_cnt, r_cnt),
             _row(ub_z, 1, r_cnt, r_cnt))
    tla.sync_all_aiv(tla.pipes.MTE3, tla.pipes.MTE3)
    tla.cross_core_set_flag(out_rdy, tla.pipes.MTE3)

    # 2-wave overlapped F32 -> BF16 cast: Wave 0 (rows 0..47) overlaps Cube FIX Wave 1 (rows 48..95)!
    w_cnt = r_cnt // 2  # 5376 elements per wave per subcore
    c_n = w_cnt // 2    # 2688 elements per chunk (10.75KB F32 -> 5.375KB BF16)
    p0_u = [tla.recast_ptr(scratch + ci * c_n * 4, dtype=F32) for ci in tla.range_constexpr(2)]
    bf_u = [tla.recast_ptr(scratch + 2 * c_n * 4 + ci * c_n * 2, dtype=BF16) for ci in tla.range_constexpr(2)]
    w_flags = (s2_done, x_rdy[0])
    for wv in tla.range_constexpr(2):
        w_base = wv * (m // 2) * dim + vid * w_cnt
        tla.cross_core_wait_flag(w_flags[wv], tla.pipes.MTE2)
        tla.sync_all_aiv(tla.pipes.MTE2, tla.pipes.MTE2)
        for ci in tla.range_constexpr(2):
            tla.copy(_row(p0_u[ci], 1, c_n, c_n),
                     _row(out_f32_base + w_base + ci * c_n, 1, c_n, c_n))
            tla.set_flag(r_flags[ci])
        for ci in tla.range_constexpr(2):
            off_r = w_base + ci * c_n
            tla.wait_flag(r_flags[ci])
            _cast_f32_to_bf16(p0_u[ci], bf_u[ci], c_n)
            tla.set_flag(dma_flags[ci])
            tla.wait_flag(dma_flags[ci])
            tla.copy(_row(out_base + off_r, 1, c_n, c_n), _row(bf_u[ci], 1, c_n, c_n),
                     cache_policy=tla.params.CachePolicy.DISABLE)


@tla.jit
def _fast_w2nz_cube(l1, a0, b0, acc, ub_acc, w1, w2, s2, yq, ysc, out_base,
                    av1, rd1, av0, rd0, comp0, comp, acc_free, fix_flags0, fix_flags1,
                    x_rdy, x_free, local_y, ready_y, out_rdy, s2_done, core, g,
                    m: tla.Constexpr[int], n2: tla.Constexpr[int],
                    k2: tla.Constexpr[int], dim: tla.Constexpr[int]):
    """Cube side (M=96): Stage 1 P1=256 2-half col4 (3x16 fixpipe) + Stage 2 Dual-Die Split-K (FP32 AtomicMode.ADD)."""
    p1 = 256
    n1_t = 512
    n1_h = 256
    p2 = 128
    n2_sk = n2 * 2          # 448 for dim=7168
    k_half = k2 // 2        # 8192 for k2=16384
    panels_h = k_half // p2 # 64
    slots2 = 5
    loc_n = 4
    die = core // 16
    col_id = ((core % 16) * 5 + die * 8) % 16
    c2 = col_id * n2_sk
    k_panel_base = die * panels_h
    lp0 = core * 4
    lp_rel = lp0 - k_panel_base

    a0b = tla.recast_ptr(a0, dtype=BF16)
    b0b = tla.recast_ptr(b0, dtype=BF16)
    l1a = tla.recast_ptr(l1, dtype=BF16)
    l1b = tla.recast_ptr(l1 + 96 * 1024, dtype=BF16)
    b_ptr = tla.recast_ptr(w1.ptr, dtype=BF16) + g * (K1 * N1) + (core % 2) * n1_t

    a_tiles = [_tile(l1a + s * m * p1, m, p1, tla.arch.zN) for s in tla.range_constexpr(2)]
    b_tiles_zn = [_tile(l1b + s * p1 * n1_h, p1, n1_h, tla.arch.zN) for s in tla.range_constexpr(3)]

    a2_0 = tla.recast_ptr(a0, dtype=FP8)
    b2_0_l0 = tla.recast_ptr(b0, dtype=FP8)
    l1a2 = tla.recast_ptr(l1, dtype=FP8)
    a2_tiles = [_tile(l1a2 + s * m * p2, m, p2, tla.arch.zN) for s in tla.range_constexpr(slots2)]
    b2_offs = (96 * 1024, 152 * 1024, 224 * 1024, 280 * 1024, 336 * 1024)
    b2_tiles = [_tile(tla.recast_ptr(l1 + b2_offs[s], dtype=FP8), p2, n2_sk, tla.arch.zN)
                for s in tla.range_constexpr(slots2)]
    whole_scale = tla.make_tensor(tla.recast_ptr(l1 + 392 * 1024, dtype=E8),
                                  tla.make_layout_with_tag((k_half // MX, n2_sk), E8, tla.arch.nNMxScale))
    sa2_tile = tla.make_tensor(tla.recast_ptr(l1 + 64 * 1024, dtype=E8),
                               tla.make_layout_with_tag((m, k_half // MX), E8, tla.arch.zZMxScale))
    s2_ptr = tla.recast_ptr(s2.ptr, dtype=E8) + die * (k_half // 64) * (dim * 2) + c2 * 2
    w2_ptr = tla.recast_ptr(w2.ptr, dtype=FP8)
    yq_ptr = tla.recast_ptr(yq.ptr, dtype=FP8)
    ysc_ptr = tla.recast_ptr(ysc.ptr, dtype=E8) + die * (k_half // MX)
    r_extra = loc_n if lp_rel == 0 else 0

    res1_0 = tla.make_tensor(acc, tla.make_layout_with_tag((m, n1_h), F32, tla.arch.L0Clayout))
    res1_1 = tla.make_tensor(acc + m * n1_h, tla.make_layout_with_tag((m, n1_h), F32, tla.arch.L0Clayout))
    for i in tla.range_constexpr(2):
        tla.set_flag(av0[i])
    for s in tla.range_constexpr(3):
        tla.set_flag(av1[s])
        tla.wait_flag(av1[s])
        p_init = s // 2
        h_init = s % 2
        for cs0 in tla.range_constexpr(2):
            tla.copy(_sub(b_tiles_zn[s], 0, cs0 * 128, p1, 128),
                     _row(b_ptr + p_init * p1 * N1 + h_init * n1_h + cs0 * 128, p1, 128, N1),
                     cache_policy=tla.params.CachePolicy.DISABLE)
        tla.set_flag(rd1[s])

    tla.wait_flag(acc_free)
    for base in tla.range(0, 24, 12):
        for sh in tla.range_constexpr(12):
            h = base + sh
            a_sl = (sh // 2) % 2
            b_sl = sh % 3
            hn = sh % 2
            tla.wait_flag(rd1[b_sl])
            if tla.const_expr(hn == 0):
                tla.cross_core_wait_flag(x_rdy[a_sl], tla.pipes.MTE1)
            for i in tla.range_constexpr(4):
                lane = i % 2
                lhs = _tile(a0b + lane * m * 64, m, 64, tla.arch.zN)
                rhs = _tile(b0b + lane * 64 * n1_h, 64, n1_h, tla.arch.nZ)
                tla.wait_flag(av0[lane])
                tla.copy(lhs, _sub(a_tiles[a_sl], 0, i * 64, m, 64))
                tla.copy(rhs, _sub(b_tiles_zn[b_sl], i * 64, 0, 64, n1_h))
                if i == 3:
                    tla.set_flag(av1[b_sl])
                    if tla.const_expr(hn == 1):
                        tla.cross_core_set_flag(x_free[a_sl], tla.pipes.MTE1)
                    tla.wait_flag(av1[b_sl])
                    h_nxt = h + 3
                    p_nxt = h_nxt // 2
                    hn_nxt = (sh + 3) % 2
                    for cs1 in tla.range_constexpr(2):
                        tla.copy(_sub(b_tiles_zn[b_sl], 0, cs1 * 128, p1, 128),
                                 _row(b_ptr + p_nxt * p1 * N1 + hn_nxt * n1_h + cs1 * 128, p1, 128, N1),
                                 cache_policy=tla.params.CachePolicy.DISABLE)
                    tla.set_flag(rd1[b_sl])
                tla.set_flag(rd0[lane])
                tla.wait_flag(rd0[lane])
                init = base == 0 if (i == 0 and sh < 2) else False
                if tla.const_expr(hn == 0):
                    tla.mmad(res1_0, lhs, rhs, init_c=init, unit_flag=0)
                else:
                    tla.mmad(res1_1, lhs, rhs, init_c=init, unit_flag=0)
                tla.set_flag(av0[lane])
    for sh_t in tla.range_constexpr(8):
        h_t = 24 + sh_t
        pid_t = h_t // 2
        a_sl_t = (sh_t // 2) % 2
        b_sl_t = sh_t % 3
        hn_t = sh_t % 2
        tla.wait_flag(rd1[b_sl_t])
        if tla.const_expr(hn_t == 0):
            tla.cross_core_wait_flag(x_rdy[a_sl_t], tla.pipes.MTE1)
        for i_t in tla.range_constexpr(4):
            lane_t = i_t % 2
            lhs_t = _tile(a0b + lane_t * m * 64, m, 64, tla.arch.zN)
            rhs_t = _tile(b0b + lane_t * 64 * n1_h, 64, n1_h, tla.arch.nZ)
            tla.wait_flag(av0[lane_t])
            tla.copy(lhs_t, _sub(a_tiles[a_sl_t], 0, i_t * 64, m, 64))
            tla.copy(rhs_t, _sub(b_tiles_zn[b_sl_t], i_t * 64, 0, 64, n1_h))
            if i_t == 3:
                tla.set_flag(av1[b_sl_t])
                if tla.const_expr(hn_t == 1 and pid_t + 2 < 16):
                    tla.cross_core_set_flag(x_free[a_sl_t], tla.pipes.MTE1)
                tla.wait_flag(av1[b_sl_t])
                if tla.const_expr(h_t + 3 < 32):
                    h_nt = h_t + 3
                    p_nt = h_nt // 2
                    hn_nt = h_nt % 2
                    for cs_t in tla.range_constexpr(2):
                        tla.copy(_sub(b_tiles_zn[b_sl_t], 0, cs_t * 128, p1, 128),
                                 _row(b_ptr + p_nt * p1 * N1 + hn_nt * n1_h + cs_t * 128, p1, 128, N1),
                                 cache_policy=tla.params.CachePolicy.DISABLE)
                    tla.set_flag(rd1[b_sl_t])
                elif tla.const_expr(h_t == 29):
                    tla.copy(whole_scale, _b_scales_kn2(s2_ptr, k_half // MX, n2_sk, dim),
                             cache_policy=tla.params.CachePolicy.DISABLE)
                elif tla.const_expr(h_t == 30):
                    _copy_w2_nz_kn(b2_tiles[0], w2_ptr, lp0 + 0, c2, p2, n2_sk, k2)
                    _copy_w2_nz_kn(b2_tiles[1], w2_ptr, lp0 + 1, c2, p2, n2_sk, k2)
                else:
                    _copy_w2_nz_kn(b2_tiles[2], w2_ptr, lp0 + 2, c2, p2, n2_sk, k2)
                    _copy_w2_nz_kn(b2_tiles[3], w2_ptr, lp0 + 3, c2, p2, n2_sk, k2)
            tla.set_flag(rd0[lane_t])
            tla.wait_flag(rd0[lane_t])
            if tla.const_expr(hn_t == 0):
                tla.mmad(res1_0, lhs_t, rhs_t, init_c=False, unit_flag=0)
            else:
                tla.mmad(res1_1, lhs_t, rhs_t, init_c=False, unit_flag=0)
            tla.set_flag(av0[lane_t])
        if tla.const_expr(h_t == 30):
            tla.set_flag(comp0)
            tla.wait_flag(comp0)
            half_e = m // 2
            for ci0 in tla.range_constexpr(3):
                off0 = ci0 * 16
                cdst0 = _row(ub_acc + off0 * n1_h, 16, n1_h, n1_h)
                tla.copy(cdst0, _sub(res1_0, off0, 0, 16, n1_h),
                         tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0))
                tla.copy(cdst0, _sub(res1_0, half_e + off0, 0, 16, n1_h),
                         tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1))
                tla.cross_core_set_flag(fix_flags0[ci0], tla.pipes.FIX)
    for i in tla.range_constexpr(2):
        tla.wait_flag(av0[i])
    tla.set_flag(comp)
    tla.wait_flag(comp)

    res2 = tla.make_tensor(acc, tla.make_layout_with_tag((m, n2_sk), F32, tla.arch.L0Clayout))

    half = m // 2
    ub_acc1 = ub_acc + half * n1_h
    for ci in tla.range_constexpr(3):
        off = ci * 16
        cdst1 = _row(ub_acc1 + off * n1_h, 16, n1_h, n1_h)
        tla.copy(cdst1, _sub(res1_1, off, 0, 16, n1_h),
                 tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0))
        tla.copy(cdst1, _sub(res1_1, half + off, 0, 16, n1_h),
                 tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1))
        tla.cross_core_set_flag(fix_flags1[ci], tla.pipes.FIX)
    tla.set_flag(acc_free)

    sk = p2 // MX
    kstep = 64
    step = kstep // MX
    for i in tla.range_constexpr(2):
        tla.set_flag(av0[i])

    tla.cross_core_wait_flag(local_y, tla.pipes.MTE2)
    tla.copy(_sub(sa2_tile, 0, lp_rel * sk, m, loc_n * sk),
             _a_scales(ysc_ptr + lp_rel * sk, m, loc_n * sk, k2 // MX))
    for k_i in tla.range_constexpr(loc_n):
        tla.copy(a2_tiles[k_i], _row(yq_ptr + (lp0 + k_i) * (m * p2), m, p2, p2))
        tla.set_flag(rd1[k_i])
    _copy_w2_nz_kn(b2_tiles[4], w2_ptr, k_panel_base + r_extra, c2, p2, n2_sk, k2)

    for ls in tla.range_constexpr(loc_n):
        l_rel = lp_rel + ls
        tla.wait_flag(rd1[ls])
        for li in tla.range_constexpr(2):
            lhs_l = _tile(a2_0 + li * m * kstep, m, kstep, tla.arch.zN)
            rhs_l = _tile(b2_0_l0 + li * kstep * n2_sk, kstep, n2_sk, tla.arch.nZ)
            tla.wait_flag(av0[li])
            tla.copy(lhs_l, _sub(a2_tiles[ls], 0, li * kstep, m, kstep),
                     scale=_sub(sa2_tile, 0, l_rel * sk + li * step, m, step))
            tla.copy(rhs_l, _sub(b2_tiles[ls], li * kstep, 0, kstep, n2_sk),
                     scale=_sub(whole_scale, l_rel * sk + li * step, 0, step, n2_sk))
            if li == 1:
                tla.set_flag(av1[ls])
                tla.wait_flag(av1[ls])
                idx_r = ls + 1
                r_nxt = idx_r + (loc_n if idx_r >= lp_rel else 0)
                _copy_w2_nz_kn(b2_tiles[ls], w2_ptr, k_panel_base + r_nxt, c2, p2, n2_sk, k2)
            tla.set_flag(rd0[li])
            tla.wait_flag(rd0[li])
            if tla.const_expr(ls == 0 and li == 0):
                tla.wait_flag(acc_free)
                tla.mmad_mx(res2, lhs_l, rhs_l, init_c=True, unit_flag=2)
            else:
                tla.mmad_mx(res2, lhs_l, rhs_l, init_c=False, unit_flag=2)
            tla.set_flag(av0[li])

    tla.cross_core_wait_flag(ready_y, tla.pipes.MTE2)
    tla.copy(sa2_tile, _a_scales(ysc_ptr, m, k_half // MX, k2 // MX))
    rem_panels = panels_h - loc_n  # 60
    for s_init in tla.range_constexpr(slots2):
        sl_i = (s_init + 4) % slots2
        r_act = s_init + (loc_n if s_init >= lp_rel else 0)
        tla.copy(a2_tiles[sl_i], _row(yq_ptr + (k_panel_base + r_act) * (m * p2), m, p2, p2))
        tla.set_flag(rd1[sl_i])

    main_end = rem_panels - slots2  # 55
    for base2 in tla.range(0, main_end, slots2):
        for s2i in tla.range_constexpr(slots2):
            sl_m = (s2i + 4) % slots2
            idx2 = base2 + s2i
            r_cur = idx2 + (loc_n if idx2 >= lp_rel else 0)
            tla.wait_flag(rd1[sl_m])
            for i2 in tla.range_constexpr(2):
                lhs2 = _tile(a2_0 + i2 * m * kstep, m, kstep, tla.arch.zN)
                rhs2 = _tile(b2_0_l0 + i2 * kstep * n2_sk, kstep, n2_sk, tla.arch.nZ)
                tla.wait_flag(av0[i2])
                tla.copy(lhs2, _sub(a2_tiles[sl_m], 0, i2 * kstep, m, kstep),
                         scale=_sub(sa2_tile, 0, r_cur * sk + i2 * step, m, step))
                tla.copy(rhs2, _sub(b2_tiles[sl_m], i2 * kstep, 0, kstep, n2_sk),
                         scale=_sub(whole_scale, r_cur * sk + i2 * step, 0, step, n2_sk))
                if i2 == 1:
                    tla.set_flag(av1[sl_m])
                    tla.wait_flag(av1[sl_m])
                    nxt_idx = idx2 + slots2
                    r_nxt = nxt_idx + (loc_n if nxt_idx >= lp_rel else 0)
                    _copy_w2_nz_kn(b2_tiles[sl_m], w2_ptr, k_panel_base + r_nxt, c2, p2, n2_sk, k2)
                    tla.copy(a2_tiles[sl_m], _row(yq_ptr + (k_panel_base + r_nxt) * (m * p2), m, p2, p2))
                    tla.set_flag(rd1[sl_m])
                tla.set_flag(rd0[i2])
                tla.wait_flag(rd0[i2])
                tla.mmad_mx(res2, lhs2, rhs2, init_c=False, unit_flag=2)
                tla.set_flag(av0[i2])
    for s2t in tla.range_constexpr(slots2):
        sl_t = (s2t + 4) % slots2
        idx_t = main_end + s2t
        r_t = idx_t + (loc_n if idx_t >= lp_rel else 0)
        tla.wait_flag(rd1[sl_t])
        for i_t in tla.range_constexpr(2):
            lhs_t = _tile(a2_0 + i_t * m * kstep, m, kstep, tla.arch.zN)
            rhs_t = _tile(b2_0_l0 + i_t * kstep * n2_sk, kstep, n2_sk, tla.arch.nZ)
            tla.wait_flag(av0[i_t])
            tla.copy(lhs_t, _sub(a2_tiles[sl_t], 0, i_t * kstep, m, kstep),
                     scale=_sub(sa2_tile, 0, r_t * sk + i_t * step, m, step))
            tla.copy(rhs_t, _sub(b2_tiles[sl_t], i_t * kstep, 0, kstep, n2_sk),
                     scale=_sub(whole_scale, r_t * sk + i_t * step, 0, step, n2_sk))
            if i_t == 1:
                tla.set_flag(av1[sl_t])
            tla.set_flag(rd0[i_t])
            tla.wait_flag(rd0[i_t])
            unit_t = 3 if (s2t == slots2 - 1 and i_t == 1) else 2
            tla.mmad_mx(res2, lhs_t, rhs_t, init_c=False, unit_flag=unit_t)
            tla.set_flag(av0[i_t])
    for s in tla.range_constexpr(slots2):
        tla.wait_flag(av1[s])
    for i in tla.range_constexpr(2):
        tla.wait_flag(av0[i])
    # Exact FP32 AtomicMode.ADD in 2 row-waves (48+48) to overlap Wave 0 F32->BF16 cast with Wave 1 FIX
    tla.cross_core_wait_flag(out_rdy, tla.pipes.FIX)
    tla.copy(_row(out_base + c2, m // 2, n2_sk, dim), _sub(res2, 0, 0, m // 2, n2_sk),
             tla.params.CopyL0C2DstParams(unit_flag=3, atomic_mode=tla.params.AtomicMode.ADD))
    tla.cross_core_set_flag(s2_done, tla.pipes.FIX)
    tla.copy(_row(out_base + (m // 2) * dim + c2, m // 2, n2_sk, dim), _sub(res2, m // 2, 0, m // 2, n2_sk),
             tla.params.CopyL0C2DstParams(atomic_mode=tla.params.AtomicMode.ADD))
    tla.cross_core_set_flag(x_rdy[0], tla.pipes.FIX)
    tla.set_flag(acc_free)


# ---------------------------------------------------------------------------
# Generalized Large-M path (M in {128, 192, 256}: 1 weight pass per M rows!)
# Stage 1: 2 sequential 256-wide tiles (1 pass of W1, Vector quantizes tile 0 during tile 1)
# Stage 2: Full-K2 N2=224 per core (1 pass of W2, NO Split-K, NO Atomic Add, direct BF16 store)
# ---------------------------------------------------------------------------

@tla.jit
def _large_m_vec(ub_acc, f8, e8, yq, ysc, fix_flags0, fix_flags1, dma_flags, dma_free,
                 local_y, ready_y, sub, core, ncol,
                 m: tla.Constexpr[int], k2: tla.Constexpr[int]):
    """Vector side (M=128/192/256): quantize Half 0 during Cube hn=1 (signals local_y), then Half 1 (ready_y)."""
    half = m // 2          # 64, 96, or 128 rows per Vector sub-core
    p2 = 128
    lp0 = core * 4
    row_off = sub * half
    cr_v = 32
    fchunks = half // cr_v # 2, 3, or 4 chunks of 32x256 (16KB BF16 each)
    cc_h = cr_v * 256      # 8192 BF16 per chunk

    tla.set_flag(dma_free[0])
    tla.set_flag(dma_free[1])

    # Half 0 (cols 0..255): UB 0..64KB (runs during Cube hn=1 -> lp0, lp0+1 ready early!)
    for ci_v in tla.range_constexpr(fchunks):
        slot_v = ci_v % 2
        tla.cross_core_wait_flag(fix_flags0[ci_v], tla.pipes.VECTOR)
        tla.wait_flag(dma_free[slot_v])
        f8_slot = f8 + slot_v * cc_h
        e8_slot = e8 + slot_v * (cc_h // MX)
        _quantize_activations(ub_acc + ci_v * cc_h, f8_slot, e8_slot, cc_h)
        tla.set_flag(dma_flags[slot_v])
        tla.wait_flag(dma_flags[slot_v])
        r_cur = row_off + ci_v * cr_v
        for p_c in tla.range_constexpr(2):
            pbase = yq.ptr + (lp0 + p_c) * (m * p2) + r_cur * p2
            tla.copy(_row(pbase, cr_v, p2, p2),
                     _row(f8_slot + p_c * p2, cr_v, p2, 256))
        _store_scales(ysc.ptr, e8_slot, r_cur, ncol // MX,
                      cr_v, 256 // MX, k2 // MX)
        tla.set_flag(dma_free[slot_v])
    tla.pipe_barrier(tla.pipes.MTE3)
    tla.cross_core_set_flag(local_y, tla.pipes.MTE3)

    # Half 1 (cols 256..511): UB 64..128KB (non-overlapping with Half 0!)
    ub_acc1 = ub_acc + 32768  # +64KB in BF16 elements
    for ci_v in tla.range_constexpr(fchunks):
        slot_v = ci_v % 2
        tla.cross_core_wait_flag(fix_flags1[ci_v], tla.pipes.VECTOR)
        tla.wait_flag(dma_free[slot_v])
        f8_slot = f8 + slot_v * cc_h
        e8_slot = e8 + slot_v * (cc_h // MX)
        _quantize_activations(ub_acc1 + ci_v * cc_h, f8_slot, e8_slot, cc_h)
        tla.set_flag(dma_flags[slot_v])
        tla.wait_flag(dma_flags[slot_v])
        r_cur = row_off + ci_v * cr_v
        for p_c in tla.range_constexpr(2):
            pbase = yq.ptr + (lp0 + 2 + p_c) * (m * p2) + r_cur * p2
            tla.copy(_row(pbase, cr_v, p2, p2),
                     _row(f8_slot + p_c * p2, cr_v, p2, 256))
        _store_scales(ysc.ptr, e8_slot, r_cur, (ncol + 256) // MX,
                      cr_v, 256 // MX, k2 // MX)
        tla.set_flag(dma_free[slot_v])

    tla.wait_flag(dma_free[0])
    tla.wait_flag(dma_free[1])
    tla.pipe_barrier(tla.pipes.MTE3)
    _publish(ready_y)


@tla.jit
def _large_m_cube(l1, a0, b0, acc, ub_acc, a_ptr, w1, w2, s2, yq, ysc, out_base,
                  av1, rd1, av0, rd0, comp, acc_free, fix_flags0, fix_flags1,
                  local_y, ready_y, core, g, valid_rows,
                  m: tla.Constexpr[int], n2: tla.Constexpr[int],
                  k2: tla.Constexpr[int], width: tla.Constexpr[int],
                  dim: tla.Constexpr[int]):
    """Cube side (M=128/192/256): Stage 1 (hn=1 + Stage 2 prefetch) + Stage 2 (32-core K-staggered (lp0+k)&127)."""
    p1 = 256
    panels1 = K1 // p1      # 16
    n1_h = 256
    n1_t = 512
    p2 = 128
    panels2 = k2 // p2      # 128
    slots2 = 4
    c2 = core * n2          # 224 cols per core, 32 * 224 = 7168 (NO Split-K!)
    lp0 = core * 4
    loc_n = 2               # Half 0 panels (lp0, lp0+1) ready ~30us before Stage 2!

    a0b = tla.recast_ptr(a0, dtype=BF16)
    b0b = tla.recast_ptr(b0, dtype=BF16)
    a_tiles = [_tile(tla.recast_ptr(l1 + s * 131072, dtype=BF16), m, p1, tla.arch.zN)
               for s in tla.range_constexpr(2)]
    b_tiles = [_tile(tla.recast_ptr(l1 + 262144 + s * 131072, dtype=BF16), p1, n1_h, tla.arch.zN)
               for s in tla.range_constexpr(2)]
    b_base = tla.recast_ptr(w1.ptr, dtype=BF16) + g * (K1 * N1) + (core % 2) * n1_t
    res1 = tla.make_tensor(acc, tla.make_layout_with_tag((m, n1_h), F32, tla.arch.L0Clayout))

    a2_0 = tla.recast_ptr(a0, dtype=FP8)
    b2_0_l0 = tla.recast_ptr(b0, dtype=FP8)
    whole_scale = tla.make_tensor(tla.recast_ptr(l1, dtype=E8),
                                  tla.make_layout_with_tag((k2 // MX, n2), E8, tla.arch.nNMxScale))
    a2_tiles = [_tile(tla.recast_ptr(l1 + 131072 + s * m * p2, dtype=FP8), m, p2, tla.arch.zN)
                for s in tla.range_constexpr(slots2)]
    b2_tiles = [_tile(tla.recast_ptr(l1 + 262144 + s * p2 * n2, dtype=FP8), p2, n2, tla.arch.zN)
                for s in tla.range_constexpr(slots2)]
    sa2_tile = tla.make_tensor(tla.recast_ptr(l1 + 393216, dtype=E8),
                               tla.make_layout_with_tag((m, k2 // MX), E8, tla.arch.zZMxScale))
    s2_ptr = tla.recast_ptr(s2.ptr, dtype=E8) + c2 * 2
    w2_ptr = tla.recast_ptr(w2.ptr, dtype=FP8)
    yq_ptr = tla.recast_ptr(yq.ptr, dtype=FP8)
    ysc_ptr = tla.recast_ptr(ysc.ptr, dtype=E8)

    half = m // 2
    cr_v = 32
    fchunks = half // cr_v

    for i in tla.range_constexpr(2):
        tla.set_flag(av0[i])
    for s in tla.range_constexpr(2):
        tla.set_flag(av1[s])
        tla.wait_flag(av1[s])
        if valid_rows == m:
            tla.copy(a_tiles[s], _row(a_ptr + s * p1, m, p1, width))
        else:
            tla.copy(_sub(a_tiles[s], 0, 0, valid_rows, p1),
                     _row(a_ptr + s * p1, valid_rows, p1, width))
        for cs0 in tla.range_constexpr(2):
            tla.copy(_sub(b_tiles[s], 0, cs0 * 128, p1, 128),
                     _row(b_base + s * p1 * N1 + cs0 * 128, p1, 128, N1),
                     cache_policy=tla.params.CachePolicy.DISABLE)
        tla.set_flag(rd1[s])

    for hn in tla.range_constexpr(2):
        b_ptr = b_base + hn * n1_h
        tla.wait_flag(acc_free)
        for base in tla.range(0, panels1, 2):
            for s in tla.range_constexpr(2):
                pid = base + s
                tla.wait_flag(rd1[s])
                for i in tla.range_constexpr(4):
                    lane = i % 2
                    lhs = _tile(a0b + lane * m * 64, m, 64, tla.arch.zN)
                    rhs = _tile(b0b + lane * 64 * n1_h, 64, n1_h, tla.arch.nZ)
                    tla.wait_flag(av0[lane])
                    tla.copy(lhs, _sub(a_tiles[s], 0, i * 64, m, 64))
                    tla.copy(rhs, _sub(b_tiles[s], i * 64, 0, 64, n1_h))
                    if i == 3:
                        tla.set_flag(av1[s])
                        if pid + 2 < panels1:
                            tla.wait_flag(av1[s])
                            if valid_rows == m:
                                tla.copy(a_tiles[s], _row(a_ptr + (pid + 2) * p1, m, p1, width))
                            else:
                                tla.copy(_sub(a_tiles[s], 0, 0, valid_rows, p1),
                                         _row(a_ptr + (pid + 2) * p1, valid_rows, p1, width))
                            for cs1 in tla.range_constexpr(2):
                                tla.copy(_sub(b_tiles[s], 0, cs1 * 128, p1, 128),
                                         _row(b_ptr + (pid + 2) * p1 * N1 + cs1 * 128, p1, 128, N1),
                                         cache_policy=tla.params.CachePolicy.DISABLE)
                            tla.set_flag(rd1[s])
                        elif tla.const_expr(hn == 0):
                            tla.wait_flag(av1[s])
                            if valid_rows == m:
                                tla.copy(a_tiles[s], _row(a_ptr + s * p1, m, p1, width))
                            else:
                                tla.copy(_sub(a_tiles[s], 0, 0, valid_rows, p1),
                                         _row(a_ptr + s * p1, valid_rows, p1, width))
                            for cs1 in tla.range_constexpr(2):
                                tla.copy(_sub(b_tiles[s], 0, cs1 * 128, p1, 128),
                                         _row(b_base + n1_h + s * p1 * N1 + cs1 * 128, p1, 128, N1),
                                         cache_policy=tla.params.CachePolicy.DISABLE)
                            tla.set_flag(rd1[s])
                        elif tla.const_expr(s == 0):
                            # hn=1, pid=14: prefetch whole_scale & staggered W2 panels lp0..lp0+3!
                            tla.wait_flag(av1[0])
                            tla.copy(whole_scale, _b_scales_kn2(s2_ptr, k2 // MX, n2, dim),
                                     cache_policy=tla.params.CachePolicy.DISABLE)
                            for bs in tla.range_constexpr(slots2):
                                _copy_w2_nz_kn(b2_tiles[bs], w2_ptr, (lp0 + bs) % 128, c2, p2, n2, k2)
                    tla.set_flag(rd0[lane])
                    tla.wait_flag(rd0[lane])
                    init = base == 0 if (i == 0 and s == 0) else False
                    tla.mmad(res1, lhs, rhs, init_c=init, unit_flag=0)
                    tla.set_flag(av0[lane])
        tla.set_flag(comp)
        tla.wait_flag(comp)

        ub_dst_base = ub_acc if hn == 0 else (ub_acc + 32768)
        for ci in tla.range_constexpr(fchunks):
            off = ci * cr_v
            cdst = _row(ub_dst_base + off * n1_h, cr_v, n1_h, n1_h)
            tla.copy(cdst, _sub(res1, off, 0, cr_v, n1_h),
                     tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0))
            tla.copy(cdst, _sub(res1, half + off, 0, cr_v, n1_h),
                     tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1))
            if tla.const_expr(hn == 0):
                tla.cross_core_set_flag(fix_flags0[ci], tla.pipes.FIX)
            else:
                tla.cross_core_set_flag(fix_flags1[ci], tla.pipes.FIX)
        tla.set_flag(acc_free)

    tla.wait_flag(av1[1])
    for i in tla.range_constexpr(2):
        tla.wait_flag(av0[i])

    # Stage 2: Full-K2 (128 panels of 128, kstep=128), 32-core K-staggered (lp0 + k) % 128 -> zero L2 bank conflict!
    res2 = tla.make_tensor(acc, tla.make_layout_with_tag((m, n2), F32, tla.arch.L0Clayout))
    sk = p2 // MX  # 4
    for i in tla.range_constexpr(2):
        tla.set_flag(av0[i])

    # Phase A: run 2 local panels (lp0, lp0+1) immediately while Vector finishes Half 1 + sync_all_aiv
    tla.cross_core_wait_flag(local_y, tla.pipes.MTE2)
    tla.copy(_sub(sa2_tile, 0, lp0 * sk, m, loc_n * sk),
             _a_scales(ysc_ptr + lp0 * sk, m, loc_n * sk, k2 // MX))
    for k_i in tla.range_constexpr(loc_n):
        tla.copy(a2_tiles[k_i], _row(yq_ptr + (lp0 + k_i) * (m * p2), m, p2, p2))
        tla.set_flag(rd1[k_i])

    for ls in tla.range_constexpr(loc_n):
        l_idx = lp0 + ls
        tla.wait_flag(rd1[ls])
        lhs_l = _tile(a2_0 + ls * m * p2, m, p2, tla.arch.zN)
        rhs_l = _tile(b2_0_l0 + ls * p2 * n2, p2, n2, tla.arch.nZ)
        tla.wait_flag(av0[ls])
        tla.copy(lhs_l, a2_tiles[ls], scale=_sub(sa2_tile, 0, l_idx * sk, m, sk))
        tla.copy(rhs_l, b2_tiles[ls], scale=_sub(whole_scale, l_idx * sk, 0, sk, n2))
        tla.set_flag(av1[ls])
        tla.wait_flag(av1[ls])
        r_nxt = (lp0 + ls + 4) % 128
        _copy_w2_nz_kn(b2_tiles[ls], w2_ptr, r_nxt, c2, p2, n2, k2)
        tla.set_flag(rd0[ls])
        tla.wait_flag(rd0[ls])
        if tla.const_expr(ls == 0):
            tla.wait_flag(acc_free)
            tla.mmad_mx(res2, lhs_l, rhs_l, init_c=True, unit_flag=2)
        else:
            tla.mmad_mx(res2, lhs_l, rhs_l, init_c=False, unit_flag=2)
        tla.set_flag(av0[ls])

    # Phase B: remaining 126 panels k = 2..127 -> (lp0 + k) % 128 (staggered across all 32 cores!)
    tla.cross_core_wait_flag(ready_y, tla.pipes.MTE2)
    tla.copy(sa2_tile, _a_scales(ysc_ptr, m, k2 // MX, k2 // MX))
    for s_i in tla.range_constexpr(slots2):
        sl_i = (s_i + 2) % slots2
        r_act = (lp0 + 2 + s_i) % 128
        tla.copy(a2_tiles[sl_i], _row(yq_ptr + r_act * (m * p2), m, p2, p2))
        tla.set_flag(rd1[sl_i])

    for base2 in tla.range(2, 122, slots2):
        for s2i in tla.range_constexpr(slots2):
            sl_m = (s2i + 2) % slots2
            k_cur = base2 + s2i
            r_cur = (lp0 + k_cur) % 128
            lane2 = s2i % 2
            tla.wait_flag(rd1[sl_m])
            lhs2 = _tile(a2_0 + lane2 * m * p2, m, p2, tla.arch.zN)
            rhs2 = _tile(b2_0_l0 + lane2 * p2 * n2, p2, n2, tla.arch.nZ)
            tla.wait_flag(av0[lane2])
            tla.copy(lhs2, a2_tiles[sl_m], scale=_sub(sa2_tile, 0, r_cur * sk, m, sk))
            tla.copy(rhs2, b2_tiles[sl_m], scale=_sub(whole_scale, r_cur * sk, 0, sk, n2))
            tla.set_flag(av1[sl_m])
            tla.wait_flag(av1[sl_m])
            r_nxt2 = (lp0 + k_cur + slots2) % 128
            _copy_w2_nz_kn(b2_tiles[sl_m], w2_ptr, r_nxt2, c2, p2, n2, k2)
            tla.copy(a2_tiles[sl_m], _row(yq_ptr + r_nxt2 * (m * p2), m, p2, p2))
            tla.set_flag(rd1[sl_m])
            tla.set_flag(rd0[lane2])
            tla.wait_flag(rd0[lane2])
            tla.mmad_mx(res2, lhs2, rhs2, init_c=False, unit_flag=2)
            tla.set_flag(av0[lane2])
    for s2t in tla.range_constexpr(6):
        sl_t = (s2t + 2) % slots2
        k_t = 122 + s2t
        r_t = (lp0 + k_t) % 128
        lane_t = s2t % 2
        tla.wait_flag(rd1[sl_t])
        lhs_t = _tile(a2_0 + lane_t * m * p2, m, p2, tla.arch.zN)
        rhs_t = _tile(b2_0_l0 + lane_t * p2 * n2, p2, n2, tla.arch.nZ)
        tla.wait_flag(av0[lane_t])
        tla.copy(lhs_t, a2_tiles[sl_t], scale=_sub(sa2_tile, 0, r_t * sk, m, sk))
        tla.copy(rhs_t, b2_tiles[sl_t], scale=_sub(whole_scale, r_t * sk, 0, sk, n2))
        tla.set_flag(av1[sl_t])
        if tla.const_expr(s2t < 2):
            tla.wait_flag(av1[sl_t])
            r_nt = (lp0 + k_t + slots2) % 128
            _copy_w2_nz_kn(b2_tiles[sl_t], w2_ptr, r_nt, c2, p2, n2, k2)
            tla.copy(a2_tiles[sl_t], _row(yq_ptr + r_nt * (m * p2), m, p2, p2))
            tla.set_flag(rd1[sl_t])
        tla.set_flag(rd0[lane_t])
        tla.wait_flag(rd0[lane_t])
        unit_t = 3 if s2t == 5 else 2
        tla.mmad_mx(res2, lhs_t, rhs_t, init_c=False, unit_flag=unit_t)
        tla.set_flag(av0[lane_t])
    for s in tla.range_constexpr(slots2):
        tla.wait_flag(av1[s])
    for i in tla.range_constexpr(2):
        tla.wait_flag(av0[i])
    tla.copy(_row(out_base + c2, valid_rows, n2, dim), _sub(res2, 0, 0, valid_rows, n2),
             tla.params.CopyL0C2DstParams(unit_flag=3))
    tla.set_flag(acc_free)


class FastW2NZAttentionEpilogue:
    """Single-binary token-agnostic fused epilogue matching 3-op upstream tensor formats (BF16 output).

    - T <= 96: M=96 Dual-Die Split-K fast path (<78us msprof)
    - T > 96:  M=256 full chunks + {96, 128, 192} tail chunk (1 weight pass per up to 256 rows!)
    """

    def __init__(self, tiles: Tiles):
        self.tiles = tiles

    @tla.jit
    def __call__(self, x, out_f32, w1, w2, s2, yq, ysc, out, row_count, token_count):
        self.attn_epilogue_kernel(x, out_f32, w1, w2, s2, yq, ysc, out, row_count, token_count)

    @tla.kernel(core_ratio=tla.arch.C1V2)
    def attn_epilogue_kernel(self, x: tla.Tensor, out_f32: tla.Tensor, w1: tla.Tensor,
                             w2: tla.Tensor, s2: tla.Tensor,
                             yq: tla.Tensor, ysc: tla.Tensor, out: tla.Tensor,
                             row_count: tla.Int32, token_count: tla.Int32):
        p = self.tiles
        n2 = p.n2
        k2 = p.groups * N1
        width = p.groups * K1
        core = tla.arch.block_idx()
        g = core // 2
        ncol = g * N1 + (core % 2) * 512
        xoff = g * K1
        partial = token_count < row_count
        n256 = row_count // 256
        rem = row_count - n256 * 256

        scratch = tla.allocate(164864, tla.UInt8, tla.AddressSpace.ub, 256)
        l1 = tla.allocate(L1_BYTES, tla.UInt8, tla.AddressSpace.l1, 1024)
        ub_acc = tla.recast_ptr(scratch, dtype=BF16)
        l1a_v = tla.recast_ptr(l1, dtype=BF16)

        fix_flags0 = tuple(tla.cross_flag(f"gf0_{i}") for i in tla.range_constexpr(3))
        fix_flags1 = tuple(tla.cross_flag(f"gf1_{i}") for i in tla.range_constexpr(3))
        x_rdy = tuple(tla.cross_flag(f"gxr_{i}") for i in tla.range_constexpr(2))
        x_free = tuple(tla.cross_flag(f"gxf_{i}") for i in tla.range_constexpr(2))
        local_y = tla.cross_flag("g_local_y")
        ready_y = tla.cross_flag("g_ready_y")
        out_rdy = tla.cross_flag("g_out_rdy")
        s2_done = tla.cross_flag("g_s2_done")
        lm_fix0 = (fix_flags0[0], fix_flags0[1], fix_flags0[2], x_rdy[0])
        lm_fix1 = (fix_flags1[0], fix_flags1[1], fix_flags1[2], x_rdy[1])

        with tla.vector():
            tla.arch.set_ctrl(tla.params.CTRLValue(
                saturation_strategy=tla.params.OverrideStrategy.USE_API))
            sub = tla.arch.sub_block_idx()
            ub_z = tla.recast_ptr(scratch + 65536, dtype=F32)
            zv_early = tla.flag("zv_early", tla.pipes.VECTOR, tla.pipes.MTE3)
            f8 = tla.recast_ptr(scratch + 131072, dtype=FP8)
            e8 = tla.recast_ptr(scratch + 131072 + 32768, dtype=E8)
            dma_flags = tuple(tla.flag(f"gdma_{i}", tla.pipes.VECTOR, tla.pipes.MTE3)
                              for i in tla.range_constexpr(3))
            dma_free = tuple(tla.flag(f"gdmaf_{i}", tla.pipes.MTE3, tla.pipes.VECTOR)
                             for i in tla.range_constexpr(2))
            r_flags = tuple(tla.flag(f"grf_{i}", tla.pipes.MTE2, tla.pipes.VECTOR)
                            for i in tla.range_constexpr(4))
            vr0 = tla.flag("vx_r0", tla.pipes.MTE2, tla.pipes.MTE3)
            vr1 = tla.flag("vx_r1", tla.pipes.MTE2, tla.pipes.MTE3)
            vf0 = tla.flag("vx_f0", tla.pipes.MTE3, tla.pipes.MTE2)
            vf1 = tla.flag("vx_f1", tla.pipes.MTE3, tla.pipes.MTE2)
            vx_flags = (vr0, vr1, vf0, vf1)
            out_f32_vptr = tla.recast_ptr(out_f32.ptr, dtype=F32)
            out_vptr = tla.recast_ptr(out.ptr, dtype=BF16)

            if row_count == 96:
                _fast_w2nz_vec(ub_acc, ub_z, scratch, f8, e8, l1a_v, x.ptr + xoff,
                               out_f32_vptr, out_vptr, yq, ysc,
                               x_rdy, x_free, vx_flags, zv_early, r_flags, fix_flags0, fix_flags1, dma_flags,
                               local_y, ready_y, out_rdy, s2_done, sub, core, ncol, token_count,
                               96, k2, width, p.dim)
            else:
                for u in tla.range(0, n256):
                    if u > 0:
                        tla.cross_core_wait_flag(s2_done, tla.pipes.MTE3)
                        tla.sync_all_aiv(tla.pipes.MTE3, tla.pipes.MTE3)
                    _large_m_vec(ub_acc, f8, e8, yq, ysc, lm_fix0, lm_fix1, dma_flags, dma_free,
                                 local_y, ready_y, sub, core, ncol, 256, k2)

                if rem > 0:
                    if n256 > 0:
                        tla.cross_core_wait_flag(s2_done, tla.pipes.MTE3)
                        tla.sync_all_aiv(tla.pipes.MTE3, tla.pipes.MTE3)
                    if rem == 128:
                        _large_m_vec(ub_acc, f8, e8, yq, ysc, lm_fix0, lm_fix1, dma_flags, dma_free,
                                     local_y, ready_y, sub, core, ncol, 128, k2)
                    else:
                        _large_m_vec(ub_acc, f8, e8, yq, ysc, lm_fix0, lm_fix1, dma_flags, dma_free,
                                     local_y, ready_y, sub, core, ncol, 192, k2)

        with tla.cube():
            a0 = tla.allocate(65536, tla.UInt8, tla.AddressSpace.l0a, 1024)
            b0 = tla.allocate(65536, tla.UInt8, tla.AddressSpace.l0b, 1024)
            acc = tla.allocate(65536, F32, tla.AddressSpace.l0c, 1024)
            av1 = [tla.flag(f"gl1f_{i}", tla.pipes.MTE1, tla.pipes.MTE2) for i in tla.range_constexpr(5)]
            rd1 = [tla.flag(f"gl1r_{i}", tla.pipes.MTE2, tla.pipes.MTE1) for i in tla.range_constexpr(5)]
            av0 = [tla.flag(f"gl0f_{i}", tla.pipes.CUBE, tla.pipes.MTE1) for i in tla.range_constexpr(2)]
            rd0 = [tla.flag(f"gl0r_{i}", tla.pipes.MTE1, tla.pipes.CUBE) for i in tla.range_constexpr(2)]
            comp0 = tla.flag("g_comp0", tla.pipes.CUBE, tla.pipes.FIX)
            comp = tla.flag("g_comp", tla.pipes.CUBE, tla.pipes.FIX)
            acc_free = tla.flag("g_acc_free", tla.pipes.FIX, tla.pipes.CUBE)
            tla.set_flag(acc_free)
            out_f32_cptr = tla.recast_ptr(out_f32.ptr, dtype=F32)
            out_cptr = tla.recast_ptr(out.ptr, dtype=BF16)

            if row_count == 96:
                _fast_w2nz_cube(l1, a0, b0, acc, ub_acc, w1, w2, s2, yq, ysc,
                                out_f32_cptr,
                                av1, rd1, av0, rd0, comp0, comp, acc_free, fix_flags0, fix_flags1,
                                x_rdy, x_free, local_y, ready_y, out_rdy, s2_done, core, g,
                                96, n2, k2, p.dim)
            else:
                for u in tla.range(0, n256):
                    rbc = u * 256
                    vr_u = token_count - rbc
                    if vr_u > 256:
                        vr_u = tla.as_numeric(256)
                    _large_m_cube(l1, a0, b0, acc, ub_acc, x.ptr + rbc * width + xoff,
                                  w1, w2, s2, yq, ysc, out_cptr + rbc * p.dim,
                                  av1, rd1, av0, rd0, comp, acc_free, lm_fix0, lm_fix1,
                                  local_y, ready_y, core, g, vr_u, 256, n2, k2, width, p.dim)
                    if u + 1 < n256 or rem > 0:
                        tla.cross_core_set_flag(s2_done, tla.pipes.MTE1)

                if rem > 0:
                    rb_t = n256 * 256
                    vr_ct = token_count - rb_t
                    if rem == 128:
                        _large_m_cube(l1, a0, b0, acc, ub_acc, x.ptr + rb_t * width + xoff,
                                      w1, w2, s2, yq, ysc, out_cptr + rb_t * p.dim,
                                      av1, rd1, av0, rd0, comp, acc_free, lm_fix0, lm_fix1,
                                      local_y, ready_y, core, g, vr_ct, 128, n2, k2, width, p.dim)
                    else:
                        _large_m_cube(l1, a0, b0, acc, ub_acc, x.ptr + rb_t * width + xoff,
                                      w1, w2, s2, yq, ysc, out_cptr + rb_t * p.dim,
                                      av1, rd1, av0, rd0, comp, acc_free, lm_fix0, lm_fix1,
                                      local_y, ready_y, core, g, vr_ct, 192, n2, k2, width, p.dim)
            tla.wait_flag(acc_free)


_ARTIFACT_CACHE_MAX = 32
_ARTIFACTS: OrderedDict[tuple[str, int, Tiles], object] = OrderedDict()
_ARTIFACT_LOCK = Lock()
_WORKSPACE_CACHE_MAX = 8
_WORKSPACES: OrderedDict[tuple[str, int, int, int], tuple] = OrderedDict()


@lru_cache(maxsize=16)
def _cores(device):
    return int(torch_npu.npu.get_device_properties(device).cube_core_num)


@lru_cache(maxsize=128)
def _tiles(t, groups, cores, dim=7168):
    if cores != 32 or groups != 16 or dim % 448 != 0 or dim // 448 != 16:
        raise ValueError(
            "attn_epilogue W2-NZ fast path requires 32 cube cores, groups=16, dim=7168; "
            f"got cores={cores}, groups={groups}, dim={dim}"
        )
    return Tiles(groups=groups, n2=dim // 32, dim=dim, cores=cores)


def _bind(tensor, tag=tla.arch.RowMajor, shape=None, dtype=None):
    if dtype is not None:
        tensor = tensor.view(torch.uint8)
    return from_dlpack(tensor, layout_tag=tag, origin_shape=shape, element_type=dtype)


def _workspace(device, k2, dim):
    key = (str(device), 256, k2, dim)
    cached = _WORKSPACES.get(key)
    if cached is not None:
        _WORKSPACES.move_to_end(key)
        return cached
    yq = torch.empty((256, k2), dtype=torch.uint8, device=device)
    ysc = torch.empty((256, k2 // MX), dtype=torch.uint8, device=device)
    out_f32 = torch.empty((96, dim), dtype=torch.float32, device=device)
    cached = (
        yq,
        ysc,
        out_f32,
        _bind(yq, shape=(256, k2), dtype=FP8),
        _bind(ysc, shape=(256, k2 // MX), dtype=E8),
        _bind(out_f32, shape=(96, dim)),
    )
    _WORKSPACES[key] = cached
    while len(_WORKSPACES) > _WORKSPACE_CACHE_MAX:
        _WORKSPACES.popitem(last=False)
    return cached


def _artifact(device, cores, tiles, tensors):
    key = (str(device), cores, tiles)
    artifact = _ARTIFACTS.get(key)
    if artifact is not None:
        _ARTIFACTS.move_to_end(key)
        return artifact
    with _ARTIFACT_LOCK:
        artifact = _ARTIFACTS.get(key)
        if artifact is None:
            artifact = tla.compile(
                FastW2NZAttentionEpilogue(tiles), *tensors, options="--npu-arch 3510"
            )
            _ARTIFACTS[key] = artifact
            while len(_ARTIFACTS) > _ARTIFACT_CACHE_MAX:
                _ARTIFACTS.popitem(last=False)
        else:
            _ARTIFACTS.move_to_end(key)
        return artifact


class PreparedAttnEpilogue:
    """One fixed input set compiled for eager execution or graph capture."""

    def __init__(self, inputs, output, tensors, artifact, cores, refresh=None):
        self.inputs = inputs
        self.output = output
        self._tensors = tensors
        self._artifact = artifact
        self._cores = cores
        self._refresh = refresh

    def run(self):
        """Launch on the current NPU stream; capture records this launch."""
        if self._refresh is not None:
            width, tail, tail_rows, tail_start = self._refresh
            src = self.inputs[0].view(-1, width)
            tail[:tail_rows] = src[tail_start:tail_start + tail_rows]
        if self._artifact is not None:
            self._artifact(*self._tensors, block_num=self._cores)
        return self.output


def _is_fractal_nz(tensor):
    try:
        fmt = torch_npu.get_npu_format(tensor)
    except Exception:
        return False
    try:
        return int(fmt) == 29
    except Exception:
        return "FRACTAL_NZ" in str(fmt)


def _padded_rows(t: int) -> tuple[int, int]:
    """Compute (padded_row_count, last_chunk_m): T<=96 -> 96 fast path; T>96 -> {256} + {128, 192, 256}."""
    if t <= 96:
        return 96, 96
    n256 = t // 256
    rem = t % 256
    if rem == 0:
        return n256 * 256, 256
    if rem <= 128:
        return n256 * 256 + 128, 128
    if rem <= 192:
        return n256 * 256 + 192, 192
    return (n256 + 1) * 256, 256


def prepare_attn_epilogue(x, woa, wob, descale_wob):
    """Compile and bind fixed inputs matching the 3-op upstream contract before graph capture.

    Expected inputs:
      - x:           [T, 16, 4096] or [T, 128, 512], BF16, ND, NPU contiguous
      - woa:         [16, 4096, 1024], BF16, ND, NPU contiguous
      - wob:         [16384, 7168] FRACTAL_NZ (format 29) or [224, 1024, 16, 32], FP8 E4M3FN / uint8
      - descale_wob: [256, 7168, 2], E8M0 / uint8, NPU contiguous
    Returns PreparedAttnEpilogue producing BF16 [T, 7168].
    """
    if torch_npu.npu.is_current_stream_capturing():
        raise RuntimeError("prepare attention epilogue outside graph capture")
    if x.dim() != 3:
        raise ValueError(f"Expected 3D activation x [T, 16, 4096] or [T, 128, 512], got {tuple(x.shape)}")
    t = x.shape[0]
    if x.shape[2] == K1:
        groups = x.shape[1]
    elif x.shape[2] == HEAD_DIM and x.shape[1] % HEADS_PER_GROUP == 0:
        groups = x.shape[1] // HEADS_PER_GROUP
    else:
        raise ValueError(f"Expected x shape [T, NG, 4096] or [T, NG*8, 512], got {tuple(x.shape)}")
    k2 = groups * N1
    width = groups * K1
    if groups < 1:
        raise ValueError("Expected at least 1 group")
    if not x.is_npu or x.dtype != torch.bfloat16 or woa.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 NPU activations and WoA weights")
    if wob.dtype not in (torch.float8_e4m3fn, torch.uint8):
        raise ValueError("Expected E4M3FN WoB weights or their raw byte representation")
    if descale_wob.dtype not in (torch.float8_e8m0fnu, torch.uint8):
        raise ValueError("Expected E8M0 WoB scales or their raw byte representation")
    inputs = (x, woa, wob, descale_wob)
    if any(a.device != x.device or not a.is_contiguous() for a in inputs):
        raise ValueError("Expected contiguous inputs on the same NPU")
    if woa.shape != (groups, K1, N1):
        raise ValueError(f"Expected WoA shape ({groups}, {K1}, {N1}), got {tuple(woa.shape)}")
    if _is_fractal_nz(woa):
        raise ValueError("attn_epilogue only supports ND WoA; got FRACTAL_NZ WoA")
    if wob.dim() == 2:
        if wob.shape[0] != k2 or not _is_fractal_nz(wob):
            raise ValueError(
                f"Expected 2D WoB shape ({k2}, dim) in FRACTAL_NZ (format 29); "
                f"got shape={tuple(wob.shape)}, fractal_nz={_is_fractal_nz(wob)}"
            )
        dim = wob.shape[1]
        w2_bound = _bind(wob, tla.arch.RowMajor, (k2, dim), FP8)
    elif wob.dim() == 4:
        if wob.shape[1] != k2 // 16 or wob.shape[2] != 16 or wob.shape[3] != 32:
            raise ValueError(
                f"Expected 4D FRACTAL_NZ WoB shape (dim//32, {k2 // 16}, 16, 32); got {tuple(wob.shape)}"
            )
        dim = wob.shape[0] * 32
        w2_bound = _bind(wob.view(k2, dim), tla.arch.RowMajor, (k2, dim), FP8)
    else:
        raise ValueError(f"Expected 2D FRACTAL_NZ or 4D NZ WoB tensor, got {tuple(wob.shape)}")
    if dim <= 0 or dim % MX != 0:
        raise ValueError(f"Unexpected WoB output dimension: {dim}")
    expected_descale = (k2 // 64, dim, 2)
    if tuple(descale_wob.shape) != expected_descale:
        raise ValueError(
            f"Expected descale_wob shape {expected_descale} (matching aclnnQuantMatmulWeightNz), "
            f"got {tuple(descale_wob.shape)}"
        )
    if not t:
        return PreparedAttnEpilogue(
            inputs,
            torch.empty((t, dim), dtype=torch.bfloat16, device=x.device),
            (),
            None,
            0,
        )
    cores = _cores(x.device)
    p = _tiles(t, groups, cores, dim)
    padded, _ = _padded_rows(t)
    out = torch.empty((padded, dim), dtype=torch.bfloat16, device=x.device)
    _, _, _, yq_tensor, ysc_tensor, out_f32_tensor = _workspace(x.device, k2, dim)
    activation = x.view(t, width)
    tensors = (
        _bind(activation[:1], shape=(1, width)),
        out_f32_tensor,
        _bind(woa.view(groups * K1, N1), tla.arch.RowMajor, (groups * K1, N1)),
        w2_bound,
        _bind(descale_wob.view(k2 // 64, dim * 2), tla.arch.RowMajor, (k2 // 64, dim * 2), E8),
        yq_tensor,
        ysc_tensor,
        _bind(out[:1], shape=(1, dim)),
        padded,
        t,
    )
    art = _artifact(x.device, cores, p, tensors)
    return PreparedAttnEpilogue(inputs, out[:t], tensors, art, cores, None)


def run(x, woa, wob, descale_wob):
    """Apply BF16 and MXFP8 projections and return BF16 [T, dim]."""
    return prepare_attn_epilogue(x, woa, wob, descale_wob).run()
