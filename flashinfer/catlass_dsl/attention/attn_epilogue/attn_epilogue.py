"""BF16 grouped projection followed by an MXFP8 output projection."""

from collections import OrderedDict
from dataclasses import dataclass, replace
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
N2 = 5120
MX = 32
FP8_C0 = 32
L1_BYTES = 512 * 1024
L0_AB_BYTES = 64 * 1024
L0C_ELEMENTS = 64 * 1024
# Peak cube rates used only to rank candidate tilings: BF16 432 TFLOPS and
# MXFP8 at twice the MAC rate (864 TFLOPS).
BF16_MAC_PER_S = 216e12
FP8_MAC_PER_S = 432e12
# Measured per-core MTE2 bandwidth on Ascend950 (msprof active_bw), used only to
# weight GM traffic when ranking candidate tilings.
MTE2_BYTES_PER_S = 118e9
W2_PREFETCH_PANELS = 2
# Tail rows a slab may read past the token count before the host pads a copy.
PAD_COPY_BYTES = 4 << 20
FP8 = tla.Float8E4M3FN
E8 = tla.Float8E8M0
BF16 = tla.BFloat16
F32 = tla.Float32
RNE = tla.params.RoundMode.CAST_RINT
EVEN = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO)
ODD = tla.params.CastParams(reg_slot=tla.params.RegSlot.ONE)
TO_BF16 = tla.params.CastParams(
    reg_slot=tla.params.RegSlot.ZERO,
    round_mode=RNE,
    sat_mode=tla.params.SatMode.NOSAT,
)
TO_BF16_ODD = tla.params.CastParams(
    reg_slot=tla.params.RegSlot.ONE,
    round_mode=RNE,
    sat_mode=tla.params.SatMode.NOSAT,
)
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
PACK_FP8 = tla.params.NormalStoreParams(store_dist=tla.params.StoreDist.DIST_PACK_B16)
STORE_SCALE = tla.params.UnalignStoreParams()


@dataclass(frozen=True)
class Tiles:
    # Rows the kernel covers, always ``m * m_tiles``. Quantising the token count up
    # to this capacity keeps every shape that shares a tile schedule on one kernel;
    # the caller pads the output and returns the leading ``T`` rows.
    rows: int
    m: int
    m_tiles: int
    groups: int
    n1: int
    n2: int
    k1: int
    k2: int
    l0k: int
    rope_rows: int
    rope_heads: int
    x_slabs: int = 2
    resident_scales: bool = True
    balance_first: bool = False
    l0k2: int = 128
    bf16_epilogue: bool = True
    x_wave: bool = False
    resident_a_scales1: bool = False
    resident_a_scales2: bool = False
    l1_slots1: int = 2
    l1_slots2: int = 2
    overlap_projections: bool = False
    large_m_prefix: bool = False
    row_pipeline: bool = False
    group_prefix_32: bool = False
    row_pipeline_32: bool = False
    prefix_bands: tuple[int, ...] = ()
    suffix_bands: tuple[int, ...] = ()
    balanced_large: bool = False
    bypass_raw_x: bool = False
    local_x: bool = False
    paired_quant: bool = False
    early_input_groups: int = 0
    early_w2: bool = False
    group_major_x: bool = False
    # Alternate L0C/UB slots so CUBE, FIXP and Vector work on adjacent tiles.
    pipeline_epilogue: bool = False
    # When set, ``rows``/``m_tiles`` are placeholders: the geometry is fixed and
    # the kernel receives the row slab count at launch, so one binary serves
    # every token count.
    dyn_rows: bool = False
    # Walk the row slab inside the tile sweep instead of outside it, so the tiles
    # running side by side share one weight panel while they cover several slabs.
    row_minor: bool = False
    # Cover two row slabs per first-projection tile, so one pass over a W1 panel
    # feeds twice the rows. An odd slab count leaves the last tile with one slab.
    row_pair: bool = False
    # The same doubling for the second projection, which halves the W2 passes.
    row_pair_out: bool = False
    # Second-projection output width (WoB's first dimension).
    dim: int = N2
    # Streaming weight loads that skip L2 so the other stage's weights stay cached.
    bypass_weights1: bool = False
    bypass_weights2: bool = False
    # Stream the first-stage activation instead of caching it in L2.
    bypass_input1: bool = False
    # Weights packed once into per-output-tile nZ panels for contiguous loads.
    packed_weights1: bool = False
    packed_weights2: bool = False
    # Weights arrive as pre-formatted FRACTAL_NZ storage.
    w1_nz: bool = False
    w1_nz_grouped: bool = False
    w2_nz: bool = False
    # Split a raw ColumnMajor W1 panel copy into independent MTE2 copies.
    w1_copy_splits: int = 1
    # Prefetch W2 panels before waiting for stage-1 output.
    preload_output2: bool = False
    # Store the quantized intermediate in zN panels for contiguous output-stage loads.
    packed_y: bool = False
    # Store the quantized intermediate in panel-major [kpanel][m][panel] blocks so
    # both the vector stores and the output-stage panel loads stay contiguous.
    panel_y: bool = False
    # Gate the first projection on the vector-side activation-ready flags.
    x_gate: bool = True
    # Stream the second-stage weight scales without caching them in L2.
    bypass_scales2: bool = False
    # Publish readiness with a writeback-pipe-only vector rendezvous.
    async_barrier: bool = False
    # Replace the AIV rendezvous and local flags with a paired cube/vector sync_all.
    sync_all_pair: bool = False
    # Maximum number of L0 lanes for the second projection.
    l0_max_slots2: int = 2
    # Maximum number of L0 double-buffer lanes for the first projection.
    l0_max_slots1: int = 2
    # First-projection head/tail K panels streamed without L2 caching to leave
    # room for the intermediate and output buffers.
    bypass_w1_head: int = 0
    bypass_w1_tail: int = 0
    # Second-projection tail K panels kept in L2 while the rest stream.
    cache_w2_tail: int = 0
    # Stream the final output write without allocating it in L2.
    bypass_out: bool = False
    # Wide groupings use the 32-row-unit grouped kernel so arbitrary token
    # counts only pad to the finer row unit.
    grouped32: bool = False
    wave_y: bool = False
    # Padding bytes between packed weight output-tile regions.
    pack_pad: int = 0
    pack_pad2: int = 0
    # Diagnostic: 1 runs only the first projection.
    probe_stage: int = 0
    # Diagnostic: cap the number of output-stage panels preloaded into L1.
    preload2: int = 0
    # Store the quantised intermediate as packed zN panels.
    y_zn: bool = False
    # Diagnostic: limit the output-stage K panels.
    stage2_panels: int = 0
    # Diagnostic: skip the final output write.
    skip_out: bool = False
    # Diagnostic: skip loading the output-stage activation scales.
    no_a_scales: bool = False
    # Panels of W2 prefetched into L2 by the idle vector cores during the
    # first-stage epilogue tail.
    prefetch_w2: int = 0
    # Output-stage weight panels read through L2 instead of bypassing it.
    cache_head2: int = 0
    # Diagnostic: emit phase timestamps from the cube and vector branches.
    trace: bool = False
    # Split the 96-row stage-1 tile into two 256-wide tiles.
    split_n1: bool = False
    # Inner K step of the output-stage MX GEMM.
    s2_inner: int = 128
    # Diagnostic: scalar-blocking hardware timestamps.
    htrace: bool = False
    # Stage-1 L0 ring depth (paired with l0k).
    s1_l0: int = 2
    # Diagnostic: byte skew between stage-1 A and B L1 regions.
    l1_skew: int = 0
    # Use cube unit_flag chaining on the first projection too.
    s1_unit: bool = False
    # Diagnostic: skip the output-stage L1-slot free wait on MTE2.
    skip_av1: bool = False
    # Diagnostic: padding bytes between stage-1 B L1 slots.
    b1_slot_pad: int = 0
    # Number of fixpipe->vector chunks for the first projection output.
    fix_chunks: int = 8
    # Split the final output fixpipe write into row chunks.
    out_split: int = 1
    # Diagnostic: skip first-stage cube mmads.
    skip_mmad: bool = False
    # Diagnostic: skip first-stage MTE1 copies.
    skip_mte1: bool = False
    # Prefetch first-stage activations into L2 from the idle vector cores.
    prefetch_x: bool = False
    # Load stage-1 activations into L1 via idle vector cores (single-unit gs<=4).
    vec_x_s1: bool = False
    # Load stage-1 ND weights as RowMajor (n, panel) -> zN instead of ColMajor -> nZ.
    w1_row_zn: bool = False
    # Fast single-unit path (T<=128): 3-slot vec_x + P2=128 (8/4 slots) + local-first Stage 2.
    p128_lf: bool = False


@tla.jit
def _row(ptr, m, n, stride):
    return tla.make_tensor(
        ptr, tla.make_layout(tla.make_shape(m, n), tla.make_stride(stride, 1))
    )


@tla.jit
def _col(ptr, m, n, stride):
    return tla.make_tensor(
        ptr, tla.make_layout(tla.make_shape(m, n), tla.make_stride(1, stride),
                             layoutTag=tla.arch.ColumnMajor)
    )


@tla.jit
def _tile(ptr, m, n, tag):
    return tla.make_tensor(ptr, tla.make_layout_with_tag((m, n), ptr.dtype, tag))


@tla.jit
def _sub(tensor, r, c, m, n):
    return tla.get_tile(tensor, tla.make_coord(r, c), tla.make_shape(m, n))


@tla.jit
def _valid_rows(total, start, cap: tla.Constexpr[int]):
    valid = total - start
    if valid < 0:
        valid = tla.as_numeric(0)
    if valid > cap:
        valid = tla.as_numeric(cap)
    return valid


@tla.jit
def _row_base(start, total, cap: tla.Constexpr[int]):
    """First row a slab really reads, clamped so its ``cap`` rows stay in range.

    The last slab of an unpadded token count would otherwise read past the
    activation. Pulling it back repeats rows an earlier slab already covered,
    which costs one extra pass over the tail instead of an out-of-range read.
    """
    base = start
    if base > total - cap:
        base = total - cap
    if base < 0:
        base = tla.as_numeric(0)
    return base


@tla.jit
def _pack_bf16(even, odd):
    lo = even.to(BF16, TO_BF16).bitcast(tla.UInt16)
    hi = odd.to(BF16, TO_BF16_ODD).bitcast(tla.UInt16)
    return tla.bitwise_or(lo, hi).bitcast(BF16)


@tla.jit
def _mx128(x, group_index, q, sc):
    """Quantize four consecutive 32-value BF16 groups from one SIMD register."""
    abs_mask = tla.full(0x7FFF, dtype=tla.UInt16)
    absolute = tla.bitwise_and(x.bitcast(tla.UInt16), abs_mask)
    even, odd = tla.deinterleave(absolute, absolute)
    paired = tla.max(even, odd)
    mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.UInt16)
    maximum = paired.reduce(tla.ReductionOp.MAX, mode=tla.ReduceMode.INTRA_BLOCK, mask=mask)
    exponent = tla.shift_right(maximum, 7)
    emax = tla.full(8, dtype=tla.UInt16)
    scale = tla.sub(tla.max(exponent, emax), emax)
    inverse = tla.sub(tla.full(254, dtype=tla.UInt16), scale)
    inverse = tla.shift_left(tla.gather(inverse, group_index), 7)
    # Scaling by a power of two is exact within the FP8 conversion range.
    scaled = tla.mul(x, inverse.bitcast(BF16))
    packed = scaled.to(FP8, QUANT_FP8).bitcast(tla.UInt8)
    q.store(packed, params=PACK_FP8)
    nan_scale = tla.full(255, dtype=tla.UInt16)
    nan = tla.cmp(maximum, tla.full(0x7F80, dtype=tla.UInt16), "gt")
    scale = tla.where(nan, nan_scale, scale)
    scale_bytes, _ = tla.deinterleave(scale.bitcast(tla.UInt8), scale.bitcast(tla.UInt8))
    sc.store(scale_bytes, params=STORE_SCALE)


@tla.jit
def _mx256_scale(even, odd):
    mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.UInt16)
    maximum = tla.max(even, odd).reduce(tla.ReductionOp.MAX,
                                       mode=tla.ReduceMode.INTRA_BLOCK, mask=mask)
    exponent = tla.shift_right(maximum, 7)
    emax = tla.full(8, dtype=tla.UInt16)
    scale = tla.sub(tla.max(exponent, emax), emax)
    inverse = tla.shift_left(tla.sub(tla.full(254, dtype=tla.UInt16), scale), 7)
    return maximum, scale, inverse


@tla.jit
def _mx256_values(x0, x1, groups0, groups1):
    # Each 32-byte reduction block covers 32 input values after folding pairs.
    abs_mask = tla.full(0x7FFF, dtype=tla.UInt16)
    abs0 = tla.bitwise_and(x0.bitcast(tla.UInt16), abs_mask)
    abs1 = tla.bitwise_and(x1.bitcast(tla.UInt16), abs_mask)
    even, odd = tla.deinterleave(abs0, abs1)
    maximum, scale, inverse = _mx256_scale(even, odd)
    scaled0 = tla.mul(x0, tla.gather(inverse, groups0).bitcast(BF16))
    scaled1 = tla.mul(x1, tla.gather(inverse, groups1).bitcast(BF16))
    return (scaled0.to(FP8, QUANT_FP8).bitcast(tla.UInt8),
            scaled1.to(FP8, QUANT_FP8).bitcast(tla.UInt8), maximum, scale)


@tla.jit
def _mx_scale_bytes(maximum, scale):
    nan = tla.cmp(maximum, tla.full(0x7F80, dtype=tla.UInt16), "gt")
    scale = tla.where(nan, tla.full(255, dtype=tla.UInt16), scale)
    scale_bytes, _ = tla.deinterleave(scale.bitcast(tla.UInt8), scale.bitcast(tla.UInt8))
    return scale_bytes


@tla.jit
def _mx256(x0, x1, groups0, groups1, q0, q1, sc):
    first, second, maximum, scale = _mx256_values(x0, x1, groups0, groups1)
    q0.store(first, params=PACK_FP8)
    q1.store(second, params=PACK_FP8)
    sc.store(_mx_scale_bytes(maximum, scale), params=STORE_SCALE)


@tla.jit
def _linear(ptr, extent):
    return tla.make_tensor(ptr, tla.make_layout(tla.make_shape(extent), tla.make_stride(1)))


@tla.jit
def _mx256_interleaved(even, odd, groups, payload, scales):
    # Each lane holds one even and one odd activation in the same MX group.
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
def _quantize_activations(src, payload, scales, count: tla.Constexpr[int],
                          paired: tla.Constexpr[bool] = False):
    x = _row(src, 1, count, count)
    q = _row(tla.recast_ptr(payload, dtype=tla.UInt8), 1, count, count)
    sc = _row(tla.recast_ptr(scales, dtype=tla.UInt8), 1, count // MX, count // MX)
    with tla.vec.func(mode="simd"):
        lanes = tla.arange(dtype=tla.Int16).bitcast(tla.UInt16)
        group = tla.shift_right(lanes, 5)
        if tla.const_expr(paired):
            groups = tla.shift_right(lanes, 4)
            end = count // 256 * 256
            src_window = _linear(src, 256)
            for j in tla.range(0, end, 256):
                pair, src_window = src_window.load(params=LOAD_INTERLEAVED_BF16)
                _mx256_interleaved(pair[0], pair[1], groups, _sub(q, 0, j, 1, 256),
                                   _sub(sc, 0, j // MX, 1, 8))
            if tla.const_expr(end != count):
                _mx128(_sub(x, 0, end, 1, 128).load(), group,
                       _sub(q, 0, end, 1, 128), _sub(sc, 0, end // MX, 1, 4))
        else:
            for j in tla.range(0, count, 128):
                _mx128(_sub(x, 0, j, 1, 128).load(), group,
                       _sub(q, 0, j, 1, 128), _sub(sc, 0, j // MX, 1, 4))


@tla.jit
def _a_scales(ptr, m, n, pitch):
    return tla.make_tensor(
        ptr, tla.make_layout(tla.make_shape((1, m), (2, n // 2)),
                             tla.make_stride((1, pitch), (1, 2)),
                             layoutTag=tla.arch.RowMajorMxScaleA,
                             origin_shape=tla.make_shape(m, n))
    )


@tla.jit
def _b_scales(ptr, k, n, pitch):
    return tla.make_tensor(
        ptr, tla.make_layout(tla.make_shape((2, k // 2), (1, n)),
                             tla.make_stride((1, 2), (1, pitch)),
                             layoutTag=tla.arch.ColMajorMxScaleB,
                             origin_shape=tla.make_shape(k, n))
    )


@tla.jit
def _wave_scale_copy(sa, l1, start_block: tla.Constexpr[int], count: tla.Constexpr[int],
                     m: tla.Constexpr[int], row_base, a_panel_rows):
    src = tla.make_tensor(
        sa + (start_block * a_panel_rows + row_base) * 4,
        tla.make_layout(
            tla.make_shape(count, (1, m), (2, 2)),
            tla.make_stride(a_panel_rows * 4, (1, 4), (1, 2)),
            origin_shape=tla.make_shape(count, m, 4),
            layoutTag=tla.arch.RowMajorMxScaleA))
    dst = tla.make_tensor(
        l1 + start_block * 64,
        tla.make_layout(
            tla.make_shape(count, (16, m // 16), (2, 2)),
            tla.make_stride(64, (2, 8192), (1, 32)),
            origin_shape=tla.make_shape(count, m, 4),
            layoutTag=tla.arch.zZMxScale))
    tla.copy(dst, src)


@tla.jit
def _store_scales(gm, ub, row, col, rows, cols, stride):
    target = tla.recast_ptr(gm + row * stride + col, dtype=tla.UInt8)
    source = tla.recast_ptr(ub, dtype=tla.UInt8)
    tla.copy(_row(target, rows, cols, stride), _row(source, rows, cols, cols),
             tla.params.CopyUbToGmParams(compact=True))


@tla.jit
def _rope_ub(x, sine, cosine, rows, heads: tla.Constexpr[int]):
    with tla.vec.func(mode="simd"):
        for r in tla.range(rows):
            s, _ = tla.deinterleave(_sub(sine, r, 0, 1, 64).load(),
                                     _sub(sine, r, 0, 1, 64).load())
            c, _ = tla.deinterleave(_sub(cosine, r, 0, 1, 64).load(),
                                     _sub(cosine, r, 0, 1, 64).load())
            for h in tla.range_constexpr(heads):
                tail = _sub(x, r, (h + 1) * HEAD_DIM - 64, 1, 64)
                ab = tail.load()
                a = ab.to(F32, EVEN)
                b = ab.to(F32, ODD)
                re = tla.add(tla.mul(a, c), tla.mul(b, s))
                im = tla.sub(tla.mul(b, c), tla.mul(a, s))
                tail.store(_pack_bf16(re, im))


@tla.jit
def _zero_x_tail(x, valid, rows: tla.Constexpr[int], width: tla.Constexpr[int]):
    with tla.vec.func(mode="simd"):
        zeros = tla.full(0, dtype=BF16)
        for row in tla.range(valid, rows):
            for col in tla.range(0, width, 128):
                _sub(x, row, col, 1, 128).store(zeros)


@tla.jit
def _zero_quantized(payload, scales, count: tla.Constexpr[int]):
    q = _row(tla.recast_ptr(payload, dtype=tla.UInt8), 1, count, count)
    sc = _row(tla.recast_ptr(scales, dtype=tla.UInt8), 1, count // MX, count // MX)
    with tla.vec.func(mode="simd"):
        zeros = tla.full(0, dtype=tla.UInt8)
        for i in tla.range(0, count, 256):
            _sub(q, 0, i, 1, 256).store(zeros)
        for j in tla.range_constexpr(0, count // MX, 256):
            width = min(256, count // MX - j)
            mask, _ = tla.update_mask(width, dtype=tla.UInt8)
            _sub(sc, 0, j, 1, width).store(zeros, mask=mask)


@tla.jit
def _prepare_x(x, sin, cos, aq, asc, scratch, points: tla.Constexpr[Tiles],
               slab: tla.Constexpr[int], wave: tla.Constexpr[int],
               first_group: tla.Constexpr[int], group_count: tla.Constexpr[int]):
    rows = points.rope_rows
    if tla.const_expr(points.prefix_bands):
        bands = points.prefix_bands if first_group == 0 else points.suffix_bands
        band_heads = bands[slab]
        heads = min(band_heads, points.rope_heads)
        width = heads * HEAD_DIM
        slab_offset = sum(bands[:slab]) * HEAD_DIM
        col_tiles = band_heads // heads
    else:
        heads = points.rope_heads
        width = heads * HEAD_DIM
        slab_width = K1 // points.x_slabs
        slab_offset = slab * slab_width
        col_tiles = slab_width // width
    # Four-row batches fit a single pass over both slots. The same group
    # count in each slab and half keeps the row assigned to each slot fixed.
    reuse_angles = (points.balance_first and points.early_input_groups == 0 and 60 <= points.rows <= 112
                    and (slab > 0 or first_group > 0))
    groups = group_count * col_tiles
    elems = rows * width
    capacity = rows * points.rope_heads * HEAD_DIM
    wave_height = points.m if points.x_wave else points.m * points.m_tiles
    row_batches = wave_height // rows
    vec = tla.arch.block_idx() * 2 + tla.arch.sub_block_idx()
    vecs = tla.arch.block_num() * 2
    original = tla.recast_ptr(scratch, dtype=BF16)
    sine = tla.recast_ptr(scratch + 4 * capacity, dtype=F32)
    cosine = tla.recast_ptr(scratch + 4 * capacity + 512 * rows, dtype=F32)
    payload = tla.recast_ptr(scratch + 4 * capacity + 1024 * rows, dtype=FP8)
    scales = tla.recast_ptr(scratch + 6 * capacity + 1024 * rows, dtype=E8)
    in_mutexes = [tla.mutex("rope_input", id=0), tla.mutex("rope_input", id=1)]
    out_mutexes = [tla.mutex("rope_output", id=2), tla.mutex("rope_output", id=3)]
    for first in tla.range(vec, row_batches * groups, 2 * vecs):
        for slot in tla.range_constexpr(2):
            task = first + slot * vecs
            if task < row_batches * groups:
                r = wave * wave_height + task // groups * rows
                group = first_group + task % groups // col_tiles
                c = group * K1 + slab_offset + task % col_tiles * width
                valid = _valid_rows(points.rows, r, rows)
                src = _row(original + slot * capacity, rows, width, width)
                s = _row(sine + slot * rows * 64, rows, 64, 64)
                co = _row(cosine + slot * rows * 64, rows, 64, 64)
                q = _row(payload + slot * capacity, rows, width, width)
                sc = _row(scales + slot * capacity // MX, rows, width // MX, width // MX)
                in_mutexes[slot].lock(pipe=tla.pipes.MTE2)
                if valid > 0:
                    if tla.const_expr(points.bypass_raw_x):
                        tla.copy(_sub(src, 0, 0, valid, width), _sub(x, r, c, valid, width),
                                 cache_policy=tla.params.CachePolicy.DISABLE)
                    else:
                        tla.copy(_sub(src, 0, 0, valid, width), _sub(x, r, c, valid, width))
                    if tla.const_expr(not reuse_angles):
                        tla.copy(_sub(s, 0, 0, valid, 64), _sub(sin, r, 0, valid, 64))
                        tla.copy(_sub(co, 0, 0, valid, 64), _sub(cos, r, 0, valid, 64))
                in_mutexes[slot].unlock(pipe=tla.pipes.MTE2)

                in_mutexes[slot].lock(pipe=tla.pipes.VECTOR)
                out_mutexes[slot].lock(pipe=tla.pipes.VECTOR)
                if tla.const_expr(points.rows == points.m * points.m_tiles):
                    _rope_ub(src, s, co, rows, heads)
                    _quantize_activations(src.ptr, q.ptr, sc.ptr, elems, points.paired_quant)
                else:
                    if valid == 0:
                        _zero_quantized(q.ptr, sc.ptr, elems)
                    else:
                        _zero_x_tail(src, valid, rows, width)
                        _rope_ub(src, s, co, valid, heads)
                        _quantize_activations(src.ptr, q.ptr, sc.ptr, elems, points.paired_quant)
                out_mutexes[slot].unlock(pipe=tla.pipes.VECTOR)
                in_mutexes[slot].unlock(pipe=tla.pipes.VECTOR)

                out_mutexes[slot].lock(pipe=tla.pipes.MTE3)
                if tla.const_expr(points.group_major_x):
                    # Keep the activation rows of each W1 group contiguous.
                    group_row = group * points.m * points.m_tiles + r
                    col = c % K1
                    tla.copy(_row(aq.ptr + group_row * K1 + col, rows, width, K1), q)
                    _store_scales(asc.ptr, sc.ptr, group_row, col // MX, rows, width // MX, K1 // MX)
                else:
                    tla.copy(_sub(aq, r, c, rows, width), q)
                    _store_scales(asc.ptr, sc.ptr, r, c // MX, rows, width // MX,
                                  points.groups * K1 // MX)
                out_mutexes[slot].unlock(pipe=tla.pipes.MTE3)


@tla.jit
def _prepare_local_x(x, sin, cos, l1, scratch, group, ready,
                     bands: tla.Constexpr[tuple]):
    # Each vector pair produces the X consumed by its own Cube.
    capacity = max(bands) // 2 * HEAD_DIM
    raw = tla.recast_ptr(scratch, dtype=BF16)
    sine = _row(tla.recast_ptr(scratch + 2 * capacity, dtype=F32), 1, 64, 64)
    cosine = _row(tla.recast_ptr(scratch + 2 * capacity + 256, dtype=F32), 1, 64, 64)
    payload = tla.recast_ptr(scratch + 2 * capacity + 512, dtype=FP8)
    scales = tla.recast_ptr(scratch + 3 * capacity + 512, dtype=E8)
    packed = tla.recast_ptr(scratch + 3 * capacity + 768, dtype=E8)
    local_a = _tile(tla.recast_ptr(l1, dtype=FP8), 1, K1, tla.arch.zN)
    local_scale = _tile(tla.recast_ptr(l1 + 16 * K1, dtype=E8), 1, K1 // MX, tla.arch.zZMxScale)
    source_slot = tla.mutex("private_x_load", id=0)
    result_slot = tla.mutex("private_x_write", id=2)
    sub = tla.arch.sub_block_idx()
    for band in tla.range_constexpr(len(bands)):
        heads = bands[band] // 2
        width = heads * HEAD_DIM
        col = sum(bands[:band]) * HEAD_DIM + sub * width
        source = _row(raw, 1, width, width)
        source_slot.lock(pipe=tla.pipes.MTE2)
        tla.copy(source, _sub(x, 0, group * K1 + col, 1, width))
        if tla.const_expr(band == 0):
            tla.copy(sine, _sub(sin, 0, 0, 1, 64))
            tla.copy(cosine, _sub(cos, 0, 0, 1, 64))
        source_slot.unlock(pipe=tla.pipes.MTE2)
        source_slot.lock(pipe=tla.pipes.VECTOR)
        result_slot.lock(pipe=tla.pipes.VECTOR)
        _rope_ub(source, sine, cosine, 1, heads)
        _quantize_activations(raw, payload, scales, width)
        count = width // MX
        # Each scale pair occupies the first row of a padded 16-row L1 block.
        source_pairs = _row(tla.recast_ptr(scales, dtype=tla.UInt16), 1, 128, 128)
        packed_pairs = _row(tla.recast_ptr(packed, dtype=tla.UInt16), 1, count * 8, count * 8)
        with tla.vec.func(mode="simd"):
            positions = tla.shift_left(tla.arange(dtype=tla.Int16).bitcast(tla.UInt16), 4)
            mask, _ = tla.update_mask(count // 2, dtype=tla.UInt16)
            tla.scatter(packed_pairs, source_pairs.load(), positions, mask=mask)
        result_slot.unlock(pipe=tla.pipes.VECTOR)
        source_slot.unlock(pipe=tla.pipes.VECTOR)
        result_slot.lock(pipe=tla.pipes.MTE3)
        tla.copy(_sub(local_a, 0, col, 1, width), _row(payload, 1, width, width))
        tla.copy(_sub(local_scale, 0, col // MX, 1, count), _tile(packed, 1, count, tla.arch.zZMxScale))
        result_slot.unlock(pipe=tla.pipes.MTE3)
        tla.cross_core_set_flag(ready[band], tla.pipes.MTE3)


@tla.jit
def _quantize_local_batch(src, payload, scales, rows: tla.Constexpr[int], width: tla.Constexpr[int]):
    q = _row(tla.recast_ptr(payload, dtype=tla.UInt16), 1, rows * width // 2, rows * width // 2)
    scale_pairs = _row(tla.recast_ptr(scales, dtype=tla.UInt16), 1, rows * width // (2 * MX),
                       rows * width // (2 * MX))
    with tla.vec.func(mode="simd"):
        lanes = tla.arange(dtype=tla.Int16).bitcast(tla.UInt16)
        groups = tla.shift_right(lanes, 5)
        group_hi = tla.add(groups, tla.full(4, dtype=tla.UInt16))
        # Scatter two FP8 values per lane into a C0 column block. Scale
        # pairs use separate groups of 16 rows in the ZZM layout.
        blocks = tla.mul(tla.shift_right(lanes, 4), tla.full(rows * 16, dtype=tla.UInt16))
        offsets = tla.add(blocks, tla.bitwise_and(lanes, tla.full(15, dtype=tla.UInt16)))
        scale_offsets = tla.mul(lanes, tla.full(16, dtype=tla.UInt16))
        mask_payload = tla.create_mask(pattern=tla.mask.VL64, dtype=tla.UInt16)
        mask_pairs = tla.create_mask(pattern=tla.mask.VL4, dtype=tla.UInt16)
        for row in tla.range(rows):
            row_offset = tla.full(tla.cast(row * 16, tla.Int16), dtype=tla.Int16).bitcast(tla.UInt16)
            scale_row = tla.full(tla.cast(row % 16, tla.Int16), dtype=tla.Int16).bitcast(tla.UInt16)
            row_q = tla.add(offsets, row_offset)
            row_sc = tla.add(scale_offsets, scale_row)
            for c in tla.range(0, width, 256):
                x0 = _sub(src, row, c, 1, 128).load()
                x1 = _sub(src, row, c + 128, 1, 128).load()
                q0, q1, maximum, scale = _mx256_values(x0, x1, groups, group_hi)
                q0, _ = tla.deinterleave(q0, q0)
                q1, _ = tla.deinterleave(q1, q1)
                out = c * rows // 2
                tla.scatter(_sub(q, 0, out, 1, rows * 64), q0.bitcast(tla.UInt16),
                            row_q, mask=mask_payload)
                tla.scatter(_sub(q, 0, out + rows * 64, 1, rows * 64), q1.bitcast(tla.UInt16),
                            row_q, mask=mask_payload)
                pairs_per_row = width // (2 * MX)
                scale_block = row // 16 * pairs_per_row * 16
                tla.scatter(_sub(scale_pairs, 0, scale_block + c * 16 // (2 * MX), 1, 64),
                            _mx_scale_bytes(maximum, scale).bitcast(tla.UInt16), row_sc, mask=mask_pairs)


@tla.jit
def _prepare_batch_local_x(x, sin, cos, l1, scratch, group, ready, p: tla.Constexpr[Tiles]):
    rows = p.m
    bands = p.suffix_bands
    capacity = rows * max(bands) // 2 * HEAD_DIM
    original = tla.recast_ptr(scratch, dtype=BF16)
    sine = _row(tla.recast_ptr(scratch + 4 * capacity, dtype=F32), rows, 64, 64)
    cosine = _row(tla.recast_ptr(scratch + 4 * capacity + 256 * rows, dtype=F32), rows, 64, 64)
    output = tla.recast_ptr(scratch + 4 * capacity + 512 * rows, dtype=FP8)
    scales = tla.recast_ptr(scratch + 6 * capacity + 512 * rows, dtype=E8)
    local_a = _tile(tla.recast_ptr(l1, dtype=FP8), rows, K1, tla.arch.zN)
    local_scale = _tile(tla.recast_ptr(l1 + rows * K1, dtype=E8), rows, K1 // MX, tla.arch.zZMxScale)
    reads = (tla.mutex("local_batch_read", id=0), tla.mutex("local_batch_read", id=1))
    writes = (tla.mutex("local_batch_wrote", id=2), tla.mutex("local_batch_wrote", id=3))
    sub = tla.arch.sub_block_idx()
    for band in tla.range_constexpr(len(bands)):
        slot = band % 2
        read = reads[slot]
        wrote = writes[slot]
        payload = output + slot * capacity
        scale = scales + slot * capacity // MX
        heads = bands[band] // 2
        width = heads * HEAD_DIM
        col = sum(bands[:band]) * HEAD_DIM + sub * width
        src = _row(original + slot * capacity, rows, width, width)
        read.lock(pipe=tla.pipes.MTE2)
        tla.copy(_sub(src, 0, 0, p.rows, width), _sub(x, 0, group * K1 + col, p.rows, width))
        if tla.const_expr(band == 0):
            tla.copy(_sub(sine, 0, 0, p.rows, 64), sin)
            tla.copy(_sub(cosine, 0, 0, p.rows, 64), cos)
        read.unlock(pipe=tla.pipes.MTE2)
        read.lock(pipe=tla.pipes.VECTOR)
        wrote.lock(pipe=tla.pipes.VECTOR)
        if tla.const_expr(p.rows < rows):
            _zero_x_tail(src, p.rows, rows, width)
        _rope_ub(src, sine, cosine, p.rows, heads)
        _quantize_local_batch(src, payload, scale, rows, width)
        wrote.unlock(pipe=tla.pipes.VECTOR)
        read.unlock(pipe=tla.pipes.VECTOR)
        wrote.lock(pipe=tla.pipes.MTE3)
        tla.copy(_sub(local_a, 0, col, rows, width), _tile(payload, rows, width, tla.arch.zN))
        tla.copy(_sub(local_scale, 0, col // MX, rows, width // MX),
                 _tile(scale, rows, width // MX, tla.arch.zZMxScale))
        wrote.unlock(pipe=tla.pipes.MTE3)
        tla.cross_core_set_flag(ready[band], tla.pipes.MTE3)


@tla.jit
def _l1_specs_bf16(m, n, k, panel, resident_scales=True, resident_a=False, max_slots=2):
    """Size an unscaled BF16 GEMM's L1 buffers in bytes."""
    padded = (m + 15) // 16 * 16
    streaming_slots = max(1, L1_BYTES // (2 * (padded + n) * panel))
    slots = min(max_slots, k // panel, streaming_slots)
    whole_a_bytes = 2 * padded * k
    b_bytes = 2 * slots * n * panel
    keep_a = m <= 32 and whole_a_bytes + b_bytes <= L1_BYTES
    a_k = k if keep_a else slots * panel
    a_bytes = 2 * padded * a_k
    return slots, padded, keep_a, a_bytes, b_bytes


@tla.jit
def _l1_bytes_bf16(m, n, k, panel, resident_scales=True, resident_a=False, max_slots=2):
    _, _, _, a, b = _l1_specs_bf16(
        m, n, k, panel, resident_scales, resident_a, max_slots
    )
    return a + b


@tla.jit
def _l1_specs(m, n, k, panel, resident_scales, resident_a=False, max_slots=2):
    slots = min(max_slots, k // panel)
    padded = (m + 15) // 16 * 16
    b_bytes = slots * n * panel
    sb_bytes = n * (k if resident_scales else slots * panel) // MX
    whole_a_bytes = padded * k
    whole_sa_bytes = ((whole_a_bytes // MX + 511) // 512) * 512
    keep_a = m <= 32 and whole_a_bytes + b_bytes + whole_sa_bytes + sb_bytes <= L1_BYTES
    a_k = k if keep_a else slots * panel
    a_bytes = padded * a_k
    sa_bytes = whole_sa_bytes if resident_a else ((a_bytes // MX + 511) // 512) * 512
    return slots, padded, keep_a, a_bytes, b_bytes, sa_bytes, sb_bytes


@tla.jit
def _l1_bytes(m, n, k, panel, resident_scales, resident_a=False, max_slots=2):
    _, _, _, a, b, sa, sb = _l1_specs(m, n, k, panel, resident_scales, resident_a, max_slots)
    return a + b + sa + sb


def _w2_pair_slots(pair_m, n, k, panel, max_slots, resident_scales, resident_a):
    """Deepest W2 ring the doubled output tile still fits into L1."""
    for slots in range(max_slots, 0, -1):
        if _l1_bytes(pair_m, n, k, panel, resident_scales, resident_a, slots) <= L1_BYTES:
            return slots
    return 1


@tla.jit
def _copy_nz_panel_bf16(dst, b, seq, col, panel: tla.Constexpr[int],
                        n: tla.Constexpr[int], total_cols: tla.Constexpr[int],
                        bypass: tla.Constexpr[bool],
                        grouped_nz: tla.Constexpr[bool] = False):
    """Copy a (panel, n) panel from a FRACTAL_NZ [total_cols, K] BF16 weight."""
    if tla.const_expr(grouped_nz):
        group_elems = (K1 // 16) * (N1 // 16) * 256
        kblock_elems = (N1 // 16) * 256
        base = (b + (col // N1) * group_elems
                + (seq * (panel // 16)) * kblock_elems
                + ((col % N1) // 16) * 256)
    else:
        kblock_elems = (total_cols // 16) * 256
        base = b + (seq * (panel // 16)) * kblock_elems + (col // 16) * 256
    for kb in tla.range_constexpr(panel // 16):
        src = tla.make_tensor(
            base + kb * kblock_elems,
            tla.make_layout_with_tag((16, n), BF16, tla.arch.nZ))
        if tla.const_expr(bypass):
            tla.copy(_sub(dst, kb * 16, 0, 16, n), src,
                     cache_policy=tla.params.CachePolicy.DISABLE)
        else:
            tla.copy(_sub(dst, kb * 16, 0, 16, n), src,
                     cache_policy=tla.params.CachePolicy.NORMAL)


@tla.jit
def _copy_bf16_panel(dst, b, seq, n: tla.Constexpr[int], k: tla.Constexpr[int],
                     panel: tla.Constexpr[int], splits: tla.Constexpr[int],
                     bypass: tla.Constexpr[bool],
                     normal: tla.Constexpr[bool] = False,
                     row_zn: tla.Constexpr[bool] = False):
    if tla.const_expr(row_zn):
        dst_zn = _tile(dst.ptr, n, panel, tla.arch.zN)
        n_part = n // splits
        for sc in tla.range_constexpr(splits):
            src = _row(b + sc * n_part * k + seq * panel, n_part, panel, k)
            if tla.const_expr(bypass):
                tla.copy(_sub(dst_zn, sc * n_part, 0, n_part, panel), src,
                         cache_policy=tla.params.CachePolicy.DISABLE)
            elif tla.const_expr(normal):
                tla.copy(_sub(dst_zn, sc * n_part, 0, n_part, panel), src,
                         cache_policy=tla.params.CachePolicy.NORMAL)
            else:
                tla.copy(_sub(dst_zn, sc * n_part, 0, n_part, panel), src)
    elif tla.const_expr(splits > 1):
        n_part = n // splits
        for sc in tla.range_constexpr(splits):
            src = _col(b + sc * n_part * k + seq * panel, panel, n_part, k)
            if tla.const_expr(bypass):
                tla.copy(_sub(dst, 0, sc * n_part, panel, n_part), src,
                         cache_policy=tla.params.CachePolicy.DISABLE)
            elif tla.const_expr(normal):
                tla.copy(_sub(dst, 0, sc * n_part, panel, n_part), src,
                         cache_policy=tla.params.CachePolicy.NORMAL)
            else:
                tla.copy(_sub(dst, 0, sc * n_part, panel, n_part), src)
    else:
        src = _col(b + seq * panel, panel, n, k)
        if tla.const_expr(bypass):
            tla.copy(dst, src, cache_policy=tla.params.CachePolicy.DISABLE)
        elif tla.const_expr(normal):
            tla.copy(dst, src, cache_policy=tla.params.CachePolicy.NORMAL)
        else:
            tla.copy(dst, src)


@tla.jit
def _vec_load_x(ub_acc, l1a, a_ptr, x_rdy, x_free, vx_flags, sub,
                m: tla.Constexpr[int], panel: tla.Constexpr[int],
                k: tla.Constexpr[int], pitch: tla.Constexpr[int]):
    """Load stage-1 activations from GM to L1 zN via idle vector cores (2 L1 slots)."""
    half = m // 2
    panels = k // panel
    ux0 = _row(ub_acc, half, panel, panel)
    ux1 = _row(ub_acc + half * panel, half, panel, panel)
    a_tiles_v = [_tile(l1a + s * m * panel, m, panel, tla.arch.zN)
                 for s in tla.range_constexpr(2)]
    vr0, vr1, vf0, vf1 = vx_flags
    tla.set_flag(vf0)
    tla.set_flag(vf1)
    row_off = sub * half
    for base_v in tla.range(0, panels, 2):
        for sv in tla.range_constexpr(2):
            pv = base_v + sv
            if pv >= 2:
                tla.cross_core_wait_flag(x_free[sv], tla.pipes.MTE3)
            if tla.const_expr(sv == 0):
                tla.wait_flag(vf0)
                tla.copy(ux0, _row(a_ptr + row_off * pitch + pv * panel, half, panel, pitch))
                tla.set_flag(vr0)
                tla.wait_flag(vr0)
                tla.copy(_sub(a_tiles_v[0], row_off, 0, half, panel), ux0)
                tla.set_flag(vf0)
            else:
                tla.wait_flag(vf1)
                tla.copy(ux1, _row(a_ptr + row_off * pitch + pv * panel, half, panel, pitch))
                tla.set_flag(vr1)
                tla.wait_flag(vr1)
                tla.copy(_sub(a_tiles_v[1], row_off, 0, half, panel), ux1)
                tla.set_flag(vf1)
            tla.cross_core_set_flag(x_rdy[sv], tla.pipes.MTE3)
    tla.wait_flag(vf0)
    tla.wait_flag(vf1)
    tla.pipe_barrier(tla.pipes.MTE3)


@tla.jit
def _zero_ub_f32(ptr, count: tla.Constexpr[int]):
    t = _row(ptr, 1, count, count)
    with tla.vec.func(mode="simd"):
        z = tla.full(0, dtype=F32)
        for j in tla.range(0, count, 64):
            _sub(t, 0, j, 1, 64).store(z)


@tla.jit
def _fast_w2nz_vec(ub_acc, ub_z, f8, e8, l1a_v, a_ptr, out_base, yq, ysc,
                   x_rdy, x_free, vx_flags, zv_early, fix_flags, dma_flags,
                   local_y, ready_y, sub, core, ncol, is_first,
                   m: tla.Constexpr[int], k2: tla.Constexpr[int],
                   width: tla.Constexpr[int], dim: tla.Constexpr[int]):
    """W2-NZ Dual-Die Split-K vector path: 3-slot vec_x + 1D out zero + 4xP2=128 quantize."""
    half = m // 2
    p1 = 128
    p2 = 128
    panels1 = K1 // p1
    lp0 = core * 4
    vid = core * 2 + sub
    r_cnt = (m * dim) // 64
    ux0 = _row(ub_acc, half, p1, p1)
    ux1 = _row(ub_acc + half * p1, half, p1, p1)
    a_tiles_v = [_tile(l1a_v + s * m * p1, m, p1, tla.arch.zN)
                 for s in tla.range_constexpr(3)]
    vr0, vr1, vf0, vf1 = vx_flags
    tla.set_flag(vf0)
    tla.set_flag(vf1)
    row_off = sub * half
    for base_v in tla.range(0, panels1, 3):
        for sv in tla.range_constexpr(3):
            pv = base_v + sv
            if pv < panels1:
                if pv >= 3:
                    tla.cross_core_wait_flag(x_free[sv], tla.pipes.MTE3)
                if pv % 2 == 0:
                    tla.wait_flag(vf0)
                    tla.copy(ux0, _row(a_ptr + row_off * width + pv * p1, half, p1, width))
                    tla.set_flag(vr0)
                    if is_first:
                        if base_v == 0:
                            if tla.const_expr(sv == 0):
                                _zero_ub_f32(ub_z, r_cnt)
                                tla.set_flag(zv_early)
                    tla.wait_flag(vr0)
                    tla.copy(_sub(a_tiles_v[sv], row_off, 0, half, p1), ux0)
                    tla.set_flag(vf0)
                else:
                    tla.wait_flag(vf1)
                    tla.copy(ux1, _row(a_ptr + row_off * width + pv * p1, half, p1, width))
                    tla.set_flag(vr1)
                    tla.wait_flag(vr1)
                    tla.copy(_sub(a_tiles_v[sv], row_off, 0, half, p1), ux1)
                    tla.set_flag(vf1)
                tla.cross_core_set_flag(x_rdy[sv], tla.pipes.MTE3)
    tla.wait_flag(vf0)
    tla.wait_flag(vf1)
    if is_first:
        tla.wait_flag(zv_early)
    tla.copy(_row(out_base + vid * r_cnt, 1, r_cnt, r_cnt),
             _row(ub_z, 1, r_cnt, r_cnt))

    # 16-row fractal-aligned quantize & 4x128 panel writeback (3 chunks for m=96)
    fchunks = half // 16
    cr_v = 16
    cc_v = cr_v * 512
    for ci_v in tla.range_constexpr(fchunks):
        tla.cross_core_wait_flag(fix_flags[ci_v], tla.pipes.VECTOR)
        _quantize_activations(ub_acc + ci_v * cc_v, f8 + ci_v * cc_v,
                              e8 + ci_v * (cc_v // MX), cc_v, True)
        tla.set_flag(dma_flags[ci_v])
        tla.wait_flag(dma_flags[ci_v])
        r_cur = row_off + ci_v * cr_v
        for p_c in tla.range_constexpr(4):
            pbase = yq.ptr + (lp0 + p_c) * (m * p2) + r_cur * p2
            tla.copy(_row(pbase, cr_v, p2, p2),
                     _row(f8 + ci_v * cc_v + p_c * p2, cr_v, p2, 512))
        _store_scales(ysc.ptr, e8 + ci_v * (cc_v // MX), r_cur, ncol // MX,
                      cr_v, 512 // MX, k2 // MX)
    tla.pipe_barrier(tla.pipes.MTE3)
    tla.cross_core_set_flag(local_y, tla.pipes.MTE3)
    _publish(ready_y, True)


@tla.jit
def _fast_w2nz_cube(l1, a0, b0, acc, ub_acc, w1, w2, s2, yq, ysc, out_base,
                    av1, rd1, av0, rd0, comp, acc_free, fix_flags,
                    x_rdy, x_free, local_y, ready_y, core, ncol,
                    m: tla.Constexpr[int], n2: tla.Constexpr[int],
                    k2: tla.Constexpr[int], dim: tla.Constexpr[int]):
    """W2-NZ Dual-Die Split-K cube path: 3-slot vec_x + col2 W1 + 5-slot die-local Split-K Stage 2 + AtomicMode.ADD."""
    p1 = 128
    n1_t = 512
    panels1 = K1 // p1
    p2 = 128
    n2_sk = n2 * 2          # 448 for dim=7168
    k_half = k2 // 2        # 8192 for k2=16384
    panels_h = k_half // p2 # 64
    slots2 = 5
    loc_n = 4
    die = core // 16
    col_id = (core + die * 8) % 16
    c2 = col_id * n2_sk
    k_panel_base = die * panels_h
    lp0 = core * loc_n
    lp_rel = lp0 - k_panel_base

    a0b = tla.recast_ptr(a0, dtype=BF16)
    b0b = tla.recast_ptr(b0, dtype=BF16)
    l1a = tla.recast_ptr(l1, dtype=BF16)
    l1b = tla.recast_ptr(l1 + 96 * 1024, dtype=BF16)
    b_ptr = tla.recast_ptr(w1.ptr, dtype=BF16) + ncol * K1

    a_tiles = [_tile(l1a + s * m * p1, m, p1, tla.arch.zN) for s in tla.range_constexpr(3)]
    b_tiles = [_tile(l1b + s * p1 * n1_t, p1, n1_t, tla.arch.nZ) for s in tla.range_constexpr(3)]
    b_tiles_zn = [_tile(l1b + s * p1 * n1_t, n1_t, p1, tla.arch.zN) for s in tla.range_constexpr(3)]

    res1 = tla.make_tensor(acc, tla.make_layout_with_tag((m, n1_t), F32, tla.arch.L0Clayout))
    for i in tla.range_constexpr(2):
        tla.set_flag(av0[i])
    for s in tla.range_constexpr(3):
        tla.set_flag(av1[s])
        tla.wait_flag(av1[s])
        for sr0 in tla.range_constexpr(4):
            tla.copy(_sub(b_tiles_zn[s], sr0 * 128, 0, 128, p1),
                     _row(b_ptr + sr0 * 128 * K1 + s * p1, 128, p1, K1),
                     cache_policy=tla.params.CachePolicy.DISABLE)
        tla.set_flag(rd1[s])

    tla.wait_flag(acc_free)
    for base in tla.range(0, 30, 3):
        for s in tla.range_constexpr(3):
            pid = base + s
            tla.wait_flag(rd1[s])
            tla.cross_core_wait_flag(x_rdy[s], tla.pipes.MTE1)
            for i in tla.range_constexpr(4):
                lane = i % 2
                lhs = _tile(a0b + lane * m * 32, m, 32, tla.arch.zN)
                rhs = _tile(b0b + lane * 32 * n1_t, 32, n1_t, tla.arch.nZ)
                tla.wait_flag(av0[lane])
                tla.copy(lhs, _sub(a_tiles[s], 0, i * 32, m, 32))
                tla.copy(rhs, _sub(b_tiles[s], i * 32, 0, 32, n1_t))
                if i == 3:
                    tla.set_flag(av1[s])
                    if pid + 3 < panels1:
                        tla.cross_core_set_flag(x_free[s], tla.pipes.MTE1)
                        tla.wait_flag(av1[s])
                        for sr1 in tla.range_constexpr(4):
                            tla.copy(_sub(b_tiles_zn[s], sr1 * 128, 0, 128, p1),
                                     _row(b_ptr + sr1 * 128 * K1 + (pid + 3) * p1, 128, p1, K1),
                                     cache_policy=tla.params.CachePolicy.DISABLE)
                        tla.set_flag(rd1[s])
                tla.set_flag(rd0[lane])
                tla.wait_flag(rd0[lane])
                init = base == 0 if (i == 0 and s == 0) else False
                tla.mmad(res1, lhs, rhs, init_c=init, unit_flag=0)
                tla.set_flag(av0[lane])
    for s_p in tla.range_constexpr(2):
        tla.wait_flag(rd1[s_p])
        tla.cross_core_wait_flag(x_rdy[s_p], tla.pipes.MTE1)
        for i_p in tla.range_constexpr(4):
            lane_p = i_p % 2
            lhs_p = _tile(a0b + lane_p * m * 32, m, 32, tla.arch.zN)
            rhs_p = _tile(b0b + lane_p * 32 * n1_t, 32, n1_t, tla.arch.nZ)
            tla.wait_flag(av0[lane_p])
            tla.copy(lhs_p, _sub(a_tiles[s_p], 0, i_p * 32, m, 32))
            tla.copy(rhs_p, _sub(b_tiles[s_p], i_p * 32, 0, 32, n1_t))
            if i_p == 3:
                tla.set_flag(av1[s_p])
            tla.set_flag(rd0[lane_p])
            tla.wait_flag(rd0[lane_p])
            tla.mmad(res1, lhs_p, rhs_p, init_c=False, unit_flag=0)
            tla.set_flag(av0[lane_p])
    for s in tla.range_constexpr(3):
        tla.wait_flag(av1[s])
    for i in tla.range_constexpr(2):
        tla.wait_flag(av0[i])
    tla.set_flag(comp)
    tla.wait_flag(comp)

    # Stage 2 Dual-Die Split-K: 5 slots (60KB a2 + 280KB b2 + 112KB whole_scale + 24KB sa2 = 476KB <= 512KB)
    a2_0 = tla.recast_ptr(a0, dtype=FP8)
    b2_0_l0 = tla.recast_ptr(b0, dtype=FP8)
    l1a2 = tla.recast_ptr(l1, dtype=FP8)
    a2_tiles = [_tile(l1a2 + s * m * p2, m, p2, tla.arch.zN) for s in tla.range_constexpr(slots2)]
    b2_off = slots2 * m * p2
    b2_tiles = [_tile(tla.recast_ptr(l1 + b2_off + s * p2 * n2_sk, dtype=FP8), p2, n2_sk, tla.arch.nZ)
                for s in tla.range_constexpr(slots2)]
    ws_off = b2_off + slots2 * p2 * n2_sk
    whole_scale = tla.make_tensor(tla.recast_ptr(l1 + ws_off, dtype=E8),
                                  tla.make_layout_with_tag((k_half // MX, n2_sk), E8, tla.arch.nNMxScale))
    sa2_tile = tla.make_tensor(tla.recast_ptr(l1 + ws_off + (k_half // MX) * n2_sk, dtype=E8),
                               tla.make_layout_with_tag((m, k_half // MX), E8, tla.arch.zZMxScale))
    res2 = tla.make_tensor(acc, tla.make_layout_with_tag((m, n2_sk), F32, tla.arch.L0Clayout))
    s2_ptr = tla.recast_ptr(s2.ptr, dtype=E8) + c2 * (k2 // MX) + die * (k_half // MX)
    w2_ptr = tla.recast_ptr(w2.ptr, dtype=FP8)
    yq_ptr = tla.recast_ptr(yq.ptr, dtype=FP8)
    ysc_ptr = tla.recast_ptr(ysc.ptr, dtype=E8) + die * (k_half // MX)

    # Preload whole_scale + 5 W2 panels right BEFORE fixpipe!
    tla.copy(whole_scale, _b_scales(s2_ptr, k_half // MX, n2_sk, k2 // MX),
             cache_policy=tla.params.CachePolicy.DISABLE)
    for k_i in tla.range_constexpr(loc_n):
        _copy_nz_panel(b2_tiles[k_i], w2_ptr, lp0 + k_i, c2, p2, n2_sk, dim, True)
    r_extra = loc_n if lp_rel == 0 else 0
    _copy_nz_panel(b2_tiles[4], w2_ptr, k_panel_base + r_extra, c2, p2, n2_sk, dim, True)

    half = m // 2
    fchunks = half // 16
    for ci in tla.range_constexpr(fchunks):
        off = ci * 16
        cdst = _row(ub_acc + off * n1_t, 16, n1_t, n1_t)
        tla.copy(cdst, _sub(res1, off, 0, 16, n1_t),
                 tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0))
        tla.copy(cdst, _sub(res1, half + off, 0, 16, n1_t),
                 tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1))
        tla.cross_core_set_flag(fix_flags[ci], tla.pipes.FIX)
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
                _copy_nz_panel(b2_tiles[ls], w2_ptr, k_panel_base + r_nxt, c2, p2, n2_sk, dim, True)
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
                    _copy_nz_panel(b2_tiles[sl_m], w2_ptr, k_panel_base + r_nxt, c2, p2, n2_sk, dim, True)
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
    tla.copy(_row(out_base + c2, m, n2_sk, dim), res2,
             tla.params.CopyL0C2DstParams(unit_flag=3, atomic_mode=tla.params.AtomicMode.ADD))
    tla.set_flag(acc_free)


@tla.jit
def _fast_p128_vec(ub_acc, f8, e8, l1a_v, a_ptr, yq, ysc,
                   x_rdy, x_free, vx_flags, fix_flags, dma_flags,
                   ub_free, written, local_y, ready_y, sub, ncol, row_count,
                   m: tla.Constexpr[int], k2: tla.Constexpr[int],
                   width: tla.Constexpr[int]):
    """Fast single-unit (m<=128) vector path: 3-slot vec_x + P2=128 quantize + local_y."""
    half = m // 2
    p1 = 128
    panels1 = K1 // p1
    ux0 = _row(ub_acc, half, p1, p1)
    ux1 = _row(ub_acc + half * p1, half, p1, p1)
    a_tiles_v = [_tile(l1a_v + s * m * p1, m, p1, tla.arch.zN)
                 for s in tla.range_constexpr(3)]
    vr0, vr1, vf0, vf1 = vx_flags
    tla.set_flag(vf0)
    tla.set_flag(vf1)
    row_off = sub * half
    for base_v in tla.range(0, panels1, 3):
        for sv in tla.range_constexpr(3):
            pv = base_v + sv
            if pv < panels1:
                if pv >= 3:
                    tla.cross_core_wait_flag(x_free[sv], tla.pipes.MTE3)
                if pv % 2 == 0:
                    tla.wait_flag(vf0)
                    tla.copy(ux0, _row(a_ptr + row_off * width + pv * p1, half, p1, width))
                    tla.set_flag(vr0)
                    tla.wait_flag(vr0)
                    tla.copy(_sub(a_tiles_v[sv], row_off, 0, half, p1), ux0)
                    tla.set_flag(vf0)
                else:
                    tla.wait_flag(vf1)
                    tla.copy(ux1, _row(a_ptr + row_off * width + pv * p1, half, p1, width))
                    tla.set_flag(vr1)
                    tla.wait_flag(vr1)
                    tla.copy(_sub(a_tiles_v[sv], row_off, 0, half, p1), ux1)
                    tla.set_flag(vf1)
                tla.cross_core_set_flag(x_rdy[sv], tla.pipes.MTE3)
    tla.wait_flag(vf0)
    tla.wait_flag(vf1)
    tla.pipe_barrier(tla.pipes.MTE3)

    tla.wait_flag(written)
    fchunks = 2 if m <= 64 else 4
    _write_y(ub_acc, f8, e8, yq, ysc, ub_free, dma_flags[0], written,
             row_off, ncol, half, 512, k2, True, True, 0, 128, row_off, row_count,
             chunk_flags=fix_flags[:fchunks], dma_flags=dma_flags, zn_panels=False)
    tla.wait_flag(written)
    tla.set_flag(written)
    tla.cross_core_set_flag(local_y, tla.pipes.MTE3)
    _publish(ready_y, True)


@tla.jit
def _copy_w2_p128(dst, w2_ptr, seq, c2, n2: tla.Constexpr[int],
                  k2: tla.Constexpr[int], dim: tla.Constexpr[int],
                  w2_nz: tla.Constexpr[bool]):
    if tla.const_expr(w2_nz):
        _copy_nz_panel(dst, w2_ptr, seq, c2, 128, n2, dim, True)
    else:
        tla.copy(dst, _col(w2_ptr + c2 * k2 + seq * 128, 128, n2, k2),
                 cache_policy=tla.params.CachePolicy.DISABLE)


@tla.jit
def _fast_p128_cube(l1, a0, b0, acc, ub_acc, w1, w2, s2, yq, ysc, out,
                    av1, rd1, av0, rd0, comp, acc_free, fix_flags,
                    x_rdy, x_free, local_y, ready_y, core, ncol, c2,
                    m: tla.Constexpr[int], n2: tla.Constexpr[int],
                    k2: tla.Constexpr[int], dim: tla.Constexpr[int],
                    w1_nz: tla.Constexpr[bool], grouped_nz: tla.Constexpr[bool],
                    w2_nz: tla.Constexpr[bool], w1_splits: tla.Constexpr[int]):
    """Fast single-unit (m<=128) cube path: 3-slot vec_x Stage 1 + P2=128 Local-First Stage 2."""
    p1 = 128
    n1_t = 512
    panels1 = K1 // p1
    p2 = 128
    panels2 = k2 // p2
    slots2 = 8 if m <= 96 else 4
    lp0 = core * 4
    die_off = (core // 16) * 64
    lp_rel = lp0 - die_off

    a0b = tla.recast_ptr(a0, dtype=BF16)
    b0b = tla.recast_ptr(b0, dtype=BF16)
    l1a = tla.recast_ptr(l1, dtype=BF16)
    l1b = tla.recast_ptr(l1 + 96 * 1024, dtype=BF16)
    w1_raw = tla.recast_ptr(w1.ptr, dtype=BF16)
    b_ptr = w1_raw + ncol * K1

    a_tiles = [_tile(l1a + s * m * p1, m, p1, tla.arch.zN) for s in tla.range_constexpr(3)]
    b_tiles = [_tile(l1b + s * p1 * n1_t, p1, n1_t, tla.arch.nZ) for s in tla.range_constexpr(3)]
    b_tiles_zn = [_tile(l1b + s * p1 * n1_t, n1_t, p1, tla.arch.zN) for s in tla.range_constexpr(3)]
    n_part = n1_t // w1_splits

    res1 = tla.make_tensor(acc, tla.make_layout_with_tag((m, n1_t), F32, tla.arch.L0Clayout))
    for i in tla.range_constexpr(2):
        tla.set_flag(av0[i])
    for s in tla.range_constexpr(3):
        tla.set_flag(av1[s])
        tla.wait_flag(av1[s])
        if tla.const_expr(w1_nz):
            _copy_nz_panel_bf16(b_tiles[s], w1_raw, s, ncol, p1, n1_t, k2, True, grouped_nz)
        else:
            for sc0 in tla.range_constexpr(w1_splits):
                tla.copy(_sub(b_tiles_zn[s], sc0 * n_part, 0, n_part, p1),
                         _row(b_ptr + sc0 * n_part * K1 + s * p1, n_part, p1, K1),
                         cache_policy=tla.params.CachePolicy.DISABLE)
        tla.set_flag(rd1[s])

    for base in tla.range(0, panels1, 3):
        for s in tla.range_constexpr(3):
            pid = base + s
            if pid < panels1:
                tla.wait_flag(rd1[s])
                tla.cross_core_wait_flag(x_rdy[s], tla.pipes.MTE1)
                for i in tla.range_constexpr(4):
                    lane = i % 2
                    lhs = _tile(a0b + lane * m * 32, m, 32, tla.arch.zN)
                    rhs = _tile(b0b + lane * 32 * n1_t, 32, n1_t, tla.arch.nZ)
                    tla.wait_flag(av0[lane])
                    tla.copy(lhs, _sub(a_tiles[s], 0, i * 32, m, 32))
                    tla.copy(rhs, _sub(b_tiles[s], i * 32, 0, 32, n1_t))
                    if i == 3:
                        tla.set_flag(av1[s])
                        if pid + 3 < panels1:
                            tla.cross_core_set_flag(x_free[s], tla.pipes.MTE1)
                            tla.wait_flag(av1[s])
                            if tla.const_expr(w1_nz):
                                _copy_nz_panel_bf16(b_tiles[s], w1_raw, pid + 3, ncol, p1, n1_t, k2, True, grouped_nz)
                            else:
                                for sc1 in tla.range_constexpr(w1_splits):
                                    tla.copy(_sub(b_tiles_zn[s], sc1 * n_part, 0, n_part, p1),
                                             _row(b_ptr + sc1 * n_part * K1 + (pid + 3) * p1, n_part, p1, K1),
                                             cache_policy=tla.params.CachePolicy.DISABLE)
                            tla.set_flag(rd1[s])
                    tla.set_flag(rd0[lane])
                    tla.wait_flag(rd0[lane])
                    init = base == 0 if (i == 0 and s == 0) else False
                    if init:
                        tla.wait_flag(acc_free)
                    tla.mmad(res1, lhs, rhs, init_c=init, unit_flag=0)
                    tla.set_flag(av0[lane])
    for s in tla.range_constexpr(3):
        tla.wait_flag(av1[s])
    for i in tla.range_constexpr(2):
        tla.wait_flag(av0[i])

    tla.set_flag(comp)
    tla.wait_flag(comp)
    half = m // 2
    fchunks = 2 if m <= 64 else 4
    cr = half // fchunks
    for ci in tla.range_constexpr(fchunks):
        off = ci * cr
        cdst = _row(ub_acc + off * n1_t, cr, n1_t, n1_t)
        tla.copy(cdst, _sub(res1, off, 0, cr, n1_t),
                 tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0))
        tla.copy(cdst, _sub(res1, half + off, 0, cr, n1_t),
                 tla.params.CopyL0C2DstParams(l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1))
        tla.cross_core_set_flag(fix_flags[ci], tla.pipes.FIX)
    tla.set_flag(acc_free)

    # Stage 2 (P2 = 128, slots2 = 8 for m<=96 or 4 for m==128, Local-First 4 panels)
    a2_0 = tla.recast_ptr(a0, dtype=FP8)
    b2_0_l0 = tla.recast_ptr(b0, dtype=FP8)
    l1a2 = tla.recast_ptr(l1, dtype=FP8)
    a2_tiles = [_tile(l1a2 + s * m * p2, m, p2, tla.arch.zN) for s in tla.range_constexpr(slots2)]
    b2_off = slots2 * m * p2
    b2_tiles = [_tile(tla.recast_ptr(l1 + b2_off + s * p2 * n2, dtype=FP8), p2, n2, tla.arch.nZ)
                for s in tla.range_constexpr(slots2)]
    sa_off = b2_off + slots2 * p2 * n2
    sa2_tile = tla.make_tensor(tla.recast_ptr(l1 + sa_off, dtype=E8),
                               tla.make_layout_with_tag((m, k2 // MX), E8, tla.arch.zZMxScale))
    whole_scale = tla.make_tensor(tla.recast_ptr(l1 + sa_off + m * (k2 // MX), dtype=E8),
                                  tla.make_layout_with_tag((k2 // MX, n2), E8, tla.arch.nNMxScale))
    res2 = tla.make_tensor(acc, tla.make_layout_with_tag((m, n2), F32, tla.arch.L0Clayout))
    s2_ptr = tla.recast_ptr(s2.ptr, dtype=E8) + c2 * (k2 // MX)
    w2_ptr = tla.recast_ptr(w2.ptr, dtype=FP8)
    yq_ptr = tla.recast_ptr(yq.ptr, dtype=FP8)
    ysc_ptr = tla.recast_ptr(ysc.ptr, dtype=E8)
    sk = p2 // MX
    for i in tla.range_constexpr(2):
        tla.set_flag(av0[i])

    tla.copy(whole_scale, _b_scales(s2_ptr, k2 // MX, n2, k2 // MX),
             cache_policy=tla.params.CachePolicy.DISABLE)
    for k4 in tla.range_constexpr(4):
        _copy_w2_p128(b2_tiles[k4], w2_ptr, lp0 + k4, c2, n2, k2, dim, w2_nz)
    if tla.const_expr(slots2 == 8):
        for k4 in tla.range_constexpr(4):
            p_f = ((k4 + (4 if lp_rel == 0 else 0)) + die_off) % panels2
            _copy_w2_p128(b2_tiles[4 + k4], w2_ptr, p_f, c2, n2, k2, dim, w2_nz)

    tla.cross_core_wait_flag(local_y, tla.pipes.MTE2)
    tla.copy(_sub(sa2_tile, 0, core * 16, m, 16),
             _a_scales(ysc_ptr + core * 16, m, 16, k2 // MX))
    for k4 in tla.range_constexpr(4):
        tla.copy(a2_tiles[k4], _row(yq_ptr + (lp0 + k4) * (m * p2), m, p2, p2),
                 cache_policy=tla.params.CachePolicy.NORMAL)
        tla.set_flag(rd1[k4])

    for ls in tla.range_constexpr(4):
        lpid = lp0 + ls
        lane_l = ls % 2
        tla.wait_flag(rd1[ls])
        lhs_l = _tile(a2_0 + lane_l * m * 128, m, 128, tla.arch.zN)
        rhs_l = _tile(b2_0_l0 + lane_l * 128 * n2, 128, n2, tla.arch.nZ)
        tla.wait_flag(av0[lane_l])
        tla.copy(lhs_l, a2_tiles[ls], scale=_sub(sa2_tile, 0, lpid * sk, m, sk))
        tla.copy(rhs_l, b2_tiles[ls], scale=_sub(whole_scale, lpid * sk, 0, sk, n2))
        tla.set_flag(av1[ls])
        tla.wait_flag(av1[ls])
        if tla.const_expr(slots2 == 8):
            p_r = (((4 + ls) + (4 if (4 + ls) >= lp_rel else 0)) + die_off) % panels2
        else:
            p_r = ((ls + (4 if ls >= lp_rel else 0)) + die_off) % panels2
        _copy_w2_p128(b2_tiles[ls], w2_ptr, p_r, c2, n2, k2, dim, w2_nz)
        tla.set_flag(rd0[lane_l])
        tla.wait_flag(rd0[lane_l])
        if tla.const_expr(ls == 0):
            tla.wait_flag(acc_free)
            tla.mmad_mx(res2, lhs_l, rhs_l, init_c=True, unit_flag=2)
        else:
            tla.mmad_mx(res2, lhs_l, rhs_l, init_c=False, unit_flag=2)
        tla.set_flag(av0[lane_l])

    tla.cross_core_wait_flag(ready_y, tla.pipes.MTE2)
    tla.copy(sa2_tile, _a_scales(ysc_ptr, m, k2 // MX, k2 // MX))
    rem_panels = panels2 - 4
    slot_shift = 4 if slots2 == 8 else 0
    for s_init in tla.range_constexpr(slots2):
        slot_i = (s_init + slot_shift) % slots2
        p_act = ((s_init + (4 if s_init >= lp_rel else 0)) + die_off) % panels2
        tla.copy(a2_tiles[slot_i], _row(yq_ptr + p_act * (m * p2), m, p2, p2),
                 cache_policy=tla.params.CachePolicy.NORMAL)
        tla.set_flag(rd1[slot_i])

    main_end = (rem_panels // slots2) * slots2
    tail_rem = rem_panels - main_end
    for base2 in tla.range(0, main_end, slots2):
        for s2i in tla.range_constexpr(slots2):
            slot_m = (s2i + slot_shift) % slots2
            idx2 = base2 + s2i
            pid2 = ((idx2 + (4 if idx2 >= lp_rel else 0)) + die_off) % panels2
            lane2 = s2i % 2
            tla.wait_flag(rd1[slot_m])
            lhs2 = _tile(a2_0 + lane2 * m * 128, m, 128, tla.arch.zN)
            rhs2 = _tile(b2_0_l0 + lane2 * 128 * n2, 128, n2, tla.arch.nZ)
            tla.wait_flag(av0[lane2])
            tla.copy(lhs2, a2_tiles[slot_m], scale=_sub(sa2_tile, 0, pid2 * sk, m, sk))
            tla.copy(rhs2, b2_tiles[slot_m], scale=_sub(whole_scale, pid2 * sk, 0, sk, n2))
            tla.set_flag(av1[slot_m])
            nxt_idx = idx2 + slots2
            if nxt_idx < rem_panels:
                p_nxt = ((nxt_idx + (4 if nxt_idx >= lp_rel else 0)) + die_off) % panels2
                tla.wait_flag(av1[slot_m])
                _copy_w2_p128(b2_tiles[slot_m], w2_ptr, p_nxt, c2, n2, k2, dim, w2_nz)
                tla.copy(a2_tiles[slot_m], _row(yq_ptr + p_nxt * (m * p2), m, p2, p2),
                         cache_policy=tla.params.CachePolicy.NORMAL)
                tla.set_flag(rd1[slot_m])
            tla.set_flag(rd0[lane2])
            tla.wait_flag(rd0[lane2])
            if tla.const_expr(tail_rem == 0):
                unit_m = 3 if (s2i == slots2 - 1 and base2 == main_end - slots2) else 2
            else:
                unit_m = 2
            tla.mmad_mx(res2, lhs2, rhs2, init_c=False, unit_flag=unit_m)
            tla.set_flag(av0[lane2])
    if tla.const_expr(tail_rem > 0):
        for s2t in tla.range_constexpr(tail_rem):
            slot_t = (s2t + slot_shift) % slots2
            idx_t = main_end + s2t
            pid_t = ((idx_t + (4 if idx_t >= lp_rel else 0)) + die_off) % panels2
            lane_t = s2t % 2
            tla.wait_flag(rd1[slot_t])
            lhs_t = _tile(a2_0 + lane_t * m * 128, m, 128, tla.arch.zN)
            rhs_t = _tile(b2_0_l0 + lane_t * 128 * n2, 128, n2, tla.arch.nZ)
            tla.wait_flag(av0[lane_t])
            tla.copy(lhs_t, a2_tiles[slot_t], scale=_sub(sa2_tile, 0, pid_t * sk, m, sk))
            tla.copy(rhs_t, b2_tiles[slot_t], scale=_sub(whole_scale, pid_t * sk, 0, sk, n2))
            tla.set_flag(av1[slot_t])
            tla.set_flag(rd0[lane_t])
            tla.wait_flag(rd0[lane_t])
            unit_t = 3 if s2t == tail_rem - 1 else 2
            tla.mmad_mx(res2, lhs_t, rhs_t, init_c=False, unit_flag=unit_t)
            tla.set_flag(av0[lane_t])
    for s in tla.range_constexpr(slots2):
        tla.wait_flag(av1[s])
    for i in tla.range_constexpr(2):
        tla.wait_flag(av0[i])
    tla.copy(_sub(out, 0, c2, m, n2), res2, tla.params.CopyL0C2DstParams(unit_flag=3))
    tla.set_flag(acc_free)


@tla.jit
def _load_panel_bf16(a, b, lwa, lwb, available, loaded, ready_flags, first, seq,
                     m: tla.Constexpr[int], n: tla.Constexpr[int], k: tla.Constexpr[int],
                     pitch: tla.Constexpr[int], panel: tla.Constexpr[int],
                     keep_a: tla.Constexpr[bool], prefix_k: tla.Constexpr[int],
                     input_bands: tla.Constexpr[tuple] = (),
                     weight_ready: tla.Constexpr[bool] = False,
                     bypass_weights: tla.Constexpr[bool] = False,
                     wait_for_rows: tla.Constexpr[bool] = False,
                     bypass_input: tla.Constexpr[bool] = False,
                     packed: tla.Constexpr[bool] = False,
                     w1_nz: tla.Constexpr[bool] = False, w_col=0,
                     w_cols: tla.Constexpr[int] = 0,
                     grouped_nz: tla.Constexpr[bool] = False,
                     copy_splits: tla.Constexpr[int] = 1,
                     row_zn: tla.Constexpr[bool] = False,
                     skip_a: tla.Constexpr[bool] = False):
    tla.wait_flag(available)
    if tla.const_expr(not weight_ready):
        if tla.const_expr(w1_nz):
            _copy_nz_panel_bf16(lwb, b, seq, w_col, panel, n, w_cols,
                                bypass_weights, grouped_nz)
        elif tla.const_expr(packed):
            panel_tile = tla.make_tensor(
                b + seq * panel * n,
                tla.make_layout_with_tag((panel, n), BF16, tla.arch.nZ))
            tla.copy(lwb, panel_tile,
                     cache_policy=tla.params.CachePolicy.DISABLE if bypass_weights else None)
        else:
            _copy_bf16_panel(lwb, b, seq, n, k, panel, copy_splits, bypass_weights, row_zn=row_zn)
    gates = (2 if prefix_k else 1) if wait_for_rows else (len(ready_flags) or 1)
    first_part = prefix_k if prefix_k > 0 else k // gates
    if first:
        for gate in tla.range_constexpr(len(ready_flags)):
            if tla.const_expr(wait_for_rows):
                gate_k = (gate % gates) * first_part
            else:
                gate_k = HEAD_DIM * sum(input_bands[:gate]) if input_bands else gate * first_part
            if seq == gate_k // panel:
                tla.cross_core_wait_flag(ready_flags[gate], tla.pipes.MTE2)
    if tla.const_expr(keep_a):
        if tla.const_expr(input_bands):
            for band in tla.range_constexpr(len(input_bands)):
                start = HEAD_DIM * sum(input_bands[:band])
                size = HEAD_DIM * input_bands[band]
                if seq == start // panel:
                    tla.copy(_sub(lwa, 0, start, m, size), _row(a + start, m, size, pitch),
                             cache_policy=tla.params.CachePolicy.DISABLE if bypass_input else None)
        elif tla.const_expr(gates == 1):
            if seq == 0:
                tla.copy(lwa, _row(a, m, k, pitch),
                         cache_policy=tla.params.CachePolicy.DISABLE if bypass_input else None)
        else:
            region_k = k // gates
            if seq % (region_k // panel) == 0:
                tla.copy(_sub(lwa, 0, seq * panel, m, region_k),
                         _row(a + seq * panel, m, region_k, pitch),
                         cache_policy=tla.params.CachePolicy.DISABLE if bypass_input else None)
    elif tla.const_expr(not skip_a):
        tla.copy(lwa, _row(a + seq * panel, m, panel, pitch),
                 cache_policy=tla.params.CachePolicy.DISABLE
                 if bypass_input else tla.params.CachePolicy.NORMAL)
    tla.set_flag(loaded)


@tla.jit
def _copy_nz_panel(dst, b, seq, col, panel: tla.Constexpr[int],
                   n: tla.Constexpr[int], total_cols: tla.Constexpr[int],
                   bypass: tla.Constexpr[bool]):
    """Copy a (panel, n) panel from a FRACTAL_NZ [total_cols, K] weight."""
    kblock_bytes = (total_cols // 16) * 512
    base = b + (seq * (panel // 32)) * kblock_bytes + (col // 16) * 512
    src = tla.make_tensor(
        base,
        tla.make_layout(
            tla.make_shape((32, panel // 32), (16, n // 16)),
            tla.make_stride((1, kblock_bytes), (32, 512)),
            layoutTag=tla.arch.nZ))
    if tla.const_expr(bypass):
        tla.copy(dst, src, cache_policy=tla.params.CachePolicy.DISABLE)
    else:
        tla.copy(dst, src, cache_policy=tla.params.CachePolicy.NORMAL)


@tla.jit
def _load_panel(a, sa, b, sb, lwa, lwas, lwb, lwbs, available, loaded,
                ready_flags, first, seq,
                m: tla.Constexpr[int], n: tla.Constexpr[int], k: tla.Constexpr[int],
                pitch: tla.Constexpr[int], panel: tla.Constexpr[int],
                keep_a: tla.Constexpr[bool], resident_scales: tla.Constexpr[bool],
                resident_a: tla.Constexpr[bool], prefix_k: tla.Constexpr[int],
                input_bands: tla.Constexpr[tuple] = (),
                weight_ready: tla.Constexpr[bool] = False,
                bypass_weights: tla.Constexpr[bool] = False, local_input: tla.Constexpr[bool] = False,
                wait_for_rows: tla.Constexpr[bool] = False,
                packed_a: tla.Constexpr[bool] = False, acc_free=None,
                packed: tla.Constexpr[bool] = False,
                cache_tail: tla.Constexpr[int] = 0,
                panel_a: tla.Constexpr[bool] = False, a_panel_rows=0,
                y_zn: tla.Constexpr[bool] = False,
                a_scales: tla.Constexpr[bool] = True,
                cache_head: tla.Constexpr[int] = 0,
                skip_av: tla.Constexpr[bool] = False,
                wave_mode: tla.Constexpr[bool] = False, wave_pair=False, wave_flags=(),
                pair_rows=False, wave_glob=(), row_base=0, addr_seq=0,
                w2_nz: tla.Constexpr[bool] = False, w_col=0,
                w_cols: tla.Constexpr[int] = 0,
                reload_only: tla.Constexpr[bool] = False):
    sk = panel // MX
    useq = seq
    b_panel = seq
    if tla.const_expr(wave_mode):
        useq = addr_seq
        b_panel = _phys_panel(seq, True, pair_rows)
    if tla.const_expr(not skip_av):
        tla.wait_flag(available)
    if tla.const_expr(not weight_ready):
        if tla.const_expr(w2_nz):
            if tla.const_expr(bypass_weights and cache_head > 0):
                if seq < cache_head:
                    _copy_nz_panel(lwb, b, b_panel, w_col, panel, n, w_cols, False)
                else:
                    _copy_nz_panel(lwb, b, b_panel, w_col, panel, n, w_cols, True)
            elif tla.const_expr(bypass_weights and cache_tail > 0):
                if seq >= k // panel - cache_tail:
                    _copy_nz_panel(lwb, b, b_panel, w_col, panel, n, w_cols, False)
                else:
                    _copy_nz_panel(lwb, b, b_panel, w_col, panel, n, w_cols, True)
            else:
                _copy_nz_panel(lwb, b, b_panel, w_col, panel, n, w_cols, bypass_weights)
        elif tla.const_expr(bypass_weights and cache_head > 0):
            if seq < cache_head:
                if tla.const_expr(packed):
                    panel_tile = tla.make_tensor(
                        b + useq * panel * n,
                        tla.make_layout_with_tag((panel, n), FP8, tla.arch.nZ))
                    tla.copy(lwb, panel_tile)
                else:
                    tla.copy(lwb, _col(b + b_panel * panel, panel, n, k))
            else:
                if tla.const_expr(packed):
                    panel_tile = tla.make_tensor(
                        b + useq * panel * n,
                        tla.make_layout_with_tag((panel, n), FP8, tla.arch.nZ))
                    tla.copy(lwb, panel_tile,
                             cache_policy=tla.params.CachePolicy.DISABLE)
                else:
                    tla.copy(lwb, _col(b + b_panel * panel, panel, n, k),
                             cache_policy=tla.params.CachePolicy.DISABLE)
        elif tla.const_expr(bypass_weights and cache_tail > 0):
            if seq >= k // panel - cache_tail:
                if tla.const_expr(packed):
                    panel_tile = tla.make_tensor(
                        b + useq * panel * n,
                        tla.make_layout_with_tag((panel, n), FP8, tla.arch.nZ))
                    tla.copy(lwb, panel_tile)
                else:
                    tla.copy(lwb, _col(b + b_panel * panel, panel, n, k))
            else:
                if tla.const_expr(packed):
                    panel_tile = tla.make_tensor(
                        b + useq * panel * n,
                        tla.make_layout_with_tag((panel, n), FP8, tla.arch.nZ))
                    tla.copy(lwb, panel_tile,
                             cache_policy=tla.params.CachePolicy.DISABLE)
                else:
                    tla.copy(lwb, _col(b + b_panel * panel, panel, n, k),
                             cache_policy=tla.params.CachePolicy.DISABLE)
        elif tla.const_expr(packed):
            panel_tile = tla.make_tensor(
                b + useq * panel * n,
                tla.make_layout_with_tag((panel, n), FP8, tla.arch.nZ))
            tla.copy(lwb, panel_tile,
                     cache_policy=tla.params.CachePolicy.DISABLE if bypass_weights else None)
        else:
            tla.copy(lwb, _col(b + b_panel * panel, panel, n, k),
                     cache_policy=tla.params.CachePolicy.DISABLE if bypass_weights else None)
        if tla.const_expr(not resident_scales):
            tla.copy(lwbs, _b_scales(sb + b_panel * sk, sk, n, k // MX))
    gates = (2 if prefix_k else 1) if wait_for_rows else (len(ready_flags) or 1)
    first_part = prefix_k if prefix_k > 0 else k // gates
    if tla.const_expr(not (reload_only and not wave_mode and gates == 1 and not input_bands)):
        if first:
            if tla.const_expr(not wave_mode):
                for gate in tla.range_constexpr(len(ready_flags)):
                    if tla.const_expr(wait_for_rows):
                        # Each row slab contributes one flag per K part.
                        gate_k = (gate % gates) * first_part
                    else:
                        gate_k = HEAD_DIM * sum(input_bands[:gate]) if input_bands else gate * first_part
                    if seq == gate_k // panel:
                        tla.cross_core_wait_flag(ready_flags[gate], tla.pipes.MTE2)
            else:
                if seq == 0:
                    tla.cross_core_wait_flag(wave_flags[0], tla.pipes.SCALAR)
                    tla.cross_core_set_flag(wave_glob[0], tla.pipes.FIX)
                    tla.cross_core_wait_flag(wave_glob[0], tla.pipes.SCALAR)
                if seq == 32:
                    tla.cross_core_wait_flag(wave_flags[3], tla.pipes.SCALAR)
                    tla.cross_core_set_flag(wave_glob[1], tla.pipes.FIX)
                    tla.cross_core_wait_flag(wave_glob[1], tla.pipes.SCALAR)
    if tla.const_expr(keep_a and not local_input):
        if tla.const_expr(input_bands):
            for band in tla.range_constexpr(len(input_bands)):
                start = HEAD_DIM * sum(input_bands[:band])
                size = HEAD_DIM * input_bands[band]
                if seq == start // panel:
                    tla.copy(_sub(lwa, 0, start, m, size), _row(a + start, m, size, pitch))
                    tla.copy(_sub(lwas, 0, start // MX, m, size // MX),
                             _a_scales(sa + start // MX, m, size // MX, pitch // MX))
        elif tla.const_expr(gates == 1):
            if seq == 0:
                tla.copy(lwa, _row(a, m, k, pitch))
                tla.copy(lwas, _a_scales(sa, m, k // MX, pitch // MX))
        else:
            region_k = k // gates
            if seq % (region_k // panel) == 0:
                if tla.const_expr(packed_a):
                    tla.copy(_sub(lwa, 0, seq * panel, m, region_k),
                             _tile(a + seq * panel * m, m, region_k, tla.arch.zN))
                else:
                    tla.copy(_sub(lwa, 0, seq * panel, m, region_k),
                             _row(a + seq * panel, m, region_k, pitch))
                tla.copy(_sub(lwas, 0, seq * sk, m, region_k // MX),
                         _a_scales(sa + seq * sk, m, region_k // MX, pitch // MX))
    elif tla.const_expr(not local_input):
        if tla.const_expr(packed_a):
            if tla.const_expr(panel_a):
                if tla.const_expr(y_zn):
                    if a_panel_rows == m:
                        tla.copy(lwa, tla.make_tensor(
                            a + seq * (a_panel_rows * panel),
                            tla.make_layout_with_tag((m, panel), FP8, tla.arch.zN)),
                            cache_policy=tla.params.CachePolicy.NORMAL)
                    else:
                        for kb in tla.range_constexpr(panel // FP8_C0):
                            tla.copy(
                                _sub(lwa, 0, kb * FP8_C0, m, FP8_C0),
                                tla.make_tensor(
                                    a + seq * (a_panel_rows * panel)
                                    + kb * (a_panel_rows * FP8_C0),
                                    tla.make_layout_with_tag(
                                        (m, FP8_C0), FP8, tla.arch.zN)))
                else:
                    tla.copy(lwa, _row(a + seq * panel * a_panel_rows, m, panel, panel))
            else:
                tla.copy(lwa, _tile(a + seq * panel * m, m, panel, tla.arch.zN))
        else:
            tla.copy(lwa, _row(a + seq * panel, m, panel, pitch))
        if tla.const_expr(resident_a):
            # The resident scales can be loaded as each part becomes ready.
            if tla.const_expr(wave_mode):
                # Scales are stored per (wave, core) as contiguous [rows][4] blocks.
                if seq == 0:
                    _wave_scale_copy(sa, lwas.ptr, 0, 32, m, row_base, a_panel_rows)
                if seq == 32:
                    _wave_scale_copy(sa, lwas.ptr, 32, 96, m, row_base, a_panel_rows)
            elif tla.const_expr(input_bands):
                for band in tla.range_constexpr(len(input_bands)):
                    start = HEAD_DIM * sum(input_bands[:band])
                    size = HEAD_DIM * input_bands[band]
                    if seq == start // panel:
                        tla.copy(_sub(lwas, 0, start // MX, m, size // MX),
                                 _a_scales(sa + start // MX, m, size // MX, pitch // MX))
            elif tla.const_expr(prefix_k > 0):
                for part in tla.range_constexpr(2):
                    start = part * prefix_k
                    size = prefix_k if part == 0 else k - prefix_k
                    if seq == start // panel:
                        tla.copy(_sub(lwas, 0, start // MX, m, size // MX),
                                 _a_scales(sa + start // MX, m, size // MX, pitch // MX))
            elif tla.const_expr(not (reload_only and gates == 1)):
                if seq % (first_part // panel) == 0:
                    tla.copy(_sub(lwas, 0, seq * sk, m, first_part // MX),
                             _a_scales(sa + seq * sk, m, first_part // MX, pitch // MX))
        else:
            tla.copy(lwas, _a_scales(sa + seq * sk, m, sk, pitch // MX))
    tla.set_flag(loaded)


@tla.jit
def _phys_panel(k, wave_p: tla.Constexpr[bool], pair_rows):
    out = k
    if tla.const_expr(wave_p):
        out = tla.as_numeric(k)
        if pair_rows:
            out = (k // 64) * 64 + 2 * (k % 32) + ((k // 32) % 2)
        else:
            out = 4 * (k % 32) + k // 32
    return out


@tla.jit
def _b_store_panel(phys, k, wave_p: tla.Constexpr[bool], pair_rows):
    out = k
    if tla.const_expr(wave_p):
        out = tla.as_numeric(k)
        if pair_rows:
            out = (phys % 4) * 32 + phys // 4
    return out


@tla.jit
def _preload_second(l1, work):
    """Load W2 weights into the L1 space left free by W1."""
    w, col, kind, widths, k, panel, spaces, slots, limit, bypass, active, packed, pad = work
    for variant in tla.range_constexpr(len(widths)):
        if active and kind == variant:
            n = widths[variant]
            count = min(limit, slots, spaces[variant] // (n * panel))
            start = L1_BYTES - n * panel * count
            dst = tla.recast_ptr(l1 + start, dtype=FP8)
            for index in tla.range_constexpr(count):
                first = index * panel
                if tla.const_expr(packed):
                    tla.copy(_tile(dst + first * n, panel, n, tla.arch.nZ),
                             tla.make_tensor(
                                 w + (col // n) * (n * k + pad) + index * panel * n,
                                 tla.make_layout_with_tag((panel, n), FP8, tla.arch.nZ)),
                             cache_policy=tla.params.CachePolicy.DISABLE if bypass else None)
                else:
                    tla.copy(_tile(dst + first * n, panel, n, tla.arch.nZ),
                             _col(w + col * k + first, panel, n, k),
                             cache_policy=tla.params.CachePolicy.DISABLE if bypass else None)


@tla.jit
def _mx_gemm(out, a, sa, b, sb, buffers, flags, ready_flags, first,
             m: tla.Constexpr[int], n: tla.Constexpr[int], k: tla.Constexpr[int],
             pitch: tla.Constexpr[int], panel: tla.Constexpr[int], inner: tla.Constexpr[int],
             l0_slots: tla.Constexpr[int], resident_scales: tla.Constexpr[bool],
             unit_sync: tla.Constexpr[bool], resident_a: tla.Constexpr[bool],
             max_l1_slots: tla.Constexpr[int] = 2, prefix_k: tla.Constexpr[int] = 0,
             input_bands: tla.Constexpr[tuple] = (), preload_weights: tla.Constexpr[bool] = False,
             bypass_weights: tla.Constexpr[bool] = False, next_weights=(),
             seeded: tla.Constexpr[int] = 0, local_input: tla.Constexpr[bool] = False,
             preload_limit: tla.Constexpr[int] = 2, wait_for_rows: tla.Constexpr[bool] = False,
             cached_scales=False, retained_panels: tla.Constexpr[int] = 0,
             fill_retained: tla.Constexpr[bool] = False,
             packed_a: tla.Constexpr[bool] = False, packed_weights: tla.Constexpr[bool] = False,
             bypass_scales: tla.Constexpr[bool] = False,
             cache_tail: tla.Constexpr[int] = 0,
             seed_retained: tla.Constexpr[bool] = False, acc_free=None,
             acc_free_next=None, acc_slot=0,
             panel_a: tla.Constexpr[bool] = False, a_panel_rows=0,
             y_zn: tla.Constexpr[bool] = False,
             panel_limit: tla.Constexpr[int] = 0,
             a_scales: tla.Constexpr[bool] = True,
             cache_head: tla.Constexpr[int] = 0,
             skip_av: tla.Constexpr[bool] = False,
             wave_mode: tla.Constexpr[bool] = False, wave_pair=False, wave_flags=(),
             pair_rows=False, wave_glob=(), row_base=0,
             w2_nz: tla.Constexpr[bool] = False, w_col=0,
             w_cols: tla.Constexpr[int] = 0):
    l1, a0, b0 = buffers
    a0 = tla.recast_ptr(a0, dtype=FP8)
    b0 = tla.recast_ptr(b0, dtype=FP8)
    l1_slots, padded_m, keep_a, a_bytes, b_bytes, sa_bytes, _ = _l1_specs(
        m, n, k, panel, resident_scales, resident_a, max_l1_slots
    )
    a1 = tla.recast_ptr(l1, dtype=FP8)
    b1 = a1 + a_bytes + (sa_bytes if local_input else 0)
    seed_bytes = seeded * panel * n
    upper_b = tla.recast_ptr(l1 + (L1_BYTES - seed_bytes), dtype=FP8) if seeded else b1
    # Keep the prefetched panels at their existing addresses when W2 starts.
    sa1 = tla.recast_ptr(a1 + a_bytes if local_input else b1 + (b_bytes - seed_bytes), dtype=E8)
    sb1 = tla.recast_ptr(b1 + b_bytes, dtype=E8) if local_input else sa1 + sa_bytes
    av1, rd1, av0, rd0 = flags
    sk = panel // MX
    step = inner // MX
    if tla.const_expr(keep_a):
        a_tiles = [_tile(a1, m, k, tla.arch.zN)] * l1_slots
    else:
        a_tiles = [_tile(a1 + slot * padded_m * panel, m, panel, tla.arch.zN)
                   for slot in tla.range_constexpr(l1_slots)]
    if tla.const_expr(keep_a or resident_a):
        sa_tiles = [_tile(sa1, m, k // MX, tla.arch.zZMxScale)] * l1_slots
    else:
        sa_tiles = [_tile(sa1 + slot * padded_m * sk, m, sk, tla.arch.zZMxScale)
                    for slot in tla.range_constexpr(l1_slots)]
    b_tiles = [_tile(upper_b + slot * panel * n if slot < seeded else b1 + (slot - seeded) * panel * n,
                     panel, n, tla.arch.nZ)
               for slot in tla.range_constexpr(l1_slots)]
    if tla.const_expr(retained_panels):
        offset = L1_BYTES - retained_panels * n * panel
        retained_ptr = tla.recast_ptr(l1 + offset, dtype=FP8)
        head_b = [_tile(retained_ptr + slot * n * panel, panel, n, tla.arch.nZ)
                  for slot in tla.range_constexpr(retained_panels)]
    else:
        head_b = []
    if tla.const_expr(seed_retained and retained_panels):
        if first:
            for retained_slot in tla.range_constexpr(retained_panels):
                if tla.const_expr(packed_weights):
                    tla.copy(
                        head_b[retained_slot],
                        tla.make_tensor(
                            b + retained_slot * panel * n,
                            tla.make_layout_with_tag((panel, n), FP8, tla.arch.nZ)),
                        cache_policy=tla.params.CachePolicy.DISABLE if bypass_weights else None,
                    )
                else:
                    tla.copy(
                        head_b[retained_slot],
                        _col(b + retained_slot * panel, panel, n, k),
                        cache_policy=tla.params.CachePolicy.DISABLE if bypass_weights else None,
                    )
    if tla.const_expr(resident_scales):
        whole_scale = _tile(sb1, k // MX, n, tla.arch.nNMxScale)
        sb_tiles = [whole_scale] * l1_slots
        if not cached_scales:
            tla.copy(whole_scale, _b_scales(sb, k // MX, n, k // MX),
                     cache_policy=tla.params.CachePolicy.DISABLE if bypass_scales else None)
    else:
        sb_tiles = [_tile(sb1 + slot * sk * n, sk, n, tla.arch.nNMxScale)
                    for slot in tla.range_constexpr(l1_slots)]
    for init_slot in tla.range_constexpr(l0_slots):
        tla.set_flag(av0[init_slot])
    # Queue weight panels before the input readiness wait.
    initial_panels = min(l1_slots, preload_limit) if preload_weights else 0
    if tla.const_expr(seeded > 0):
        # The seeded panels stay resident only for the first output tile; later
        # tiles reload them after the previous tile cycled their slots.
        if not first:
            for seed_slot in tla.range_constexpr(seeded):
                if tla.const_expr(packed_weights):
                    tla.copy(
                        b_tiles[seed_slot],
                        tla.make_tensor(
                            b + seed_slot * panel * n,
                            tla.make_layout_with_tag((panel, n), FP8, tla.arch.nZ)),
                        cache_policy=tla.params.CachePolicy.DISABLE if bypass_weights else None)
                else:
                    tla.copy(
                        b_tiles[seed_slot],
                        _col(b + seed_slot * panel, panel, n, k),
                        cache_policy=tla.params.CachePolicy.DISABLE if bypass_weights else None)
    for warm_slot in tla.range_constexpr(seeded, initial_panels):
        warm_p = _phys_panel(warm_slot, wave_mode, pair_rows)
        warm_store = _b_store_panel(warm_p, warm_slot, wave_mode, pair_rows)
        if tla.const_expr(warm_slot >= retained_panels or fill_retained):
            tile = b_tiles[warm_slot]
            if tla.const_expr(warm_slot < retained_panels):
                tile = head_b[warm_slot]
            if tla.const_expr(w2_nz):
                if tla.const_expr(bypass_weights and cache_head > 0):
                    if warm_slot < cache_head:
                        _copy_nz_panel(tile, b, warm_p, w_col, panel, n, w_cols, False)
                    else:
                        _copy_nz_panel(tile, b, warm_p, w_col, panel, n, w_cols, True)
                elif tla.const_expr(bypass_weights and cache_tail > 0):
                    if warm_slot >= k // panel - cache_tail:
                        _copy_nz_panel(tile, b, warm_p, w_col, panel, n, w_cols, False)
                    else:
                        _copy_nz_panel(tile, b, warm_p, w_col, panel, n, w_cols, True)
                else:
                    _copy_nz_panel(tile, b, warm_p, w_col, panel, n, w_cols, bypass_weights)
            elif tla.const_expr(bypass_weights and cache_head > 0 and warm_slot < cache_head):
                if tla.const_expr(packed_weights):
                    tla.copy(
                        tile,
                        tla.make_tensor(
                            b + warm_store * panel * n,
                            tla.make_layout_with_tag((panel, n), FP8, tla.arch.nZ)))
                else:
                    tla.copy(tile, _col(b + warm_p * panel, panel, n, k))
            elif tla.const_expr(bypass_weights and cache_tail > 0):
                if tla.const_expr(warm_slot >= k // panel - cache_tail):
                    if tla.const_expr(packed_weights):
                        tla.copy(
                            tile,
                            tla.make_tensor(
                                b + warm_store * panel * n,
                                tla.make_layout_with_tag((panel, n), FP8, tla.arch.nZ)))
                    else:
                        tla.copy(tile, _col(b + warm_p * panel, panel, n, k))
                else:
                    if tla.const_expr(packed_weights):
                        tla.copy(
                            tile,
                            tla.make_tensor(
                                b + warm_store * panel * n,
                                tla.make_layout_with_tag((panel, n), FP8, tla.arch.nZ)),
                            cache_policy=tla.params.CachePolicy.DISABLE)
                    else:
                        tla.copy(tile, _col(b + warm_p * panel, panel, n, k),
                                 cache_policy=tla.params.CachePolicy.DISABLE)
            elif tla.const_expr(packed_weights):
                tla.copy(
                    tile,
                    tla.make_tensor(
                        b + warm_store * panel * n,
                        tla.make_layout_with_tag((panel, n), FP8, tla.arch.nZ)),
                    cache_policy=tla.params.CachePolicy.DISABLE if bypass_weights else None)
            else:
                tla.copy(tile, _col(b + warm_p * panel, panel, n, k),
                         cache_policy=tla.params.CachePolicy.DISABLE if bypass_weights else None)
        if tla.const_expr(not resident_scales):
            tla.copy(sb_tiles[warm_slot], _b_scales(sb + warm_p * sk, sk, n, k // MX))
    for load_slot in tla.range_constexpr(l1_slots):
        tla.set_flag(av1[load_slot])
        _load_panel(a, sa, b, sb, a_tiles[load_slot], sa_tiles[load_slot],
                    b_tiles[load_slot], sb_tiles[load_slot], av1[load_slot], rd1[load_slot],
                    ready_flags, first, load_slot, m, n, k, pitch, panel, keep_a,
                    resident_scales, resident_a, prefix_k, input_bands,
                    load_slot < max(initial_panels, seeded, 0 if fill_retained else retained_panels), bypass_weights, local_input,
                    wait_for_rows, packed_a, packed=packed_weights, cache_tail=cache_tail,
                    panel_a=panel_a, a_panel_rows=a_panel_rows, y_zn=y_zn,
                    a_scales=a_scales, cache_head=cache_head, skip_av=skip_av,
                    wave_mode=wave_mode, wave_pair=wave_pair, wave_flags=wave_flags,
                    pair_rows=pair_rows, wave_glob=wave_glob, row_base=row_base,
                    addr_seq=_b_store_panel(_phys_panel(load_slot, wave_mode, pair_rows),
                                            load_slot, wave_mode, pair_rows),
                    w2_nz=w2_nz, w_col=w_col, w_cols=w_cols)

    panels = k // panel
    if tla.const_expr(panel_limit > 0):
        panels = panel_limit
    remainder = panels % l1_slots
    # The final round can consume fewer panels than the L1 ring holds.
    # The immutable head panels are only used during the first ring traversal.
    for section in tla.range_constexpr(2 if retained_panels else 1):
        fixed_prefix = retained_panels > 0 and section == 0
        start_panel = l1_slots if section else 0
        stop_panel = l1_slots if fixed_prefix else panels
        for base in tla.range(start_panel, stop_panel, l1_slots):
            for slot in tla.range_constexpr(l1_slots):
                panel_id = slot if fixed_prefix else base + slot
                current_b = b_tiles[slot]
                if tla.const_expr(fixed_prefix and slot < retained_panels):
                    current_b = head_b[slot]
                if remainder == 0 or panel_id < panels:
                    tla.wait_flag(rd1[slot])
                    sa_off = panel_id * sk
                    phys_panel = _phys_panel(panel_id, wave_mode, pair_rows)
                    for i in tla.range_constexpr(panel // inner):
                        # Rotate lanes across L1 slots too, so a one-step panel
                        # still double buffers its L0 copies across panels.
                        lane = (slot * (panel // inner) + i) % l0_slots
                        lhs = _tile(a0 + lane * padded_m * inner, m, inner, tla.arch.zN)
                        rhs = _tile(b0 + lane * inner * n, inner, n, tla.arch.nZ)
                        ak = panel_id * panel + i * inner if keep_a else i * inner
                        ask = sa_off + i * step if keep_a or resident_a else i * step
                        bsk = phys_panel * sk + i * step if resident_scales else i * step
                        tla.wait_flag(av0[lane])
                        tla.copy(lhs, _sub(a_tiles[slot], 0, ak, m, inner),
                                 scale=_sub(sa_tiles[slot], 0, ask, m, step))
                        tla.copy(rhs, _sub(current_b, i * inner, 0, inner, n),
                                 scale=_sub(sb_tiles[slot], bsk, 0, step, n))
                        if i + 1 == panel // inner:
                            tla.set_flag(av1[slot])
                            reload_panel = panel_id + l1_slots if remainder else base + l1_slots
                            if reload_panel < panels:
                                _load_panel(a, sa, b, sb, a_tiles[slot], sa_tiles[slot], b_tiles[slot],
                                            sb_tiles[slot], av1[slot], rd1[slot], ready_flags, first,
                                            panel_id + l1_slots, m, n, k, pitch, panel, keep_a,
                                            resident_scales, resident_a, prefix_k, input_bands, False, bypass_weights,
                                            local_input, wait_for_rows, packed_a, packed=packed_weights,
                                            cache_tail=cache_tail, panel_a=panel_a, a_panel_rows=a_panel_rows,
                                            y_zn=y_zn, a_scales=a_scales,
                                            cache_head=cache_head, skip_av=skip_av,
                                            wave_mode=wave_mode, wave_pair=wave_pair, wave_flags=wave_flags,
                                            pair_rows=pair_rows, wave_glob=wave_glob, row_base=row_base,
                                            addr_seq=_b_store_panel(
                                                _phys_panel(panel_id + l1_slots, wave_mode, pair_rows),
                                                panel_id + l1_slots, wave_mode, pair_rows),
                                            w2_nz=w2_nz, w_col=w_col, w_cols=w_cols,
                                            reload_only=True)
                                if tla.const_expr(len(next_weights)):
                                    if panel_id + l1_slots == panels - 1:
                                        _preload_second(l1, next_weights)
                        tla.set_flag(rd0[lane])
                        tla.wait_flag(rd0[lane])
                        init = base == 0 if i == 0 and slot == 0 else False
                        final = i + 1 == panel // inner and slot + 1 == l1_slots
                        if tla.const_expr(unit_sync):
                            if tla.const_expr(remainder):
                                final = i + 1 == panel // inner and panel_id == panels - 1
                                unit = 3 if final else 2
                            else:
                                unit = 3 if final and base == panels - l1_slots else 2
                        else:
                            unit = 0
                        if tla.const_expr(acc_free is not None):
                            if init:
                                if tla.const_expr(acc_free_next is None):
                                    tla.wait_flag(acc_free)
                                else:
                                    if acc_slot != 0:
                                        tla.wait_flag(acc_free_next)
                                    else:
                                        tla.wait_flag(acc_free)
                        tla.mmad_mx(out, lhs, rhs, init_c=init, unit_flag=unit)
                        tla.set_flag(av0[lane])

    for exit_l1 in tla.range_constexpr(l1_slots):
        tla.wait_flag(av1[exit_l1])
    for exit_slot in tla.range_constexpr(l0_slots):
        tla.wait_flag(av0[exit_slot])


@tla.jit
def _bf16_gemm(out, a, b, buffers, flags, ready_flags, first,
               m: tla.Constexpr[int], n: tla.Constexpr[int], k: tla.Constexpr[int],
               pitch: tla.Constexpr[int], panel: tla.Constexpr[int], inner: tla.Constexpr[int],
               l0_slots: tla.Constexpr[int], unit_sync: tla.Constexpr[bool],
               max_l1_slots: tla.Constexpr[int] = 2, prefix_k: tla.Constexpr[int] = 0,
               input_bands: tla.Constexpr[tuple] = (), preload_weights: tla.Constexpr[bool] = False,
               bypass_weights: tla.Constexpr[bool] = False, next_weights=(),
               seeded: tla.Constexpr[int] = 0, preload_limit: tla.Constexpr[int] = 2,
               wait_for_rows: tla.Constexpr[bool] = False,
               bypass_input: tla.Constexpr[bool] = False,
               packed_weights: tla.Constexpr[bool] = False,
               bypass_head: tla.Constexpr[int] = 0,
               bypass_tail: tla.Constexpr[int] = 0,
               retained_panels: tla.Constexpr[int] = 0,
               fill_retained: tla.Constexpr[bool] = False,
               seed_retained: tla.Constexpr[bool] = False, acc_free=None,
               acc_free_next=None, acc_slot=0, skew: tla.Constexpr[int] = 0,
               slot_pad: tla.Constexpr[int] = 0,
               skip_mmad: tla.Constexpr[bool] = False,
               skip_mte1: tla.Constexpr[bool] = False,
               w1_nz: tla.Constexpr[bool] = False, w_col=0,
               w_cols: tla.Constexpr[int] = 0,
               grouped_nz: tla.Constexpr[bool] = False,
               copy_splits: tla.Constexpr[int] = 1,
               row_zn_w1: tla.Constexpr[bool] = False,
               x_rdy=(), x_free=()):
    """Grouped BF16 GEMM with FP32 accumulation and no MX scales."""
    l1, a0, b0 = buffers
    a0 = tla.recast_ptr(a0, dtype=BF16)
    b0 = tla.recast_ptr(b0, dtype=BF16)
    if tla.const_expr(len(x_rdy) > 0):
        padded_m = (m + 15) // 16 * 16
        panels = k // panel
        av1, rd1, av0, rd0 = flags
        a1 = tla.recast_ptr(l1, dtype=BF16)
        b1 = tla.recast_ptr(l1 + 2 * padded_m * panel * 2, dtype=BF16)
        a_tiles = [_tile(a1 + s * padded_m * panel, m, panel, tla.arch.zN)
                   for s in tla.range_constexpr(2)]
        b_tiles = [_tile(b1 + s * panel * n, panel, n, tla.arch.nZ)
                   for s in tla.range_constexpr(3)]
        for init_slot in tla.range_constexpr(l0_slots):
            tla.set_flag(av0[init_slot])
        for load_slot in tla.range_constexpr(3):
            tla.set_flag(av1[load_slot])
            _load_panel_bf16(a, b, a_tiles[0], b_tiles[load_slot],
                             av1[load_slot], rd1[load_slot], ready_flags, first, load_slot,
                             m, n, k, pitch, panel, False, prefix_k, input_bands,
                             False, bypass_weights, wait_for_rows, bypass_input, packed_weights,
                             w1_nz=w1_nz, w_col=w_col, w_cols=w_cols, grouped_nz=grouped_nz,
                             copy_splits=copy_splits, row_zn=row_zn_w1, skip_a=True)
        for base in tla.range(0, panels, 6):
            for u in tla.range_constexpr(6):
                panel_id = base + u
                if panel_id < panels:
                    sa = u % 2
                    sb = u % 3
                    tla.wait_flag(rd1[sb])
                    tla.cross_core_wait_flag(x_rdy[sa], tla.pipes.MTE1)
                    for i in tla.range_constexpr(panel // inner):
                        lane = i % l0_slots
                        lhs = _tile(a0 + lane * padded_m * inner, m, inner, tla.arch.zN)
                        rhs = _tile(b0 + lane * inner * n, inner, n, tla.arch.nZ)
                        tla.wait_flag(av0[lane])
                        if tla.const_expr(not skip_mte1):
                            tla.copy(lhs, _sub(a_tiles[sa], 0, i * inner, m, inner))
                            tla.copy(rhs, _sub(b_tiles[sb], i * inner, 0, inner, n))
                        if i + 1 == panel // inner:
                            tla.set_flag(av1[sb])
                            if panel_id + 2 < panels:
                                tla.cross_core_set_flag(x_free[sa], tla.pipes.MTE1)
                            if panel_id + 3 < panels:
                                _load_panel_bf16(a, b, a_tiles[0], b_tiles[sb],
                                                 av1[sb], rd1[sb], ready_flags, first,
                                                 panel_id + 3, m, n, k, pitch, panel, False,
                                                 prefix_k, input_bands, False, bypass_weights,
                                                 wait_for_rows, bypass_input, packed_weights,
                                                 w1_nz=w1_nz, w_col=w_col, w_cols=w_cols,
                                                 grouped_nz=grouped_nz, copy_splits=copy_splits,
                                                 row_zn=row_zn_w1, skip_a=True)
                        tla.set_flag(rd0[lane])
                        tla.wait_flag(rd0[lane])
                        init = base == 0 if i == 0 and u == 0 else False
                        if tla.const_expr(acc_free is not None):
                            if init:
                                tla.wait_flag(acc_free)
                        if tla.const_expr(not skip_mmad):
                            tla.mmad(out, lhs, rhs, init_c=init, unit_flag=0)
                        tla.set_flag(av0[lane])
        for exit_l1 in tla.range_constexpr(3):
            tla.wait_flag(av1[exit_l1])
        for exit_slot in tla.range_constexpr(l0_slots):
            tla.wait_flag(av0[exit_slot])
        return
    l1_slots, padded_m, keep_a, a_bytes, b_bytes = _l1_specs_bf16(
        m, n, k, panel, True, False, max_l1_slots
    )
    a1 = tla.recast_ptr(l1, dtype=BF16)
    b1 = tla.recast_ptr(l1 + a_bytes + skew, dtype=BF16)
    panels = k // panel
    seed_bytes = 2 * seeded * panel * n
    upper_b = tla.recast_ptr(l1 + (L1_BYTES - seed_bytes), dtype=BF16) if seeded else b1
    av1, rd1, av0, rd0 = flags
    if tla.const_expr(keep_a):
        a_tiles = [_tile(a1, m, k, tla.arch.zN)] * l1_slots
    else:
        a_tiles = [_tile(a1 + slot * padded_m * panel, m, panel, tla.arch.zN)
                   for slot in tla.range_constexpr(l1_slots)]
    b_tiles = [_tile(upper_b + slot * panel * n if slot < seeded
                     else b1 + (slot - seeded) * (panel * n + slot_pad // 2),
                     panel, n, tla.arch.nZ)
               for slot in tla.range_constexpr(l1_slots)]
    if tla.const_expr(retained_panels):
        offset = L1_BYTES - 2 * retained_panels * n * panel
        retained_ptr = tla.recast_ptr(l1 + offset, dtype=BF16)
        head_b = [_tile(retained_ptr + slot * n * panel, panel, n, tla.arch.nZ)
                  for slot in tla.range_constexpr(retained_panels)]
    else:
        head_b = []
    if tla.const_expr(seed_retained and retained_panels):
        if first:
            for retained_slot in tla.range_constexpr(retained_panels):
                if tla.const_expr(packed_weights):
                    tla.copy(
                        head_b[retained_slot],
                        tla.make_tensor(
                            b + retained_slot * panel * n,
                            tla.make_layout_with_tag((panel, n), BF16, tla.arch.nZ)),
                        cache_policy=tla.params.CachePolicy.DISABLE if bypass_weights else None)
                else:
                    tla.copy(head_b[retained_slot], _col(b + retained_slot * panel, panel, n, k),
                             cache_policy=tla.params.CachePolicy.DISABLE if bypass_weights else None)
    for init_slot in tla.range_constexpr(l0_slots):
        tla.set_flag(av0[init_slot])
    initial_panels = min(l1_slots, preload_limit) if preload_weights else 0
    for warm_slot in tla.range_constexpr(seeded, initial_panels):
        if tla.const_expr(warm_slot >= retained_panels or fill_retained):
            tile = b_tiles[warm_slot]
            if tla.const_expr(warm_slot < retained_panels):
                tile = head_b[warm_slot]
            if tla.const_expr(w1_nz):
                _copy_nz_panel_bf16(tile, b, warm_slot, w_col, panel, n, w_cols,
                                    bypass_weights, grouped_nz)
            elif tla.const_expr(packed_weights):
                tla.copy(
                    tile,
                    tla.make_tensor(
                        b + warm_slot * panel * n,
                        tla.make_layout_with_tag((panel, n), BF16, tla.arch.nZ)),
                    cache_policy=tla.params.CachePolicy.DISABLE if bypass_weights else None)
            else:
                _copy_bf16_panel(tile, b, warm_slot, n, k, panel, copy_splits, bypass_weights, row_zn=row_zn_w1)
    for load_slot in tla.range_constexpr(l1_slots):
        tla.set_flag(av1[load_slot])
        if tla.const_expr(bypass_head > 0 and load_slot < bypass_head):
            _load_panel_bf16(a, b, a_tiles[load_slot], b_tiles[load_slot],
                             av1[load_slot], rd1[load_slot], ready_flags, first, load_slot,
                             m, n, k, pitch, panel, keep_a, prefix_k, input_bands,
                             load_slot < max(initial_panels, seeded, 0 if fill_retained else retained_panels),
                             True, wait_for_rows, bypass_input, packed_weights, w1_nz=w1_nz, w_col=w_col, w_cols=w_cols,
                             grouped_nz=grouped_nz, copy_splits=copy_splits, row_zn=row_zn_w1)
        else:
            _load_panel_bf16(a, b, a_tiles[load_slot], b_tiles[load_slot],
                             av1[load_slot], rd1[load_slot], ready_flags, first, load_slot,
                             m, n, k, pitch, panel, keep_a, prefix_k, input_bands,
                             load_slot < max(initial_panels, seeded, 0 if fill_retained else retained_panels),
                             bypass_weights, wait_for_rows, bypass_input, packed_weights, w1_nz=w1_nz, w_col=w_col, w_cols=w_cols,
                             grouped_nz=grouped_nz, copy_splits=copy_splits, row_zn=row_zn_w1)

    remainder = panels % l1_slots
    for section in tla.range_constexpr(2 if retained_panels else 1):
        fixed_prefix = retained_panels > 0 and section == 0
        start_panel = l1_slots if section else 0
        stop_panel = l1_slots if fixed_prefix else panels
        for base in tla.range(start_panel, stop_panel, l1_slots):
            for slot in tla.range_constexpr(l1_slots):
                panel_id = slot if fixed_prefix else base + slot
                current_b = b_tiles[slot]
                if tla.const_expr(fixed_prefix and slot < retained_panels):
                    current_b = head_b[slot]
                if remainder == 0 or panel_id < panels:
                    tla.wait_flag(rd1[slot])
                    for i in tla.range_constexpr(panel // inner):
                        lane = i % l0_slots
                        lhs = _tile(a0 + lane * padded_m * inner, m, inner, tla.arch.zN)
                        rhs = _tile(b0 + lane * inner * n, inner, n, tla.arch.nZ)
                        ak = panel_id * panel + i * inner if keep_a else i * inner
                        tla.wait_flag(av0[lane])
                        if tla.const_expr(not skip_mte1):
                            tla.copy(lhs, _sub(a_tiles[slot], 0, ak, m, inner))
                            tla.copy(rhs, _sub(current_b, i * inner, 0, inner, n))
                        if i + 1 == panel // inner:
                            tla.set_flag(av1[slot])
                            reload_panel = panel_id + l1_slots if remainder else base + l1_slots
                            if reload_panel < panels:
                                if tla.const_expr(bypass_head > 0):
                                    if reload_panel < bypass_head:
                                        _load_panel_bf16(a, b, a_tiles[slot], b_tiles[slot],
                                                         av1[slot], rd1[slot], ready_flags, first,
                                                         panel_id + l1_slots, m, n, k, pitch, panel, keep_a,
                                                         prefix_k, input_bands, False, True, wait_for_rows,
                                                         bypass_input, packed_weights, w1_nz=w1_nz, w_col=w_col, w_cols=w_cols,
                             grouped_nz=grouped_nz, copy_splits=copy_splits, row_zn=row_zn_w1)
                                    else:
                                        _load_panel_bf16(a, b, a_tiles[slot], b_tiles[slot],
                                                         av1[slot], rd1[slot], ready_flags, first,
                                                         panel_id + l1_slots, m, n, k, pitch, panel, keep_a,
                                                         prefix_k, input_bands, False, bypass_weights, wait_for_rows,
                                                         bypass_input, packed_weights, w1_nz=w1_nz, w_col=w_col, w_cols=w_cols,
                             grouped_nz=grouped_nz, copy_splits=copy_splits, row_zn=row_zn_w1)
                                elif tla.const_expr(bypass_tail > 0):
                                    if reload_panel >= panels - bypass_tail:
                                        _load_panel_bf16(a, b, a_tiles[slot], b_tiles[slot],
                                                         av1[slot], rd1[slot], ready_flags, first,
                                                         panel_id + l1_slots, m, n, k, pitch, panel, keep_a,
                                                         prefix_k, input_bands, False, True, wait_for_rows,
                                                         bypass_input, packed_weights, w1_nz=w1_nz, w_col=w_col, w_cols=w_cols,
                             grouped_nz=grouped_nz, copy_splits=copy_splits, row_zn=row_zn_w1)
                                    else:
                                        _load_panel_bf16(a, b, a_tiles[slot], b_tiles[slot],
                                                         av1[slot], rd1[slot], ready_flags, first,
                                                         panel_id + l1_slots, m, n, k, pitch, panel, keep_a,
                                                         prefix_k, input_bands, False, bypass_weights, wait_for_rows,
                                                         bypass_input, packed_weights, w1_nz=w1_nz, w_col=w_col, w_cols=w_cols,
                             grouped_nz=grouped_nz, copy_splits=copy_splits, row_zn=row_zn_w1)
                                else:
                                    _load_panel_bf16(a, b, a_tiles[slot], b_tiles[slot],
                                                     av1[slot], rd1[slot], ready_flags, first,
                                                     panel_id + l1_slots, m, n, k, pitch, panel, keep_a,
                                                     prefix_k, input_bands, False, bypass_weights, wait_for_rows,
                                                     bypass_input, packed_weights, w1_nz=w1_nz, w_col=w_col, w_cols=w_cols,
                             grouped_nz=grouped_nz, copy_splits=copy_splits, row_zn=row_zn_w1)
                                if tla.const_expr(len(next_weights)):
                                    if panel_id + l1_slots == panels - 1:
                                        _preload_second(l1, next_weights)
                        tla.set_flag(rd0[lane])
                        tla.wait_flag(rd0[lane])
                        init = base == 0 if i == 0 and slot == 0 else False
                        final = i + 1 == panel // inner and slot + 1 == l1_slots
                        if tla.const_expr(unit_sync):
                            if tla.const_expr(remainder):
                                final = i + 1 == panel // inner and panel_id == panels - 1
                                unit = 3 if final else 2
                            else:
                                unit = 3 if final and base == panels - l1_slots else 2
                        else:
                            unit = 0
                        if tla.const_expr(acc_free is not None):
                            if init:
                                if tla.const_expr(acc_free_next is None):
                                    tla.wait_flag(acc_free)
                                else:
                                    if acc_slot != 0:
                                        tla.wait_flag(acc_free_next)
                                    else:
                                        tla.wait_flag(acc_free)
                        if tla.const_expr(not skip_mmad):
                            tla.mmad(out, lhs, rhs, init_c=init, unit_flag=unit)
                        tla.set_flag(av0[lane])

    for exit_l1 in tla.range_constexpr(l1_slots):
        tla.wait_flag(av1[exit_l1])
    for exit_slot in tla.range_constexpr(l0_slots):
        tla.wait_flag(av0[exit_slot])


@tla.jit
def _quantize_projection(raw, payload, scales, count: tla.Constexpr[int],
                         paired: tla.Constexpr[bool]):
    src = _row(raw, 1, count, count)
    q = _row(tla.recast_ptr(payload, dtype=tla.UInt8), 1, count, count)
    sc = _row(tla.recast_ptr(scales, dtype=tla.UInt8), 1, count // MX, count // MX)
    with tla.vec.func(mode="simd"):
        lanes = tla.arange(dtype=tla.Int16).bitcast(tla.UInt16)
        group = tla.shift_right(lanes, 5)
        if tla.const_expr(paired):
            groups1 = tla.add(group, tla.full(4, dtype=tla.UInt16))
            end = count // 256 * 256
            in_window = _linear(raw, 128)
            for j in tla.range(0, end, 256):
                pair0, in_window = in_window.load(params=LOAD_INTERLEAVED_F32)
                pair1, in_window = in_window.load(params=LOAD_INTERLEAVED_F32)
                x0 = _pack_bf16(pair0[0], pair0[1])
                x1 = _pack_bf16(pair1[0], pair1[1])
                _mx256(x0, x1, group, groups1,
                       _sub(q, 0, j, 1, 128), _sub(q, 0, j + 128, 1, 128), _sub(sc, 0, j // MX, 1, 8))
            if tla.const_expr(end != count):
                lo = _sub(src, 0, end, 1, 64).load()
                hi = _sub(src, 0, end + 64, 1, 64).load()
                even, odd = tla.deinterleave(lo, hi)
                _mx128(_pack_bf16(even, odd), group, _sub(q, 0, end, 1, 128),
                       _sub(sc, 0, end // MX, 1, 4))
        else:
            for j in tla.range(0, count, 128):
                lo = _sub(src, 0, j, 1, 64).load()
                hi = _sub(src, 0, j + 64, 1, 64).load()
                even, odd = tla.deinterleave(lo, hi)
                x = _pack_bf16(even, odd)
                _mx128(x, group, _sub(q, 0, j, 1, 128), _sub(sc, 0, j // MX, 1, 4))


@tla.jit
def _publish(flag, async_wait: tla.Constexpr[bool], active=True):
    if tla.const_expr(async_wait):
        # Keep the rendezvous and publication ordered on the writeback pipe.
        tla.sync_all_aiv(tla.pipes.MTE3, tla.pipes.MTE3)
    else:
        tla.sync_all_aiv(tla.pipes.MTE3, tla.pipes.ALL)
    if active:
        tla.cross_core_set_flag(flag, tla.pipes.MTE3)


@tla.jit
def _first_coords(task, per_m: tla.Constexpr[int], widths: tla.Constexpr[tuple],
                   p: tla.Constexpr[Tiles], slabs):
    stride = p.m * (2 if p.row_pair else 1)
    if tla.const_expr(p.row_minor):
        r = task % slabs * stride
        i = task // slabs
    else:
        r = task // per_m * stride
        i = task % per_m
    if tla.const_expr(p.balanced_large):
        # Over the two group parts, only cores 12 through 15 get two wide tiles.
        index = i % 28
        wide_tiles_first = i >= 28
        group_offset = 0 if i < 28 else 4
        g = group_offset + index // 4
        c = index % 4 * widths[0]
        kind = tla.as_numeric(0)
        if wide_tiles_first:
            if index >= 16:
                g = group_offset + (index - 16) // 3
                c = 4 * widths[0] + (index - 16) % 3 * widths[1]
                kind = tla.as_numeric(1)
        else:
            g = group_offset + index // 3
            c = 4 * widths[0] + index % 3 * widths[1]
            kind = tla.as_numeric(1)
            if index >= 12:
                g = group_offset + (index - 12) // 4
                c = (index - 12) % 4 * widths[0]
                kind = tla.as_numeric(0)
    elif tla.const_expr(p.early_w2):
        # Cores 20–27 stop after the four prefix groups.
        g = i // 2
        c = 640 + i % 2 * 96
        kind = tla.as_numeric(0)
        if i >= 8:
            g = i - 8
            c = tla.as_numeric(512)
            kind = tla.as_numeric(1)
        if i >= 12:
            g = (i - 12) // 2
            c = 832 + (i - 12) % 2 * 96
            kind = tla.as_numeric(0)
        if i >= 20:
            g = (i - 20) // 2
            c = (i - 20) % 2 * 256
            kind = tla.as_numeric(4)
        if i >= 28:
            j = i - 28
            g = 4 + j // 2
            c = j % 2 * 224
            kind = tla.as_numeric(3)
            if j >= 8:
                g = 4 + (j - 8) // 3
                c = 448 + (j - 8) % 3 * 192
                kind = tla.as_numeric(2)
    elif tla.const_expr(p.large_m_prefix):
        # Every core processes one tile of the first four groups. The last
        # four cores have no second tile and can start the output GEMM early.
        g = i // 2
        c = i % 2 * widths[0]
        kind = tla.as_numeric(0)
        if i >= 8:
            g = (i - 8) // 5
            c = 2 * widths[0] + (i - 8) % 5 * widths[1]
            kind = tla.as_numeric(1)
        if i >= 28:
            g = 4 + (i - 28) // 2
            c = 4 * widths[0] + (i - 28) % 2 * widths[1]
            kind = tla.as_numeric(1)
        if i >= 36:
            g = 4 + (i - 36) // 4
            c = (i - 36) % 4 * widths[0]
            kind = tla.as_numeric(0)
    elif tla.const_expr(p.row_pipeline and not p.row_pipeline_32):
        g = i // 4
        c = i % 4 * widths[0]
        kind = tla.as_numeric(0)
    elif tla.const_expr(p.overlap_projections):
        # The first four groups publish a contiguous prefix for the second GEMM.
        g = i // 4
        c = i % 4 * widths[0]
        kind = tla.as_numeric(0)
        if i >= 16:
            g = 4 + (i - 16) // 3
            c = (i - 16) % 3 * widths[1]
            kind = tla.as_numeric(1)
        if i >= 28:
            g = i - 24
            c = tla.as_numeric(3 * widths[1])
            kind = tla.as_numeric(2)
    elif tla.const_expr(p.balance_first):
        # Use smaller tiles for the first four groups so their portion of Y
        # is ready while the last four groups are still computing.
        g = i // 4
        c = i % 4 * widths[2]
        kind = tla.as_numeric(2)
        if i >= 16:
            g = 4 + (i - 16) // 3
            c = (i - 16) % 3 * widths[0]
            kind = 1 if (i - 16) % 3 == 2 else 0
    else:
        tiles_per_group = per_m // p.groups
        g = i // tiles_per_group
        c = i % tiles_per_group * widths[0]
        if tla.const_expr(len(widths) == 2):
            kind = 1 if i % tiles_per_group == tiles_per_group - 1 else 0
        else:
            kind = tla.as_numeric(0)
    return r, g, g * N1 + c, kind


@tla.jit
def _write_y(ub_acc, f8, e8, yq, ysc, ub_free, dma, written, r, c,
             rows: tla.Constexpr[int], cols: tla.Constexpr[int], stride: tla.Constexpr[int],
             bf16_fixpipe: tla.Constexpr[bool], paired: tla.Constexpr[bool],
             packed_rows: tla.Constexpr[int] = 0, panel_cols: tla.Constexpr[int] = 0,
             packed_row=0, panel_rows=0, chunk_flags=(), dma_flags=(),
             zn_panels: tla.Constexpr[bool] = False):
    if tla.const_expr(bf16_fixpipe):
        count = rows * cols
        if tla.const_expr(len(chunk_flags)):
            chunks = len(chunk_flags)
            ccount = count // chunks
            half = chunks // 2
            nr = rows // 2
            for ci in tla.range_constexpr(0, half):
                tla.cross_core_wait_flag(chunk_flags[ci], tla.pipes.VECTOR)
                _quantize_activations(ub_acc + ci * ccount, f8 + ci * ccount,
                                      e8 + ci * (ccount // MX), ccount, paired)
            tla.set_flag(dma_flags[0])
            tla.wait_flag(dma_flags[0])
            for col in tla.range(0, cols, panel_cols):
                panel_base = (yq.ptr
                              + ((c + col) // panel_cols) * (panel_rows * panel_cols))
                if tla.const_expr(zn_panels):
                    for kb in tla.range_constexpr(panel_cols // FP8_C0):
                        dst = panel_base + kb * (panel_rows * FP8_C0) + packed_row * FP8_C0
                        tla.copy(_row(dst, nr, FP8_C0, FP8_C0),
                                 _row(f8 + col + kb * FP8_C0, nr, FP8_C0, cols))
                else:
                    dst = panel_base + packed_row * panel_cols
                    tla.copy(_row(dst, nr, panel_cols, panel_cols),
                             _row(f8 + col, nr, panel_cols, cols))
            _store_scales(ysc.ptr, e8, r, c // MX, nr, cols // MX, stride // MX)
            for ci in tla.range_constexpr(half, chunks):
                tla.cross_core_wait_flag(chunk_flags[ci], tla.pipes.VECTOR)
                _quantize_activations(ub_acc + ci * ccount, f8 + ci * ccount,
                                      e8 + ci * (ccount // MX), ccount, paired)
            tla.cross_core_set_flag(ub_free, tla.pipes.VECTOR)
            tla.set_flag(dma_flags[1])
            tla.wait_flag(dma_flags[1])
            for col2 in tla.range(0, cols, panel_cols):
                panel_base2 = (yq.ptr
                               + ((c + col2) // panel_cols) * (panel_rows * panel_cols))
                if tla.const_expr(zn_panels):
                    for kb2 in tla.range_constexpr(panel_cols // FP8_C0):
                        dst2 = panel_base2 + kb2 * (panel_rows * FP8_C0) + (packed_row + nr) * FP8_C0
                        tla.copy(_row(dst2, nr, FP8_C0, FP8_C0),
                                 _row(f8 + nr * cols + col2 + kb2 * FP8_C0, nr, FP8_C0, cols))
                else:
                    dst2 = panel_base2 + (packed_row + nr) * panel_cols
                    tla.copy(_row(dst2, nr, panel_cols, panel_cols),
                             _row(f8 + nr * cols + col2, nr, panel_cols, cols))
            _store_scales(ysc.ptr, e8 + nr * (cols // MX), r + nr, c // MX,
                          nr, cols // MX, stride // MX)
            tla.set_flag(written)
            return
        else:
            rounded = (count + 127) // 128 * 128
            if tla.const_expr(rounded != count):
                tail = _row(ub_acc + count, 1, rounded - count, rounded - count)
                with tla.vec.func(mode="simd"):
                    mask, _ = tla.update_mask(rounded - count, dtype=BF16)
                    tail.store(tla.full(0, dtype=BF16), mask=mask)
            _quantize_activations(ub_acc, f8, e8, rounded, paired)
    else:
        _quantize_projection(ub_acc, f8, e8, rows * cols, paired)
    tla.cross_core_set_flag(ub_free, tla.pipes.VECTOR)
    tla.set_flag(dma)
    tla.wait_flag(dma)
    if tla.const_expr(panel_cols):
        # Global row-major panels [kpanel][padded_rows][panel_cols]: any row
        # range stays contiguous inside every panel, so output tiles can span
        # several row slabs without copying.
        for col in tla.range(0, cols, panel_cols):
            panel_base = (yq.ptr
                          + ((c + col) // panel_cols) * (panel_rows * panel_cols))
            if tla.const_expr(zn_panels):
                for kb in tla.range_constexpr(panel_cols // FP8_C0):
                    dst = panel_base + kb * (panel_rows * FP8_C0) + packed_row * FP8_C0
                    tla.copy(_row(dst, rows, FP8_C0, FP8_C0),
                             _row(f8 + col + kb * FP8_C0, rows, FP8_C0, cols))
            else:
                dst = panel_base + packed_row * panel_cols
                tla.copy(_row(dst, rows, panel_cols, panel_cols),
                         _row(f8 + col, rows, panel_cols, cols))
    elif tla.const_expr(packed_rows):
        # Match the W2 L1 layout so its GM load can copy whole FP8 blocks.
        slab = packed_row // packed_rows
        local = packed_row - slab * packed_rows
        block = slab * stride * packed_rows
        for col in tla.range(0, cols, FP8_C0):
            dst = yq.ptr + block + (c + col) * packed_rows + local * FP8_C0
            tla.copy(_row(dst, rows, FP8_C0, FP8_C0), _row(f8 + col, rows, FP8_C0, cols))
    else:
        tla.copy(_row(yq.ptr + r * stride + c, rows, cols, stride), _row(f8, rows, cols, cols))
    _store_scales(ysc.ptr, e8, r, c // MX, rows, cols // MX, stride // MX)
    tla.set_flag(written)


@tla.jit
def _project_tile(acc, ub_acc, a, w, bufs, flags, ready, ub_free, complete, first,
                  reuse_ub, n_col, m: tla.Constexpr[int], n: tla.Constexpr[int],
                  p: tla.Constexpr[Tiles], l0_slots: tla.Constexpr[int],
                  bf16_fixpipe: tla.Constexpr[bool],
                  input_bands: tla.Constexpr[tuple] = (), next_weights=(),
                  cached_scales=False, retain_weights: tla.Constexpr[bool] = False,
                  seed_retained: tla.Constexpr[bool] = False, acc_free=None,
                  acc_free_next=None, acc_slot=0,
                  l0k_override: tla.Constexpr[int] = 0, fix_flags=(),
                  wave_base: tla.Constexpr[int] = 0, unit_first=False,
                  x_rdy=(), x_free=()):
    result = _tile(acc, m, n, tla.arch.L0Clayout)
    l0k_val = p.l0k if l0k_override == 0 else l0k_override
    warm_w1 = p.balance_first and 33 <= p.rows <= 128
    tall_tile = p.balanced_large and p.rows >= 305
    warm_first_band = (tall_tile or p.early_w2) and input_bands == p.prefix_bands
    stream_last_groups = tall_tile and input_bands == p.suffix_bands
    warm_medium = p.balance_first and 129 <= p.rows <= 176
    preload = (warm_w1 or warm_medium or warm_first_band or p.overlap_projections
               or (p.local_x and m > 1) or p.row_pipeline
               or (p.rows >= 256 and p.group_major_x) or p.row_pipeline_32 or p.group_prefix_32)
    preload_limit = (p.l1_slots1 if warm_w1 or warm_first_band or p.overlap_projections
                     or (warm_medium and p.rows <= 144) or (p.row_pipeline_32 and p.x_wave)
                     or p.group_prefix_32 else 2)
    if tla.const_expr(retain_weights):
        used = _l1_bytes_bf16(m, n, K1, p.k1, p.resident_scales,
                              p.resident_a_scales1, p.l1_slots1)
        retained_panels = min(p.l1_slots1, (L1_BYTES - used) // (2 * n * p.k1))
    else:
        retained_panels = 0
    if tla.const_expr(p.w1_nz):
        b_ptr = w.ptr
    else:
        b_ptr = w.ptr + ((n_col // n) * (n * K1 + p.pack_pad // 2)
                         if p.packed_weights1 else n_col * K1)
    _bf16_gemm(result, a, b_ptr,
               bufs, flags, ready, first, m, n, K1, p.groups * K1,
               p.k1, l0k_val, l0_slots, (not bf16_fixpipe) or p.s1_unit,
               p.l1_slots1, 0, input_bands,
               preload, stream_last_groups or p.bypass_weights1, next_weights,
               preload_limit=preload_limit, retained_panels=retained_panels,
               seed_retained=seed_retained, acc_free=acc_free,
               acc_free_next=acc_free_next, acc_slot=acc_slot,
               bypass_input=p.bypass_input1, packed_weights=p.packed_weights1,
               bypass_head=p.bypass_w1_head, bypass_tail=p.bypass_w1_tail,
               skew=p.l1_skew, slot_pad=p.b1_slot_pad, skip_mmad=p.skip_mmad,
               skip_mte1=p.skip_mte1, w1_nz=p.w1_nz, w_col=n_col,
               w_cols=N1 if p.w1_nz_grouped else p.groups * N1,
               grouped_nz=p.w1_nz_grouped, copy_splits=p.w1_copy_splits,
               row_zn_w1=p.w1_row_zn, x_rdy=x_rdy, x_free=x_free)
    if tla.const_expr(not p.wave_y):
        if reuse_ub:
            tla.cross_core_wait_flag(ub_free, tla.pipes.FIX)
    if tla.const_expr(m == 1):
        tla.set_flag(complete)
        tla.wait_flag(complete)
        tla.copy(_row(ub_acc, 1, n, n), result, tla.params.CopyL0C2DstParams())
    elif tla.const_expr(bf16_fixpipe):
        half = m // 2
        dst = _row(ub_acc, half, n, n)
        if tla.const_expr(p.wave_y):
            if tla.const_expr(p.probe_stage != 4):
                tla.set_flag(complete)
                tla.wait_flag(complete)
                waves = n // 128
                for w in tla.range_constexpr(waves):
                    wi = wave_base + w
                    if not unit_first:
                        tla.cross_core_wait_flag(fix_flags[4 + wi], tla.pipes.FIX)
                    cdst = _row(ub_acc + wi * 16384, half, 128, 128)
                    wave_src = _tile(acc + w * (m * 128), m, 128, tla.arch.L0Clayout)
                    tla.copy(cdst, _sub(wave_src, 0, 0, half, 128),
                             tla.params.CopyL0C2DstParams(
                                 l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0))
                    tla.copy(cdst, _sub(wave_src, half, 0, half, 128),
                             tla.params.CopyL0C2DstParams(
                                 l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1))
                    tla.cross_core_set_flag(fix_flags[wi], tla.pipes.FIX)
        elif tla.const_expr(p.probe_stage != 4):
            tla.set_flag(complete)
            tla.wait_flag(complete)
            if tla.const_expr(len(fix_flags)):
                chunks = len(fix_flags)
                cr = half // chunks
                for ci in tla.range_constexpr(chunks):
                    off = ci * cr
                    cdst = _row(ub_acc + off * n, cr, n, n)
                    tla.copy(cdst, _sub(result, off, 0, cr, n),
                             tla.params.CopyL0C2DstParams(
                                 l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0))
                    tla.copy(cdst, _sub(result, half + off, 0, cr, n),
                             tla.params.CopyL0C2DstParams(
                                 l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1))
                    tla.cross_core_set_flag(fix_flags[ci], tla.pipes.FIX)
            else:
                tla.copy(dst, _sub(result, 0, 0, half, n), tla.params.CopyL0C2DstParams(
                    l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_0
                ))
                tla.copy(dst, _sub(result, half, 0, half, n), tla.params.CopyL0C2DstParams(
                    l0c2ub_mode=tla.params.L0C2UBMode.NO_SPLIT_VEC_1
                ))
    else:
        split = tla.params.CopyL0C2DstParams(
            unit_flag=3, l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M
        )
        tla.copy(_row(ub_acc, m, n, n), result, split)


@tla.jit
def _project_intermediate(acc, ub_acc, a, w, bufs, flags, ready,
                          ub_free, complete, first, reuse_ub, n_col, m: tla.Constexpr[int],
                          n: tla.Constexpr[int], p: tla.Constexpr[Tiles],
                          l0_slots: tla.Constexpr[int], bf16_fixpipe: tla.Constexpr[bool],
                          input_bands: tla.Constexpr[tuple] = (), next_weights=(),
                          cached_scales=False,
                          retain_weights: tla.Constexpr[bool] = False,
                          seed_retained: tla.Constexpr[bool] = False, acc_free=None,
                          acc_free_next=None, acc_slot=0,
                          a_paired=None, m_paired: tla.Constexpr[int] = 0,
                          l0_slots_paired: tla.Constexpr[int] = 0, paired=False):
    if tla.const_expr(m_paired):
        if paired:
            _project_tile(acc, ub_acc, a_paired, w, bufs, flags, ready, ub_free, complete,
                          first, reuse_ub, n_col, m_paired, n, p, l0_slots_paired,
                          bf16_fixpipe, input_bands, next_weights, cached_scales,
                          retain_weights, seed_retained, acc_free, acc_free_next, acc_slot)
        else:
            _project_tile(acc, ub_acc, a, w, bufs, flags, ready, ub_free, complete,
                          first, reuse_ub, n_col, m, n, p, l0_slots, bf16_fixpipe,
                          input_bands, next_weights, cached_scales, retain_weights,
                          seed_retained, acc_free, acc_free_next, acc_slot)
    else:
        _project_tile(acc, ub_acc, a, w, bufs, flags, ready, ub_free, complete,
                      first, reuse_ub, n_col, m, n, p, l0_slots, bf16_fixpipe,
                      input_bands, next_weights, cached_scales, retain_weights,
                      seed_retained, acc_free, acc_free_next, acc_slot)

class AttentionEpilogue:
    """Grouped BF16 GEMM, MX quantization, and an MXFP8 output GEMM."""

    def __init__(self, tiles: Tiles):
        self.tiles = tiles

    @tla.jit
    def __call__(self, x, w1, w2, s2, yq, ysc, out, row_count):
        self.attn_epilogue_kernel(x, w1, w2, s2, yq, ysc, out, row_count)

    @tla.kernel(core_ratio=tla.arch.C1V2)
    def attn_epilogue_kernel(self, x: tla.Tensor, w1: tla.Tensor, w2: tla.Tensor, s2: tla.Tensor,
                             yq: tla.Tensor, ysc: tla.Tensor, out: tla.Tensor, row_count: tla.Int32):
        p = self.tiles
        m = p.m
        # Tokens covered by the launch: whole slabs, so the tail slab masks its
        # last rows instead of changing the schedule.
        slabs = (row_count + m - 1) // m if p.dyn_rows else p.m_tiles
        covered = row_count if p.dyn_rows else p.rows
        # A paired tile covers two row slabs, so the sweep walks slab pairs and
        # the last one falls back to a single slab when the count is odd.
        row_pair = p.row_pair and m > 1
        units = (slabs + 1) // 2 if row_pair else slabs
        row_pair_out = p.row_pair_out and m > 1
        units2 = (slabs + 1) // 2 if row_pair_out else slabs
        split_middle = p.early_input_groups > 0
        early_x_groups = p.early_input_groups if split_middle else p.groups // 2
        half = m // 2
        n1 = p.n1
        n2 = p.n2
        wide_rows = p.row_pipeline and not p.row_pipeline_32
        warm_output = (p.preload_output2 or wide_rows or p.row_pipeline_32
                       or p.group_prefix_32 or (p.balance_first and 48 <= p.rows <= 144))
        # Eight cores cover W2 columns for both slabs with one weight scan each.
        full_row_output = wide_rows and m >= 192
        row_y_parts = 2 if full_row_output else 1
        row_y_prefix = 4 * N1 if full_row_output else 0
        short_grouped = p.balance_first and 1 < p.rows <= 32
        medium_grouped = p.balance_first and 129 <= p.rows <= 176
        single_row = p.local_x and m == 1
        local_batch = p.local_x and not single_row
        packed_y = (p.packed_y or p.panel_y or (p.balance_first and 2 <= p.rows <= 176)
                    or (p.overlap_projections and m <= 192))
        grouped_input = (p.group_prefix_32 or p.large_m_prefix or p.overlap_projections
                         or (short_grouped and not local_batch) or medium_grouped
                         or (p.balance_first and 48 <= p.rows <= 128))
        k2 = p.groups * N1
        width = p.groups * K1
        if tla.const_expr(p.balanced_large):
            tiles1 = 56
            widths = (160,128)
            count2 = 28
            widths2 = (160,176,192)
        elif tla.const_expr(p.early_w2):
            tiles1 = 48
            widths = (96, 128, 192, 224, 256)
            count2 = 28
            widths2 = (160, 192, 208)
        elif tla.const_expr(p.large_m_prefix):
            tiles1 = 52
            widths = (192, 128)
            count2 = 28
            widths2 = (176, n2)
        elif tla.const_expr(wide_rows):
            tiles1 = (N1 // n1) * p.groups
            widths = (n1,)
            count2 = 24
            widths2 = (n2, 192, 208)
        elif tla.const_expr(p.overlap_projections):
            tiles1 = 4 * p.groups
            widths = (256, n1, N1 - 3 * n1)
            count2 = 28
            widths2 = (128, n2)
        elif tla.const_expr(p.balance_first):
            tiles1 = 28
            widths = (352, 320, 256)
            count2 = 28
            widths2 = (192, 160) if local_batch or (grouped_input and not medium_grouped) else (192, 176, 160)
        else:
            tiles1 = p.groups * ((N1 + n1 - 1) // n1)
            widths = (n1, N1 % n1) if N1 % n1 else (n1,)
            count2 = (p.dim + n2 - 1) // n2
            widths2 = (n2, p.dim % n2) if p.dim % n2 else (n2,)
        if tla.const_expr(single_row):
            widths2 = (208, 192, 160)
        ep_elems = ((n1 + 127) // 128 * 128 if m == 1
                    else (m * n1 if row_pair else half * n1))
        bf16_fixpipe = m == 1 or (p.bf16_epilogue and m % 32 == 0)
        accumulator_bytes = ep_elems * (2 if bf16_fixpipe else 4)
        max_n = max(n1, n2)
        padded_m = (m + 15) // 16 * 16
        pair_m = (2 * m + 15) // 16 * 16 if (row_pair or row_pair_out) else padded_m
        acc_elems = max(
            ((2 * m + 15) // 16 * 16 if row_pair else padded_m) * n1,
            ((2 * m + 15) // 16 * 16 if row_pair_out else padded_m) * n2,
        )
        l1_bytes = max(
            _l1_bytes_bf16(m, n1, K1, p.k1, p.resident_scales, p.resident_a_scales1, p.l1_slots1),
            _l1_bytes(m, n2, k2, p.k2, p.resident_scales, p.resident_a_scales2, p.l1_slots2),
        )
        if tla.const_expr(row_pair):
            # The paired tile streams twice the rows through the same panel ring.
            l1_bytes = max(l1_bytes, _l1_bytes_bf16(2 * m, n1, K1, p.k1, p.resident_scales,
                                                    p.resident_a_scales1, p.l1_slots1))
        l1_slots2_pair = p.l1_slots2
        if tla.const_expr(row_pair_out):
            # Keep the W2 ring as deep as the paired tile still fits into L1.
            l1_slots2_pair = _w2_pair_slots(pair_m, n2, k2, p.k2, p.l1_slots2,
                                            p.resident_scales, p.resident_a_scales2)
            l1_bytes = max(l1_bytes, _l1_bytes(pair_m, n2, k2, p.k2, p.resident_scales,
                                               p.resident_a_scales2, l1_slots2_pair))
        if tla.const_expr(short_grouped and m == 32):
            # A narrower tile can fit the entire activation in L1 and need more space.
            for l1_first_kind in tla.range_constexpr(len(widths)):
                l1_bytes = max(l1_bytes, _l1_bytes_bf16(m, widths[l1_first_kind], K1, p.k1, p.resident_scales,
                                                   p.resident_a_scales1, p.l1_slots1))
            for l1_second_kind in tla.range_constexpr(len(widths2)):
                l1_bytes = max(l1_bytes, _l1_bytes(m, widths2[l1_second_kind], k2, p.k2, p.resident_scales,
                                                   p.resident_a_scales2, p.l1_slots2))
        if tla.const_expr(full_row_output):
            l1_bytes = L1_BYTES
            full_m, full_n = p.m_tiles * m, 128
            full_l1 = _l1_bytes(full_m, full_n, k2, p.k2, True, True)
            l1_bytes = max(l1_bytes, full_l1)
        if tla.const_expr(single_row):
            narrow_slack = L1_BYTES - _l1_bytes_bf16(m, 256, K1, p.k1, p.resident_scales,
                                                p.resident_a_scales1, p.l1_slots1)
            wide_slack = L1_BYTES - _l1_bytes_bf16(m, n1, K1, p.k1, p.resident_scales,
                                              p.resident_a_scales1, p.l1_slots1)
            prefetch_slack = (narrow_slack, narrow_slack, wide_slack)
            prefetch_limit = 3
        elif tla.const_expr(p.balanced_large or p.early_w2 or p.panel_y or
                            (p.group_prefix_32 and p.rows >= 48)):
            if tla.const_expr(row_pair):
                free_after_w1 = L1_BYTES - _l1_bytes_bf16(
                    2 * m, n1, K1, p.k1, p.resident_scales,
                    p.resident_a_scales1, p.l1_slots1)
            else:
                free_after_w1 = L1_BYTES - _l1_bytes_bf16(
                    m, n1, K1, p.k1, p.resident_scales,
                    p.resident_a_scales1, p.l1_slots1)
            prefetch_slack = (free_after_w1,) * len(widths2)
            prefetch_limit = W2_PREFETCH_PANELS
        else:
            prefetch_slack = (0,) * len(widths2)
            prefetch_limit = 0
        l0_slots1 = min(p.l0_max_slots1, L0_AB_BYTES // (2 * padded_m * p.l0k),
                        L0_AB_BYTES // (2 * n1 * p.l0k))
        l0_slots2 = min(p.l0_max_slots2, L0_AB_BYTES // (padded_m * p.l0k2),
                        L0_AB_BYTES // (n2 * p.l0k2))
        if tla.const_expr(row_pair):
            l0_slots_pair = min(p.l0_max_slots1, L0_AB_BYTES // (2 * pair_m * p.l0k),
                                L0_AB_BYTES // (2 * n1 * p.l0k))
        else:
            l0_slots_pair = l0_slots1
        if tla.const_expr(row_pair_out):
            # Half the inner step keeps two L0 rings alive at twice the rows.
            l0k2_pair = p.l0k2 // 2 if p.l0k2 >= 128 else p.l0k2
            l0_slots2_pair = min(p.l0_max_slots2,
                                 L0_AB_BYTES // (pair_m * l0k2_pair),
                                 L0_AB_BYTES // (n2 * l0k2_pair))
        else:
            # The ring sizes below assume the paired layout (half the inner step,
            # twice the rows), so keep the halving here: the L0 allocation is
            # shared and must not double count when pairing is off.
            l0k2_pair = p.l0k2 // 2 if p.l0k2 >= 128 else p.l0k2
            l0_slots2_pair = l0_slots2
        rope_elems = p.rope_rows * p.rope_heads * HEAD_DIM
        rope_bytes = 6 * rope_elems + 1024 * p.rope_rows + 2 * rope_elems // MX
        if tla.const_expr(local_batch):
            capacity = m * max(p.suffix_bands) // 2 * HEAD_DIM
            rope_bytes = 6 * capacity + 512 * m + 2 * capacity // MX
        quant_bytes = accumulator_bytes + ep_elems + ep_elems // MX
        quant_slots = 2 if p.pipeline_epilogue else 1
        quant_arena_bytes = quant_slots * quant_bytes
        separate_scratch = p.x_wave or grouped_input or local_batch
        scratch_bytes = rope_bytes if separate_scratch else max(rope_bytes, quant_arena_bytes)
        scratch = tla.allocate(scratch_bytes, tla.UInt8, tla.AddressSpace.ub, 256)
        if tla.const_expr(separate_scratch):
            # Fixpipe can write Y while the vectors are still preparing X.
            scratch_y = tla.allocate(quant_arena_bytes, tla.UInt8, tla.AddressSpace.ub, 256)
        else:
            scratch_y = scratch
        ub_acc = tla.recast_ptr(scratch_y, dtype=BF16 if bf16_fixpipe else F32)
        waves = p.m_tiles if p.x_wave else 1
        tasks_per_wave = tiles1 if p.x_wave else units * tiles1
        if tla.const_expr(p.x_gate):
            ready_x = [[tla.cross_flag(f"activation_wave_{wave}_slab_{slab}")
                        for slab in tla.range_constexpr(p.x_slabs)]
                       for wave in tla.range_constexpr(waves)]
        else:
            ready_x = [()] * waves
        if tla.const_expr(grouped_input):
            ready_x_prefix = [tla.cross_flag(f"activation_prefix_slab_{slab}")
                              for slab in tla.range_constexpr(p.x_slabs)]
        else:
            ready_x_prefix = ready_x[0]
        if tla.const_expr(wide_rows):
            # The first two input groups feed the cores that also take a W1 tail.
            ready_x_prefix_by_row = [
                [tla.cross_flag(f"row_{wave}_prefix_{slab}") for slab in tla.range_constexpr(p.x_slabs)]
                for wave in tla.range_constexpr(waves)
            ]
        publish_prefix = grouped_input or p.balance_first
        async_publish = (p.async_barrier or p.overlap_projections or p.large_m_prefix or p.row_pipeline
                         or p.group_prefix_32 or short_grouped or medium_grouped or p.pipeline_epilogue
                         or (p.balance_first and 60 <= p.rows <= 112) or split_middle)
        short_y_prefix = (grouped_input and p.balance_first
                          and (80 <= m <= 112 or medium_grouped and m <= 144))
        prefix_k = early_x_groups * N1 if split_middle else (3 * N1 if short_y_prefix else 0)
        if tla.const_expr(split_middle):
            # Each early group emits four contiguous 256-column W1 tiles.
            prefix_tasks = 4 * early_x_groups
        elif tla.const_expr(p.group_prefix_32):
            prefix_tasks = tiles1 // 2
        elif tla.const_expr(short_y_prefix):
            prefix_tasks = 12
        else:
            prefix_tasks = 28 if p.large_m_prefix else 16
        y_parts = p.m_tiles * row_y_parts if p.row_pipeline else (2 if publish_prefix else 1)
        if tla.const_expr(p.sync_all_pair):
            ready_y = ()
        else:
            ready_y = [tla.cross_flag(f"projection_part_{part}")
                       for part in tla.range_constexpr(y_parts)]
        drained = tla.cross_flag("gemm1_drained")
        ub_free = tla.cross_flag("gemm1_ub_free")
        drained_next = tla.cross_flag("gemm1_drained_next")
        ub_free_next = tla.cross_flag("gemm1_ub_free_next")
        core = tla.arch.block_idx()
        cores = tla.arch.block_num()
        l1 = tla.allocate(L1_BYTES if (
            p.balanced_large or single_row or p.early_w2
            or p.group_prefix_32 or p.panel_y
            or (p.rows >= 256 and p.group_major_x) or p.row_pipeline_32
        ) else l1_bytes,
                          tla.UInt8, tla.AddressSpace.l1, 1024)
        stagger_vec = p.row_pipeline_32 and p.x_wave and not grouped_input and not wide_rows and y_parts == waves
        with tla.vector():
            tla.arch.set_ctrl(tla.params.CTRLValue(saturation_strategy=tla.params.OverrideStrategy.USE_API))
            # X is consumed directly as BF16; publish the existing schedule gates
            # without the former RoPE and activation-quantization preparation.
            if tla.const_expr(p.x_gate):
                if tla.const_expr(p.local_x):
                    for band in tla.range_constexpr(len(p.suffix_bands)):
                        _publish(ready_x[0][band], async_publish)
                elif tla.const_expr(wide_rows):
                    for x_wave in tla.range_constexpr(waves):
                        for slab_id in tla.range_constexpr(p.x_slabs):
                            _publish(ready_x_prefix_by_row[x_wave][slab_id], async_publish, core < 8)
                            _publish(ready_x[x_wave][slab_id], async_publish, core >= 8 or core // 4 == x_wave)
                elif tla.const_expr(p.large_m_prefix or p.group_prefix_32):
                    for slab_id in tla.range_constexpr(p.x_slabs):
                        _publish(ready_x_prefix[slab_id], async_publish)
                    for slab_id in tla.range_constexpr(p.x_slabs):
                        _publish(ready_x[0][slab_id], async_publish)
                else:
                    for x_wave in tla.range_constexpr(1 if stagger_vec else waves):
                        for slab_id in tla.range_constexpr(p.x_slabs):
                            if tla.const_expr(grouped_input):
                                _publish(ready_x_prefix[slab_id], async_publish)
                            _publish(ready_x[x_wave][slab_id], async_publish)

            # Keep each slot's accumulator, payload and scales in disjoint arenas.
            f8 = tla.recast_ptr(scratch_y + quant_slots * accumulator_bytes, dtype=FP8)
            e8 = tla.recast_ptr(scratch_y + quant_slots * (accumulator_bytes + ep_elems), dtype=E8)
            sub = tla.arch.sub_block_idx()
            dma = tla.flag("projection_produced", tla.pipes.VECTOR, tla.pipes.MTE3)
            written = tla.flag("projection_written", tla.pipes.MTE3, tla.pipes.VECTOR)
            tla.set_flag(written)
            for part in tla.range_constexpr(y_parts):
                if tla.const_expr(p.x_gate and stagger_vec and part + 1 < waves):
                    for slab_id in tla.range_constexpr(p.x_slabs):
                        _publish(ready_x[part + 1][slab_id], async_publish)
                first_wave = part // row_y_parts if p.row_pipeline else 0
                last_wave = first_wave + 1 if p.row_pipeline else waves
                for y_wave in tla.range_constexpr(first_wave, last_wave):
                    vector_first = (core + cores - 4 * y_wave) % cores if wide_rows else core
                    for slot in tla.range(vector_first, tasks_per_wave, cores):
                        # Keep the main tiles on the same cores and rotate the four tail tiles.
                        vec_local = core if wide_rows and slot == vector_first else slot
                        vec_task = y_wave * tasks_per_wave + vec_local
                        active = not publish_prefix or ((part == 0 and vec_task < prefix_tasks)
                                                        or (part == 1 and vec_task >= prefix_tasks))
                        if tla.const_expr(full_row_output):
                            active = (vec_local < 4 * (row_y_prefix // N1)) == (part % row_y_parts == 0)
                        if active:
                            vr, unused_group, vc, vec_kind = _first_coords(vec_task, tiles1, widths, p, units)
                            vr_raw = vr
                            paired = row_pair and 2 * (vr // (2 * m)) + 1 < slabs
                            # A paired tile covers two slabs, so it pulls its rows
                            # back until both of them fit inside the tokens.
                            vr = _row_base(vr, covered, m)
                            if tla.const_expr(row_pair):
                                if paired:
                                    vr = _row_base(vr, covered, 2 * m)
                            ep_slot = (slot // cores) % 2 if p.pipeline_epilogue else 0
                            current_drained = drained_next if ep_slot != 0 else drained
                            current_ub_free = ub_free_next if ep_slot != 0 else ub_free
                            current_ub_acc = ub_acc + ep_slot * ep_elems
                            current_f8 = f8 + ep_slot * ep_elems
                            current_e8 = e8 + ep_slot * (ep_elems // MX)
                            tla.cross_core_wait_flag(current_drained, tla.pipes.VECTOR)
                            tla.wait_flag(written)
                            if tla.const_expr(m == 1):
                                if sub != 0:
                                    tla.cross_core_set_flag(current_ub_free, tla.pipes.VECTOR)
                                    tla.set_flag(written)
                            if m != 1 or sub == 0:
                                vec_rows = 1 if m == 1 else half
                                for vec_variant in tla.range_constexpr(len(widths)):
                                    if len(widths) == 1 or vec_kind == vec_variant:
                                        if tla.const_expr(row_pair):
                                            if paired:
                                                _write_y(current_ub_acc, current_f8, current_e8, yq, ysc,
                                                         current_ub_free, dma, written,
                                                         vr + sub * m, vc, m, widths[vec_variant],
                                                         k2, bf16_fixpipe, p.paired_quant, 0,
                                                         p.k2 if p.panel_y else 0,
                                                         vr_raw + sub * m,
                                                         slabs * m if p.panel_y else 0)
                                            else:
                                                _write_y(current_ub_acc, current_f8, current_e8, yq, ysc,
                                                         current_ub_free, dma, written,
                                                         vr + sub * half, vc, vec_rows, widths[vec_variant],
                                                         k2, bf16_fixpipe, p.paired_quant,
                                                         m if packed_y else 0,
                                                         p.k2 if p.panel_y else 0,
                                                         ((vr_raw // m) * m if packed_y else 0) + sub * half,
                                                         slabs * m if p.panel_y else 0)
                                        else:
                                            _write_y(current_ub_acc, current_f8, current_e8, yq, ysc,
                                                     current_ub_free, dma, written,
                                                     vr + sub * half, vc, vec_rows, widths[vec_variant],
                                                     k2, bf16_fixpipe, p.paired_quant,
                                                     m if packed_y else 0,
                                                     p.k2 if p.panel_y else 0,
                                                     ((vr_raw // m) * m if packed_y else 0) + sub * half,
                                                     slabs * m if p.panel_y else 0)
                if tla.const_expr(part + 1 == y_parts):
                    tla.wait_flag(written)
                if tla.const_expr(p.sync_all_pair):
                    if tla.const_expr(part + 1 == y_parts):
                        tla.sync_all()
                elif tla.const_expr(wide_rows):
                    _publish(ready_y[part], async_publish, full_row_output or core >= 8 or core // 4 == part)
                else:
                    _publish(ready_y[part], async_publish)

        with tla.cube():
            a0 = tla.allocate(max(padded_m * max(2 * l0_slots1 * p.l0k, l0_slots2 * p.l0k2),
                                  pair_m * 2 * l0_slots_pair * p.l0k,
                                  pair_m * l0_slots2_pair * l0k2_pair),
                              tla.UInt8, tla.AddressSpace.l0a, 1024)
            b0 = tla.allocate(max(2 * l0_slots1 * n1 * p.l0k, l0_slots2 * n2 * p.l0k2,
                                  2 * l0_slots_pair * n1 * p.l0k,
                                  l0_slots2_pair * l0k2_pair * n2),
                              tla.UInt8, tla.AddressSpace.l0b, 1024)
            acc_arena = tla.allocate((2 if p.pipeline_epilogue else 1) * acc_elems,
                                     F32, tla.AddressSpace.l0c, 1024)
            bufs = (l1, a0, b0)
            av1 = [tla.flag(f"l1_free_{i}", tla.pipes.MTE1, tla.pipes.MTE2)
                   for i in tla.range_constexpr(max(p.l1_slots1, p.l1_slots2))]
            rd1 = [tla.flag(f"l1_ready_{i}", tla.pipes.MTE2, tla.pipes.MTE1)
                   for i in tla.range_constexpr(max(p.l1_slots1, p.l1_slots2))]
            l0_lanes = max(l0_slots1, l0_slots2, l0_slots_pair, l0_slots2_pair)
            av0 = [tla.flag(f"l0_free_{i}", tla.pipes.CUBE, tla.pipes.MTE1)
                   for i in tla.range_constexpr(l0_lanes)]
            rd0 = [tla.flag(f"l0_ready_{i}", tla.pipes.MTE1, tla.pipes.CUBE)
                   for i in tla.range_constexpr(l0_lanes)]
            flags = (av1, rd1, av0, rd0)
            acc_free_arena = tla.flag("fixpipe_done", tla.pipes.FIX, tla.pipes.CUBE)
            acc_free_next = tla.flag("fixpipe_done_next", tla.pipes.FIX, tla.pipes.CUBE)
            first_complete = tla.flag("gemm1_complete", tla.pipes.CUBE, tla.pipes.FIX)
            tla.set_flag(acc_free_arena)
            if tla.const_expr(p.pipeline_epilogue):
                tla.set_flag(acc_free_next)
            retain_long_w1 = p.m_tiles >= 2 and p.group_major_x
            for a_wave in tla.range_constexpr(waves):
                if p.x_gate and core >= tasks_per_wave:
                    for idle_slab in tla.range_constexpr(p.x_slabs):
                        tla.cross_core_wait_flag(ready_x[a_wave][idle_slab], tla.pipes.MTE2)
                cube_first = (core + cores - 4 * a_wave) % cores if wide_rows else core
                for slot in tla.range(cube_first, tasks_per_wave, cores):
                    first_local = core if wide_rows and slot == cube_first else slot
                    first_task = a_wave * tasks_per_wave + first_local
                    r, g, c, cube_kind = _first_coords(first_task, tiles1, widths, p, units)
                    paired = row_pair and 2 * (r // (2 * m)) + 1 < slabs
                    r_single = _row_base(r, covered, m)
                    bf16_x = x.ptr + r_single * width + g * K1
                    # The paired read starts where the paired tile writes Y, so a
                    # tail pair that does not fill it stays inside the activation.
                    bf16_x_pair = bf16_x
                    if tla.const_expr(row_pair):
                        if paired:
                            bf16_x_pair = x.ptr + _row_base(r, covered, 2 * m) * width + g * K1
                    ep_slot = (slot // cores) % 2 if p.pipeline_epilogue else 0
                    acc = acc_arena + ep_slot * acc_elems
                    current_ub_acc = ub_acc + ep_slot * ep_elems
                    current_ub_free = ub_free_next if ep_slot != 0 else ub_free
                    current_drained = drained_next if ep_slot != 0 else drained
                    acc_free = acc_free_arena
                    # The first two tiles use independent UB slots. Later tiles
                    # only wait for the Vector pass that used the same slot.
                    reuse_ub = first_task != core
                    if tla.const_expr(p.pipeline_epilogue):
                        reuse_ub = first_task >= core + 2 * cores
                    if tla.const_expr(wide_rows):
                        reuse_scales = False
                        if tla.const_expr(a_wave > 0 and full_row_output):
                            # Cores 0 through 3 replaced these scales when they processed the tail in wave 0.
                            reuse_scales = core >= 4 and slot == cube_first
                        if g < 2:
                            _project_intermediate(acc, current_ub_acc, bf16_x, w1, bufs, flags,
                                                  ready_x_prefix_by_row[a_wave], current_ub_free, first_complete,
                                                  tla.as_numeric(True), reuse_ub,
                                                  c, m, n1, p, l0_slots1, bf16_fixpipe, cached_scales=reuse_scales, acc_free=acc_free, acc_free_next=(acc_free_next if p.pipeline_epilogue else None), acc_slot=ep_slot)
                        else:
                            _project_intermediate(acc, current_ub_acc, bf16_x, w1, bufs, flags,
                                                  ready_x[a_wave], current_ub_free, first_complete,
                                                  tla.as_numeric(True), reuse_ub,
                                                  c, m, n1, p, l0_slots1, bf16_fixpipe, cached_scales=reuse_scales, acc_free=acc_free, acc_free_next=(acc_free_next if p.pipeline_epilogue else None), acc_slot=ep_slot)
                    elif tla.const_expr(p.large_m_prefix or p.group_prefix_32):
                        for group_part in tla.range_constexpr(2):
                            if (first_local < prefix_tasks) == (group_part == 0):
                                part_ready = ready_x_prefix if group_part == 0 else ready_x[a_wave]
                                band_layout = p.prefix_bands if group_part == 0 else p.suffix_bands
                                group_start = 0 if group_part == 0 else prefix_tasks
                                group_first = tla.as_numeric(True) if p.large_m_prefix else first_local < group_start + cores
                                if tla.const_expr((p.balanced_large and group_part == 1) or p.early_w2):
                                    next_col, next_kind = _output_coords(core, widths2, p)
                                    final_w1 = first_local + cores >= tasks_per_wave if p.early_w2 else True
                                    next_weights = (w2.ptr, next_col, next_kind, widths2, k2, p.k2,
                                                    prefetch_slack, p.l1_slots2, prefetch_limit, True, final_w1,
                                                    False, 0)
                                else:
                                    next_weights = ()
                                for cube_variant in tla.range_constexpr(len(widths)):
                                    if cube_kind == cube_variant:
                                        _project_intermediate(acc, current_ub_acc, bf16_x, w1, bufs, flags,
                                                              part_ready, current_ub_free, first_complete,
                                                              group_first, reuse_ub, c, m,
                                                              widths[cube_variant], p, l0_slots1, bf16_fixpipe,
                                                              band_layout, next_weights, acc_free=acc_free, acc_free_next=(acc_free_next if p.pipeline_epilogue else None), acc_slot=ep_slot)
                    else:
                        for cube_variant in tla.range_constexpr(len(widths)):
                            if tla.const_expr(len(widths) == 1):
                                if tla.const_expr(p.panel_y):
                                    next_col, next_kind = _output_coords(core, widths2, p)
                                    next_weights = (w2.ptr, next_col, next_kind, widths2, k2, p.k2,
                                                    prefetch_slack, p.l1_slots2, prefetch_limit,
                                                    p.bypass_weights2, True,
                                                    p.packed_weights2, p.pack_pad2)
                                else:
                                    next_weights = ()
                                _project_intermediate(acc, current_ub_acc, bf16_x, w1, bufs, flags,
                                                      ready_x[a_wave], current_ub_free, first_complete,
                                                      slot == cube_first, reuse_ub,
                                                      c, m, widths[cube_variant], p, l0_slots1,
                                                      bf16_fixpipe, p.prefix_bands, next_weights,
                                                      acc_free=acc_free, acc_free_next=(acc_free_next if p.pipeline_epilogue else None), acc_slot=ep_slot,
                                                      cached_scales=(retain_long_w1
                                                                     and first_task != core),
                                                      retain_weights=retain_long_w1,
                                                      seed_retained=retain_long_w1,
                                                      a_paired=bf16_x_pair,
                                                      m_paired=(2 * m if row_pair else 0),
                                                      l0_slots_paired=l0_slots_pair,
                                                      paired=paired)
                            elif cube_kind == cube_variant:
                                for side in tla.range_constexpr(2 if split_middle else 1):
                                    if not split_middle or (g < early_x_groups) == (side == 0):
                                        prefix_variant = 2 if p.balance_first else 0
                                        prefix_group = side == 0 if split_middle else grouped_input and cube_variant == prefix_variant
                                        ready_group = ready_x_prefix if prefix_group else ready_x[a_wave]
                                        bands = p.prefix_bands if prefix_group else p.suffix_bands
                                        first_for_group = p.overlap_projections or first_local == core
                                        if tla.const_expr(single_row):
                                            next_col, next_kind = _output_coords(core, widths2, p)
                                            next_weights = (w2.ptr, next_col, next_kind, widths2, k2, p.k2,
                                                            prefetch_slack, p.l1_slots2, prefetch_limit, False, True,
                                                            False, 0)
                                        else:
                                            next_weights = ()
                                        _project_intermediate(acc, current_ub_acc, bf16_x, w1, bufs, flags,
                                                              ready_group, current_ub_free, first_complete,
                                                              first_for_group, reuse_ub, c, m, widths[cube_variant], p,
                                                              l0_slots1, bf16_fixpipe, bands, next_weights, acc_free=acc_free, acc_free_next=(acc_free_next if p.pipeline_epilogue else None), acc_slot=ep_slot,
                                                              cached_scales=False,
                                                              retain_weights=retain_long_w1,
                                                              a_paired=bf16_x_pair,
                                                              m_paired=(2 * m if row_pair else 0),
                                                              l0_slots_paired=l0_slots_pair,
                                                              paired=paired)
                    tla.cross_core_set_flag(current_drained, tla.pipes.FIX)
                    if tla.const_expr(p.pipeline_epilogue):
                        if ep_slot != 0:
                            tla.set_flag(acc_free_next)
                        else:
                            tla.set_flag(acc_free_arena)
                    else:
                        tla.set_flag(acc_free_arena)
            if tla.const_expr(p.group_prefix_32 and p.rows >= 48):
                next_col, next_kind = _output_coords(core, widths2, p)
                _preload_second(
                    l1,
                    (w2.ptr, next_col, next_kind, widths2, k2, p.k2,
                     prefetch_slack, p.l1_slots2, prefetch_limit, False, True,
                     False, 0),
                )
            if tla.const_expr(p.sync_all_pair):
                tla.sync_all()
            elif core >= units2 * count2:
                tla.cross_core_wait_flag(ready_y[0], tla.pipes.MTE2)
            for out_wave in tla.range_constexpr(p.m_tiles if p.row_pipeline else 1):
                # Leave L2 capacity for X and Y when W2 streams the widest row tiles.
                bypass_weights = (p.bypass_weights2 or p.large_m_prefix or (False)
                                  or (p.group_prefix_32 and p.rows > 240 and p.rows != 256))
                ready_out = ([ready_y[out_wave * row_y_parts + part]
                              for part in tla.range_constexpr(row_y_parts)]
                             if p.row_pipeline else ready_y)
                stage_prefix = row_y_prefix if full_row_output else prefix_k
                work = count2 if p.row_pipeline else units2 * count2
                first_output = core
                if tla.const_expr(p.row_pipeline_32):
                    # Spread remainder tiles across different cores in each row slab.
                    remainder = count2 % cores
                    first_output = (core + (out_wave + 1) * remainder) % cores
                elif tla.const_expr(wide_rows):
                    # The cores with a W1 tail take one wide W2 tile across both slabs.
                    if core >= 8:
                        first_output = core - 4
                    elif not full_row_output and core // 4 == out_wave:
                        first_output = core % 4
                    else:
                        first_output = work
                for second_task in tla.range(first_output, work, cores):
                    out_slot = (second_task // cores) % 2 if p.pipeline_epilogue else 0
                    acc = acc_arena + out_slot * padded_m * max_n
                    acc_free = acc_free_arena
                    out_stride = m * (2 if row_pair_out else 1)
                    if tla.const_expr(p.row_minor and not p.row_pipeline):
                        yr0 = second_task % units2 * out_stride
                        tile_index = second_task // units2
                    else:
                        yr0 = (out_wave if p.row_pipeline else second_task // count2) * out_stride
                        tile_index = second_task % count2
                    paired2 = row_pair_out and 2 * (yr0 // (2 * m)) + 1 < slabs
                    yr = _row_base(yr0, covered, m)
                    yc, kind = _output_coords(tile_index, widths2, p)
                    valid = m if p.row_pipeline_32 else _valid_rows(covered, yr, m)
                    if tla.const_expr(row_pair_out):
                        if paired2:
                            # Read the rows the paired first-projection tile wrote.
                            yr = _row_base(yr0, covered, 2 * m)
                            valid = _valid_rows(covered, yr, 2 * m)
                    if tla.const_expr(p.panel_y):
                        y = yq.ptr + yr * p.k2
                    elif tla.const_expr(packed_y):
                        y = yq.ptr + (yr0 // m) * (k2 * m)
                    else:
                        y = yq.ptr + yr * k2
                    ys = ysc.ptr + yr * k2 // MX
                    reuse_scales = False
                    if tla.const_expr(full_row_output and out_wave > 0):
                        # Here the narrow tiles on cores 8 and above keep the same W2 columns.
                        reuse_scales = core >= 8
                    if tla.const_expr(p.row_pipeline_32 and out_wave > 0 and count2 == 32):
                        reuse_scales = True
                    for out_variant in tla.range_constexpr(len(widths2)):
                        if len(widths2) == 1 or kind == out_variant:
                            _project_out(acc, out, y, ys, w2, s2, bufs, flags, ready_out, first_complete,
                                         second_task == first_output, yr, yc, valid, m, widths2[out_variant], k2,
                                         p.k2, p.l0k2, l0_slots2, p.resident_scales, p.resident_a_scales2,
                                         p.l1_slots2, stage_prefix, warm_output, bypass_weights,
                                         min(prefetch_limit,
                                             l1_slots2_pair if row_pair_out else p.l1_slots2,
                                             prefetch_slack[out_variant] // (widths2[out_variant] * p.k2)),
                                         cached_scales=reuse_scales,
                                         retain_weights=((full_row_output and out_variant > 0) or (p.row_pipeline_32 and count2 == 32)),
                                         fill_retained=out_wave == 0, packed_a=packed_y, acc_free=acc_free, acc_free_next=(acc_free_next if p.pipeline_epilogue else None), acc_slot=out_slot,
                                         paired=paired2,
                                         m_paired=(2 * m if row_pair_out else 0),
                                         inner_paired=l0k2_pair,
                                         l0_slots_paired=l0_slots2_pair,
                                         l1_slots_paired=l1_slots2_pair,
                                         packed_weights=p.packed_weights2,
                                         bypass_scales=p.bypass_scales2,
                                         pack_pad=p.pack_pad2, cache_tail=p.cache_w2_tail, bypass_out=p.bypass_out,
                                         panel_a=p.panel_y, a_panel_rows=slabs * m if p.panel_y else 0,
                                         w2_nz=p.w2_nz, w2_cols=p.dim)
                    if tla.const_expr(p.pipeline_epilogue):
                        if out_slot != 0:
                            tla.set_flag(acc_free_next)
                        else:
                            tla.set_flag(acc_free_arena)
                    else:
                        tla.set_flag(acc_free_arena)
            if tla.const_expr(full_row_output):
                # The cores with a W1 tail cover both row slabs using one narrower W2 tile.
                if core < 8:
                    tla.wait_flag(acc_free_arena)
                    _project_out(acc, out, yq.ptr, ysc.ptr, w2, s2, bufs, flags, ready_y, first_complete,
                                 tla.as_numeric(True), 0, core * full_n, p.rows, full_m, full_n, k2,
                                 p.k2, 64, 2, True, True, 2, row_y_prefix, True, True, 0, wait_for_rows=True,
                                 packed_weights=p.packed_weights2, bypass_scales=p.bypass_scales2,
                                 pack_pad=p.pack_pad2, cache_tail=p.cache_w2_tail, bypass_out=p.bypass_out,
                                 panel_a=p.panel_y, a_panel_rows=slabs * m if p.panel_y else 0,
                                 w2_nz=p.w2_nz, w2_cols=p.dim)
                    tla.set_flag(acc_free_arena)
            if tla.const_expr(p.pipeline_epilogue):
                tla.wait_flag(acc_free_arena)
                tla.wait_flag(acc_free_next)
            else:
                tla.wait_flag(acc_free_arena)
            if p.row_pipeline and core < tasks_per_wave:
                tla.cross_core_wait_flag(ub_free, tla.pipes.FIX)
            if tla.const_expr(p.large_m_prefix):
                prefix_only_start = 20 if p.early_w2 else 24
                if not p.balanced_large and core >= prefix_only_start:
                    for slab_id in tla.range_constexpr(p.x_slabs):
                        tla.cross_core_wait_flag(ready_x[0][slab_id], tla.pipes.MTE2)
            elif tla.const_expr(p.group_prefix_32):
                for slab_id in tla.range_constexpr(p.x_slabs):
                    if core >= prefix_tasks:
                        tla.cross_core_wait_flag(ready_x_prefix[slab_id], tla.pipes.MTE2)
                    elif core + cores >= tasks_per_wave:
                        tla.cross_core_wait_flag(ready_x[0][slab_id], tla.pipes.MTE2)
            elif tla.const_expr(grouped_input):
                # With tail tiles, the first four cores already consumed both groups.
                first_prefix_only_core = 0 if p.balance_first else 4
                for slab_id in tla.range_constexpr(p.x_slabs):
                    if core >= 4 * early_x_groups:
                        tla.cross_core_wait_flag(ready_x_prefix[slab_id], tla.pipes.MTE2)
                    elif core >= first_prefix_only_core:
                        tla.cross_core_wait_flag(ready_x[0][slab_id], tla.pipes.MTE2)


def _even_pair_slots(rows, n, k, panel, max_slots, resident_scales=True, resident_a=True):
    s = _w2_pair_slots(rows, n, k, panel, max_slots, resident_scales, resident_a)
    s -= s % 2
    return s if s >= 2 else 2


@tla.jit
def _stage1_group2(acc, ub_acc, base, w, bufs, flags, ub_free, complete, first, reuse0,
                   ncol0, ncol1, xoff0, xoff1, rows: tla.Constexpr[int],
                   n: tla.Constexpr[int], p: tla.Constexpr[Tiles],
                   l0_slots: tla.Constexpr[int], drained, acc_free, fix_flags=()):
    _project_tile(acc, ub_acc, base + xoff0, w, bufs, flags, (), ub_free, complete,
                  first, reuse0, ncol0, rows, n, p, l0_slots, True, (), (), False, False, False,
                  acc_free, None, 0, fix_flags=fix_flags, unit_first=first)
    tla.set_flag(acc_free)
    _project_tile(acc, ub_acc, base + xoff1, w, bufs, flags, (), ub_free, complete,
                  False, True, ncol1, rows, n, p, l0_slots, True, (), (), False, False, False,
                  acc_free, None, 0, fix_flags=fix_flags, wave_base=2, unit_first=first)
    tla.set_flag(acc_free)


@tla.jit
def _stage1_group1(acc, ub_acc, base, w, bufs, flags, ub_free, complete, first, reuse0,
                   ncol0, xoff0, rows: tla.Constexpr[int], n: tla.Constexpr[int],
                   p: tla.Constexpr[Tiles], l0_slots: tla.Constexpr[int],
                   drained, acc_free, fix_flags=(), x_rdy=(), x_free=()):
    _project_tile(acc, ub_acc, base + xoff0, w, bufs, flags, (), ub_free, complete,
                  first, reuse0, ncol0, rows, n, p, l0_slots, True, (), (), False, False, False,
                  acc_free, None, 0, fix_flags=fix_flags, unit_first=first,
                  x_rdy=x_rdy, x_free=x_free)
    tla.set_flag(acc_free)


@tla.jit
def _write_pair_y(ub_acc, f8, e8, yq, ysc, ub_free, dma, written, drained,
                  rowbase, ncol0, ncol1, rows: tla.Constexpr[int],
                  cols: tla.Constexpr[int], k2: tla.Constexpr[int],
                  panel_cols: tla.Constexpr[int], row_count, chunk_flags=(),
                  zn_panels: tla.Constexpr[bool] = False, dma_flags=()):
    if tla.const_expr(not len(chunk_flags)):
        tla.cross_core_wait_flag(drained, tla.pipes.VECTOR)
    tla.wait_flag(written)
    _write_y(ub_acc, f8, e8, yq, ysc, ub_free, dma, written,
             rowbase, ncol0, rows, cols, k2, True, True, 0, panel_cols, rowbase, row_count,
             chunk_flags=chunk_flags, dma_flags=dma_flags, zn_panels=zn_panels)
    if tla.const_expr(not len(chunk_flags)):
        tla.cross_core_wait_flag(drained, tla.pipes.VECTOR)
    tla.wait_flag(written)
    _write_y(ub_acc, f8, e8, yq, ysc, ub_free, dma, written,
             rowbase, ncol1, rows, cols, k2, True, True, 0, panel_cols, rowbase, row_count,
             chunk_flags=chunk_flags, dma_flags=dma_flags, zn_panels=zn_panels)


@tla.jit
def _write_one_y(ub_acc, f8, e8, yq, ysc, ub_free, dma, written, drained,
                 rowbase, ncol0, rows: tla.Constexpr[int], cols: tla.Constexpr[int],
                 k2: tla.Constexpr[int], panel_cols: tla.Constexpr[int], row_count,
                 chunk_flags=(), zn_panels: tla.Constexpr[bool] = False, dma_flags=()):
    if tla.const_expr(not len(chunk_flags)):
        tla.cross_core_wait_flag(drained, tla.pipes.VECTOR)
    tla.wait_flag(written)
    _write_y(ub_acc, f8, e8, yq, ysc, ub_free, dma, written,
             rowbase, ncol0, rows, cols, k2, True, True, 0, panel_cols, rowbase, row_count,
             chunk_flags=chunk_flags, dma_flags=dma_flags, zn_panels=zn_panels)


@tla.jit
def _write_wave_tile(ub_acc, f8, e8, yq, ysc, dma_flags, f8_free,
                     fix_wave, free_acc, wave_ready, core,
                     r, c, rows: tla.Constexpr[int], cols: tla.Constexpr[int],
                     stride: tla.Constexpr[int], panel_cols: tla.Constexpr[int],
                     panel_rows, wave_base: tla.Constexpr[int], is_last):
    waves = cols // panel_cols
    count = rows * panel_cols
    for w in tla.range_constexpr(waves):
        wi = wave_base + w
        bytes_slot = wi % 2
        tla.cross_core_wait_flag(fix_wave[wi], tla.pipes.VECTOR)
        tla.wait_flag(f8_free[bytes_slot])
        acc_s = ub_acc + wi * 16384
        q_s = f8 + bytes_slot * 16384
        e8_s = e8 + bytes_slot * 512
        _quantize_activations(acc_s, q_s, e8_s, count, True)
        if not is_last:
            tla.cross_core_set_flag(free_acc[wi], tla.pipes.VECTOR)
        tla.set_flag(dma_flags[wi])
        tla.wait_flag(dma_flags[wi])
        panel = wi * 32 + core
        panel_base = yq.ptr + panel * (panel_rows * panel_cols)
        for kb in tla.range_constexpr(panel_cols // FP8_C0):
            dst = panel_base + kb * (panel_rows * FP8_C0) + r * FP8_C0
            tla.copy(_row(dst, rows, FP8_C0, FP8_C0),
                     _row(q_s + kb * FP8_C0, rows, FP8_C0, panel_cols))
        scale_dst = ysc.ptr + (((wi * 32 + core) * panel_rows + r) * 4)
        tla.copy(_row(tla.recast_ptr(scale_dst, dtype=tla.UInt8), 1, rows * 4, rows * 4),
                 _row(tla.recast_ptr(e8_s, dtype=tla.UInt8), 1, rows * 4, rows * 4))
        tla.set_flag(f8_free[bytes_slot])
        if is_last:
            if tla.const_expr(wi == 0 or wi == 3):
                tla.pipe_barrier(tla.pipes.MTE3)
                tla.cross_core_set_flag(wave_ready[wi], tla.pipes.MTE3)


@tla.jit
def _stage2_group(acc, out, yq, ysc, w2, s2, bufs, flags, ready, complete, first,
                  rb, c2, n2: tla.Constexpr[int], k2: tla.Constexpr[int],
                  panel: tla.Constexpr[int], inner: tla.Constexpr[int],
                  l1_slots: tla.Constexpr[int], acc_free,
                  rows: tla.Constexpr[int], row_count, pack_pad2: tla.Constexpr[int],
                  preload_limit: tla.Constexpr[int] = 0,
                  y_zn: tla.Constexpr[bool] = False,
                  panel_limit: tla.Constexpr[int] = 0,
                  skip_out: tla.Constexpr[bool] = False,
                  a_scales: tla.Constexpr[bool] = True,
                  cache_head: tla.Constexpr[int] = 0,
                  skip_av: tla.Constexpr[bool] = False,
                  out_split: tla.Constexpr[int] = 1,
                  wave_mode: tla.Constexpr[bool] = False, wave_pair=False, wave_flags=(),
                  resident_a: tla.Constexpr[bool] = True, pair_rows=False, wave_glob=(),
                  resident_scales: tla.Constexpr[bool] = True,
                  w2_nz: tla.Constexpr[bool] = False,
                  w2_cols: tla.Constexpr[int] = 0,
                  bypass_weights: tla.Constexpr[bool] = True,
                  bypass_scales: tla.Constexpr[bool] = True):
    y_base = yq.ptr + rb * panel
    if tla.const_expr(y_zn):
        y_base = yq.ptr + rb * FP8_C0
    sa_y = ysc.ptr + rb * (k2 // MX)
    if tla.const_expr(wave_mode):
        sa_y = ysc.ptr
    l0_slots = 256 // inner
    _project_out_tile(acc, out, y_base, sa_y,
                      w2, s2, bufs, flags, ready, complete, first,
                      rb, c2, rows, rows, n2, k2, panel, inner, l0_slots,
                      resident_scales, resident_a, l1_slots, 0, True,
                      bypass_weights, 0,
                      wait_for_rows=False, cached_scales=False,
                      retain_weights=False, fill_retained=False,
                      packed_a=True, acc_free=acc_free, acc_free_next=None,
                      acc_slot=0, packed_weights=False, bypass_scales=bypass_scales,
                      pack_pad=0, cache_tail=0,
                      bypass_out=False, panel_a=True, a_panel_rows=row_count,
                      preload_limit=preload_limit, y_zn=y_zn, panel_limit=panel_limit,
                      skip_out=skip_out, a_scales=a_scales, cache_head=cache_head,
                      skip_av=skip_av, out_split=out_split,
                      wave_mode=wave_mode, wave_pair=wave_pair, wave_flags=wave_flags,
                      pair_rows=pair_rows, wave_glob=wave_glob, row_base=rb,
                      w2_nz=w2_nz, w2_cols=w2_cols)


class FastW2NZAttentionEpilogue:
    """Lean token-agnostic epilogue kernel dedicated to W1 ND + W2 NZ (no T specialization)."""

    def __init__(self, tiles: Tiles):
        self.tiles = tiles

    @tla.jit
    def __call__(self, x, tail, w1, w2, s2, yq, ysc, out, row_count, token_count):
        self.attn_epilogue_kernel(x, tail, w1, w2, s2, yq, ysc, out,
                                  row_count, token_count)

    @tla.kernel(core_ratio=tla.arch.C1V2)
    def attn_epilogue_kernel(self, x: tla.Tensor, tail: tla.Tensor, w1: tla.Tensor,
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
        c2 = core * n2
        partial = token_count < row_count

        scratch = tla.allocate(164864, tla.UInt8, tla.AddressSpace.ub, 256)
        l1 = tla.allocate(L1_BYTES, tla.UInt8, tla.AddressSpace.l1, 1024)
        ub_acc = tla.recast_ptr(scratch, dtype=BF16)
        l1a_v = tla.recast_ptr(l1, dtype=BF16)

        fix_flags = tuple(tla.cross_flag(f"gf_{i}") for i in tla.range_constexpr(3))
        x_rdy = tuple(tla.cross_flag(f"gxr_{i}") for i in tla.range_constexpr(3))
        x_free = tuple(tla.cross_flag(f"gxf_{i}") for i in tla.range_constexpr(3))
        local_y = tla.cross_flag("g_local_y")
        ready_y = tla.cross_flag("g_ready_y")
        s2_done = tla.cross_flag("g_s2_done")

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
            vr0 = tla.flag("vx_r0", tla.pipes.MTE2, tla.pipes.MTE3)
            vr1 = tla.flag("vx_r1", tla.pipes.MTE2, tla.pipes.MTE3)
            vf0 = tla.flag("vx_f0", tla.pipes.MTE3, tla.pipes.MTE2)
            vf1 = tla.flag("vx_f1", tla.pipes.MTE3, tla.pipes.MTE2)
            vx_flags = (vr0, vr1, vf0, vf1)
            out_vptr = tla.recast_ptr(out.ptr, dtype=F32)

            for rbv in tla.range(0, row_count, 96):
                if rbv > 0:
                    tla.cross_core_wait_flag(s2_done, tla.pipes.MTE3)
                    tla.sync_all_aiv(tla.pipes.MTE3, tla.pipes.MTE3)
                rem_v = row_count - rbv
                base_fv = x.ptr + rbv * width
                if partial:
                    if rem_v <= 96:
                        base_fv = tail.ptr
                _fast_w2nz_vec(ub_acc, ub_z, f8, e8, l1a_v, base_fv + xoff,
                               out_vptr + rbv * p.dim, yq, ysc,
                               x_rdy, x_free, vx_flags, zv_early, fix_flags, dma_flags,
                               local_y, ready_y, sub, core, ncol, rbv == 0,
                               96, k2, width, p.dim)

        with tla.cube():
            a0 = tla.allocate(65536, tla.UInt8, tla.AddressSpace.l0a, 1024)
            b0 = tla.allocate(65536, tla.UInt8, tla.AddressSpace.l0b, 1024)
            acc = tla.allocate(65536, F32, tla.AddressSpace.l0c, 1024)
            av1 = [tla.flag(f"gl1f_{i}", tla.pipes.MTE1, tla.pipes.MTE2) for i in tla.range_constexpr(5)]
            rd1 = [tla.flag(f"gl1r_{i}", tla.pipes.MTE2, tla.pipes.MTE1) for i in tla.range_constexpr(5)]
            av0 = [tla.flag(f"gl0f_{i}", tla.pipes.CUBE, tla.pipes.MTE1) for i in tla.range_constexpr(2)]
            rd0 = [tla.flag(f"gl0r_{i}", tla.pipes.MTE1, tla.pipes.CUBE) for i in tla.range_constexpr(2)]
            comp = tla.flag("g_comp", tla.pipes.CUBE, tla.pipes.FIX)
            acc_free = tla.flag("g_acc_free", tla.pipes.FIX, tla.pipes.CUBE)
            tla.set_flag(acc_free)
            out_cptr = tla.recast_ptr(out.ptr, dtype=F32)

            for rbc in tla.range(0, row_count, 96):
                rem_c = row_count - rbc
                _fast_w2nz_cube(l1, a0, b0, acc, ub_acc, w1, w2, s2, yq, ysc,
                                out_cptr + rbc * p.dim,
                                av1, rd1, av0, rd0, comp, acc_free, fix_flags,
                                x_rdy, x_free, local_y, ready_y, core, ncol,
                                96, n2, k2, p.dim)
                if rem_c > 96:
                    tla.cross_core_set_flag(s2_done, tla.pipes.MTE1)
            tla.wait_flag(acc_free)


class GroupedAttentionEpilogue:
    """Wide-grouping kernel with a 32-row unit and runtime row grouping.

    Rows are always covered in whole 32-row units. Full groups are 8 units
    (256 rows, first projection with 256-wide tiles and output 256x224), and
    one trailing group covers the remaining 1..7 units so every token count
    pads by at most one 32-row unit. A partial trailing group reads a small
    zero-padded tail copy instead of copying the whole activation.
    """

    def __init__(self, tiles: Tiles):
        self.tiles = tiles

    @tla.jit
    def __call__(self, x, tail, w1, w2, s2, yq, ysc, out, row_count, token_count):
        self.attn_epilogue_kernel(x, tail, w1, w2, s2, yq, ysc, out,
                                  row_count, token_count)

    @tla.kernel(core_ratio=tla.arch.C1V2)
    def attn_epilogue_kernel(self, x: tla.Tensor, tail: tla.Tensor, w1: tla.Tensor,
                             w2: tla.Tensor, s2: tla.Tensor,
                             yq: tla.Tensor, ysc: tla.Tensor, out: tla.Tensor,
                             row_count: tla.Int32, token_count: tla.Int32):
        p = self.tiles
        n1 = p.n1
        n2 = p.n2
        k2 = p.groups * N1
        width = p.groups * K1
        slabs = row_count // 32
        n8 = slabs // 8
        rem8 = slabs % 8
        has_rem = tla.as_numeric(0)
        if rem8 > 0:
            has_rem = tla.as_numeric(1)
        total_units = n8 + has_rem
        partial = token_count < row_count
        l1_256 = _even_pair_slots(256, n2, k2, p.k2, p.l1_slots2, p.resident_scales, p.resident_a_scales2)
        l1_224 = _even_pair_slots(224, n2, k2, p.k2, p.l1_slots2, p.resident_scales, p.resident_a_scales2)
        l1_192 = _even_pair_slots(192, n2, k2, p.k2, p.l1_slots2, p.resident_scales, p.resident_a_scales2)
        l1_160 = _even_pair_slots(160, n2, k2, p.k2, p.l1_slots2, p.resident_scales, p.resident_a_scales2)
        l1_128 = _even_pair_slots(128, n2, k2, p.k2, p.l1_slots2, p.resident_scales, p.resident_a_scales2)
        l1_96 = _even_pair_slots(96, n2, k2, p.k2, p.l1_slots2, p.resident_scales, p.resident_a_scales2)
        l1_64 = _even_pair_slots(64, n2, k2, p.k2, p.l1_slots2, p.resident_scales, p.resident_a_scales2)
        l1_32 = _even_pair_slots(32, n2, k2, p.k2, p.l1_slots2, p.resident_scales, p.resident_a_scales2)
        core = tla.arch.block_idx()
        g256_0 = core // 4
        g256_1 = (core + 32) // 4
        c256 = (core % 4) * 256
        ncol_m0 = g256_0 * N1 + c256
        ncol_m1 = g256_1 * N1 + c256
        xoff_m0 = g256_0 * K1
        xoff_m1 = g256_1 * K1
        g512 = core // 2
        ncol_tail = g512 * N1 + (core % 2) * n1
        xoff_tail = g512 * K1
        c2 = core * n2
        drained = tla.cross_flag("g_drained")
        drained1 = tla.cross_flag("g_drained1")
        drained2 = tla.cross_flag("g_drained2")
        drained3 = tla.cross_flag("g_drained3")
        wave_fix = (drained, drained1, drained2, drained3)
        if tla.const_expr(p.wave_y):
            drained4 = tla.cross_flag("g_drained4")
            drained5 = tla.cross_flag("g_drained5")
            drained6 = tla.cross_flag("g_drained6")
            drained7 = tla.cross_flag("g_drained7")
            ub_free = drained5
            ready_y = drained5
            wave_r0 = tla.cross_flag("g_wave0")
            wave_r1 = tla.cross_flag("g_wave1")
            wave_r2 = tla.cross_flag("g_wave2")
            wave_r3 = tla.cross_flag("g_wave3")
            wb0 = tla.cross_flag("g_wbar0", mode=0)
            wb1 = tla.cross_flag("g_wbar1", mode=0)
            wave_global = (wb0, wb1)
            wave_ready = (wave_r0, wave_r1, wave_r2, wave_r3)
            chunk_flags = (drained, drained1, drained2, drained3,
                           drained4, drained5, drained6, drained7)
            wave_free = (drained4, drained5, drained6, drained7)
        else:
            if tla.const_expr(p.fix_chunks > 4):
                drained4 = tla.cross_flag("g_drained4")
                drained5 = tla.cross_flag("g_drained5")
                drained6 = tla.cross_flag("g_drained6")
                drained7 = tla.cross_flag("g_drained7")
                chunk_flags = (drained, drained1, drained2, drained3,
                               drained4, drained5, drained6, drained7)
            else:
                drained4 = drained
                drained5 = drained
                drained6 = drained
                drained7 = drained
                chunk_flags = (drained, drained1, drained2, drained3)
            wave_free = (drained4, drained5, drained6, drained7)
            ub_free = tla.cross_flag("g_ub_free")
            ready_y = tla.cross_flag("g_ready_y")
            wave_global = ready_y
            wave_ready = (ready_y, ready_y, ready_y, ready_y)
        use_p128_lf = (p.p128_lf and (not p.wave_y) and (not p.split_n1)
                       and (p.probe_stage == 0) and (not p.trace) and (not p.htrace))
        use_vec_x = (p.vec_x_s1 and (not use_p128_lf) and (not p.wave_y)
                     and (not p.split_n1) and (p.probe_stage == 0 or p.probe_stage == 1))
        if tla.const_expr(use_p128_lf):
            xr0 = tla.cross_flag("g_xr0")
            xr1 = tla.cross_flag("g_xr1")
            xr2 = tla.cross_flag("g_xr2")
            xf0 = tla.cross_flag("g_xf0")
            xf1 = tla.cross_flag("g_xf1")
            xf2 = tla.cross_flag("g_xf2")
            local_y = tla.cross_flag("g_local_y")
            x_rdy_f = (xr0, xr1, xr2)
            x_free_f = (xf0, xf1, xf2)
        elif tla.const_expr(use_vec_x):
            xr0 = tla.cross_flag("g_xr0")
            xr1 = tla.cross_flag("g_xr1")
            xf0 = tla.cross_flag("g_xf0")
            xf1 = tla.cross_flag("g_xf1")
            local_y = ready_y
            x_rdy_f = (xr0, xr1)
            x_free_f = (xf0, xf1)
        else:
            local_y = ready_y
            x_rdy_f = ()
            x_free_f = ()
        scratch = tla.allocate(164864, tla.UInt8, tla.AddressSpace.ub, 256)
        l1 = tla.allocate(L1_BYTES, tla.UInt8, tla.AddressSpace.l1, 1024)
        ub_acc = tla.recast_ptr(scratch, dtype=BF16)
        l1a_v = tla.recast_ptr(l1, dtype=BF16)
        with tla.vector():
            tla.arch.set_ctrl(tla.params.CTRLValue(
                saturation_strategy=tla.params.OverrideStrategy.USE_API))
            sub = tla.arch.sub_block_idx()
            f8 = tla.recast_ptr(scratch + 131072, dtype=FP8)
            e8 = tla.recast_ptr(scratch + 131072 + 32768, dtype=E8)
            dma = tla.flag("g_dma", tla.pipes.VECTOR, tla.pipes.MTE3)
            dma1 = tla.flag("g_dma1", tla.pipes.VECTOR, tla.pipes.MTE3)
            dma2 = tla.flag("g_dma2", tla.pipes.VECTOR, tla.pipes.MTE3)
            dma3 = tla.flag("g_dma3", tla.pipes.VECTOR, tla.pipes.MTE3)
            dma_flags = (dma, dma1, dma2, dma3)
            written = tla.flag("g_written", tla.pipes.MTE3, tla.pipes.VECTOR)
            if tla.const_expr(not p.wave_y):
                tla.set_flag(written)
            f8_free0 = tla.flag("g_f8_free0", tla.pipes.MTE3, tla.pipes.VECTOR)
            f8_free1 = tla.flag("g_f8_free1", tla.pipes.MTE3, tla.pipes.VECTOR)
            f8_free = (f8_free0, f8_free1)
            if tla.const_expr(p.wave_y):
                tla.set_flag(f8_free0)
                tla.set_flag(f8_free1)
            if tla.const_expr(use_vec_x or use_p128_lf):
                vr0 = tla.flag("vx_r0", tla.pipes.MTE2, tla.pipes.MTE3)
                vr1 = tla.flag("vx_r1", tla.pipes.MTE2, tla.pipes.MTE3)
                vf0 = tla.flag("vx_f0", tla.pipes.MTE3, tla.pipes.MTE2)
                vf1 = tla.flag("vx_f1", tla.pipes.MTE3, tla.pipes.MTE2)
                vx_flags = (vr0, vr1, vf0, vf1)
            else:
                vx_flags = ()
            vec_units = total_units
            if tla.const_expr(p.probe_stage == 2 or p.probe_stage == 4 or p.probe_stage == 5
                              or p.probe_stage == 7):
                vec_units = tla.as_numeric(0)
            fast_vec = tla.as_numeric(0)
            if tla.const_expr(use_p128_lf):
                if n8 == 0 and rem8 <= 4:
                    fast_vec = tla.as_numeric(1)
                    vec_units = tla.as_numeric(0)
                    base_fv = tail.ptr if partial else x.ptr
                    if rem8 == 4:
                        _fast_p128_vec(ub_acc, f8, e8, l1a_v, base_fv + xoff_tail, yq, ysc,
                                       x_rdy_f, x_free_f, vx_flags, chunk_flags, dma_flags,
                                       ub_free, written, local_y, ready_y, sub, ncol_tail,
                                       row_count, 128, k2, width)
                    elif rem8 == 3:
                        _fast_p128_vec(ub_acc, f8, e8, l1a_v, base_fv + xoff_tail, yq, ysc,
                                       x_rdy_f, x_free_f, vx_flags, chunk_flags, dma_flags,
                                       ub_free, written, local_y, ready_y, sub, ncol_tail,
                                       row_count, 96, k2, width)
                    elif rem8 == 2:
                        _fast_p128_vec(ub_acc, f8, e8, l1a_v, base_fv + xoff_tail, yq, ysc,
                                       x_rdy_f, x_free_f, vx_flags, chunk_flags, dma_flags,
                                       ub_free, written, local_y, ready_y, sub, ncol_tail,
                                       row_count, 64, k2, width)
                    else:
                        _fast_p128_vec(ub_acc, f8, e8, l1a_v, base_fv + xoff_tail, yq, ysc,
                                       x_rdy_f, x_free_f, vx_flags, chunk_flags, dma_flags,
                                       ub_free, written, local_y, ready_y, sub, ncol_tail,
                                       row_count, 32, k2, width)
            for uv in tla.range(0, vec_units):
                rbv = uv * 256
                last_v = uv == total_units - 1
                gsv = tla.as_numeric(8)
                if uv >= n8:
                    gsv = rem8
                if gsv == 8:
                    rowb = rbv + sub * 128
                    if tla.const_expr(p.wave_y):
                        _write_wave_tile(ub_acc, f8, e8, yq, ysc, dma_flags, f8_free,
                                         wave_fix, wave_free, wave_ready, core,
                                         rowb, ncol_m0, 128, 256, k2, p.k2, row_count, 0, last_v)
                        _write_wave_tile(ub_acc, f8, e8, yq, ysc, dma_flags, f8_free,
                                         wave_fix, wave_free, wave_ready, core,
                                         rowb, ncol_m1, 128, 256, k2, p.k2, row_count, 2, last_v)
                    else:
                        _write_pair_y(ub_acc, f8, e8, yq, ysc, ub_free, dma, written, drained,
                                      rowb, ncol_m0, ncol_m1, 128, 256, k2, p.k2, row_count, chunk_flags, p.y_zn, dma_flags)
                else:
                    if gsv == 7:
                        rowb = rbv + sub * 112
                        if tla.const_expr(p.wave_y):
                            _write_wave_tile(ub_acc, f8, e8, yq, ysc, dma_flags, f8_free,
                                             wave_fix, wave_free, wave_ready, core,
                                             rowb, ncol_m0, 112, 256, k2, p.k2, row_count, 0, last_v)
                            _write_wave_tile(ub_acc, f8, e8, yq, ysc, dma_flags, f8_free,
                                             wave_fix, wave_free, wave_ready, core,
                                             rowb, ncol_m1, 112, 256, k2, p.k2, row_count, 2, last_v)
                        else:
                            _write_pair_y(ub_acc, f8, e8, yq, ysc, ub_free, dma, written, drained,
                                          rowb, ncol_m0, ncol_m1, 112, 256, k2, p.k2, row_count, chunk_flags, p.y_zn, dma_flags)
                    else:
                        if gsv == 6:
                            rowb = rbv + sub * 96
                            if tla.const_expr(p.wave_y):
                                _write_wave_tile(ub_acc, f8, e8, yq, ysc, dma_flags, f8_free,
                                                 wave_fix, wave_free, wave_ready, core,
                                                 rowb, ncol_m0, 96, 256, k2, p.k2, row_count, 0, last_v)
                                _write_wave_tile(ub_acc, f8, e8, yq, ysc, dma_flags, f8_free,
                                                 wave_fix, wave_free, wave_ready, core,
                                                 rowb, ncol_m1, 96, 256, k2, p.k2, row_count, 2, last_v)
                            else:
                                _write_pair_y(ub_acc, f8, e8, yq, ysc, ub_free, dma, written, drained,
                                              rowb, ncol_m0, ncol_m1, 96, 256, k2, p.k2, row_count, chunk_flags, p.y_zn, dma_flags)
                        else:
                            if gsv == 5:
                                rowb = rbv + sub * 80
                                if tla.const_expr(p.wave_y):
                                    _write_wave_tile(ub_acc, f8, e8, yq, ysc, dma_flags, f8_free,
                                                     wave_fix, wave_free, wave_ready, core,
                                                     rowb, ncol_m0, 80, 256, k2, p.k2, row_count, 0, last_v)
                                    _write_wave_tile(ub_acc, f8, e8, yq, ysc, dma_flags, f8_free,
                                                     wave_fix, wave_free, wave_ready, core,
                                                     rowb, ncol_m1, 80, 256, k2, p.k2, row_count, 2, last_v)
                                else:
                                    _write_pair_y(ub_acc, f8, e8, yq, ysc, ub_free, dma, written, drained,
                                                  rowb, ncol_m0, ncol_m1, 80, 256, k2, p.k2, row_count, chunk_flags, p.y_zn, dma_flags)
                            else:
                                if gsv == 4:
                                    rowb = rbv + sub * 64
                                    if tla.const_expr(use_vec_x):
                                        if n8 == 0:
                                            base_vx = tail.ptr if partial else x.ptr
                                            _vec_load_x(ub_acc, l1a_v, base_vx + xoff_tail,
                                                        x_rdy_f, x_free_f, vx_flags, sub, 128, p.k1, K1, width)
                                    if tla.const_expr(p.wave_y):
                                        _write_wave_tile(ub_acc, f8, e8, yq, ysc, dma_flags, f8_free,
                                                         wave_fix, wave_free, wave_ready, core,
                                                         rowb, ncol_tail, 64, 512, k2, p.k2, row_count, 0, last_v)
                                    else:
                                        _write_one_y(ub_acc, f8, e8, yq, ysc, ub_free, dma, written, drained,
                                                     rowb, ncol_tail, 64, 512, k2, p.k2, row_count, chunk_flags, p.y_zn, dma_flags)
                                else:
                                    if gsv == 3:
                                        rowb = rbv + sub * 48
                                        if tla.const_expr(use_vec_x):
                                            if n8 == 0:
                                                base_vx = tail.ptr if partial else x.ptr
                                                _vec_load_x(ub_acc, l1a_v, base_vx + xoff_tail,
                                                            x_rdy_f, x_free_f, vx_flags, sub, 96, p.k1, K1, width)
                                        if tla.const_expr(p.wave_y):
                                            _write_wave_tile(ub_acc, f8, e8, yq, ysc, dma_flags, f8_free,
                                                             wave_fix, wave_free, wave_ready, core,
                                                             rowb, ncol_tail, 48, 512, k2, p.k2, row_count, 0, last_v)
                                        elif tla.const_expr(p.split_n1):
                                            _write_pair_y(ub_acc, f8, e8, yq, ysc, ub_free, dma, written, drained,
                                                          rowb, ncol_tail, ncol_tail + 256, 48, 256,
                                                          k2, p.k2, row_count, chunk_flags, p.y_zn, dma_flags)
                                        else:
                                            _write_one_y(ub_acc, f8, e8, yq, ysc, ub_free, dma, written, drained,
                                                         rowb, ncol_tail, 48, 512, k2, p.k2, row_count, chunk_flags, p.y_zn, dma_flags)
                                    else:
                                        if gsv == 2:
                                            rowb = rbv + sub * 32
                                            if tla.const_expr(use_vec_x):
                                                if n8 == 0:
                                                    base_vx = tail.ptr if partial else x.ptr
                                                    _vec_load_x(ub_acc, l1a_v, base_vx + xoff_tail,
                                                                x_rdy_f, x_free_f, vx_flags, sub, 64, p.k1, K1, width)
                                            if tla.const_expr(p.wave_y):
                                                _write_wave_tile(ub_acc, f8, e8, yq, ysc, dma_flags, f8_free,
                                                                 wave_fix, wave_free, wave_ready, core,
                                                                 rowb, ncol_tail, 32, 512, k2, p.k2, row_count, 0, last_v)
                                            else:
                                                _write_one_y(ub_acc, f8, e8, yq, ysc, ub_free, dma, written, drained,
                                                             rowb, ncol_tail, 32, 512, k2, p.k2, row_count, chunk_flags, p.y_zn, dma_flags)
                                        else:
                                            rowb = rbv + sub * 16
                                            if tla.const_expr(use_vec_x):
                                                if n8 == 0:
                                                    base_vx = tail.ptr if partial else x.ptr
                                                    _vec_load_x(ub_acc, l1a_v, base_vx + xoff_tail,
                                                                x_rdy_f, x_free_f, vx_flags, sub, 32, p.k1, K1, width)
                                            if tla.const_expr(p.wave_y):
                                                _write_wave_tile(ub_acc, f8, e8, yq, ysc, dma_flags, f8_free,
                                                                 wave_fix, wave_free, wave_ready, core,
                                                                 rowb, ncol_tail, 16, 512, k2, p.k2, row_count, 0, last_v)
                                            else:
                                                _write_one_y(ub_acc, f8, e8, yq, ysc, ub_free, dma, written, drained,
                                                             rowb, ncol_tail, 16, 512, k2, p.k2, row_count, chunk_flags, p.y_zn, dma_flags)
            if tla.const_expr(p.wave_y):
                tla.wait_flag(f8_free0)
                tla.wait_flag(f8_free1)
            if tla.const_expr(not p.wave_y):
                if tla.const_expr(p.probe_stage != 2 and p.probe_stage != 3
                                  and p.probe_stage != 4 and p.probe_stage != 5):
                    if fast_vec == 0:
                        tla.wait_flag(written)
                        _publish(ready_y, True)
            if tla.const_expr(p.trace):
                tla.pipe_barrier(tla.pipes.ALL)
                tla.print("TV {}", tla.Int32(tla.arch.get_system_cycle()))

        with tla.cube():
            a0 = tla.allocate(65536, tla.UInt8, tla.AddressSpace.l0a, 1024)
            b0 = tla.allocate(65536, tla.UInt8, tla.AddressSpace.l0b, 1024)
            acc_arena = tla.allocate(65536, F32, tla.AddressSpace.l0c, 1024)
            bufs = (l1, a0, b0)
            av1 = [tla.flag(f"g_l1_free_{i}", tla.pipes.MTE1, tla.pipes.MTE2)
                   for i in tla.range_constexpr(8)]
            rd1 = [tla.flag(f"g_l1_ready_{i}", tla.pipes.MTE2, tla.pipes.MTE1)
                   for i in tla.range_constexpr(8)]
            av0 = [tla.flag(f"g_l0_free_{i}", tla.pipes.CUBE, tla.pipes.MTE1)
                   for i in tla.range_constexpr(8)]
            rd0 = [tla.flag(f"g_l0_ready_{i}", tla.pipes.MTE1, tla.pipes.CUBE)
                   for i in tla.range_constexpr(8)]
            flags = (av1, rd1, av0, rd0)
            acc_free = tla.flag("g_acc_free", tla.pipes.FIX, tla.pipes.CUBE)
            first_complete = tla.flag("g_complete", tla.pipes.CUBE, tla.pipes.FIX)
            if tla.const_expr(p.htrace):
                tr_m2 = tla.flag("tr_m2", tla.pipes.MTE2, tla.pipes.SCALAR)
                tr_m1 = tla.flag("tr_m1", tla.pipes.MTE1, tla.pipes.SCALAR)
                tr_cb = tla.flag("tr_cb", tla.pipes.CUBE, tla.pipes.SCALAR)
                tr_fx = tla.flag("tr_fx", tla.pipes.FIX, tla.pipes.SCALAR)
                h0 = tla.arch.get_system_cycle()
            tla.set_flag(acc_free)
            if tla.const_expr(p.trace):
                tla.pipe_barrier(tla.pipes.ALL)
                tla.print("T0 {}", tla.Int32(tla.arch.get_system_cycle()))
            cube_units = total_units
            if tla.const_expr(p.probe_stage == 5 or p.probe_stage == 7):
                cube_units = tla.as_numeric(0)
            fast_cube = tla.as_numeric(0)
            if tla.const_expr(use_p128_lf):
                if n8 == 0 and rem8 <= 4:
                    fast_cube = tla.as_numeric(1)
                    cube_units = tla.as_numeric(0)
                    if rem8 == 4:
                        _fast_p128_cube(l1, a0, b0, acc_arena, ub_acc, w1, w2, s2, yq, ysc, out,
                                        av1, rd1, av0, rd0, first_complete, acc_free, chunk_flags,
                                        x_rdy_f, x_free_f, local_y, ready_y, core, ncol_tail, c2,
                                        128, n2, k2, p.dim, p.w1_nz, p.w1_nz_grouped, p.w2_nz, p.w1_copy_splits)
                    elif rem8 == 3:
                        _fast_p128_cube(l1, a0, b0, acc_arena, ub_acc, w1, w2, s2, yq, ysc, out,
                                        av1, rd1, av0, rd0, first_complete, acc_free, chunk_flags,
                                        x_rdy_f, x_free_f, local_y, ready_y, core, ncol_tail, c2,
                                        96, n2, k2, p.dim, p.w1_nz, p.w1_nz_grouped, p.w2_nz, p.w1_copy_splits)
                    elif rem8 == 2:
                        _fast_p128_cube(l1, a0, b0, acc_arena, ub_acc, w1, w2, s2, yq, ysc, out,
                                        av1, rd1, av0, rd0, first_complete, acc_free, chunk_flags,
                                        x_rdy_f, x_free_f, local_y, ready_y, core, ncol_tail, c2,
                                        64, n2, k2, p.dim, p.w1_nz, p.w1_nz_grouped, p.w2_nz, p.w1_copy_splits)
                    else:
                        _fast_p128_cube(l1, a0, b0, acc_arena, ub_acc, w1, w2, s2, yq, ysc, out,
                                        av1, rd1, av0, rd0, first_complete, acc_free, chunk_flags,
                                        x_rdy_f, x_free_f, local_y, ready_y, core, ncol_tail, c2,
                                        32, n2, k2, p.dim, p.w1_nz, p.w1_nz_grouped, p.w2_nz, p.w1_copy_splits)
            for u1 in tla.range(0, cube_units):
                rb1 = u1 * 256
                gs1 = tla.as_numeric(8)
                if u1 >= n8:
                    gs1 = rem8
                base1 = x.ptr + rb1 * width
                islast1 = u1 == total_units - 1
                if partial:
                    if islast1:
                        base1 = tail.ptr
                first1 = u1 == 0
                reuse1 = u1 != 0
                if gs1 == 8:
                    _stage1_group2(acc_arena, ub_acc, base1, w1, bufs, flags, ub_free,
                                   first_complete, first1, reuse1, ncol_m0, ncol_m1,
                                   xoff_m0, xoff_m1, 256, 256, p, 4, drained, acc_free, chunk_flags)
                else:
                    if gs1 == 7:
                        _stage1_group2(acc_arena, ub_acc, base1, w1, bufs, flags, ub_free,
                                       first_complete, first1, reuse1, ncol_m0, ncol_m1,
                                       xoff_m0, xoff_m1, 224, 256, p, 4, drained, acc_free, chunk_flags)
                    else:
                        if gs1 == 6:
                            _stage1_group2(acc_arena, ub_acc, base1, w1, bufs, flags, ub_free,
                                           first_complete, first1, reuse1, ncol_m0, ncol_m1,
                                           xoff_m0, xoff_m1, 192, 256, p, 4, drained, acc_free, chunk_flags)
                        else:
                            if gs1 == 5:
                                _stage1_group2(acc_arena, ub_acc, base1, w1, bufs, flags, ub_free,
                                               first_complete, first1, reuse1, ncol_m0, ncol_m1,
                                               xoff_m0, xoff_m1, 160, 256, p, 4, drained, acc_free, chunk_flags)
                            else:
                                if gs1 == 4:
                                    if tla.const_expr(use_vec_x):
                                        if n8 == 0:
                                            _stage1_group1(acc_arena, ub_acc, base1, w1, bufs, flags, ub_free,
                                                           first_complete, first1, reuse1, ncol_tail,
                                                           xoff_tail, 128, 512, p, p.s1_l0, drained, acc_free,
                                                           chunk_flags, x_rdy_f, x_free_f)
                                        else:
                                            _stage1_group1(acc_arena, ub_acc, base1, w1, bufs, flags, ub_free,
                                                           first_complete, first1, reuse1, ncol_tail,
                                                           xoff_tail, 128, 512, p, p.s1_l0, drained, acc_free, chunk_flags)
                                    else:
                                        _stage1_group1(acc_arena, ub_acc, base1, w1, bufs, flags, ub_free,
                                                       first_complete, first1, reuse1, ncol_tail,
                                                       xoff_tail, 128, 512, p, p.s1_l0, drained, acc_free, chunk_flags)
                                else:
                                    if gs1 == 3:
                                        if tla.const_expr(p.split_n1):
                                            _stage1_group2(acc_arena, ub_acc, base1, w1, bufs, flags, ub_free,
                                                           first_complete, first1, reuse1,
                                                           ncol_tail, ncol_tail + 256,
                                                           xoff_tail, xoff_tail, 96, 256, p, 4,
                                                           drained, acc_free, chunk_flags)
                                        elif tla.const_expr(use_vec_x):
                                            if n8 == 0:
                                                _stage1_group1(acc_arena, ub_acc, base1, w1, bufs, flags, ub_free,
                                                               first_complete, first1, reuse1, ncol_tail,
                                                               xoff_tail, 96, 512, p, p.s1_l0, drained, acc_free,
                                                               chunk_flags, x_rdy_f, x_free_f)
                                            else:
                                                _stage1_group1(acc_arena, ub_acc, base1, w1, bufs, flags, ub_free,
                                                               first_complete, first1, reuse1, ncol_tail,
                                                               xoff_tail, 96, 512, p, p.s1_l0, drained, acc_free, chunk_flags)
                                        else:
                                            _stage1_group1(acc_arena, ub_acc, base1, w1, bufs, flags, ub_free,
                                                           first_complete, first1, reuse1, ncol_tail,
                                                           xoff_tail, 96, 512, p, p.s1_l0, drained, acc_free, chunk_flags)
                                    else:
                                        if gs1 == 2:
                                            if tla.const_expr(use_vec_x):
                                                if n8 == 0:
                                                    _stage1_group1(acc_arena, ub_acc, base1, w1, bufs, flags, ub_free,
                                                                   first_complete, first1, reuse1, ncol_tail,
                                                                   xoff_tail, 64, 512, p, p.s1_l0, drained, acc_free,
                                                                   chunk_flags, x_rdy_f, x_free_f)
                                                else:
                                                    _stage1_group1(acc_arena, ub_acc, base1, w1, bufs, flags, ub_free,
                                                                   first_complete, first1, reuse1, ncol_tail,
                                                                   xoff_tail, 64, 512, p, p.s1_l0, drained, acc_free, chunk_flags)
                                            else:
                                                _stage1_group1(acc_arena, ub_acc, base1, w1, bufs, flags, ub_free,
                                                               first_complete, first1, reuse1, ncol_tail,
                                                               xoff_tail, 64, 512, p, p.s1_l0, drained, acc_free, chunk_flags)
                                        else:
                                            if tla.const_expr(use_vec_x):
                                                if n8 == 0:
                                                    _stage1_group1(acc_arena, ub_acc, base1, w1, bufs, flags, ub_free,
                                                                   first_complete, first1, reuse1, ncol_tail,
                                                                   xoff_tail, 32, 512, p, p.s1_l0, drained, acc_free,
                                                                   chunk_flags, x_rdy_f, x_free_f)
                                                else:
                                                    _stage1_group1(acc_arena, ub_acc, base1, w1, bufs, flags, ub_free,
                                                                   first_complete, first1, reuse1, ncol_tail,
                                                                   xoff_tail, 32, 512, p, p.s1_l0, drained, acc_free, chunk_flags)
                                            else:
                                                _stage1_group1(acc_arena, ub_acc, base1, w1, bufs, flags, ub_free,
                                                               first_complete, first1, reuse1, ncol_tail,
                                                               xoff_tail, 32, 512, p, p.s1_l0, drained, acc_free, chunk_flags)
            if tla.const_expr(p.htrace):
                tla.set_flag(tr_m2)
                tla.set_flag(tr_m1)
                tla.set_flag(tr_cb)
                tla.set_flag(tr_fx)
                tla.wait_flag(tr_m2)
                h1 = tla.arch.get_system_cycle()
                tla.wait_flag(tr_m1)
                h2 = tla.arch.get_system_cycle()
                tla.wait_flag(tr_cb)
                h3 = tla.arch.get_system_cycle()
                tla.wait_flag(tr_fx)
                h4 = tla.arch.get_system_cycle()
            if tla.const_expr(p.trace):
                tla.pipe_barrier(tla.pipes.ALL)
                tla.print("T1 {}", tla.Int32(tla.arch.get_system_cycle()))
            if tla.const_expr(p.trace):
                tla.pipe_barrier(tla.pipes.ALL)
                tla.print("T2 {}", tla.Int32(tla.arch.get_system_cycle()))
            last_gs1 = tla.as_numeric(8)
            if rem8 > 0:
                last_gs1 = rem8
            last_pair = last_gs1 >= 5
            out_units = total_units if (p.probe_stage == 0 or p.probe_stage == 7) else 0
            if fast_cube != 0:
                out_units = tla.as_numeric(0)
            for u2 in tla.range(0, out_units):
                rb2 = u2 * 256
                gs2 = tla.as_numeric(8)
                if u2 >= n8:
                    gs2 = rem8
                first2 = u2 == 0
                pair_rows2 = gs2 >= 5
                if gs2 == 8:
                    _stage2_group(acc_arena, out, yq, ysc, w2, s2, bufs, flags, (ready_y,),
                                  first_complete, first2, rb2, c2, n2, k2, p.k2, p.s2_inner,
                                  l1_256, acc_free, 256, row_count, p.pack_pad2, p.preload2, p.y_zn, p.stage2_panels, p.skip_out, p.no_a_scales, p.cache_head2, p.skip_av1, p.out_split, p.wave_y, last_pair, wave_ready, p.resident_a_scales2, pair_rows2, wave_global, p.resident_scales, p.w2_nz, p.dim, p.bypass_weights2, p.bypass_scales2)
                else:
                    if gs2 == 7:
                        _stage2_group(acc_arena, out, yq, ysc, w2, s2, bufs, flags, (ready_y,),
                                      first_complete, first2, rb2, c2, n2, k2, p.k2, p.s2_inner,
                                      l1_224, acc_free, 224, row_count, p.pack_pad2, p.preload2, p.y_zn, p.stage2_panels, p.skip_out, p.no_a_scales, p.cache_head2, p.skip_av1, p.out_split, p.wave_y, last_pair, wave_ready, p.resident_a_scales2, pair_rows2, wave_global, p.resident_scales, p.w2_nz, p.dim, p.bypass_weights2, p.bypass_scales2)
                    else:
                        if gs2 == 6:
                            _stage2_group(acc_arena, out, yq, ysc, w2, s2, bufs, flags, (ready_y,),
                                          first_complete, first2, rb2, c2, n2, k2, p.k2, p.s2_inner,
                                          l1_192, acc_free, 192, row_count, p.pack_pad2, p.preload2, p.y_zn, p.stage2_panels, p.skip_out, p.no_a_scales, p.cache_head2, p.skip_av1, p.out_split, p.wave_y, last_pair, wave_ready, p.resident_a_scales2, pair_rows2, wave_global, p.resident_scales, p.w2_nz, p.dim, p.bypass_weights2, p.bypass_scales2)
                        else:
                            if gs2 == 5:
                                _stage2_group(acc_arena, out, yq, ysc, w2, s2, bufs, flags, (ready_y,),
                                              first_complete, first2, rb2, c2, n2, k2, p.k2, p.s2_inner,
                                              l1_160, acc_free, 160, row_count, p.pack_pad2, p.preload2, p.y_zn, p.stage2_panels, p.skip_out, p.no_a_scales, p.cache_head2, p.skip_av1, p.out_split, p.wave_y, last_pair, wave_ready, p.resident_a_scales2, pair_rows2, wave_global, p.resident_scales, p.w2_nz, p.dim, p.bypass_weights2, p.bypass_scales2)
                            else:
                                if gs2 == 4:
                                    _stage2_group(acc_arena, out, yq, ysc, w2, s2, bufs, flags, (ready_y,),
                                                  first_complete, first2, rb2, c2, n2, k2, p.k2, p.s2_inner,
                                                  l1_128, acc_free, 128, row_count, p.pack_pad2, p.preload2, p.y_zn, p.stage2_panels, p.skip_out, p.no_a_scales, p.cache_head2, p.skip_av1, p.out_split, p.wave_y, last_pair, wave_ready, p.resident_a_scales2, pair_rows2, wave_global, p.resident_scales, p.w2_nz, p.dim, p.bypass_weights2, p.bypass_scales2)
                                else:
                                    if gs2 == 3:
                                        _stage2_group(acc_arena, out, yq, ysc, w2, s2, bufs, flags, (ready_y,),
                                                      first_complete, first2, rb2, c2, n2, k2, p.k2, p.s2_inner,
                                                      l1_96, acc_free, 96, row_count, p.pack_pad2, p.preload2, p.y_zn, p.stage2_panels, p.skip_out, p.no_a_scales, p.cache_head2, p.skip_av1, p.out_split, p.wave_y, last_pair, wave_ready, p.resident_a_scales2, pair_rows2, wave_global, p.resident_scales, p.w2_nz, p.dim, p.bypass_weights2, p.bypass_scales2)
                                    else:
                                        if gs2 == 2:
                                            _stage2_group(acc_arena, out, yq, ysc, w2, s2, bufs, flags, (ready_y,),
                                                          first_complete, first2, rb2, c2, n2, k2, p.k2, p.s2_inner,
                                                          l1_64, acc_free, 64, row_count, p.pack_pad2, p.preload2, p.y_zn, p.stage2_panels, p.skip_out, p.no_a_scales, p.cache_head2, p.skip_av1, p.out_split, p.wave_y, last_pair, wave_ready, p.resident_a_scales2, pair_rows2, wave_global, p.resident_scales, p.w2_nz, p.dim, p.bypass_weights2, p.bypass_scales2)
                                        else:
                                            _stage2_group(acc_arena, out, yq, ysc, w2, s2, bufs, flags, (ready_y,),
                                                          first_complete, first2, rb2, c2, n2, k2, p.k2, p.s2_inner,
                                                          l1_32, acc_free, 32, row_count, p.pack_pad2, p.preload2, p.y_zn, p.stage2_panels, p.skip_out, p.no_a_scales, p.cache_head2, p.skip_av1, p.out_split, p.wave_y, last_pair, wave_ready, p.resident_a_scales2, pair_rows2, wave_global, p.resident_scales, p.w2_nz, p.dim, p.bypass_weights2, p.bypass_scales2)
                tla.set_flag(acc_free)
            if tla.const_expr(p.htrace):
                tla.set_flag(tr_m2)
                tla.set_flag(tr_m1)
                tla.set_flag(tr_cb)
                tla.set_flag(tr_fx)
                tla.wait_flag(tr_m2)
                h5 = tla.arch.get_system_cycle()
                tla.wait_flag(tr_m1)
                h6 = tla.arch.get_system_cycle()
                tla.wait_flag(tr_cb)
                h7 = tla.arch.get_system_cycle()
                tla.wait_flag(tr_fx)
                h8 = tla.arch.get_system_cycle()
                if tla.const_expr(p.trace):
                    tla.print("HT {} {} {} {} {} {} {} {}",
                              tla.Int32(h1 - h0), tla.Int32(h2 - h0),
                              tla.Int32(h3 - h0), tla.Int32(h4 - h0),
                              tla.Int32(h5 - h0), tla.Int32(h6 - h0),
                              tla.Int32(h7 - h0), tla.Int32(h8 - h0))
            if tla.const_expr(p.trace):
                tla.pipe_barrier(tla.pipes.ALL)
                tla.print("T3 {}", tla.Int32(tla.arch.get_system_cycle()))
            tla.wait_flag(acc_free)


@tla.jit
def _output_coords(i, widths: tla.Constexpr[tuple], p: tla.Constexpr[Tiles]):
    if tla.const_expr(p.local_x and p.m == 1):
        wide, middle, narrow = widths
        lead = i * wide
        mid = 8 * wide + (i - 8) * middle
        tail = 8 * (wide + middle) + (i - 16) * narrow
        c = lead if i < 8 else (mid if i < 16 else tail)
        kind = 0 if i < 8 else (1 if i < 16 else 2)
    elif tla.const_expr(p.balanced_large):
        narrow, middle, wide = widths
        c = i * wide
        kind = tla.as_numeric(2)
        if i >= 4:
            c = 4 * wide + (i - 4) * middle
            kind = tla.as_numeric(1)
        if i >= 12:
            c = 4 * wide + 8 * middle + (i - 12) * narrow
            kind = tla.as_numeric(0)
        if i >= 16:
            c = 4 * wide + 8 * middle + 4 * narrow + (i - 16) * wide
            kind = tla.as_numeric(2)
    elif tla.const_expr(p.early_w2):
        c = i * 160
        kind = tla.as_numeric(0)
        if i >= 12:
            c = 1920 + (i - 12) * 192
            kind = tla.as_numeric(1)
        if i >= 20:
            c = 3456 + (i - 20) * 208
            kind = tla.as_numeric(2)
    elif tla.const_expr(p.large_m_prefix):
        short, wide = widths
        extra = (p.dim - 24 * short - 4 * wide) // (wide - short)
        extra_tiles = i if i < extra else extra
        front = i * short + extra_tiles * (wide - short)
        c = front if i < 24 else p.dim - 4 * wide + (i - 24) * wide
        kind = 1 if i < extra or i >= 24 else 0
    elif tla.const_expr(p.row_pipeline and not p.row_pipeline_32):
        wide, short, middle = widths
        kind = 0 if i < 4 else (1 if i < 8 else 2)
        c = (i * wide if i < 4 else
             4 * wide + (i - 4) * short if i < 8 else
             4 * wide + 4 * short + (i - 8) * middle)
    elif tla.const_expr(p.overlap_projections):
        # Cores with a first-projection tail take fewer output columns.
        c = i * widths[0] if i < 4 else 4 * widths[0] + (i - 4) * widths[1]
        kind = 0 if i < 4 else 1
    elif tla.const_expr(p.balance_first):
        front = i * widths[0]
        middle = 16 * widths[0] + (i - 16) * widths[1]
        tail_width = widths[0] if len(widths) == 2 else widths[2]
        tail_kind = 0 if len(widths) == 2 else 2
        back = 16 * widths[0] + 8 * widths[1] + (i - 24) * tail_width
        c = front if i < 16 else (middle if i < 24 else back)
        kind = 0 if i < 16 else (1 if i < 24 else tail_kind)
    else:
        c = i * widths[0]
        kind = 1 if len(widths) == 2 and c + widths[0] > p.dim else 0
    return c, kind


@tla.jit
def _project_out(acc, out, a, sa, w, s, bufs, flags, ready, complete, first, r, c, valid,
                 m: tla.Constexpr[int], n: tla.Constexpr[int], k: tla.Constexpr[int],
                 panel: tla.Constexpr[int], inner: tla.Constexpr[int], l0_slots: tla.Constexpr[int],
                 resident_scales: tla.Constexpr[bool], resident_a: tla.Constexpr[bool],
                 l1_slots: tla.Constexpr[int], prefix_k: tla.Constexpr[int],
                 preload_weights: tla.Constexpr[bool], bypass_weights: tla.Constexpr[bool],
                 seeded: tla.Constexpr[int], wait_for_rows: tla.Constexpr[bool] = False,
                 cached_scales=False, retain_weights: tla.Constexpr[bool] = False,
                 fill_retained: tla.Constexpr[bool] = False,
                 packed_a: tla.Constexpr[bool] = False, acc_free=None,
                 acc_free_next=None, acc_slot=0,
                 m_paired: tla.Constexpr[int] = 0, inner_paired: tla.Constexpr[int] = 0,
                 l0_slots_paired: tla.Constexpr[int] = 0,
                 l1_slots_paired: tla.Constexpr[int] = 0, paired=False,
                 packed_weights: tla.Constexpr[bool] = False,
                 bypass_scales: tla.Constexpr[bool] = False,
                 pack_pad: tla.Constexpr[int] = 0,
                 cache_tail: tla.Constexpr[int] = 0,
                 bypass_out: tla.Constexpr[bool] = False,
                 panel_a: tla.Constexpr[bool] = False, a_panel_rows=0,
                 w2_nz: tla.Constexpr[bool] = False, w2_cols: tla.Constexpr[int] = 0):
    if tla.const_expr(m_paired):
        if paired:
            _project_out_tile(acc, out, a, sa, w, s, bufs, flags, ready, complete, first,
                              r, c, valid, m_paired, n, k, panel, inner_paired,
                              l0_slots_paired, resident_scales, resident_a,
                              l1_slots_paired, prefix_k, preload_weights, bypass_weights,
                              seeded, wait_for_rows, cached_scales, retain_weights,
                              fill_retained, packed_a, acc_free, acc_free_next, acc_slot,
                              packed_weights=packed_weights, bypass_scales=bypass_scales,
                              pack_pad=pack_pad, cache_tail=cache_tail, bypass_out=bypass_out,
                              panel_a=panel_a, a_panel_rows=a_panel_rows,
                              w2_nz=w2_nz, w2_cols=w2_cols)
        else:
            _project_out_tile(acc, out, a, sa, w, s, bufs, flags, ready, complete, first,
                              r, c, valid, m, n, k, panel, inner, l0_slots,
                              resident_scales, resident_a, l1_slots, prefix_k,
                              preload_weights, bypass_weights, seeded, wait_for_rows,
                              cached_scales, retain_weights, fill_retained, packed_a,
                              acc_free, acc_free_next, acc_slot,
                              packed_weights=packed_weights, bypass_scales=bypass_scales,
                              pack_pad=pack_pad, cache_tail=cache_tail, bypass_out=bypass_out,
                              panel_a=panel_a, a_panel_rows=a_panel_rows,
                              w2_nz=w2_nz, w2_cols=w2_cols)
    else:
        _project_out_tile(acc, out, a, sa, w, s, bufs, flags, ready, complete, first,
                          r, c, valid, m, n, k, panel, inner, l0_slots,
                          resident_scales, resident_a, l1_slots, prefix_k,
                          preload_weights, bypass_weights, seeded, wait_for_rows,
                          cached_scales, retain_weights, fill_retained, packed_a,
                          acc_free, acc_free_next, acc_slot,
                          packed_weights=packed_weights, bypass_scales=bypass_scales,
                          pack_pad=pack_pad, cache_tail=cache_tail, bypass_out=bypass_out,
                          panel_a=panel_a, a_panel_rows=a_panel_rows,
                          w2_nz=w2_nz, w2_cols=w2_cols)


@tla.jit
def _project_out_tile(acc, out, a, sa, w, s, bufs, flags, ready, complete, first, r, c, valid,
                      m: tla.Constexpr[int], n: tla.Constexpr[int], k: tla.Constexpr[int],
                      panel: tla.Constexpr[int], inner: tla.Constexpr[int], l0_slots: tla.Constexpr[int],
                      resident_scales: tla.Constexpr[bool], resident_a: tla.Constexpr[bool],
                      l1_slots: tla.Constexpr[int], prefix_k: tla.Constexpr[int],
                      preload_weights: tla.Constexpr[bool], bypass_weights: tla.Constexpr[bool],
                      seeded: tla.Constexpr[int], wait_for_rows: tla.Constexpr[bool] = False,
                      cached_scales=False, retain_weights: tla.Constexpr[bool] = False,
                      fill_retained: tla.Constexpr[bool] = False,
                      packed_a: tla.Constexpr[bool] = False, acc_free=None,
                      acc_free_next=None, acc_slot=0,
                      packed_weights: tla.Constexpr[bool] = False,
                      bypass_scales: tla.Constexpr[bool] = False,
                      pack_pad: tla.Constexpr[int] = 0,
                      cache_tail: tla.Constexpr[int] = 0,
                      bypass_out: tla.Constexpr[bool] = False,
                      panel_a: tla.Constexpr[bool] = False, a_panel_rows=0,
                      preload_limit: tla.Constexpr[int] = 0,
                      y_zn: tla.Constexpr[bool] = False,
                      panel_limit: tla.Constexpr[int] = 0,
                      skip_out: tla.Constexpr[bool] = False,
                      a_scales: tla.Constexpr[bool] = True,
                      cache_head: tla.Constexpr[int] = 0,
                      skip_av: tla.Constexpr[bool] = False,
                      out_split: tla.Constexpr[int] = 1,
                      wave_mode: tla.Constexpr[bool] = False, wave_pair=False, wave_flags=(),
                      pair_rows=False, wave_glob=(), row_base=0,
                      w2_nz: tla.Constexpr[bool] = False,
                      w2_cols: tla.Constexpr[int] = 0):
    result = _tile(acc, m, n, tla.arch.L0Clayout)
    if tla.const_expr(retain_weights):
        used = _l1_bytes(m, n, k, panel, resident_scales, resident_a, l1_slots)
        retained_panels = min(l1_slots, (L1_BYTES - used) // (n * panel))
    else:
        retained_panels = 0
    warm_panels = max(l1_slots, retained_panels) if preload_weights else 2
    if tla.const_expr(prefix_k > 0 and 80 <= m <= 144):
        warm_panels = 5 if m == 80 else 4
    if tla.const_expr(preload_limit > 0):
        warm_panels = min(warm_panels, preload_limit)
    if tla.const_expr(w2_nz):
        b_ptr = w.ptr
    else:
        b_ptr = w.ptr + ((c // n) * (n * k + pack_pad) if packed_weights else c * k)
    _mx_gemm(result, a, sa, b_ptr, s.ptr + c * k // MX,
             bufs, flags, ready, first, m, n, k, k, panel, inner, l0_slots,
             resident_scales, m != 1, resident_a, l1_slots, prefix_k, (), preload_weights,
             bypass_weights, (), seeded=seeded, wait_for_rows=wait_for_rows, cached_scales=cached_scales,
             retained_panels=retained_panels, fill_retained=fill_retained, packed_a=packed_a,
              preload_limit=warm_panels, acc_free=acc_free,
              acc_free_next=acc_free_next, acc_slot=acc_slot,
              packed_weights=packed_weights, bypass_scales=bypass_scales,
              cache_tail=cache_tail, panel_a=panel_a, a_panel_rows=a_panel_rows,
              y_zn=y_zn, panel_limit=panel_limit, a_scales=a_scales,
              cache_head=cache_head, skip_av=skip_av,
              wave_mode=wave_mode, wave_pair=wave_pair, wave_flags=wave_flags,
              pair_rows=pair_rows, wave_glob=wave_glob, row_base=row_base,
              w2_nz=w2_nz, w_col=c, w_cols=w2_cols)
    if tla.const_expr(m == 1):
        tla.set_flag(complete)
        tla.wait_flag(complete)
    if tla.const_expr(not skip_out):
        if tla.const_expr(out_split > 1):
            cr = m // out_split
            for ci in tla.range_constexpr(out_split):
                off = ci * cr
                if valid > off:
                    tla.copy(_sub(out, r + off, c, cr, n), _sub(result, off, 0, cr, n),
                             tla.params.CopyL0C2DstParams(
                                 unit_flag=(3 if ci == 0 else 0) if m != 1 else 0),
                             cache_policy=tla.params.CachePolicy.DISABLE if bypass_out else None)
        elif valid > 0:
            tla.copy(_sub(out, r, c, valid, n), _sub(result, 0, 0, valid, n),
                     tla.params.CopyL0C2DstParams(unit_flag=0 if m == 1 else 3),
                     cache_policy=tla.params.CachePolicy.DISABLE if bypass_out else None)


@lru_cache(maxsize=16)
def _cores(device):
    return int(torch_npu.npu.get_device_properties(device).cube_core_num)


def _l0_ab_slots(m, n, l0k):
    """Depth of the stage-1 L0 AB ring: 2 lets MMAD overlap the L1→L0 copies."""
    padded = (m + 15) // 16 * 16
    return min(2, L0_AB_BYTES // (2 * padded * l0k), L0_AB_BYTES // (2 * n * l0k))


def _stage_makespan_us(m, n1, n2, m_tiles, groups, cores):
    """Modeled per-core makespan of both stages in microseconds.

    Stage-1 tiles are a full K1 row slab; stage-2 tiles cover the same rows over
    the flattened group columns. Each phase is bounded by the slowest core, so
    both tile counts are rounded up to whole `cores` waves. Once the cube is fed
    fast enough the GM stream becomes the limit, so the per-core MTE2 traffic is
    modeled as well: the two pipes overlap, with the shorter one credited at 30%.
    """
    k2 = groups * N1
    tasks1 = m_tiles * groups * (-(-N1 // n1))
    tasks2 = m_tiles * (-(-N2 // n2))
    waves1 = -(-tasks1 // cores)
    waves2 = -(-tasks2 // cores)
    cube_s = (waves1 * m * n1 * K1 / (BF16_MAC_PER_S / cores)
              + waves2 * m * n2 * k2 / (FP8_MAC_PER_S / cores))
    # A is x (BF16), B is WoA (BF16) for stage-1 and the quantised slab plus the
    # WoB tile for stage-2; the output is written once per padded row. Only the
    # cores that own a tile in a phase issue its traffic, so a phase with fewer
    # tiles than cores streams slower.
    bytes1 = tasks1 * (m + n1) * K1 * 2
    bytes2 = tasks2 * (m + n2) * k2 + m_tiles * m * N2 * 2
    mem_s = (bytes1 / (min(cores, tasks1) * MTE2_BYTES_PER_S)
             + bytes2 / (min(cores, tasks2) * MTE2_BYTES_PER_S))
    cost = max(cube_s, mem_s) + 0.3 * min(cube_s, mem_s)
    # Break equal-cost ties towards fewer, larger tiles (less per-tile overhead).
    return cost * 1e6 + 1e-4 * (tasks1 + tasks2)


def _balanced_tiles(t, groups, cores, m, m_tiles, n1, n2):
    """Pick the row slabs and column tiles that quantise best on `cores`.

    The natural split (one row cap, 160-wide columns) leaves whole extra waves in
    one of the two phases. Enumerate the legal (slabs, n1, n2) grid and keep the
    split with the smallest cube makespan; only switch when it wins by 3%.
    """
    baseline = _stage_makespan_us(m, n1, n2, m_tiles, groups, cores)
    best = (m, m_tiles, n1, n2)
    best_cost = baseline
    for slabs in range(1, 9):
        if slabs * 256 < t:
            continue
        rows = -(-t // (32 * slabs)) * 32
        if rows < 16 or rows > 256:
            continue
        for cand_n1 in (128, 160, 192, 256):
            for cand_n2 in (128, 160, 192, 256):
                if rows * max(cand_n1, cand_n2) > L0C_ELEMENTS:
                    continue
                cost = _stage_makespan_us(rows, cand_n1, cand_n2, slabs, groups, cores)
                if cost < best_cost - 1e-9:
                    best_cost = cost
                    best = (rows, slabs, cand_n1, cand_n2)
    if best_cost < baseline * 0.97:
        return best
    return m, m_tiles, n1, n2


@lru_cache(maxsize=32)
def _fixed_tiles(groups, cores, dim):
    """One token-count-agnostic schedule for every grouping.

    Every extent here is fixed by ``(groups, cores, dim)``; the kernel takes the
    row slab count at launch and masks the tail slab, so the token count never
    picks a binary. Both projections cover two row slabs per tile, and the last
    tile of an odd slab count falls back to a single slab. One and two groups
    use a 96-row slab: their W1/W2 stay in L2, so the grid the tiles form on the
    cores decides the makespan, and 96 rows makes the two-slab tiles fill whole
    waves where 128 leaves half a wave idle. Their W1 stays in L2 either way, so
    the first projection pairs too. Eight groups read 64 MiB of W1 per pass and
    keep the 128-row slab, whose deeper K ring is what keeps that stream fed;
    wider groupings also use the 96-row slab so the K panel ring fits in L1.
    """
    if groups > 8:
        if cores == 32 and dim % 224 == 0 and dim // 224 == 32:
            # Wide groupings on 32 cubes: a fixed 32-row unit plus runtime
            # 3/4/6-unit row grouping keeps every token count within one unit.
            n1, n2 = 512, 224
            k2 = groups * N1
            return Tiles(32, 32, 1, groups, n1, n2, 128, 256, 32, 8, 2,
                         x_slabs=4, resident_scales=True, resident_a_scales1=True,
                         resident_a_scales2=True, l1_slots1=4, l1_slots2=8,
                         l0k2=64, paired_quant=True, group_major_x=True,
                         dyn_rows=True, row_minor=False, row_pair=False,
                         row_pair_out=False, dim=dim, bypass_weights1=True,
                         bypass_weights2=True, bypass_input1=False, bypass_scales2=True,
                         packed_weights1=False, packed_weights2=False,
                         pack_pad=0, pack_pad2=0,
                         packed_y=False, panel_y=True, preload_output2=False,
                         x_gate=False, grouped32=True, y_zn=False, bypass_out=True,
                         fix_chunks=4, w1_copy_splits=4, wave_y=False, vec_x_s1=True,
                         w1_row_zn=True, p128_lf=True)
        # Wider groupings stream larger weights: pack them into nZ panels, use
        # the widest first projection tile that fits one L0C, and keep the first
        # weight stream out of L2 so the reused activations stay cached.
        n1 = 512
        n2 = 224 if (cores > 28 and dim % 224 == 0) else 256
        slab = 96
        k2 = groups * N1
        # A 128-wide W2 panel keeps a deeper L1 ring on the paired output tile
        # and, with a 64-deep L0 step, still double buffers L0A/L0B.
        panel2 = 128
        l0k2 = 64
        l1_slots2 = 8
        resident_a_scales2 = True
        while l1_slots2 > 2 and _l1_bytes(
                slab, n2, k2, panel2, True, resident_a_scales2, l1_slots2) > L1_BYTES:
            l1_slots2 -= 1
        if _l1_bytes(slab, n2, k2, panel2, True, resident_a_scales2, l1_slots2) > L1_BYTES:
            resident_a_scales2 = False
        return Tiles(slab, slab, 1, groups, n1, n2, 128, panel2, 32, 8, 2,
                     x_slabs=4, resident_a_scales1=True, resident_a_scales2=resident_a_scales2,
                     l1_slots1=3, l1_slots2=l1_slots2, l0k2=l0k2,
                     paired_quant=True, group_major_x=True,
                     dyn_rows=True, row_minor=False, row_pair=False,
                     row_pair_out=True, dim=dim, bypass_weights1=False,
                     bypass_weights2=True, bypass_input1=True, bypass_scales2=True,
                     packed_weights1=False, packed_weights2=False,
                     pack_pad2=0,
                     packed_y=False, panel_y=True, preload_output2=True,
                     x_gate=False)
    n1 = 160 if (groups == 1 and cores <= 28) else 256
    if groups == 2:
        n2 = 224
    elif groups == 8:
        n2 = 160
    else:
        n2 = 256
    slab = 128 if groups == 8 else 96
    k2 = groups * N1
    l1_slots2 = 4
    resident_a_scales2 = True
    while l1_slots2 > 2 and _l1_bytes(
            slab, n2, k2, 256, True, resident_a_scales2, l1_slots2) > L1_BYTES:
        l1_slots2 -= 1
    if _l1_bytes(slab, n2, k2, 256, True, resident_a_scales2, l1_slots2) > L1_BYTES:
        resident_a_scales2 = False
    return Tiles(slab, slab, 1, groups, n1, n2, 128, 256, 64, 8, 2,
                 x_slabs=4, resident_a_scales1=True, resident_a_scales2=resident_a_scales2,
                 l1_slots1=4, l1_slots2=l1_slots2, paired_quant=True, group_major_x=True,
                 dyn_rows=True, row_minor=False, row_pair=True,
                 row_pair_out=True, dim=dim)


@lru_cache(maxsize=128)
def _tiles(t, groups, cores, dim=N2):
    return _fixed_tiles(groups, cores, dim)


@lru_cache(maxsize=128)
def _specialised_tiles(t, groups, cores):
    group8_on_32 = groups == 8 and cores == 32
    bypass_raw_x = groups == 8 and (
        (cores in (28, 32) and 128 <= t <= 512) or (cores == 28 and 65 <= t <= 128)
        or (cores == 32 and t >= 528)
    )
    short_bands = (1, 3, 4) if 1 < t <= 16 else ((2, 6) if 16 < t <= 32 else ())
    if group8_on_32 and t == 1:
        return Tiles(1, 1, 1, groups, 256, 160, 512, 256, 64, 1, 2,
                     x_slabs=1, l1_slots2=4)
    if group8_on_32 and short_bands:
        m = (t + 15) // 16 * 16
        rope_rows, rope_heads = (1, 4) if m == 16 else (2, 3)
        return Tiles(m, m, 1, groups, 256, 160, 256, 256, 128, rope_rows, rope_heads,
                     x_slabs=len(short_bands), l1_slots1=4, l1_slots2=4, group_prefix_32=True,
                     prefix_bands=short_bands, suffix_bands=short_bands,
                     paired_quant=t == 32)
    if groups == 8 and cores == 28 and t == 1:
        bands = (2, 2, 4)
        return Tiles(1, 1, 1, groups, 352, 208, 256, 256, 64, 1, 2,
                     x_slabs=len(bands), balance_first=True, resident_a_scales1=True,
                     resident_a_scales2=True, l1_slots1=3, l1_slots2=5,
                     prefix_bands=bands, suffix_bands=bands, local_x=True)
    if groups == 8 and cores == 28 and 2 <= t <= 32:
        # The activation tile stays in each Cube's own L1.
        local_m = 16 if t <= 16 else 32
        bands = (2, 2, 4) if local_m == 16 else (2, 2, 2, 2)
        return Tiles(local_m, local_m, 1, groups, 352, 192, 256, 256, 64, 1, 2,
                     x_slabs=len(bands), balance_first=True, resident_a_scales1=True,
                     l1_slots1=4 if local_m == 16 else 3, l1_slots2=4,
                     prefix_bands=bands, suffix_bands=bands, local_x=True)
    if groups == 8 and cores == 28 and t <= 176:
        # The widest first projection tile reaches the L0C limit above M=176.
        m = (t + 15) // 16 * 16
        middle_rows = 65 <= t <= 112
        # Queue four shorter W1 panels before waiting for the first input band.
        panel1 = 512 if m <= 112 and not middle_rows else 256
        panel2 = 256
        l1_slots2 = 4
        rope_rows = 1 if t <= 16 else (2 if t <= 32 or 48 <= t <= 144 else 4)
        if 60 <= t <= 128:
            rope_rows = 4
        rope_heads = 3 if 16 < t <= 32 else 4
        # Warm the first projection with a short K band while quantization continues.
        x_slabs = len(short_bands) if short_bands else 2
        if short_bands:
            panel1 = 256
        l1_slots1 = 4 if short_bands or middle_rows else 2
        resident_a_scales1 = m > 32 and _l1_bytes_bf16(m, 352, K1, panel1, True, True, l1_slots1) <= L1_BYTES
        resident_a_scales2 = m > 32 and _l1_bytes(m, 192, groups * N1, panel2, True, True, l1_slots2) <= L1_BYTES
        if 144 <= m <= 176 and panel1 == 256:
            if _l1_bytes_bf16(m, 352, K1, panel1, True, resident_a_scales1, 3) <= L1_BYTES:
                l1_slots1 = 3
        if 32 <= m <= 64 or m == 128:
            # These tiles have room to retain more of W1 and W2's K panels.
            panel1 = 256
            l1_slots1 = 3 if m == 128 else 4
            l1_slots2 = 5
            resident_a_scales1 = _l1_bytes_bf16(m, 352, K1, panel1, True, True, l1_slots1) <= L1_BYTES
            resident_a_scales2 = _l1_bytes(m, 192, groups * N1, panel2, True, True, l1_slots2) <= L1_BYTES
        if middle_rows:
            # Hold more W2 K panels when the padded rows leave room.
            l1_slots2 = 6
            while _l1_bytes(m, 192, groups * N1, panel2, True, True, l1_slots2) > L1_BYTES:
                l1_slots2 -= 1
            resident_a_scales2 = True
        if 129 <= t <= 144 and _l1_bytes(m, 192, groups * N1, panel2, True, True, 5) <= L1_BYTES:
            l1_slots2 = 5
            resident_a_scales2 = True
        if middle_rows and m == 112:
            # Three W1 panels leave room for the complete activation scales.
            l1_slots1 = 3
            resident_a_scales1 = True
        return Tiles(m, m, 1, groups, 352, 192, panel1, panel2,
                     64, rope_rows, rope_heads, x_slabs=x_slabs, balance_first=True,
                     resident_a_scales1=resident_a_scales1, resident_a_scales2=resident_a_scales2,
                     l1_slots1=l1_slots1, l1_slots2=l1_slots2, prefix_bands=short_bands,
                     suffix_bands=short_bands, bypass_raw_x=bypass_raw_x,
                     paired_quant=m >= 96 or middle_rows,
                     early_input_groups=3 if 48 <= t <= 64 or 113 <= t <= 144 else 0,
                     group_major_x=48 <= t <= 64 or t >= 113)
    overlap_projections = groups == 8 and cores == 28 and 176 < t <= 224
    large_m_prefix = groups == 8 and cores == 28 and 240 < t <= 336
    early_w2 = large_m_prefix and t <= 256
    balanced_large = large_m_prefix and (256 < t <= 272 or 304 < t <= 320)
    row_pipeline = groups == 8 and (
        (cores == 28 and 336 < t <= 512)
        or (cores == 32 and t >= 256)
    )
    wide_rows = row_pipeline and cores == 28
    pipeline_epilogue = groups == 1 and cores == 32 and t >= 1024
    n1 = 128 if pipeline_epilogue else 160
    if overlap_projections:
        n1 = 320 if t <= 192 else 288
    elif large_m_prefix:
        n1 = 256 if early_w2 else (160 if balanced_large else 192)
    elif wide_rows:
        n1 = 256
    elif groups == 8 and cores == 32:
        # Keep one first-projection tile per Cube per row slab for long rows.
        n1 = 256
    n2 = 128 if pipeline_epilogue else (256 if wide_rows else (192 if cores <= 28 else 160))
    if early_w2:
        n2 = 208
    elif large_m_prefix and not balanced_large and 256 < t <= 288:
        n2 = 224
    row_cap = 256 if pipeline_epilogue else (224 if (group8_on_32 and 528 <= t <= 672) else (128 if (group8_on_32 and t == 256) else min(336, (L0C_ELEMENTS // max(n1, n2) // 16) * 16)))
    m_tiles = (t + row_cap - 1) // row_cap
    m = ((t + 16 * m_tiles - 1) // (16 * m_tiles)) * 16
    if groups <= 2 and t >= 256 and not row_pipeline:
        # Both stages run over the same row slabs, so quantise them on the core
        # count together. The pipelined-epilogue split is just another candidate
        # and loses when it leaves a partial wave in either phase.
        balanced = _balanced_tiles(t, groups, cores, m, m_tiles, n1, n2)
        if balanced != (m, m_tiles, n1, n2):
            m, m_tiles, n1, n2 = balanced
            pipeline_epilogue = False
    long_32 = group8_on_32 and t > 512
    panel1 = 256 if large_m_prefix or row_pipeline or long_32 else (1024 if m <= 80 else 512)
    panel2 = 1024 if m <= (64 if cores == 32 else 32) else 512
    while panel1 > 64 and (
            _l1_specs_bf16(m, n1, K1, panel1, True)[0] < 2
            or _l1_bytes_bf16(m, n1, K1, panel1, True) > L1_BYTES):
        # One streaming slot means every MMAD waits for a whole panel load, so
        # shrink the K panel until the stage-1 L1 ring is double buffered.
        panel1 //= 2
    while _l1_bytes(m, n2, groups * N1, panel2, True) > L1_BYTES:
        panel2 //= 2
    if groups == 8 and (m >= 256 or overlap_projections and t > 208) and panel2 > 256:
        # A shorter K panel leaves room for the full second-projection A scales.
        panel2 = 256
    if row_pipeline and _l1_bytes(m, n2, groups * N1, panel2, True, True) > L1_BYTES:
        panel2 = 256
    if wide_rows:
        panel2 = 256
    if long_32:
        # Some three-row waves pad to M=240, where the 512-element W2 panel
        # cannot fit three slots. Keep the whole-panel ring at 256.
        panel2 = 256
    l1_slots2 = 3 if wide_rows else 2
    if group8_on_32 and 256 <= t <= 672:
        panel2 = 256
        l1_slots2 = 4 if _l1_bytes(m, n2, groups * N1, 256, True, True, 4) <= L1_BYTES else 3
    elif group8_on_32 and (t == 256 or t >= 512):
        l1_slots2 = 3
    short_32 = group8_on_32 and 48 <= t <= 240
    if short_32:
        panel2 = 256
        l1_slots2 = 6
        while l1_slots2 > 2 and _l1_bytes(m, n2, groups * N1, 256, True, True, l1_slots2) > L1_BYTES:
            l1_slots2 -= 1
    # keep l1_slots2 up to 6 for short_32
    if overlap_projections and _l1_bytes(
            m, n2, groups * N1, 256, True, True, 4) <= L1_BYTES:
        panel2 = 256
        l1_slots2 = 4
    if overlap_projections and l1_slots2 < 3 and _l1_bytes(
            m, n2, groups * N1, 256, True, True, 3) <= L1_BYTES:
        panel2 = 256
        l1_slots2 = 3
    if groups <= 2:
        # The output stage streams the quantised slab and the WoB tile, so a
        # deeper L1 ring hides more of that latency than a wider K panel: prefer
        # the most slots that fit, then the widest panel at that depth.
        best = (l1_slots2, panel2)
        for cand_panel in (512, 256):
            for cand_slots in (4, 3, 2):
                # The ring can only be as deep as the K extent allows.
                depth = min(cand_slots, (groups * N1) // cand_panel)
                if _l1_bytes(m, n2, groups * N1, cand_panel, True, False,
                             depth) <= L1_BYTES:
                    if (depth, cand_panel) > best:
                        best = (depth, cand_panel)
                    break
        l1_slots2, panel2 = best
    x_slabs = 1 if t <= 32 else (4 if (group8_on_32 and row_pipeline and m_tiles == 2) else 2)
    inner2 = 128 if m <= 256 else 64
    # A 128-deep K step only fits one L0 AB slot at these tile widths, which
    # serialises MMAD against L1→L0 copies. Halve the step until the stage-1
    # ring is double buffered.
    inner1 = 64 if (overlap_projections or pipeline_epilogue
                    or _l0_ab_slots(m, n1, inner2) < 2) else inner2
    resident_a_scales1 = groups == 8 and m > 32 and _l1_bytes_bf16(m, n1, K1, panel1, True, True) <= L1_BYTES
    resident_a_scales2 = groups == 8 and m > 32 and _l1_bytes(
        m, n2, groups * N1, panel2, True, True, l1_slots2
    ) <= L1_BYTES
    if group8_on_32 and 48 <= t <= 240:
        panel1 = 256
        l1_slots1 = 4 if _l1_bytes_bf16(m, n1, K1, 256, True, m > 32, 4) <= L1_BYTES else 3
    else:
        l1_slots1 = 3 if (group8_on_32 and row_pipeline and (m_tiles >= 3 or t == 256)) else (4 if row_pipeline or long_32 else 2)
    if (long_32 or (group8_on_32 and row_pipeline)) and _l1_bytes_bf16(
            m, n1, K1, panel1, True, resident_a_scales1, l1_slots1) > L1_BYTES:
        l1_slots1 = 3
    if wide_rows and _l1_bytes_bf16(m, n1, K1, panel1, True, resident_a_scales1, l1_slots1) > L1_BYTES:
        l1_slots1 = 3
    if (groups == 8 and cores == 28 and m >= 256 and panel1 == 512
            and _l1_bytes_bf16(m, n1, K1, 256, True, resident_a_scales1, 4) <= L1_BYTES):
        # Four shorter panels overlap more GM loads within the same L1 allocation.
        panel1 = 256
        l1_slots1 = 4
    if large_m_prefix or overlap_projections:
        if _l1_bytes_bf16(m, n1, K1, panel1, True, resident_a_scales1, 3) <= L1_BYTES:
            l1_slots1 = 3
    if large_m_prefix:
        if _l1_bytes(m, n2, groups * N1, panel2, True, resident_a_scales2, 3) <= L1_BYTES:
            l1_slots2 = 3
    if pipeline_epilogue:
        # Two 256-K BF16 panels fit together; 512 K silently collapsed to one slot.
        padded_rows = (m + 15) // 16 * 16
        while panel1 > 64 and 4 * (padded_rows + n1) * panel1 > L1_BYTES:
            panel1 //= 2
        l1_slots1 = 2
        pipeline_epilogue = m > 1 and m % 32 == 0 and 2 * padded_rows * max(n1, n2) <= L0C_ELEMENTS
    group_prefix_32 = group8_on_32 and 48 <= t <= 240
    rope_rows = 1 if t <= 16 else ((4 if (t == 64 or t >= 177) else 2) if group_prefix_32 else (8 if (group8_on_32 and row_pipeline and m_tiles == 2) else 4))
    if group8_on_32 and t > 672:
        # Long rows have enough vector slack for wider activation batches.
        # T=704..768 favors eight rows; T>=800 favors sixteen.
        rope_rows = 4
    if large_m_prefix:
        x_slabs = 3
    prefix_bands = (2, 3, 3) if large_m_prefix else ((1, 1, 2, 4) if (group8_on_32 and row_pipeline and m_tiles == 2 and m >= 224) else ())
    suffix_bands = (4, 2, 2) if large_m_prefix else ((1, 1, 2, 4) if (group8_on_32 and row_pipeline and m_tiles == 2 and m >= 224) else ())
    rope_heads = 2 if t <= 16 or (group8_on_32 and row_pipeline and m_tiles == 2) else 4
    return Tiles(m * m_tiles, m, m_tiles, groups, n1, n2, panel1, panel2, inner1,
                 rope_rows, rope_heads,
                 x_slabs=x_slabs, l0k2=inner2, x_wave=groups == 8 and m_tiles >= 2,
                 resident_a_scales1=resident_a_scales1, resident_a_scales2=resident_a_scales2,
                 l1_slots1=l1_slots1, l1_slots2=l1_slots2, overlap_projections=overlap_projections,
                 large_m_prefix=large_m_prefix, row_pipeline=row_pipeline, group_prefix_32=group_prefix_32,
                 row_pipeline_32=group8_on_32 and row_pipeline,
                 prefix_bands=prefix_bands, suffix_bands=suffix_bands,
                 balanced_large=balanced_large, bypass_raw_x=bypass_raw_x,
                 paired_quant=(overlap_projections or early_w2
                               or (wide_rows and m >= 192)
                               or (group_prefix_32 and t == 256)
                               or (group_prefix_32 and t >= 48)
                               or (group8_on_32 and t >= 256)), early_w2=early_w2,
                 group_major_x=(balanced_large or early_w2
                                or (wide_rows and m >= 192) or (group8_on_32 and row_pipeline)),
                 pipeline_epilogue=pipeline_epilogue)


_ARTIFACT_CACHE_MAX = 32
_ARTIFACTS: OrderedDict[tuple[str, int, Tiles], object] = OrderedDict()
_ARTIFACT_LOCK = Lock()
_WORKSPACE_CACHE_MAX = 8
_WORKSPACES: OrderedDict[tuple[str, int, int, int, bool], tuple] = OrderedDict()
_PADDED_ACTIVATIONS: OrderedDict[tuple, torch.Tensor] = OrderedDict()
_TAIL_ACTIVATIONS: OrderedDict[tuple, torch.Tensor] = OrderedDict()


def _tail_activation(device, last_rows, valid, width, dtype):
    """Zero-filled trailing-group activation reused by sub-unit token counts."""
    key = (str(device), width, dtype, last_rows, valid)
    cached = _TAIL_ACTIVATIONS.get(key)
    if cached is not None:
        _TAIL_ACTIVATIONS.move_to_end(key)
        return cached
    cached = torch.zeros((last_rows, width), dtype=dtype, device=device)
    _TAIL_ACTIVATIONS[key] = cached
    while len(_TAIL_ACTIVATIONS) > 4:
        _TAIL_ACTIVATIONS.popitem(last=False)
    return cached


def _bind(tensor, tag=tla.arch.RowMajor, shape=None, dtype=None, rows_dynamic=False):
    if dtype is not None:
        tensor = tensor.view(torch.uint8)
    bound = from_dlpack(tensor, layout_tag=tag, origin_shape=shape, element_type=dtype)
    # A dynamic extent lets one binary serve every token count.
    return bound.mark_layout_dynamic() if rows_dynamic else bound


def _workspace(device, padded, width, k2, rows_dynamic=False):
    """Return bounded, shape-keyed scratch for the second MXFP8 projection."""
    key = (str(device), padded, width, k2, rows_dynamic)
    cached = _WORKSPACES.get(key)
    if cached is not None:
        _WORKSPACES.move_to_end(key)
        return cached

    yq = torch.empty((padded, k2), dtype=torch.uint8, device=device)
    ysc = torch.empty((padded, k2 // MX), dtype=torch.uint8, device=device)
    cached = (yq, ysc,
              _bind(yq, shape=(padded, k2), dtype=FP8, rows_dynamic=rows_dynamic),
              _bind(ysc, shape=(padded, k2 // MX), dtype=E8, rows_dynamic=rows_dynamic))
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
            if tiles.grouped32:
                if (tiles.p128_lf and tiles.w2_nz and (not tiles.w1_nz)
                        and (not tiles.wave_y) and (not tiles.split_n1)
                        and tiles.probe_stage == 0 and (not tiles.trace) and (not tiles.htrace)):
                    impl = FastW2NZAttentionEpilogue(tiles)
                else:
                    impl = GroupedAttentionEpilogue(tiles)
            else:
                impl = AttentionEpilogue(tiles)
            artifact = tla.compile(
                impl, *tensors, options="--npu-arch 3510"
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
            # The zero-padded activation or trailing group must follow the
            # caller's tokens on every launch, including graph replay.
            activation, tokens, width, tail, tail_rows, tail_start = self._refresh
            if activation is not None:
                activation[:tokens] = self.inputs[0].view(tokens, width)
            if tail is not None:
                src = self.inputs[0].view(-1, width)
                tail[:tail_rows] = src[tail_start:tail_start + tail_rows]
        if self._artifact is not None:
            self._artifact(*self._tensors, block_num=self._cores)
        return self.output


def _padded_activation(device, padded, width, dtype):
    """Zero-filled activation slab reused by the sub-slab token counts."""
    key = (str(device), padded, width, dtype)
    cached = _PADDED_ACTIVATIONS.get(key)
    if cached is None:
        cached = torch.zeros((padded, width), dtype=dtype, device=device)
        _PADDED_ACTIVATIONS[key] = cached
        if len(_PADDED_ACTIVATIONS) > 8:
            _PADDED_ACTIVATIONS.popitem(last=False)
    return cached




def _is_fractal_nz(tensor):
    try:
        fmt = torch_npu.get_npu_format(tensor)
    except Exception:
        return False
    try:
        return int(fmt) == 29
    except Exception:
        return "FRACTAL_NZ" in str(fmt)


def prepare_attn_epilogue(x, woa, wob, descale_wob):
    """Compile and bind fixed inputs before graph capture."""
    if torch_npu.npu.is_current_stream_capturing():
        raise RuntimeError("prepare attention epilogue outside graph capture")
    t, heads, head_dim = x.shape
    groups = heads // HEADS_PER_GROUP
    k2 = groups * N1
    width = groups * K1
    if groups < 1 or (heads, head_dim) != (groups * HEADS_PER_GROUP, HEAD_DIM):
        raise ValueError("Expected 8 heads per group and 512 lanes per head")
    if not x.is_npu or x.dtype != torch.bfloat16 or woa.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 NPU activations and WoA weights")
    if wob.dtype not in (torch.float8_e4m3fn, torch.uint8):
        raise ValueError("Expected E4M3FN WoB weights or their raw byte representation")
    if descale_wob.dtype not in (torch.float8_e8m0fnu, torch.uint8):
        raise ValueError("Expected E8M0 WoB scales or their raw byte representation")
    inputs = (x, woa, wob, descale_wob)
    if any(a.device != x.device or not a.is_contiguous() for a in inputs):
        raise ValueError("Expected contiguous inputs on the same NPU")
    grouped_woa_shape = (groups, N1, K1)
    flat_woa_shape = (k2, K1)
    if wob.dim() != 2:
        raise ValueError("Unexpected weight or WoB MX scale dimensions")
    dim = wob.shape[0]
    if (woa.shape not in (grouped_woa_shape, flat_woa_shape) or wob.shape != (dim, k2)
            or dim <= 0 or dim % MX or descale_wob.numel() != dim * k2 // MX):
        raise ValueError("Unexpected weight or WoB MX scale dimensions")
    w1_nz = _is_fractal_nz(woa)
    w2_nz = _is_fractal_nz(wob)
    if w1_nz or not w2_nz:
        raise ValueError(
            "attn_epilogue only supports ND WoA with FRACTAL_NZ WoB; "
            f"got woa_fractal_nz={w1_nz}, wob_fractal_nz={w2_nz}")
    if not t:
        return PreparedAttnEpilogue(
            inputs,
            torch.empty((t, dim), dtype=torch.float32, device=x.device),
            (),
            None,
            0,
        )
    cores = _cores(x.device)
    w1_nz_grouped = False
    p = _tiles(t, groups, cores, dim)
    if w1_nz or w2_nz:
        p = replace(p, w1_nz=w1_nz, w1_nz_grouped=w1_nz_grouped, w2_nz=w2_nz)
    if p.grouped32:
        slabs = -(-t // 32)
        padded = 32 * slabs
    else:
        slabs = -(-t // p.m) if p.dyn_rows else p.m_tiles
        padded = p.m * slabs
    # The schedule covers `padded` rows, so the tail slab is written whole and the
    # result is trimmed to the caller's token count.
    out = torch.empty((padded, dim), dtype=torch.float32, device=x.device)
    yq, ysc, yq_tensor, ysc_tensor = _workspace(
        x.device, padded, width, k2, p.dyn_rows)
    activation = x.view(t, width)
    refresh = None
    if p.grouped32:
        # Only the final group can contain a partially filled unit; keep a small
        # zero-padded copy of just that group and read the activation directly
        # for all previous groups.
        use_fast96 = (p.p128_lf and w2_nz and (not w1_nz)
                      and (not p.wave_y) and (not p.split_n1)
                      and p.probe_stage == 0 and (not p.trace) and (not p.htrace))
        if use_fast96:
            padded = -(-t // 96) * 96
            if out.shape[0] < padded:
                out = torch.empty((padded, dim), dtype=torch.float32, device=x.device)
            yq, ysc, yq_tensor, ysc_tensor = _workspace(
                x.device, 96, width, k2, False)
            last_start = ((padded - 1) // 96) * 96
            last_rows = 96
        else:
            n8 = slabs // 8
            rem8 = slabs % 8
            units = n8 + (1 if rem8 else 0)
            last_start = (units - 1) * 256
            last_rows = 256 if rem8 == 0 else rem8 * 32
        valid = t - last_start
        if valid < last_rows:
            tail = _tail_activation(x.device, last_rows, valid, width, x.dtype)
            tail[:valid] = activation[last_start:last_start + valid]
            refresh = (None, 0, width, tail, valid, last_start)
            tail_bound = _bind(tail, shape=(last_rows, width), rows_dynamic=not use_fast96)
        else:
            tbuf = _tail_activation(x.device, 96 if use_fast96 else 1, 1, width, x.dtype)
            tail_bound = _bind(tbuf, shape=(96 if use_fast96 else 1, width), rows_dynamic=not use_fast96)
        if use_fast96:
            x_bound = _bind(activation[:1], shape=(1, width), rows_dynamic=False)
        else:
            x_bound = _bind(activation, shape=(t, width), rows_dynamic=True)
    else:
        # A paired first-projection tile reads two row slabs at once; when the tokens
        # do not fill that pair it can only pull its rows back to the start, so the
        # read needs a zero-padded copy. The tail rows a single slab reads past the
        # tokens stay inside the caller's buffer unless the overshoot gets large
        # (eight groups have the widest activation).
        pad_for_pair = p.row_pair and p.m < t < 2 * p.m
        if p.dyn_rows and (pad_for_pair or ((p.packed_y or p.panel_y) and padded > t)
                             or (p.m - t) * width * 2 > PAD_COPY_BYTES):
            activation = _padded_activation(x.device, padded, width, x.dtype)
            activation[:t] = x.view(t, width)
            refresh = (activation, t, width, None, 0, 0)
        x_bound = _bind(activation, shape=(padded, width), rows_dynamic=p.dyn_rows)
    if w1_nz:
        w1_bound = _bind(woa.view(k2, K1), tla.arch.RowMajor, (k2, K1))
    else:
        w1_bound = _bind(woa.view(k2, K1), tla.arch.ColumnMajor, (K1, k2))
    if w2_nz:
        w2_bound = _bind(wob, tla.arch.RowMajor, (dim, k2), FP8)
    else:
        w2_bound = _bind(wob, tla.arch.ColumnMajor, (k2, dim), FP8)
    if p.grouped32:
        out_bound = (_bind(out[:1], shape=(1, dim), rows_dynamic=False)
                     if use_fast96 else
                     _bind(out, shape=(padded, dim), rows_dynamic=p.dyn_rows))
        tensors = (
            x_bound,
            tail_bound,
            w1_bound,
            w2_bound,
            _bind(descale_wob.view(dim, k2 // MX), dtype=E8),
            yq_tensor, ysc_tensor,
            out_bound,
            padded,
            t,
        )
    else:
        tensors = (
            # The schedule, not the token count, fixes every extent the kernel uses, so
            # bind X at its covered height to keep one kernel per tile schedule.
            x_bound,
            w1_bound,
            w2_bound,
            _bind(descale_wob.view(dim, k2 // MX), dtype=E8),
            yq_tensor, ysc_tensor,
            _bind(out, shape=(padded, dim), rows_dynamic=p.dyn_rows),
            ((padded if (p.packed_y or p.panel_y) else t) if p.dyn_rows else p.rows),
        )
    art = _artifact(x.device, cores, p, tensors)
    return PreparedAttnEpilogue(
        inputs,
        out[:t],
        tensors,
        art,
        cores,
        refresh,
    )


def run(x, woa, wob, descale_wob):
    """Apply BF16 and MXFP8 projections and return FP32 [T, dim]."""
    return prepare_attn_epilogue(x, woa, wob, descale_wob).run()
