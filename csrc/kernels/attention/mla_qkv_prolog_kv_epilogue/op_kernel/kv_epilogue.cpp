#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

#if !defined(__CCE_AICORE__) || __CCE_AICORE__ != 220
#error "MLA QKV Prolog KV epilogue requires the CATLASS Atlas A2/A3 target"
#endif

#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "flashinfer_ascend/arch22/mla_qkv_prolog_kv_epilogue_tiling.h"
#include "rope_and_history.h"

namespace {
using namespace AscendC;
using namespace Catlass;
using namespace FiMlaQkvPrologKv;

using Policy = Gemm::MmadAtlasA2Pingpong<true>;
using Row = layout::RowMajor;
using Column = layout::ColumnMajor;
using Act = Gemm::GemmType<bfloat16_t, Row>;
using Weight = Gemm::GemmType<bfloat16_t, Column>;
using Scheduler = Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;

constexpr uint16_t kProjectionDone = 0;

template <uint32_t TileM>
__aicore__ inline void DirectKvProducer(
    GM_ADDR x, GM_ADDR w, GM_ADDR k, GM_ADDR v, uint32_t tokens, uint32_t prefix, uint32_t heads)
{
    constexpr uint32_t kOutputTileN = 256;
    // Each head owns two tiles in the scheduler. The K tile consumes only
    // the first 192 packed columns and the V tile consumes the next 256.
    const uint32_t logicalN = heads * 2 * kOutputTileN;
    using DirectMmad = Gemm::Block::BlockMmad<Policy,
        GemmShape<TileM, kOutputTileN, 256>, GemmShape<TileM, kOutputTileN, 64>, Act, Weight, Act>;

    Scheduler schedule(GemmCoord{tokens, logicalN, kLatentWidth}, MatrixCoord{TileM, kOutputTileN});
    Arch::Resource<Arch::AtlasA2> resource;
    DirectMmad mm(resource);

    GlobalTensor<bfloat16_t> gmX, gmW, gmK, gmV;
    gmX.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
    gmW.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w));
    gmK.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));
    gmV.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
    const uint32_t outputRow = heads * kHead;
    Row xLayout{tokens, kLatentWidth}, outputLayout{tokens + prefix, outputRow};
    Column wLayout{kLatentWidth, heads * kPackedKvHead};
    const uint32_t tiles = schedule.GetCoreLoops();
    for (uint32_t tile = GetBlockIdx(); tile < tiles; tile += GetBlockNum()) {
        const auto coord = schedule.GetBlockCoord(tile);
        const auto nominal = schedule.GetActualBlockShape(coord);
        const uint32_t row = coord.m() * TileM;
        const uint32_t head = coord.n() / 2;
        const bool value = (coord.n() % 2) != 0;
        const uint32_t column = head * kPackedKvHead + (value ? kContent : 0);
        GemmCoord actual{nominal.m(), value ? kHead : kContent, kLatentWidth};
        const auto out = static_cast<uint64_t>(row + prefix) * outputRow + head * kHead;
        mm(gmX[static_cast<uint64_t>(row) * kLatentWidth], xLayout,
           gmW[static_cast<uint64_t>(column) * kLatentWidth], wLayout,
           value ? gmV[out] : gmK[out], outputLayout, actual);
    }
    PipeBarrier<PIPE_ALL>();
}

}  // namespace

extern "C" __global__ __aicore__ void fi_mla_qkv_prolog_kv_epilogue(
    GM_ADDR latent, GM_ADDR weight, GM_ADDR qProjection, GM_ADDR packedA, GM_ADDR cos, GM_ADDR sin,
    GM_ADDR prefixK, GM_ADDR prefixV, GM_ADDR q, GM_ADDR k, GM_ADDR v,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(FiMlaQkvPrologKvEpilogueTilingData);
    GET_TILING_DATA(data, tiling);
    if (data.version != kTilingVersion) {
        return;
    }

    if ASCEND_IS_AIC {
        if (data.tokens <= 32) {
            DirectKvProducer<32>(latent, weight, k, v, data.tokens, data.prefix, data.heads);
        } else {
            DirectKvProducer<128>(latent, weight, k, v, data.tokens, data.prefix, data.heads);
        }
        CrossCoreSetFlag<0x2, PIPE_FIX>(kProjectionDone);
    }
    if ASCEND_IS_AIV {
        // The vector writes cover Q, history, and K channels [192, 256).
        // Only the final rendezvous waits for the disjoint Cube output writes.
        TPipe pipe;
        FiMlaQkvPrologRope::RopeAndHistory{}.Process(qProjection, packedA, cos, sin, prefixK, prefixV, q, k, v, data, pipe);
        CrossCoreWaitFlag(kProjectionDone);
    }
}
