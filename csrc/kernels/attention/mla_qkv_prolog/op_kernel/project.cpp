#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include "kernel_operator.h"

#if !defined(__CCE_AICORE__) || __CCE_AICORE__ != 220
#error "MLA QKV Prolog projection requires the CATLASS Atlas A2/A3 target"
#endif

#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/kernel/basic_matmul.hpp"
#include "catlass/layout/layout.hpp"
#include "flashinfer_ascend/arch22/mla_qkv_prolog_project_tiling.h"

namespace {
template <uint32_t TileM, uint32_t TileN>
__aicore__ inline void Project(GM_ADDR activations, GM_ADDR weight, GM_ADDR projection,
                              const FiMlaQkvPrologProjectTilingData& data)
{
    using namespace Catlass;
    using Policy = Gemm::MmadAtlasA2Pingpong<true>;
    using L1Tile = GemmShape<TileM, TileN, kFiMlaQkvPrologProjectTileK>;
    using L0Tile = GemmShape<TileM, TileN, 64>;
    using Row = layout::RowMajor;
    using Column = layout::ColumnMajor;
    using Activations = Gemm::GemmType<bfloat16_t, Row>;
    using Weight = Gemm::GemmType<bfloat16_t, Column>;
    using Projection = Gemm::GemmType<bfloat16_t, Row>;
    using Mmad = Gemm::Block::BlockMmad<Policy, L1Tile, L0Tile, Activations, Weight, Projection>;
    using Scheduler = Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;
    using Kernel = Gemm::Kernel::BasicMatmul<Mmad, void, Scheduler>;

    // The physical [width, inner] weight is the column-major view of [inner, width].
    typename Kernel::Params params{
        GemmCoord{data.tokens, data.width, data.inner},
        activations, Row{data.tokens, data.inner},
        weight, Column{data.inner, data.width},
        projection, Row{data.tokens, data.width},
    };
    Kernel{}(params);
}
}  // namespace

extern "C" __global__ __aicore__ void fi_mla_qkv_prolog_project(
    GM_ADDR activations, GM_ADDR weight, GM_ADDR projection, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    REGISTER_TILING_DEFAULT(FiMlaQkvPrologProjectTilingData);
    GET_TILING_DATA(data, tiling);
    if (data.version != kFiMlaQkvPrologProjectTilingVersion) {
        return;
    }

    if (TILING_KEY_IS(1)) {
        Project<kFiMlaQkvPrologQbLargeTileM, kFiMlaQkvPrologQbLargeTileN>(activations, weight, projection, data);
    } else if (TILING_KEY_IS(0)) {
        Project<kFiMlaQkvPrologProjectTileM, kFiMlaQkvPrologProjectTileN>(activations, weight, projection, data);
    }
}
