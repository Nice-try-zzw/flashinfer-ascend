#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

#if !defined(__CCE_AICORE__) || __CCE_AICORE__ != 220
#error "MLA QKV Prolog fused latent projection requires Ascend A2/A3"
#endif

#include "project_latents.h"
#include "rms_norm.h"
#include "long_pipeline.h"
#if FI_MLA_QKV_PROLOG_LATENT_910B
#include "project_split_latents.h"
#endif

namespace {
template <uint32_t KvTileRows = 0>
__aicore__ inline void RunShort(GM_ADDR hidden, GM_ADDR weight, GM_ADDR gammaQ, GM_ADDR gammaKv,
                               GM_ADDR packed, GM_ADDR q, GM_ADDR kv, const FiMlaQkvPrologLatentTilingData& data)
{
    using namespace FiMlaQkvPrologLatent;
    if ASCEND_IS_AIC {
#if FI_MLA_QKV_PROLOG_LATENT_910B
        if constexpr (KvTileRows != 0) {
            ProjectSplitLatents<KvTileRows>(hidden, weight, packed, data.tokens);
        } else
#endif
        {
            ProjectLatents(hidden, weight, packed, data.tokens);
        }
    }
    if ASCEND_IS_AIV {
        const auto aivBlocks = static_cast<uint32_t>(AscendC::GetBlockNum() * AscendC::GetSubBlockNum());
        ComputeLatents<true>(packed, gammaQ, gammaKv, q, kv, data.tokens, data.epsQ, data.epsKv, aivBlocks);
    }
}
}  // namespace

extern "C" __global__ __aicore__ void fi_mla_qkv_prolog_latent(
    GM_ADDR hidden, GM_ADDR weight, GM_ADDR gammaQ, GM_ADDR gammaKv,
    GM_ADDR packed, GM_ADDR q, GM_ADDR kv, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(FiMlaQkvPrologLatentTilingData);
    GET_TILING_DATA(data, tiling);
    if (data.version != FiMlaQkvPrologLatent::kTilingVersion) {
        return;
    }
    if (TILING_KEY_IS(0)) {
        RunShort(hidden, weight, gammaQ, gammaKv, packed, q, kv, data);
#if FI_MLA_QKV_PROLOG_LATENT_910B
    } else if (TILING_KEY_IS(3)) {
        RunShort<48>(hidden, weight, gammaQ, gammaKv, packed, q, kv, data);
    } else if (TILING_KEY_IS(4)) {
        RunShort<64>(hidden, weight, gammaQ, gammaKv, packed, q, kv, data);
#endif
    } else if (TILING_KEY_IS(1)) {
        if ASCEND_IS_AIC {
            FiMlaQkvPrologLatent::ProjectLatentWaves<FiMlaQkvPrologLatent::kTileM, FiMlaQkvPrologLatent::kTileN>(
                hidden, weight, packed, data.tokens);
        }
        if ASCEND_IS_AIV {
            FiMlaQkvPrologLatent::ComputeLatentWaves<FiMlaQkvPrologLatent::kTileM>(
                packed, gammaQ, gammaKv, q, kv, data.tokens, data.epsQ, data.epsKv);
        }
    } else if (TILING_KEY_IS(2)) {
        if ASCEND_IS_AIC {
            FiMlaQkvPrologLatent::ProjectLatentWaves<FiMlaQkvPrologLatent::kWideTileM, FiMlaQkvPrologLatent::kWideTileN>(
                hidden, weight, packed, data.tokens);
        }
        if ASCEND_IS_AIV {
            FiMlaQkvPrologLatent::ComputeLatentWaves<FiMlaQkvPrologLatent::kWideTileM>(
                packed, gammaQ, gammaKv, q, kv, data.tokens, data.epsQ, data.epsKv);
        }
    }
}
