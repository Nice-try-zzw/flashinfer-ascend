#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

#if !defined(__CCE_AICORE__) || __CCE_AICORE__ != 220
#error "GLM-Image-2 fused latent projection requires Ascend A2/A3"
#endif

#include "project_latents.h"
#include "rms_norm.h"
#include "long_pipeline.h"

extern "C" __global__ __aicore__ void fi_glm_image2_mla_latent(
    GM_ADDR hidden, GM_ADDR weight, GM_ADDR gammaQ, GM_ADDR gammaKv,
    GM_ADDR packed, GM_ADDR q, GM_ADDR kv, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(FiGlmImage2MlaLatentTilingData);
    GET_TILING_DATA(data, tiling);
    if (data.version != FiGlmLatent::kTilingVersion) {
        return;
    }
    if (TILING_KEY_IS(0)) {
        if ASCEND_IS_AIC {
            FiGlmLatent::ProjectLatents(hidden, weight, packed, data.tokens);
        }
        if ASCEND_IS_AIV {
            const auto aivBlocks = static_cast<uint32_t>(AscendC::GetBlockNum() * AscendC::GetSubBlockNum());
            FiGlmLatent::ComputeLatents<true>(
                packed, gammaQ, gammaKv, q, kv, data.tokens, data.epsQ, data.epsKv, aivBlocks);
        }
    } else if (TILING_KEY_IS(1)) {
        if ASCEND_IS_AIC {
            FiGlmLatent::ProjectLatentWaves<FiGlmLatent::kTileM, FiGlmLatent::kTileN>(
                hidden, weight, packed, data.tokens);
        }
        if ASCEND_IS_AIV {
            FiGlmLatent::ComputeLatentWaves<FiGlmLatent::kTileM>(
                packed, gammaQ, gammaKv, q, kv, data.tokens, data.epsQ, data.epsKv);
        }
    } else if (TILING_KEY_IS(2)) {
        if ASCEND_IS_AIC {
            FiGlmLatent::ProjectLatentWaves<FiGlmLatent::kWideTileM, FiGlmLatent::kWideTileN>(
                hidden, weight, packed, data.tokens);
        }
        if ASCEND_IS_AIV {
            FiGlmLatent::ComputeLatentWaves<FiGlmLatent::kWideTileM>(
                packed, gammaQ, gammaKv, q, kv, data.tokens, data.epsQ, data.epsKv);
        }
    }
}
