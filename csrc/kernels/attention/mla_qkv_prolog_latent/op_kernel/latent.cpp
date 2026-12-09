#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

#if !defined(__CCE_AICORE__) || __CCE_AICORE__ != 220
#error "MLA QKV Prolog fused latent projection requires Ascend A2/A3"
#endif

#include "latent_dispatch.h"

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
    FiMlaQkvPrologLatent::Run(hidden, weight, gammaQ, gammaKv, packed, q, kv, data);
}
