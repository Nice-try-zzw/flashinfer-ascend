#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include "kernel_operator.h"

#if !defined(__CCE_AICORE__) || __CCE_AICORE__ != 220
#error "MLA QKV Prolog projection requires the CATLASS Atlas A2/A3 target"
#endif

#include "project.h"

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
        FiMlaQkvPrologProject::Project<kFiMlaQkvPrologQbLargeTileM, kFiMlaQkvPrologQbLargeTileN>(activations, weight, projection, data);
    } else if (TILING_KEY_IS(0)) {
        FiMlaQkvPrologProject::Project<kFiMlaQkvPrologProjectTileM, kFiMlaQkvPrologProjectTileN>(activations, weight, projection, data);
    }
}
