#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include "kernel_operator.h"

#if !defined(__CCE_AICORE__) || __CCE_AICORE__ != 220
#error "MLA QKV Prolog postprocess requires arch22 (Atlas A2/A3)"
#endif

#include "flashinfer_ascend/arch22/mla_qkv_prolog_postprocess_tiling.h"
#include "postprocess.h"

extern "C" __global__ __aicore__ void fi_mla_qkv_prolog_postprocess(
    GM_ADDR qProjection, GM_ADDR packedA, GM_ADDR packedKv, GM_ADDR cos, GM_ADDR sin,
    GM_ADDR prefixK, GM_ADDR prefixV, GM_ADDR q, GM_ADDR k, GM_ADDR v,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(FiMlaQkvPrologPostprocessTilingData);
    GET_TILING_DATA(data, tiling);
    if (data.version != FiMlaQkvPrologPost::kTilingVersion) {
        return;
    }

    AscendC::TPipe pipe;
    FiMlaQkvPrologPost::Postprocess{}.Process(qProjection, packedA, packedKv, cos, sin, prefixK, prefixV, q, k, v, data, pipe);
}
