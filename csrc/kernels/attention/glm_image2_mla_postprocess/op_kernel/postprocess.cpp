#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include "kernel_operator.h"

#if !defined(__CCE_AICORE__) || __CCE_AICORE__ != 220
#error "GLM-Image-2 postprocess requires the Ascend Atlas A2/A3 target"
#endif

#include "flashinfer_ascend/glm_image2_mla_prolog_postprocess_tiling.h"
#include "postprocess.h"

extern "C" __global__ __aicore__ void fi_glm_image2_mla_prolog_postprocess(
    GM_ADDR qProjection, GM_ADDR packedA, GM_ADDR packedKv, GM_ADDR cos, GM_ADDR sin,
    GM_ADDR prefixK, GM_ADDR prefixV, GM_ADDR q, GM_ADDR k, GM_ADDR v,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(FiGlmImage2MlaPrologPostprocessTilingData);
    GET_TILING_DATA(data, tiling);
    if (data.version != FiGlmPost::kTilingVersion) {
        return;
    }

    AscendC::TPipe pipe;
    FiGlmPost::Postprocess{}.Process(qProjection, packedA, packedKv, cos, sin, prefixK, prefixV, q, k, v, data, pipe);
}
