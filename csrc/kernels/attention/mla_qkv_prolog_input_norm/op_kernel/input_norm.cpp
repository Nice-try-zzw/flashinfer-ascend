#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include "kernel_operator.h"
#include "flashinfer_ascend/arch22/mla_qkv_prolog_input_norm_tiling.h"

#if !defined(__CCE_AICORE__) || __CCE_AICORE__ != 220
#error "MLA QKV Prolog input normalization requires arch22 (Atlas A2/A3)"
#endif

#include "input_norm.h"

extern "C" __global__ __aicore__ void fi_mla_qkv_prolog_input_norm(
    GM_ADDR hidden, GM_ADDR residual, GM_ADDR gamma, GM_ADDR normalized, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(FiMlaQkvPrologInputNormTilingData);
    GET_TILING_DATA(data, tiling);
    FiMlaQkvPrologInputNorm::Run(hidden, residual, gamma, normalized, data.rows, data.epsilon,
                               AscendC::GetBlockIdx(), AscendC::GetBlockNum());
}
