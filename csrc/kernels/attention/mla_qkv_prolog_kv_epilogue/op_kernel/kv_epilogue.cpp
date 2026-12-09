#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

#if !defined(__CCE_AICORE__) || __CCE_AICORE__ != 220
#error "MLA QKV Prolog KV epilogue requires the CATLASS Atlas A2/A3 target"
#endif

#include "kv_project.h"
#include "rope_and_history.h"

namespace {
constexpr uint16_t kProjectionDone = 0;
}  // namespace

extern "C" __global__ __aicore__ void fi_mla_qkv_prolog_kv_epilogue(
    GM_ADDR latent, GM_ADDR weight, GM_ADDR qProjection, GM_ADDR packedA, GM_ADDR cos, GM_ADDR sin,
    GM_ADDR prefixK, GM_ADDR prefixV, GM_ADDR q, GM_ADDR k, GM_ADDR v,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(FiMlaQkvPrologKvEpilogueTilingData);
    GET_TILING_DATA(data, tiling);
    if (data.version != FiMlaQkvPrologKv::kTilingVersion) {
        return;
    }

    if ASCEND_IS_AIC {
        if (data.tokens <= 32) {
            FiMlaQkvPrologKvProject::DirectKvProducer<32>(latent, weight, k, v, data.tokens, data.prefix, data.heads);
        } else {
            FiMlaQkvPrologKvProject::DirectKvProducer<128>(latent, weight, k, v, data.tokens, data.prefix, data.heads);
        }
        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(kProjectionDone);
    }
    if ASCEND_IS_AIV {
        // The vector writes cover Q, history, and K channels [192, 256).
        // Only the final rendezvous waits for the disjoint Cube output writes.
        AscendC::TPipe pipe;
        FiMlaQkvPrologRope::RopeAndHistory{}.Process(qProjection, packedA, cos, sin, prefixK, prefixV, q, k, v, data, pipe);
        AscendC::CrossCoreWaitFlag(kProjectionDone);
    }
}
