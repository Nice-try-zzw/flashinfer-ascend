#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

#include "platform/platform_infos_def.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "flashinfer_ascend/arch22/mla_qkv_prolog_latent_tiling.h"

#define FI_STRING_INNER(value) #value
#define FI_STRING(value) FI_STRING_INNER(value)

namespace {
using namespace FiMlaQkvPrologLatent;

bool Matrix(const gert::StorageShape* storage, int64_t rows, int64_t width)
{
    if (!storage || storage->GetOriginShape() != storage->GetStorageShape()) {
        return false;
    }
    const auto& shape = storage->GetStorageShape();
    return shape.GetDimNum() == 2 && shape.GetDim(0) == rows && shape.GetDim(1) == width;
}

bool Vector(const gert::StorageShape* storage, int64_t width)
{
    if (!storage || storage->GetOriginShape() != storage->GetStorageShape()) {
        return false;
    }
    const auto& shape = storage->GetStorageShape();
    return shape.GetDimNum() == 1 && shape.GetDim(0) == width;
}

constexpr uint32_t kOutputWidths[] = {kPackedWidth, kQWidth, kKvWidth};

uint32_t ShortTilingKey(gert::TilingContext* context, uint32_t rows, uint32_t cores)
{
#if FI_MLA_QKV_PROLOG_LATENT_910B
    if (cores == 20 && context->GetDeterministicLevel() < 2) {
        const char* closeShift = std::getenv("CLOSE_MATMUL_K_SHIFT");
        if (closeShift && std::strcmp(closeShift, "1") == 0) {
            return 0;
        }
        std::string soc;
        if (context->GetPlatformInfo()->GetPlatformRes("version", "SoC_version", soc) && soc == "Ascend910B3") {
            // These shapes select M48/N64 or M64/N64 with four K512 chunks in MatMulV2.
            switch (rows) {
                case 83:
                case 89:
                case 91:
                case 94:
                    return kSplit48Key;
                case 97:
                    return kSplit64Key;
            }
        }
    }
#endif
    return 0;
}

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const auto* hidden = context->GetInputShape(0);
    if (!hidden || hidden->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < 3; ++i) {
        auto* output = context->GetOutputShape(i);
        if (!output) {
            return ge::GRAPH_FAILED;
        }
        output->SetDimNum(2);
        output->SetDim(0, hidden->GetDim(0));
        output->SetDim(1, kOutputWidths[i]);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferType(gert::InferDataTypeContext* context)
{
    for (size_t i = 0; i < 3; ++i) {
        if (context->SetOutputDataType(i, ge::DT_BF16) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}
}  // namespace

ge::graphStatus FiMlaQkvPrologLatentTiling(gert::TilingContext* context)
{
    const auto* hidden = context->GetInputShape(0);
    if (!hidden || hidden->GetStorageShape().GetDimNum() != 2 || !context->GetPlatformInfo()) {
        return ge::GRAPH_FAILED;
    }
    const int64_t tokens = hidden->GetStorageShape().GetDim(0);
    const auto* attrs = context->GetAttrs();
    const auto* epsQ = attrs ? attrs->GetAttrPointer<float>(0) : nullptr;
    const auto* epsKv = attrs ? attrs->GetAttrPointer<float>(1) : nullptr;
    if (tokens < 1 || tokens > kMaxFusedTokens ||
        !Matrix(hidden, tokens, kHidden) || !Matrix(context->GetInputShape(1), kPackedWidth, kHidden) ||
        !Vector(context->GetInputShape(2), kQWidth) || !Vector(context->GetInputShape(3), kKvWidth) ||
        !epsQ || !std::isnormal(*epsQ) || *epsQ <= 0.0F ||
        !epsKv || !std::isnormal(*epsKv) || *epsKv <= 0.0F) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < 3; ++i) {
        if (!Matrix(context->GetOutputShape(i), tokens, kOutputWidths[i])) {
            return ge::GRAPH_FAILED;
        }
    }
    auto* data = context->GetTilingData<FiMlaQkvPrologLatentTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const uint32_t cores = std::min(platform.GetCoreNumAic(), platform.GetCoreNumAiv() / 2);
    if (!data || !workspace || !cores) {
        return ge::GRAPH_FAILED;
    }
    const auto rows = static_cast<uint32_t>(tokens);
    const uint32_t tiles = ((rows + kTileM - 1) / kTileM) * ((kPackedWidth + kTileN - 1) / kTileN);
    *data = {kTilingVersion, rows, *epsQ, *epsKv};
    // The CANN-generated MIX launcher initializes its system workspace.
    workspace[0] = platform.GetLibApiWorkSpaceSize();
    context->SetBlockDim(std::min(cores, tiles));
    if (rows <= kMaxShortTokens) {
        context->SetTilingKey(ShortTilingKey(context, rows, cores));
    } else if (rows < kWideMinTokens) {
        context->SetTilingKey(1);
    } else {
        context->SetTilingKey(2);
    }
    // Every AIV pair participates in the barrier regardless of its row count.
    context->SetScheduleMode(1);
    return ge::GRAPH_SUCCESS;
}

namespace ops {
class FiMlaQkvPrologLatent : public OpDef {
public:
    explicit FiMlaQkvPrologLatent(const char* name) : OpDef(name)
    {
        for (const char* arg : {"hidden", "weight_a", "gamma_q", "gamma_kv"}) {
            Input(arg).ParamType(REQUIRED).DataType({ge::DT_BF16})
                .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        }
        for (const char* arg : {"packed_a", "q_norm", "kv_norm"}) {
            Output(arg).ParamType(REQUIRED).DataType({ge::DT_BF16})
                .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        }
        Attr("eps_q").AttrType(OPTIONAL).Float(1e-6F);
        Attr("eps_kv").AttrType(OPTIONAL).Float(1e-6F);
        SetInferShape(InferShape).SetInferDataType(InferType);
        OpAICoreConfig config;
        config.DynamicShapeSupportFlag(true);
        AICore().SetTiling(FiMlaQkvPrologLatentTiling).AddConfig(FI_STRING(FI_COMPUTE_UNIT), config);
    }
};
OP_ADD(FiMlaQkvPrologLatent);
}  // namespace ops
