#include <algorithm>
#include <cmath>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "flashinfer_ascend/arch22/mla_qkv_prolog_input_norm_tiling.h"

#define FI_STRING_INNER(value) #value
#define FI_STRING(value) FI_STRING_INNER(value)

namespace {
ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const auto* hidden = context->GetInputShape(0);
    auto* output = context->GetOutputShape(0);
    if (!hidden || !output || hidden->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    *output = *hidden;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferType(gert::InferDataTypeContext* context)
{
    return context->SetOutputDataType(0, ge::DT_BF16);
}

bool Dense(const gert::StorageShape* tensor)
{
    return tensor && tensor->GetOriginShape() == tensor->GetStorageShape();
}
}  // namespace

ge::graphStatus FiMlaQkvPrologInputNormTiling(gert::TilingContext* context)
{
    const auto* hidden = context->GetInputShape(0);
    const auto* residual = context->GetInputShape(1);
    const auto* gamma = context->GetInputShape(2);
    const auto* output = context->GetOutputShape(0);
    if (!Dense(hidden) || !Dense(residual) || !Dense(gamma) || !Dense(output) ||
        !context->GetPlatformInfo()) {
        return ge::GRAPH_FAILED;
    }
    const auto& shape = hidden->GetStorageShape();
    const auto& g = gamma->GetStorageShape();
    const auto* attrs = context->GetAttrs();
    const auto* eps = attrs ? attrs->GetAttrPointer<float>(0) : nullptr;
    if (shape.GetDimNum() != 2 || shape.GetDim(0) < 1 || shape.GetDim(0) > kFiMlaQkvPrologMaxRows ||
        shape.GetDim(1) != kFiMlaQkvPrologHidden || !(residual->GetStorageShape() == shape) ||
        !(output->GetStorageShape() == shape) || g.GetDimNum() != 1 || g.GetDim(0) != kFiMlaQkvPrologHidden ||
        !eps || !std::isnormal(*eps) || *eps <= 0.0F) {
        return ge::GRAPH_FAILED;
    }
    auto* data = context->GetTilingData<FiMlaQkvPrologInputNormTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const uint32_t cores = platform.GetCoreNumAiv();
    if (!data || !workspace || !cores) {
        return ge::GRAPH_FAILED;
    }
    const auto rows = static_cast<uint32_t>(shape.GetDim(0));
    *data = {rows, *eps};
    context->SetBlockDim(std::min(rows, cores));
    context->SetTilingKey(0);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

namespace ops {
class FiMlaQkvPrologInputNorm : public OpDef {
public:
    explicit FiMlaQkvPrologInputNorm(const char* name) : OpDef(name)
    {
        for (const char* arg : {"hidden", "residual", "gamma"}) {
            Input(arg).ParamType(REQUIRED).DataType({ge::DT_BF16})
                .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        }
        Output("normalized").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        Attr("epsilon").AttrType(OPTIONAL).Float(1e-5F);
        SetInferShape(InferShape).SetInferDataType(InferType);
        OpAICoreConfig config;
        config.DynamicShapeSupportFlag(true);
        AICore().SetTiling(FiMlaQkvPrologInputNormTiling).AddConfig(FI_STRING(FI_COMPUTE_UNIT), config);
    }
};
OP_ADD(FiMlaQkvPrologInputNorm);
}  // namespace ops
