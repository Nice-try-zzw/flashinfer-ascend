#include <algorithm>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "flashinfer_ascend/arch22/glm_image2_mla_prolog_project_tiling.h"

#define FI_STRING_INNER(value) #value
#define FI_STRING(value) FI_STRING_INNER(value)

namespace {
bool IsDenseMatrix(const gert::StorageShape* tensor)
{
    return tensor && tensor->GetStorageShape().GetDimNum() == 2 &&
           tensor->GetOriginShape().GetDimNum() == 2 &&
           tensor->GetStorageShape().GetDim(0) == tensor->GetOriginShape().GetDim(0) &&
           tensor->GetStorageShape().GetDim(1) == tensor->GetOriginShape().GetDim(1);
}

bool IsProjectionShape(int64_t width, int64_t inner)
{
    if (inner == 2048) {
        return width == 1344;
    }
    if (inner != kFiGlmQbInner && inner != 512) {
        return false;
    }
    const auto headWidth = inner == kFiGlmQbInner ? kFiGlmQHeadWidth : kFiGlmKvHeadWidth;
    const auto heads = width / headWidth;
    return width > 0 && width % headWidth == 0 && heads > 0 && kFiGlmFullHeads % heads == 0;
}

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const auto* activations = context->GetInputShape(0);
    const auto* weight = context->GetInputShape(1);
    auto* projection = context->GetOutputShape(0);
    if (!activations || !weight || !projection ||
        activations->GetDimNum() != 2 || weight->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const auto tokens = activations->GetDim(0);
    const auto inner = activations->GetDim(1);
    const auto width = weight->GetDim(0);
    const auto weightInner = weight->GetDim(1);
    if (tokens == 0 || tokens > 16384 ||
        (inner >= 0 && weightInner >= 0 && inner != weightInner) ||
        (width >= 0 && weightInner >= 0 && !IsProjectionShape(width, weightInner))) {
        return ge::GRAPH_FAILED;
    }
    projection->SetDimNum(2);
    projection->SetDim(0, tokens);
    projection->SetDim(1, width);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    return context->SetOutputDataType(0, ge::DT_BF16);
}
}  // namespace

ge::graphStatus FiGlmImage2MlaPrologProjectTiling(gert::TilingContext* context)
{
    const auto* activations = context->GetInputShape(0);
    const auto* weight = context->GetInputShape(1);
    const auto* projection = context->GetOutputShape(0);
    if (!IsDenseMatrix(activations) || !IsDenseMatrix(weight) || !IsDenseMatrix(projection) ||
        !context->GetPlatformInfo()) {
        return ge::GRAPH_FAILED;
    }
    const auto tokens = activations->GetStorageShape().GetDim(0);
    const auto inner = activations->GetStorageShape().GetDim(1);
    const auto width = weight->GetStorageShape().GetDim(0);
    if (tokens < 1 || tokens > 16384 || !IsProjectionShape(width, inner) ||
        weight->GetStorageShape().GetDim(1) != inner ||
        projection->GetStorageShape().GetDim(0) != tokens ||
        projection->GetStorageShape().GetDim(1) != width) {
        return ge::GRAPH_FAILED;
    }

    auto* tiling = context->GetTilingData<FiGlmImage2MlaPrologProjectTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const auto cores = platform.GetCoreNumAic();
    const auto wideTiles = ((tokens + kFiGlmQbLargeTileM - 1) / kFiGlmQbLargeTileM) *
                           ((width + kFiGlmQbLargeTileN - 1) / kFiGlmQbLargeTileN);
    const bool largeQb = inner == kFiGlmQbInner && tokens >= kFiGlmQbLargeMinTokens && wideTiles >= cores;
    const auto tileM = largeQb ? kFiGlmQbLargeTileM : kFiGlmProjectTileM;
    const auto tileN = largeQb ? kFiGlmQbLargeTileN : kFiGlmProjectTileN;
    const auto tileCount = static_cast<uint32_t>(
        ((tokens + tileM - 1) / tileM) * ((width + tileN - 1) / tileN));
    const auto blockDim = std::min(cores, tileCount);
    if (!tiling || !workspace || blockDim == 0) {
        return ge::GRAPH_FAILED;
    }
    *tiling = {kFiGlmProjectTilingVersion, static_cast<uint32_t>(tokens),
               static_cast<uint32_t>(width), static_cast<uint32_t>(inner)};
    workspace[0] = 0;
    context->SetBlockDim(blockDim);
    context->SetTilingKey(largeQb ? 1 : 0);
    return ge::GRAPH_SUCCESS;
}

namespace ops {
class FiGlmImage2MlaPrologProject : public OpDef {
public:
    explicit FiGlmImage2MlaPrologProject(const char* name) : OpDef(name)
    {
        Input("activations").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        Input("weight").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        Output("projection").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        SetInferShape(InferShape).SetInferDataType(InferDataType);
        OpAICoreConfig config;
        config.DynamicShapeSupportFlag(true);
        AICore().SetTiling(FiGlmImage2MlaPrologProjectTiling).AddConfig(FI_STRING(FI_COMPUTE_UNIT), config);
    }
};

OP_ADD(FiGlmImage2MlaPrologProject);
}  // namespace ops
