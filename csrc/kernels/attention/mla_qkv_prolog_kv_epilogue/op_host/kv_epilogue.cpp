#include <algorithm>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "flashinfer_ascend/arch22/mla_qkv_prolog_kv_epilogue_tiling.h"

#define FI_STRING_INNER(value) #value
#define FI_STRING(value) FI_STRING_INNER(value)

namespace {
using namespace FiMlaQkvPrologKv;

bool IsDense(const gert::StorageShape* tensor)
{
    return tensor && tensor->GetStorageShape() == tensor->GetOriginShape();
}

bool IsSupportedHeadCount(int64_t heads)
{
    return heads > 0 && kMaxHeads % heads == 0;
}

bool IsHeadTensor(const gert::Shape* tensor, int64_t rows, int64_t heads, bool allowDynamic = false)
{
    if (!tensor || tensor->GetDimNum() != 3) {
        return false;
    }
    const auto matches = [allowDynamic](int64_t actual, int64_t expected) {
        return actual == expected || (allowDynamic && (actual == -1 || expected == -1));
    };
    return matches(tensor->GetDim(0), rows) &&
           matches(tensor->GetDim(1), heads) && matches(tensor->GetDim(2), kHead);
}

bool IsMatrix(const gert::Shape* tensor, int64_t rows, int64_t columns)
{
    return tensor && tensor->GetDimNum() == 2 &&
           tensor->GetDim(0) == rows && tensor->GetDim(1) == columns;
}

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const auto* q = context->GetInputShape(2);
    const auto* prefixK = context->GetOptionalInputShape(6);
    const auto* prefixV = context->GetOptionalInputShape(7);
    if (!q || q->GetDimNum() != 3 || (prefixK == nullptr) != (prefixV == nullptr)) {
        return ge::GRAPH_FAILED;
    }
    const auto tokens = q->GetDim(0);
    const auto heads = q->GetDim(1);
    const auto prefix = prefixK && prefixK->GetDimNum() == 3 ? prefixK->GetDim(0) : 0;
    if ((heads != -1 && !IsSupportedHeadCount(heads)) ||
        (tokens != -1 && (tokens < 1 || tokens > kMaxTokens)) ||
        prefix < -1 || prefix > kMaxTokens ||
        !IsHeadTensor(q, tokens, heads, true) ||
        (prefixK && (!IsHeadTensor(prefixK, prefix, heads, true) ||
                     !IsHeadTensor(prefixV, prefix, heads, true)))) {
        return ge::GRAPH_FAILED;
    }

    const auto total = tokens == -1 || prefix == -1 ? -1 : tokens + prefix;
    for (size_t i = 0; i < 3; ++i) {
        auto* output = context->GetOutputShape(i);
        if (!output) {
            return ge::GRAPH_FAILED;
        }
        output->SetDimNum(3);
        output->SetDim(0, i == 0 ? tokens : total);
        output->SetDim(1, heads);
        output->SetDim(2, kHead);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    for (size_t i = 0; i < 3; ++i) {
        if (context->SetOutputDataType(i, ge::DT_BF16) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}
}  // namespace

ge::graphStatus FiMlaQkvPrologKvEpilogueTiling(gert::TilingContext* context)
{
    const auto* latent = context->GetInputShape(0);
    const auto* weight = context->GetInputShape(1);
    const auto* qProjection = context->GetInputShape(2);
    const auto* packedA = context->GetInputShape(3);
    const auto* cos = context->GetInputShape(4);
    const auto* sin = context->GetInputShape(5);
    const auto* prefixK = context->GetOptionalInputShape(6);
    const auto* prefixV = context->GetOptionalInputShape(7);
    const auto* q = context->GetOutputShape(0);
    const auto* k = context->GetOutputShape(1);
    const auto* v = context->GetOutputShape(2);
    if (!context->GetPlatformInfo() ||
        !IsDense(latent) || !IsDense(weight) || !IsDense(qProjection) || !IsDense(packedA) ||
        !IsDense(cos) || !IsDense(sin) || !IsDense(q) || !IsDense(k) || !IsDense(v) ||
        (prefixK == nullptr) != (prefixV == nullptr) ||
        (prefixK && (!IsDense(prefixK) || !IsDense(prefixV)))) {
        return ge::GRAPH_FAILED;
    }

    const auto& qShape = qProjection->GetStorageShape();
    const auto& cosShape = cos->GetStorageShape();
    if (qShape.GetDimNum() != 3 || cosShape.GetDimNum() != 2 ||
        (prefixK && prefixK->GetStorageShape().GetDimNum() != 3)) {
        return ge::GRAPH_FAILED;
    }

    const auto tokens = qShape.GetDim(0);
    const auto heads = qShape.GetDim(1);
    const auto prefix = prefixK ? prefixK->GetStorageShape().GetDim(0) : 0;
    const auto frequencies = cosShape.GetDim(1);
    if (tokens < 1 || tokens > kMaxTokens || prefix < 0 || prefix > kMaxTokens || !IsSupportedHeadCount(heads) ||
        (frequencies != 32 && frequencies != 64) ||
        !IsHeadTensor(&qShape, tokens, heads) ||
        !IsMatrix(&packedA->GetStorageShape(), tokens, kPackedA) ||
        !IsMatrix(&latent->GetStorageShape(), tokens, kLatentWidth) ||
        !IsMatrix(&weight->GetStorageShape(), heads * kPackedKvHead, kLatentWidth) ||
        !IsMatrix(&cosShape, tokens, frequencies) ||
        !IsMatrix(&sin->GetStorageShape(), tokens, frequencies) ||
        (prefixK && (!IsHeadTensor(&prefixK->GetStorageShape(), prefix, heads) ||
                     !IsHeadTensor(&prefixV->GetStorageShape(), prefix, heads))) ||
        !IsHeadTensor(&q->GetStorageShape(), tokens, heads) ||
        !IsHeadTensor(&k->GetStorageShape(), tokens + prefix, heads) ||
        !IsHeadTensor(&v->GetStorageShape(), tokens + prefix, heads)) {
        return ge::GRAPH_FAILED;
    }

    auto* tiling = context->GetTilingData<FiMlaQkvPrologKvEpilogueTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const uint32_t cores = platform.GetCoreNumAic();
    const uint32_t vectorCores = platform.GetCoreNumAiv();
    if (!tiling || !workspace || cores == 0 || vectorCores != 2 * cores) {
        return ge::GRAPH_FAILED;
    }
    const auto tokenCount = static_cast<uint32_t>(tokens);
    const auto prefixCount = static_cast<uint32_t>(prefix);
    const auto headCount = static_cast<uint32_t>(heads);
    // At 40 tokens the whole-token RoPE tasks already keep 40 AIVs busy.
    // Splitting across 48 AIVs here repeats each token's shared K rotation.
    const uint32_t wholeTokenThreshold = cores == 24 ? 40 : vectorCores;
    const uint32_t headsPerTask = tokenCount >= wholeTokenThreshold ? headCount : std::min(headCount, 5U);
    *tiling = {kTilingVersion, tokenCount, prefixCount, static_cast<uint32_t>(frequencies), headCount, headsPerTask};
    workspace[0] = platform.GetLibApiWorkSpaceSize();
    context->SetBlockDim(cores);
    context->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}

namespace ops {
class FiMlaQkvPrologKvEpilogue : public OpDef {
public:
    explicit FiMlaQkvPrologKvEpilogue(const char* name) : OpDef(name)
    {
        const auto addInput = [this](const char* name, ge::DataType dtype, bool optional = false) {
            Input(name).ParamType(optional ? OPTIONAL : REQUIRED).DataType({dtype})
                .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        };
        addInput("kv_latent", ge::DT_BF16);
        addInput("weight_kv_b", ge::DT_BF16);
        addInput("q_projection", ge::DT_BF16);
        addInput("packed_a", ge::DT_BF16);
        addInput("cos", ge::DT_FLOAT);
        addInput("sin", ge::DT_FLOAT);
        addInput("prefix_k", ge::DT_BF16, true);
        addInput("prefix_v", ge::DT_BF16, true);
        for (const char* name : {"q", "k", "v"}) {
            Output(name).ParamType(REQUIRED).DataType({ge::DT_BF16})
                .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        }
        SetInferShape(InferShape).SetInferDataType(InferDataType);
        OpAICoreConfig config;
        config.DynamicShapeSupportFlag(true);
        AICore().SetTiling(FiMlaQkvPrologKvEpilogueTiling).AddConfig(FI_STRING(FI_COMPUTE_UNIT), config);
    }
};

OP_ADD(FiMlaQkvPrologKvEpilogue);
}  // namespace ops
