#pragma once

#include <cstdint>

constexpr uint32_t kFiGlmHidden = 2048;
constexpr uint32_t kFiGlmMaxRows = 16384;

struct FiGlmImage2MlaInputNormTilingData {
    uint32_t rows;
    float epsilon;
};
