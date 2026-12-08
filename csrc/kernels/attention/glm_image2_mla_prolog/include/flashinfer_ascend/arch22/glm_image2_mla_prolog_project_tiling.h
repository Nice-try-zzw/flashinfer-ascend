#pragma once

#include <cstdint>

#ifndef FI_GLM_PROJECT_TILE_M
#define FI_GLM_PROJECT_TILE_M 64
#endif

inline constexpr uint32_t kFiGlmProjectTileM = FI_GLM_PROJECT_TILE_M;
inline constexpr uint32_t kFiGlmProjectTileN = 128;
inline constexpr uint32_t kFiGlmProjectTileK = 256;
inline constexpr uint32_t kFiGlmQHeadWidth = 256;
inline constexpr uint32_t kFiGlmKvHeadWidth = 448;
inline constexpr uint32_t kFiGlmFullHeads = 20;
inline constexpr uint32_t kFiGlmQbInner = 768;
inline constexpr uint32_t kFiGlmQbLargeMinTokens = 256;
inline constexpr uint32_t kFiGlmQbLargeTileM = 128;
inline constexpr uint32_t kFiGlmQbLargeTileN = 256;
inline constexpr uint32_t kFiGlmProjectTilingVersion = 1;

struct FiGlmImage2MlaPrologProjectTilingData {
    uint32_t version;
    uint32_t tokens;
    uint32_t width;
    uint32_t inner;
};
