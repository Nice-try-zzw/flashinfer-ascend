#pragma once

#include <cstdint>

namespace FiGlmLatent {
inline constexpr uint32_t kHidden = 2048;
inline constexpr uint32_t kQWidth = 768;
inline constexpr uint32_t kKvWidth = 512;
inline constexpr uint32_t kLatentWidth = kQWidth + kKvWidth;
inline constexpr uint32_t kPackedWidth = 1344;
inline constexpr uint32_t kTileM = 64;
inline constexpr uint32_t kTileN = 128;
inline constexpr uint32_t kMaxShortTokens = 128;
inline constexpr uint32_t kWideTileM = 128;
inline constexpr uint32_t kWideTileN = 256;
inline constexpr uint32_t kTilesPerWave = 4;
inline constexpr uint32_t kWideMinTokens = kTilesPerWave * kWideTileM;
inline constexpr uint32_t kMaxFusedTokens = 16384;
inline constexpr uint32_t kTilingVersion = 1;
}  // namespace FiGlmLatent

struct FiGlmImage2MlaLatentTilingData {
    uint32_t version;
    uint32_t tokens;
    float epsQ;
    float epsKv;
};
