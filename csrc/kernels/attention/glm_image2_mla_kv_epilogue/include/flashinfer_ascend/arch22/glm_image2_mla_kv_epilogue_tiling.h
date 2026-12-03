#pragma once

#include <cstdint>

namespace FiGlmKv {

inline constexpr uint32_t kHeads = 20;
inline constexpr uint32_t kHead = 256;
inline constexpr uint32_t kContent = 192;
inline constexpr uint32_t kRope = kHead - kContent;
inline constexpr uint32_t kPackedA = 1344;
inline constexpr uint32_t kPackedKvHead = kContent + kHead;
inline constexpr uint32_t kLatentWidth = 512;
inline constexpr uint32_t kWeightRows = kHeads * kPackedKvHead;
inline constexpr uint32_t kOutputRow = kHeads * kHead;
inline constexpr uint32_t kMaxTokens = 16384;
inline constexpr uint32_t kTilingVersion = 1;

}  // namespace FiGlmKv

struct FiGlmImage2MlaKvEpilogueTilingData {
    uint32_t version;
    uint32_t tokens;
    uint32_t prefix;
    uint32_t frequencies;
    uint32_t headsPerTask;
};
