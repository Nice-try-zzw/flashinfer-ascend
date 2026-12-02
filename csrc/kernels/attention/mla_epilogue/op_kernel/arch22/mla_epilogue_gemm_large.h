/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mla_epilogue_gemm.h
 * \brief mla_epilogue AIC 侧 CATLASS 大 S 模板实现：GEMM1 / GEMM2
 *
 * 约束：
 *  - 仅在 ASCEND_IS_AIC 分支内构造/调用；Arch::Resource<Arch::AtlasA2> 由 Kernel 入口在 AIC 分支提供；
 *  - GEMM1：A/B RowMajor，C layout::zN（Cube NZ），供 GEMM2 直接作为 A 读取；
 *  - GEMM2：A layout::zN，B ColumnMajor（w2 物理 [N,K]），C RowMajor 直接写 y；
 *  - 每核 N 分核与 Host tiling 的 n0/curN 保持一致；M 方向按编译期 L1 tile 循环；
 *  - 本文件不含 SyncAll；AIV→AIC 的唯一屏障在 Kernel 入口。
 */

#ifndef __MLA_EPILOGUE_GEMM_LARGE_H__
#define __MLA_EPILOGUE_GEMM_LARGE_H__

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "mla_epilogue_tiling_data.h"

#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/layout/layout.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"
#include "mla_epilogue_catlass_unit_flag_event_fix.h"

namespace NsMlaEpilogue {
using namespace AscendC;
using Catlass::GemmCoord;

using CatlassElement = bfloat16_t;
using CatlassArch = Catlass::Arch::AtlasA2;

// ---------------------------------------------------------------------------
// GEMM1: r[g][M,K1] @ w1[g][K1,N1] -> c[g][M,N1], C 为 Cube NZ
// ---------------------------------------------------------------------------
using G1PolicyLarge = Catlass::Gemm::MmadPingpong<CatlassArch, true, false, 1, false, 2, 2, 3, 2>;
using G1L1ShapeLarge = tla::Shape<tla::Int<160>, tla::Int<192>, tla::Int<256>>;
using G1L0ShapeLarge = tla::Shape<tla::Int<160>, tla::Int<192>, tla::Int<64>>;
using G1TileCopyLarge = Catlass::Gemm::Tile::PackedTileCopyTla<
    CatlassArch, CatlassElement, Catlass::layout::RowMajor, CatlassElement, Catlass::layout::RowMajor,
    CatlassElement, Catlass::layout::zN>;
using G1BlockLarge = Catlass::Gemm::Block::BlockMmadTla<
    G1PolicyLarge, G1L1ShapeLarge, G1L0ShapeLarge, CatlassElement, CatlassElement, CatlassElement, void, G1TileCopyLarge>;
// nzConv 路径：w1 预置为 zN（[N1/16][K1][16]），B 的 GM 布局直接是 zN，省掉每 tile 的 ND->zN 重排。
using G1TileCopyNzLarge = Catlass::Gemm::Tile::PackedTileCopyTla<
    CatlassArch, CatlassElement, Catlass::layout::RowMajor, CatlassElement, Catlass::layout::zN,
    CatlassElement, Catlass::layout::zN>;
using G1BlockNzLarge = Catlass::Gemm::Block::BlockMmadTla<
    G1PolicyLarge, G1L1ShapeLarge, G1L0ShapeLarge, CatlassElement, CatlassElement, CatlassElement, void,
    G1TileCopyNzLarge>;

// ---------------------------------------------------------------------------
// GEMM2: c[M,K2] @ w2[N2,K2]^T -> y[M,N2], A 为 Cube NZ，B 用 ColumnMajor 表达转置
// ---------------------------------------------------------------------------
using G2PolicyLarge = Catlass::Gemm::MmadPingpong<CatlassArch, true, false, 1, false, 2, 3, 3, 2>;
using G2L1ShapeLarge = tla::Shape<tla::Int<128>, tla::Int<224>, tla::Int<256>>;
using G2L0ShapeLarge = tla::Shape<tla::Int<128>, tla::Int<224>, tla::Int<64>>;
using G2TileCopyLarge = Catlass::Gemm::Tile::PackedTileCopyTla<
    CatlassArch, CatlassElement, Catlass::layout::zN, CatlassElement, Catlass::layout::ColumnMajor,
    CatlassElement, Catlass::layout::RowMajor>;
using G2BlockLarge = Catlass::Gemm::Block::BlockMmadTla<
    G2PolicyLarge, G2L1ShapeLarge, G2L0ShapeLarge, CatlassElement, CatlassElement, CatlassElement, void, G2TileCopyLarge>;
// nzConv 路径：w2 预置为 nZ（[K2/16][N2][16]），B 的 GM 布局直接是 nZ。
using G2TileCopyNzLarge = Catlass::Gemm::Tile::PackedTileCopyTla<
    CatlassArch, CatlassElement, Catlass::layout::zN, CatlassElement, Catlass::layout::nZ,
    CatlassElement, Catlass::layout::RowMajor>;
using G2BlockNzLarge = Catlass::Gemm::Block::BlockMmadTla<
    G2PolicyLarge, G2L1ShapeLarge, G2L0ShapeLarge, CatlassElement, CatlassElement, CatlassElement, void,
    G2TileCopyNzLarge>;

/**
 * @brief AIC 侧 CATLASS 计算上下文
 *
 * 由 Kernel 入口在 ASCEND_IS_AIC 分支内构造；resource 的生命周期覆盖两次 GEMM。
 * BlockMmadTla 使用局部作用域依次构造/析构，确保 L0/L0C 与 event ID 不会同时占用。
 */
class AicContextLarge {
public:
    __aicore__ inline explicit AicContextLarge(Catlass::Arch::Resource<CatlassArch>& resource) : resource_(resource) {}

    __aicore__ inline void Init(const MlaEpilogueTilingData& td, GM_ADDR userWs, GM_ADDR w1, GM_ADDR w2, GM_ADDR y)
    {
        rGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(userWs + td.rOffset));
        cGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(userWs + td.cOffset));
        w1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w1));
        w2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w2));
        w1NzGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(userWs + td.w1NzOffset));
        w2NzGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(userWs + td.w2NzOffset));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y));
    }

    /**
     * @brief AIC 自转换：每核只把本核 Gemm1 消费的 w1 N panel 从 GM ND 经 L1 转为 GM zN。
     *
     * 与 Gemm1 的 (g, n0, curN) 所有权完全相同，因此不需要任何跨 AIC 的 w1 就绪屏障。
     * 转换使用 resource_.l1Buf 的两个 192 KiB 原始槽；两槽都 Drain（MTE3_MTE2）并
     * PipeBarrier 之后，Gemm1 才可安全复用同一 L1 区间（顺序执行、无并发 L1 生命周期）。
     * 前置条件由 Host tiling 保证：24 AIC / nSplit=3 / 单核 panel <= 384。
     */
    __aicore__ inline void ConvertW1Self(const MlaEpilogueTilingData& td)
    {
        constexpr uint32_t K_CHUNK = 256U;
        constexpr uint32_t MAX_PANEL_N = 384U;
        static_assert(MAX_PANEL_N == 24U * MLA_ALIGN16,
                      "24 AIC = 8 groups x nSplit 3; the last panel is 24 x 16 elements");
        static_assert(2U * K_CHUNK * MAX_PANEL_N * sizeof(bfloat16_t) <= CatlassArch::L1_SIZE,
                      "AIC self-convert L1 slots overflow");
        const uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
        if (coreIdx >= td.gemm1UsedCores) {
            return;
        }
        const uint32_t nSplit = td.gemm1CoresPerBatch;
        if (nSplit == 0U) {
            return; // Host tiling 不允许该组合；防御性返回，不写任何未定义地址
        }
        const uint32_t g = coreIdx / nSplit;
        const uint32_t nIdx = coreIdx - g * nSplit;
        const bool isLast = ((nIdx + 1U) >= nSplit);
        const uint32_t nUnits = isLast ? td.gemm1NUnitsLast : td.gemm1NUnitsBase;
        const uint32_t n0 = MLA_ALIGN16 * (isLast ? ((nSplit - 1U) * td.gemm1NUnitsBase) :
                                                     (nIdx * td.gemm1NUnitsBase));
        const uint32_t curN = MLA_ALIGN16 * nUnits;

        Nd2NzParams params;
        params.ndNum = 1U;
        params.nValue = K_CHUNK;
        params.dValue = curN;
        params.srcNdMatrixStride = 0U;
        params.srcDValue = MLA_N1;
        params.dstNzC0Stride = K_CHUNK;
        params.dstNzNStride = 1U;
        params.dstNzMatrixStride = 0U;
        const event_t mte2ToMte3[2] = {EVENT_ID0, EVENT_ID1};
        const event_t mte3ToMte2[2] = {EVENT_ID2, EVENT_ID3};
        bool pending[2] = {false, false};
        uint32_t slot = 0U;
        for (uint32_t k0 = 0U; k0 < MLA_K1; k0 += K_CHUNK) {
            if (pending[slot]) {
                WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2[slot]);
                pending[slot] = false;
            }
            auto l1 = resource_.l1Buf.GetBufferByByte<bfloat16_t>(slot * K_CHUNK * MAX_PANEL_N *
                                                                  sizeof(bfloat16_t));
            const uint64_t srcOff = static_cast<uint64_t>(g) * MLA_K1 * MLA_N1 +
                                    static_cast<uint64_t>(k0) * MLA_N1 + n0;
            DataCopy(l1, w1Gm_[srcOff], params);
            SetFlag<HardEvent::MTE2_MTE3>(mte2ToMte3[slot]);
            WaitFlag<HardEvent::MTE2_MTE3>(mte2ToMte3[slot]);
            for (uint32_t nGrp = 0U; nGrp < curN / MLA_ALIGN16; ++nGrp) {
                const uint64_t dstOff = static_cast<uint64_t>(g) * MLA_K1 * MLA_N1 +
                                        (static_cast<uint64_t>(n0 / MLA_ALIGN16 + nGrp) * MLA_K1 + k0) *
                                            MLA_ALIGN16;
                DataCopy(w1NzGm_[dstOff], l1[nGrp * K_CHUNK * MLA_ALIGN16], K_CHUNK * MLA_ALIGN16);
            }
            SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2[slot]);
            pending[slot] = true;
            slot ^= 1U;
        }
        for (uint32_t s = 0U; s < 2U; ++s) {
            if (pending[s]) {
                WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2[s]);
            }
        }
        PipeBarrier<PIPE_ALL>(); // 所有 L1 槽的 MTE3 完成，之后 Gemm1 可复用整块 L1
    }

    /**
     * @brief GEMM1：每核固定 (g, n0, curN)，循环 M tile 与 N tile。
     *        C 为 layout::zN，物理布局 [N/16][M/16][16][16]。
     */
    template <bool Nz>
    __aicore__ inline void Gemm1(const MlaEpilogueTilingData& td)
    {
        const uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
        if (coreIdx >= td.gemm1UsedCores) {
            return;
        }
        const uint32_t nSplit = td.gemm1CoresPerBatch;
        const uint32_t g = coreIdx / nSplit;
        const uint32_t nIdx = coreIdx - g * nSplit;
        const bool isLast = ((nIdx + 1U) >= nSplit);
        const uint32_t nUnits = isLast ? td.gemm1NUnitsLast : td.gemm1NUnitsBase;
        const uint32_t n0 = MLA_ALIGN16 * (isLast ? ((nSplit - 1U) * td.gemm1NUnitsBase) :
                                                     (nIdx * td.gemm1NUnitsBase));
        const uint32_t curN = MLA_ALIGN16 * nUnits;

        auto gA = rGm_[static_cast<uint64_t>(g) * td.paddedM * MLA_K1];
        auto gC = cGm_[static_cast<uint64_t>(g) * MLA_N1 * td.paddedM];
        auto layoutA = tla::MakeLayout<CatlassElement, Catlass::layout::RowMajor>(td.paddedM, MLA_K1);
        auto layoutC = tla::MakeLayout<CatlassElement, Catlass::layout::zN>(td.paddedM, MLA_N1);
        auto tensorA = tla::MakeTensor(gA, layoutA, Catlass::Arch::PositionGM{});
        auto tensorC = tla::MakeTensor(gC, layoutC, Catlass::Arch::PositionGM{});
        constexpr uint32_t kM = tla::get<0>(G1L1ShapeLarge{});
        constexpr uint32_t kN = tla::get<1>(G1L1ShapeLarge{});

        if constexpr (Nz) {
            // B 已由 AIV 预转换为 zN，直接按 zN 布局读取。
            auto gB = w1NzGm_[static_cast<uint64_t>(g) * MLA_K1 * MLA_N1];
            auto layoutB = tla::MakeLayout<CatlassElement, Catlass::layout::zN>(MLA_K1, MLA_N1);
            auto tensorB = tla::MakeTensor(gB, layoutB, Catlass::Arch::PositionGM{});
            UnitFlagEventInitBlock<G1BlockNzLarge> blockMmad(resource_);
            for (uint32_t m0 = 0U; m0 < td.totalS; m0 += kM) {
                const uint32_t mAct = min(kM, td.totalS - m0);
                auto tileA = tla::GetTile(tensorA, tla::MakeCoord(m0, 0U), tla::MakeShape(mAct, MLA_K1));
                for (uint32_t nOff = 0U; nOff < curN; nOff += kN) {
                    const uint32_t nAct = min(kN, curN - nOff);
                    auto tileB = tla::GetTile(tensorB, tla::MakeCoord(0U, n0 + nOff),
                                              tla::MakeShape(MLA_K1, nAct));
                    auto tileC = tla::GetTile(tensorC, tla::MakeCoord(m0, n0 + nOff),
                                              tla::MakeShape(mAct, nAct));
                    blockMmad(tileA, tileB, tileC, GemmCoord{mAct, nAct, MLA_K1});
                }
            }
        } else {
            auto gB = w1Gm_[static_cast<uint64_t>(g) * MLA_K1 * MLA_N1];
            auto layoutB = tla::MakeLayout<CatlassElement, Catlass::layout::RowMajor>(MLA_K1, MLA_N1);
            auto tensorB = tla::MakeTensor(gB, layoutB, Catlass::Arch::PositionGM{});
            UnitFlagEventInitBlock<G1BlockLarge> blockMmad(resource_);
            for (uint32_t m0 = 0U; m0 < td.totalS; m0 += kM) {
                const uint32_t mAct = min(kM, td.totalS - m0);
                auto tileA = tla::GetTile(tensorA, tla::MakeCoord(m0, 0U), tla::MakeShape(mAct, MLA_K1));
                for (uint32_t nOff = 0U; nOff < curN; nOff += kN) {
                    const uint32_t nAct = min(kN, curN - nOff);
                    auto tileB = tla::GetTile(tensorB, tla::MakeCoord(0U, n0 + nOff),
                                              tla::MakeShape(MLA_K1, nAct));
                    auto tileC = tla::GetTile(tensorC, tla::MakeCoord(m0, n0 + nOff),
                                              tla::MakeShape(mAct, nAct));
                    blockMmad(tileA, tileB, tileC, GemmCoord{mAct, nAct, MLA_K1});
                }
            }
        }
    }

    /**
     * @brief GEMM2：默认每核固定 N；mode3/mode2 RotateMN 按 M 静态轮转，A 直接读 GEMM1 的 zN 输出。
     */
    template <bool Nz, bool Stage1Partition, bool RotateMN = false>
    __aicore__ inline void Gemm2(const MlaEpilogueTilingData& td)
    {
        const uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
        if (coreIdx >= td.gemm2UsedCores) {
            return;
        }
        uint32_t n0;
        uint32_t curN;
        if (Stage1Partition && (td.aicUsedCores == 24U) && (td.gemm2UsedCores == 24U)) {
            // Stage001 only on ND paths; the full-NZ path keeps its original partition.
            // 22*224 + 2*96 = 5120; only the two N96 cores use the K/16 fallback.
            constexpr uint32_t FAST_CORES = 22U;
            constexpr uint32_t FAST_N = 224U;
            constexpr uint32_t TAIL_N = 96U;
            static_assert(FAST_CORES * FAST_N + 2U * TAIL_N == MLA_N2, "G2 N partition must cover N2");
            if (coreIdx < FAST_CORES) {
                n0 = coreIdx * FAST_N;
                curN = FAST_N;
            } else {
                n0 = FAST_CORES * FAST_N + (coreIdx - FAST_CORES) * TAIL_N;
                curN = TAIL_N;
            }
        } else {
            const uint32_t hasRem = (coreIdx < td.gemm2NUnitsRem) ? 1U : 0U;
            const uint32_t nUnits = td.gemm2NUnitsBase + hasRem;
            n0 = MLA_ALIGN16 * (coreIdx * td.gemm2NUnitsBase +
                                ((coreIdx < td.gemm2NUnitsRem) ? coreIdx : td.gemm2NUnitsRem));
            curN = MLA_ALIGN16 * nUnits;
        }

        auto gA = cGm_[0];
        auto gC = yGm_[0];
        auto layoutA = tla::MakeLayout<CatlassElement, Catlass::layout::zN>(td.paddedM, MLA_K2);
        auto layoutC = tla::MakeLayout<CatlassElement, Catlass::layout::RowMajor>(td.totalS, MLA_N2);
        auto tensorA = tla::MakeTensor(gA, layoutA, Catlass::Arch::PositionGM{});
        auto tensorC = tla::MakeTensor(gC, layoutC, Catlass::Arch::PositionGM{});
        constexpr uint32_t kM = tla::get<0>(G2L1ShapeLarge{});

        if constexpr (Nz) {
            // B 已由 AIV 预转换为 nZ，直接按 nZ 布局读取。
            auto gB = w2NzGm_[0];
            auto layoutB = tla::MakeLayout<CatlassElement, Catlass::layout::nZ>(MLA_K2, MLA_N2);
            auto tensorB = tla::MakeTensor(gB, layoutB, Catlass::Arch::PositionGM{});
            if constexpr (RotateMN) {
                if ((td.aicUsedCores == 24U) && (td.gemm2UsedCores == 24U)) {
                    UnitFlagEventInitBlock<G2BlockNzLarge> blockMmad(resource_);
                    uint32_t rotatePanel = coreIdx;
                    for (uint32_t m0 = 0U; m0 < td.totalS; m0 += kM) {
                        const uint32_t mAct = min(kM, td.totalS - m0);
                        // Full-NZ keeps host base/remainder panels: 8xN224 + 16xN208 at 24 cores.
                        const uint32_t hasRem = (rotatePanel < td.gemm2NUnitsRem) ? 1U : 0U;
                        const uint32_t remBefore = (rotatePanel < td.gemm2NUnitsRem) ? rotatePanel : td.gemm2NUnitsRem;
                        const uint32_t callN = MLA_ALIGN16 * (td.gemm2NUnitsBase + hasRem);
                        const uint32_t callN0 = MLA_ALIGN16 * (rotatePanel * td.gemm2NUnitsBase + remBefore);
                        auto tileA = tla::GetTile(tensorA, tla::MakeCoord(m0, 0U), tla::MakeShape(mAct, MLA_K2));
                        auto tileB = tla::GetTile(tensorB, tla::MakeCoord(0U, callN0), tla::MakeShape(MLA_K2, callN));
                        auto tileC = tla::GetTile(tensorC, tla::MakeCoord(m0, callN0), tla::MakeShape(mAct, callN));
                        blockMmad(tileA, tileB, tileC, GemmCoord{mAct, callN, MLA_K2});
                        // p=(core+11*m)%24; gcd(11,24)=1 and one subtraction suffices.
                        rotatePanel += 11U;
                        if (rotatePanel >= 24U) {
                            rotatePanel -= 24U;
                        }
                    }
                    return;
                }
            }
            UnitFlagEventInitBlock<G2BlockNzLarge> blockMmad(resource_);
            for (uint32_t m0 = 0U; m0 < td.totalS; m0 += kM) {
                const uint32_t mAct = min(kM, td.totalS - m0);
                auto tileA = tla::GetTile(tensorA, tla::MakeCoord(m0, 0U), tla::MakeShape(mAct, MLA_K2));
                auto tileB = tla::GetTile(tensorB, tla::MakeCoord(0U, n0), tla::MakeShape(MLA_K2, curN));
                auto tileC = tla::GetTile(tensorC, tla::MakeCoord(m0, n0), tla::MakeShape(mAct, curN));
                blockMmad(tileA, tileB, tileC, GemmCoord{mAct, curN, MLA_K2});
            }
        } else {
            if constexpr (RotateMN && Stage1Partition) {
                if ((td.aicUsedCores == 24U) && (td.gemm2UsedCores == 24U)) {
                    auto gB = w2Gm_[0];
                    auto layoutB = tla::MakeLayout<CatlassElement, Catlass::layout::ColumnMajor>(MLA_K2, MLA_N2);
                    auto tensorB = tla::MakeTensor(gB, layoutB, Catlass::Arch::PositionGM{});
                    UnitFlagEventInitBlock<G2BlockLarge> blockMmad(resource_);
                    uint32_t rotatePanel = coreIdx;
                    for (uint32_t m0 = 0U; m0 < td.totalS; m0 += kM) {
                        const uint32_t mAct = min(kM, td.totalS - m0);
                        // p=(core+11*m)%24, updated without division; gcd(11,24)=1.
                        const uint32_t callN = (rotatePanel < 22U) ? 224U : 96U;
                        const uint32_t callN0 = (rotatePanel < 22U) ? (rotatePanel * 224U) :
                                                (4928U + (rotatePanel - 22U) * 96U);
                        auto tileA = tla::GetTile(tensorA, tla::MakeCoord(m0, 0U), tla::MakeShape(mAct, MLA_K2));
                        auto tileB = tla::GetTile(tensorB, tla::MakeCoord(0U, callN0), tla::MakeShape(MLA_K2, callN));
                        auto tileC = tla::GetTile(tensorC, tla::MakeCoord(m0, callN0), tla::MakeShape(mAct, callN));
                        blockMmad(tileA, tileB, tileC, GemmCoord{mAct, callN, MLA_K2});
                        rotatePanel += 11U;
                        if (rotatePanel >= 24U) {
                            rotatePanel -= 24U;
                        }
                    }
                    return;
                }
            }
            auto gB = w2Gm_[0];
            auto layoutB = tla::MakeLayout<CatlassElement, Catlass::layout::ColumnMajor>(MLA_K2, MLA_N2);
            auto tensorB = tla::MakeTensor(gB, layoutB, Catlass::Arch::PositionGM{});
            UnitFlagEventInitBlock<G2BlockLarge> blockMmad(resource_);
            for (uint32_t m0 = 0U; m0 < td.totalS; m0 += kM) {
                const uint32_t mAct = min(kM, td.totalS - m0);
                auto tileA = tla::GetTile(tensorA, tla::MakeCoord(m0, 0U), tla::MakeShape(mAct, MLA_K2));
                auto tileB = tla::GetTile(tensorB, tla::MakeCoord(0U, n0), tla::MakeShape(MLA_K2, curN));
                auto tileC = tla::GetTile(tensorC, tla::MakeCoord(m0, n0), tla::MakeShape(mAct, curN));
                blockMmad(tileA, tileB, tileC, GemmCoord{mAct, curN, MLA_K2});
            }
        }
    }

private:
    Catlass::Arch::Resource<CatlassArch>& resource_;

    GlobalTensor<bfloat16_t> rGm_;  // [8, paddedM, 4096]
    GlobalTensor<bfloat16_t> cGm_;  // zN: [8192/16][paddedM/16][16][16]
    GlobalTensor<bfloat16_t> w1Gm_;   // [8, 4096, 1024]
    GlobalTensor<bfloat16_t> w2Gm_;   // [5120, 8192]
    GlobalTensor<bfloat16_t> w1NzGm_; // zN: [N1/16][K1][16]（nzConv 时有效）
    GlobalTensor<bfloat16_t> w2NzGm_; // nZ: [K2/16][N2][16]（nzConv 时有效）
    GlobalTensor<bfloat16_t> yGm_;  // [S, 5120]
};

} // namespace NsMlaEpilogue

#endif // __MLA_EPILOGUE_GEMM_LARGE_H__
