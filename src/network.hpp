#pragma once

#include <algorithm>
#include <array>
#include <cstring>
#include <ranges>
#include <span>

#include "arch.hpp"
#include "position.hpp"
#include "reader.hpp"
#include "simd.hpp"
#include "sparse.hpp"
#include "types.hpp"
#include "utils.hpp"

namespace Sift {
    class Network {
    private:
        static constexpr USize L1_PAIRS = Arch::L1_SIZE / 2;

        static constexpr USize L1_WEIGHT_SIZE = Arch::OUTPUT_BUCKET_COUNT * Arch::L1_SIZE * Arch::L2_SIZE;
        static constexpr USize L1_BIAS_SIZE = Arch::OUTPUT_BUCKET_COUNT * Arch::L2_SIZE;
        static constexpr USize L2_WEIGHT_SIZE = Arch::OUTPUT_BUCKET_COUNT * Arch::L2_FULL_SIZE * Arch::L3_SIZE;
        static constexpr USize L2_BIAS_SIZE = Arch::OUTPUT_BUCKET_COUNT * Arch::L3_SIZE;
        static constexpr USize L3_WEIGHT_SIZE = Arch::OUTPUT_BUCKET_COUNT * (Arch::L2_FULL_SIZE + Arch::L3_SIZE);
        static constexpr USize L3_BIAS_SIZE = Arch::OUTPUT_BUCKET_COUNT;

        NET_PARAM(Int8, L1_WEIGHT_SIZE, l1Weights);
        NET_PARAM(Float32, L1_BIAS_SIZE, l1Biases);
        NET_PARAM(Float32, L2_WEIGHT_SIZE, l2Weights);
        NET_PARAM(Float32, L2_BIAS_SIZE, l2Biases);
        NET_PARAM(Float32, L3_WEIGHT_SIZE, l3Weights);
        NET_PARAM(Float32, L3_BIAS_SIZE, l3Biases);

        FORCE_INLINE void activateFT(std::span<const Int16, Arch::L1_SIZE> friendlyPSQInputs,
            std::span<const Int16, Arch::L1_SIZE> enemyPSQInputs, std::span<const Int16, Arch::L1_SIZE> friendlyThreatInputs,
            std::span<const Int16, Arch::L1_SIZE> enemyThreatInputs, std::span<UInt8, Arch::L1_SIZE> outputs,
            SparseIterator& sparseIter) const noexcept {
            const VecInt16 zero = SIMD::zeroInt16();
            const VecInt16 quant = SIMD::setInt16(Arch::FT_QUANT);

            for (USize i = 0; i < L1_PAIRS; i += SIMD::CHUNK_INT16 * 2) {
                VecInt16 friendly1 = SIMD::addInt16(SIMD::loadInt16(&friendlyPSQInputs[i]), SIMD::loadInt16(&friendlyThreatInputs[i]));
                VecInt16 friendly2 =
                    SIMD::addInt16(SIMD::loadInt16(&friendlyPSQInputs[L1_PAIRS + i]), SIMD::loadInt16(&friendlyThreatInputs[L1_PAIRS + i]));
                VecInt16 clamped1 = SIMD::clampInt16(friendly1, zero, quant);
                VecInt16 clamped2 = SIMD::minInt16(friendly2, quant);
                VecInt16 product1 = SIMD::shiftLeftMulHiInt16(clamped1, clamped2, Arch::FT_INVERSE_SHIFT);

                friendly1 = SIMD::addInt16(SIMD::loadInt16(&friendlyPSQInputs[i + SIMD::CHUNK_INT16]),
                    SIMD::loadInt16(&friendlyThreatInputs[i + SIMD::CHUNK_INT16]));
                friendly2 = SIMD::addInt16(SIMD::loadInt16(&friendlyPSQInputs[L1_PAIRS + i + SIMD::CHUNK_INT16]),
                    SIMD::loadInt16(&friendlyThreatInputs[L1_PAIRS + i + SIMD::CHUNK_INT16]));
                clamped1 = SIMD::clampInt16(friendly1, zero, quant);
                clamped2 = SIMD::minInt16(friendly2, quant);
                VecInt16 product2 = SIMD::shiftLeftMulHiInt16(clamped1, clamped2, Arch::FT_INVERSE_SHIFT);

                SIMD::storeUInt8(&outputs[i], SIMD::packUsInt16(product1, product2));

                VecInt16 enemy1 = SIMD::addInt16(SIMD::loadInt16(&enemyPSQInputs[i]), SIMD::loadInt16(&enemyThreatInputs[i]));
                VecInt16 enemy2 =
                    SIMD::addInt16(SIMD::loadInt16(&enemyPSQInputs[L1_PAIRS + i]), SIMD::loadInt16(&enemyThreatInputs[L1_PAIRS + i]));
                clamped1 = SIMD::clampInt16(enemy1, zero, quant);
                clamped2 = SIMD::minInt16(enemy2, quant);
                product1 = SIMD::shiftLeftMulHiInt16(clamped1, clamped2, Arch::FT_INVERSE_SHIFT);

                enemy1 = SIMD::addInt16(SIMD::loadInt16(&enemyPSQInputs[i + SIMD::CHUNK_INT16]),
                    SIMD::loadInt16(&enemyThreatInputs[i + SIMD::CHUNK_INT16]));
                enemy2 = SIMD::addInt16(SIMD::loadInt16(&enemyPSQInputs[L1_PAIRS + i + SIMD::CHUNK_INT16]),
                    SIMD::loadInt16(&enemyThreatInputs[L1_PAIRS + i + SIMD::CHUNK_INT16]));
                clamped1 = SIMD::clampInt16(enemy1, zero, quant);
                clamped2 = SIMD::minInt16(enemy2, quant);
                product2 = SIMD::shiftLeftMulHiInt16(clamped1, clamped2, Arch::FT_INVERSE_SHIFT);

                SIMD::storeUInt8(&outputs[L1_PAIRS + i], SIMD::packUsInt16(product1, product2));
            }

            for (USize i = 0; i < Arch::L1_SIZE; i += SIMD::CHUNK_INT8 * 2) {
                const VecUInt8 vec0 = SIMD::loadUInt8(&outputs[i]);
                const VecUInt8 vec1 = SIMD::loadUInt8(&outputs[i + SIMD::CHUNK_INT8]);
                sparseIter.update(vec0, vec1);
            }
        }

        FORCE_INLINE void forwardL1(std::span<const UInt8, Arch::L1_SIZE> inputs, std::span<Float32, Arch::L2_FULL_SIZE> outputs,
            const SparseIterator& sparseIter, USize bucket) const noexcept {
            const USize weightOffset = bucket * Arch::L1_SIZE * Arch::L2_SIZE;
            const USize biasOffset = bucket * Arch::L2_SIZE;

            const VecFloat32 zero = SIMD::zeroFloat32();
            const VecFloat32 one = SIMD::setFloat32(1.0F);
            const VecFloat32 norm = SIMD::setFloat32(Arch::L1_NORMALIZATION);

            const Int32* inputs32 = reinterpret_cast<const Int32*>(inputs.data());
            alignas(SIMD::ALIGNMENT) std::array<VecInt32, Arch::L2_SIZE / SIMD::CHUNK_INT32> matMul = {};

            for (USize i = 0; i < sparseIter.count(); i++) {
                const USize idx = sparseIter.index(i);
                const USize weightIdx = weightOffset + idx * SIMD::CHUNK_INT8_PER_INT32 * Arch::L2_SIZE;
                const VecInt32 input = SIMD::setInt32(inputs32[idx]);
                for (USize j = 0; j < Arch::L2_SIZE; j += SIMD::CHUNK_INT32) {
                    const VecInt8 weight = SIMD::loadInt8(&l1Weights[weightIdx + SIMD::CHUNK_INT8_PER_INT32 * j]);
                    matMul[j / SIMD::CHUNK_INT32] = SIMD::dotProdUInt8Int8(matMul[j / SIMD::CHUNK_INT32], input, weight);
                }
            }

            for (USize i = 0; i < Arch::L2_SIZE; i += SIMD::CHUNK_FLOAT32) {
                const VecFloat32 casted = SIMD::castInt32(matMul[i / SIMD::CHUNK_INT32]);
                const VecFloat32 bias = SIMD::loadFloat32(&l1Biases[biasOffset + i]);
                const VecFloat32 product = SIMD::mulAddAdjFloat32(casted, norm, bias);
                SIMD::storeFloat32(&outputs[i], SIMD::clampFloat32(product, zero, one));
                SIMD::storeFloat32(&outputs[Arch::L2_SIZE + i], SIMD::minFloat32(SIMD::mulFloat32(product, product), one));
            }
        }

        FORCE_INLINE void forwardL2(std::span<const Float32, Arch::L2_FULL_SIZE> inputs, std::span<Float32, Arch::L3_SIZE> outputs,
            USize bucket) const noexcept {
            const USize weightOffset = bucket * Arch::L2_FULL_SIZE * Arch::L3_SIZE;
            const USize biasOffset = bucket * Arch::L3_SIZE;

            const VecFloat32 zero = SIMD::zeroFloat32();
            const VecFloat32 one = SIMD::setFloat32(1.0F);

            std::memcpy(outputs.data(), &l2Biases[biasOffset], outputs.size_bytes());

            for (USize i = 0; i < Arch::L2_FULL_SIZE; i += SIMD::CHUNK_FLOAT32) {
                const VecFloat32 input = SIMD::loadFloat32(&inputs[i]);
                for (USize j = 0; j < Arch::L3_SIZE; j += SIMD::CHUNK_FLOAT32) {
                    const VecFloat32 weight = SIMD::loadFloat32(&l2Weights[weightOffset + i * Arch::L3_SIZE + j]);
                    SIMD::storeFloat32(&outputs[j], SIMD::mulAddAdjFloat32(input, weight, SIMD::loadFloat32(&outputs[j])));
                }
            }

            for (USize i = 0; i < Arch::L3_SIZE; i += SIMD::CHUNK_FLOAT32) {
                const VecFloat32 activated = SIMD::clampFloat32(SIMD::loadFloat32(&outputs[i]), zero, one);
                SIMD::storeFloat32(&outputs[i], SIMD::mulFloat32(activated, activated));
            }
        }

        FORCE_INLINE void forwardL3(std::span<const Float32, Arch::L2_FULL_SIZE> skippedInputs,
            std::span<const Float32, Arch::L3_SIZE> inputs, Float32& output, USize bucket) const noexcept {
            const USize weightOffset = bucket * (Arch::L3_SIZE + Arch::L2_FULL_SIZE);
            const USize biasOffset = bucket;

            constexpr USize CHUNKS = 64 / sizeof(VecFloat32);
            alignas(SIMD::ALIGNMENT) std::array<VecFloat32, CHUNKS> sums = {};

            for (USize i = 0; i < Arch::L3_SIZE; i += SIMD::CHUNK_FLOAT32 * CHUNKS) {
                for (USize chunk = 0; chunk < CHUNKS; chunk++) {
                    const USize offset = i + chunk * SIMD::CHUNK_FLOAT32;
                    const VecFloat32 input = SIMD::loadFloat32(&inputs[offset]);
                    const VecFloat32 weight = SIMD::loadFloat32(&l3Weights[weightOffset + offset]);
                    sums[chunk] = SIMD::mulAddAdjFloat32(input, weight, sums[chunk]);
                }
            }

            for (USize i = 0; i < Arch::L2_FULL_SIZE; i += SIMD::CHUNK_FLOAT32 * CHUNKS) {
                for (USize chunk = 0; chunk < CHUNKS; chunk++) {
                    const USize offset = i + chunk * SIMD::CHUNK_FLOAT32;
                    const VecFloat32 input = SIMD::loadFloat32(&skippedInputs[offset]);
                    const VecFloat32 weight = SIMD::loadFloat32(&l3Weights[weightOffset + Arch::L3_SIZE + offset]);
                    sums[chunk] = SIMD::mulAddAdjFloat32(input, weight, sums[chunk]);
                }
            }

            output = SIMD::reduceAddFloat32(sums.data()) + l3Biases[biasOffset];
        }

    public:
        static constexpr USize PSQ_INPUT_SIZE = Arch::KING_BUCKET_COUNT * Arch::PSQ_FEATURES;
        static constexpr USize ACC_SIZE = Arch::L1_SIZE;

        static constexpr USize FT_PSQ_WEIGHT_SIZE = PSQ_INPUT_SIZE * ACC_SIZE;
        static constexpr USize FT_THREAT_WEIGHT_SIZE = Arch::THREAT_FEATURES * ACC_SIZE;
        static constexpr USize FT_BIAS_SIZE = ACC_SIZE;

        NET_PARAM(Int16, FT_PSQ_WEIGHT_SIZE, ftPSQWeights);
        NET_PARAM(Int8, FT_THREAT_WEIGHT_SIZE, ftThreatWeights);
        NET_PARAM(Int16, FT_BIAS_SIZE, ftBiases);

        inline Int32 forward(const Position& position, std::span<const Int16, ACC_SIZE> friendlyPSQInputs,
            std::span<const Int16, ACC_SIZE> enemyPSQInputs, std::span<const Int16, ACC_SIZE> friendlyThreatInputs,
            std::span<const Int16, ACC_SIZE> enemyThreatInputs) const noexcept {
            const USize outputBucket = Arch::outputBucket(position);
            SparseIterator sparseIter;

            alignas(SIMD::ALIGNMENT) std::array<UInt8, Arch::L1_SIZE> ftOut = {};
            alignas(SIMD::ALIGNMENT) std::array<Float32, Arch::L2_FULL_SIZE> l1Out = {};
            alignas(SIMD::ALIGNMENT) std::array<Float32, Arch::L3_SIZE> l2Out = {};
            Float32 l3Out = 0.0F;

            activateFT(friendlyPSQInputs, enemyPSQInputs, friendlyThreatInputs, enemyThreatInputs, ftOut, sparseIter);
            forwardL1(ftOut, l1Out, sparseIter, outputBucket);
            forwardL2(l1Out, l2Out, outputBucket);
            forwardL3(l1Out, l2Out, l3Out, outputBucket);

            return static_cast<Int32>(l3Out * static_cast<Float32>(Arch::SCALE));
        }

        template<typename Type>
        static inline void permuteParam(std::span<Type> param) noexcept {
            if constexpr (!SIMD::PACK_REORDER) { return; }

            static constexpr USize CHUNK_SIZE = SIMD::PACK_SIZE * SIMD::PACK_GROUPING;

            MultiArray<Type, SIMD::PACK_SIZE, SIMD::PACK_GROUPING> tmp = {};
            for (USize i = 0; i < param.size(); i += CHUNK_SIZE) {
                std::copy(&param[i], &param[i] + CHUNK_SIZE, &tmp[0][0]);
                for (USize j = 0; j < SIMD::PACK_SIZE; j++) {
                    std::ranges::copy(tmp[SIMD::PACK_ORDERING[j]], &param[i + j * SIMD::PACK_GROUPING]);
                }
            }
        }

        constexpr const Int16* ftPSQWeightPtr(USize featureIdx) const noexcept { return &ftPSQWeights[featureIdx * ACC_SIZE]; }

        constexpr const Int8* ftThreatWeightPtr(USize featureIdx) const noexcept { return &ftThreatWeights[featureIdx * ACC_SIZE]; }

        inline bool load(ByteReader& reader) noexcept {
            return reader.load(ftPSQWeights) && reader.load(ftThreatWeights) && reader.load(ftBiases) && reader.load(l1Weights) &&
                   reader.load(l1Biases) && reader.load(l2Weights) && reader.load(l2Biases) && reader.load(l3Weights) &&
                   reader.load(l3Biases);
        }

        static constexpr USize byteSize() noexcept {
            return sizeof(Int16) * FT_PSQ_WEIGHT_SIZE + sizeof(Int8) * FT_THREAT_WEIGHT_SIZE + sizeof(Int16) * FT_BIAS_SIZE +
                   sizeof(Int8) * L1_WEIGHT_SIZE + sizeof(Int32) * L1_BIAS_SIZE + sizeof(Int32) * L2_WEIGHT_SIZE +
                   sizeof(Int32) * L2_BIAS_SIZE + sizeof(Int32) * L3_WEIGHT_SIZE + sizeof(Int32) * L3_BIAS_SIZE;
        }
    };
}
