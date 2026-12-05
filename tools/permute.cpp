
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>

#include "../src/arch.hpp"
#include "../src/network.hpp"
#include "../src/types.hpp"

using namespace Sift;

struct NetworkWeights {
    alignas(SIMD::ALIGNMENT) Int16 ftPSQWeights[Arch::KING_BUCKET_COUNT * Arch::PSQ_FEATURES * Arch::L1_SIZE];
    alignas(SIMD::ALIGNMENT) Int8 ftPPWeights[Arch::PP_FEATURES * Arch::L1_SIZE];
    alignas(SIMD::ALIGNMENT) Int8 ftThreatWeights[Arch::TI_FEATURES * Arch::L1_SIZE];
    alignas(SIMD::ALIGNMENT) Int16 ftBiases[Arch::L1_SIZE];
    alignas(SIMD::ALIGNMENT) Int8 l1Weights[Arch::OUTPUT_BUCKET_COUNT][Arch::L1_SIZE * Arch::L2_SIZE];
    alignas(SIMD::ALIGNMENT) Float32 l1Biases[Arch::OUTPUT_BUCKET_COUNT][Arch::L2_SIZE];
    alignas(SIMD::ALIGNMENT) Float32 l2Weights[Arch::OUTPUT_BUCKET_COUNT][Arch::L2_FULL_SIZE * Arch::L3_SIZE];
    alignas(SIMD::ALIGNMENT) Float32 l2Biases[Arch::OUTPUT_BUCKET_COUNT][Arch::L3_SIZE];
    alignas(SIMD::ALIGNMENT) Float32 l3Weights[Arch::OUTPUT_BUCKET_COUNT][Arch::L2_FULL_SIZE + Arch::L3_SIZE];
    alignas(SIMD::ALIGNMENT) Float32 l3Biases[Arch::OUTPUT_BUCKET_COUNT];
};

NetworkWeights weights;
NetworkWeights output;

UInt64 readULEB128(std::istream& stream) {
    UInt64 result = 0;
    UInt64 shift = 0;
    UInt64 byte;
    do {
        byte = static_cast<UInt64>(stream.get());
        result |= (byte & 0x7F) << shift;
        shift += 7;
    } while ((byte & 0x80) && shift < 64);
    return result;
}

Int64 readSLEB128(std::istream& stream) {
    UInt64 result = 0;
    UInt64 shift = 0;
    UInt64 byte;
    do {
        byte = static_cast<UInt64>(stream.get());
        result |= (byte & 0x7F) << shift;
        shift += 7;
    } while ((byte & 0x80) && shift < 64);
    if ((byte & 0x40) && (shift < 64)) { result |= (~UInt64(0) << shift); }
    return static_cast<Int64>(result);
}

Float32 readFloat32(std::istream& stream) noexcept {
    UInt32 value = static_cast<UInt32>(readULEB128(stream));
    Float32 result;
    std::memcpy(&result, &value, sizeof(Float32));
    return result;
}

Int16 readInt16(std::istream& stream) noexcept { return static_cast<Int16>(readSLEB128(stream)); }

Int8 readInt8(std::istream& stream) noexcept { return static_cast<Int8>(readSLEB128(stream)); }

void permuteWeights() {
    if constexpr (SIMD::PACK_REORDER) {
#if defined(USE_AVX512) or defined(USE_AVX2)
        constexpr USize WEIGHTS_PER_PACK = sizeof(__m128i) / sizeof(Int16);

        __m128i registers[SIMD::PACK_SIZE];

        for (USize limit : {USize(1), Arch::KING_BUCKET_COUNT * Arch::PSQ_FEATURES}) {
            __m128i* vec = reinterpret_cast<__m128i*>(
                (limit == 1) ? reinterpret_cast<Int16*>(weights.ftBiases) : reinterpret_cast<Int16*>(weights.ftPSQWeights));
            for (USize i = 0; i < limit * Arch::L1_SIZE / WEIGHTS_PER_PACK; i += SIMD::PACK_SIZE) {
                for (USize j = 0; j < SIMD::PACK_SIZE; j++) { registers[j] = vec[i + j]; }
                for (USize j = 0; j < SIMD::PACK_SIZE; j++) { vec[i + j] = registers[SIMD::PACK_PERM[j]]; }
            }
        }

        UInt64 weightsRegisters[SIMD::PACK_SIZE];
        for (Int8* base : {weights.ftThreatWeights, weights.ftPPWeights}) {
            USize count = (base == weights.ftThreatWeights) ? Arch::TI_FEATURES : Arch::PP_FEATURES;
            UInt64* weightsVec = reinterpret_cast<UInt64*>(base);
            for (USize i = 0; i < count * Arch::L1_SIZE / WEIGHTS_PER_PACK; i += SIMD::PACK_SIZE) {
                for (USize j = 0; j < SIMD::PACK_SIZE; j++) { weightsRegisters[j] = weightsVec[i + j]; }
                for (USize j = 0; j < SIMD::PACK_SIZE; j++) { weightsVec[i + j] = weightsRegisters[SIMD::PACK_PERM[j]]; }
            }
        }
#endif
    }

    for (USize b = 0; b < Arch::OUTPUT_BUCKET_COUNT; b++) {
        for (USize i = 0; i < Arch::L1_SIZE / SIMD::CHUNK_INT8_PER_INT32; i++) {
            for (USize j = 0; j < Arch::L2_SIZE; j++) {
                for (USize c = 0; c < SIMD::CHUNK_INT8_PER_INT32; c++) {
                    output.l1Weights[b][i * Arch::L2_SIZE * SIMD::CHUNK_INT8_PER_INT32 + j * SIMD::CHUNK_INT8_PER_INT32 + c] =
                        reinterpret_cast<Int8*>(
                            weights.l1Weights)[(i * SIMD::CHUNK_INT8_PER_INT32 + c) * Arch::OUTPUT_BUCKET_COUNT * Arch::L2_SIZE +
                                               b * Arch::L2_SIZE + j];
                }
            }
        }

        for (USize i = 0; i < Arch::L2_FULL_SIZE; i++) {
            for (USize j = 0; j < Arch::L3_SIZE; j++) {
                output.l2Weights[b][i * Arch::L3_SIZE + j] =
                    reinterpret_cast<Float32*>(weights.l2Weights)[i * Arch::OUTPUT_BUCKET_COUNT * Arch::L3_SIZE + b * Arch::L3_SIZE + j];
            }
        }

        for (USize i = 0; i < Arch::L2_FULL_SIZE + Arch::L3_SIZE; i++) {
            output.l3Weights[b][i] = reinterpret_cast<Float32*>(weights.l3Weights)[i * Arch::OUTPUT_BUCKET_COUNT + b];
        }
    }

    std::memcpy(output.ftPSQWeights, weights.ftPSQWeights, sizeof(weights.ftPSQWeights));
    std::memcpy(output.ftPPWeights, weights.ftPPWeights, sizeof(weights.ftPPWeights));
    std::memcpy(output.ftThreatWeights, weights.ftThreatWeights, sizeof(weights.ftThreatWeights));
    std::memcpy(output.ftBiases, weights.ftBiases, sizeof(weights.ftBiases));
    std::memcpy(output.l1Biases, weights.l1Biases, sizeof(weights.l1Biases));
    std::memcpy(output.l2Biases, weights.l2Biases, sizeof(weights.l2Biases));
    std::memcpy(output.l3Biases, weights.l3Biases, sizeof(weights.l3Biases));
}

int main(int argc, char* argv[]) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " <input_file> <output_file>" << std::endl;
        return 1;
    }

    std::ifstream inputFile = std::ifstream(argv[1], std::ios::binary);

    for (Int16& weight : weights.ftPSQWeights) { weight = readInt16(inputFile); }
    for (Int8& weight : weights.ftPPWeights) { weight = readInt8(inputFile); }
    for (Int8& weight : weights.ftThreatWeights) { weight = readInt8(inputFile); }
    for (Int16& bias : weights.ftBiases) { bias = readInt16(inputFile); }
    for (auto& bucket : weights.l1Weights) {
        for (Int8& weight : bucket) { weight = readInt8(inputFile); }
    }
    for (auto& bucket : weights.l1Biases) {
        for (Float32& bias : bucket) { bias = readFloat32(inputFile); }
    }
    for (auto& bucket : weights.l2Weights) {
        for (Float32& weight : bucket) { weight = readFloat32(inputFile); }
    }
    for (auto& bucket : weights.l2Biases) {
        for (Float32& bias : bucket) { bias = readFloat32(inputFile); }
    }
    for (auto& bucket : weights.l3Weights) {
        for (Float32& weight : bucket) { weight = readFloat32(inputFile); }
    }
    for (Float32& bias : weights.l3Biases) { bias = readFloat32(inputFile); }

    inputFile.close();

    permuteWeights();

    std::ofstream outputFile = std::ofstream(argv[2], std::ios::binary);

    outputFile.write(reinterpret_cast<const char*>(&output), sizeof(output));
    outputFile.close();
}
