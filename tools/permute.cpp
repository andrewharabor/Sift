

#include "../src/arch.hpp"
#include "../src/network.hpp"
#include "../src/types.hpp"

using namespace Sift;

struct NetworkWeights {
    alignas(SIMD::ALIGNMENT) Array<Int16, Arch::KING_BUCKET_COUNT * Arch::PSQ_FEATURES * Arch::L1_SIZE> ftPSQWeights;
    alignas(SIMD::ALIGNMENT) Array<Int8, Arch::PP_FEATURES * Arch::L1_SIZE> ftPPWeights;
    alignas(SIMD::ALIGNMENT) Array<Int8, Arch::TI_FEATURES * Arch::L1_SIZE> ftThreatWeights;
    alignas(SIMD::ALIGNMENT) Array<Int16, Arch::L1_SIZE> ftBiases;
    alignas(SIMD::ALIGNMENT) Array<Int8, Arch::OUTPUT_BUCKET_COUNT, Arch::L1_SIZE * Arch::L2_SIZE> l1Weights;

    alignas(SIMD::ALIGNMENT) Array<Float32, Arch::OUTPUT_BUCKET_COUNT, Arch::L2_SIZE> l1Biases;
    alignas(SIMD::ALIGNMENT) Array<Float32, Arch::OUTPUT_BUCKET_COUNT, Arch::L2_FULL_SIZE * Arch::L3_SIZE> l2Weights;
    alignas(SIMD::ALIGNMENT) Array<Float32, Arch::OUTPUT_BUCKET_COUNT, Arch::L3_SIZE> l2Biases;
    alignas(SIMD::ALIGNMENT) Array<Float32, Arch::OUTPUT_BUCKET_COUNT, Arch::L2_FULL_SIZE + Arch::L3_SIZE> l3Weights;
    alignas(SIMD::ALIGNMENT) Array<Float32, Arch::OUTPUT_BUCKET_COUNT> l3Biases;
};

int main(int argc, char* argv[]) { return 0; }
