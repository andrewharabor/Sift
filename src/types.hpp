#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>

#define NET_PARAM(Type, SIZE, name) \
    std::span<const Type, SIZE> name = std::span<const Type, SIZE> { static_cast<const Type*>(nullptr), SIZE }

namespace Sift {
    using UInt8 = std::uint8_t;
    using UInt16 = std::uint16_t;
    using UInt32 = std::uint32_t;
    using UInt64 = std::uint64_t;

    using Int8 = std::int8_t;
    using Int16 = std::int16_t;
    using Int32 = std::int32_t;
    using Int64 = std::int64_t;

    using USize = std::size_t;

    using Float32 = float;
    using Float64 = double;

    namespace Internal {
        template<typename Type, USize SIZE, USize... SIZES>
        struct ArrayImpl {
            using ArrayType = std::array<typename ArrayImpl<Type, SIZES...>::ArrayType, SIZE>;
        };

        template<typename Type, USize SIZE>
        struct ArrayImpl<Type, SIZE> {
            using ArrayType = std::array<Type, SIZE>;
        };
    }

    template<typename Type, USize... SIZES>
    using Array = typename Internal::ArrayImpl<Type, SIZES...>::ArrayType;

    using TimePoint = std::chrono::steady_clock::time_point;
    using MS = std::chrono::milliseconds;
}
