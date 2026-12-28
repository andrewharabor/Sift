#pragma once

#include <cassert>

#include "types.hpp"

namespace Sift {
    class Color {
    public:
        enum class ColorEnum : UInt8 { WHITE, BLACK, NONE };

        static constexpr ColorEnum WHITE = ColorEnum::WHITE;
        static constexpr ColorEnum BLACK = ColorEnum::BLACK;
        static constexpr ColorEnum NONE = ColorEnum::NONE;

        constexpr Color() : color_(ColorEnum::NONE) {}

        constexpr Color(ColorEnum color) : color_(color) {}

        constexpr Color(UInt8 color) : color_(static_cast<ColorEnum>(color)) { assert(valid(color)); }

        constexpr Color operator~() const {
            assert(color_ != ColorEnum::NONE);
            return Color(1 - static_cast<UInt8>(color_));
        }

        constexpr bool operator==(const Color& other) const { return color_ == other.color_; }

        constexpr bool operator!=(const Color& other) const { return color_ != other.color_; }

        constexpr operator UInt8() const { return static_cast<UInt8>(color_); }

        constexpr UInt8 index() const { return static_cast<UInt8>(color_); }

        constexpr ColorEnum internal() const { return color_; }

    private:
        static constexpr bool valid(UInt8 color) { return color < 3; }

        ColorEnum color_;
    };
}
