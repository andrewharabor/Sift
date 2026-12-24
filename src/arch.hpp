#pragma once

#include "color.hpp"
#include "coords.hpp"
#include "piece.hpp"
#include "position.hpp"
#include "types.hpp"

namespace Sift {
    class Arch {
    public:
        static constexpr USize PSQ_FEATURES = 768;
        static constexpr USize TI_FEATURES = 59808;
        static constexpr USize PP_FEATURES = 4560;
        static constexpr USize THREAT_FEATURES = TI_FEATURES + PP_FEATURES;
        static constexpr Int64 THREAT_OFFSET = 4560;

        static constexpr Array<USize, 64> KING_BUCKET_LAYOUT = {
            // clang-format off
            0, 1, 2, 3, 3, 2, 1, 0,
            4, 5, 6, 7, 7, 6, 5, 4,
            8, 8, 9, 9, 9, 9, 8, 8,
            10, 10, 10, 10, 10, 10, 10, 10,
            11, 11, 11, 11, 11, 11, 11, 11,
            11, 11, 11, 11, 11, 11, 11, 11,
            11, 11, 11, 11, 11, 11, 11, 11,
            11, 11, 11, 11, 11, 11, 11, 11,
            // clang-format on
        };

        static constexpr USize KING_BUCKET_COUNT = 12;
        static constexpr USize REFRESH_TABLE_SIZE = KING_BUCKET_COUNT * 2;

        static constexpr USize L1_SIZE = 1024;
        static constexpr USize L2_SIZE = 16;
        static constexpr USize L2_FULL_SIZE = L2_SIZE * 2;
        static constexpr USize L3_SIZE = 32;

        static constexpr Int32 FT_QUANT = 255;
        static constexpr Int32 FT_SHIFT = 9;
        static constexpr Int32 FT_INVERSE_SHIFT = 16 - FT_SHIFT;

        static constexpr Int32 L1_QUANT = 64;
        static constexpr Float32 L1_NORMALIZATION =
            static_cast<Float32>(1 << FT_SHIFT) / static_cast<Float32>(FT_QUANT * FT_QUANT * L1_QUANT);

        static constexpr USize OUTPUT_BUCKET_COUNT = 8;

        static constexpr Int32 SCALE = 400;

        static constexpr Array<Int32, 33> PIECE_COUNT_SCALE = {1024, 1024, 1024, 1024, 1004, 1888, 1652, 1752, 1761, 1711, 1840, 1881, 1847,
            1908, 1876, 1907, 1894, 1874, 1836, 1883, 1912, 1939, 1750, 1759, 1708, 1805, 1516, 1617, 1476, 1628, 1563, 1770, 1488};
        static constexpr Int32 SCORE_CUTOFF = 180;
        static constexpr Int32 SLOPE = 874;

        static constexpr bool needsMirror(Square kingSquare) noexcept { return kingSquare.file() > File::D; }

        static constexpr Square mirror(Square square, Square kingSquare) noexcept {
            return (needsMirror(kingSquare)) ? square.mirrored() : square;
        }

        static constexpr USize kingBucket(Color color, Square kingSquare) noexcept {
            kingSquare = (color == Color::WHITE) ? kingSquare : kingSquare.flipped();
            return Arch::KING_BUCKET_LAYOUT[kingSquare.index()];
        }

        static constexpr USize refreshTableIdx(Color color, Square kingSquare) noexcept {
            kingSquare = (color == Color::WHITE) ? kingSquare : kingSquare.flipped();
            return Arch::KING_BUCKET_LAYOUT[kingSquare.index()] * 2 + needsMirror(kingSquare);
        }

        static constexpr bool needsRefresh(Color color, Square prevKingSquare, Square kingSquare) noexcept {
            assert(color != Color::NONE);
            assert(prevKingSquare != Square::NONE);
            assert(kingSquare != Square::NONE);

            if (needsMirror(prevKingSquare) != needsMirror(kingSquare)) { return true; }

            prevKingSquare = (color == Color::WHITE) ? prevKingSquare : prevKingSquare.flipped();
            kingSquare = (color == Color::WHITE) ? kingSquare : kingSquare.flipped();
            return Arch::KING_BUCKET_LAYOUT[prevKingSquare.index()] != Arch::KING_BUCKET_LAYOUT[kingSquare.index()];
        }

        static constexpr USize outputBucket(USize pieceCount) noexcept { return (pieceCount - 2) / (32 / Arch::OUTPUT_BUCKET_COUNT); }

    private:
    };
}
