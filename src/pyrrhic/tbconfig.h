/*
 * (c) 2015 basil, all rights reserved,
 * Modifications Copyright (c) 2016-2019 by Jon Dart
 * Modifications Copyright (c) 2020-2024 by Andrew Grant
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#pragma once

#include <bit>

#include "../attacks.hpp"

namespace Sift::Internal {
    inline UInt8 popLSB(UInt64* bits) noexcept {
        const UInt8 lsb = static_cast<UInt8>(std::countr_zero(*bits));
        *bits &= *bits - 1;
        return lsb;
    }

    inline UInt64 pawnAttacks(Square square, Color color) noexcept {
        Attacks::init();
        return Attacks::pawn(square, color).bits();
    }

    inline UInt64 knightAttacks(Square square) noexcept {
        Attacks::init();
        return Attacks::knight(square).bits();
    }

    inline UInt64 bishopAttacks(Square square, Bitboard occupied) noexcept {
        Attacks::init();
        return Attacks::bishop(square, occupied).bits();
    }

    inline UInt64 rookAttacks(Square square, Bitboard occupied) noexcept {
        Attacks::init();
        return Attacks::rook(square, occupied).bits();
    }

    inline UInt64 queenAttacks(Square square, Bitboard occupied) noexcept {
        Attacks::init();
        return Attacks::queen(square, occupied).bits();
    }

    inline UInt64 kingAttacks(Square square) noexcept {
        Attacks::init();
        return Attacks::king(square).bits();
    }
}

#define PYRRHIC_POPCOUNT(x) (std::popcount(x))
#define PYRRHIC_LSB(x) (std::countr_zero(x))
#define PYRRHIC_POPLSB(x) (Sift::Internal::popLSB(x))

#define PYRRHIC_PAWN_ATTACKS(sq, c) (Sift::Internal::pawnAttacks(Sift::Square(sq), ~Sift::Color(c)))
#define PYRRHIC_KNIGHT_ATTACKS(sq) (Sift::Internal::knightAttacks(Sift::Square(sq)))
#define PYRRHIC_BISHOP_ATTACKS(sq, occ) (Sift::Internal::bishopAttacks(Sift::Square(sq), Sift::Bitboard(occ)))
#define PYRRHIC_ROOK_ATTACKS(sq, occ) (Sift::Internal::rookAttacks(Sift::Square(sq), Sift::Bitboard(occ)))
#define PYRRHIC_QUEEN_ATTACKS(sq, occ) (Sift::Internal::queenAttacks(Sift::Square(sq), Sift::Bitboard(occ)))
#define PYRRHIC_KING_ATTACKS(sq) (Sift::Internal::kingAttacks(Sift::Square(sq)))
