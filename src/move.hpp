#pragma once

#include <algorithm>
#include <cassert>
#include <string>
#include <string_view>

#include "coords.hpp"
#include "piece.hpp"
#include "types.hpp"

namespace Sift {
    enum class MoveType : UInt16 { NORMAL = 0, PROMOTION = 1 << 14, EN_PASSANT = 2 << 14, CASTLING = 3 << 14 };

    class Move {
    public:
        static constexpr UInt16 NULL_MOVE = 0;

        constexpr Move() : move_(NULL_MOVE) {}

        constexpr Move(UInt16 move) : move_(move) {}

        constexpr Move(Square from, Square to, MoveType type = MoveType::NORMAL, PieceType promotion = PieceType::NONE) : move_(NULL_MOVE) {
            assert(from != Square::NONE && to != Square::NONE);

            const UInt16 typeBits = static_cast<UInt16>(type);
            UInt16 promotionBits = 0;
            if (type == MoveType::PROMOTION) {
                assert(promotion >= PieceType(PieceType::KNIGHT) && promotion <= PieceType(PieceType::QUEEN));
                promotionBits = static_cast<UInt16>((promotion - PieceType(PieceType::KNIGHT)) << 12);
            } else {
                assert(promotion == PieceType::NONE);
            }

            const UInt16 fromBits = static_cast<UInt16>(from.index() << 6);
            const UInt16 toBits = static_cast<UInt16>(to.index());
            move_ = static_cast<UInt16>(typeBits | promotionBits | fromBits | toBits);
        }

        constexpr bool operator==(const Move& other) const { return move_ == other.move_; }

        constexpr bool operator!=(const Move& other) const { return move_ != other.move_; }

        constexpr explicit operator std::string() const {
            if (move_ == NULL_MOVE) { return "(none)"; }

            std::string fromString = std::string(from());
            Square toSquare = to();
            if (type() == MoveType::CASTLING) {
                if (toSquare.file() == File::A) {
                    toSquare = Square(File::C, toSquare.rank());
                } else if (toSquare.file() == File::H) {
                    toSquare = Square(File::G, toSquare.rank());
                }
            }
            std::string toString = std::string(toSquare);
            std::string promotionString;
            if (type() == MoveType::PROMOTION) { promotionString = std::string(promotion()); }
            return fromString + toString + promotionString;
        }

        constexpr Square from() const { return Square((move_ >> 6) & 0x3F); }

        constexpr Square to() const { return Square(move_ & 0x3F); }

        constexpr MoveType type() const { return static_cast<MoveType>(move_ & (3 << 14)); }

        constexpr PieceType promotion() const {
            if (type() != MoveType::PROMOTION) { return PieceType::NONE; }
            return PieceType(((move_ >> 12) & 3) + PieceType(PieceType::KNIGHT));
        }

        constexpr UInt16 fromTo() const { return move_ & 0xFFF; }

        constexpr UInt16 internal() const { return move_; }

    private:
        UInt16 move_;
    };

    class MoveList {
    public:
        static constexpr USize MAX_MOVES = 256;

        constexpr Move& at(USize index) {
            assert(index < size_);
            return moveList_[index];
        }

        constexpr const Move& at(USize index) const {
            assert(index < size_);
            return moveList_[index];
        }

        constexpr Move& operator[](USize index) { return moveList_[index]; }

        constexpr const Move& operator[](USize index) const { return moveList_[index]; }

        constexpr Move& front() {
            assert(size_ > 0);
            return moveList_[0];
        }

        constexpr const Move& front() const {
            assert(size_ > 0);
            return moveList_[0];
        }

        constexpr Move& back() {
            assert(size_ > 0);
            return moveList_[size_ - 1];
        }

        constexpr const Move& back() const {
            assert(size_ > 0);
            return moveList_[size_ - 1];
        }

        constexpr Move* begin() { return &moveList_[0]; }

        constexpr const Move* begin() const { return &moveList_[0]; }

        constexpr Move* end() { return &moveList_[size_]; }

        constexpr const Move* end() const { return &moveList_[size_]; }

        constexpr void add(const Move& move) {
            assert(size_ < MAX_MOVES);
            moveList_[size_++] = move;
        }

        constexpr void add(Move&& move) {
            assert(size_ < MAX_MOVES);
            moveList_[size_++] = std::move(move);
        }

        constexpr void clear() { size_ = 0; }

        constexpr USize size() const { return size_; }

        constexpr bool empty() const { return size_ == 0; }

        template<typename Function>
        void sort(Function compare) {
            std::stable_sort(moveList_.begin(), moveList_.begin() + size_, compare);
        }

        constexpr USize find(Move move) const {
            auto it = std::find(moveList_.begin(), moveList_.begin() + size_, move);
            return static_cast<USize>(it - moveList_.begin());
        }

        template<typename Function>
        constexpr USize findIf(Function compare) const {
            auto it = std::find_if(moveList_.begin(), moveList_.begin() + size_, compare);
            if (it != moveList_.begin() + size_) { return static_cast<USize>(it - moveList_.begin()); }
            return size_;
        }

    private:
        Array<Move, MAX_MOVES> moveList_;
        USize size_ = 0;
    };
}
