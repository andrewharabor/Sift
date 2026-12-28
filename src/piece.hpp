#pragma once

#include <cassert>
#include <string>
#include <string_view>

#include "color.hpp"
#include "types.hpp"

namespace Sift {
    class PieceType {
    public:
        enum class PieceTypeEnum : UInt8 { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, NONE };

        static constexpr PieceTypeEnum PAWN = PieceTypeEnum::PAWN;
        static constexpr PieceTypeEnum KNIGHT = PieceTypeEnum::KNIGHT;
        static constexpr PieceTypeEnum BISHOP = PieceTypeEnum::BISHOP;
        static constexpr PieceTypeEnum ROOK = PieceTypeEnum::ROOK;
        static constexpr PieceTypeEnum QUEEN = PieceTypeEnum::QUEEN;
        static constexpr PieceTypeEnum KING = PieceTypeEnum::KING;
        static constexpr PieceTypeEnum NONE = PieceTypeEnum::NONE;

        constexpr PieceType() : pieceType_(PieceTypeEnum::NONE) {}

        constexpr PieceType(PieceTypeEnum pieceType) : pieceType_(pieceType) {}

        constexpr PieceType(UInt8 pieceType) : pieceType_(static_cast<PieceTypeEnum>(pieceType)) { assert(pieceType < 7); }

        constexpr PieceType(std::string_view piece) : pieceType_(PieceTypeEnum::NONE) {
            assert(piece.size() == 1);
            char c = piece[0];
            if (c == 'P' || c == 'p') {
                pieceType_ = PieceTypeEnum::PAWN;
            } else if (c == 'N' || c == 'n') {
                pieceType_ = PieceTypeEnum::KNIGHT;
            } else if (c == 'B' || c == 'b') {
                pieceType_ = PieceTypeEnum::BISHOP;
            } else if (c == 'R' || c == 'r') {
                pieceType_ = PieceTypeEnum::ROOK;
            } else if (c == 'Q' || c == 'q') {
                pieceType_ = PieceTypeEnum::QUEEN;
            } else if (c == 'K' || c == 'k') {
                pieceType_ = PieceTypeEnum::KING;
            } else {
                pieceType_ = PieceTypeEnum::NONE;
            }
        }

        constexpr bool operator==(const PieceType& other) const { return pieceType_ == other.pieceType_; }

        constexpr bool operator!=(const PieceType& other) const { return pieceType_ != other.pieceType_; }

        constexpr bool operator<(const PieceType& other) const { return pieceType_ < other.pieceType_; }

        constexpr bool operator>(const PieceType& other) const { return pieceType_ > other.pieceType_; }

        constexpr bool operator<=(const PieceType& other) const { return pieceType_ <= other.pieceType_; }

        constexpr bool operator>=(const PieceType& other) const { return pieceType_ >= other.pieceType_; }

        constexpr operator UInt8() const { return static_cast<UInt8>(pieceType_); }

        constexpr explicit operator std::string() const {
            if (pieceType_ == PieceTypeEnum::NONE) {
                return " ";
            } else if (pieceType_ == PieceTypeEnum::PAWN) {
                return "p";
            } else if (pieceType_ == PieceTypeEnum::KNIGHT) {
                return "n";
            } else if (pieceType_ == PieceTypeEnum::BISHOP) {
                return "b";
            } else if (pieceType_ == PieceTypeEnum::ROOK) {
                return "r";
            } else if (pieceType_ == PieceTypeEnum::QUEEN) {
                return "q";
            } else if (pieceType_ == PieceTypeEnum::KING) {
                return "k";
            } else {
                assert(false);
                return "";
            }
        }

        constexpr UInt8 index() const { return static_cast<UInt8>(pieceType_); }

        constexpr PieceTypeEnum internal() const { return pieceType_; }

    private:
        PieceTypeEnum pieceType_;
    };

    class Piece {
    public:
        enum class PieceEnum : UInt8 {
            WHITE_PAWN,
            WHITE_KNIGHT,
            WHITE_BISHOP,
            WHITE_ROOK,
            WHITE_QUEEN,
            WHITE_KING,
            BLACK_PAWN,
            BLACK_KNIGHT,
            BLACK_BISHOP,
            BLACK_ROOK,
            BLACK_QUEEN,
            BLACK_KING,
            NONE
        };

        static constexpr PieceEnum WHITE_PAWN = PieceEnum::WHITE_PAWN;
        static constexpr PieceEnum WHITE_KNIGHT = PieceEnum::WHITE_KNIGHT;
        static constexpr PieceEnum WHITE_BISHOP = PieceEnum::WHITE_BISHOP;
        static constexpr PieceEnum WHITE_ROOK = PieceEnum::WHITE_ROOK;
        static constexpr PieceEnum WHITE_QUEEN = PieceEnum::WHITE_QUEEN;
        static constexpr PieceEnum WHITE_KING = PieceEnum::WHITE_KING;
        static constexpr PieceEnum BLACK_PAWN = PieceEnum::BLACK_PAWN;
        static constexpr PieceEnum BLACK_KNIGHT = PieceEnum::BLACK_KNIGHT;
        static constexpr PieceEnum BLACK_BISHOP = PieceEnum::BLACK_BISHOP;
        static constexpr PieceEnum BLACK_ROOK = PieceEnum::BLACK_ROOK;
        static constexpr PieceEnum BLACK_QUEEN = PieceEnum::BLACK_QUEEN;
        static constexpr PieceEnum BLACK_KING = PieceEnum::BLACK_KING;
        static constexpr PieceEnum NONE = PieceEnum::NONE;

        constexpr Piece() : piece_(PieceEnum::NONE) {}

        constexpr Piece(PieceEnum piece) : piece_(piece) {}

        constexpr Piece(UInt8 piece) : piece_(static_cast<PieceEnum>(piece)) { assert(piece < 13); }

        constexpr Piece(std::string_view piece) : piece_(PieceEnum::NONE) {
            assert(piece.size() == 1);
            char c = piece[0];
            if (c == 'P') {
                piece_ = PieceEnum::WHITE_PAWN;
            } else if (c == 'N') {
                piece_ = PieceEnum::WHITE_KNIGHT;
            } else if (c == 'B') {
                piece_ = PieceEnum::WHITE_BISHOP;
            } else if (c == 'R') {
                piece_ = PieceEnum::WHITE_ROOK;
            } else if (c == 'Q') {
                piece_ = PieceEnum::WHITE_QUEEN;
            } else if (c == 'K') {
                piece_ = PieceEnum::WHITE_KING;
            } else if (c == 'p') {
                piece_ = PieceEnum::BLACK_PAWN;
            } else if (c == 'n') {
                piece_ = PieceEnum::BLACK_KNIGHT;
            } else if (c == 'b') {
                piece_ = PieceEnum::BLACK_BISHOP;
            } else if (c == 'r') {
                piece_ = PieceEnum::BLACK_ROOK;
            } else if (c == 'q') {
                piece_ = PieceEnum::BLACK_QUEEN;
            } else if (c == 'k') {
                piece_ = PieceEnum::BLACK_KING;
            } else {
                piece_ = PieceEnum::NONE;
            }
        }

        constexpr Piece(PieceType pieceType, Color color) : piece_(PieceEnum::NONE) {
            if (pieceType != PieceType::NONE && color != Color::NONE) { piece_ = static_cast<PieceEnum>(color * 6 + pieceType); }
        }

        constexpr bool operator==(const Piece& other) const { return piece_ == other.piece_; }

        constexpr bool operator!=(const Piece& other) const { return piece_ != other.piece_; }

        constexpr bool operator<(const Piece& other) const { return piece_ < other.piece_; }

        constexpr bool operator>(const Piece& other) const { return piece_ > other.piece_; }

        constexpr bool operator<=(const Piece& other) const { return piece_ <= other.piece_; }

        constexpr bool operator>=(const Piece& other) const { return piece_ >= other.piece_; }

        constexpr operator UInt8() const { return static_cast<UInt8>(piece_); }

        constexpr explicit operator std::string() const {
            if (piece_ == PieceEnum::NONE) {
                return " ";
            } else if (piece_ == PieceEnum::WHITE_PAWN) {
                return "P";
            } else if (piece_ == PieceEnum::WHITE_KNIGHT) {
                return "N";
            } else if (piece_ == PieceEnum::WHITE_BISHOP) {
                return "B";
            } else if (piece_ == PieceEnum::WHITE_ROOK) {
                return "R";
            } else if (piece_ == PieceEnum::WHITE_QUEEN) {
                return "Q";
            } else if (piece_ == PieceEnum::WHITE_KING) {
                return "K";
            } else if (piece_ == PieceEnum::BLACK_PAWN) {
                return "p";
            } else if (piece_ == PieceEnum::BLACK_KNIGHT) {
                return "n";
            } else if (piece_ == PieceEnum::BLACK_BISHOP) {
                return "b";
            } else if (piece_ == PieceEnum::BLACK_ROOK) {
                return "r";
            } else if (piece_ == PieceEnum::BLACK_QUEEN) {
                return "q";
            } else if (piece_ == PieceEnum::BLACK_KING) {
                return "k";
            } else {
                assert(false);
                return "";
            }
        }

        constexpr bool operator==(const PieceType& other) const { return type() == other; }

        constexpr bool operator!=(const PieceType& other) const { return type() != other; }

        constexpr bool operator<(const PieceType& other) const { return type() < other; }

        constexpr bool operator>(const PieceType& other) const { return type() > other; }

        constexpr bool operator<=(const PieceType& other) const { return type() <= other; }

        constexpr bool operator>=(const PieceType& other) const { return type() >= other; }

        constexpr bool operator==(const Color& other) const { return color() == other; }

        constexpr bool operator!=(const Color& other) const { return color() != other; }

        constexpr PieceType type() const {
            return (piece_ == PieceEnum::NONE) ? PieceType::NONE : PieceType(static_cast<UInt8>(piece_) % 6);
        }

        constexpr Color color() const { return (piece_ == PieceEnum::NONE) ? Color::NONE : Color(static_cast<UInt8>(piece_) / 6); }

        constexpr UInt8 index() const { return static_cast<UInt8>(piece_); }

        constexpr PieceEnum internal() const { return piece_; }

    private:
        PieceEnum piece_;
    };
}
