#pragma once

#include <algorithm>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "piece.hpp"
#include "position.hpp"
#include "pyrrhic/tbprobe.h"
#include "thread.hpp"
#include "types.hpp"

namespace Sift {
    class TB {
    public:
        static std::pair<GameResult, bool> probeDTZ(Position& position, std::span<RootMove> rootMoves) noexcept {
            const auto convertMove = [](auto tbMove) {
                static constexpr Array<PieceType, 5> PROMOTION = {
                    PieceType::NONE,
                    PieceType::QUEEN,
                    PieceType::ROOK,
                    PieceType::BISHOP,
                    PieceType::KNIGHT,
                };

                const Square from = Square(PYRRHIC_MOVE_FROM(tbMove));
                const Square to = Square(PYRRHIC_MOVE_TO(tbMove));
                const PieceType promotion = PROMOTION[PYRRHIC_MOVE_FLAGS(tbMove) & 0x7];

                if (PYRRHIC_MOVE_IS_ENPASS(tbMove)) {
                    return Move(from, to, MoveType::EN_PASSANT);
                } else if (promotion != PieceType::NONE) {
                    return Move(from, to, MoveType::PROMOTION, promotion);
                } else {
                    return Move(from, to);
                }
            };

            TbRootMoves tbRootMoves;
            bool dtz = true;

            const Square enPassantSq = position.enPassantSquare();

            auto result = tb_probe_root_dtz(position.friendly(Color::WHITE).bits(), position.friendly(Color::BLACK).bits(),
                position.pieces(PieceType::KING).bits(), position.pieces(PieceType::QUEEN).bits(), position.pieces(PieceType::ROOK).bits(),
                position.pieces(PieceType::BISHOP).bits(), position.pieces(PieceType::KNIGHT).bits(),
                position.pieces(PieceType::PAWN).bits(), position.halfmoves(), (enPassantSq == Square::NONE) ? 0 : enPassantSq.index(),
                position.sideToMove() == Color::WHITE, position.hasRepeated(), &tbRootMoves);

            if (!result) {
                dtz = false;

                result = tb_probe_root_wdl(position.friendly(Color::WHITE).bits(), position.friendly(Color::BLACK).bits(),
                    position.pieces(PieceType::KING).bits(), position.pieces(PieceType::QUEEN).bits(),
                    position.pieces(PieceType::ROOK).bits(), position.pieces(PieceType::BISHOP).bits(),
                    position.pieces(PieceType::KNIGHT).bits(), position.pieces(PieceType::PAWN).bits(), position.halfmoves(),
                    (enPassantSq == Square::NONE) ? 0 : enPassantSq.index(), position.sideToMove() == Color::WHITE, true, &tbRootMoves);
            }

            if (!result || tbRootMoves.size == 0) { return std::make_pair(GameResult::NONE, dtz); }

            for (USize i = 0; i < tbRootMoves.size; i++) {
                const Move move = convertMove(tbRootMoves.moves[i].move);
                position.makeMove(move);
                if (position.repetition3Fold(0)) { tbRootMoves.moves[i].tbRank = 0; }
                position.unmakeMove();
            }

            std::sort(tbRootMoves.moves, tbRootMoves.moves + tbRootMoves.size,
                [](const TbRootMove& move1, const TbRootMove& move2) { return move1.tbRank > move2.tbRank; });

            const auto convertResult = [](Int32 rank) {
                static constexpr Int32 MAX_DTZ = 262144;
                static constexpr Int32 WIN_BOUND = MAX_DTZ - 100;
                static constexpr Int32 DRAW_BOUND = -MAX_DTZ + 101;

                if (rank >= WIN_BOUND) {
                    return GameResult::WIN;
                } else if (rank >= DRAW_BOUND) {
                    return GameResult::DRAW;
                } else {
                    return GameResult::LOSS;
                }
            };

            if (rootMoves.empty()) {
                const GameResult bestResult = convertResult(tbRootMoves.moves[0].tbRank);
                return std::make_pair(bestResult, dtz);
            }

            const auto findRootMove = [&](Move move) -> RootMove* {
                for (auto& rootMove : rootMoves) {
                    if (rootMove.move == move) { return &rootMove; }
                }
                return nullptr;
            };

            for (USize i = 0; i < tbRootMoves.size; i++) {
                const auto [tbMove, tbRank] = tbRootMoves.moves[i];
                const auto move = convertMove(tbMove);
                RootMove* rootMove = findRootMove(move);
                if (rootMove == nullptr) { continue; }

                const GameResult moveResult = convertResult(tbRank);
                rootMove->updateTBData(moveResult, tbRank);
            }

            std::stable_sort(rootMoves.begin(), rootMoves.end(),
                [](const RootMove& move1, const RootMove& move2) { return move1.tbRank > move2.tbRank; });

            return std::make_pair(rootMoves[0].tbResult, dtz);
        }

        static GameResult probeWDL(const Position& position) noexcept {
            const Square enPassantSq = position.enPassantSquare();
            const auto result = tb_probe_wdl(position.friendly(Color::WHITE).bits(), position.friendly(Color::BLACK).bits(),
                position.pieces(PieceType::KING).bits(), position.pieces(PieceType::QUEEN).bits(), position.pieces(PieceType::ROOK).bits(),
                position.pieces(PieceType::BISHOP).bits(), position.pieces(PieceType::KNIGHT).bits(),
                position.pieces(PieceType::PAWN).bits(), (enPassantSq == Square::NONE) ? 0 : enPassantSq.index(),
                position.sideToMove() == Color::WHITE);

            if (result == TB_RESULT_FAILED) { return GameResult::NONE; }

            if (result == TB_WIN) {
                return GameResult::WIN;
            } else if (result == TB_LOSS) {
                return GameResult::LOSS;
            }
            return GameResult::DRAW;
        }

        static void init(std::string_view path) noexcept {
            if (tb_init(std::string(path).c_str()) && TB_LARGEST != 0) { loaded_ = true; }
        }

        static void cleanUp() noexcept {
            if (loaded_) {
                tb_free();
                loaded_ = false;
            }
        }

        static inline bool loaded() { return loaded_; }

    private:
        static inline bool loaded_ = false;
    };
}
