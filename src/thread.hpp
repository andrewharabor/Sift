#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "history.hpp"
#include "limits.hpp"
#include "loader.hpp"
#include "move-gen.hpp"
#include "move.hpp"
#include "nnue.hpp"
#include "position.hpp"
#include "score.hpp"
#include "types.hpp"

namespace Sift {
    enum class GameResult : UInt8 { WIN, DRAW, LOSS, NONE };

    struct SearchStackEntry {
        MoveList pv;

        Move excludedMove;

        Move killerMove;

        Int32 staticEval;
        Int32 eval;

        Int32 freduction;

        Int32 movesTried;
        Int32 laterality;

        Move ttMove;

        Move move;
        bool quiet;
    };

    struct MoveStackEntry {
        MoveList list;

        MoveList failLowQuiets;
        MoveList failLowNoisies;
    };

    struct SearchInfo {
        Int32 depth;
        Int32 selDepth;

        MS time;
        UInt64 nodes;
        UInt64 tbHits;

        USize hashfull;

        Int32 score;
        bool lowerBound;
        bool upperBound;

        USize pvIdx;

        MoveList pv;
    };

    struct RootMove {
        Move move = Move::NULL_MOVE;
        MoveList pv;

        Int32 score = Score::NONE;
        Int32 prevScore = Score::NONE;
        Int32 windowScore = Score::NONE;
        Int32 averageScore = Score::NONE;
        Int32 averageSquaredScore = Score::NONE;
        Int32 displayScore = Score::NONE;
        bool lowerBound = false;
        bool upperBound = false;

        Int32 selDepth = 0;
        UInt64 nodes = 0;

        GameResult tbResult = GameResult::NONE;
        Int32 tbRank = 0;
        Int32 tbRangeMin = Score::MIN;
        Int32 tbRangeMax = Score::MAX;

        constexpr RootMove(Move move) noexcept : move(move) {}

        inline void updateTBData(GameResult result, Int32 rank) noexcept {
            assert(result != GameResult::NONE);

            tbResult = result;
            tbRank = rank;

            if (result == GameResult::WIN) {
                tbRangeMin = Score::TB_WON;
                tbRangeMax = Score::MAX;
            } else if (result == GameResult::DRAW) {
                tbRangeMin = 0;
                tbRangeMax = 0;
            } else if (result == GameResult::LOSS) {
                tbRangeMin = Score::MIN;
                tbRangeMax = Score::TB_LOST;
            } else {
                assert(false);
            }
        }
    };

    enum class ThreadFlag : UInt8 { IDLE, START, STOP };

    struct Thread {
        static constexpr USize MAX_PLY = static_cast<USize>(Score::MAX_PLY);

        USize id;
        std::thread thread;

        std::mutex mutex;
        std::condition_variable condition;
        ThreadFlag flag;

        Position position;
        std::atomic_uint64_t nodes;
        std::atomic_uint64_t tbHits;

        Limits limits;

        Int32 depth;
        Int32 selDepth;

        Array<Int32, 2> optimism;

        USize pvIdx;
        USize pvStart;
        USize pvEnd;

        std::vector<RootMove> rootMoves;

        Array<SearchStackEntry, MAX_PLY + 5> stack;
        Array<HistoryStackEntry, MAX_PLY + 5> histStack;
        Array<MoveStackEntry, MAX_PLY + 5> moveStack;

        History history;
        SharedHistory* sharedHistory;

        NNUE nnue;

        Int32 recursiveIID;
        USize nmpMinPly;

        Thread(USize id, std::thread&& thread) : id(id), thread(std::move(thread)), flag(ThreadFlag::START), history(), nnue() {
            reset();
            nnue.load(NetLoader::get(id));
        }

        Thread(const Thread&) = delete;
        Thread& operator=(const Thread&) = delete;

        void reset() noexcept {
            nodes.store(0, std::memory_order_relaxed);
            tbHits.store(0, std::memory_order_relaxed);

            depth = 0;
            selDepth = 0;

            optimism = {0, 0};

            pvIdx = 0;
            pvStart = 0;
            pvEnd = 0;

            recursiveIID = 0;
            nmpMinPly = 0;

            for (USize i = 0; i < stack.size(); i++) {
                stack[i].pv.clear();
                stack[i].excludedMove = Move::NULL_MOVE;
                stack[i].killerMove = Move::NULL_MOVE;
                stack[i].staticEval = Score::NONE;
                stack[i].eval = Score::NONE;
                stack[i].freduction = 0;
                stack[i].movesTried = 0;
                stack[i].laterality = 0;
                stack[i].ttMove = Move::NULL_MOVE;
                stack[i].move = Move::NULL_MOVE;
                stack[i].quiet = false;

                histStack[i].move = Move::NULL_MOVE;
                histStack[i].movedPiece = Piece::NONE;
                histStack[i].capturedPiece = Piece::NONE;
                histStack[i].threats = Bitboard();
                histStack[i].pawnHash = 0;
                histStack[i].contHistSubtable = nullptr;
                histStack[i].contCorrHistSubtable = nullptr;

                moveStack[i].list.clear();
                moveStack[i].failLowQuiets.clear();
                moveStack[i].failLowNoisies.clear();
            }
        }

        constexpr bool main() const noexcept { return id == 0; }

        void start() noexcept {
            mutex.lock();
            flag = ThreadFlag::START;
            mutex.unlock();
            condition.notify_one();
        }

        void wait() noexcept {
            std::unique_lock<std::mutex> lock(mutex);
            condition.wait(lock, [this] { return flag == ThreadFlag::IDLE; });
        }

        void join() noexcept {
            mutex.lock();
            flag = ThreadFlag::STOP;
            mutex.unlock();
            condition.notify_one();
            thread.join();
        }

        void initRootMoves(const std::vector<RootMove>& moves) { rootMoves = moves; }

        void sortSearchedMoves() {
            auto compare = [](const RootMove& move1, const RootMove& move2) {
                if (move1.score == move2.score) { return move1.prevScore > move2.prevScore; }
                return move1.score > move2.score;
            };
            std::stable_sort(rootMoves.begin() + static_cast<Int64>(pvStart), rootMoves.begin() + static_cast<Int64>(pvIdx) + 1, compare);
        }

        void sortRemainingMoves() {
            auto compare = [](const RootMove& move1, const RootMove& move2) {
                if (move1.score == move2.score) { return move1.prevScore > move2.prevScore; }
                return move1.score > move2.score;
            };
            assert(pvIdx <= pvEnd);
            assert(pvEnd <= rootMoves.size());
            std::stable_sort(rootMoves.begin() + static_cast<Int64>(pvIdx), rootMoves.begin() + static_cast<Int64>(pvEnd), compare);
        }

        USize rootMoveIdx(Move move) {
            auto compare = [move](const RootMove& rootMove) { return rootMove.move == move; };
            auto it = std::find_if(rootMoves.begin() + static_cast<Int64>(pvIdx), rootMoves.end(), compare);
            if (it != rootMoves.end()) { return static_cast<USize>(it - rootMoves.begin()); }
            return rootMoves.size();
        }

        const RootMove& bestMove() const { return rootMoves[0]; }

        UInt64 loadNodes() const noexcept { return nodes.load(std::memory_order_relaxed); }

        void incNodes() noexcept { nodes.store(loadNodes() + 1, std::memory_order_relaxed); }

        UInt64 loadTBHits() const noexcept { return tbHits.load(std::memory_order_relaxed); }

        void incTBHits() noexcept { tbHits.store(loadTBHits() + 1, std::memory_order_relaxed); }
    };
}
