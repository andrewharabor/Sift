#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "eval.hpp"
#include "history.hpp"
#include "limits.hpp"
#include "move-gen.hpp"
#include "move-order.hpp"
#include "move.hpp"
#include "nnue.hpp"
#include "numa.hpp"
#include "option.hpp"
#include "position.hpp"
#include "score.hpp"
#include "tb.hpp"
#include "thread.hpp"
#include "tt.hpp"
#include "tunable.hpp"
#include "types.hpp"
#include "updates.hpp"
#include "utils.hpp"
#include "wdl.hpp"

namespace Sift {
    enum class InfoOutput : UInt8 { ALL, MINIMAL, NONE };

    class Search {
    public:
        using SearchInfoCallback = std::function<void(const SearchInfo&)>;
        using BestMoveCallback = std::function<void(Move, Move)>;
        using CurrMoveCallback = std::function<void(Move, Int32, Int32)>;

        static constexpr USize MAX_PLY = Thread::MAX_PLY;

        Search(SearchInfoCallback uciSearchInfo, BestMoveCallback uciBestMove, CurrMoveCallback uciCurrMove) :
            tt_(1),
            timeManager_(),
            multiPV_(1),
            contempt_({0, 0}),
            tbPieceLimit_(0),
            tbProbeDepth_(0),
            tbProbeWDL_(true),
            uciSearchInfo_(std::move(uciSearchInfo)),
            uciBestMove_(std::move(uciBestMove)),
            uciCurrMove_(std::move(uciCurrMove)),
            infoOutput_(InfoOutput::ALL),
            showCurrMove_(true) {
            setPonderHit(false);
            setStop(false);
            setThreads();
            resizeTT();
        }

        ~Search() {
            if (running()) { stop(); }
            joinThreads();
        }

        void setThreads() {
            USize count = (OPTIONS.has("Threads")) ? static_cast<USize>(OPTIONS["Threads"].spinValue()) : OptionList::DEFAULT_THREADS;
            if (threads_.size() != count) {
                joinThreads();
                threads_.clear();
                threads_.reserve(count);
                for (USize i = 0; i < count; i++) {
                    threads_.push_back(std::make_unique<Thread>(i, std::thread()));
                    auto& thread = threads_.back();
                    thread->thread = std::thread([this, &thread] { threadLoop(*thread); });
                    thread->wait();
                }
            }
        }

        void newGame() {
            for (auto& thread : threads_) {
                thread->reset();
                thread->history.reset();
            }
            tt_.reset(threads_.size());

            for (USize node = 0; node < NUMA::nodeCount(); node++) { sharedHistory_.getForNode(node)->reset(); }
        }

        void run(Position& position, TimePoint startTime, const Limits& limits, bool bench = false) {
            for (auto& thread : threads_) { thread->wait(); }

            setStop(false);
            timeManager_.update(startTime, limits, position.sideToMove(), OPTIONS["Ponder"].checkValue());

            tt_.age();

            setPonderHit(false);

            multiPV_ = static_cast<USize>(OPTIONS["MultiPV"].spinValue());

            const Int32 contemptVal = WDL::unnormalize(static_cast<Int32>(OPTIONS["Contempt"].spinValue()), position.materialScore());
            contempt_[position.sideToMove().index()] = contemptVal;
            contempt_[(~position.sideToMove()).index()] = -contemptVal;

            infoOutput_ = (OPTIONS["Minimal"].checkValue() || bench) ? InfoOutput::MINIMAL : InfoOutput::ALL;
            showCurrMove_ = OPTIONS["ShowCurrMove"].checkValue();

            MoveList legalMoves;
            MoveGen::legal(position, legalMoves);

            rootMoves_.clear();
            const MoveList& moves = (limits.searchMoves.empty()) ? legalMoves : limits.searchMoves;
            for (const Move move : moves) { rootMoves_.push_back(RootMove(move)); }

            if (legalMoves.empty() || position.draw(0, legalMoves.empty())) {
                for (auto& thread : threads_) {
                    thread->reset();
                    thread->position = position;
                    thread->limits = limits;
                    thread->initRootMoves(rootMoves_);
                    thread->start();
                }
                return;
            }

            tbPieceLimit_ = std::min(static_cast<USize>(OPTIONS["SyzygyProbeLimit"].spinValue()), static_cast<USize>(TB_LARGEST));
            tbProbeDepth_ = static_cast<Int32>(OPTIONS["SyzygyProbeDepth"].spinValue());
            tbProbeWDL_ = true;

            bool rootTBHit = false;
            if (TB::loaded() && position.occupied().count() <= tbPieceLimit_) {
                const auto [result, dtz] = TB::probeDTZ(position, rootMoves_);

                rootTBHit = (result != GameResult::NONE);

                if (dtz || result != GameResult::WIN) { tbProbeWDL_ = false; }
            }

            if (multiPV_ == 1) {
                Int32 rootMoveCount = 0;
                for (const RootMove& rootMove : rootMoves_) {
                    if (rootMove.tbRank < rootMoves_[0].tbRank) { break; }
                    rootMoveCount++;
                }
                assert(rootMoveCount > 0);

                if (rootMoveCount == 1 || rootMoves_[0].tbResult == GameResult::DRAW) { timeManager_.stopEarly(); }
            }

            for (auto& thread : threads_) {
                thread->reset();
                if (thread->main() && rootTBHit) { thread->incTBHits(); }
                thread->sharedHistory = sharedHistory_.get(thread->id);
                thread->position = position;
                thread->nnue.set(position);
                thread->limits = limits;
                thread->initRootMoves(rootMoves_);
                thread->start();
            }
        }

        UInt64 bench(Position& position, const Limits& limits) {
            run(position, std::chrono::steady_clock::now(), limits, true);

            UInt64 nodes = 0;
            for (auto& thread : threads_) {
                thread->wait();
                nodes += thread->loadNodes();
            }

            return nodes;
        }

        bool running() const {
            for (const auto& thread : threads_) {
                std::lock_guard<std::mutex> lock(thread->mutex);
                if (thread->flag == ThreadFlag::START) { return true; }
            }
            return false;
        }

        void stop() {
            setStop(true);
            for (auto& thread : threads_) { thread->wait(); }
        }

        void ponderHit() { setPonderHit(true); }

        void resizeTT() {
            USize sizeMB = (OPTIONS.has("Hash")) ? static_cast<USize>(OPTIONS["Hash"].spinValue()) : OptionList::DEFAULT_HASH_MB;
            tt_.resize(sizeMB, threads_.size());
        }

    private:
        static constexpr MS CURR_MOVE_DELAY = MS(5000);

        std::vector<std::unique_ptr<Thread>> threads_;

        TT tt_;
        NUMAUniqueAllocation<SharedHistory> sharedHistory_;

        TimeManager timeManager_;
        std::atomic_bool stop_;
        std::atomic_bool ponderHit_;

        USize multiPV_;

        Array<Int32, 2> contempt_;

        USize tbPieceLimit_;
        Int32 tbProbeDepth_;
        bool tbProbeWDL_;

        std::vector<RootMove> rootMoves_;

        SearchInfoCallback uciSearchInfo_;
        BestMoveCallback uciBestMove_;
        CurrMoveCallback uciCurrMove_;

        InfoOutput infoOutput_;
        bool showCurrMove_;

        void joinThreads() {
            for (auto& thread : threads_) { thread->join(); }
        }

        void threadLoop(Thread& thread) {
            NUMA::bindThread(thread.id);

            while (true) {
                std::unique_lock<std::mutex> lock(thread.mutex);
                thread.condition.notify_one();

                thread.flag = ThreadFlag::IDLE;
                thread.condition.wait(lock, [&thread] { return thread.flag != ThreadFlag::IDLE; });
                ThreadFlag flag = thread.flag;
                lock.unlock();

                if (flag == ThreadFlag::STOP) {
                    return;
                } else if (flag == ThreadFlag::START) {
                    searchRoot(thread);
                } else {
                    assert(false);
                }
            }
        }

        void searchRoot(Thread& thread) {
            if (thread.rootMoves.empty() || thread.position.draw(0, thread.rootMoves.empty())) {
                if (thread.main()) {
                    if (infoOutput_ != InfoOutput::NONE) { printNoMoveSearchInfo(thread); }

                    if (thread.limits.infinite || (thread.limits.ponder && !gotPonderHit())) {
                        while (!shouldStop()) { std::this_thread::yield(); }
                    }

                    setStop(true);

                    for (auto& otherThread : threads_) {
                        if (!otherThread->main()) { otherThread->wait(); }
                    }

                    if (infoOutput_ != InfoOutput::NONE) { uciBestMove_(Move::NULL_MOVE, Move::NULL_MOVE); }
                }

                return;
            }

            const Int32 maxDepth = std::min(thread.limits.depth, static_cast<Int32>(MAX_PLY - 1));
            for (Int32 depth = 1; depth <= maxDepth; depth++) {
                thread.depth = depth;

                for (RootMove& rootMove : thread.rootMoves) { rootMove.prevScore = rootMove.score; }

                thread.pvStart = 0;
                thread.pvEnd = 0;

                for (thread.pvIdx = 0; thread.pvIdx < std::min(multiPV_, thread.rootMoves.size()); thread.pvIdx++) {
                    if (thread.pvIdx == thread.pvEnd) {
                        thread.pvStart = thread.pvIdx;
                        for (thread.pvEnd = thread.pvIdx + 1; thread.pvEnd < thread.rootMoves.size(); thread.pvEnd++) {
                            if (thread.rootMoves[thread.pvEnd].tbRank < thread.rootMoves[thread.pvIdx].tbRank) { break; }
                        }
                    }

                    thread.selDepth = 0;

                    const RootMove& rootMove = thread.rootMoves[thread.pvIdx];

                    Int32 alpha = Score::MIN;
                    Int32 beta = Score::MAX;
                    Int32 delta = WINDOW_INIT_DELTA;
                    Int32 freduction = 0;

                    if (depth >= WINDOW_MIN_DEPTH) {
                        alpha = std::max(rootMove.windowScore - delta, Score::MIN);
                        beta = std::min(rootMove.windowScore + delta, Score::MAX);
                        delta += static_cast<Int32>(static_cast<Int64>(std::abs(rootMove.averageSquaredScore)) *
                                                    static_cast<Int64>(WINDOW_SQUARED_SCORE_SCALE) / 1048576);
                    }

                    if (depth >= OPTIMISM_MIN_DEPTH) {
                        const Int32 optimism =
                            OPTIMISM_SCORE_SCALE * rootMove.averageScore / (std::abs(rootMove.averageScore) + OPTIMISM_DIVISOR_OFFSET);
                        thread.optimism[thread.position.sideToMove().index()] = optimism;
                        thread.optimism[(~thread.position.sideToMove()).index()] = -optimism;
                    }

                    while (true) {
                        const Int32 fdepth = std::max(depth * FDEPTH_SCALE - freduction, 1);
                        const Int32 score = search<true, true>(thread, fdepth, alpha, beta, 0, 0, false);
                        thread.sortRemainingMoves();

                        if (shouldStop()) { break; }

                        if (infoOutput_ == InfoOutput::ALL && thread.main() && (score <= alpha || score >= beta) && multiPV_ == 1) {
                            printSearchInfo(thread, thread.pvIdx, depth);
                        }

                        if (score <= alpha) {
                            beta = (alpha + beta) / 2;
                            alpha = std::max(score - delta, Score::MIN);
                            freduction = 0;
                        } else if (score >= beta) {
                            beta = std::min(score + delta, Score::MAX);
                            freduction = std::min(freduction + WINDOW_FAIL_HIGH_FREDUCTION, WINDOW_MAX_FREDUCTION);
                        } else {
                            break;
                        }

                        delta += delta * WINDOW_WIDENING_SCALE / 128;
                    }

                    thread.sortSearchedMoves();

                    if (shouldStop()) { break; }
                }

                if (infoOutput_ == InfoOutput::ALL && thread.main()) {
                    for (USize idx = 0; idx < std::min(multiPV_, thread.rootMoves.size()); idx++) { printSearchInfo(thread, idx, depth); }
                }

                if (thread.main() && (!thread.limits.ponder || gotPonderHit()) &&
                    timeManager_.stopSoft(thread.limits, depth, thread.bestMove().move, thread.bestMove().score, thread.bestMove().nodes,
                        thread.loadNodes())) {
                    setStop(true);
                }

                if (shouldStop()) { break; }
            }

            if (thread.main()) {
                if (thread.limits.infinite || (thread.limits.ponder && !gotPonderHit())) {
                    while (!shouldStop()) { std::this_thread::yield(); }
                }

                setStop(true);

                for (auto& otherThread : threads_) {
                    if (!otherThread->main()) { otherThread->wait(); }
                }

                if (infoOutput_ != InfoOutput::NONE) {
                    const Thread& bestThread = selectThread();

                    if (!bestThread.main() || infoOutput_ == InfoOutput::MINIMAL) { printSearchInfo(bestThread, 0, bestThread.depth); }

                    Move ponder = (bestThread.bestMove().pv.size() > 1 ? bestThread.bestMove().pv[1] : Move::NULL_MOVE);
                    uciBestMove_(bestThread.bestMove().move, ponder);
                }
            }
        }

        template<bool PV_NODE, bool ROOT_NODE>
        Int32 search(Thread& thread, Int32 fdepth, Int32 alpha, Int32 beta, USize ply, USize moveStackIdx, bool cutNode) {
            static_assert(PV_NODE || !ROOT_NODE);
            assert(alpha < beta);
            assert(!(PV_NODE && cutNode));

            Position& position = thread.position;
            std::span<const HistoryStackEntry> histStack = thread.histStack;
            History& history = thread.history;
            SharedHistory* sharedHistory = thread.sharedHistory;
            SearchStackEntry& curr = thread.stack[ply];
            MoveStackEntry& moves = thread.moveStack[moveStackIdx];

            curr.pv.clear();

            if (thread.main() && (!thread.limits.ponder || gotPonderHit()) && timeManager_.stopHard(thread.limits, thread.loadNodes())) {
                setStop(true);
                return 0;
            }

            if (shouldStop()) { return 0; }

            if constexpr (PV_NODE) { thread.selDepth = std::max(thread.selDepth, static_cast<Int32>(ply + 1)); }

            fdepth = std::min(fdepth, static_cast<Int32>(MAX_PLY - 1) * FDEPTH_SCALE);

            alpha = std::max(alpha, Score::matedIn(static_cast<Int32>(ply)));
            beta = std::min(beta, Score::mateIn(static_cast<Int32>(ply)));
            if (alpha >= beta) { return alpha; }

            const bool inCheck = position.inCheck();

            const Int32 drawScore = Score::drawScore(thread.loadNodes());

            if constexpr (!ROOT_NODE) {
                if (position.halfmoves() >= 3 && alpha < drawScore && position.upcomingRepetition(ply)) {
                    alpha = drawScore;
                    if (alpha >= beta) {
                        if (!inCheck) {
                            sharedHistory->updateCorrHist(position, histStack, ply, fdepth, alpha,
                                Eval::adjusted(position, thread.nnue, thread.optimism, contempt_,
                                    sharedHistory->correction(position, histStack, ply)));
                        }
                        return alpha;
                    }
                }
            }

            if (positionDraw(thread, ply)) { return drawScore; }

            if (ply >= MAX_PLY) {
                return (inCheck) ? 0 :
                                   Eval::adjusted(position, thread.nnue, thread.optimism, contempt_,
                                       sharedHistory->correction(position, histStack, ply));
            }

            if (fdepth <= 0) { return qsearch<PV_NODE>(thread, alpha, beta, ply, moveStackIdx); }

            SearchStackEntry empty = SearchStackEntry();
            SearchStackEntry& prev = (!ROOT_NODE) ? thread.stack[ply - 1] : empty;
            SearchStackEntry& next = thread.stack[ply + 1];

            HistoryStackEntry emptyHist = HistoryStackEntry();
            HistoryStackEntry& prevHist = (!ROOT_NODE) ? thread.histStack[ply - 1] : emptyHist;

            const bool excluded = curr.excludedMove != Move::NULL_MOVE;

            TTEntry ttEntry = TTEntry();
            bool ttHit = false;

            if (!excluded) {
                ttHit = tt_.probe(ttEntry, position.hash(), static_cast<Int32>(ply), static_cast<Int32>(position.halfmoves()));

                if constexpr (!ROOT_NODE && PV_NODE) {
                    if (fdepth >= IID_MIN_FDEPTH && ttEntry.move == Move::NULL_MOVE) {
                        const Int32 iidFdepth = (IID_FDEPTH_SCALE * fdepth - IID_FDEPTH_OFFSET) / 1024;

                        thread.recursiveIID++;
                        search<true, false>(thread, iidFdepth, alpha, beta, ply, moveStackIdx, false);
                        thread.recursiveIID--;

                        ttHit = tt_.probe(ttEntry, position.hash(), static_cast<Int32>(ply), static_cast<Int32>(position.halfmoves()));

                        if (thread.recursiveIID > 0 && ttHit && ttEntry.fdepth >= fdepth) { return ttEntry.score; }
                    }
                }

                if constexpr (!PV_NODE) {
                    if (ttHit && ttEntry.fdepth >= fdepth && (ttEntry.score <= alpha || cutNode) &&
                        ((ttEntry.bound == TTBound::EXACT) || (ttEntry.bound == TTBound::LOWER && ttEntry.score >= beta) ||
                            (ttEntry.bound == TTBound::UPPER && ttEntry.score <= alpha))) {
                        if (ttEntry.score >= beta && ttEntry.move != Move::NULL_MOVE && position.quiet(ttEntry.move) &&
                            position.legal(ttEntry.move)) {
                            const Int32 bonus =
                                History::bonus(fdepth, TT_CUTOFF_BONUS_DEPTH_SCALE, TT_CUTOFF_BONUS_OFFSET, TT_CUTOFF_BONUS_MAX);
                            history.updateQuietHists(position, histStack, ttEntry.move, ply, bonus);
                        }

                        if (static_cast<Int32>(position.halfmoves()) < TT_CUTOFF_MAX_HALFMOVES) { return ttEntry.score; }
                    }
                }
            }

            const Move ttMove = (ROOT_NODE) ? thread.rootMoves[thread.pvIdx].move : ttEntry.move;
            const bool noisyTTMove = ttMove != Move::NULL_MOVE && position.noisy(ttMove);
            const bool ttPV = PV_NODE || (ttHit && ttEntry.pv);

            curr.ttMove = ttMove;

            curr.movesTried = 0;
            curr.laterality = 0;

            const USize pieceCount = position.occupied().count();

            Int32 tbMinScore = Score::MIN;
            Int32 tbMaxScore = Score::MAX;

            if constexpr (!ROOT_NODE) {
                if (TB::loaded() && tbProbeWDL_ && pieceCount <= tbPieceLimit_ &&
                    (pieceCount < tbPieceLimit_ || fdepth / FDEPTH_SCALE >= tbProbeDepth_) && !excluded && position.halfmoves() == 0 &&
                    position.castlingRights().empty()) {
                    const GameResult result = TB::probeWDL(position);

                    if (result != GameResult::NONE) {
                        thread.incTBHits();

                        Int32 score = drawScore;
                        TTBound bound = TTBound::EXACT;

                        if (result == GameResult::WIN) {
                            score = Score::TB_WON - static_cast<Int32>(ply);
                            bound = TTBound::LOWER;
                        } else if (result == GameResult::LOSS) {
                            score = Score::TB_LOST + static_cast<Int32>(ply);
                            bound = TTBound::UPPER;
                        }

                        if (bound == TTBound::EXACT || (bound == TTBound::UPPER && score <= alpha) ||
                            (bound == TTBound::LOWER && score >= beta)) {
                            tt_.store(position.hash(), static_cast<Int32>(ply), score, Score::NONE, Move::NULL_MOVE, fdepth, ttPV, bound);
                            return score;
                        }

                        if constexpr (PV_NODE) {
                            if (bound == TTBound::UPPER) {
                                tbMaxScore = score;
                            } else {
                                alpha = std::max(alpha, score);
                                tbMinScore = score;
                            }
                        }
                    }
                }
            }

            Int32 rawStaticEval = Score::NONE;
            Int32 complexity = 0;

            if (!excluded) {
                if (inCheck) {
                    curr.staticEval = Score::NONE;
                    curr.eval = Score::NONE;
                } else {
                    rawStaticEval =
                        (ttHit && ttEntry.staticEval != Score::NONE) ? ttEntry.staticEval : Eval::raw(position, thread.nnue, contempt_);
                    const Int32 correction = sharedHistory->correction(position, histStack, ply);
                    complexity = std::abs(correction);
                    curr.staticEval = Eval::adjust(rawStaticEval, position, thread.optimism, correction);
                    curr.eval = curr.staticEval;
                    if (ttHit &&
                        ((ttEntry.bound == TTBound::EXACT) || (ttEntry.bound == TTBound::LOWER && ttEntry.score >= curr.staticEval) ||
                            (ttEntry.bound == TTBound::UPPER && ttEntry.score <= curr.staticEval))) {
                        curr.eval = ttEntry.score;
                    }

                    if (!ttHit) { tt_.store(position.hash(), 0, Score::NONE, rawStaticEval, Move::NULL_MOVE, 0, ttPV, TTBound::NONE); }
                }

                if constexpr (!ROOT_NODE) {
                    if (!inCheck && prev.move != Move::NULL_MOVE && prev.quiet && prev.staticEval != Score::NONE) {
                        const Int32 gain = -prev.staticEval - curr.staticEval;
                        const Int32 bonus = std::clamp(EVAL_POLICY_BONUS_BASE + gain * EVAL_POLICY_BONUS_GAIN_SCALE, EVAL_POLICY_BONUS_MIN,
                            EVAL_POLICY_BONUS_MAX);
                        history.updateMainPawnHists(prevHist, bonus);
                    }
                }
            }

            next.killerMove = Move::NULL_MOVE;

            bool improving = [&]() {
                if (inCheck) { return false; }
                if (ply > 1 && thread.stack[ply - 2].staticEval != Score::NONE) {
                    return curr.staticEval > thread.stack[ply - 2].staticEval;
                }
                if (ply > 3 && thread.stack[ply - 4].staticEval != Score::NONE) {
                    return curr.staticEval > thread.stack[ply - 4].staticEval;
                }
                return true;
            }();

            if (fdepth >= IIR_MIN_FDEPTH && !excluded && (PV_NODE || cutNode) &&
                (!ttHit || (ttEntry.move != Move::NULL_MOVE && ttEntry.fdepth + IIR_TT_FDEPTH_OFFSET < fdepth))) {
                fdepth -= IIR_FREDUCTION;
            }

            if constexpr (!PV_NODE) {
                if (!inCheck && !excluded) {
                    if (prev.freduction >= HINDSIGHT_FEXT_MIN_FREDUCTION && prev.staticEval != Score::NONE &&
                        curr.staticEval + prev.staticEval <= 0) {
                        fdepth += HINDSIGHT_FEXTENSION;
                    }

                    if (fdepth >= HINDSIGHT_FRED_MIN_FDEPTH && prev.freduction >= HINDSIGHT_FRED_MIN_FREDUCTION &&
                        prev.staticEval != Score::NONE && curr.staticEval + prev.staticEval >= HINDSIGHT_FRED_MARGIN) {
                        fdepth -= HINDSIGHT_FREDUCTION;
                    }

                    const Int32 rfpMargin = [&] {
                        Int64 margin = 0;
                        margin += static_cast<Int64>(RFP_MARGIN_LINEAR_DEPTH_SCALE) * fdepth / FDEPTH_SCALE;
                        margin += static_cast<Int64>(RFP_MARGIN_QUADRATIC_DEPTH_SCALE) * fdepth * fdepth / (FDEPTH_SCALE * FDEPTH_SCALE);
                        margin -= static_cast<Int64>(RFP_MARGIN_IMPROVING_SCALE) * improving;
                        margin += static_cast<Int64>(RFP_MARGIN_COMPLEXITY_SCALE) * complexity / 1024;
                        return static_cast<Int32>(margin);
                    }();

                    if (fdepth <= RFP_MAX_FDEPTH && curr.eval - rfpMargin >= beta) {
                        return (!Score::decisive(curr.eval) && !Score::decisive(beta)) ?
                                   Utils::interpolate<1024>(curr.eval, beta, RFP_FAIL_FIRM_FACTOR) :
                                   curr.eval;
                    }

                    const Int32 razoringMargin = [&] {
                        Int32 margin = 0;
                        margin += RAZORING_MARGIN_DEPTH_SCALE * fdepth / FDEPTH_SCALE;
                        margin -= RAZORING_MARGIN_NON_IMPROVING_SCALE * !improving;
                        return margin;
                    }();

                    if (fdepth <= RAZORING_MAX_FDEPTH && curr.eval + razoringMargin <= alpha) {
                        const Int32 score = qsearch<false>(thread, alpha, alpha + 1, ply, moveStackIdx);
                        if (score <= alpha) { return score; }
                    }

                    const Int32 nmpBetaMargin = [&] {
                        Int32 margin = NMP_MARGIN_BASE;
                        margin -= NMP_MARGIN_DEPTH_SCALE * fdepth / (FDEPTH_SCALE * 128);
                        margin -= NMP_MARGIN_IMPROVING_SCALE * improving;
                        return std::max(margin, 0);
                    }();

                    if (fdepth >= NMP_MIN_FDEPTH && ply >= thread.nmpMinPly && curr.staticEval >= beta + nmpBetaMargin &&
                        position.nullPly() > 0 && !(ttEntry.bound == TTBound::UPPER && ttEntry.score < beta) &&
                        position.nonPawnMaterial(position.sideToMove())) {
                        tt_.prefetch(position.hashAfter(Move::NULL_MOVE));

                        const Int32 freduction = [&] {
                            Int32 freduction = NMP_FRED_BASE;
                            freduction += NMP_FRED_FDEPTH_SCALE * fdepth / 1024;
                            freduction += std::min((curr.staticEval - beta) * NMP_FRED_STATIC_EVAL_SCALE, NMP_FRED_STATIC_EVAL_MAX);
                            return freduction;
                        }();

                        const Int32 nmpFdepth = fdepth - freduction;

                        makeNullMove(thread, ply);

                        const Int32 score = -search<false, false>(thread, nmpFdepth, -beta, -beta + 1, ply + 1, moveStackIdx, !cutNode);

                        unmakeNullMove(thread, ply);

                        if (shouldStop()) { return 0; }

                        if (score >= beta) {
                            if (fdepth <= NMP_NO_VERIF_MAX_FDEPTH || thread.nmpMinPly > 0 || score >= beta + NMP_NO_VERIF_MARGIN) {
                                return (Score::decisive(score)) ? beta : score;
                            }

                            thread.nmpMinPly = ply + static_cast<USize>(NMP_MIN_PLY_FDEPTH_SCALE * nmpFdepth / (FDEPTH_SCALE * 128));
                            const Int32 verifScore = search<false, false>(thread, nmpFdepth, beta - 1, beta, ply, moveStackIdx + 1, true);
                            thread.nmpMinPly = 0;

                            if (shouldStop()) { return 0; }

                            if (verifScore >= beta) { return verifScore; }
                        } else if (score < beta && score >= beta - NMP_REFUTE_FRED_MARGIN && fdepth >= NMP_REFUTE_FRED_MIN_FDEPTH) {
                            fdepth -= NMP_REFUTE_FREDUCTION;
                        }
                    }

                    const Int32 probcutBeta = beta + PROBCUT_BETA_OFFSET + improving * PROBCUT_BETA_IMPROVING_SCALE;
                    const Int32 probcutFdepth = std::max(fdepth - PROBCUT_FREDUCTION, 1);
                    if (fdepth >= PROBCUT_MIN_FDEPTH && !ttPV && !Score::decisive(beta) && (ttMove == Move::NULL_MOVE || noisyTTMove) &&
                        (!ttHit || ttEntry.fdepth < probcutFdepth || ttEntry.score >= probcutBeta)) {
                        const Int32 seeThreshold = (probcutBeta - curr.staticEval) * PROBCUT_SEE_THRESHOLD_STATIC_EVAL_SCALE / 128;

                        MoveOrder moveOrder = MoveOrder::probcut(moves.list, position, history, histStack, ttMove, ply);
                        Move move;
                        while ((move = moveOrder.next()) != Move::NULL_MOVE) {
                            if (!position.see(move, seeThreshold)) { continue; }

                            tt_.prefetch(position.hashAfter(move));

                            makeMove(thread, move, ply);

                            Int32 score = -qsearch<false>(thread, -probcutBeta, -probcutBeta + 1, ply + 1, moveStackIdx + 1);
                            if (score >= probcutBeta) {
                                score = -search<false, false>(thread, probcutFdepth - FDEPTH_SCALE, -probcutBeta, -probcutBeta + 1, ply + 1,
                                    moveStackIdx + 1, !cutNode);
                            }

                            unmakeMove(thread, ply);

                            if (shouldStop()) { return 0; }

                            if (score >= probcutBeta) {
                                tt_.store(position.hash(), static_cast<Int32>(ply), score, rawStaticEval, move, probcutFdepth, false,
                                    TTBound::LOWER);
                                return (!Score::decisive(score)) ? Utils::interpolate<1024>(score, beta, PROBCUT_FAIL_FIRM_FACTOR) : score;
                            }
                        }
                    }
                }
            }

            if (!excluded) {
                const Int32 ttProbcutBeta = beta + TT_PROBCUT_BETA_OFFSET;
                if (!ttPV && ttEntry.bound == TTBound::LOWER && ttEntry.fdepth + TT_PROBCUT_TT_FDEPTH_OFFSET >= fdepth &&
                    ttEntry.score >= ttProbcutBeta && !Score::decisive(ttEntry.score) && !Score::decisive(beta)) {
                    return ttEntry.score;
                }

                if (fdepth >= IIR2_MIN_FDEPTH && cutNode && !ttHit) { fdepth -= IIR2_FREDUCTION; }
            }

            moves.failLowQuiets.clear();
            moves.failLowNoisies.clear();

            Move bestMove = Move::NULL_MOVE;
            Int32 bestScore = Score::NONE;
            TTBound bound = TTBound::UPPER;

            Int32 alphaRaises = 0;

            Int32 movesTried = 0;
            Int32 laterality = 0;

            MoveOrder moveOrder = MoveOrder::search(moves.list, position, history, histStack, ttMove, ply);
            Move move;
            while ((move = moveOrder.next()) != Move::NULL_MOVE) {
                if constexpr (ROOT_NODE) {
                    if (thread.rootMoveIdx(move) >= thread.rootMoves.size()) { continue; }

                    if (infoOutput_ == InfoOutput::ALL && thread.main() && showCurrMove_ && timeManager_.elapsed() >= CURR_MOVE_DELAY) {
                        uciCurrMove_(move, movesTried + 1, thread.depth);
                    }
                }

                if (move == curr.excludedMove) { continue; }

                const bool quiet = position.quiet(move);

                const Int32 historyScore =
                    (quiet) ? history.quietScore(position, histStack, move, ply) : history.noisyScore(position, move);

                const Int32 lmrBase = LMR_TABLE[quiet][static_cast<USize>(fdepth / FDEPTH_SCALE)][static_cast<USize>(movesTried + 1)];

                if constexpr (!ROOT_NODE) {
                    if (!Score::loss(bestScore)) {
                        const Int32 lmrFdepth = [&] {
                            Int32 freduction = lmrBase;
                            freduction -= ((quiet) ? LMR_FDEPTH_QUIET_HISTORY_SCALE : LMR_FDEPTH_NOISY_HISTORY_SCALE) * historyScore / 4096;
                            freduction += LMR_FDEPTH_NON_PV_SCALE * !PV_NODE;
                            freduction += LMR_FDEPTH_NON_IMPROVING_SCALE * !improving;
                            freduction *= FDEPTH_SCALE;
                            freduction /= 1024;
                            return std::max(fdepth - freduction, 0);
                        }();

                        if (quiet) {
                            const Int32 lmpMargin = [&] {
                                Int64 margin = LMP_MARGIN_BASE;
                                margin += static_cast<Int64>(LMP_MARGIN_DEPTH_SCALE) * fdepth * fdepth / (FDEPTH_SCALE * FDEPTH_SCALE);
                                margin = margin * (improving ? LMP_MARGIN_IMPROVING_SCALE : LMP_MARGIN_NON_IMPROVING_SCALE) / 256;
                                margin += static_cast<Int64>(LMP_MARGIN_HISTORY_SCALE) * historyScore / 32768;
                                margin /= 256;
                                return static_cast<Int32>(margin);
                            }();

                            if (movesTried >= lmpMargin) {
                                moveOrder.skipQuiets();
                                continue;
                            }

                            const Int32 qfpMargin = [&] {
                                Int32 margin = QFP_MARGIN_BASE;
                                margin += QFP_MARGIN_DEPTH_SCALE * lmrFdepth / FDEPTH_SCALE;
                                margin += historyScore / QFP_MARGIN_HISTORY_DIVISOR;
                                margin += QFP_MARGIN_KILLER_SCALE * (move == curr.killerMove);
                                return margin;
                            }();

                            if (lmrFdepth <= QFP_MAX_FDEPTH && !inCheck && !position.directCheck(move) &&
                                curr.staticEval + qfpMargin <= alpha) {
                                moveOrder.skipQuiets();
                                continue;
                            }

                            const Int32 qhpMargin = [&] {
                                Int32 margin = QHP_MARGIN_BASE;
                                margin -= QHP_MARGIN_DEPTH_SCALE * fdepth / FDEPTH_SCALE;
                                return margin;
                            }();

                            if (fdepth <= QHP_MAX_FDEPTH && historyScore < qhpMargin && move != curr.killerMove) {
                                moveOrder.skipQuiets();
                                continue;
                            }
                        } else {
                            const Int32 bnfpMargin = [&] {
                                Int32 margin = BNFP_MARGIN_BASE;
                                margin += BNFP_MARGIN_DEPTH_SCALE * lmrFdepth / FDEPTH_SCALE;
                                margin += historyScore / BNFP_MARGIN_HISTORY_DIVISOR;
                                return margin;
                            }();

                            if (lmrFdepth <= BNFP_MAX_FDEPTH && moveOrder.stage() >= MoveOrderStage::BAD_NOISY && !inCheck &&
                                curr.staticEval + bnfpMargin <= alpha) {
                                break;
                            }

                            const Int32 cfpMargin = [&] {
                                Int32 margin = CFP_MARGIN_BASE;
                                margin += CFP_MARGIN_DEPTH_SCALE * lmrFdepth / FDEPTH_SCALE;
                                return margin;
                            }();

                            if (lmrFdepth <= CFP_MAX_FDEPTH && position.capture(move) && !inCheck && curr.staticEval + cfpMargin <= alpha) {
                                continue;
                            }

                            const Int32 nhpMargin = [&] {
                                Int64 margin = NHP_MARGIN_BASE;
                                margin -= static_cast<Int64>(NHP_MARGIN_DEPTH_SCALE) * fdepth * fdepth / (FDEPTH_SCALE * FDEPTH_SCALE);
                                return static_cast<Int32>(margin);
                            }();

                            if (fdepth <= NHP_MAX_FDEPTH && historyScore < nhpMargin) { continue; }
                        }

                        const Int32 seeThreshold = (quiet) ? (static_cast<Int32>(static_cast<Int64>(SEE_THRESHOLD_QUIET_DEPTH_SCALE) *
                                                                                 lmrFdepth * lmrFdepth / (FDEPTH_SCALE * FDEPTH_SCALE))) :
                                                             (std::min(SEE_THRESHOLD_NOISY_DEPTH_SCALE * lmrFdepth / FDEPTH_SCALE -
                                                                           historyScore / SEE_THRESHOLD_NOISY_HISTORY_DIVISOR,
                                                                 0));
                        if (moveOrder.stage() >= MoveOrderStage::QUIET && !position.see(move, seeThreshold)) { continue; }
                    }
                }

                Int32 fextension = 0;
                if constexpr (!ROOT_NODE) {
                    if (move == ttMove && !excluded) {
                        if (fdepth >= SE_MIN_FDEPTH_BASE + ttPV * SE_MIN_FDEPTH_TT_PV_SCALE &&
                            ttEntry.fdepth + SE_TT_FDEPTH_OFFSET >= fdepth && ttEntry.bound != TTBound::UPPER &&
                            !Score::decisive(ttEntry.score)) {
                            const Int32 seBetaMargin = SE_BETA_MARGIN_BASE + SE_BETA_MARGIN_PREV_PV_SCALE * (ttPV && !PV_NODE);
                            const Int32 seBeta = ttEntry.score - fdepth * seBetaMargin / (FDEPTH_SCALE * 128);
                            const Int32 seFdepth = fdepth * SE_FDEPTH_SCALE / 128;

                            curr.excludedMove = move;
                            const Int32 score = search<false, false>(thread, seFdepth, seBeta - 1, seBeta, ply, moveStackIdx + 1, cutNode);
                            curr.excludedMove = Move::NULL_MOVE;

                            if (score < seBeta) {
                                const Int32 doubleFextMargin = [&] {
                                    Int32 margin = SE_DOUBLE_FEXT_MARGIN_BASE;
                                    margin += SE_DOUBLE_FEXT_MARGIN_PV_SCALE * PV_NODE;
                                    margin += SE_DOUBLE_FEXT_MARGIN_NEW_PV_SCALE * (PV_NODE && !(ttHit && ttEntry.pv));
                                    margin += SE_DOUBLE_FEXT_MARGIN_COMPLEXITY_SCALE * complexity / 8192;
                                    return margin;
                                }();

                                const Int32 tripleFextMargin = [&] {
                                    Int32 margin = SE_TRIPLE_FEXT_MARGIN_BASE;
                                    margin += SE_TRIPLE_FEXT_MARGIN_PV_SCALE * PV_NODE;
                                    margin += SE_TRIPLE_FEXT_MARGIN_NEW_PV_SCALE * (PV_NODE && !(ttHit && ttEntry.pv));
                                    margin += SE_TRIPLE_FEXT_MARGIN_NOISY_TT_MOVE_SCALE * noisyTTMove;
                                    margin += SE_TRIPLE_FEXT_MARGIN_KILLER_SCALE * (move == curr.killerMove);
                                    margin += SE_TRIPLE_FEXT_MARGIN_COMPLEXITY_SCALE * complexity / 8192;
                                    return margin;
                                }();

                                const Int32 quadrupleFextMargin = [&] {
                                    Int32 margin = SE_QUADRUPLE_FEXT_MARGIN_BASE;
                                    margin += SE_QUADRUPLE_FEXT_MARGIN_PV_SCALE * PV_NODE;
                                    margin += SE_QUADRUPLE_FEXT_MARGIN_NEW_PV_SCALE * (PV_NODE && !(ttHit && ttEntry.pv));
                                    margin += SE_QUADRUPLE_FEXT_MARGIN_NOISY_TT_MOVE_SCALE * noisyTTMove;
                                    margin += SE_QUADRUPLE_FEXT_MARGIN_KILLER_SCALE * (move == curr.killerMove);
                                    margin += SE_QUADRUPLE_FEXT_MARGIN_COMPLEXITY_SCALE * complexity / 8192;
                                    return margin;
                                }();

                                fextension += SE_SINGLE_FEXTENSION;
                                fextension += SE_DOUBLE_FEXTENSION * (score < seBeta - doubleFextMargin);
                                fextension += SE_TRIPLE_FEXTENSION * (score < seBeta - tripleFextMargin);
                                fextension += SE_QUADRUPLE_FEXTENSION * (score < seBeta - quadrupleFextMargin);
                            } else if (score >= beta && !Score::decisive(score)) {
                                if (!inCheck && score > curr.staticEval) {
                                    sharedHistory->updateCorrHist(position, histStack, ply, seFdepth, score, curr.staticEval);
                                }
                                return Utils::interpolate<1024>(score, beta, MULTICUT_FAIL_FIRM_FACTOR);
                            } else if (ttEntry.score >= beta) {
                                fextension -= SE_BETA_NEG_FEXTENSION;
                            } else if (cutNode) {
                                fextension -= SE_CUT_NODE_NEG_FEXTENSION;
                            } else if (ttEntry.score <= alpha) {
                                fextension -= SE_ALPHA_NEG_FEXTENSION;
                            } else if (ttEntry.score <= score) {
                                fextension -= SE_SCORE_NEG_FEXTENSION;
                            }

                            if constexpr (!PV_NODE) {
                                if (fdepth <= MLDE_MAX_FDEPTH && score < seBeta + MLDE_MARGIN) { fextension += MLDE_FEXTENSION; }
                            }
                        } else if (fdepth <= LDSE_MAX_FDEPTH && !inCheck && ttEntry.bound == TTBound::LOWER) {
                            fextension += (curr.staticEval <= alpha - LDSE_SINGLE_FEXT_MARGIN) * LDSE_SINGLE_FEXTENSION +
                                          (!PV_NODE && !noisyTTMove && ttEntry.fdepth + LDSE_DOUBLE_FEXT_TT_FDEPTH_OFFSET >= fdepth &&
                                              curr.staticEval <= alpha - LDSE_DOUBLE_FEXT_MARGIN) *
                                              LDSE_DOUBLE_FEXTENSION;
                        }
                    }
                }

                const UInt64 nodesBefore = thread.loadNodes();

                tt_.prefetch(position.hashAfter(move));

                makeMove(thread, move, ply);
                movesTried++;
                laterality = prev.laterality + std::max(std::bit_width(static_cast<UInt64>(movesTried)) - 2, 0);

                curr.movesTried = movesTried;
                curr.laterality = laterality;

                const bool givesCheck = position.givesCheck();

                Int32 newFdepth = fdepth + fextension - FDEPTH_SCALE;
                Int32 score = 0;

                if (fdepth >= LMR_MIN_FDEPTH && movesTried >= LMR_MIN_MOVES + ROOT_NODE) {
                    const Int32 lmrFreduction = [&] {
                        Int32 freduction = lmrBase;
                        freduction += LMR_FRED_OFFSET;
                        freduction -= ((quiet) ? LMR_FRED_QUIET_HISTORY_SCALE : LMR_FRED_NOISY_HISTORY_SCALE) * historyScore / 4096;
                        freduction -= LMR_FRED_IMPROVING_SCALE * improving;
                        freduction -= LMR_FRED_GIVES_CHECK_SCALE * givesCheck;
                        freduction -= LMR_FRED_IN_CHECK_SCALE * inCheck;
                        freduction += LMR_WINNING_BETA_SCALE * Score::win(beta);
                        freduction += LMR_FRED_CUT_NODE_SCALE * cutNode;
                        freduction += LMR_FRED_NON_PV_SCALE * !PV_NODE;
                        freduction -= LMR_FRED_KILLER_SCALE * (move == curr.killerMove);
                        freduction += LMR_FRED_NOISY_TT_MOVE_SCALE * noisyTTMove;
                        freduction += LMR_FRED_NO_TT_MOVE_SCALE * (cutNode && !ttPV && ttMove == Move::NULL_MOVE);
                        freduction += LMR_FRED_TT_EXACT_SCALE * (ttEntry.bound == TTBound::EXACT);
                        freduction += LMR_FRED_TT_FAIL_LOW_SCALE * (ttHit && ttEntry.score <= alpha);
                        freduction += LMR_FRED_TT_LOW_FDEPTH_SCALE * (ttHit && ttEntry.fdepth < fdepth);
                        freduction -= LMR_FRED_TT_PV_SCALE * ttPV;
                        freduction -= LMR_FRED_TT_PV_CAPTURE_SCALE * (ttPV && !cutNode && position.capture(move));
                        freduction -= LMR_FRED_TT_PV_ALPHA_RAISE_SCALE * (ttPV && ttHit && ttEntry.score > alpha);
                        freduction -= LMR_FRED_TT_PV_HIGH_FDEPTH_SCALE * (ttPV && ttEntry.fdepth >= fdepth);
                        freduction += LMR_FRED_ALPHA_RAISES_SCALE * alphaRaises;
                        freduction += LMR_FRED_LATERALITY_SCALE * laterality;
                        freduction -= LMR_FRED_COMPLEXITY_SCALE * complexity / 128;
                        freduction *= FDEPTH_SCALE;
                        freduction /= 1024;
                        return freduction;
                    }();

                    const Int32 reducedFdepth = std::min(std::max(newFdepth - lmrFreduction, 1), newFdepth);

                    curr.freduction = newFdepth - reducedFdepth;
                    score = -search<false, false>(thread, reducedFdepth, -alpha - 1, -alpha, ply + 1, moveStackIdx + 1, true);
                    curr.freduction = 0;

                    if (score > alpha) {
                        const bool doDeeper =
                            score > bestScore + DEEPER_SEARCH_MARGIN_BASE + DEEPER_SEARCH_MARGIN_DEPTH_SCALE * newFdepth / FDEPTH_SCALE;
                        newFdepth += doDeeper * DEEPER_SEARCH_FEXTENSION;

                        const bool doShallower = score < bestScore + SHALLOWER_SEARCH_MARGIN_BASE +
                                                             SHALLOWER_SEARCH_MARGIN_DEPTH_SCALE * newFdepth / FDEPTH_SCALE;
                        newFdepth -= doShallower * SHALLOWER_SEARCH_FREDUCTION;

                        if (reducedFdepth < newFdepth) {
                            score = -search<false, false>(thread, newFdepth, -alpha - 1, -alpha, ply + 1, moveStackIdx + 1, !cutNode);
                        }

                        if (quiet && (score <= alpha || score >= beta) && !shouldStop()) {
                            Int32 bonus =
                                (score >= beta) ?
                                    History::bonus(newFdepth, POST_LMR_BONUS_DEPTH_SCALE, POST_LMR_BONUS_OFFSET, POST_LMR_BONUS_MAX) :
                                    -History::bonus(newFdepth, POST_LMR_PENALTY_DEPTH_SCALE, POST_LMR_PENALTY_OFFSET, POST_LMR_PENALTY_MAX);
                            history.updateQuietHists(position, histStack, move, ply, bonus);
                        }
                    }
                } else if (!PV_NODE || movesTried > 1) {
                    score = -search<false, false>(thread, newFdepth, -alpha - 1, -alpha, ply + 1, moveStackIdx + 1, !cutNode);
                }

                if constexpr (PV_NODE) {
                    if (movesTried == 1 || score > alpha) {
                        if (ROOT_NODE || (move == ttMove && ttEntry.fdepth >= PRE_QSEARCH_MIN_TT_FDEPTH)) {
                            newFdepth = std::max(newFdepth, PRE_QSEARCH_FDEPTH);
                        }
                        score = -search<true, false>(thread, newFdepth, -beta, -alpha, ply + 1, moveStackIdx + 1, false);
                    }
                }

                unmakeMove(thread, ply);

                if (shouldStop()) { return 0; }

                if constexpr (ROOT_NODE) {
                    const USize rootMoveIdx = thread.rootMoveIdx(move);
                    assert(rootMoveIdx < thread.rootMoves.size());

                    RootMove& rootMove = thread.rootMoves[rootMoveIdx];
                    rootMove.windowScore = score;
                    rootMove.nodes += thread.loadNodes() - nodesBefore;

                    if (movesTried == 1 || score > alpha) {
                        rootMove.score = score;
                        rootMove.displayScore = score;
                        rootMove.selDepth = thread.selDepth;
                        rootMove.lowerBound = false;
                        rootMove.upperBound = false;

                        if (score <= alpha) {
                            rootMove.displayScore = alpha;
                            rootMove.upperBound = true;
                        } else if (score >= beta) {
                            rootMove.displayScore = beta;
                            rootMove.lowerBound = true;
                        } else {
                            if (rootMove.averageScore == Score::NONE) {
                                rootMove.averageScore = score;
                            } else {
                                rootMove.averageScore = (rootMove.averageScore + score) / 2;
                            }

                            if (rootMove.averageSquaredScore == Score::NONE) {
                                rootMove.averageSquaredScore = score * std::abs(score);
                            } else {
                                rootMove.averageSquaredScore = (rootMove.averageSquaredScore + score * std::abs(score)) / 2;
                            }
                        }

                        rootMove.pv.clear();
                        rootMove.pv.add(move);
                        for (Move pvMove : next.pv) { rootMove.pv.add(pvMove); }
                    } else {
                        rootMove.score = Score::NONE;
                    }
                }

                if (score > bestScore) { bestScore = score; }

                if (score > alpha) {
                    alpha = score;
                    bestMove = move;
                    bound = TTBound::EXACT;
                    alphaRaises++;

                    if constexpr (PV_NODE) {
                        curr.pv.clear();
                        curr.pv.add(move);
                        for (Move pvMove : next.pv) { curr.pv.add(pvMove); }
                    }
                }

                if (score >= beta) {
                    bound = TTBound::LOWER;

                    if (quiet) { curr.killerMove = move; }

                    break;
                }

                if (move != bestMove) {
                    if (quiet) {
                        moves.failLowQuiets.add(move);
                    } else {
                        moves.failLowNoisies.add(move);
                    }
                }
            }

            if (movesTried == 0) {
                if (excluded) { return alpha; }

                return (inCheck) ? Score::matedIn(static_cast<Int32>(ply)) : 0;
            }

            if (bestMove != Move::NULL_MOVE) {
                const Int32 historyFdepth = fdepth + (!inCheck && curr.staticEval <= bestScore) * HISTORY_FDEPTH_STATIC_EVAL_SCALE;

                if (position.quiet(bestMove)) {
                    const Int32 quietBonus = History::bonus(historyFdepth, QUIET_BONUS_DEPTH_SCALE, QUIET_BONUS_OFFSET, QUIET_BONUS_MAX);
                    history.updateQuietHists(position, histStack, bestMove, ply, quietBonus);

                    const Int32 quietPenalty =
                        -History::bonus(historyFdepth, QUIET_PENALTY_DEPTH_SCALE, QUIET_PENALTY_OFFSET, QUIET_PENALTY_MAX);
                    for (const Move quietMove : moves.failLowQuiets) {
                        history.updateQuietHists(position, histStack, quietMove, ply, quietPenalty);
                    }

                    const Int32 noisyPenalty = -History::bonus(historyFdepth, QUIET_MOVE_NOISY_PENALTY_DEPTH_SCALE,
                        QUIET_MOVE_NOISY_PENALTY_OFFSET, QUIET_MOVE_NOISY_PENALTY_MAX);
                    for (const Move noisyMove : moves.failLowNoisies) { history.updateNoisyHists(position, noisyMove, noisyPenalty); }
                } else {
                    const Int32 noisyBonus = History::bonus(historyFdepth, NOISY_BONUS_DEPTH_SCALE, NOISY_BONUS_OFFSET, NOISY_BONUS_MAX);
                    history.updateNoisyHists(position, bestMove, noisyBonus);

                    const Int32 noisyPenalty = -History::bonus(historyFdepth, NOISY_MOVE_NOISY_PENALTY_DEPTH_SCALE,
                        NOISY_MOVE_NOISY_PENALTY_OFFSET, NOISY_MOVE_NOISY_PENALTY_MAX);
                    for (const Move noisyMove : moves.failLowNoisies) { history.updateNoisyHists(position, noisyMove, noisyPenalty); }
                }
            } else if (!ROOT_NODE && prev.move != Move::NULL_MOVE) {
                if (prev.quiet) {
                    const Int32 bonus = History::bonus(fdepth, PCM_QUIET_BONUS_DEPTH_SCALE, PCM_QUIET_BONUS_OFFSET, PCM_QUIET_BONUS_MAX);

                    const Int32 weight = [&] {
                        Int32 weight = PCM_WEIGHT_BASE;
                        weight += std::min(PCM_WEIGHT_DEPTH_SCALE * fdepth / FDEPTH_SCALE, PCM_WEIGHT_DEPTH_MAX);
                        weight += PCM_WEIGHT_PREV_MOVES_TRIED_SCALE * (prev.movesTried >= PCM_WEIGHT_PREV_MOVES_TRIED_MIN);
                        weight += PCM_WEIGHT_PREV_TT_MOVE_SCALE * (prev.move == prev.ttMove);
                        weight += PCM_WEIGHT_STATIC_EVAL_SCALE * (!inCheck && bestScore < curr.staticEval - PCM_WEIGHT_MARGIN);
                        weight += PCM_WEIGHT_PREV_STATIC_EVAL_SCALE *
                                  (prev.staticEval != Score::NONE && bestScore < -prev.staticEval - PCM_WEIGHT_PREV_MARGIN);
                        weight = std::max(weight, 0);
                        return weight;
                    }();

                    history.updateMainPawnHists(prevHist, bonus * weight / 1024);
                } else {
                    history.updateNoisyHists(prevHist, PCM_NOISY_BONUS);
                }
            }

            if (bestScore >= beta && !Score::decisive(bestScore) && !Score::decisive(beta)) {
                bestScore = (bestScore * fdepth + beta * FDEPTH_SCALE) / (fdepth + FDEPTH_SCALE);
            }

            bestScore = std::clamp(bestScore, tbMinScore, tbMaxScore);

            if (!excluded) {
                if (!inCheck && (bestMove == Move::NULL_MOVE || position.quiet(bestMove)) &&
                    (bound == TTBound::EXACT || (bound == TTBound::LOWER && bestScore > curr.staticEval) ||
                        (bound == TTBound::UPPER && bestScore < curr.staticEval))) {
                    sharedHistory->updateCorrHist(position, histStack, ply, fdepth, bestScore, curr.staticEval);
                }

                if (!ROOT_NODE || thread.pvIdx == 0) {
                    tt_.store(position.hash(), static_cast<Int32>(ply), bestScore, rawStaticEval, bestMove, fdepth, ttPV, bound);
                }
            }

            return bestScore;
        }

        template<bool PV_NODE>
        Int32 qsearch(Thread& thread, Int32 alpha, Int32 beta, USize ply, USize moveStackIdx) {
            Position& position = thread.position;
            std::span<const HistoryStackEntry> histStack = thread.histStack;
            History& history = thread.history;
            SharedHistory* sharedHistory = thread.sharedHistory;
            SearchStackEntry& curr = thread.stack[ply];
            MoveStackEntry& moves = thread.moveStack[moveStackIdx];

            curr.pv.clear();

            if (thread.main() && (!thread.limits.ponder || gotPonderHit()) && timeManager_.stopHard(thread.limits, thread.loadNodes())) {
                setStop(true);
                return 0;
            }

            if (shouldStop()) { return 0; }

            if constexpr (PV_NODE) { thread.selDepth = std::max(thread.selDepth, static_cast<Int32>(ply + 1)); }

            const bool inCheck = position.inCheck();

            const Int32 drawScore = Score::drawScore(thread.loadNodes());

            if (position.halfmoves() >= 3 && alpha < drawScore && position.upcomingRepetition(ply)) {
                alpha = drawScore;
                if (alpha >= beta) { return alpha; }
            }

            if (positionDraw(thread, ply)) { return drawScore; }

            if (ply >= MAX_PLY) {
                return (inCheck) ? 0 :
                                   Eval::adjusted(position, thread.nnue, thread.optimism, contempt_,
                                       sharedHistory->correction(position, histStack, ply));
            }

            SearchStackEntry& next = thread.stack[ply + 1];

            TTEntry ttEntry = TTEntry();
            const bool ttHit = tt_.probe(ttEntry, position.hash(), static_cast<Int32>(ply), static_cast<Int32>(position.halfmoves()));
            const bool ttPV = PV_NODE || (ttHit && ttEntry.pv);
            const Move ttMove = ttEntry.move;

            if constexpr (!PV_NODE) {
                if (ttHit && ((ttEntry.bound == TTBound::EXACT) || (ttEntry.bound == TTBound::LOWER && ttEntry.score >= beta) ||
                                 (ttEntry.bound == TTBound::UPPER && ttEntry.score <= alpha))) {
                    return ttEntry.score;
                }
            }

            Int32 rawStaticEval = Score::NONE;

            if (inCheck) {
                curr.staticEval = Score::NONE;
                curr.eval = Score::NONE;
            } else {
                rawStaticEval =
                    (ttHit && ttEntry.staticEval != Score::NONE) ? ttEntry.staticEval : Eval::raw(position, thread.nnue, contempt_);
                curr.staticEval =
                    Eval::adjust(rawStaticEval, position, thread.optimism, sharedHistory->correction(position, histStack, ply));
                curr.eval = curr.staticEval;
                if (ttHit && ((ttEntry.bound == TTBound::EXACT) || (ttEntry.bound == TTBound::LOWER && ttEntry.score >= curr.staticEval) ||
                                 (ttEntry.bound == TTBound::UPPER && ttEntry.score <= curr.staticEval))) {
                    curr.eval = ttEntry.score;
                }

                if (!ttHit) { tt_.store(position.hash(), 0, Score::NONE, rawStaticEval, Move::NULL_MOVE, 0, ttPV, TTBound::NONE); }

                if (curr.eval >= beta) {
                    return (!Score::decisive(curr.eval) && !Score::decisive(beta)) ?
                               Utils::interpolate<1024>(curr.eval, beta, STAND_PAT_FAIL_FIRM_FACTOR) :
                               curr.eval;
                }

                if (curr.eval > alpha) { alpha = curr.eval; }
            }

            const Int32 futility = (inCheck) ? Score::MIN : curr.eval + QSEARCH_FP_MARGIN;

            moves.failLowNoisies.clear();

            Move bestMove = Move::NULL_MOVE;
            Int32 bestScore = (inCheck) ? Score::MIN : curr.eval;
            TTBound bound = TTBound::UPPER;

            Int32 movesTried = 0;

            const bool forceEvasions = !PV_NODE && ttMove != Move::NULL_MOVE && ttEntry.bound != TTBound::UPPER && position.quiet(ttMove);
            MoveOrder moveOrder = MoveOrder::qsearch(moves.list, position, history, histStack, ttMove, ply, forceEvasions);
            Move move;
            while ((move = moveOrder.next()) != Move::NULL_MOVE) {
                const bool capture = position.capture(move);

                if (!Score::loss(bestScore)) {
                    if (movesTried >= QSEARCH_MAX_MOVES && !position.directCheck(move)) { break; }

                    if (!inCheck && futility <= alpha && !position.see(move, 1)) {
                        bestScore = std::max(bestScore, futility);
                        continue;
                    }

                    if (!position.see(move, QSEARCH_SEE_THRESHOLD)) { continue; }
                }

                tt_.prefetch(position.hashAfter(move));

                makeMove(thread, move, ply);
                movesTried++;

                const Int32 score = -qsearch<PV_NODE>(thread, -beta, -alpha, ply + 1, moveStackIdx + 1);

                unmakeMove(thread, ply);

                if (shouldStop()) { return 0; }

                if (!Score::loss(score)) { moveOrder.skipQuiets(); }

                if (score > bestScore) { bestScore = score; }

                if (score > alpha) {
                    alpha = score;
                    bestMove = move;
                    bound = TTBound::EXACT;

                    if constexpr (PV_NODE) {
                        curr.pv.clear();
                        curr.pv.add(move);
                        for (Move pvMove : next.pv) { curr.pv.add(pvMove); }
                    }
                }

                if (score >= beta) {
                    bound = TTBound::LOWER;
                    break;
                }

                if (move != bestMove && capture) { moves.failLowNoisies.add(move); }
            }

            if (inCheck && movesTried == 0) { return Score::matedIn(static_cast<Int32>(ply)); }

            if (bestMove != Move::NULL_MOVE) {
                if (bestScore >= beta && position.capture(bestMove)) {
                    history.updateNoisyHists(position, bestMove, QSEARCH_CAPTURE_BONUS);
                }

                for (const Move captureMove : moves.failLowNoisies) {
                    history.updateNoisyHists(position, captureMove, -QSEARCH_CAPTURE_PENALTY);
                }
            }

            if (bestScore >= beta && !Score::decisive(bestScore) && !Score::decisive(beta)) {
                bestScore = Utils::interpolate<1024>(bestScore, beta, QSEARCH_FAIL_FIRM_FACTOR);
            }

            tt_.store(position.hash(), static_cast<Int32>(ply), bestScore, rawStaticEval, bestMove, 0, ttPV, bound);

            return bestScore;
        }

        const Thread& selectThread() const {
            if (threads_.size() == 1) { return *threads_[0]; }

            Int32 lowestRootScore = Score::MAX;
            for (const auto& thread : threads_) {
                const Int32 score = thread->bestMove().score;
                if (score != Score::NONE && score < lowestRootScore) { lowestRootScore = score; }
            }

            const auto threadWeight = [&](const Thread& thread) {
                return (thread.bestMove().score - lowestRootScore + THREAD_WEIGHT_SCORE_OFFSET) * thread.depth;
            };

            std::unordered_map<UInt16, Int32> moveVotes = {};

            const auto bestMoveVotes = [&](const Thread& thread) -> Int32& { return moveVotes[thread.bestMove().move.internal()]; };

            for (const auto& thread : threads_) {
                if (thread->bestMove().score != Score::NONE) { bestMoveVotes(*thread) += threadWeight(*thread); }
            }

            const auto* bestThread = threads_[0].get();
            Int32 bestScore = bestThread->bestMove().score;
            Int32 bestVotes = bestMoveVotes(*bestThread);

            const auto updateBestThread = [&](const Thread* thread) {
                bestThread = thread;
                bestScore = thread->bestMove().score;
                bestVotes = bestMoveVotes(*thread);
            };

            for (USize i = 1; i < threads_.size(); i++) {
                const auto* thread = threads_[i].get();
                const Int32 score = thread->bestMove().score;

                if (score == Score::NONE) { continue; }

                if (bestScore == Score::NONE) {
                    updateBestThread(thread);
                    continue;
                }

                if (Score::win(bestScore)) {
                    if (score > bestScore) { updateBestThread(thread); }
                    continue;
                }

                if (Score::loss(bestScore)) {
                    if (Score::loss(score) && score < bestScore) { updateBestThread(thread); }
                    continue;
                }

                if (Score::decisive(score)) {
                    updateBestThread(thread);
                    continue;
                }

                const Int32 votes = bestMoveVotes(*thread);
                if (votes > bestVotes) {
                    updateBestThread(thread);
                    continue;
                }

                if (votes == bestVotes && (threadWeight(*thread) * (thread->bestMove().pv.size() > 2) >
                                              threadWeight(*bestThread) * (bestThread->bestMove().pv.size() > 2))) {
                    updateBestThread(thread);
                    continue;
                }
            }

            return *bestThread;
        }

        bool positionDraw(Thread& thread, USize ply) const {
            bool noMoves = false;
            if (thread.position.halfmoves() >= 100) {
                MoveList moves;
                MoveGen::legal(thread.position, moves);
                noMoves = moves.empty();
            }
            return thread.position.draw(ply, noMoves);
        }

        void makeMove(Thread& thread, Move move, USize ply) {
            assert(move != Move::NULL_MOVE);

            SearchStackEntry& curr = thread.stack[ply];
            curr.move = move;
            curr.quiet = thread.position.quiet(move);

            HistoryStackEntry& currHist = thread.histStack[ply];
            currHist.move = move;
            currHist.movedPiece = thread.position.movedPiece(move);
            currHist.capturedPiece = thread.position.capturedPiece(move);
            currHist.threats = thread.position.threats();
            currHist.pawnHash = thread.position.pawnHash();
            currHist.contHistSubtable = &thread.history.contHistSubtable(thread.position, move);
            currHist.contCorrHistSubtable = &thread.history.contCorrHistSubtable(thread.position, move);

            BoardObserver observer = thread.nnue.makeMove();
            thread.position.makeMove(move, observer);
            thread.incNodes();
        }

        void unmakeMove(Thread& thread, USize ply) {
            thread.position.unmakeMove();
            thread.nnue.unmakeMove();

            SearchStackEntry& curr = thread.stack[ply];
            curr.move = Move::NULL_MOVE;
            curr.quiet = false;

            HistoryStackEntry& currHist = thread.histStack[ply];
            currHist.move = Move::NULL_MOVE;
            currHist.movedPiece = Piece::NONE;
            currHist.capturedPiece = Piece::NONE;
            currHist.threats = Bitboard();
            currHist.pawnHash = 0;
            currHist.contHistSubtable = nullptr;
            currHist.contCorrHistSubtable = nullptr;
        }

        void makeNullMove(Thread& thread, USize ply) {
            SearchStackEntry& curr = thread.stack[ply];
            curr.move = Move::NULL_MOVE;
            curr.quiet = false;

            HistoryStackEntry& currHist = thread.histStack[ply];
            currHist.move = Move::NULL_MOVE;
            currHist.movedPiece = Piece::NONE;
            currHist.capturedPiece = Piece::NONE;
            currHist.threats = thread.position.threats();
            currHist.pawnHash = thread.position.pawnHash();
            currHist.contHistSubtable = nullptr;
            currHist.contCorrHistSubtable = &thread.history.contCorrHistSubtable(thread.position, Move::NULL_MOVE);

            thread.position.makeNullMove();
        }

        void unmakeNullMove(Thread& thread, USize ply) {
            thread.position.unmakeMove();

            SearchStackEntry& curr = thread.stack[ply];
            curr.move = Move::NULL_MOVE;
            curr.quiet = false;

            HistoryStackEntry& currHist = thread.histStack[ply];
            currHist.move = Move::NULL_MOVE;
            currHist.movedPiece = Piece::NONE;
            currHist.capturedPiece = Piece::NONE;
            currHist.threats = Bitboard();
            currHist.pawnHash = 0;
            currHist.contHistSubtable = nullptr;
            currHist.contCorrHistSubtable = nullptr;
        }

        void printSearchInfo(const Thread& thread, USize pvIdx, Int32 depth) const {
            const RootMove& rootMove = thread.rootMoves[pvIdx];

            SearchInfo info;
            info.depth = depth;
            info.selDepth = rootMove.selDepth;
            info.time = timeManager_.elapsed();

            info.nodes = 0;
            info.tbHits = 0;
            for (auto& searchThread : threads_) {
                info.nodes += searchThread->loadNodes();
                info.tbHits += searchThread->loadTBHits();
            }
            info.hashfull = tt_.hashfull();

            info.score = rootMove.displayScore;
            info.lowerBound = rootMove.lowerBound;
            info.upperBound = rootMove.upperBound;

            if (info.score == Score::NONE) {
                info.score = rootMove.prevScore;
                info.lowerBound = false;
                info.upperBound = false;
            }

            if (info.score > rootMove.tbRangeMax || info.score < rootMove.tbRangeMin) {
                info.score = std::clamp(info.score, rootMove.tbRangeMin, rootMove.tbRangeMax);
                info.upperBound = false;
                info.lowerBound = false;
            }

            info.pvIdx = pvIdx;
            info.pv = thread.rootMoves[pvIdx].pv;

            uciSearchInfo_(info);
        }

        void printNoMoveSearchInfo(const Thread& thread) const {
            SearchInfo info;
            info.depth = 0;
            info.selDepth = 0;
            info.time = MS(0);
            info.nodes = 0;
            info.tbHits = 0;
            info.hashfull = 0;

            info.score = 0;
            if (thread.position.inCheck()) { info.score = Score::MATED; }

            info.lowerBound = false;
            info.upperBound = false;

            info.pvIdx = 0;
            info.pv = {};

            uciSearchInfo_(info);
        }

        bool shouldStop() const { return stop_.load(std::memory_order_relaxed); }

        void setStop(bool value) { stop_.store(value, std::memory_order_relaxed); }

        bool gotPonderHit() const { return ponderHit_.load(std::memory_order_relaxed); }

        void setPonderHit(bool value) { ponderHit_.store(value, std::memory_order_relaxed); }
    };
}
