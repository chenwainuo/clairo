#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cppanatron/fast_game.hpp"

namespace cppanatron {

/**
 * The deeper whole-turn search (FastTurnSearch plus four things).
 *
 * 1. The searching seat's turn is planned by the same beam over its action sequences; when it is
 *    within `win_reach` points of winning, every line of the turn is first tried for a sure win.
 * 2. The opponent's reply. For the best `reply_plans` first moves, the positions their best line
 *    ends in are valued again: the opponent's roll is expanded exactly and, for each roll, the
 *    opponent's own turn is planned by a small beam; the opponent takes its best line. A first
 *    move's value is then what is left after that answer.
 * 3. Play-outs in halving rounds. The best `finalists` first moves get `samples` play-outs each;
 *    the better half gets twice as many more, `rounds` times. Every survivor sees the same dice,
 *    draws and deals; one that is clearly behind the leader is dropped early. A play-out runs for
 *    `turns` turns and is then valued by the critic, or runs to the end of the game (at most
 *    `end_turns` turns) once a seat is within `end_reach` points of winning.
 * 4. Hidden cards. The opponent's hidden development cards are dealt from the cards the
 *    searching seat has not seen, weighted by the network's guess of them when one is given;
 *    the play-outs cycle over `worlds` different deals.
 *
 * Pull-based, like FastTurnSearch: start, then next / encode / feed until next returns no work.
 */
struct FastDeepConfig {
    // the searching seat's turn
    int depth{8};
    int beam{32};
    int topk{8};
    double pmin{0.02};
    // A chance event inside the turn with at most this many outcomes (a theft, a card drawn; never a dice roll)
    // does not end the plan: the rest of the turn is planned after each outcome. 0: the plan stops at any chance event.
    int chance_plan{5};
    // within this many points of winning, every line of the turn is tried for a win (no network):
    // up to `win_depth` moves deep and `win_nodes` positions; chance within the turn is not relied on
    int win_reach{3};
    int win_depth{10};
    int win_nodes{20000};
    // opponent lethal-win detection in reply trees (0 = off; >0 checks DFS forced win when opp within this many VPs)
    int opp_win_reach{0};
    int opp_win_depth{8};
    int opp_win_nodes{6000};
    // the opponent's reply (reply_plans 0 turns it off)
    int reply_plans{8};
    int reply_depth{4};
    int reply_beam{8};
    int reply_topk{4};
    double reply_pmin{0.002}; // looser cutoff for opponent replies so diverse counter-styles are not pruned (<0 = pmin)
    int reply_chance{1};     // forced chance events expanded exactly after the opponent's turn
    int reply_leaf_k{1};     // >1: refine up to K close distinct end-of-turn continuations per root move through 2-ply reply
    double reply_leaf_gap{0.05};
    // 2nd-turn / 3-ply minimax refinement (ply2_plans 0 turns it off)
    int ply2_plans{0};       // top post-reply first moves refined through our 2nd-turn beam
    bool ply2_keep_all{false}; // true: keep remaining post-reply finalists behind 3-ply top moves for rollouts
    int end_ply2_plans{0};   // >0: boost ply2_plans to at least this in endgame (when lead within end_ply2_reach of target)
    int end_ply2_reach{4};
    int ply2_depth{4};
    int ply2_beam{6};
    int ply2_topk{4};
    double ply2_pmin{0.03};
    double ply2_gap{0.08};   // skip 3-ply if #1 leads #2 by more than this; only refine moves within this of #1
    double ply2_min_w{0.004}; // minimum combined branch weight to spawn a 2nd-turn tree (below: static critic)
    int ply2_chance{1};      // forced chance events expanded exactly after our 2nd-turn leaves
    // Sound multi-reply 3-ply minimax: evaluate up to `ply2_opp_k` top opponent reply moves on high-weight rolls
    // (weight >= ply2_opp_min_w, within ply2_opp_gap of opp's #1 reply) through our 2nd-turn beam and take min!
    int ply2_opp_k{1};
    double ply2_opp_gap{0.05};
    double ply2_opp_min_w{0.08};
    double ply2_opp_temp{0.0}; // >0: Boltzmann soft-min temperature over ply2_opp_k opponent replies (0 = hard min)
    // Selective 4-ply expectiminimax (opponent's 2nd reply after our 2nd turn; ply3_plans 0 turns it off)
    int ply3_plans{0};
    int ply3_depth{2};
    int ply3_beam{3};
    int ply3_topk{3};
    double ply3_pmin{0.02};
    double ply3_gap{0.05};
    double ply3_min_w{0.012};
    int ply3_chance{1};
    // play-outs (rounds 0 turns them off)
    int finalists{8};
    int samples{8};
    // Adaptive sample scaling: when #1 - #2 <= close_gap after reply/ply2, use close_samples instead of samples.
    double close_gap{0.0};
    int close_samples{0};
    int rounds{3};
    int turns{4};
    int end_reach{3};
    int end_turns{40};
    double blend{0.5};
    double gap{0.15};
    double stop_z{2.0};
    // The margin rule: the play-outs overrule the move chosen before them (the best by the reply search) only
    // when the leader beats it on the same luck by more than this many standard errors; 0 = the leader always.
    // (Choosing the best of several noisy averages favours whichever was luckiest.)
    double margin_z{0.0};
    bool greedy{false};
    // Opponent-robust rollout temperatures (<=0: follow `greedy`; >0: sample softmax(logp / temp) with CRN):
    double opp_temp{0.0};
    double own_temp{0.0};
    // Pig's play-out method, part by part (each off by default):
    // streams: a play-out future has its own random numbers for dice, for cards drawn and for thefts, so the
    //          n-th roll is the same after every first move however the lines differ.
    bool streams{false};
    // control: the luck correction. At every chance event the win estimate of each outcome is taken; what the
    //          outcome that happened is worth over the average of them all is added up along the play-out and
    //          taken off its result.
    bool control{false};
    // control_turns > 0: only apply luck correction during the first `control_turns` turns of each play-out
    //          (0 = unlimited, i.e. the entire play-out).
    int control_turns{0};
    // end_control: whether to apply luck correction during endgame play-outs (`end_turns`).
    bool end_control{true};
    // stratify_roll: Latin-Hypercube stratify the first dice roll of each play-out round across the `n` samples
    //          so dice frequencies match BalancedDice exactly (unbiased, zero first-roll count variance).
    bool stratify_roll{false};
    // end_own: the searching seat's turn ends where its plan ends (forced phases are still completed).
    bool end_own{false};
    // anchor_se > 0: the choice is made on play-out results alone, each first move against the one chosen
    //          before the play-outs on the same futures: the one whose mean gain less max(anchor_margin, anchor_se * SE)
    //          is largest, if that is above zero; otherwise the earlier choice stands.
    double anchor_se{0.0};
    double anchor_margin{0.0};
    // q_bonus: weight on (q[k] - q[incumbent]) added to rollout gain in anchor_se/anchor_margin playoff gating.
    double q_bonus{0.0};
    // prior_se > 0: Gaussian Bayes precision-weighted fusion of minimax prior (std prior_se) and paired rollout diff ± SE.
    double prior_se{0.0};
    // rollout_win_reach > 0: fast deterministic forced-win check inside rollouts when mover within this many VPs of target.
    int rollout_win_reach{0};
    // rollout_from_reply: start each rollout after Turn 1's exact searched opponent reply (from reply_trees/ply2)
    // using the shared dice stream and exact 2-ply/3-ply control-variate luck subtraction for Turn 1.
    bool rollout_from_reply{false};
    // rollout_val_ratio > 0: on ambiguous rollout decisions where p(#2)/p(#1) >= rollout_val_ratio (and neither
    // top-2 move opens a pending chance event), evaluate both top-2 moves with the critic (1-ply value-guided rollout).
    double rollout_val_ratio{0.0};
    // hidden cards
    int worlds{4};
    // guess_alpha in [0, 1]: blend factor between uniform expectation (0) and the network's AUX_CARDS guess (1).
    double guess_alpha{1.0};
    // guess_mask: 5-bit bitmask of dev card kinds (0=knight,1=yop,2=monopoly,3=rb,4=vp) that use the guess;
    //          unmasked kinds fall back to uniform expectation (31 = all five, 17 = knight + vp only).
    int guess_mask{31};
    // bayes_belief: >0 applies opponent-agnostic Bayesian survival weighting to opponent hidden dev cards
    //          based on unplayed age since last purchase and whether opponent is currently robbed.
    double bayes_belief{0.0};
    int observation{2};
    // Threads for the play-outs' game steps and for encoding positions (the choices are the same for any number).
    int threads{1};
    // net_anchor: the move the margin rules defend (margin_z, anchor_se) is the network's own top move among the
    //          finalists, not the best by the values before the play-outs (HexN's rule: the play-outs overrule the
    //          network only when clearly ahead).
    bool net_anchor{false};
};

class FastDeepSearch {
public:
    FastDeepSearch(FastDeepConfig config, std::uint64_t seed);

    /** Start searches from these positions (each for the seat to move). `guess` is empty, or
     *  holds for each root the expected number of the opponent's hidden cards of each kind. */
    void start(const std::vector<FastGame>& roots, const std::vector<std::array<double, 5>>& guess);
    std::pair<int, int> next();
    void encode(float* tiles, float* nodes, float* edges, float* players, float* global, std::uint8_t* mask,
                float* v_tiles, float* v_nodes, float* v_edges, float* v_players, float* v_global,
                float* v_oracle) const;
    void feed(const float* logp, const float* win);

    [[nodiscard]] int observation() const { return cfg_.observation; }
    [[nodiscard]] const std::vector<int>& choices() const { return choices_; }
    [[nodiscard]] const std::vector<double>& root_values() const { return root_values_; }
    /** For root i: the first moves compared on equal terms, as (flat index, value); empty when the
     *  choice needed no comparison (one move, or a sure win). */
    [[nodiscard]] std::vector<std::pair<int, double>> root_moves(int i) const;
    /** One first move of a play-off, for training the win estimate on same-luck comparisons. */
    struct PlayoffEntry {
        int flat{};
        int samples{};                 // play-outs it shares with the chosen move (same dice, draws and deals)
        double mean{};                 // its mean result over those
        double lead_mean{};            // the chosen move's mean result over the same ones
        double se{};                   // the standard error of the difference
        double fixed{};                // the part of its static value that needs no network (finished games)
        std::vector<FastGame> games;   // what its static value asks the network: each for its player to move
        std::vector<double> weights;
        std::vector<int> flips;        // 1: that player is not the searching seat (the value counts as 1 - v)
    };
    /** For root i: the chosen move first, then up to `most - 1` rivals with the most shared play-outs;
     *  empty when the choice was made without play-outs. */
    [[nodiscard]] std::vector<PlayoffEntry> playoff(int i, int most) const;
    /** One first move of a finished search, for training on what the search found (expert iteration). */
    struct PlanEntry {
        int flat{};
        double value{};                // its value as the search compared it (through the opponent's reply)
        double before{};               // the value of the same line before the reply was looked at
        double covered{};              // the share of the line that ends in the positions below (the rest ends the game)
        std::vector<FastGame> ends;    // where the line's plan stops (the end of the turn, or a chance event in it)
        std::vector<double> weights;
    };
    /** For root i: the chosen move first, then the other moves compared with it, best first, `most` in all;
     *  empty when the choice needed no comparison. */
    [[nodiscard]] std::vector<PlanEntry> plans(int i, int most) const;
    /** What the search asks the win estimate about `position` when a plan stops there, for `seat`: the positions
     *  (each for its player to move), their weights, and whether each counts as 1 - v (PlayoffEntry's fields). */
    [[nodiscard]] PlayoffEntry terms_of(const FastGame& position, int seat) const;
    [[nodiscard]] std::int64_t policy_evaluations() const { return policy_evals_; }
    [[nodiscard]] std::int64_t value_evaluations() const { return value_evals_; }
    /** The pending value requests as (position, seat): for an outside judge (deploy/pig_value.cpp). */
    [[nodiscard]] std::vector<std::pair<const FastGame*, int>> value_positions() const { return value_req_; }
    [[nodiscard]] std::int64_t positions() const { return positions_; }
    [[nodiscard]] std::int64_t reply_trees() const { return reply_trees_; }
    [[nodiscard]] std::int64_t ply2_trees() const { return ply2_trees_; }
    [[nodiscard]] std::int64_t ply3_trees() const { return ply3_trees_; }
    [[nodiscard]] std::int64_t playouts() const { return playouts_; }
    [[nodiscard]] std::int64_t wins_found() const { return wins_found_; }
    [[nodiscard]] std::int64_t opp_wins_found() const { return opp_wins_found_; }

private:
    struct Child {
        int flat{};
        float lp{};
        int kind{};          // 0 terminal, 1 node, 2 chance
        int chance_phase{-1};
        double terminal{};
        int node{-1};
        std::vector<std::pair<double, int>> outcomes;  // (probability, node)
    };
    struct Node {
        FastGame game;
        double logp{};
        std::vector<Child> kids;
        bool has_value{};
        double value{};      // for the tree's mover
    };
    struct Tree {
        int seat{};          // the seat the search is for
        int mover{};         // the seat planning in this tree; its values are the mover's
        int depth{}, beam{}, topk{};
        double pmin{};
        // a reply tree: the leaf record it refines, and its weight there
        int refine{-1};
        int ply2_alt{-1};    // >= 0: ply2 tree contributes to this opponent-reply alternative (minimax over alts)
        int reply_world{-1}; // deduplicated world index for rollout_from_reply
        int reply_roll{-1};  // dice outcome 0..10 for rollout_from_reply
        double reply_roll_prob{};
        double weight{};
        std::vector<int> frontier, leaves, fresh;
        std::vector<Node> nodes;
        std::unordered_map<std::uint64_t, int> seen;
        // root trees only
        bool decided{};
        bool has_guess{};
        std::array<double, 5> guess{};
        std::uint64_t world_seed{};
        std::vector<double> q;                         // each first move's value
        std::vector<double> q_reply;                   // post-reply 2-ply values saved before ply2
        std::vector<char> in_ply2;                     // 1 if move k was refined in ply2
        std::vector<int> alive;                        // first moves still in the play-off
        std::vector<int> checked;                      // first moves compared on equal terms (for training targets)
        std::vector<std::vector<double>> results;      // each first move's play-out results
        std::unordered_map<int, int> refined;          // leaf -> record
        int round{};
        int incumbent{-1};                             // the move chosen before the play-outs
        int dealt{};                                   // play-out samples dealt so far
    };
    struct ReplyEntry {
        int world_idx{};
        int roll_outcome{};
        double prob{};
        double val_us{};
        std::optional<FastGame> post_opp;
        bool terminal{};
        double term_val{};
        bool valid{};
    };
    struct Refine {   // a root tree's leaf valued again through the opponent's reply (and optional 2nd turn)
        int tree{}, node{};
        double value{};
        double base_value{};   // non-reply portion saved before reply_trees are added
        std::vector<int> wi_to_uniq;
        std::vector<ReplyEntry> roll_replies;
    };
    struct Ply2Alt {  // one opponent reply alternative evaluated through our 2nd-turn beam (and optional 4-ply opp reply)
        int group{};
        double value{};
        double base_value{};   // non-p2 portion saved before ply2 trees are added (for ply3 re-accumulation)
        std::optional<FastGame> post_opp;
    };
    struct Ply2Group { // one reply tree (roll, world): opponent minimizes our post-ply2 value across alts
        int refine{};
        double weight{};
        int reply_world{-1};
        int reply_roll{-1};
        std::vector<int> alts;
    };
    struct Term {     // one weighted position a value is made of
        int tree{}, node{};
        double weight{};
        int view{};
        bool flip{};
        int refine{-1};   // >= 0: add to that record (for the root's seat) instead of the node
        int ply2_alt{-1}; // >= 0: add to that Ply2Alt instead of refine/node
    };
    struct Rollout {
        int tree{}, first{};
        FastGame game;
        catan::Rng random{0};
        int stop_turn{};
        bool done{};
        double value{};
        int request{-1};
        bool wants_value{};
        // Pig's method & V2/V3 upgrades
        catan::Rng dice{0}, cards{0}, theft{0}, opp_rng{0};
        int own_turn{-1};
        int start_turn{};
        bool is_endgame{};
        int sample_slot{-1};
        int sample_count{0};
        bool first_roll_done{};
        int last_win_check_turn{-1};
        double correction{};
        std::int64_t moved{};                  // positions stepped since last counted (kept here so play-outs can advance on separate threads)
        bool wants_control{};
        bool wants_move_val{};
        int mv_mover{};
        std::array<int, 2> mv_ids{};
        std::array<double, 2> mv_fixed{-1.0, -1.0};
        std::vector<FastGame> mv_games{};
        int outcome{};
        std::vector<FastGame> ctl_games{};       // each outcome's position where it next needs a decision
        std::vector<double> ctl_weight{}, ctl_fixed{};   // fixed: the result when the game ended there, else -1
        std::vector<int> ctl_slot{};             // the chance slot of each
    };
    enum class Phase { idle, plan, leaves, reply_plan, reply_leaves, ply2_plan, ply2_leaves, ply3_plan, ply3_leaves, rollouts, finished };

    void deal(FastGame& world, int seat, const Tree& root, int which) const;
    void static_terms(const FastGame& start, int seat, double weight, PlayoffEntry& entry) const;
    [[nodiscard]] static int winning_move_pure(const FastGame& root, int seat, int max_depth, int max_nodes,
                                               std::int64_t& pos_count);
    [[nodiscard]] int winning_move(const FastGame& root, int seat, int max_depth, int max_nodes);
    [[nodiscard]] double child_value(const Tree& t, const Child& c) const;
    [[nodiscard]] const Child* best_child(const Tree& t, const Node& n) const;
    [[nodiscard]] bool node_is_refined(const Tree& t, int node, int guard = 16) const;
    [[nodiscard]] bool child_is_refined(const Tree& t, const Child& c, int guard = 16) const;
    [[nodiscard]] const Child* best_refined_child(const Tree& t, const Node& n) const;
    double node_value(Tree& t, int node);
    void expand_plan(Tree& t, int node, const float* lp);
    void gather_leaves(int first, int last, int chance_left);
    void apply_terms(const float* win);
    void after_leaves();
    void collect(int ti, const Child& c, double w, std::vector<std::pair<int, double>>& out) const;
    void collect_node(int ti, int node, double w, std::vector<std::pair<int, double>>& out) const;
    void collect_multi(int ti, const Child& c, int max_extra, double gap,
                       std::vector<std::pair<int, double>>& out) const;
    void collect_refined(int ti, const Child& c, double w, std::vector<std::pair<int, double>>& out) const;
    void collect_refined_node(int ti, int node, double w, std::vector<std::pair<int, double>>& out) const;
    void collect_reply_best(int ti, int node, double w, std::vector<std::pair<int, double>>& out, double& term_for_seat) const;
    void collect_reply_child(int ti, const Child& c, double w, std::vector<std::pair<int, double>>& out, double& term_for_seat) const;
    [[nodiscard]] double line_value(const Tree& t, const Child& c) const;
    [[nodiscard]] double line_node(const Tree& t, int node) const;
    void start_replies();
    void finish_replies();
    void start_ply2();
    void finish_ply2();
    void start_ply3();
    void finish_ply3();
    void decide(int ti, int kid, double value);
    void open_playoff();
    void start_round();
    void end_round();
    void advance_rollout(Rollout& r);
    static std::uint64_t key(const FastGame& g);

    FastDeepConfig cfg_;
    catan::Rng random_;
    Phase phase_{Phase::idle};
    int roots_{};
    int reply_end_{};
    int ply2_end_{};
    int depth_{};
    std::vector<Tree> trees_;        // the root trees, then the reply trees, then optional ply2/ply3 trees
    std::vector<std::vector<int>> ply2_moves_;  // per-root first moves refined in ply2
    std::vector<std::vector<int>> ply3_moves_;  // per-root first moves refined in ply3
    std::vector<char> active_p3_rec_;           // refine records being re-evaluated at 4-ply
    std::vector<Ply2Alt> ply2_alts_;
    std::vector<Ply2Group> ply2_groups_;
    std::int64_t ply3_trees_{};
    std::vector<Refine> refines_;
    std::vector<Term> terms_;
    std::vector<FastGame> term_games_;
    std::vector<Rollout> rollouts_;
    std::vector<std::pair<int, int>> policy_req_;              // (tree, node), or (-1, rollout)
    std::vector<std::pair<const FastGame*, int>> value_req_;   // (position, seat)
    std::vector<int> choices_;
    std::vector<double> root_values_;
    std::int64_t policy_evals_{}, value_evals_{}, positions_{}, reply_trees_{}, ply2_trees_{}, playouts_{}, wins_found_{}, opp_wins_found_{};
};

struct FastRolloutConfig {
    int samples{64};
    int turns{10};
    bool greedy{true};
    double opp_temp{0.0};
    double own_temp{0.0};
    bool streams{true};
    bool control{true};
    int control_turns{0};
    bool stratify_roll{true};
    bool redeal_hidden{false};  // fair per-sample opponent hidden dev-card deal shared across candidates in each group
    int threads{1};
    int observation{2};
};

/**
 * Multi-threaded batched rollout evaluator for candidate boards grouped by decision root
 * (used by OpeningDeep to score candidate finished-setup boards on shared dice/cards/theft streams
 * with optional control-variate luck subtraction and first-roll stratification).
 */
class FastRolloutJudge {
public:
    FastRolloutJudge(FastRolloutConfig config, std::uint64_t seed);

    void start(const std::vector<FastGame>& boards, const std::vector<int>& groups, const std::vector<int>& seats);
    std::pair<int, int> next();
    void encode(float* tiles, float* nodes, float* edges, float* players, float* global, std::uint8_t* mask,
                float* v_tiles, float* v_nodes, float* v_edges, float* v_players, float* v_global,
                float* v_oracle) const;
    void feed(const float* logp, const float* win);

    [[nodiscard]] int observation() const { return cfg_.observation; }
    [[nodiscard]] int samples() const { return cfg_.samples; }
    [[nodiscard]] int num_boards() const { return num_boards_; }
    [[nodiscard]] const std::vector<double>& results() const { return results_; }
    [[nodiscard]] std::int64_t policy_evaluations() const { return policy_evals_; }
    [[nodiscard]] std::int64_t value_evaluations() const { return value_evals_; }
    [[nodiscard]] std::int64_t positions() const { return positions_; }

private:
    struct Rollout {
        int board{}, sample{}, seat{};
        FastGame game;
        catan::Rng random{0}, dice{0}, cards{0}, theft{0}, opp_rng{0};
        int start_turn{}, stop_turn{};
        int sample_slot{-1}, sample_count{0};
        bool first_roll_done{}, done{}, wants_value{}, wants_control{};
        double value{}, correction{};
        int request{-1}, outcome{};
        std::int64_t moved{};
        std::vector<FastGame> ctl_games{};
        std::vector<double> ctl_weight{}, ctl_fixed{};
        std::vector<int> ctl_slot{};
        Rollout(int b, int s, int st, const FastGame& g) : board(b), sample(s), seat(st), game(g) {}
    };

    void advance_rollout(Rollout& r);

    FastRolloutConfig cfg_;
    catan::Rng random_;
    int num_boards_{};
    bool active_{};
    std::vector<Rollout> rollouts_;
    std::vector<double> results_;
    std::vector<int> policy_req_;
    std::vector<std::pair<const FastGame*, int>> value_req_;
    std::int64_t policy_evals_{}, value_evals_{}, positions_{};
};

}  // namespace cppanatron
