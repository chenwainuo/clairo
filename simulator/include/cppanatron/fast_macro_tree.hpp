#pragma once

#include <array>
#include <cstdint>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cppanatron/fast_game.hpp"

namespace cppanatron {

/**
 * Whole-turn Macro-Action Best-First Expecti-PUCT Search (FastMacroTreeSearch).
 *
 * Combines whole-turn beam planning with best-first Expecti-PUCT tree search:
 * - Each decision edge in the tree is a complete planned turn (macro-action), deduplicated by
 *   end-of-turn state hash internally and grouped by first flat move at the root.
 * - Chance nodes (11-way Balanced Dice rolls, robber steals, dev-card draws) use lowest-lag exact
 *   proportional selection so visit shares track exact probabilities with minimal variance.
 * - Forced-win DFS (`winning_move`) runs at both our and opponent decision nodes near target VP.
 * - Multi-world hidden-card determinization runs deduplicated worlds with optional Bayesian
 *   survival belief weighting and averages root move Q-values across worlds.
 * - Pure neural value leaves (zero rollouts), pull-based (`start / next / encode / feed`) so it
 *   works seamlessly with both single-model critics and ValueEnsemble critics.
 */
struct FastMacroTreeConfig {
    int sims{64};              // simulations per root (shared/scaled per unique world)
    int wave{4};               // parallel PUCT descents per world per GPU wave
    bool minimax_backup{false};// true: exact minimax backup at decision nodes (best-first expectiminimax)
    int root_k{6};             // max distinct first-move macro-actions kept at root
    int int_k{4};              // max distinct end-of-turn macro-actions kept at internal nodes
    int root_depth{8};         // turn-beam depth at root
    int root_beam{24};         // turn-beam width at root
    int root_topk{6};          // top-k policy moves per beam ply at root
    double root_pmin{0.02};    // min policy prob at root
    int int_depth{4};          // turn-beam depth at internal turn nodes
    int int_beam{6};           // turn-beam width at internal turn nodes
    int int_topk{3};           // top-k policy moves per beam ply internally
    double int_pmin{0.04};     // min policy prob internally
    double c_puct{0.8};        // PUCT exploration constant
    double prior_temp{0.05};   // softmax temperature converting leaf values into macro-action priors
    double early_gap{0.15};    // skip tree sims at root when #1 leads #2 by more than this (0 = never skip)
    int win_reach{3};          // exact deterministic winning_move DFS when mover within this many VPs (0 = off)
    int win_depth{10};
    int win_nodes{15000};
    int opp_win_reach{3};      // exact deterministic opponent winning_move DFS at internal opponent turns (0 = off)
    int opp_win_depth{8};
    int opp_win_nodes{6000};
    int worlds{4};             // hidden-card determinizations when opponent holds dev cards
    double guess_alpha{1.0};
    int guess_mask{31};
    double bayes_belief{0.0};  // >0: opponent-agnostic Bayesian hidden-card survival filter
    int max_turns{12};         // max turn depth past root before static leaf evaluation
    int observation{4};
    int threads{4};
};

class FastMacroTreeSearch {
public:
    FastMacroTreeSearch(FastMacroTreeConfig config, std::uint64_t seed);

    void start(const std::vector<FastGame>& roots, const std::vector<std::array<double, 5>>& guess);
    std::pair<int, int> next();
    void encode(float* tiles, float* nodes, float* edges, float* players, float* global, std::uint8_t* mask,
                float* v_tiles, float* v_nodes, float* v_edges, float* v_players, float* v_global,
                float* v_oracle) const;
    void feed(const float* logp, const float* win);

    [[nodiscard]] int observation() const { return cfg_.observation; }
    [[nodiscard]] const std::vector<int>& choices() const { return choices_; }
    [[nodiscard]] const std::vector<double>& root_values() const { return root_values_; }
    [[nodiscard]] std::vector<std::pair<int, double>> root_moves(int i) const;
    /** For root i: (first_flat, world_avg_q, end_of_turn_game), with the PUCT incumbent at index 0. */
    [[nodiscard]] std::vector<std::tuple<int, double, FastGame>> root_candidates(int i) const;
    [[nodiscard]] std::int64_t policy_evaluations() const { return policy_evals_; }
    [[nodiscard]] std::int64_t value_evaluations() const { return value_evals_; }
    [[nodiscard]] std::int64_t positions() const { return positions_; }
    [[nodiscard]] std::int64_t simulations() const { return simulations_; }
    [[nodiscard]] std::int64_t wins_found() const { return wins_found_; }
    [[nodiscard]] std::int64_t opp_wins_found() const { return opp_wins_found_; }
    [[nodiscard]] std::int64_t macro_expansions() const { return macro_expansions_; }

private:
    enum class Kind { decision, chance, terminal };
    enum class Phase { idle, beam_plan, beam_val, finished };

    struct Node {
        FastGame game;
        Kind kind{Kind::decision};
        int mover{};
        int turn_depth{};          // full turns elapsed since root
        int first_flat{-1};        // flat index of first move (meaningful for root's children)
        double prior{};            // macro-action prior P(c)
        double init_value{0.5};    // initial value for root seat
        double value{0.5};         // exact terminal value for root seat (Kind::terminal)
        int visits{};
        int out{};                 // virtual loss count (in-flight simulations)
        double total{};            // sum of backed-up root-seat values
        bool expanded{};
        bool expanding{};
        int beam_job{-1};          // active BeamJob index if expanding
        // decision children: indices into MacroTree::nodes
        // chance children: outcomes + exact probabilities + lazy node index (-1 if uncreated)
        std::vector<int> kids;
        std::vector<int> outcomes;
        std::vector<double> probs;

        explicit Node(FastGame g) : game(std::move(g)) {}
        [[nodiscard]] double q() const { return visits > 0 ? total / static_cast<double>(visits) : init_value; }
    };

    struct MacroTree {
        int game_idx{};            // index into original roots [0..num_games-1]
        int seat{};                // searching seat
        int world_mult{1};         // multiplicity of this deduplicated hidden-card deal
        int sims_done{};
        int sims_target{};
        int root_turn{};
        std::vector<Node> nodes;
    };

    struct BeamState {
        FastGame game;
        double logp{};
        int first_flat{-1};
        int turn_start{};
    };

    struct SimPath {
        int tree_idx{};
        std::vector<int> nodes;
    };

    struct BeamJob {
        int tree_idx{};
        int node_idx{};
        int mover{};
        int max_depth{};
        int beam_width{};
        int topk{};
        double pmin{};
        int keep_k{};
        bool is_root{};
        int cur_depth{};
        std::vector<BeamState> frontier;
        std::vector<BeamState> leaves;
        std::unordered_map<std::uint64_t, int> seen;
        std::vector<SimPath> waiters;   // simulation paths waiting on this node's expansion
    };

    struct ValReq {
        int kind{};        // 0 = BeamJob leaf, 1 = static depth-capped SimPath
        int job_idx{};
        int leaf_idx{};
        int view{};
        bool flip{};       // true if view != root_seat
        FastGame game;
        SimPath path;
    };

    static std::uint64_t state_key(const FastGame& g);
    void deal(FastGame& world, int seat, const std::array<double, 5>& guess, bool has_guess,
              std::uint64_t world_seed, int which) const;
    [[nodiscard]] int winning_move(const FastGame& root, int seat, int max_depth, int max_nodes);
    int make_child_node(MacroTree& tr, FastGame g, int turn_depth, int first_flat, double prior, double init_val);
    void enqueue_beam(int ti, int ni, const SimPath* waiter);
    void step_beam_jobs(const float* logp);
    void prepare_beam_values();
    void finish_beam_values(const float* win);
    [[nodiscard]] double chance_q(const MacroTree& tr, int ni) const;
    [[nodiscard]] double decision_minimax_q(const MacroTree& tr, int ni) const;
    void backup(int ti, const std::vector<int>& path, double v_root);
    void select_wave();
    void finish();

    FastMacroTreeConfig cfg_;
    catan::Rng random_;
    Phase phase_{Phase::idle};
    int num_games_{};
    std::vector<MacroTree> trees_;
    std::vector<bool> game_decided_;
    std::vector<int> choices_;
    std::vector<double> root_values_;
    std::vector<std::vector<std::pair<int, double>>> game_root_moves_;

    std::vector<BeamJob> jobs_;
    std::vector<std::pair<int, int>> policy_req_;   // (job_idx, frontier_idx)
    std::vector<ValReq> val_reqs_;

    std::int64_t policy_evals_{}, value_evals_{}, positions_{}, simulations_{}, wins_found_{}, opp_wins_found_{}, macro_expansions_{};
};

}  // namespace cppanatron
