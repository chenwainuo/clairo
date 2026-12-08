#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "cppanatron/fast_game.hpp"

namespace cppanatron {

/**
 * Whole-turn search on the fast engine (the C++ form of catanbot/turn_search.py).
 *
 * For each root, the searching seat's own turn is planned by a beam search over
 * its action sequences (the actor prunes to its top moves; nothing is chosen by
 * the actor alone). A line stops when the turn passes, at a card draw or a
 * steal (each outcome is valued, weighted by its odds), when the game ends, or
 * at the depth cap. Stopped positions are valued by the critic at the next real
 * decision, with the first forced chance (normally the opponent's roll)
 * expanded exactly. The best few first moves are then compared by rollouts:
 * their best lines played on by the actor for both seats for a few turns, then
 * valued by the critic; every candidate sees the same dice and draws.
 *
 * Pull-based: the caller evaluates positions in batches. `next()` gathers the
 * positions that need the actor (log-probabilities over the flat table, from
 * the mover's side) and those that need the critic (win probability, from a
 * given seat, with that seat's oracle row); `encode` writes them; `feed`
 * returns the results. When `next()` returns no work, `choices()` holds one
 * flat index per root.
 *
 * Fair: before searching, the opponent's hidden development cards are dealt
 * afresh from the cards the searching seat has not seen (keeping the opponent
 * short of a win).
 */
struct FastSearchConfig {
    int depth{6};
    int beam{32};
    int topk{8};
    double pmin{0.02};
    int finalists{4};
    double gap{0.10};
    int samples{16};
    int turns{2};
    double blend{0.5};
    bool greedy{false};
    int observation{1};   // the observation format the networks read (1, or 2 with the hand-computed facts)
};

class FastTurnSearch {
public:
    FastTurnSearch(FastSearchConfig config, std::uint64_t seed, int threads = 1);

    /** Start searches from these positions (each for the seat to move). */
    void start(const std::vector<FastGame>& roots);
    /** Gather the next batch of evaluations; returns {policy requests, value requests}. */
    std::pair<int, int> next();
    void encode(float* tiles, float* nodes, float* edges, float* players, float* global, std::uint8_t* mask,
                float* v_tiles, float* v_nodes, float* v_edges, float* v_players, float* v_global,
                float* v_oracle) const;
    /** `logp`: [policy requests x flat table]; `win`: [value requests]. */
    void feed(const float* logp, const float* win);

    [[nodiscard]] int observation() const { return cfg_.observation; }
    [[nodiscard]] const std::vector<int>& choices() const { return choices_; }
    [[nodiscard]] const std::vector<double>& root_values() const { return root_values_; }
    [[nodiscard]] std::int64_t policy_evaluations() const { return policy_evals_; }
    [[nodiscard]] std::int64_t value_evaluations() const { return value_evals_; }
    [[nodiscard]] std::int64_t positions() const { return positions_; }

private:
    struct Child {
        int flat{};
        float lp{};
        int kind{};          // 0 terminal, 1 node, 2 chance
        double terminal{};
        int node{-1};
        std::vector<std::pair<double, int>> outcomes;  // (probability, node)
    };
    struct Node {
        FastGame game;
        double logp{};
        std::vector<Child> kids;
        bool expanded{};
        bool has_value{};
        double value{};
    };
    struct Tree {
        int seat{};
        int root{};
        std::vector<int> frontier;
        std::vector<int> leaves;
        std::vector<Node> nodes;
        std::vector<int> fresh;                       // created this depth, to expand next
        std::unordered_map<std::uint64_t, int> seen;  // position -> node
    };
    struct Term {   // one weighted position a leaf's value is made of
        int tree{}, node{};
        double weight{};
        int view{};
        bool flip{};
        int request{-1};
    };
    struct Rollout {
        int tree{}, first{};  // first = flat index of the candidate
        FastGame game;
        catan::Rng random{0};
        int stop_turn{};
        bool done{};
        double value{};
        int request{-1};
        bool wants_value{};
    };
    enum class Phase { idle, plan, leaves, rollouts, finished };

    [[nodiscard]] double child_value(const Tree& t, const Child& c) const;
    double node_value(Tree& t, int node);
    void expand_plan(Tree& t, int node, const float* lp);
    void start_leaves();
    void finish_leaves();
    void start_rollouts();
    void advance_rollout(Rollout& r);
    void finish();
    static std::uint64_t key(const FastGame& g);

    FastSearchConfig cfg_;
    catan::Rng random_;
    int threads_;
    Phase phase_{Phase::idle};
    int depth_{};
    std::vector<Tree> trees_;
    std::vector<Term> terms_;
    std::vector<FastGame> term_games_;
    std::vector<Rollout> rollouts_;
    // current batch
    std::vector<std::pair<int, int>> policy_req_;   // (tree, node) during plan; (-1, rollout) during rollouts
    std::vector<std::pair<const FastGame*, int>> value_req_;  // (position, seat)
    std::vector<int> choices_;
    std::vector<double> root_values_;
    std::int64_t policy_evals_{}, value_evals_{}, positions_{};
};

}  // namespace cppanatron
