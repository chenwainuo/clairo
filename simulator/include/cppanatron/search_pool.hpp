#pragma once

#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include "cppanatron/action_space.hpp"
#include "cppanatron/game.hpp"

namespace cppanatron {

/**
 * Many two-player MCTS searches stepped together, with leaf evaluation done
 * by the caller in batches (pull-based):
 *
 *   pool.start(games)                 // one search per game, for its mover
 *   while (pool.collect(buffers...))  // each search descends to one new leaf
 *       pool.apply(logits, values)    // the caller's network outputs, one row per leaf
 *   pool.result(...)                  // most-visited action, root visit counts
 *
 * Fair hidden information: before a search, the opponent's development cards
 * are re-dealt uniformly from the cards the searching seat has not seen (the
 * deck plus the opponent's hand), keeping the opponent below the winning
 * score. Chance actions (rolls, card draws, steals) expand into their exact
 * outcomes (`action_outcomes`, Balanced Dice odds included); a descent samples
 * one by its probability. Decision nodes use PUCT on the mover's win
 * probability. Leaf rows: an actor row from the mover's seat (priors, with its
 * legal mask) and a critic row from the searching seat (value: its win
 * probability, with the oracle row of the re-dealt world).
 */
class SearchPool {
public:
    SearchPool(int sims, double c_puct, std::uint64_t seed, int threads);
    ~SearchPool();
    SearchPool(const SearchPool&) = delete;
    SearchPool& operator=(const SearchPool&) = delete;

    /**
     * Gumbel root search (Danihelka et al. 2022) for later searches: sample
     * `considered` actions without replacement by Gumbel + logit, split the
     * simulations among them by sequential halving, score with
     * sigma(q) = (c_visit + max visits) * c_scale * q on completed Q (win
     * probability, not rescaled). 0 = PUCT at the root. Non-root nodes use PUCT.
     * The root's own evaluation counts as one of the `sims`.
     */
    void set_gumbel(int considered, double c_visit = 50.0, double c_scale = 0.1);

    /**
     * Begin one search per game, for its current mover. PUCT root noise:
     * Dirichlet(alpha) mixed at eps (0 = none). Gumbel root: `gumbel_noise`
     * samples the Gumbel variables (training); without it the root is
     * deterministic (play).
     */
    void start(const std::vector<const Game*>& games, double dirichlet_alpha = 0.0, double dirichlet_eps = 0.0,
               bool gumbel_noise = false);

    /**
     * Descend every unfinished search to one leaf needing evaluation and
     * encode it. Returns the number of rows written (0 when every search has
     * used its simulations). Row r belongs to search `owner[r]`.
     */
    int collect(float* a_tiles, float* a_nodes, float* a_edges, float* a_players, float* a_global,
                std::uint8_t* a_mask, float* c_tiles, float* c_nodes, float* c_edges,
                float* c_players, float* c_global, float* c_oracle, std::int64_t* owner);

    /** Expand and back up the rows `collect` wrote: actor logits (rows x actions), critic win probabilities. */
    void apply(const float* logits, const float* values);

    /**
     * Per search: the chosen root action's flat index; root visit counts
     * (searches x actions); optionally the improved policy
     * softmax(logit + sigma(completed Q)) (searches x actions) and the root's
     * mean backed-up win probability for the searching seat.
     */
    void result(std::int64_t* chosen, float* visits, float* policy = nullptr, float* root_value = nullptr) const;

    [[nodiscard]] int num_searches() const noexcept { return static_cast<int>(searches_.size()); }
    [[nodiscard]] std::size_t num_actions() const noexcept { return space_.size(); }

    struct Search;

private:
    int sims_;
    double c_puct_;
    int threads_;
    int considered_{0};
    double c_visit_{50.0};
    double c_scale_{0.1};
    std::mt19937_64 random_;
    FlatActionSpace space_;
    std::vector<std::unique_ptr<Search>> searches_;
    std::vector<int> pending_;  // search index per collected row
};

}  // namespace cppanatron
