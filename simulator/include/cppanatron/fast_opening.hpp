#pragma once

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

#include "cppanatron/fast_game.hpp"

namespace cppanatron {

/**
 * Search of the opening placements on the fast engine.
 *
 * Setup has no dice and no hidden cards, so it can be looked through exactly. From a position
 * where a seat must place a settlement, the search follows every remaining placement of both
 * seats to the end of setup: the settlements a seat considers are the actor's top `root` for the
 * placement being decided and its top `replies[d - 1]` for the d-th placement after it; each
 * settlement goes with the road the actor likes best. The boards at the end of setup are valued by
 * the win estimate for the deciding seat (before the first roll), and the values are passed back
 * up with each seat choosing its best: the deciding seat the highest, its opponent the lowest.
 *
 * The result for each root is a value for every settlement considered. `choices()` holds one of
 * them: the best, or, with `temperature` above 0, drawn in proportion to
 * exp((value - best) / temperature), which is also the distribution `targets()` writes for the
 * policy to learn.
 *
 * Pull-based like FastTurnSearch: `next()` gathers the positions that need the actor and those
 * that need the win estimate; `encode` writes them; `feed` returns the results.
 */
struct FastOpeningConfig {
    int root{12};
    std::array<int, 3> replies{4, 4, 3};
    double temperature{0.05};
    int observation{1};
    // Roads tried with each settlement in the tree: 1 = the road the actor likes best (as before); more = its top
    // `roads`, the placing seat taking the best for itself. With more than 1 a search may also start where a seat
    // must place its road (every legal road is tried there), so the road played is the one the search valued.
    int roads{1};
    // root_roads: allow starting a search at our own PLACE_ROAD (trying all 2-3 legal roads at root n==0)
    //             while keeping internal road nodes at `roads` (default 1, zero tree blowup).
    bool root_roads{false};
    // mover_view: a finished board is read from the view of the seat to move (the view the win estimate was trained
    //          on) and turned round for the deciding seat when that is the other one. Off: always the deciding seat's
    //          own view, which for the seat placing second is not the seat to move.
    bool mover_view{false};
    // Optional Seat-1 (second-mover) settlement widths: {pick2_root, pick3_width, pick4_reply}.
    // Non-zero entries override (root, replies[0], replies[1]) when deciding for Seat 1 so its coupled
    // (Pick 2, Pick 3) tree is not starved relative to Seat 0's 3-ply tree. All zeros = default behavior.
    std::array<int, 3> seat1_widths{0, 0, 0};
};

class FastOpeningSearch {
public:
    FastOpeningSearch(FastOpeningConfig config, std::uint64_t seed, int threads = 1);

    /** Start a search from each position (a seat to place a settlement during setup, or, with `roads` above 1,
     *  its road: `choices()` then holds the road). */
    void start(const std::vector<FastGame>& roots);
    /** Gather the next batch of evaluations; returns {policy requests, value requests}. */
    std::pair<int, int> next();
    void encode(float* tiles, float* nodes, float* edges, float* players, float* global, std::uint8_t* mask,
                float* v_tiles, float* v_nodes, float* v_edges, float* v_players, float* v_global,
                float* v_oracle) const;
    /** `logp`: [policy requests x flat table]; `win`: [value requests], for the deciding seat. */
    void feed(const float* logp, const float* win);

    [[nodiscard]] int observation() const { return cfg_.observation; }
    /** One flat index per root: the settlement to place. */
    [[nodiscard]] const std::vector<int>& choices() const { return choices_; }
    /** The best settlement's value per root (the deciding seat's win estimate under best play). */
    [[nodiscard]] const std::vector<double>& root_values() const { return root_values_; }
    /** Per root, the settlements considered (flat indices) and their values, best first. */
    [[nodiscard]] const std::vector<std::vector<std::pair<int, double>>>& considered() const { return considered_; }
    /** [roots x flat table]: the distribution over settlements for the policy to learn. */
    void targets(float* out) const;
    [[nodiscard]] std::int64_t policy_evaluations() const { return policy_evals_; }
    [[nodiscard]] std::int64_t value_evaluations() const { return value_evals_; }

private:
    enum class Stage { settlement, road, leaf, valued, expanded };
    struct Node {
        FastGame game;
        Stage stage{Stage::settlement};
        int parent{-1};
        int depth{};        // placements after the one being decided
        int mover{};        // the seat choosing at a settlement node (or at a road node whose roads are tried)
        int move{-1};       // the settlement or road (flat index) that led here
        double value{};
        std::vector<int> kids{};
    };
    struct Tree {
        int seat{};
        std::vector<Node> nodes;
    };
    [[nodiscard]] int width(int seat, int depth, int placed) const;
    void after_road(Node& node);
    double value_of(const Tree& tree, int node) const;
    void finish();

    FastOpeningConfig cfg_;
    catan::Rng random_;
    int threads_;
    std::vector<Tree> trees_;
    std::vector<std::pair<int, int>> policy_req_, value_req_;   // (tree, node)
    std::vector<int> choices_;
    std::vector<double> root_values_;
    std::vector<std::vector<std::pair<int, double>>> considered_;
    bool finished_{true};
    std::int64_t policy_evals_{}, value_evals_{};
};

}  // namespace cppanatron
