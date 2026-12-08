#pragma once

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

#include "cppanatron/fast_game.hpp"

namespace cppanatron {

/**
 * A tree search for play, after Gumbel AlphaZero (without the noise), driven like FastDeepSearch.
 *
 * - At each root the `considered` moves the network likes best enter a play-off in halving
 *   rounds; every survivor gets the same number of simulations per round, the better half stays,
 *   until `sims` are spent.
 * - Below the root a simulation follows, at each decision, the move whose share of visits lags most
 *   behind the share that the network's suggestion plus the values found so far give it (for the
 *   seat deciding there); at chance (a roll, a theft, a card drawn) it follows the outcome that lags
 *   most behind its exact odds.
 * - A simulation stops at the first new position, which the networks judge (the win estimate; at a
 *   decision the move suggestions too). Forced moves are played through.
 * - Simulations run in waves: up to `wave` per surviving root move at a time, steered apart by
 *   counting the ones still out as visits, so that one request to the networks serves many.
 * - The opponent's hidden development cards are dealt once per search from the cards the searching
 *   seat has not seen, weighted by the network's guess when one is given.
 */
struct FastTreeConfig {
    int sims{128};
    int considered{16};
    double c_visit{50.0};
    double c_scale{1.0};
    int wave{4};
    int observation{2};
    int threads{1};             // roots are searched and positions encoded on this many threads
};

class FastTreeSearch {
public:
    FastTreeSearch(FastTreeConfig config, std::uint64_t seed);

    void start(const std::vector<FastGame>& roots, const std::vector<std::array<double, 5>>& guess);
    /** (policy requests, value requests); (0, 0) when the search is finished. */
    std::pair<int, int> next();
    void encode(float* tiles, float* nodes, float* edges, float* players, float* global, std::uint8_t* mask,
                float* v_tiles, float* v_nodes, float* v_edges, float* v_players, float* v_global,
                float* v_oracle) const;
    void feed(const float* logp, const float* win);
    /** For one network that gives both answers: every waiting position once (the value requests,
     *  which include every policy request), with its move mask. */
    void encode_joint(float* tiles, float* nodes, float* edges, float* players, float* global, std::uint8_t* mask) const;
    /** `logp`: [value requests x flat table]; `win`: [value requests]. */
    void feed_joint(const float* logp, const float* win);

    [[nodiscard]] int observation() const { return cfg_.observation; }
    [[nodiscard]] const std::vector<int>& choices() const { return choices_; }
    [[nodiscard]] const std::vector<double>& root_values() const { return root_values_; }
    [[nodiscard]] std::vector<std::pair<int, double>> root_moves(int i) const;
    /** For root i, the training target: every root move with its share of softmax(suggestion + what
     *  the values found add), Gumbel AlphaZero's improved policy; empty when nothing was searched. */
    [[nodiscard]] std::vector<std::pair<int, double>> root_policy(int i) const;
    [[nodiscard]] std::int64_t policy_evaluations() const { return policy_evals_; }
    [[nodiscard]] std::int64_t value_evaluations() const { return value_evals_; }
    /** The pending value requests as (position, seat to move): for an outside judge. */
    [[nodiscard]] std::vector<std::pair<const FastGame*, int>> value_positions() const;
    [[nodiscard]] std::int64_t positions() const;
    [[nodiscard]] std::int64_t simulations() const;
    /** For root i's tree, one row per node: decisions on the way down, chance events on the way down,
     *  game turns past the root, visits, 1 if it has no children yet (a measurement aid). */
    [[nodiscard]] std::vector<std::vector<int>> shape(int i) const;

private:
    struct Node {
        explicit Node(FastGame g) : game(std::move(g)) {}
        FastGame game;
        int kind{};                 // 0 decision, 1 chance, 2 finished
        int mover{};
        std::vector<int> moves;     // decision: fast ids; chance: outcomes
        std::vector<int> flats;     // decision: flat indices
        std::vector<double> prior;  // decision: the network's log-probabilities; chance: the odds
        std::vector<int> kids;      // node index or -1
        int visits{};
        int out{};                  // simulations through here still waiting for the networks
        double total{};
        double value{};             // the root seat's win chance as judged here
        bool judged{};
        [[nodiscard]] double q() const { return total / visits; }
    };
    struct Sim {
        int root{};
        std::vector<int> path;      // node indices from the root to the leaf
    };
    struct Root {
        int seat{};
        std::vector<Node> nodes;
        std::vector<int> alive;     // root move indices still in the play-off
        std::vector<int> plan;      // simulations per surviving move in each round
        int phase{};
        int given{};                // simulations given to each survivor in this round so far
        bool done{};
        std::vector<std::pair<int, double>> compared;
        // this wave's work, kept per root so that roots can run on separate threads
        std::vector<int> preq, vreq;    // nodes waiting for move suggestions / a win estimate
        std::vector<Sim> sims;
        std::int64_t positions{}, simulations{};
    };

    int make_node(Root& r, FastGame start);
    [[nodiscard]] std::vector<double> scores(const Root& r, const Node& n) const;
    [[nodiscard]] int pick(const Root& r, const Node& n) const;
    void descend(int ri, int first);
    void backup(Sim& s);
    void wave();
    void gather();                  // the roots' requests, in root order, into policy_req_ / value_req_
    void settle(int ri);            // back up root ri's finished simulations and close its round if due
    void end_round(Root& r);
    void finish(int ri);
    void deal(FastGame& world, int seat, const std::array<double, 5>* guess);

    FastTreeConfig cfg_;
    catan::Rng random_;
    std::vector<Root> roots_;
    bool judged_roots_{};
    std::vector<std::pair<int, int>> policy_req_;   // (root, node)
    std::vector<std::pair<int, int>> value_req_;    // (root, node)
    std::vector<int> policy_at_;                    // each policy request's place among the value requests
    void feed_rows(const float* logp, const float* win, bool joint);
    std::vector<int> choices_;
    std::vector<double> root_values_;
    std::int64_t policy_evals_{}, value_evals_{}, positions_{}, simulations_{};   // the last two: finished searches
};

}  // namespace cppanatron
