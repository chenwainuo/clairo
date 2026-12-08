#pragma once

#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include "cppanatron/action_space.hpp"
#include "cppanatron/game.hpp"

namespace cppanatron {

struct SelfPlayRules {
    int victory_points_to_win{15};
    int discard_limit{9};
    bool friendly_robber{true};
    bool balanced_dice{true};
    bool official_rules{true};
    NumberPlacement number_placement{NumberPlacement::spiral_random_corner};
    int turn_cap{400};
};

/**
 * Many two-player games stepped together for self-play, with the per-game
 * loop in C++ (threaded): apply one action per game, play forced moves (a
 * single legal action), finish and re-deal games. Every game always waits on
 * a real decision between calls.
 *
 * A game may seat a frozen "pool" network in one seat: `policy(i)` is 0 when
 * game i's acting seat is the learner, k + 1 when it is pool network k.
 */
class SelfPlay {
public:
    SelfPlay(int num_envs, std::uint64_t seed, SelfPlayRules rules, int threads);
    SelfPlay(const SelfPlay&) = delete;
    SelfPlay& operator=(const SelfPlay&) = delete;

    [[nodiscard]] int num_envs() const noexcept { return static_cast<int>(envs_.size()); }
    [[nodiscard]] const FlatActionSpace& space() const noexcept { return space_; }

    /**
     * Pool networks available to newly dealt games, and the share of games that
     * get one. `weights` (one per pool network, optional) makes the choice of
     * network proportional to them, for prioritized fictitious self-play.
     */
    void set_pool(int size, double fraction, std::vector<double> weights = {});

    /**
     * Encode every game from `seats[i]` (or, when `seats` is null, its acting
     * seat) into the graph buffers, with that seat's legal mask. Also writes,
     * per game: the encoded seat, the acting policy id, the game id, the
     * opponent's hidden VP cards, and the seat's VP margin (true points,
     * over the target). `oracle`, when given, receives
     * GraphObsSpec::kOracleFeatures of hidden information per game, for a
     * training-only critic: the opponent's development cards by kind and
     * which it could play, its true and hidden VP, and the deck by kind.
     */
    void observe(float* tiles, float* nodes, float* edges, float* players, float* global,
                 std::uint8_t* mask, std::int64_t* seat, std::int64_t* policy,
                 std::int64_t* game_id, std::int64_t* hidden_vp, float* margin,
                 const std::int64_t* seats, float* oracle = nullptr) const;

    /**
     * Apply `actions[i]` (a flat index) to every game, play forced moves, and
     * re-deal finished games. For each game that finished, `finished[i]` is 1
     * and `winner[i]` (-1 for the turn cap), `final_margin[2 i + s]` (seat s's
     * true VP margin over the target), `turns[i]` and `ended_id[i]` describe
     * it. Returns the number of games that finished.
     */
    int step(const std::int64_t* actions, std::uint8_t* finished, std::int64_t* winner,
             float* final_margin, std::int64_t* turns, std::int64_t* ended_id);

    [[nodiscard]] const Game& game(int i) const { return *envs_.at(static_cast<std::size_t>(i)).game; }

private:
    struct Env {
        std::unique_ptr<Game> game;
        std::int64_t id{};
        int opponent_seat{-1};
        int pool_id{-1};
    };

    void deal(Env& env);
    void advance(Game& game) const;
    [[nodiscard]] bool over(const Game& game) const;

    SelfPlayRules rules_;
    FlatActionSpace space_;
    std::vector<Env> envs_;
    std::mt19937_64 random_;
    std::int64_t next_id_{};
    int pool_size_{};
    double pool_fraction_{};
    std::vector<double> pool_weights_;
    [[nodiscard]] int draw_pool_id();
    int threads_{1};
};

}  // namespace cppanatron
