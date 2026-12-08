#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include "cppanatron/fast/catan.hpp"
#include "cppanatron/fast_gpu_wire.hpp"
#include "cppanatron/action_space.hpp"
#include "cppanatron/game.hpp"
#include "cppanatron/map.hpp"

namespace cppanatron {

/**
 * The fast two-player engine (src/fast, bit-packed, ~80 ns a move) dressed as
 * cppanatron: the same graph observation, the same flat action table and the
 * same rules as `Game` with Colonist 1v1 settings (15 points, discard above 9,
 * friendly robber, Balanced Dice, official rules). Positions are numbered as
 * cppanatron numbers them (nodes, land edges, land hexes by coordinate); the
 * fast engine's own numbering stays inside.
 */
class FastLayout {
public:
    /** The fixed correspondence between the two engines' boards (built once). */
    static const FastLayout& get();

    std::array<int, 54> node_to_fast{};   // our node id -> fast node
    std::array<int, 54> node_from_fast{};
    std::array<int, 72> edge_to_fast{};   // our land-edge row -> fast edge
    std::array<int, 72> edge_from_fast{};
    std::array<int, 19> tile_to_fast{};   // our land-hex row -> fast tile
    std::array<int, 19> tile_from_fast{};
    std::array<Coordinate, 19> tile_coordinate{};
    bool alternate_ports{};
    std::array<int, 9> port_slot{};       // our port tile (in map order) -> fast port slot
    std::array<std::array<int, 2>, 9> port_pair{};  // our nodes of each fast port slot

    // Flat action table: per index, what it is in the fast engine.
    // kind: 0 plain fast id, 1 robber, 2 bank trade, 3 none (single-card Year of Plenty)
    struct Flat {
        int kind{};
        int fast{};      // plain id, or robber tile, or give
        int receive{};   // bank trade
        int rate{};      // bank trade
        bool victim{};   // robber
    };
    std::vector<Flat> flat;
    std::array<int, catan::ACTIONS> plain_to_flat{};          // -1 for robber and trades
    std::array<std::array<int, 2>, 19> robber_to_flat{};       // [fast tile][victim]
    std::array<std::array<std::array<int, 5>, 5>, 5> trade_to_flat{};  // [give][receive][rate]
    std::size_t flat_size{};

private:
    FastLayout();
};

struct FastRules {
    int victory_points_to_win{15};
    int discard_limit{9};
    int turn_cap{400};
};

class FastGame {
public:
    /** A fresh game on cppanatron's base map dealt from `seed` (spiral numbers, random corner). */
    FastGame(std::uint64_t seed, FastRules rules = {});
    /** A fresh game on a given cppanatron map (e.g. one copied from a `Game`). */
    FastGame(const CatanMap& map, std::uint64_t seed, FastRules rules = {});
    /**
     * The position of a two-player cppanatron `Game` (Colonist 1v1 rules), hidden cards
     * included, at a decision or a forced roll; `seed` drives the chance this copy samples.
     */
    FastGame(const Game& game, std::uint64_t seed);

    // --- state as cppanatron reports it
    [[nodiscard]] int current_player() const { return state_.cur; }
    [[nodiscard]] int turn_player() const { return state_.turn_player; }
    [[nodiscard]] int num_turns() const { return num_turns_; }
    [[nodiscard]] int completed_turns() const { return completed_turns_; }
    [[nodiscard]] int winner() const { return state_.winner; }
    [[nodiscard]] bool over() const { return state_.winner >= 0 || num_turns_ >= rules_.turn_cap; }
    [[nodiscard]] bool chance_pending() const { return catan::is_chance(state_); }
    [[nodiscard]] int public_points(int seat) const { return catan::public_points(state_, seat); }
    [[nodiscard]] int actual_points(int seat) const { return catan::total_points(state_, seat); }
    [[nodiscard]] const catan::State& state() const { return state_; }
    [[nodiscard]] const catan::Board& board() const { return board_; }
    [[nodiscard]] const catan::Config& config() const { return config_; }
    [[nodiscard]] int target() const { return rules_.victory_points_to_win; }

    /** Legal moves as fast-engine ids (empty while chance is pending or the game is over). */
    int legal(std::uint8_t out[catan::ACTIONS]) const;
    /** Flat-table index of a legal fast id, and the fast id of a flat index. */
    [[nodiscard]] int flat_index(int fast_id) const;
    [[nodiscard]] int fast_id(int flat_index) const;

    /** Apply a legal fast id; chance it opens is left pending. */
    void act(int fast_id);
    /** Resolve pending chance with a given outcome (roll total - 2, card, stolen resource). */
    void resolve(int outcome);
    /** Resolve pending chance from this game's own random stream. */
    void resolve_random();
    /** As resolve_random, returning the outcome that was drawn. */
    int resolve_random_outcome();
    /** A chance outcome drawn from `rng` (by the odds), and the odds themselves. */
    [[nodiscard]] int sample_outcome(catan::Rng& rng) const { return catan::sample_chance(state_, config_, rng); }
    int chance_weights(std::uint32_t out[11]) const { return catan::chance_weights(state_, config_, out); }
    /** Resolve chance and play every forced move (one legal action) until a real decision. */
    void advance();
    /** Apply a flat index, resolve chance and play forced moves. */
    void step_flat(int flat_index);

    /**
     * Write `seat`'s graph observation and, if `mask`, its legal mask over the flat table.
     * `version` 1 is `encode_graph`'s format; 2 adds the hand-computed facts (GraphObsSpec2).
     */
    void encode(int seat, float* tiles, float* nodes, float* edges, float* players, float* global,
                std::uint8_t* mask, int version = 1) const;
    /** The Balanced Dice deck: cards left for each total 2..12. */
    [[nodiscard]] std::array<int, 11> dice_deck() const;
    /** Training-only hidden information about `seat`'s opponent (as `encode_oracle`). */
    void encode_oracle(int seat, float* out) const;
    /** Balanced Dice odds of the next roll by `seat` (totals 2..12). */
    [[nodiscard]] std::array<double, 11> roll_odds(int seat) const;

    // cppanatron development-card order: knight, year of plenty, monopoly, road building, vp
    [[nodiscard]] std::array<int, 5> development_cards(int seat) const;
    [[nodiscard]] std::array<int, 5> played_development_cards(int seat) const;
    [[nodiscard]] std::array<int, 5> development_deck() const;
    [[nodiscard]] int last_dev_bought_turn(int seat) const { return last_bought_[static_cast<std::size_t>(seat)]; }
    [[nodiscard]] bool is_robbed(int seat) const {
        const auto& p = state_.p[static_cast<std::size_t>(seat)];
        return ((p.settlements | p.cities) & catan::topology().tile_mask[state_.robber]) != 0;
    }
    /** Replace `seat`'s hidden cards (cppanatron order), returning the old ones to the deck. */
    void set_development_cards(int seat, const std::array<int, 5>& cards);
    /** Pack board, config, and full state (including FastGame turn/dev metadata) into GPU wire format. */
    [[nodiscard]] gpu::GpuRootWire pack_gpu() const;
    /** Pack static topology, FastLayout tables, and Balanced Dice flags into GPU wire format. */
    static gpu::GpuTopologyWire pack_gpu_topology();

private:
    void init(const CatanMap& map, std::uint64_t seed);
    void encode_extras(int seat, float* tiles, float* nodes, float* edges, float* players, float* global) const;
    void encode_extras3(int seat, float* nodes, const float* edges, float* players, float* global) const;
    void encode_extras4(int seat, float* tiles, float* nodes, float* players) const;
    void after_act(int fast_id, catan::Phase before_phase, int before_setup);

    catan::Board board_{};
    catan::State state_{};
    catan::Config config_{};
    catan::Rng random_{0};
    FastRules rules_;
    int num_turns_{};
    int completed_turns_{};
    std::array<int, 2> last_bought_{-1, -1};
    std::array<std::array<bool, 4>, 2> owned_at_start_{};  // cppanatron order, VP excluded
    // static per board, in cppanatron rows
    std::array<int, 19> tile_resource_{};  // -1 desert
    std::array<int, 19> tile_number_{};
    std::array<int, 54> node_port_{};      // -1 none, 0 generic, 1 + resource
};

/**
 * `SelfPlay` on the fast engine: the same interface (observe/step, pool
 * networks) and the same observations, rules and action table.
 */
class FastSelfPlay {
public:
    FastSelfPlay(int num_envs, std::uint64_t seed, FastRules rules, int threads, int observation = 1);
    [[nodiscard]] int observation() const noexcept { return observation_; }
    FastSelfPlay(const FastSelfPlay&) = delete;
    FastSelfPlay& operator=(const FastSelfPlay&) = delete;

    [[nodiscard]] int num_envs() const noexcept { return static_cast<int>(envs_.size()); }
    [[nodiscard]] std::size_t action_size() const noexcept { return FastLayout::get().flat_size; }
    void set_pool(int size, double fraction, std::vector<double> weights = {});
    void observe(float* tiles, float* nodes, float* edges, float* players, float* global,
                 std::uint8_t* mask, std::int64_t* seat, std::int64_t* policy,
                 std::int64_t* game_id, std::int64_t* hidden_vp, float* margin,
                 const std::int64_t* seats, float* oracle = nullptr) const;
    /** Action -1 holds a game at its decision; -2 / -3 resigns it immediately with winner seat 0 / 1. */
    int step(const std::int64_t* actions, std::uint8_t* finished, std::int64_t* winner,
             float* final_margin, std::int64_t* turns, std::int64_t* ended_id);
    [[nodiscard]] const FastGame& game(int i) const { return *envs_.at(static_cast<std::size_t>(i)).game; }

    /**
     * Record, at every step, the position before the next roll from both seats (the seat that ended
     * its turn and the seat about to roll) whenever a turn passes, and from both seats when setup ends.
     */
    void capture_turn_ends(bool on);
    /** At most this many positions per game per step (a step can run through several forced turns). */
    static constexpr int kTurnEnds = 8;
    [[nodiscard]] int turn_end_capacity() const noexcept { return num_envs() * kTurnEnds; }
    /** The positions the last step recorded (rows packed from 0, up to turn_end_capacity); returns how many. */
    int take_turn_ends(float* tiles, float* nodes, float* edges, float* players, float* global,
                       float* oracle, std::int64_t* seat, std::int64_t* game_id, std::int64_t* events = nullptr);

    /**
     * Record, at every step, each chance event (dice roll, theft, card bought) with every outcome it could
     * have had: the position each outcome leads to, played through its forced moves up to a real decision,
     * a forced roll, more chance or the end. The trainer reads the win estimate of each and subtracts the
     * event's luck (the outcome that came less the average by the odds) from the credit of earlier moves.
     */
    void capture_chance(bool on);
    /** Outcome positions the last step recorded. */
    [[nodiscard]] std::int64_t chance_count() const;
    /**
     * The outcome positions of the last step, one row each: the game's index, the event's number within the
     * step, the outcome's odds, whether it is the one that came, and either a known value for seat 0
     * (+1 won, -1 lost, 0 turn cap; the row's observation is left untouched) or NaN with the position
     * as `seat` sees it: the seat that rolled, stole or bought, the same for every outcome of an event, so
     * that an estimate that is off by the same amount everywhere gives no luck. A row that reads exactly as an
     * earlier row of the same event has known = 2 + the number of rows back to it. Returns the number of rows.
     */
    std::int64_t take_chance(float* tiles, float* nodes, float* edges, float* players, float* global, float* oracle,
                             std::int64_t* env, std::int64_t* event, float* prob, std::uint8_t* actual,
                             std::int64_t* seat, float* known) const;
    /** For the games the last step finished: the seat holding Longest Road and Largest Army (-1 nobody). */
    void final_awards(std::int64_t* road, std::int64_t* army) const;
    /**
     * For the games the last step finished: who owns each vertex [num_envs x 54] and each edge
     * [num_envs x 72] at the end (0 nobody, 1 seat 0, 2 seat 1), in the observation's row order.
     */
    void final_board(std::int8_t* nodes, std::int8_t* edges) const;
    /**
     * For the games the last step finished: both players' rows of the final position in the
     * first observation format [num_envs x 2 x 45], row 0 seat 0 and row 1 seat 1.
     */
    void final_players(float* players) const;

private:
    struct Env {
        std::unique_ptr<FastGame> game;
        std::int64_t id{};
        int opponent_seat{-1};
        int pool_id{-1};
    };
    [[nodiscard]] int draw_pool_id();

    FastRules rules_;
    std::vector<Env> envs_;
    std::mt19937_64 random_;
    std::int64_t next_id_{};
    int pool_size_{};
    double pool_fraction_{};
    std::vector<double> pool_weights_;
    int threads_{1};
    bool capture_{};
    struct ChanceRow {
        FastGame game;
        int event{};
        float prob{};
        bool actual{};
        int seat{};      // the seat whose event it was: every outcome of the event is read from this seat's side
    };
    bool chance_on_{};
    std::vector<std::vector<ChanceRow>> chance_;
    std::vector<std::int64_t> end_event_;
    std::vector<float> end_tiles_, end_nodes_, end_edges_, end_players_, end_global_, end_oracle_;
    std::vector<int> end_count_;
    std::vector<std::int64_t> end_seat_, end_id_, final_road_, final_army_;
    std::vector<std::int8_t> final_nodes_, final_edges_;
    std::vector<float> final_players_;
    int observation_{1};
};

}  // namespace cppanatron
