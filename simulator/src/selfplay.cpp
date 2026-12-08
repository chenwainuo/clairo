#include "cppanatron/selfplay.hpp"

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <thread>

#include "cppanatron/graph_obs.hpp"
#include "cppanatron/parallel.hpp"

namespace cppanatron {
namespace {

float vp_margin(const Game& game, int seat) {
    const auto& me = game.players()[static_cast<std::size_t>(seat)];
    const auto& them = game.players()[static_cast<std::size_t>(1 - seat)];
    return static_cast<float>(me.actual_victory_points - them.actual_victory_points) /
           static_cast<float>(game.victory_points_to_win());
}

constexpr std::size_t kTiles = 19;
constexpr std::size_t kNodes = 54;
constexpr std::size_t kEdges = 72;

}  // namespace

SelfPlay::SelfPlay(int num_envs, std::uint64_t seed, SelfPlayRules rules, int threads)
    : rules_(rules),
      space_(2, MapType::base),
      envs_(static_cast<std::size_t>(num_envs)),
      random_(seed),
      next_id_(static_cast<std::int64_t>(seed % 1000003ULL) * 1'000'000'000LL),
      threads_(std::max(1, threads)) {
    if (num_envs <= 0) {
        throw std::invalid_argument("need at least one game");
    }
    for (Env& env : envs_) {
        deal(env);
    }
}

int SelfPlay::draw_pool_id() {
    if (pool_weights_.size() == static_cast<std::size_t>(pool_size_)) {
        std::discrete_distribution<int> pick(pool_weights_.begin(), pool_weights_.end());
        return pick(random_);
    }
    return static_cast<int>(random_() % static_cast<std::uint64_t>(pool_size_));
}

void SelfPlay::set_pool(int size, double fraction, std::vector<double> weights) {
    pool_size_ = std::max(0, size);
    pool_fraction_ = fraction;
    if (!weights.empty() && weights.size() != static_cast<std::size_t>(pool_size_)) {
        throw std::invalid_argument("one pool weight per pool network");
    }
    pool_weights_ = std::move(weights);
}

bool SelfPlay::over(const Game& game) const {
    return game.winning_color().has_value() || game.num_turns() >= rules_.turn_cap;
}

void SelfPlay::advance(Game& game) const {
    while (!over(game) && game.playable_actions().size() == 1) {
        game.execute(game.playable_actions().front());
    }
}

void SelfPlay::deal(Env& env) {
    env.id = next_id_++;
    env.game = std::make_unique<Game>(
        std::vector<Color>{Color::red, Color::blue}, MapType::base,
        static_cast<std::uint64_t>(env.id), rules_.discard_limit, rules_.friendly_robber,
        rules_.victory_points_to_win, rules_.number_placement, std::nullopt,
        rules_.balanced_dice, rules_.official_rules);
    env.opponent_seat = -1;
    env.pool_id = -1;
    if (pool_size_ > 0 && std::uniform_real_distribution<double>(0, 1)(random_) < pool_fraction_) {
        env.opponent_seat = static_cast<int>(random_() % 2);
        env.pool_id = draw_pool_id();
    }
    advance(*env.game);
}

void SelfPlay::observe(float* tiles, float* nodes, float* edges, float* players, float* global,
                       std::uint8_t* mask, std::int64_t* seat, std::int64_t* policy,
                       std::int64_t* game_id, std::int64_t* hidden_vp, float* margin,
                       const std::int64_t* seats, float* oracle) const {
    const std::size_t ts = kTiles * GraphObsSpec::kTileFeatures;
    const std::size_t ns = kNodes * GraphObsSpec::kNodeFeatures;
    const std::size_t es = kEdges * GraphObsSpec::kEdgeFeatures;
    const std::size_t ps = 2 * GraphObsSpec::kPlayerFeatures;
    const std::size_t gs = GraphObsSpec::kGlobalFeatures;
    const std::size_t ms = space_.size();
    parallel_for(num_envs(), threads_, [&](int i) {
        const Env& env = envs_[static_cast<std::size_t>(i)];
        const Game& game = *env.game;
        const int acting = game.current_player_index();
        const int s = seats != nullptr ? static_cast<int>(seats[i]) : acting;
        const Color color = game.colors()[static_cast<std::size_t>(s)];
        const auto k = static_cast<std::size_t>(i);
        encode_graph(game, color, tiles + k * ts, nodes + k * ns, edges + k * es,
                     players + k * ps, global + k * gs);
        std::uint8_t* m = mask + k * ms;
        std::fill(m, m + ms, std::uint8_t{0});
        if (acting == s) {
            for (const Action& action : game.playable_actions()) {
                m[space_.index(action, game.colors())] = 1;
            }
        }
        seat[i] = s;
        policy[i] = (env.opponent_seat == acting) ? env.pool_id + 1 : 0;
        game_id[i] = env.id;
        const auto& them = game.players()[static_cast<std::size_t>(1 - s)];
        hidden_vp[i] = std::min(5, them.actual_victory_points - them.victory_points);
        margin[i] = vp_margin(game, s);
        if (oracle != nullptr) {
            encode_oracle(game, s, oracle + k * static_cast<std::size_t>(GraphObsSpec::kOracleFeatures));
        }
    });
}

int SelfPlay::step(const std::int64_t* actions, std::uint8_t* finished, std::int64_t* winner,
                   float* final_margin, std::int64_t* turns, std::int64_t* ended_id) {
    const int n = num_envs();
    parallel_for(n, threads_, [&](int i) {
        Env& env = envs_[static_cast<std::size_t>(i)];
        Game& game = *env.game;
        const Action action = space_.decode(
            static_cast<std::size_t>(actions[i]), game.current_color(), game.colors());
        game.execute(action);
        advance(game);
        finished[i] = over(game) ? 1 : 0;
        if (finished[i]) {
            const auto w = game.winning_color();
            winner[i] = w.has_value() ? (*w == game.colors()[0] ? 0 : 1) : -1;
            final_margin[2 * i] = vp_margin(game, 0);
            final_margin[2 * i + 1] = vp_margin(game, 1);
            turns[i] = game.num_turns();
            ended_id[i] = env.id;
        }
    });
    // Deal replacements: pool assignment draws from the shared RNG in order,
    // then the games themselves are built in parallel.
    std::vector<int> ended;
    for (int i = 0; i < n; ++i) {
        if (finished[i]) {
            ended.push_back(i);
        }
    }
    std::vector<std::pair<int, int>> seats(ended.size(), {-1, -1});
    std::vector<std::int64_t> ids(ended.size());
    for (std::size_t k = 0; k < ended.size(); ++k) {
        ids[k] = next_id_++;
        if (pool_size_ > 0 && std::uniform_real_distribution<double>(0, 1)(random_) < pool_fraction_) {
            seats[k] = {static_cast<int>(random_() % 2),
                        draw_pool_id()};
        }
    }
    parallel_for(static_cast<int>(ended.size()), threads_, [&](int k) {
        Env& env = envs_[static_cast<std::size_t>(ended[static_cast<std::size_t>(k)])];
        env.id = ids[static_cast<std::size_t>(k)];
        env.game = std::make_unique<Game>(
            std::vector<Color>{Color::red, Color::blue}, MapType::base,
            static_cast<std::uint64_t>(env.id), rules_.discard_limit, rules_.friendly_robber,
            rules_.victory_points_to_win, rules_.number_placement, std::nullopt,
            rules_.balanced_dice, rules_.official_rules);
        env.opponent_seat = seats[static_cast<std::size_t>(k)].first;
        env.pool_id = seats[static_cast<std::size_t>(k)].second;
        advance(*env.game);
    });
    return static_cast<int>(ended.size());
}

}  // namespace cppanatron
