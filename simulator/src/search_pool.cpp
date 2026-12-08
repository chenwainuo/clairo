#include "cppanatron/search_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "cppanatron/graph_obs.hpp"
#include "cppanatron/mcts.hpp"
#include "cppanatron/parallel.hpp"

namespace cppanatron {
namespace {

constexpr std::size_t kTiles = 19;
constexpr std::size_t kNodes = 54;
constexpr std::size_t kEdges = 72;

struct TreeEdge {
    Action action;
    std::size_t flat{};
    float prior{};
    float logit{};      // log prior, before root noise (Gumbel scoring)
    double gumbel{};    // root only: Gumbel(0, 1) sample, or 0 without noise
    int visits{};
    double value_sum{};  // searching seat's win probability, summed
    // Children: one per outcome (a deterministic action has one, probability 1).
    std::vector<double> probs;
    std::vector<int> children;  // node indices, -1 until created
    std::vector<std::shared_ptr<Game>> outcome_games;
};

struct TreeNode {
    std::shared_ptr<Game> game;
    int mover{};
    bool expanded{};
    bool terminal{};
    double terminal_value{};
    double value_estimate{0.5};  // first evaluation, from the searching seat
    std::vector<TreeEdge> edges;
};

}  // namespace

struct SearchPool::Search {
    int seat{};
    int sims_done{};
    std::vector<TreeNode> nodes;
    std::vector<std::pair<int, int>> path;  // (node, edge) for the pending descent
    int leaf{-1};                           // node awaiting evaluation, or -1
    std::mt19937_64 rng;
    double dirichlet_alpha{};
    double dirichlet_eps{};
    // Gumbel root (considered > 0): sequential halving over the top `considered`
    // actions by Gumbel + logit, scored with sigma(completed Q).
    int considered{};
    bool gumbel_noise{};
    double c_visit{50.0};
    double c_scale{0.1};
    std::vector<int> schedule;  // visit count the next root simulation must target
};

namespace {

std::shared_ptr<Game> determinize(const Game& game, int seat, std::mt19937_64& rng) {
    auto world = std::make_shared<Game>(game);
    const int opp = 1 - seat;
    const auto& them = world->players()[static_cast<std::size_t>(opp)];
    int held = 0;
    std::vector<DevelopmentCard> pool(world->development_deck());
    for (int c = 0; c < 5; ++c) {
        held += them.development_cards[static_cast<std::size_t>(c)];
        for (int k = 0; k < them.development_cards[static_cast<std::size_t>(c)]; ++k) {
            pool.push_back(static_cast<DevelopmentCard>(c));
        }
    }
    if (held == 0) {
        return world;
    }
    const int cap = world->victory_points_to_win() - 1 - them.victory_points;
    std::array<int, 5> counts{};
    for (int attempt = 0; attempt < 100; ++attempt) {
        std::shuffle(pool.begin(), pool.end(), rng);
        counts = {};
        for (int k = 0; k < held; ++k) {
            ++counts[static_cast<std::size_t>(pool[static_cast<std::size_t>(k)])];
        }
        if (counts[static_cast<std::size_t>(DevelopmentCard::victory_point)] <= cap) {
            break;
        }
    }
    world->determinize_development_cards(world->colors()[static_cast<std::size_t>(opp)], counts, rng());
    return world;
}

int add_node(std::vector<TreeNode>& nodes, std::shared_ptr<Game> game) {
    TreeNode node;
    node.game = std::move(game);
    node.mover = node.game->current_player_index();
    nodes.push_back(std::move(node));
    return static_cast<int>(nodes.size()) - 1;
}

// mctx's get_sequence_of_considered_visits: the root visit count each
// simulation targets under sequential halving.
std::vector<int> considered_visits(int considered, int simulations) {
    std::vector<int> seq;
    if (considered <= 1) {
        for (int i = 0; i < simulations; ++i) {
            seq.push_back(i);
        }
        return seq;
    }
    const int log2max = static_cast<int>(std::ceil(std::log2(static_cast<double>(considered))));
    std::vector<int> visits(static_cast<std::size_t>(considered), 0);
    int num = considered;
    while (static_cast<int>(seq.size()) < simulations) {
        const int extra = std::max(1, simulations / (log2max * num));
        for (int k = 0; k < extra; ++k) {
            for (int i = 0; i < num; ++i) {
                seq.push_back(visits[static_cast<std::size_t>(i)]);
                visits[static_cast<std::size_t>(i)] += 1;
            }
        }
        num = std::max(2, num / 2);
    }
    seq.resize(static_cast<std::size_t>(simulations));
    return seq;
}

// Root Q for each edge, unvisited ones completed with v_mix (Gumbel MuZero),
// mapped through sigma: (c_visit + max visits) * c_scale * q. Win
// probabilities are used as they are (no min-max rescaling), which keeps the
// improved policy soft when a few noisy visits differ by luck.
std::vector<double> root_sigma(const SearchPool::Search& s, const TreeNode& root) {
    int total = 0;
    int max_visits = 0;
    double pi_sum = 0.0;
    double pi_q = 0.0;
    for (const TreeEdge& e : root.edges) {
        total += e.visits;
        max_visits = std::max(max_visits, e.visits);
        if (e.visits > 0) {
            pi_sum += e.prior;
            pi_q += e.prior * (e.value_sum / e.visits);
        }
    }
    double v_mix = root.value_estimate;
    if (total > 0 && pi_sum > 0.0) {
        v_mix = (root.value_estimate + total * (pi_q / pi_sum)) / (1.0 + total);
    }
    const double scale = (s.c_visit + max_visits) * s.c_scale;
    std::vector<double> out;
    out.reserve(root.edges.size());
    for (const TreeEdge& e : root.edges) {
        const double q = e.visits > 0 ? e.value_sum / e.visits : v_mix;
        out.push_back(scale * q);
    }
    return out;
}

}  // namespace

SearchPool::SearchPool(int sims, double c_puct, std::uint64_t seed, int threads)
    : sims_(std::max(1, sims)), c_puct_(c_puct), threads_(std::max(1, threads)), random_(seed),
      space_(2, MapType::base) {}

SearchPool::~SearchPool() = default;

void SearchPool::set_gumbel(int considered, double c_visit, double c_scale) {
    considered_ = std::max(0, considered);
    c_visit_ = c_visit;
    c_scale_ = c_scale;
}

void SearchPool::start(const std::vector<const Game*>& games, double dirichlet_alpha, double dirichlet_eps,
                       bool gumbel_noise) {
    searches_.clear();
    pending_.clear();
    for (const Game* game : games) {
        if (game->colors().size() != 2) {
            throw std::invalid_argument("SearchPool searches two-player games");
        }
        auto s = std::make_unique<Search>();
        s->seat = game->current_player_index();
        s->rng.seed(random_());
        s->dirichlet_alpha = dirichlet_alpha;
        s->dirichlet_eps = dirichlet_eps;
        s->considered = considered_;
        s->gumbel_noise = gumbel_noise;
        s->c_visit = c_visit_;
        s->c_scale = c_scale_;
        s->nodes.reserve(static_cast<std::size_t>(sims_) + 8);
        add_node(s->nodes, determinize(*game, s->seat, s->rng));
        searches_.push_back(std::move(s));
    }
}

namespace {

// Take edge `best` out of node `at`: sample its chance outcome, creating the
// child node on first visit; returns the child.
int step_edge(SearchPool::Search& s, int at, int best) {
    TreeEdge& e = s.nodes[static_cast<std::size_t>(at)].edges[static_cast<std::size_t>(best)];
    if (e.probs.empty()) {
        const auto outcomes = action_outcomes(*s.nodes[static_cast<std::size_t>(at)].game, e.action);
        for (const auto& o : outcomes) {
            e.probs.push_back(o.probability);
            e.outcome_games.push_back(std::make_shared<Game>(o.game));
            e.children.push_back(-1);
        }
    }
    std::size_t pick = 0;
    if (e.probs.size() > 1) {
        std::discrete_distribution<std::size_t> d(e.probs.begin(), e.probs.end());
        pick = d(s.rng);
    }
    s.path.emplace_back(at, best);
    if (e.children[pick] >= 0) {
        return e.children[pick];
    }
    // the node vector may grow: take what we need before push_back invalidates refs
    auto game = e.outcome_games[pick];
    e.outcome_games[pick].reset();
    const int child = add_node(s.nodes, std::move(game));
    s.nodes[static_cast<std::size_t>(at)].edges[static_cast<std::size_t>(best)].children[pick] = child;
    return child;
}

// Descend from the root to a leaf (an unexpanded or terminal node), recording the path.
int descend(SearchPool::Search& s, double c_puct) {
    s.path.clear();
    int at = 0;
    while (true) {
        TreeNode& node = s.nodes[static_cast<std::size_t>(at)];
        if (!node.expanded || node.terminal) {
            return at;
        }
        const bool mine = node.mover == s.seat;
        if (at == 0 && s.considered > 0) {
            // Gumbel root: the action whose visit count is the one this
            // simulation targets, best by Gumbel + logit + sigma(completed Q).
            const std::size_t k = static_cast<std::size_t>(std::max(0, s.sims_done - 1));
            const int target = s.schedule.empty() ? 0 : s.schedule[std::min(k, s.schedule.size() - 1)];
            const std::vector<double> sigma = root_sigma(s, node);
            int best = -1;
            double best_score = -1e300;
            int fallback = 0;
            double fallback_score = -1e300;
            for (std::size_t i = 0; i < node.edges.size(); ++i) {
                const TreeEdge& e = node.edges[i];
                const double score = e.gumbel + e.logit + sigma[i];
                if (e.visits == target && score > best_score) {
                    best_score = score;
                    best = static_cast<int>(i);
                }
                if (score > fallback_score) {
                    fallback_score = score;
                    fallback = static_cast<int>(i);
                }
            }
            at = step_edge(s, at, best >= 0 ? best : fallback);
            continue;
        }
        int total = 0;
        for (const TreeEdge& e : node.edges) {
            total += e.visits;
        }
        const double sqrt_total = std::sqrt(static_cast<double>(total) + 1.0);
        const double fpu = mine ? node.value_estimate : 1.0 - node.value_estimate;
        int best = 0;
        double best_score = -1e300;
        for (std::size_t i = 0; i < node.edges.size(); ++i) {
            const TreeEdge& e = node.edges[i];
            double q = fpu;
            if (e.visits > 0) {
                q = e.value_sum / e.visits;
                if (!mine) {
                    q = 1.0 - q;
                }
            }
            const double u = c_puct * e.prior * sqrt_total / (1.0 + e.visits);
            if (q + u > best_score) {
                best_score = q + u;
                best = static_cast<int>(i);
            }
        }
        at = step_edge(s, at, best);
    }
}

void backup(SearchPool::Search& s, double value) {
    for (const auto& [node, edge] : s.path) {
        TreeEdge& e = s.nodes[static_cast<std::size_t>(node)].edges[static_cast<std::size_t>(edge)];
        e.visits += 1;
        e.value_sum += value;
    }
    s.path.clear();
    s.sims_done += 1;
}

}  // namespace

int SearchPool::collect(float* a_tiles, float* a_nodes, float* a_edges, float* a_players, float* a_global,
                        std::uint8_t* a_mask, float* c_tiles, float* c_nodes, float* c_edges,
                        float* c_players, float* c_global, float* c_oracle, std::int64_t* owner) {
    // Each unfinished search descends until it reaches a leaf that needs the
    // network; terminal leaves are backed up immediately and the search
    // descends again (bounded by its simulation budget).
    const int n = num_searches();
    std::vector<int> needs(static_cast<std::size_t>(n), 0);
    parallel_for(n, threads_, [&](int i) {
        Search& s = *searches_[static_cast<std::size_t>(i)];
        s.leaf = -1;
        while (s.sims_done < sims_) {
            const int leaf = descend(s, c_puct_);
            TreeNode& node = s.nodes[static_cast<std::size_t>(leaf)];
            const auto winner = node.game->winning_color();
            if (winner.has_value()) {
                node.expanded = node.terminal = true;
                node.terminal_value =
                    *winner == node.game->colors()[static_cast<std::size_t>(s.seat)] ? 1.0 : 0.0;
            }
            if (node.terminal) {
                backup(s, node.terminal_value);
                continue;
            }
            s.leaf = leaf;
            needs[static_cast<std::size_t>(i)] = 1;
            break;
        }
    });
    pending_.clear();
    for (int i = 0; i < n; ++i) {
        if (needs[static_cast<std::size_t>(i)]) {
            pending_.push_back(i);
        }
    }
    const std::size_t ts = kTiles * GraphObsSpec::kTileFeatures;
    const std::size_t ns = kNodes * GraphObsSpec::kNodeFeatures;
    const std::size_t es = kEdges * GraphObsSpec::kEdgeFeatures;
    const std::size_t ps = 2 * GraphObsSpec::kPlayerFeatures;
    const std::size_t gs = GraphObsSpec::kGlobalFeatures;
    const std::size_t ms = space_.size();
    const std::size_t os = GraphObsSpec::kOracleFeatures;
    parallel_for(static_cast<int>(pending_.size()), threads_, [&](int r) {
        const auto k = static_cast<std::size_t>(r);
        Search& s = *searches_[static_cast<std::size_t>(pending_[k])];
        const Game& game = *s.nodes[static_cast<std::size_t>(s.leaf)].game;
        const Color mover = game.current_color();
        const Color me = game.colors()[static_cast<std::size_t>(s.seat)];
        encode_graph(game, mover, a_tiles + k * ts, a_nodes + k * ns, a_edges + k * es,
                     a_players + k * ps, a_global + k * gs);
        std::uint8_t* m = a_mask + k * ms;
        std::fill(m, m + ms, std::uint8_t{0});
        for (const Action& action : game.playable_actions()) {
            m[space_.index(action, game.colors())] = 1;
        }
        encode_graph(game, me, c_tiles + k * ts, c_nodes + k * ns, c_edges + k * es,
                     c_players + k * ps, c_global + k * gs);
        encode_oracle(game, s.seat, c_oracle + k * os);
        owner[r] = pending_[k];
    });
    return static_cast<int>(pending_.size());
}

void SearchPool::apply(const float* logits, const float* values) {
    const std::size_t ms = space_.size();
    parallel_for(static_cast<int>(pending_.size()), threads_, [&](int r) {
        const auto k = static_cast<std::size_t>(r);
        Search& s = *searches_[static_cast<std::size_t>(pending_[k])];
        TreeNode& node = s.nodes[static_cast<std::size_t>(s.leaf)];
        const Game& game = *node.game;
        const float* row = logits + k * ms;
        const auto& actions = game.playable_actions();
        node.edges.clear();
        node.edges.reserve(actions.size());
        double max_logit = -1e300;
        for (const Action& a : actions) {
            const std::size_t flat = space_.index(a, game.colors());
            max_logit = std::max(max_logit, static_cast<double>(row[flat]));
        }
        double z = 0.0;
        for (const Action& a : actions) {
            TreeEdge e;
            e.action = a;
            e.flat = space_.index(a, game.colors());
            e.prior = static_cast<float>(std::exp(static_cast<double>(row[e.flat]) - max_logit));
            z += e.prior;
            node.edges.push_back(std::move(e));
        }
        for (TreeEdge& e : node.edges) {
            e.prior = static_cast<float>(e.prior / z);
            e.logit = std::log(std::max(e.prior, 1e-30f));
        }
        const bool is_root = s.leaf == 0;
        if (is_root && s.considered > 0) {
            if (s.gumbel_noise) {
                std::extreme_value_distribution<double> gumbel(0.0, 1.0);
                for (TreeEdge& e : node.edges) {
                    e.gumbel = gumbel(s.rng);
                }
            }
            const int m = std::min(s.considered, static_cast<int>(node.edges.size()));
            s.schedule = considered_visits(m, std::max(0, sims_ - 1));
        } else if (is_root && s.dirichlet_eps > 0.0 && node.edges.size() > 1) {
            std::gamma_distribution<double> gamma(s.dirichlet_alpha, 1.0);
            std::vector<double> noise(node.edges.size());
            double sum = 0.0;
            for (double& x : noise) {
                x = gamma(s.rng);
                sum += x;
            }
            for (std::size_t i = 0; i < node.edges.size(); ++i) {
                node.edges[i].prior = static_cast<float>((1 - s.dirichlet_eps) * node.edges[i].prior +
                                                         s.dirichlet_eps * noise[i] / sum);
            }
        }
        node.expanded = true;
        node.value_estimate = values[k];
        backup(s, values[k]);
        s.leaf = -1;
    });
    pending_.clear();
}

void SearchPool::result(std::int64_t* chosen, float* visits, float* policy, float* root_value) const {
    const std::size_t ms = space_.size();
    for (std::size_t i = 0; i < searches_.size(); ++i) {
        const Search& s = *searches_[i];
        const TreeNode& root = s.nodes.front();
        float* v = visits + i * ms;
        std::fill(v, v + ms, 0.0f);
        int max_visits = -1;
        int total = 0;
        double value_sum = 0.0;
        for (const TreeEdge& e : root.edges) {
            v[e.flat] = static_cast<float>(e.visits);
            max_visits = std::max(max_visits, e.visits);
            total += e.visits;
            value_sum += e.value_sum;
        }
        const std::vector<double> sigma = root_sigma(s, root);
        int best = -1;
        double best_score = -1e300;
        for (std::size_t k = 0; k < root.edges.size(); ++k) {
            const TreeEdge& e = root.edges[k];
            if (e.visits != max_visits) {
                continue;
            }
            // Gumbel: the surviving action by Gumbel + logit + sigma(Q);
            // PUCT: the most visited, ties by prior.
            const double score = s.considered > 0 ? e.gumbel + e.logit + sigma[k] : e.prior;
            if (score > best_score) {
                best_score = score;
                best = static_cast<int>(e.flat);
            }
        }
        chosen[i] = best;
        if (policy != nullptr) {
            // Improved policy softmax(logit + sigma(completed Q)) over every legal action.
            float* p = policy + i * ms;
            std::fill(p, p + ms, 0.0f);
            double hi = -1e300;
            for (std::size_t k = 0; k < root.edges.size(); ++k) {
                hi = std::max(hi, root.edges[k].logit + sigma[k]);
            }
            double z = 0.0;
            for (std::size_t k = 0; k < root.edges.size(); ++k) {
                z += std::exp(root.edges[k].logit + sigma[k] - hi);
            }
            for (std::size_t k = 0; k < root.edges.size(); ++k) {
                p[root.edges[k].flat] = static_cast<float>(std::exp(root.edges[k].logit + sigma[k] - hi) / z);
            }
        }
        if (root_value != nullptr) {
            root_value[i] = static_cast<float>(total > 0 ? value_sum / total : root.value_estimate);
        }
    }
}

}  // namespace cppanatron
