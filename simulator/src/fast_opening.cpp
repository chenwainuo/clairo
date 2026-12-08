#include "cppanatron/fast_opening.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "cppanatron/graph_obs.hpp"
#include "cppanatron/parallel.hpp"

namespace cppanatron {
namespace {

[[maybe_unused]] bool in_setup(const FastGame& g) {
    return g.state().phase == catan::PLACE_SETTLEMENT || g.state().phase == catan::PLACE_ROAD;
}

double uniform(catan::Rng& rng) { return static_cast<double>(rng.next() >> 11) * 0x1.0p-53; }

}  // namespace

FastOpeningSearch::FastOpeningSearch(FastOpeningConfig config, std::uint64_t seed, int threads)
    : cfg_(config), random_(seed), threads_(std::max(1, threads)) {
    if (cfg_.root < 1) throw std::invalid_argument("the opening search needs at least one settlement to consider");
    for (int r : cfg_.replies) {
        if (r < 1) throw std::invalid_argument("each reply width is at least 1");
    }
    if (cfg_.observation < 1 || cfg_.observation > 4) throw std::invalid_argument("observation format is 1, 2, 3 or 4");
}

int FastOpeningSearch::width(int seat, int depth, int placed) const {
    if (seat == 1) {
        if (placed == 1 && cfg_.seat1_widths[0] > 0) return cfg_.seat1_widths[0];
        if (placed == 2) {
            const int w = depth == 0 ? std::max(cfg_.seat1_widths[0], cfg_.seat1_widths[1]) : cfg_.seat1_widths[1];
            if (w > 0) return w;
        }
        if (placed == 3 && cfg_.seat1_widths[2] > 0) return cfg_.seat1_widths[2];
    }
    return depth == 0 ? cfg_.root : cfg_.replies[static_cast<std::size_t>(std::min(depth, 3) - 1)];
}

void FastOpeningSearch::start(const std::vector<FastGame>& roots) {
    trees_.clear();
    trees_.reserve(roots.size());
    for (const FastGame& g : roots) {
        const bool road = g.state().phase == catan::PLACE_ROAD && (cfg_.roads > 1 || cfg_.root_roads);
        if ((g.state().phase != catan::PLACE_SETTLEMENT && !road) || g.over()) {
            throw std::invalid_argument("the opening search starts where a settlement is placed during setup "
                                        "(or a road, when roads are searched)");
        }
        Tree tree;
        tree.seat = g.current_player();
        Node root{g};
        root.mover = tree.seat;
        if (road) {
            root.stage = Stage::road;
            root.depth = 1;      // its settlement was the placement decided; the next one is the first reply
        }
        tree.nodes.push_back(std::move(root));
        trees_.push_back(std::move(tree));
    }
    choices_.assign(roots.size(), -1);
    root_values_.assign(roots.size(), 0.0);
    considered_.assign(roots.size(), {});
    finished_ = roots.empty();
}

std::pair<int, int> FastOpeningSearch::next() {
    policy_req_.clear();
    value_req_.clear();
    if (finished_) return {0, 0};
    for (std::size_t t = 0; t < trees_.size(); ++t) {
        const auto& nodes = trees_[t].nodes;
        for (std::size_t n = 0; n < nodes.size(); ++n) {
            const Stage stage = nodes[n].stage;
            if (stage == Stage::settlement || stage == Stage::road) {
                policy_req_.push_back({static_cast<int>(t), static_cast<int>(n)});
            } else if (stage == Stage::leaf) {
                value_req_.push_back({static_cast<int>(t), static_cast<int>(n)});
            }
        }
    }
    if (policy_req_.empty() && value_req_.empty()) {
        finish();
        return {0, 0};
    }
    return {static_cast<int>(policy_req_.size()), static_cast<int>(value_req_.size())};
}

void FastOpeningSearch::encode(float* tiles, float* nodes, float* edges, float* players, float* global,
                               std::uint8_t* mask, float* v_tiles, float* v_nodes, float* v_edges,
                               float* v_players, float* v_global, float* v_oracle) const {
    const std::size_t ms = FastLayout::get().flat_size;
    const ObsShape shape = obs_shape(cfg_.observation);
    const auto tile_row = static_cast<std::size_t>(19 * shape.tile), node_row = static_cast<std::size_t>(54 * shape.node);
    const auto edge_row = static_cast<std::size_t>(72 * shape.edge), player_row = static_cast<std::size_t>(2 * shape.player);
    const auto global_row = static_cast<std::size_t>(shape.global);
    parallel_for(static_cast<int>(policy_req_.size()), threads_, [&](int k) {
        const auto i = static_cast<std::size_t>(k);
        const auto [t, n] = policy_req_[i];
        const FastGame& g = trees_[static_cast<std::size_t>(t)].nodes[static_cast<std::size_t>(n)].game;
        g.encode(g.current_player(), tiles + i * tile_row, nodes + i * node_row, edges + i * edge_row,
                 players + i * player_row, global + i * global_row, mask + i * ms, cfg_.observation);
    });
    parallel_for(static_cast<int>(value_req_.size()), threads_, [&](int k) {
        const auto i = static_cast<std::size_t>(k);
        const auto [t, n] = value_req_[i];
        const Tree& tree = trees_[static_cast<std::size_t>(t)];
        const FastGame& g = tree.nodes[static_cast<std::size_t>(n)].game;
        const int view = cfg_.mover_view ? g.current_player() : tree.seat;
        g.encode(view, v_tiles + i * tile_row, v_nodes + i * node_row, v_edges + i * edge_row,
                 v_players + i * player_row, v_global + i * global_row, nullptr, cfg_.observation);
        g.encode_oracle(view, v_oracle + i * static_cast<std::size_t>(GraphObsSpec::kOracleFeatures));
    });
}

void FastOpeningSearch::after_road(Node& node) {
    // The placement is complete: the next settlement of setup, or setup is over.
    if (!node.game.over() && node.game.state().phase == catan::PLACE_SETTLEMENT) {
        node.stage = Stage::settlement;
        node.mover = node.game.current_player();
    } else {
        node.stage = Stage::leaf;
    }
}

void FastOpeningSearch::feed(const float* logp, const float* win) {
    const std::size_t ms = FastLayout::get().flat_size;
    policy_evals_ += static_cast<std::int64_t>(policy_req_.size());
    value_evals_ += static_cast<std::int64_t>(value_req_.size());
    for (std::size_t i = 0; i < value_req_.size(); ++i) {
        const auto [t, n] = value_req_[i];
        const Tree& tree = trees_[static_cast<std::size_t>(t)];
        Node& node = trees_[static_cast<std::size_t>(t)].nodes[static_cast<std::size_t>(n)];
        const bool turned = cfg_.mover_view && node.game.current_player() != tree.seat;   // read for the other seat
        node.value = turned ? 1.0 - static_cast<double>(win[i]) : static_cast<double>(win[i]);
        node.stage = Stage::valued;
    }
    std::uint8_t ids[catan::ACTIONS];
    for (std::size_t i = 0; i < policy_req_.size(); ++i) {
        const auto [t, n] = policy_req_[i];
        Tree& tree = trees_[static_cast<std::size_t>(t)];
        const float* row = logp + i * ms;
        const int count = tree.nodes[static_cast<std::size_t>(n)].game.legal(ids);
        std::vector<std::pair<float, int>> ranked;   // (log-probability, fast id)
        ranked.reserve(static_cast<std::size_t>(count));
        for (int k = 0; k < count; ++k) {
            const int flat = tree.nodes[static_cast<std::size_t>(n)].game.flat_index(ids[k]);
            ranked.push_back({flat >= 0 ? row[flat] : -1e30f, ids[k]});
        }
        std::stable_sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        if (tree.nodes[static_cast<std::size_t>(n)].stage == Stage::road) {
            const bool root_road = n == 0;               // the road being decided: every legal one is tried
            const int roads = root_road ? count : std::min(cfg_.roads, count);
            if (!root_road && roads <= 1) {
                Node& node = tree.nodes[static_cast<std::size_t>(n)];
                node.game.act(ranked.front().second);    // the road the actor likes best
                after_road(node);
                continue;
            }
            tree.nodes[static_cast<std::size_t>(n)].stage = Stage::expanded;
            tree.nodes[static_cast<std::size_t>(n)].mover = tree.nodes[static_cast<std::size_t>(n)].game.current_player();
            for (int k = 0; k < roads; ++k) {            // the actor's top few roads, each a new line
                Node child{tree.nodes[static_cast<std::size_t>(n)].game};
                child.parent = n;
                child.depth = tree.nodes[static_cast<std::size_t>(n)].depth;
                child.move = child.game.flat_index(ranked[static_cast<std::size_t>(k)].second);
                child.game.act(ranked[static_cast<std::size_t>(k)].second);
                after_road(child);
                tree.nodes[static_cast<std::size_t>(n)].kids.push_back(static_cast<int>(tree.nodes.size()));
                tree.nodes.push_back(std::move(child));
            }
            continue;
        }
        // A settlement to choose: the actor's top few, each a new line.
        const int depth = tree.nodes[static_cast<std::size_t>(n)].depth;
        const FastGame& cur_g = tree.nodes[static_cast<std::size_t>(n)].game;
        const int placed = cur_g.public_points(0) + cur_g.public_points(1);
        const int keep = std::min(width(tree.seat, depth, placed), static_cast<int>(ranked.size()));
        tree.nodes[static_cast<std::size_t>(n)].stage = Stage::expanded;
        for (int k = 0; k < keep; ++k) {
            Node child{tree.nodes[static_cast<std::size_t>(n)].game};
            child.parent = n;
            child.depth = depth + 1;
            child.move = child.game.flat_index(ranked[static_cast<std::size_t>(k)].second);
            child.game.act(ranked[static_cast<std::size_t>(k)].second);
            child.stage = Stage::road;
            if (child.game.state().phase != catan::PLACE_ROAD || child.game.over()) {
                after_road(child);                        // no road to choose
            } else if (std::uint8_t only[catan::ACTIONS]; child.game.legal(only) == 1) {
                child.game.act(only[0]);                  // one road possible: no need to ask
                after_road(child);
            }
            tree.nodes[static_cast<std::size_t>(n)].kids.push_back(static_cast<int>(tree.nodes.size()));
            tree.nodes.push_back(std::move(child));
        }
    }
}

double FastOpeningSearch::value_of(const Tree& tree, int n) const {
    const Node& node = tree.nodes[static_cast<std::size_t>(n)];
    if (node.kids.empty()) return node.value;
    const bool mine = node.mover == tree.seat;      // the deciding seat takes its best, the opponent its worst
    double best = mine ? -1.0 : 2.0;
    for (int kid : node.kids) {
        const double v = value_of(tree, kid);
        best = mine ? std::max(best, v) : std::min(best, v);
    }
    return best;
}

void FastOpeningSearch::finish() {
    for (std::size_t t = 0; t < trees_.size(); ++t) {
        const Tree& tree = trees_[t];
        auto& seen = considered_[t];
        seen.clear();
        for (int kid : tree.nodes.front().kids) {
            seen.push_back({tree.nodes[static_cast<std::size_t>(kid)].move, value_of(tree, kid)});
        }
        std::stable_sort(seen.begin(), seen.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        root_values_[t] = seen.front().second;
        std::size_t pick = 0;
        if (cfg_.temperature > 0 && seen.size() > 1) {
            double total = 0;
            std::vector<double> weight(seen.size());
            for (std::size_t k = 0; k < seen.size(); ++k) {
                weight[k] = std::exp((seen[k].second - seen.front().second) / cfg_.temperature);
                total += weight[k];
            }
            double draw = uniform(random_) * total;
            for (std::size_t k = 0; k < seen.size(); ++k) {
                pick = k;
                draw -= weight[k];
                if (draw <= 0) break;
            }
        }
        choices_[t] = seen[pick].first;
    }
    finished_ = true;
}

void FastOpeningSearch::targets(float* out) const {
    const std::size_t ms = FastLayout::get().flat_size;
    std::fill(out, out + considered_.size() * ms, 0.0f);
    for (std::size_t t = 0; t < considered_.size(); ++t) {
        const auto& seen = considered_[t];
        if (seen.empty()) continue;
        if (cfg_.temperature <= 0) {
            out[t * ms + static_cast<std::size_t>(seen.front().first)] = 1.0f;
            continue;
        }
        double total = 0;
        for (const auto& [move, value] : seen) total += std::exp((value - seen.front().second) / cfg_.temperature);
        for (const auto& [move, value] : seen) {
            out[t * ms + static_cast<std::size_t>(move)] =
                static_cast<float>(std::exp((value - seen.front().second) / cfg_.temperature) / total);
        }
    }
}

}  // namespace cppanatron
