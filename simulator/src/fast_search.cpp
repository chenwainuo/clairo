#include "cppanatron/fast_search.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

#include "cppanatron/graph_obs.hpp"

namespace cppanatron {
namespace {

double uniform(catan::Rng& rng) { return static_cast<double>(rng.next() >> 11) * 0x1.0p-53; }



}  // namespace

FastTurnSearch::FastTurnSearch(FastSearchConfig config, std::uint64_t seed, int threads)
    : cfg_(config), random_(seed), threads_(std::max(1, threads)) {}

std::uint64_t FastTurnSearch::key(const FastGame& g) {
    catan::State s = g.state();
    s.steps = 0;
    const auto* bytes = reinterpret_cast<const unsigned char*>(&s);
    std::uint64_t h = 1469598103934665603ULL;
    for (std::size_t i = 0; i < sizeof(s); ++i) {
        h ^= bytes[i];
        h *= 1099511628211ULL;
    }
    return h;
}

void FastTurnSearch::start(const std::vector<FastGame>& roots) {
    trees_.clear();
    terms_.clear();
    term_games_.clear();
    rollouts_.clear();
    choices_.assign(roots.size(), -1);
    root_values_.assign(roots.size(), 0.5);
    depth_ = 0;
    for (const FastGame& real : roots) {
        Tree t;
        t.seat = real.current_player();
        FastGame world = real;
        // Deal the opponent's hidden cards afresh from what this seat has not seen.
        const int opp = 1 - t.seat;
        const auto held = world.development_cards(opp);
        const auto deck = world.development_deck();
        const int count = std::accumulate(held.begin(), held.end(), 0);
        if (count > 0) {
            std::vector<int> pool;
            for (int c = 0; c < 5; ++c) {
                for (int k = 0; k < held[static_cast<std::size_t>(c)] + deck[static_cast<std::size_t>(c)]; ++k) pool.push_back(c);
            }
            const int cap = world.target() - 1 - world.public_points(opp);
            std::array<int, 5> hand{};
            for (int attempt = 0; attempt < 100; ++attempt) {
                hand.fill(0);
                std::vector<int> bag = pool;
                for (int k = 0; k < count; ++k) {
                    const auto j = static_cast<std::size_t>(random_.below(static_cast<std::uint32_t>(bag.size())));
                    ++hand[static_cast<std::size_t>(bag[j])];
                    bag[j] = bag.back();
                    bag.pop_back();
                }
                if (hand[4] <= cap) break;
            }
            world.set_development_cards(opp, hand);
        }
        t.nodes.push_back(Node{world, 0.0, {}, false, false, 0.0});
        t.root = 0;
        std::uint8_t ids[catan::ACTIONS];
        if (world.over() || world.chance_pending() || world.legal(ids) == 0) {
            t.leaves.push_back(0);
        } else {
            t.frontier.push_back(0);
        }
        trees_.push_back(std::move(t));
    }
    phase_ = Phase::plan;
}

void FastTurnSearch::expand_plan(Tree& t, int node_id, const float* lp) {
    std::uint8_t ids[catan::ACTIONS];
    const FastGame parent = t.nodes[static_cast<std::size_t>(node_id)].game;
    const double parent_logp = t.nodes[static_cast<std::size_t>(node_id)].logp;
    const int n = parent.legal(ids);
    std::vector<std::pair<float, int>> scored;  // (log prob, fast id)
    for (int i = 0; i < n; ++i) {
        const int idx = parent.flat_index(ids[i]);
        scored.push_back({idx >= 0 ? lp[idx] : -1e9f, ids[i]});
    }
    std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    const float floor = scored.empty() ? 0.0f : scored[0].first + static_cast<float>(std::log(cfg_.pmin));
    std::vector<Child> kids;
    for (std::size_t j = 0; j < scored.size() && static_cast<int>(j) < cfg_.topk; ++j) {
        if (j > 0 && scored[j].first < floor) break;
        const int id = scored[j].second;
        Child c;
        c.flat = parent.flat_index(id);
        c.lp = scored[j].first;
        FastGame g = parent;
        g.act(id);
        ++positions_;
        const double logp = parent_logp + c.lp;
        if (g.chance_pending()) {
            std::uint32_t w[11];
            const int slots = g.chance_weights(w);
            double total = 0;
            for (int k = 0; k < slots; ++k) total += w[k];
            c.kind = 2;
            for (int k = 0; k < slots; ++k) {
                if (!w[k]) continue;
                FastGame o = g;
                o.resolve(k);
                ++positions_;
                t.nodes.push_back(Node{o, logp, {}, false, false, 0.0});
                const int id2 = static_cast<int>(t.nodes.size()) - 1;
                t.leaves.push_back(id2);
                c.outcomes.push_back({w[k] / total, id2});
            }
        } else if (g.winner() >= 0) {
            c.kind = 0;
            c.terminal = g.winner() == t.seat ? 1.0 : 0.0;
        } else {
            c.kind = 1;
            const std::uint64_t k = key(g);
            const auto it = t.seen.find(k);
            if (it != t.seen.end()) {
                c.node = it->second;
                Node& old = t.nodes[static_cast<std::size_t>(c.node)];
                old.logp = std::max(old.logp, logp);
            } else {
                std::uint8_t next[catan::ACTIONS];
                const bool decision = !g.over() && g.current_player() == t.seat && g.legal(next) > 1;
                t.nodes.push_back(Node{g, logp, {}, false, false, 0.0});
                c.node = static_cast<int>(t.nodes.size()) - 1;
                t.seen.emplace(k, c.node);
                if (decision && depth_ + 1 < cfg_.depth) {
                    t.fresh.push_back(c.node);
                } else {
                    t.leaves.push_back(c.node);
                }
            }
        }
        kids.push_back(std::move(c));
    }
    Node& node = t.nodes[static_cast<std::size_t>(node_id)];
    node.kids = std::move(kids);
    node.expanded = true;
}

double FastTurnSearch::child_value(const Tree& t, const Child& c) const {
    if (c.kind == 0) return c.terminal;
    if (c.kind == 2) {
        double v = 0;
        for (const auto& [p, id] : c.outcomes) v += p * t.nodes[static_cast<std::size_t>(id)].value;
        return v;
    }
    return t.nodes[static_cast<std::size_t>(c.node)].value;
}

double FastTurnSearch::node_value(Tree& t, int id) {
    Node& node = t.nodes[static_cast<std::size_t>(id)];
    if (node.has_value) return node.value;
    double best = 0.0;
    bool any = false;
    for (Child& c : node.kids) {
        if (c.kind == 1) node_value(t, c.node);
        for (auto& [p, o] : c.outcomes) node_value(t, o);
        const double v = child_value(t, c);
        if (!any || v > best) best = v;
        any = true;
    }
    Node& again = t.nodes[static_cast<std::size_t>(id)];
    again.value = any ? best : 0.5;
    again.has_value = true;
    return again.value;
}

void FastTurnSearch::start_leaves() {
    terms_.clear();
    term_games_.clear();
    for (int ti = 0; ti < static_cast<int>(trees_.size()); ++ti) {
        Tree& t = trees_[static_cast<std::size_t>(ti)];
        for (int id : t.frontier) t.leaves.push_back(id);  // depth cap
        t.frontier.clear();
        std::sort(t.leaves.begin(), t.leaves.end());
        t.leaves.erase(std::unique(t.leaves.begin(), t.leaves.end()), t.leaves.end());
        for (int id : t.leaves) {
            Node& node = t.nodes[static_cast<std::size_t>(id)];
            node.has_value = true;
            node.value = 0.0;
            // Play forced moves, expand the first forced chance exactly, stop at real decisions.
            struct Item { double w; FastGame g; int chance_left; };
            std::vector<Item> stack{{1.0, node.game, 1}};
            while (!stack.empty()) {
                Item it = std::move(stack.back());
                stack.pop_back();
                for (int guard = 0; guard < 64; ++guard) {
                    if (it.g.winner() >= 0) {
                        node.value += it.w * (it.g.winner() == t.seat ? 1.0 : 0.0);
                        break;
                    }
                    if (it.g.over()) {  // turn cap: an even game
                        node.value += it.w * 0.5;
                        break;
                    }
                    if (it.g.chance_pending()) {
                        if (it.chance_left == 0) {
                            terms_.push_back({ti, id, it.w, it.g.current_player(), it.g.current_player() != t.seat});
                            term_games_.push_back(it.g);
                            break;
                        }
                        std::uint32_t w[11];
                        const int slots = it.g.chance_weights(w);
                        double total = 0;
                        for (int k = 0; k < slots; ++k) total += w[k];
                        for (int k = 0; k < slots; ++k) {
                            if (!w[k]) continue;
                            FastGame o = it.g;
                            o.resolve(k);
                            ++positions_;
                            stack.push_back({it.w * w[k] / total, std::move(o), it.chance_left - 1});
                        }
                        break;
                    }
                    std::uint8_t ids[catan::ACTIONS];
                    if (it.g.legal(ids) != 1) {
                        terms_.push_back({ti, id, it.w, it.g.current_player(), it.g.current_player() != t.seat});
                        term_games_.push_back(it.g);
                        break;
                    }
                    it.g.act(ids[0]);
                    ++positions_;
                }
            }
        }
    }
    phase_ = Phase::leaves;
}

void FastTurnSearch::finish_leaves() {
    for (Tree& t : trees_) node_value(t, t.root);
}

void FastTurnSearch::start_rollouts() {
    rollouts_.clear();
    for (int ti = 0; ti < static_cast<int>(trees_.size()); ++ti) {
        Tree& t = trees_[static_cast<std::size_t>(ti)];
        const Node& root = t.nodes[static_cast<std::size_t>(t.root)];
        if (root.kids.empty()) continue;
        std::vector<std::pair<double, int>> q;  // (value, kid)
        for (int k = 0; k < static_cast<int>(root.kids.size()); ++k) {
            q.push_back({child_value(t, root.kids[static_cast<std::size_t>(k)]), k});
        }
        std::sort(q.begin(), q.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        std::vector<int> finalists;
        for (const auto& [v, k] : q) {
            if (static_cast<int>(finalists.size()) >= cfg_.finalists || v < q[0].first - cfg_.gap) break;
            finalists.push_back(k);
        }
        if (finalists.size() < 2 || cfg_.samples <= 0) continue;
        std::vector<std::uint64_t> seeds;
        for (int s = 0; s < cfg_.samples; ++s) seeds.push_back(random_.next());
        for (int k : finalists) {
            for (std::uint64_t seed : seeds) {
                Rollout r{ti, k, root.game, catan::Rng(seed), 0, false, 0.0, -1, false};
                // Follow the best line from this first move to where it stops (chance by this sample).
                const Child* c = &root.kids[static_cast<std::size_t>(k)];
                while (true) {
                    if (c->kind == 0) {
                        r.done = true;
                        r.value = c->terminal;
                        break;
                    }
                    int id = c->node;
                    if (c->kind == 2) {
                        double u = uniform(r.random), acc = 0;
                        id = c->outcomes.back().second;
                        for (const auto& [p, o] : c->outcomes) {
                            acc += p;
                            if (u < acc) {
                                id = o;
                                break;
                            }
                        }
                    }
                    const Node& n = t.nodes[static_cast<std::size_t>(id)];
                    if (n.kids.empty()) {
                        r.game = n.game;
                        break;
                    }
                    const Child* best = &n.kids[0];
                    for (const Child& x : n.kids) {
                        if (child_value(t, x) > child_value(t, *best)) best = &x;
                    }
                    c = best;
                }
                r.stop_turn = r.game.num_turns() + cfg_.turns;
                rollouts_.push_back(std::move(r));
            }
        }
    }
    phase_ = Phase::rollouts;
}

void FastTurnSearch::advance_rollout(Rollout& r) {
    const int seat = trees_[static_cast<std::size_t>(r.tree)].seat;
    std::uint8_t ids[catan::ACTIONS];
    while (!r.done) {
        FastGame& g = r.game;
        if (g.winner() >= 0) {
            r.done = true;
            r.value = g.winner() == seat ? 1.0 : 0.0;
            return;
        }
        if (g.over()) {
            r.done = true;
            r.value = 0.5;
            return;
        }
        if (g.chance_pending()) {
            g.resolve(g.sample_outcome(r.random));
            ++positions_;
            continue;
        }
        const int n = g.legal(ids);
        if (n == 1) {
            g.act(ids[0]);
            ++positions_;
            continue;
        }
        r.wants_value = g.num_turns() >= r.stop_turn;
        return;  // needs the actor (or, at the stop, the critic)
    }
}

void FastTurnSearch::finish() {
    for (int ti = 0; ti < static_cast<int>(trees_.size()); ++ti) {
        Tree& t = trees_[static_cast<std::size_t>(ti)];
        const Node& root = t.nodes[static_cast<std::size_t>(t.root)];
        if (root.kids.empty()) continue;
        std::vector<double> q(root.kids.size());
        for (std::size_t k = 0; k < root.kids.size(); ++k) q[k] = child_value(t, root.kids[k]);
        std::vector<double> sum(root.kids.size(), 0.0);
        std::vector<int> count(root.kids.size(), 0);
        for (const Rollout& r : rollouts_) {
            if (r.tree != ti) continue;
            sum[static_cast<std::size_t>(r.first)] += r.value;
            ++count[static_cast<std::size_t>(r.first)];
        }
        bool rolled = false;
        for (std::size_t k = 0; k < q.size(); ++k) {
            if (count[k] > 0) {
                q[k] = (1.0 - cfg_.blend) * q[k] + cfg_.blend * sum[k] / count[k];
                rolled = true;
            }
        }
        std::size_t best = 0;
        for (std::size_t k = 0; k < q.size(); ++k) {
            const bool eligible = !rolled || count[k] > 0;
            const bool best_eligible = !rolled || count[best] > 0;
            if (eligible && (!best_eligible || q[k] > q[best])) best = k;
        }
        choices_[static_cast<std::size_t>(ti)] = root.kids[best].flat;
        root_values_[static_cast<std::size_t>(ti)] = q[best];
    }
    phase_ = Phase::finished;
}

std::pair<int, int> FastTurnSearch::next() {
    policy_req_.clear();
    value_req_.clear();
    while (true) {
        if (phase_ == Phase::plan) {
            for (int ti = 0; ti < static_cast<int>(trees_.size()); ++ti) {
                for (int id : trees_[static_cast<std::size_t>(ti)].frontier) policy_req_.push_back({ti, id});
            }
            if (!policy_req_.empty()) return {static_cast<int>(policy_req_.size()), 0};
            start_leaves();
            continue;
        }
        if (phase_ == Phase::leaves) {
            for (const FastGame& g : term_games_) {
                value_req_.push_back({&g, 0});
            }
            for (std::size_t i = 0; i < terms_.size(); ++i) value_req_[i].second = terms_[i].view;
            if (!value_req_.empty()) return {0, static_cast<int>(value_req_.size())};
            finish_leaves();
            start_rollouts();
            continue;
        }
        if (phase_ == Phase::rollouts) {
            for (int i = 0; i < static_cast<int>(rollouts_.size()); ++i) {
                Rollout& r = rollouts_[static_cast<std::size_t>(i)];
                if (r.done) continue;
                advance_rollout(r);
                if (r.done) continue;
                if (r.wants_value) {
                    r.request = static_cast<int>(value_req_.size());
                    value_req_.push_back({&r.game, r.game.current_player()});
                } else {
                    r.request = static_cast<int>(policy_req_.size());
                    policy_req_.push_back({-1, i});
                }
            }
            if (!policy_req_.empty() || !value_req_.empty()) {
                return {static_cast<int>(policy_req_.size()), static_cast<int>(value_req_.size())};
            }
            finish();
            continue;
        }
        return {0, 0};
    }
}

void FastTurnSearch::encode(float* tiles, float* nodes, float* edges, float* players, float* global,
                            std::uint8_t* mask, float* v_tiles, float* v_nodes, float* v_edges,
                            float* v_players, float* v_global, float* v_oracle) const {
    const std::size_t ms = FastLayout::get().flat_size;
    const ObsShape shape = obs_shape(cfg_.observation);
    const auto tile_row = static_cast<std::size_t>(19 * shape.tile), node_row = static_cast<std::size_t>(54 * shape.node);
    const auto edge_row = static_cast<std::size_t>(72 * shape.edge), player_row = static_cast<std::size_t>(2 * shape.player);
    const auto global_row = static_cast<std::size_t>(shape.global);
    for (std::size_t i = 0; i < policy_req_.size(); ++i) {
        const auto [ti, id] = policy_req_[i];
        const FastGame& g = ti >= 0 ? trees_[static_cast<std::size_t>(ti)].nodes[static_cast<std::size_t>(id)].game
                                    : rollouts_[static_cast<std::size_t>(id)].game;
        g.encode(g.current_player(), tiles + i * tile_row, nodes + i * node_row, edges + i * edge_row,
                 players + i * player_row, global + i * global_row, mask + i * ms, cfg_.observation);
    }
    for (std::size_t i = 0; i < value_req_.size(); ++i) {
        const auto [g, seat] = value_req_[i];
        g->encode(seat, v_tiles + i * tile_row, v_nodes + i * node_row, v_edges + i * edge_row,
                  v_players + i * player_row, v_global + i * global_row, nullptr, cfg_.observation);
        g->encode_oracle(seat, v_oracle + i * static_cast<std::size_t>(GraphObsSpec::kOracleFeatures));
    }
}

void FastTurnSearch::feed(const float* logp, const float* win) {
    const std::size_t ms = FastLayout::get().flat_size;
    policy_evals_ += static_cast<std::int64_t>(policy_req_.size());
    value_evals_ += static_cast<std::int64_t>(value_req_.size());
    if (phase_ == Phase::plan) {
        for (std::size_t i = 0; i < policy_req_.size(); ++i) {
            const auto [ti, id] = policy_req_[i];
            expand_plan(trees_[static_cast<std::size_t>(ti)], id, logp + i * ms);
        }
        for (Tree& t : trees_) {
            t.frontier.clear();
            std::sort(t.fresh.begin(), t.fresh.end(), [&](int a, int b) {
                return t.nodes[static_cast<std::size_t>(a)].logp > t.nodes[static_cast<std::size_t>(b)].logp;
            });
            for (std::size_t k = 0; k < t.fresh.size(); ++k) {
                (static_cast<int>(k) < cfg_.beam ? t.frontier : t.leaves).push_back(t.fresh[k]);
            }
            t.fresh.clear();
        }
        ++depth_;
        return;
    }
    if (phase_ == Phase::leaves) {
        for (std::size_t i = 0; i < terms_.size(); ++i) {
            const Term& term = terms_[i];
            const double v = term.flip ? 1.0 - win[i] : win[i];
            trees_[static_cast<std::size_t>(term.tree)].nodes[static_cast<std::size_t>(term.node)].value += term.weight * v;
        }
        terms_.clear();
        term_games_.clear();
        finish_leaves();
        start_rollouts();
        return;
    }
    if (phase_ == Phase::rollouts) {
        std::uint8_t ids[catan::ACTIONS];
        for (std::size_t i = 0; i < policy_req_.size(); ++i) {
            Rollout& r = rollouts_[static_cast<std::size_t>(policy_req_[i].second)];
            const float* row = logp + i * ms;
            const int n = r.game.legal(ids);
            int pick = ids[0];
            if (cfg_.greedy) {
                float best = -1e30f;
                for (int k = 0; k < n; ++k) {
                    const int idx = r.game.flat_index(ids[k]);
                    if (idx >= 0 && row[idx] > best) best = row[idx], pick = ids[k];
                }
            } else {
                double total = 0;
                double w[catan::ACTIONS];
                for (int k = 0; k < n; ++k) {
                    const int idx = r.game.flat_index(ids[k]);
                    w[k] = idx >= 0 ? std::exp(static_cast<double>(row[idx])) : 0.0;
                    total += w[k];
                }
                double u = uniform(r.random) * total, acc = 0;
                for (int k = 0; k < n; ++k) {
                    acc += w[k];
                    if (u < acc) {
                        pick = ids[k];
                        break;
                    }
                }
            }
            r.game.act(pick);
            ++positions_;
        }
        const int seat_of = 0;
        (void)seat_of;
        for (Rollout& r : rollouts_) {
            if (r.done || !r.wants_value || r.request < 0) continue;
            const int seat = trees_[static_cast<std::size_t>(r.tree)].seat;
            const double v = win[r.request];
            r.value = r.game.current_player() == seat ? v : 1.0 - v;
            r.done = true;
        }
        for (Rollout& r : rollouts_) r.request = -1;
    }
}

}  // namespace cppanatron
