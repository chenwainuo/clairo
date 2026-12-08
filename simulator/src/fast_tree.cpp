#include <stdexcept>
#include "cppanatron/fast_tree.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "cppanatron/graph_obs.hpp"
#include "cppanatron/parallel.hpp"

namespace cppanatron {
namespace {

double uniform(catan::Rng& rng) { return static_cast<double>(rng.next() >> 11) * 0x1.0p-53; }

template <class T>
auto& at(T& v, int i) { return v[static_cast<std::size_t>(i)]; }

constexpr double kIllegal = -1e6;   // log-probabilities below this are moves the network was not offered

}  // namespace

FastTreeSearch::FastTreeSearch(FastTreeConfig config, std::uint64_t seed) : cfg_(config), random_(seed) {}

// The opponent's hidden development cards dealt afresh from what `seat` has not seen (as FastDeepSearch).
void FastTreeSearch::deal(FastGame& world, int seat, const std::array<double, 5>* guess) {
    const int opp = 1 - seat;
    const auto held = world.development_cards(opp);
    const auto deck = world.development_deck();
    const int count = std::accumulate(held.begin(), held.end(), 0);
    if (count == 0) return;
    std::array<int, 5> pool{};
    std::array<double, 5> weight{};
    for (std::size_t c = 0; c < 5; ++c) {
        pool[c] = held[c] + deck[c];
        weight[c] = guess ? std::max(0.05, (*guess)[c]) / std::max(1, pool[c]) : 1.0;
    }
    const int cap = std::max(0, world.target() - 1 - world.public_points(opp));
    const int non_vp = pool[0] + pool[1] + pool[2] + pool[3];
    std::array<int, 5> hand{};
    bool ok = false;
    for (int attempt = 0; attempt < 100; ++attempt) {
        hand.fill(0);
        std::array<int, 5> left = pool;
        if (cap == 0 && non_vp >= count) left[4] = 0;
        for (int k = 0; k < count; ++k) {
            double total = 0;
            for (std::size_t c = 0; c < 5; ++c) total += left[c] * weight[c];
            const double u = uniform(random_) * total;
            double acc = 0;
            std::size_t pick = 0;
            for (std::size_t c = 0; c < 5; ++c) {
                if (left[c] == 0) continue;
                pick = c;
                acc += left[c] * weight[c];
                if (u < acc) break;
            }
            ++hand[pick];
            --left[pick];
        }
        if (hand[4] <= cap) {
            ok = true;
            break;
        }
    }
    if (!ok && non_vp + cap >= count) {
        hand.fill(0);
        std::array<int, 5> left = pool;
        if (cap == 0) left[4] = 0;
        for (int k = 0; k < count; ++k) {
            if (hand[4] >= cap) left[4] = 0;
            double total = 0;
            for (std::size_t c = 0; c < 5; ++c) total += left[c] * weight[c];
            const double u = uniform(random_) * total;
            double acc = 0;
            std::size_t pick = 0;
            for (std::size_t c = 0; c < 5; ++c) {
                if (left[c] == 0) continue;
                pick = c;
                acc += left[c] * weight[c];
                if (u < acc) break;
            }
            ++hand[pick];
            --left[pick];
        }
    }
    world.set_development_cards(opp, hand);
}

// Play forced moves to a decision, a chance event or the end, and add the node there.
int FastTreeSearch::make_node(Root& r, FastGame start) {
    Node n(std::move(start));
    FastGame& game = n.game;
    std::uint8_t ids[catan::ACTIONS];
    for (int guard = 0;; ++guard) {
        if (game.winner() >= 0) {
            n.kind = 2;
            n.value = game.winner() == r.seat ? 1.0 : 0.0;
            n.judged = true;
            break;
        }
        if (game.over() || guard > 256) {   // the turn cap: an even game
            n.kind = 2;
            n.value = 0.5;
            n.judged = true;
            break;
        }
        if (game.chance_pending()) {
            n.kind = 1;
            std::uint32_t w[11];
            const int slots = game.chance_weights(w);
            double total = 0;
            for (int k = 0; k < slots; ++k) total += w[k];
            for (int k = 0; k < slots; ++k) {
                if (!w[k]) continue;
                n.moves.push_back(k);
                n.prior.push_back(w[k] / total);
            }
            break;
        }
        const int count = game.legal(ids);
        if (count != 1) {
            n.kind = 0;
            for (int k = 0; k < count; ++k) {
                n.moves.push_back(ids[k]);
                n.flats.push_back(game.flat_index(ids[k]));
            }
            break;
        }
        game.act(ids[0]);
        ++r.positions;
    }
    n.mover = game.current_player();
    n.kids.assign(n.moves.size(), -1);
    r.nodes.push_back(std::move(n));
    return static_cast<int>(r.nodes.size()) - 1;
}

// For a decision: each move's suggestion plus what the values found add (for the seat deciding).
// A move not tried yet gets the node's own value mixed with what the tried moves found.
std::vector<double> FastTreeSearch::scores(const Root& r, const Node& n) const {
    const std::size_t m = n.moves.size();
    const bool mine = n.mover == r.seat;
    std::vector<double> q(m, 0.0);
    std::vector<int> visits(m, 0);
    int most = 0, sum = 0;
    for (std::size_t i = 0; i < m; ++i) {
        if (n.kids[i] < 0) continue;
        const Node& k = r.nodes[static_cast<std::size_t>(n.kids[i])];
        visits[i] = k.visits + k.out;
        most = std::max(most, visits[i]);
        if (k.visits > 0) {
            q[i] = mine ? k.q() : 1.0 - k.q();
            sum += k.visits;
        } else {
            visits[i] = 0;   // only simulations still out: not yet a value
        }
    }
    const double own = mine ? n.value : 1.0 - n.value;
    double mixed = own;
    if (sum > 0) {
        const double top = *std::max_element(n.prior.begin(), n.prior.end());
        double share = 0, weighted = 0;
        for (std::size_t i = 0; i < m; ++i) {
            if (visits[i] == 0) continue;
            const double p = std::exp(n.prior[i] - top);
            share += p;
            weighted += p * q[i];
        }
        mixed = (own + sum * weighted / std::max(share, 1e-12)) / (1.0 + sum);
    }
    std::vector<double> out(m);
    const double sigma = (cfg_.c_visit + most) * cfg_.c_scale;
    for (std::size_t i = 0; i < m; ++i) out[i] = n.prior[i] + sigma * (visits[i] > 0 ? q[i] : mixed);
    return out;
}

int FastTreeSearch::pick(const Root& r, const Node& n) const {
    const std::size_t m = n.moves.size();
    std::vector<double> seen(m, 0.0);
    double total = 0;
    for (std::size_t i = 0; i < m; ++i) {
        if (n.kids[i] < 0) continue;
        const Node& k = r.nodes[static_cast<std::size_t>(n.kids[i])];
        seen[i] = k.visits + k.out;
        total += seen[i];
    }
    std::vector<double> want;
    if (n.kind == 1) {
        want = n.prior;
    } else {
        want = scores(r, n);
        const double top = *std::max_element(want.begin(), want.end());
        double z = 0;
        for (double& w : want) z += (w = std::exp(w - top));
        for (double& w : want) w /= z;
    }
    int best = 0;
    double best_gap = -1e300;
    for (std::size_t i = 0; i < m; ++i) {
        const double gap = want[i] - seen[i] / (total + 1.0);
        if (gap > best_gap) {
            best_gap = gap;
            best = static_cast<int>(i);
        }
    }
    return best;
}

// One simulation of root `ri` through root move `first`, as far as the first new or waiting position.
// Touches only root `ri`, so roots can run on separate threads.
void FastTreeSearch::descend(int ri, int first) {
    Root& r = at(roots_, ri);
    Sim s{ri, {0}};
    int node = 0, move = first;
    while (true) {
        Node& n = at(r.nodes, node);
        int kid = at(n.kids, move);
        if (kid < 0) {
            FastGame g = n.game;
            if (n.kind == 1) {
                g.resolve(at(n.moves, move));
            } else {
                g.act(at(n.moves, move));
            }
            ++r.positions;
            kid = make_node(r, std::move(g));       // may move r.nodes: re-read below
            at(at(r.nodes, node).kids, move) = kid;
            s.path.push_back(kid);
            const Node& leaf = at(r.nodes, kid);
            if (!leaf.judged) {
                if (leaf.kind == 0) r.preq.push_back(kid);
                r.vreq.push_back(kid);
            }
            break;
        }
        s.path.push_back(kid);
        const Node& k = at(r.nodes, kid);
        if (k.kind == 2 || !k.judged) break;        // finished, or new and still waiting for the networks
        node = kid;
        move = pick(r, k);
    }
    for (int id : s.path) ++at(r.nodes, id).out;
    r.sims.push_back(std::move(s));
    ++r.simulations;
}

void FastTreeSearch::backup(Sim& s) {
    Root& r = at(roots_, s.root);
    const double v = at(r.nodes, s.path.back()).value;
    for (int id : s.path) {
        Node& n = at(r.nodes, id);
        --n.out;
        ++n.visits;
        n.total += v;
    }
}

// The next wave: up to `wave` simulations for every survivor of every unfinished root.
void FastTreeSearch::wave() {
    parallel_for(static_cast<int>(roots_.size()), cfg_.threads, [&](int ri) {
        Root& r = at(roots_, ri);
        if (r.done) return;
        const int left = at(r.plan, r.phase) - r.given;
        const int now = std::min(left, std::max(1, cfg_.wave));
        const std::vector<int> alive = r.alive;
        for (int k = 0; k < now; ++k) {
            for (int first : alive) descend(ri, first);
        }
        r.given += now;
    });
}

void FastTreeSearch::gather() {
    policy_req_.clear();
    value_req_.clear();
    policy_at_.clear();
    for (int ri = 0; ri < static_cast<int>(roots_.size()); ++ri) {
        Root& r = at(roots_, ri);
        // a root's policy requests are among its value requests, in the same order
        std::size_t v = 0;
        const int base = static_cast<int>(value_req_.size());
        for (int id : r.preq) {
            while (v < r.vreq.size() && r.vreq[v] != id) ++v;
            policy_at_.push_back(v < r.vreq.size() ? base + static_cast<int>(v) : -1);
            policy_req_.push_back({ri, id});
        }
        for (int id : r.vreq) value_req_.push_back({ri, id});
        r.preq.clear();
        r.vreq.clear();
    }
}

void FastTreeSearch::settle(int ri) {
    Root& r = at(roots_, ri);
    for (Sim& s : r.sims) backup(s);
    r.sims.clear();
    if (!r.done && !r.plan.empty() && r.given >= at(r.plan, r.phase)) {
        end_round(r);
        if (r.done) finish(ri);
    }
}

void FastTreeSearch::end_round(Root& r) {
    const Node& root = at(r.nodes, 0);
    const std::vector<double> s = scores(r, root);
    std::stable_sort(r.alive.begin(), r.alive.end(), [&](int a, int b) { return at(s, a) > at(s, b); });
    ++r.phase;
    r.given = 0;
    if (r.phase < static_cast<int>(r.plan.size())) {
        const std::size_t keep = std::max<std::size_t>(2, (r.alive.size() + 1) / 2);
        if (r.alive.size() > keep) r.alive.resize(keep);
    } else {
        r.done = true;
    }
}

void FastTreeSearch::finish(int ri) {
    Root& r = at(roots_, ri);
    const Node& root = at(r.nodes, 0);
    r.compared.clear();
    if (r.alive.empty()) return;
    const int best = r.alive.front();
    at(choices_, ri) = at(root.flats, best);
    const int kid = at(root.kids, best);
    at(root_values_, ri) = kid >= 0 && at(r.nodes, kid).visits > 0 ? at(r.nodes, kid).q() : root.value;
    for (std::size_t i = 0; i < root.kids.size(); ++i) {
        const int k = root.kids[i];
        if (k >= 0 && at(r.nodes, k).visits > 0) r.compared.push_back({root.flats[i], at(r.nodes, k).q()});
    }
}

void FastTreeSearch::start(const std::vector<FastGame>& roots, const std::vector<std::array<double, 5>>& guess) {
    for (const Root& r : roots_) {
        positions_ += r.positions;
        simulations_ += r.simulations;
    }
    roots_.clear();
    policy_req_.clear();
    value_req_.clear();
    choices_.assign(roots.size(), -1);
    root_values_.assign(roots.size(), 0.5);
    judged_roots_ = false;
    for (std::size_t i = 0; i < roots.size(); ++i) {
        roots_.emplace_back();
        Root& r = roots_.back();
        r.seat = roots[i].current_player();
        FastGame world = roots[i];
        deal(world, r.seat, i < guess.size() ? &guess[i] : nullptr);
        make_node(r, std::move(world));
        const Node& n = r.nodes.front();
        if (n.kind != 0 || n.moves.empty()) {
            r.done = true;
        } else if (n.moves.size() == 1) {
            r.done = true;
            choices_[i] = n.flats.front();
        }
    }
}

std::pair<int, int> FastTreeSearch::next() {
    if (!policy_req_.empty() || !value_req_.empty()) {
        return {static_cast<int>(policy_req_.size()), static_cast<int>(value_req_.size())};
    }
    if (!judged_roots_) {
        for (Root& r : roots_) {
            if (!r.done) {
                r.preq.push_back(0);
                r.vreq.push_back(0);
            }
        }
        gather();
        if (!policy_req_.empty()) return {static_cast<int>(policy_req_.size()), static_cast<int>(value_req_.size())};
        judged_roots_ = true;
    }
    while (true) {
        bool any = false;
        for (const Root& r : roots_) any = any || !r.done;
        if (!any) return {0, 0};
        wave();
        gather();
        if (!policy_req_.empty() || !value_req_.empty()) {
            return {static_cast<int>(policy_req_.size()), static_cast<int>(value_req_.size())};
        }
        // every simulation of this wave ended at a finished game: settle it now
        parallel_for(static_cast<int>(roots_.size()), cfg_.threads, [&](int ri) { settle(ri); });
    }
}

void FastTreeSearch::encode(float* tiles, float* nodes, float* edges, float* players, float* global,
                            std::uint8_t* mask, float* v_tiles, float* v_nodes, float* v_edges,
                            float* v_players, float* v_global, float* v_oracle) const {
    const std::size_t ms = FastLayout::get().flat_size;
    const ObsShape shape = obs_shape(cfg_.observation);
    const auto tile_row = static_cast<std::size_t>(19 * shape.tile), node_row = static_cast<std::size_t>(54 * shape.node);
    const auto edge_row = static_cast<std::size_t>(72 * shape.edge), player_row = static_cast<std::size_t>(2 * shape.player);
    const auto global_row = static_cast<std::size_t>(shape.global);
    parallel_for(static_cast<int>(policy_req_.size()), cfg_.threads, [&](int k) {
        const auto i = static_cast<std::size_t>(k);
        const auto [ri, id] = policy_req_[i];
        const FastGame& g = roots_[static_cast<std::size_t>(ri)].nodes[static_cast<std::size_t>(id)].game;
        g.encode(g.current_player(), tiles + i * tile_row, nodes + i * node_row, edges + i * edge_row,
                 players + i * player_row, global + i * global_row, mask + i * ms, cfg_.observation);
    });
    parallel_for(static_cast<int>(value_req_.size()), cfg_.threads, [&](int k) {
        const auto i = static_cast<std::size_t>(k);
        const auto [ri, id] = value_req_[i];
        const FastGame& g = roots_[static_cast<std::size_t>(ri)].nodes[static_cast<std::size_t>(id)].game;
        g.encode(g.current_player(), v_tiles + i * tile_row, v_nodes + i * node_row, v_edges + i * edge_row,
                 v_players + i * player_row, v_global + i * global_row, nullptr, cfg_.observation);
        g.encode_oracle(g.current_player(), v_oracle + i * static_cast<std::size_t>(GraphObsSpec::kOracleFeatures));
    });
}

void FastTreeSearch::encode_joint(float* tiles, float* nodes, float* edges, float* players, float* global,
                                  std::uint8_t* mask) const {
    const std::size_t ms = FastLayout::get().flat_size;
    const ObsShape shape = obs_shape(cfg_.observation);
    const auto tile_row = static_cast<std::size_t>(19 * shape.tile), node_row = static_cast<std::size_t>(54 * shape.node);
    const auto edge_row = static_cast<std::size_t>(72 * shape.edge), player_row = static_cast<std::size_t>(2 * shape.player);
    const auto global_row = static_cast<std::size_t>(shape.global);
    parallel_for(static_cast<int>(value_req_.size()), cfg_.threads, [&](int k) {
        const auto i = static_cast<std::size_t>(k);
        const auto [ri, id] = value_req_[i];
        const FastGame& g = roots_[static_cast<std::size_t>(ri)].nodes[static_cast<std::size_t>(id)].game;
        g.encode(g.current_player(), tiles + i * tile_row, nodes + i * node_row, edges + i * edge_row,
                 players + i * player_row, global + i * global_row, mask + i * ms, cfg_.observation);
    });
}

void FastTreeSearch::feed(const float* logp, const float* win) { feed_rows(logp, win, false); }

void FastTreeSearch::feed_joint(const float* logp, const float* win) {
    for (int at_row : policy_at_) {
        if (at_row < 0) throw std::logic_error("a policy request without its value request");
    }
    feed_rows(logp, win, true);
}

void FastTreeSearch::feed_rows(const float* logp, const float* win, bool joint) {
    const std::size_t ms = FastLayout::get().flat_size;
    policy_evals_ += static_cast<std::int64_t>(policy_req_.size());
    value_evals_ += static_cast<std::int64_t>(value_req_.size());
    parallel_for(static_cast<int>(policy_req_.size()), cfg_.threads, [&](int k) {
        const auto i = static_cast<std::size_t>(k);
        const auto [ri, id] = policy_req_[i];
        Node& n = at(at(roots_, ri).nodes, id);
        const float* row = logp + (joint ? static_cast<std::size_t>(policy_at_[i]) : i) * ms;
        std::vector<int> moves, flats;
        std::vector<double> prior;
        for (std::size_t k = 0; k < n.moves.size(); ++k) {
            const double lp = row[n.flats[k]];
            if (lp < kIllegal) continue;      // of two slots of one move only the better is offered
            moves.push_back(n.moves[k]);
            flats.push_back(n.flats[k]);
            prior.push_back(lp);
        }
        if (moves.empty()) return;            // keep every move, evenly
        n.moves = std::move(moves);
        n.flats = std::move(flats);
        n.prior = std::move(prior);
        n.kids.assign(n.moves.size(), -1);
    });
    for (std::size_t i = 0; i < value_req_.size(); ++i) {
        const auto [ri, id] = value_req_[i];
        Root& r = at(roots_, ri);
        Node& n = at(r.nodes, id);
        if (n.prior.empty()) n.prior.assign(n.moves.size(), 0.0);
        n.value = n.mover == r.seat ? win[i] : 1.0 - win[i];
        n.judged = true;
        if (id == 0) {                        // a root: its own judgement is one visit
            n.visits = 1;
            n.total = n.value;
        }
    }
    policy_req_.clear();
    value_req_.clear();
    if (!judged_roots_) {
        judged_roots_ = true;
        for (int ri = 0; ri < static_cast<int>(roots_.size()); ++ri) {
            Root& r = at(roots_, ri);
            if (r.done) continue;
            const Node& root = r.nodes.front();
            std::vector<int> order(root.moves.size());
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return at(root.prior, a) > at(root.prior, b); });
            if (static_cast<int>(order.size()) > cfg_.considered) order.resize(static_cast<std::size_t>(std::max(1, cfg_.considered)));
            r.alive = order;
            if (order.size() == 1) {
                r.done = true;
                finish(ri);
                continue;
            }
            const int rounds = static_cast<int>(std::ceil(std::log2(static_cast<double>(order.size()))));
            int alive = static_cast<int>(order.size());
            for (int k = 0; k < rounds; ++k) {
                r.plan.push_back(std::max(1, cfg_.sims / (rounds * alive)));
                alive = std::max(2, (alive + 1) / 2);
            }
        }
        return;
    }
    parallel_for(static_cast<int>(roots_.size()), cfg_.threads, [&](int ri) { settle(ri); });
}

std::vector<std::pair<int, double>> FastTreeSearch::root_policy(int i) const {
    std::vector<std::pair<int, double>> out;
    if (i < 0 || i >= static_cast<int>(roots_.size())) return out;
    const Root& r = roots_[static_cast<std::size_t>(i)];
    if (r.plan.empty() || r.nodes.empty()) return out;
    const Node& root = r.nodes.front();
    std::vector<double> s = scores(r, root);
    const double top = *std::max_element(s.begin(), s.end());
    double z = 0;
    for (double& x : s) z += (x = std::exp(x - top));
    for (std::size_t k = 0; k < s.size(); ++k) out.push_back({root.flats[k], s[k] / z});
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    return out;
}

std::int64_t FastTreeSearch::positions() const {
    std::int64_t n = positions_;
    for (const Root& r : roots_) n += r.positions;
    return n;
}

std::vector<std::vector<int>> FastTreeSearch::shape(int i) const {
    const Root& r = at(roots_, i);
    std::vector<std::vector<int>> out;
    if (r.nodes.empty()) return out;
    const int turn0 = r.nodes.front().game.num_turns();
    std::vector<std::array<int, 3>> todo{{0, 0, 0}};       // node, decisions above, chance events above
    while (!todo.empty()) {
        auto [id, decisions, chances] = todo.back();
        todo.pop_back();
        const Node& n = at(r.nodes, id);
        bool leaf = true;
        for (int kid : n.kids) {
            if (kid < 0) continue;
            leaf = false;
            todo.push_back({kid, decisions + (n.kind == 0 ? 1 : 0), chances + (n.kind == 1 ? 1 : 0)});
        }
        out.push_back({decisions, chances, n.game.num_turns() - turn0, n.visits, leaf ? 1 : 0});
    }
    return out;
}

std::int64_t FastTreeSearch::simulations() const {
    std::int64_t n = simulations_;
    for (const Root& r : roots_) n += r.simulations;
    return n;
}

std::vector<std::pair<int, double>> FastTreeSearch::root_moves(int i) const {
    if (i < 0 || i >= static_cast<int>(roots_.size())) return {};
    return roots_[static_cast<std::size_t>(i)].compared;
}

}  // namespace cppanatron

namespace cppanatron {
std::vector<std::pair<const FastGame*, int>> FastTreeSearch::value_positions() const {
    std::vector<std::pair<const FastGame*, int>> out;
    out.reserve(value_req_.size());
    for (const auto& [ri, id] : value_req_) {
        const FastGame& g = roots_[static_cast<std::size_t>(ri)].nodes[static_cast<std::size_t>(id)].game;
        out.emplace_back(&g, g.current_player());
    }
    return out;
}
}  // namespace cppanatron
