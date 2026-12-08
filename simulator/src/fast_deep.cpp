#include "cppanatron/fast_deep.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "cppanatron/graph_obs.hpp"
#include "cppanatron/parallel.hpp"

namespace cppanatron {
namespace {

double uniform(catan::Rng& rng) { return static_cast<double>(rng.next() >> 11) * 0x1.0p-53; }

int sample_stratified(const FastGame& g, catan::Rng& stream, int slot, int n) {
    std::uint32_t w[11];
    const int slots = g.chance_weights(w);
    double total = 0.0;
    int last_pos = 0;
    for (int k = 0; k < slots; ++k) {
        if (w[k] > 0) {
            total += static_cast<double>(w[k]);
            last_pos = k;
        }
    }
    if (total <= 0.0) return g.sample_outcome(stream);
    const double u = (static_cast<double>(slot) + uniform(stream)) / static_cast<double>(n);
    const double target = u * total;
    double acc = 0.0;
    for (int k = 0; k < slots; ++k) {
        if (w[k] == 0) continue;
        acc += static_cast<double>(w[k]);
        if (target < acc) return k;
    }
    return last_pos;
}

template <class T>
auto& at(T& v, int i) { return v[static_cast<std::size_t>(i)]; }

FastGame finish_opp_turn(FastGame g, int opp, int opp_turn) {
    std::uint8_t ids[catan::ACTIONS];
    for (int guard = 0; guard < 64; ++guard) {
        if (g.over() || g.chance_pending()) break;
        const int n = g.legal(ids);
        if (n == 1) {
            g.act(ids[0]);
            continue;
        }
        if (g.num_turns() == opp_turn && g.current_player() == opp &&
            g.state().phase == catan::MAIN &&
            std::find(ids, ids + n, static_cast<std::uint8_t>(catan::END_TURN)) != ids + n) {
            g.act(catan::END_TURN);
            continue;
        }
        break;
    }
    return g;
}

int pick_rollout_move(const FastGame& g, const float* row, bool greedy, double temp, catan::Rng& rng) {
    std::uint8_t ids[catan::ACTIONS];
    const int n = g.legal(ids);
    if (n <= 0) return 0;
    int pick = ids[0];
    if (temp > 0.0) {
        double max_lp = -1e30;
        double lps[catan::ACTIONS];
        for (int k = 0; k < n; ++k) {
            const int idx = g.flat_index(ids[k]);
            lps[k] = idx >= 0 ? static_cast<double>(row[idx]) : -1e30;
            if (lps[k] > max_lp) max_lp = lps[k];
        }
        double total = 0.0;
        double w[catan::ACTIONS];
        for (int k = 0; k < n; ++k) {
            const double scaled = (lps[k] - max_lp) / temp;
            w[k] = scaled > -50.0 ? std::exp(scaled) : 0.0;
            total += w[k];
        }
        if (total > 0.0) {
            double u = uniform(rng) * total, acc = 0.0;
            for (int k = 0; k < n; ++k) {
                acc += w[k];
                if (u < acc) {
                    return ids[k];
                }
            }
            return ids[n - 1];
        }
    }
    if (greedy) {
        float best = -1e30f;
        for (int k = 0; k < n; ++k) {
            const int idx = g.flat_index(ids[k]);
            if (idx >= 0 && row[idx] > best) best = row[idx], pick = ids[k];
        }
    } else {
        double total = 0.0;
        double w[catan::ACTIONS];
        for (int k = 0; k < n; ++k) {
            const int idx = g.flat_index(ids[k]);
            w[k] = idx >= 0 ? std::exp(static_cast<double>(row[idx])) : 0.0;
            total += w[k];
        }
        double u = uniform(rng) * total, acc = 0.0;
        for (int k = 0; k < n; ++k) {
            acc += w[k];
            if (u < acc) {
                pick = ids[k];
                break;
            }
        }
    }
    return pick;
}

}  // namespace

FastDeepSearch::FastDeepSearch(FastDeepConfig config, std::uint64_t seed) : cfg_(config), random_(seed) {}

std::uint64_t FastDeepSearch::key(const FastGame& g) {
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

// Deal the opponent's hidden cards afresh from what `seat` has not seen: each unseen card is
// drawn with a weight that follows the guess of the opponent's hand (evenly without one), and
// the opponent is kept short of a win.
void FastDeepSearch::deal(FastGame& world, int seat, const Tree& root, int which) const {
    const int opp = 1 - seat;
    const auto held = world.development_cards(opp);
    const auto deck = world.development_deck();
    const int count = std::accumulate(held.begin(), held.end(), 0);
    if (count == 0) return;
    std::array<int, 5> pool{};
    std::array<double, 5> weight{};
    int pool_total = 0;
    for (std::size_t c = 0; c < 5; ++c) {
        pool[c] = held[c] + deck[c];
        pool_total += pool[c];
    }
    const double alpha = std::clamp(cfg_.guess_alpha, 0.0, 1.0);
    const bool use_guess = root.has_guess && alpha > 0.0 && (cfg_.guess_mask & 31) != 0;
    for (std::size_t c = 0; c < 5; ++c) {
        if (!use_guess) {
            weight[c] = 1.0;
        } else {
            const double unif = static_cast<double>(count) * static_cast<double>(pool[c]) /
                                static_cast<double>(std::max(1, pool_total));
            const bool masked = ((cfg_.guess_mask >> c) & 1) != 0;
            const double eff = masked ? ((1.0 - alpha) * unif + alpha * root.guess[c]) : unif;
            weight[c] = std::max(0.05, eff) / std::max(1, pool[c]);
        }
    }
    if (cfg_.bayes_belief > 0.0) {
        const int last_b = world.last_dev_bought_turn(opp);
        const int age = last_b >= 0 ? std::max(0, world.completed_turns() - last_b) : 0;
        const int opp_turns = std::min(8, age / 2);
        if (opp_turns > 0) {
            // Opponent-agnostic Bayesian survival likelihood P(still unplayed after opp_turns | card kind):
            // VP cards are never played early (1.0); Knights/YoP/RB are usually played quickly; Monopoly held longer.
            static constexpr std::array<double, 5> kSurv{0.72, 0.78, 0.88, 0.78, 1.00};
            const bool robbed = world.is_robbed(opp);
            const double strength = std::clamp(cfg_.bayes_belief, 0.0, 2.0);
            for (std::size_t c = 0; c < 5; ++c) {
                double mult = std::pow(kSurv[c], static_cast<double>(opp_turns) * strength);
                if (c == 0 && robbed) mult *= std::pow(0.65, strength);
                weight[c] *= mult;
            }
        }
    }
    const int cap = std::max(0, world.target() - 1 - world.public_points(opp));
    const int non_vp = pool[0] + pool[1] + pool[2] + pool[3];
    catan::Rng rng(root.world_seed + 0x9E3779B97F4A7C15ULL * static_cast<std::uint64_t>(which + 1));
    std::array<int, 5> hand{};
    bool ok = false;
    for (int attempt = 0; attempt < 100; ++attempt) {
        hand.fill(0);
        std::array<int, 5> left = pool;
        if (cap == 0 && non_vp >= count) left[4] = 0;
        for (int k = 0; k < count; ++k) {
            double total = 0;
            for (std::size_t c = 0; c < 5; ++c) total += left[c] * weight[c];
            double u = uniform(rng) * total, acc = 0;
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
            double u = uniform(rng) * total, acc = 0;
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

// A first move of a line of this turn that wins for sure, as a flat index, or -1. Every action
// sequence is tried (no network), without passing the turn or relying on a chance event.
int FastDeepSearch::winning_move_pure(const FastGame& root, int seat, int max_depth, int max_nodes,
                                      std::int64_t& pos_count) {
    struct Frame { FastGame g; int first; int depth; };
    std::vector<Frame> stack;
    std::unordered_map<std::uint64_t, char> seen;
    int budget = max_nodes;
    const auto push = [&](const FastGame& from, int first, int depth) -> int {
        std::uint8_t mine[catan::ACTIONS];
        const int n = from.legal(mine);
        for (int i = 0; i < n; ++i) {
            const int flat = first >= 0 ? first : from.flat_index(mine[i]);
            if (flat < 0) continue;
            FastGame g = from;
            g.act(mine[i]);
            ++pos_count;
            --budget;
            if (g.winner() == seat) return flat;
            if (g.over() || g.chance_pending() || g.current_player() != seat || depth + 1 >= max_depth) continue;
            if (!seen.emplace(key(g), 1).second) continue;
            stack.push_back({std::move(g), flat, depth + 1});
        }
        return -1;
    };
    int found = push(root, -1, 0);
    while (found < 0 && !stack.empty() && budget > 0) {
        Frame f = std::move(stack.back());
        stack.pop_back();
        found = push(f.g, f.first, f.depth);
    }
    return found;
}

int FastDeepSearch::winning_move(const FastGame& root, int seat, int max_depth, int max_nodes) {
    return winning_move_pure(root, seat, max_depth, max_nodes, positions_);
}

std::vector<std::pair<int, double>> FastDeepSearch::root_moves(int i) const {
    std::vector<std::pair<int, double>> out;
    if (i < 0 || i >= roots_) return out;
    const Tree& t = at(trees_, i);
    if (t.nodes.empty()) return out;
    const Node& root = at(t.nodes, 0);
    for (int k : t.checked) {
        if (k >= 0 && k < static_cast<int>(root.kids.size()) && k < static_cast<int>(t.q.size())) {
            out.push_back({root.kids[static_cast<std::size_t>(k)].flat, at(t.q, k)});
        }
    }
    return out;
}

void FastDeepSearch::start(const std::vector<FastGame>& roots, const std::vector<std::array<double, 5>>& guess) {
    trees_.clear();
    ply2_moves_.clear();
    ply3_moves_.clear();
    active_p3_rec_.clear();
    ply2_alts_.clear();
    ply2_groups_.clear();
    refines_.clear();
    terms_.clear();
    term_games_.clear();
    rollouts_.clear();
    roots_ = static_cast<int>(roots.size());
    reply_end_ = roots_;
    ply2_end_ = roots_;
    choices_.assign(roots.size(), -1);
    root_values_.assign(roots.size(), 0.5);
    depth_ = 0;
    for (std::size_t i = 0; i < roots.size(); ++i) {
        Tree t;
        t.seat = t.mover = roots[i].current_player();
        t.has_guess = i < guess.size();
        if (t.has_guess) t.guess = guess[i];
        t.world_seed = random_.next();
        FastGame world = roots[i];
        deal(world, t.seat, t, 0);
        t.depth = cfg_.depth;
        t.beam = cfg_.beam;
        t.topk = cfg_.topk;
        t.pmin = cfg_.pmin;
        if (!world.over() && !world.chance_pending() && world.target() - world.actual_points(t.seat) <= cfg_.win_reach) {
            const int flat = winning_move(world, t.seat, cfg_.win_depth, cfg_.win_nodes);
            if (flat >= 0) {
                t.decided = true;
                choices_[i] = flat;
                root_values_[i] = 1.0;
                ++wins_found_;
            }
        }
        t.nodes.push_back(Node{world, 0.0, {}, false, 0.0});
        std::uint8_t ids[catan::ACTIONS];
        if (t.decided) {
            // a sure win was found: nothing to search
        } else if (world.over() || world.chance_pending() || world.legal(ids) == 0) {
            t.leaves.push_back(0);
            t.decided = true;
        } else {
            t.frontier.push_back(0);
        }
        trees_.push_back(std::move(t));
    }
    phase_ = Phase::plan;
}

void FastDeepSearch::expand_plan(Tree& t, int node_id, const float* lp) {
    std::uint8_t ids[catan::ACTIONS];
    const FastGame parent = at(t.nodes, node_id).game;
    const double parent_logp = at(t.nodes, node_id).logp;
    const int n = parent.legal(ids);
    std::vector<std::pair<float, int>> scored;  // (log prob, fast id)
    for (int i = 0; i < n; ++i) {
        const int idx = parent.flat_index(ids[i]);
        scored.push_back({idx >= 0 ? lp[idx] : -1e9f, ids[i]});
    }
    std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    const float floor = scored.empty() || t.pmin <= 0.0 ? -1e30f : scored[0].first + static_cast<float>(std::log(t.pmin));
    std::vector<Child> kids;
    for (std::size_t j = 0; j < scored.size() && static_cast<int>(j) < t.topk; ++j) {
        if (j > 0 && (scored[j].first < floor || scored[j].first < -1e6f)) break;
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
            c.chance_phase = static_cast<int>(g.state().phase);
            int count = 0;
            for (int k = 0; k < slots; ++k) count += w[k] != 0;
            const bool plan_on = cfg_.chance_plan > 0 && g.state().phase != catan::ROLL &&
                                 count <= cfg_.chance_plan && depth_ + 1 < t.depth;
            for (int k = 0; k < slots; ++k) {
                if (!w[k]) continue;
                FastGame o = g;
                o.resolve(k);
                ++positions_;
                std::uint8_t next[catan::ACTIONS];
                const bool decision = plan_on && !o.over() && !o.chance_pending() && o.current_player() == t.mover &&
                                      o.legal(next) > 1;
                t.nodes.push_back(Node{o, logp, {}, false, 0.0});
                const int id2 = static_cast<int>(t.nodes.size()) - 1;
                (decision ? t.fresh : t.leaves).push_back(id2);   // the turn goes on after a small chance event
                c.outcomes.push_back({w[k] / total, id2});
            }
        } else if (g.winner() >= 0) {
            c.kind = 0;
            c.terminal = g.winner() == t.mover ? 1.0 : 0.0;
        } else {
            c.kind = 1;
            const std::uint64_t k = key(g);
            const auto it = t.seen.find(k);
            if (it != t.seen.end()) {
                c.node = it->second;
                Node& old = at(t.nodes, c.node);
                old.logp = std::max(old.logp, logp);
            } else {
                std::uint8_t next[catan::ACTIONS];
                const bool decision = !g.over() && g.current_player() == t.mover && g.legal(next) > 1;
                t.nodes.push_back(Node{g, logp, {}, false, 0.0});
                c.node = static_cast<int>(t.nodes.size()) - 1;
                t.seen.emplace(k, c.node);
                if (decision && depth_ + 1 < t.depth) {
                    t.fresh.push_back(c.node);
                } else {
                    t.leaves.push_back(c.node);
                }
            }
        }
        kids.push_back(std::move(c));
    }
    at(t.nodes, node_id).kids = std::move(kids);
}

double FastDeepSearch::child_value(const Tree& t, const Child& c) const {
    if (c.kind == 0) return c.terminal;
    if (c.kind == 2) {
        double v = 0;
        for (const auto& [p, id] : c.outcomes) v += p * at(t.nodes, id).value;
        return v;
    }
    return at(t.nodes, c.node).value;
}

const FastDeepSearch::Child* FastDeepSearch::best_child(const Tree& t, const Node& n) const {
    const Child* best = &n.kids[0];
    double value = child_value(t, *best);
    for (const Child& x : n.kids) {
        const double v = child_value(t, x);
        if (v > value) best = &x, value = v;
    }
    return best;
}

bool FastDeepSearch::node_is_refined(const Tree& t, int node, int guard) const {
    if (guard <= 0) return false;
    const Node& n = at(t.nodes, node);
    if (n.kids.empty()) return t.refined.count(node) > 0;
    for (const Child& x : n.kids) {
        if (child_is_refined(t, x, guard - 1)) return true;
    }
    return false;
}

bool FastDeepSearch::child_is_refined(const Tree& t, const Child& c, int guard) const {
    if (guard <= 0) return false;
    if (c.kind == 0) return true;
    if (c.kind == 2) {
        if (c.outcomes.empty()) return false;
        for (const auto& [p, o] : c.outcomes) {
            (void)p;
            if (!node_is_refined(t, o, guard - 1)) return false;
        }
        return true;
    }
    return node_is_refined(t, c.node, guard - 1);
}

const FastDeepSearch::Child* FastDeepSearch::best_refined_child(const Tree& t, const Node& n) const {
    if (cfg_.reply_leaf_k <= 1 || t.refined.empty()) return best_child(t, n);
    const Child* best = nullptr;
    double value = -1e30;
    for (const Child& x : n.kids) {
        if (!child_is_refined(t, x)) continue;
        const double v = line_value(t, x);
        if (best == nullptr || v > value) best = &x, value = v;
    }
    return best != nullptr ? best : best_child(t, n);
}

double FastDeepSearch::node_value(Tree& t, int id) {
    if (at(t.nodes, id).has_value) return at(t.nodes, id).value;
    double best = 0.0;
    bool any = false;
    const std::size_t count = at(t.nodes, id).kids.size();
    for (std::size_t k = 0; k < count; ++k) {
        const Child c = at(t.nodes, id).kids[k];
        if (c.kind == 1) node_value(t, c.node);
        for (const auto& [p, o] : c.outcomes) node_value(t, o);
        const double v = child_value(t, c);
        if (!any || v > best) best = v;
        any = true;
    }
    Node& node = at(t.nodes, id);
    node.value = any ? best : 0.5;
    node.has_value = true;
    return node.value;
}

// Value the leaves of trees [first, last): forced moves are played, the first `chance_left`
// forced chance events are expanded exactly, and the critic is asked at the next real decision.
// What gather_leaves asks the network for one leaf (the next chance event expanded exactly), written out.
void FastDeepSearch::static_terms(const FastGame& start, int seat, double weight, PlayoffEntry& entry) const {
    struct Item { double w; FastGame g; int chance_left; };
    std::vector<Item> stack{{weight, start, 1}};
    const auto ask = [&](const Item& it) {
        entry.games.push_back(it.g);
        entry.weights.push_back(it.w);
        entry.flips.push_back(it.g.current_player() != seat ? 1 : 0);
    };
    while (!stack.empty()) {
        Item it = std::move(stack.back());
        stack.pop_back();
        for (int guard = 0; guard < 64; ++guard) {
            if (it.g.winner() >= 0) {
                entry.fixed += it.w * (it.g.winner() == seat ? 1.0 : 0.0);
                break;
            }
            if (it.g.over()) {
                entry.fixed += it.w * 0.5;
                break;
            }
            if (it.g.chance_pending()) {
                if (it.chance_left == 0) {
                    ask(it);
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
                    stack.push_back({it.w * w[k] / total, std::move(o), it.chance_left - 1});
                }
                break;
            }
            std::uint8_t ids[catan::ACTIONS];
            if (it.g.legal(ids) != 1) {
                ask(it);
                break;
            }
            it.g.act(ids[0]);
        }
    }
}

std::vector<FastDeepSearch::PlayoffEntry> FastDeepSearch::playoff(int i, int most) const {
    std::vector<PlayoffEntry> out;
    if (i < 0 || i >= roots_ || most < 2) return out;
    const Tree& t = at(trees_, i);
    if (t.nodes.empty()) return out;
    const Node& root = at(t.nodes, 0);
    if (t.results.size() != root.kids.size()) return out;
    int lead = -1;
    std::vector<int> rivals;
    for (int k = 0; k < static_cast<int>(root.kids.size()); ++k) {
        if (at(t.results, k).empty()) continue;
        if (root.kids[static_cast<std::size_t>(k)].flat == at(choices_, i)) {
            lead = k;
        } else {
            rivals.push_back(k);
        }
    }
    if (lead < 0 || rivals.empty()) return out;
    std::stable_sort(rivals.begin(), rivals.end(),
                     [&](int a, int b) { return at(t.results, a).size() > at(t.results, b).size(); });
    rivals.insert(rivals.begin(), lead);
    const auto& ahead = at(t.results, lead);
    for (int k : rivals) {
        if (static_cast<int>(out.size()) >= most) break;
        const auto& mine = at(t.results, k);
        const std::size_t n = std::min(ahead.size(), mine.size());
        PlayoffEntry e;
        e.flat = root.kids[static_cast<std::size_t>(k)].flat;
        e.samples = static_cast<int>(n);
        double sum = 0, squares = 0;
        for (std::size_t s = 0; s < n; ++s) {
            e.mean += mine[s];
            e.lead_mean += ahead[s];
            const double d = ahead[s] - mine[s];
            sum += d;
            squares += d * d;
        }
        e.mean /= static_cast<double>(n);
        e.lead_mean /= static_cast<double>(n);
        const double gap = sum / static_cast<double>(n);
        e.se = std::sqrt(std::max(0.0, squares / static_cast<double>(n) - gap * gap) / static_cast<double>(n));
        std::vector<std::pair<int, double>> ends;
        collect(i, root.kids[static_cast<std::size_t>(k)], 1.0, ends);
        double covered = 0;
        for (const auto& [leaf, w] : ends) {
            static_terms(at(t.nodes, leaf).game, t.seat, w, e);
            covered += w;
        }
        if (covered < 0.999) {          // part of the line ends the game outright: not a position to learn from
            if (k == lead) return {};
            continue;
        }
        out.push_back(std::move(e));
    }
    if (out.size() < 2) out.clear();
    return out;
}

std::vector<FastDeepSearch::PlanEntry> FastDeepSearch::plans(int i, int most) const {
    std::vector<PlanEntry> out;
    if (i < 0 || i >= roots_ || most < 1) return out;
    const Tree& t = at(trees_, i);
    if (t.nodes.empty() || t.checked.size() < 2) return out;
    const Node& root = at(t.nodes, 0);
    // a line's value from its leaves' own values (before any was valued again through the reply)
    struct Plain {
        const FastDeepSearch& s;
        const Tree& t;
        double child(const Child& c) const {
            if (c.kind == 0) return c.terminal;
            if (c.kind == 2) {
                double v = 0;
                for (const auto& [p, o] : c.outcomes) v += p * node(o);
                return v;
            }
            return node(c.node);
        }
        double node(int id) const {
            const Node& n = at(t.nodes, id);
            return n.kids.empty() ? n.value : child(*s.best_child(t, n));
        }
    };
    const Plain plain{*this, t};
    std::vector<int> order;
    for (int k : t.checked) {
        if (k >= 0 && k < static_cast<int>(root.kids.size()) && k < static_cast<int>(t.q.size())) order.push_back(k);
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        const bool ca = root.kids[static_cast<std::size_t>(a)].flat == at(choices_, i);
        const bool cb = root.kids[static_cast<std::size_t>(b)].flat == at(choices_, i);
        if (ca != cb) return ca;
        return at(t.q, a) > at(t.q, b);
    });
    for (int k : order) {
        if (static_cast<int>(out.size()) >= most) break;
        const Child& c = root.kids[static_cast<std::size_t>(k)];
        PlanEntry e;
        e.flat = c.flat;
        e.value = at(t.q, k);
        e.before = plain.child(c);
        std::vector<std::pair<int, double>> ends;
        collect(i, c, 1.0, ends);
        for (const auto& [leaf, w] : ends) {
            e.ends.push_back(at(t.nodes, leaf).game);
            e.weights.push_back(w);
            e.covered += w;
        }
        out.push_back(std::move(e));
    }
    return out;
}

FastDeepSearch::PlayoffEntry FastDeepSearch::terms_of(const FastGame& position, int seat) const {
    PlayoffEntry e;
    static_terms(position, seat, 1.0, e);
    return e;
}

void FastDeepSearch::gather_leaves(int first, int last, int chance_left) {
    for (int ti = first; ti < last; ++ti) {
        Tree& t = at(trees_, ti);
        for (int id : t.frontier) t.leaves.push_back(id);  // depth cap
        t.frontier.clear();
        std::sort(t.leaves.begin(), t.leaves.end());
        t.leaves.erase(std::unique(t.leaves.begin(), t.leaves.end()), t.leaves.end());
        for (int id : t.leaves) {
            Node& node = at(t.nodes, id);
            node.has_value = true;
            node.value = 0.0;
            struct Item { double w; FastGame g; int chance_left; };
            std::vector<Item> stack{{1.0, node.game, chance_left}};
            while (!stack.empty()) {
                Item it = std::move(stack.back());
                stack.pop_back();
                bool resolved = false;
                for (int guard = 0; guard < 256; ++guard) {
                    if (it.g.winner() >= 0) {
                        node.value += it.w * (it.g.winner() == t.mover ? 1.0 : 0.0);
                        resolved = true;
                        break;
                    }
                    if (it.g.over()) {  // turn cap: an even game
                        node.value += it.w * 0.5;
                        resolved = true;
                        break;
                    }
                    if (it.g.chance_pending()) {
                        if (it.chance_left == 0) {
                            terms_.push_back({ti, id, it.w, it.g.current_player(), it.g.current_player() != t.mover, -1});
                            term_games_.push_back(it.g);
                            resolved = true;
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
                        resolved = true;
                        break;
                    }
                    std::uint8_t ids[catan::ACTIONS];
                    if (it.g.legal(ids) != 1) {
                        terms_.push_back({ti, id, it.w, it.g.current_player(), it.g.current_player() != t.mover, -1});
                        term_games_.push_back(it.g);
                        resolved = true;
                        break;
                    }
                    it.g.act(ids[0]);
                    ++positions_;
                }
                if (!resolved) node.value += it.w * 0.5;
            }
        }
    }
}

void FastDeepSearch::apply_terms(const float* win) {
    for (std::size_t i = 0; i < terms_.size(); ++i) {
        const Term& term = terms_[i];
        const double v = term.flip ? 1.0 - win[i] : win[i];
        if (term.ply2_alt >= 0) {
            at(ply2_alts_, term.ply2_alt).value += term.weight * v;
        } else if (term.refine >= 0) {
            at(refines_, term.refine).value += term.weight * v;
        } else {
            at(at(trees_, term.tree).nodes, term.node).value += term.weight * v;
        }
    }
    terms_.clear();
    term_games_.clear();
}

void FastDeepSearch::decide(int ti, int kid, double value) {
    Tree& t = at(trees_, ti);
    t.decided = true;
    t.alive.clear();
    choices_[static_cast<std::size_t>(ti)] = at(t.nodes, 0).kids[static_cast<std::size_t>(kid)].flat;
    root_values_[static_cast<std::size_t>(ti)] = value;
}

// The leaves a first move's best line ends in, with their weights (chance within the turn spreads it).
void FastDeepSearch::collect(int ti, const Child& c, double w, std::vector<std::pair<int, double>>& out) const {
    if (c.kind == 0) return;
    if (c.kind == 2) {
        for (const auto& [p, o] : c.outcomes) collect_node(ti, o, w * p, out);
        return;
    }
    collect_node(ti, c.node, w, out);
}

void FastDeepSearch::collect_node(int ti, int node, double w, std::vector<std::pair<int, double>>& out) const {
    const Tree& t = at(trees_, ti);
    const Node& n = at(t.nodes, node);
    if (n.kids.empty()) {
        out.push_back({node, w});
        return;
    }
    collect(ti, *best_child(t, n), w, out);
}

void FastDeepSearch::collect_multi(int ti, const Child& c, int max_extra, double gap,
                                   std::vector<std::pair<int, double>>& out) const {
    collect(ti, c, 1.0, out);
    if (max_extra <= 0 || c.kind == 0) return;
    const Tree& t = at(trees_, ti);
    int added = 0;
    std::vector<int> walk;
    if (c.kind == 1) {
        walk.push_back(c.node);
    } else if (c.kind == 2) {
        for (const auto& [p, o] : c.outcomes) {
            (void)p;
            walk.push_back(o);
        }
    }
    for (std::size_t wi = 0; wi < walk.size() && added < max_extra; ++wi) {
        int cur = walk[wi];
        for (int guard = 0; guard < 16 && added < max_extra; ++guard) {
            const Node& n = at(t.nodes, cur);
            if (n.kids.empty()) break;
            const Child* best = best_child(t, n);
            if (n.kids.size() >= 2) {
                const double best_v = child_value(t, *best);
                std::vector<std::pair<double, const Child*>> alts;
                for (const Child& x : n.kids) {
                    if (&x == best) continue;
                    const double xv = child_value(t, x);
                    if (xv >= best_v - gap) alts.push_back({xv, &x});
                }
                std::stable_sort(alts.begin(), alts.end(),
                                 [](const auto& a, const auto& b) { return a.first > b.first; });
                for (const auto& [xv, xp] : alts) {
                    (void)xv;
                    if (added >= max_extra) break;
                    collect(ti, *xp, 1.0, out);
                    ++added;
                }
            }
            if (best->kind == 1) {
                cur = best->node;
            } else {
                break;
            }
        }
    }
}

void FastDeepSearch::collect_refined(int ti, const Child& c, double w, std::vector<std::pair<int, double>>& out) const {
    if (c.kind == 0) return;
    if (c.kind == 2) {
        for (const auto& [p, o] : c.outcomes) collect_refined_node(ti, o, w * p, out);
        return;
    }
    collect_refined_node(ti, c.node, w, out);
}

void FastDeepSearch::collect_refined_node(int ti, int node, double w, std::vector<std::pair<int, double>>& out) const {
    const Tree& t = at(trees_, ti);
    const Node& n = at(t.nodes, node);
    if (n.kids.empty()) {
        out.push_back({node, w});
        return;
    }
    collect_refined(ti, *best_refined_child(t, n), w, out);
}

// The value of a first move's best line, with the leaves that were valued again.
double FastDeepSearch::line_value(const Tree& t, const Child& c) const {
    if (c.kind == 0) return c.terminal;
    if (c.kind == 2) {
        double v = 0;
        for (const auto& [p, o] : c.outcomes) v += p * line_node(t, o);
        return v;
    }
    return line_node(t, c.node);
}

double FastDeepSearch::line_node(const Tree& t, int node) const {
    const Node& n = at(t.nodes, node);
    if (n.kids.empty()) {
        const auto it = t.refined.find(node);
        return it == t.refined.end() ? n.value : at(refines_, it->second).value;
    }
    return line_value(t, *best_refined_child(t, n));
}

void FastDeepSearch::after_leaves() {
    for (int ti = 0; ti < roots_; ++ti) {
        Tree& t = at(trees_, ti);
        if (t.decided) continue;
        node_value(t, 0);
        const Node& root = at(t.nodes, 0);
        t.q.assign(root.kids.size(), 0.0);
        t.results.assign(root.kids.size(), {});
        if (root.kids.empty()) {
            t.decided = true;
            continue;
        }
        std::vector<int> order(root.kids.size());
        std::iota(order.begin(), order.end(), 0);
        for (std::size_t k = 0; k < root.kids.size(); ++k) t.q[k] = child_value(t, root.kids[k]);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return at(t.q, a) > at(t.q, b); });
        const double best = at(t.q, order[0]);
        if (order.size() == 1 || best >= 0.999) {   // one move, or a win in hand
            decide(ti, order[0], best);
            continue;
        }
        const int keep = std::max(cfg_.reply_plans > 0 ? cfg_.reply_plans : 0, cfg_.finalists);
        for (int k : order) {
            if (static_cast<int>(t.alive.size()) >= keep || at(t.q, k) < best - cfg_.gap) break;
            t.alive.push_back(k);
        }
        t.checked = t.alive;
    }
    start_replies();
}

void FastDeepSearch::start_replies() {
    const int before = static_cast<int>(trees_.size());
    if (cfg_.reply_plans > 0) {
        for (int ti = 0; ti < roots_; ++ti) {
            if (at(trees_, ti).decided) continue;
            const int seat = at(trees_, ti).seat;
            const Node& root_node = at(at(trees_, ti).nodes, 0);
            const bool started_post_roll = root_node.game.turn_player() == seat && !root_node.game.state().pre_roll &&
                                           root_node.game.state().phase != catan::PLACE_SETTLEMENT &&
                                           root_node.game.state().phase != catan::PLACE_ROAD;
            const int own_turn = root_node.game.num_turns();
            const std::vector<int> plans = at(trees_, ti).alive;
            for (std::size_t j = 0; j < plans.size() && static_cast<int>(j) < cfg_.reply_plans; ++j) {
                std::vector<std::pair<int, double>> ends;
                collect_multi(ti, at(at(trees_, ti).nodes, 0).kids[static_cast<std::size_t>(plans[j])],
                              std::max(0, cfg_.reply_leaf_k - 1), cfg_.reply_leaf_gap, ends);
                for (const auto& [leaf, unused] : ends) {
                    (void)unused;
                    if (at(trees_, ti).refined.count(leaf)) continue;
                    const int record = static_cast<int>(refines_.size());
                    refines_.push_back(Refine{ti, leaf, 0.0, 0.0, {}, {}});
                    at(trees_, ti).refined.emplace(leaf, record);
                    const FastGame& leaf_game = at(at(trees_, ti).nodes, leaf).game;
                    const auto opp_held = leaf_game.development_cards(1 - seat);
                    const int opp_cards = std::accumulate(opp_held.begin(), opp_held.end(), 0);
                    const int n_worlds = (opp_cards > 0 && cfg_.worlds > 1) ? std::min(cfg_.worlds, 8) : 1;
                    struct Item { double w; FastGame g; int chance_left; int world_idx; int roll_outcome; double roll_prob; };
                    std::vector<Item> stack;
                    if (n_worlds == 1) {
                        at(refines_, record).wi_to_uniq.push_back(0);
                        stack.push_back({1.0, leaf_game, 1, 0, -1, 0.0});
                    } else {
                        std::vector<std::pair<std::array<int, 5>, FastGame>> uniq;
                        std::vector<int> counts;
                        at(refines_, record).wi_to_uniq.resize(static_cast<std::size_t>(n_worlds), 0);
                        for (int wi = 0; wi < n_worlds; ++wi) {
                            FastGame wg = leaf_game;
                            deal(wg, seat, at(trees_, ti), wi);
                            const auto h = wg.development_cards(1 - seat);
                            const auto it_u = std::find_if(uniq.begin(), uniq.end(),
                                                           [&](const auto& p) { return p.first == h; });
                            if (it_u == uniq.end()) {
                                at(refines_, record).wi_to_uniq[static_cast<std::size_t>(wi)] = static_cast<int>(uniq.size());
                                uniq.emplace_back(h, std::move(wg));
                                counts.push_back(1);
                            } else {
                                const int ui = static_cast<int>(it_u - uniq.begin());
                                at(refines_, record).wi_to_uniq[static_cast<std::size_t>(wi)] = ui;
                                ++counts[static_cast<std::size_t>(ui)];
                            }
                        }
                        for (std::size_t ui = 0; ui < uniq.size(); ++ui) {
                            stack.push_back({static_cast<double>(counts[ui]) / static_cast<double>(n_worlds),
                                             std::move(uniq[ui].second), 1, static_cast<int>(ui), -1, 0.0});
                        }
                    }
                    while (!stack.empty()) {
                        Item it = std::move(stack.back());
                        stack.pop_back();
                        bool resolved = false;
                        for (int guard = 0; guard < 256; ++guard) {
                            if (it.g.winner() >= 0) {
                                const double tv = it.g.winner() == seat ? 1.0 : 0.0;
                                at(refines_, record).value += it.w * tv;
                                if (cfg_.rollout_from_reply && it.roll_outcome >= 0) {
                                    at(refines_, record).roll_replies.push_back(
                                        ReplyEntry{it.world_idx, it.roll_outcome, it.roll_prob, tv, std::nullopt, true, tv, true});
                                }
                                resolved = true;
                                break;
                            }
                            if (it.g.over()) {
                                at(refines_, record).value += it.w * 0.5;
                                if (cfg_.rollout_from_reply && it.roll_outcome >= 0) {
                                    at(refines_, record).roll_replies.push_back(
                                        ReplyEntry{it.world_idx, it.roll_outcome, it.roll_prob, 0.5, std::nullopt, true, 0.5, true});
                                }
                                resolved = true;
                                break;
                            }
                            if (it.g.chance_pending()) {
                                if (it.chance_left == 0) {
                                    terms_.push_back({ti, leaf, it.w, it.g.current_player(), it.g.current_player() != seat, record});
                                    term_games_.push_back(it.g);
                                    resolved = true;
                                    break;
                                }
                                const bool is_opp_roll = (it.g.state().phase == catan::ROLL && it.g.current_player() != seat);
                                std::uint32_t w[11];
                                const int slots = it.g.chance_weights(w);
                                double total = 0;
                                for (int k = 0; k < slots; ++k) total += w[k];
                                for (int k = 0; k < slots; ++k) {
                                    if (!w[k]) continue;
                                    FastGame o = it.g;
                                    o.resolve(k);
                                    ++positions_;
                                    const double pk = w[k] / total;
                                    stack.push_back({it.w * pk, std::move(o), it.chance_left - 1, it.world_idx,
                                                     is_opp_roll ? k : -1, is_opp_roll ? pk : 0.0});
                                }
                                resolved = true;
                                break;
                            }
                            std::uint8_t ids[catan::ACTIONS];
                            const int n_legal = it.g.legal(ids);
                            if (n_legal != 1) {
                                if (started_post_roll && it.g.num_turns() == own_turn &&
                                    it.g.current_player() == seat && it.g.state().phase == catan::MAIN &&
                                    std::find(ids, ids + n_legal, static_cast<std::uint8_t>(catan::END_TURN)) != ids + n_legal) {
                                    it.g.act(catan::END_TURN);  // plan stopped in MAIN before END_TURN: pass turn so it faces reply
                                    ++positions_;
                                    continue;
                                }
                                if (it.g.current_player() == seat) {   // still (or again) this seat's decision
                                    terms_.push_back({ti, leaf, it.w, seat, false, record});
                                    term_games_.push_back(it.g);
                                } else {                               // the opponent plans its turn
                                    const int opp = 1 - seat;
                                    if (cfg_.opp_win_reach > 0 &&
                                        it.g.target() - it.g.actual_points(opp) <= cfg_.opp_win_reach &&
                                        winning_move(it.g, opp, cfg_.opp_win_depth, cfg_.opp_win_nodes) >= 0) {
                                        // Opponent has a forced deterministic win on this roll -> value 0.0 for us.
                                        ++opp_wins_found_;
                                        if (cfg_.rollout_from_reply && it.roll_outcome >= 0) {
                                            at(refines_, record).roll_replies.push_back(
                                                ReplyEntry{it.world_idx, it.roll_outcome, it.roll_prob, 0.0, std::nullopt, true, 0.0, true});
                                        }
                                        resolved = true;
                                        break;
                                    }
                                    Tree r;
                                    r.seat = seat;
                                    r.mover = opp;
                                    r.depth = cfg_.reply_depth;
                                    r.beam = cfg_.reply_beam;
                                    r.topk = cfg_.reply_topk;
                                    r.pmin = cfg_.reply_pmin >= 0.0 ? cfg_.reply_pmin : cfg_.pmin;
                                    r.refine = record;
                                    r.reply_world = it.world_idx;
                                    r.reply_roll = it.roll_outcome;
                                    r.reply_roll_prob = it.roll_prob;
                                    r.weight = it.w;
                                    r.nodes.push_back(Node{it.g, 0.0, {}, false, 0.0});
                                    r.frontier.push_back(0);
                                    trees_.push_back(std::move(r));
                                    ++reply_trees_;
                                }
                                resolved = true;
                                break;
                            }
                            it.g.act(ids[0]);
                            ++positions_;
                        }
                        if (!resolved) at(refines_, record).value += it.w * 0.5;
                    }
                }
            }
        }
    }
    if (static_cast<int>(trees_.size()) > before || !terms_.empty()) {
        depth_ = 0;
        phase_ = Phase::reply_plan;
    } else {
        open_playoff();
    }
}

void FastDeepSearch::collect_reply_child(int ti, const Child& best, double w, std::vector<std::pair<int, double>>& out,
                                         double& term_for_seat) const {
    const Tree& t = at(trees_, ti);
    if (best.kind == 0) {
        // best.terminal is for t.mover (the opponent); convert to t.seat.
        term_for_seat += w * (t.mover == t.seat ? best.terminal : (1.0 - best.terminal));
        return;
    }
    if (best.kind == 2) {
        for (const auto& [p, o] : best.outcomes) {
            collect_reply_best(ti, o, w * p, out, term_for_seat);
        }
        return;
    }
    collect_reply_best(ti, best.node, w, out, term_for_seat);
}

void FastDeepSearch::collect_reply_best(int ti, int node, double w, std::vector<std::pair<int, double>>& out,
                                        double& term_for_seat) const {
    const Tree& t = at(trees_, ti);
    const Node& n = at(t.nodes, node);
    if (n.kids.empty()) {
        out.push_back({node, w});
        return;
    }
    collect_reply_child(ti, *best_child(t, n), w, out, term_for_seat);
}

void FastDeepSearch::finish_replies() {
    for (Refine& ref : refines_) ref.base_value = ref.value;
    reply_end_ = static_cast<int>(trees_.size());
    for (int ti = roots_; ti < reply_end_; ++ti) {
        Tree& r = at(trees_, ti);
        const double v = node_value(r, 0);                    // for the opponent
        const double v_us = 1.0 - v;
        at(refines_, r.refine).value += r.weight * v_us;
        if (cfg_.rollout_from_reply && r.reply_roll >= 0) {
            std::vector<std::pair<int, double>> opp_ends;
            double term_us = 0.0;
            collect_reply_best(ti, 0, 1.0, opp_ends, term_us);
            if (opp_ends.empty()) {
                at(refines_, r.refine).roll_replies.push_back(
                    ReplyEntry{r.reply_world, r.reply_roll, r.reply_roll_prob, v_us, std::nullopt, true, term_us, true});
            } else if (opp_ends.size() == 1 && opp_ends[0].second >= 0.999) {
                const int opp_turn = at(r.nodes, 0).game.num_turns();
                FastGame pg = finish_opp_turn(at(r.nodes, opp_ends[0].first).game, r.mover, opp_turn);
                if (pg.winner() >= 0) {
                    const double tv = pg.winner() == r.seat ? 1.0 : 0.0;
                    at(refines_, r.refine).roll_replies.push_back(
                        ReplyEntry{r.reply_world, r.reply_roll, r.reply_roll_prob, v_us, std::nullopt, true, tv, true});
                } else if (pg.over()) {
                    at(refines_, r.refine).roll_replies.push_back(
                        ReplyEntry{r.reply_world, r.reply_roll, r.reply_roll_prob, v_us, std::nullopt, true, 0.5, true});
                } else {
                    at(refines_, r.refine).roll_replies.push_back(
                        ReplyEntry{r.reply_world, r.reply_roll, r.reply_roll_prob, v_us, std::move(pg), false, 0.0, true});
                }
            } else {
                at(refines_, r.refine).roll_replies.push_back(
                    ReplyEntry{r.reply_world, r.reply_roll, r.reply_roll_prob, v_us, std::nullopt, false, 0.0, false});
            }
        }
    }
    for (int ti = 0; ti < roots_; ++ti) {
        Tree& t = at(trees_, ti);
        if (t.decided || t.refined.empty()) continue;
        const Node& root = at(t.nodes, 0);
        std::vector<int> plans;
        for (std::size_t j = 0; j < t.alive.size() && static_cast<int>(j) < cfg_.reply_plans; ++j) {
            const int k = t.alive[j];
            at(t.q, k) = line_value(t, root.kids[static_cast<std::size_t>(k)]);
            plans.push_back(k);
        }
        t.alive = plans;   // only moves valued through the reply are compared from here on
        t.checked = plans;
        t.q_reply = t.q;
        t.in_ply2.assign(t.q.size(), 0);
        std::stable_sort(t.alive.begin(), t.alive.end(), [&](int a, int b) { return at(t.q, a) > at(t.q, b); });
    }
    start_ply2();
}

void FastDeepSearch::start_ply2() {
    if ((cfg_.ply2_plans <= 0 && cfg_.end_ply2_plans <= 0) || reply_end_ <= roots_) {
        open_playoff();
        return;
    }
    ply2_moves_.assign(static_cast<std::size_t>(roots_), {});
    std::vector<char> active_refine(refines_.size(), 0);
    bool any_root = false;
    for (int ti = 0; ti < roots_; ++ti) {
        const Tree& t = at(trees_, ti);
        if (t.decided || t.refined.empty() || t.alive.size() < 2) continue;
        const Node& root = at(t.nodes, 0);
        const int lead = std::max(root.game.actual_points(0), root.game.actual_points(1));
        const bool is_end = cfg_.end_ply2_plans > 0 && root.game.target() - lead <= cfg_.end_ply2_reach;
        const int eff_plans = is_end ? std::max(cfg_.ply2_plans, cfg_.end_ply2_plans) : cfg_.ply2_plans;
        if (eff_plans < 2) continue;
        const double best = at(t.q, t.alive[0]);
        if (cfg_.ply2_gap > 0.0 && at(t.q, t.alive[1]) < best - cfg_.ply2_gap) continue;
        std::vector<int> sel;
        for (int k : t.alive) {
            if (static_cast<int>(sel.size()) >= eff_plans) break;
            if (cfg_.ply2_gap > 0.0 && at(t.q, k) < best - cfg_.ply2_gap) break;
            sel.push_back(k);
        }
        if (sel.size() < 2) continue;
        any_root = true;
        ply2_moves_[static_cast<std::size_t>(ti)] = sel;
        for (int k : sel) {
            std::vector<std::pair<int, double>> ends;
            collect_refined(ti, root.kids[static_cast<std::size_t>(k)], 1.0, ends);
            for (const auto& [leaf, unused] : ends) {
                (void)unused;
                const auto it = t.refined.find(leaf);
                if (it != t.refined.end()) active_refine[static_cast<std::size_t>(it->second)] = 1;
            }
        }
    }
    if (!any_root) {
        open_playoff();
        return;
    }
    for (std::size_t rec = 0; rec < refines_.size(); ++rec) {
        if (active_refine[rec]) refines_[rec].value = refines_[rec].base_value;
    }
    ply2_alts_.clear();
    ply2_groups_.clear();
    const int before = static_cast<int>(trees_.size());
    for (int ti_r = roots_; ti_r < reply_end_; ++ti_r) {
        const int rec = at(trees_, ti_r).refine;
        if (rec < 0 || !active_refine[static_cast<std::size_t>(rec)]) continue;
        const int seat = at(trees_, ti_r).seat;
        const int opp = 1 - seat;
        const double r_weight = at(trees_, ti_r).weight;
        const int opp_turn = at(at(trees_, ti_r).nodes, 0).game.num_turns();
        const int rec_tree = at(refines_, rec).tree;
        const int rec_node = at(refines_, rec).node;

        const int gid = static_cast<int>(ply2_groups_.size());
        ply2_groups_.push_back(Ply2Group{rec, r_weight, at(trees_, ti_r).reply_world, at(trees_, ti_r).reply_roll, {}});

        // Select 1 or up to ply2_opp_k top opponent reply moves (minimax over opponent's close replies on heavy rolls).
        struct AltSpec {
            std::vector<std::pair<FastGame, double>> leaf_games;
            double term_us{};
        };
        std::vector<AltSpec> alt_specs;
        {
            const Tree& rt = at(trees_, ti_r);
            const Node& opp_root = at(rt.nodes, 0);
            if (cfg_.ply2_opp_k > 1 && r_weight >= cfg_.ply2_opp_min_w && opp_root.kids.size() >= 2) {
                std::vector<std::pair<double, int>> ranked;
                ranked.reserve(opp_root.kids.size());
                for (int ki = 0; ki < static_cast<int>(opp_root.kids.size()); ++ki) {
                    ranked.push_back({child_value(rt, opp_root.kids[static_cast<std::size_t>(ki)]), ki});
                }
                std::stable_sort(ranked.begin(), ranked.end(),
                                 [](const auto& a, const auto& b) { return a.first > b.first; });
                const double best_opp = ranked.front().first;
                for (std::size_t rk = 0; rk < ranked.size() && static_cast<int>(alt_specs.size()) < cfg_.ply2_opp_k; ++rk) {
                    if (rk > 0 && cfg_.ply2_opp_gap > 0.0 && ranked[rk].first < best_opp - cfg_.ply2_opp_gap) break;
                    std::vector<std::pair<int, double>> opp_ends;
                    double term_us = 0.0;
                    collect_reply_child(ti_r, opp_root.kids[static_cast<std::size_t>(ranked[rk].second)], 1.0, opp_ends, term_us);
                    AltSpec spec{{}, term_us};
                    spec.leaf_games.reserve(opp_ends.size());
                    for (const auto& [opp_leaf, opp_w] : opp_ends) {
                        spec.leaf_games.emplace_back(at(rt.nodes, opp_leaf).game, opp_w);
                    }
                    alt_specs.push_back(std::move(spec));
                }
            } else {
                std::vector<std::pair<int, double>> opp_ends;
                double term_us = 0.0;
                collect_reply_best(ti_r, 0, 1.0, opp_ends, term_us);
                AltSpec spec{{}, term_us};
                spec.leaf_games.reserve(opp_ends.size());
                for (const auto& [opp_leaf, opp_w] : opp_ends) {
                    spec.leaf_games.emplace_back(at(rt.nodes, opp_leaf).game, opp_w);
                }
                alt_specs.push_back(std::move(spec));
            }
        }

        for (auto& spec : alt_specs) {
            const int alt_id = static_cast<int>(ply2_alts_.size());
            std::optional<FastGame> alt_post;
            if (cfg_.rollout_from_reply && spec.leaf_games.size() == 1 && spec.leaf_games[0].second >= 0.999) {
                alt_post.emplace(finish_opp_turn(spec.leaf_games[0].first, opp, opp_turn));
            }
            ply2_alts_.push_back(Ply2Alt{gid, spec.term_us, spec.term_us, std::move(alt_post)});
            at(ply2_groups_, gid).alts.push_back(alt_id);

            for (auto& [start_g, w0] : spec.leaf_games) {
                struct Item { double w; FastGame g; int chance_left; };
                std::vector<Item> stack;
                stack.push_back({w0, std::move(start_g), 1});
                while (!stack.empty()) {
                    Item it = std::move(stack.back());
                    stack.pop_back();
                    bool resolved = false;
                    for (int guard = 0; guard < 256; ++guard) {
                        if (it.g.winner() >= 0) {
                            at(ply2_alts_, alt_id).value += it.w * (it.g.winner() == seat ? 1.0 : 0.0);
                            resolved = true;
                            break;
                        }
                        if (it.g.over()) {
                            at(ply2_alts_, alt_id).value += it.w * 0.5;
                            resolved = true;
                            break;
                        }
                        if (it.g.chance_pending()) {
                            if (it.chance_left == 0) {
                                terms_.push_back({rec_tree, rec_node, it.w, it.g.current_player(),
                                                  it.g.current_player() != seat, rec, alt_id});
                                term_games_.push_back(it.g);
                                resolved = true;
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
                            resolved = true;
                            break;
                        }
                        std::uint8_t ids[catan::ACTIONS];
                        const int n_legal = it.g.legal(ids);
                        if (n_legal != 1) {
                            if (it.g.num_turns() == opp_turn && it.g.current_player() == opp &&
                                it.g.state().phase == catan::MAIN &&
                                std::find(ids, ids + n_legal, static_cast<std::uint8_t>(catan::END_TURN)) != ids + n_legal) {
                                it.g.act(catan::END_TURN);  // opponent plan stopped in MAIN before END_TURN: pass to our turn
                                ++positions_;
                                continue;
                            }
                            if (it.g.current_player() == seat && r_weight * it.w >= cfg_.ply2_min_w) {
                                Tree p2;
                                p2.seat = seat;
                                p2.mover = seat;
                                p2.depth = cfg_.ply2_depth;
                                p2.beam = cfg_.ply2_beam;
                                p2.topk = cfg_.ply2_topk;
                                p2.pmin = cfg_.ply2_pmin >= 0.0 ? cfg_.ply2_pmin : cfg_.pmin;
                                p2.refine = rec;
                                p2.ply2_alt = alt_id;
                                p2.weight = it.w;
                                p2.nodes.push_back(Node{it.g, 0.0, {}, false, 0.0});
                                p2.frontier.push_back(0);
                                trees_.push_back(std::move(p2));
                                ++ply2_trees_;
                            } else {
                                terms_.push_back({rec_tree, rec_node, it.w, it.g.current_player(),
                                                  it.g.current_player() != seat, rec, alt_id});
                                term_games_.push_back(it.g);
                            }
                            resolved = true;
                            break;
                        }
                        it.g.act(ids[0]);
                        ++positions_;
                    }
                    if (!resolved) at(ply2_alts_, alt_id).value += it.w * 0.5;
                }
            }
        }
    }
    if (static_cast<int>(trees_.size()) > before || !terms_.empty()) {
        depth_ = 0;
        phase_ = Phase::ply2_plan;
    } else {
        finish_ply2();
    }
}

void FastDeepSearch::finish_ply2() {
    for (Ply2Alt& alt : ply2_alts_) alt.base_value = alt.value;
    ply2_end_ = static_cast<int>(trees_.size());
    for (int ti = reply_end_; ti < ply2_end_; ++ti) {
        Tree& p2 = at(trees_, ti);
        const double v = node_value(p2, 0);                    // already for p2.seat (p2.mover == p2.seat)
        if (p2.ply2_alt >= 0) {
            at(ply2_alts_, p2.ply2_alt).value += p2.weight * v;
        } else {
            at(refines_, p2.refine).value += p2.weight * v;
        }
    }
    for (const Ply2Group& grp : ply2_groups_) {
        if (grp.alts.empty()) continue;
        double min_v = 2.0;
        int worst_alt = grp.alts.front();
        for (int alt_id : grp.alts) {
            const double av = at(ply2_alts_, alt_id).value;
            if (av < min_v) {
                min_v = av;
                worst_alt = alt_id;
            }
        }
        double worst_for_us = min_v;
        if (cfg_.ply2_opp_temp > 0.0 && grp.alts.size() >= 2) {
            double wsum = 0.0, vsum = 0.0;
            for (int alt_id : grp.alts) {
                const double av = at(ply2_alts_, alt_id).value;
                const double z = -(av - min_v) / cfg_.ply2_opp_temp;
                const double w = z > -50.0 ? std::exp(z) : 0.0;
                wsum += w;
                vsum += w * av;
            }
            if (wsum > 0.0) worst_for_us = vsum / wsum;
        }
        at(refines_, grp.refine).value += grp.weight * worst_for_us;
        if (cfg_.rollout_from_reply && grp.reply_roll >= 0) {
            auto& rr = at(refines_, grp.refine).roll_replies;
            for (ReplyEntry& e : rr) {
                if (e.world_idx == grp.reply_world && e.roll_outcome == grp.reply_roll) {
                    e.val_us = worst_for_us;
                    const auto& best_post = at(ply2_alts_, worst_alt).post_opp;
                    if (best_post.has_value() && !best_post->over()) {
                        e.post_opp.emplace(*best_post);
                        e.terminal = false;
                        e.valid = true;
                    }
                    break;
                }
            }
        }
    }
    for (int ti = 0; ti < roots_; ++ti) {
        Tree& t = at(trees_, ti);
        if (t.decided) continue;
        const auto& sel = ply2_moves_[static_cast<std::size_t>(ti)];
        if (sel.size() < 2) continue;
        const Node& root = at(t.nodes, 0);
        if (t.in_ply2.size() < t.q.size()) t.in_ply2.assign(t.q.size(), 0);
        for (int k : sel) {
            at(t.q, k) = line_value(t, root.kids[static_cast<std::size_t>(k)]);
            at(t.in_ply2, k) = 1;
        }
        std::vector<int> sorted_sel = sel;
        std::stable_sort(sorted_sel.begin(), sorted_sel.end(), [&](int a, int b) { return at(t.q, a) > at(t.q, b); });
        if (cfg_.ply2_keep_all) {
            std::vector<int> merged = sorted_sel;
            for (int k : t.alive) {
                if (std::find(merged.begin(), merged.end(), k) == merged.end()) merged.push_back(k);
            }
            t.alive = std::move(merged);
            t.checked = t.alive;
        } else {
            t.alive = std::move(sorted_sel);   // compare only moves refined on equal 3-ply terms
            t.checked = t.alive;
        }
    }
    start_ply3();
}

void FastDeepSearch::start_ply3() {
    if (cfg_.ply3_plans < 2 || ply2_end_ <= reply_end_ || ply2_groups_.empty()) {
        ply2_alts_.clear();
        ply2_groups_.clear();
        open_playoff();
        return;
    }
    ply3_moves_.assign(static_cast<std::size_t>(roots_), {});
    active_p3_rec_.assign(refines_.size(), 0);
    bool any_root = false;
    for (int ti = 0; ti < roots_; ++ti) {
        const Tree& t = at(trees_, ti);
        if (t.decided || t.refined.empty()) continue;
        const auto& sel2 = ply2_moves_[static_cast<std::size_t>(ti)];
        if (sel2.size() < 2) continue;
        // Take the top ply2-refined moves (already sorted at the front of t.alive)
        std::vector<int> p2_sorted;
        for (int k : t.alive) {
            if (t.in_ply2.size() > static_cast<std::size_t>(k) && at(t.in_ply2, k)) p2_sorted.push_back(k);
        }
        if (p2_sorted.size() < 2) continue;
        const double best = at(t.q, p2_sorted[0]);
        if (cfg_.ply3_gap > 0.0 && at(t.q, p2_sorted[1]) < best - cfg_.ply3_gap) continue;
        std::vector<int> sel3;
        for (int k : p2_sorted) {
            if (static_cast<int>(sel3.size()) >= cfg_.ply3_plans) break;
            if (cfg_.ply3_gap > 0.0 && at(t.q, k) < best - cfg_.ply3_gap) break;
            sel3.push_back(k);
        }
        if (sel3.size() < 2) continue;
        any_root = true;
        ply3_moves_[static_cast<std::size_t>(ti)] = sel3;
        const Node& root = at(t.nodes, 0);
        for (int k : sel3) {
            std::vector<std::pair<int, double>> ends;
            collect_refined(ti, root.kids[static_cast<std::size_t>(k)], 1.0, ends);
            for (const auto& [leaf, unused] : ends) {
                (void)unused;
                const auto it = t.refined.find(leaf);
                if (it != t.refined.end()) active_p3_rec_[static_cast<std::size_t>(it->second)] = 1;
            }
        }
    }
    if (!any_root) {
        ply2_alts_.clear();
        ply2_groups_.clear();
        open_playoff();
        return;
    }
    for (std::size_t rec = 0; rec < refines_.size(); ++rec) {
        if (active_p3_rec_[rec]) refines_[rec].value = refines_[rec].base_value;
    }
    for (Ply2Alt& alt : ply2_alts_) {
        const int rec = at(ply2_groups_, alt.group).refine;
        if (rec >= 0 && active_p3_rec_[static_cast<std::size_t>(rec)]) {
            alt.value = alt.base_value;
        }
    }

    const int before = static_cast<int>(trees_.size());
    for (int ti_p2 = reply_end_; ti_p2 < ply2_end_; ++ti_p2) {
        const int rec = at(trees_, ti_p2).refine;
        const int alt_id = at(trees_, ti_p2).ply2_alt;
        if (rec < 0 || alt_id < 0 || !active_p3_rec_[static_cast<std::size_t>(rec)]) continue;
        const int seat = at(trees_, ti_p2).seat;
        const int opp = 1 - seat;
        const double p2_w = at(trees_, ti_p2).weight;
        const double grp_w = at(ply2_groups_, at(ply2_alts_, alt_id).group).weight;
        const int rec_tree = at(refines_, rec).tree;
        const int rec_node = at(refines_, rec).node;

        if (grp_w * p2_w < cfg_.ply3_min_w) {
            // Tail branch below threshold: preserve exact 3-ply value without spawning 4-ply trees.
            const double v3 = node_value(at(trees_, ti_p2), 0);
            at(ply2_alts_, alt_id).value += p2_w * v3;
            continue;
        }
        const int p2_turn = at(at(trees_, ti_p2).nodes, 0).game.num_turns();
        std::vector<std::pair<int, double>> p2_ends;
        double term_us = 0.0;
        collect_reply_best(ti_p2, 0, p2_w, p2_ends, term_us);
        at(ply2_alts_, alt_id).value += term_us;
        std::vector<std::pair<FastGame, double>> leaf_games;
        leaf_games.reserve(p2_ends.size());
        for (const auto& [p2_leaf, w0] : p2_ends) {
            leaf_games.emplace_back(at(at(trees_, ti_p2).nodes, p2_leaf).game, w0);
        }
        for (auto& [start_g, w0] : leaf_games) {
            struct Item { double w; FastGame g; int chance_left; double opp_roll_p; };
            std::vector<Item> stack;
            stack.push_back({w0, std::move(start_g), 1, 1.0});
            while (!stack.empty()) {
                Item it = std::move(stack.back());
                stack.pop_back();
                bool resolved = false;
                for (int guard = 0; guard < 256; ++guard) {
                    if (it.g.winner() >= 0) {
                        at(ply2_alts_, alt_id).value += it.w * (it.g.winner() == seat ? 1.0 : 0.0);
                        resolved = true;
                        break;
                    }
                    if (it.g.over()) {
                        at(ply2_alts_, alt_id).value += it.w * 0.5;
                        resolved = true;
                        break;
                    }
                    if (it.g.chance_pending()) {
                        if (it.chance_left == 0) {
                            terms_.push_back({rec_tree, rec_node, it.w, it.g.current_player(),
                                              it.g.current_player() != seat, rec, alt_id});
                            term_games_.push_back(it.g);
                            resolved = true;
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
                            const double pk = w[k] / total;
                            stack.push_back({it.w * pk, std::move(o), it.chance_left - 1, pk});
                        }
                        resolved = true;
                        break;
                    }
                    std::uint8_t ids[catan::ACTIONS];
                    const int n_legal = it.g.legal(ids);
                    if (n_legal != 1) {
                        if (it.g.num_turns() == p2_turn && it.g.current_player() == seat &&
                            it.g.state().phase == catan::MAIN &&
                            std::find(ids, ids + n_legal, static_cast<std::uint8_t>(catan::END_TURN)) != ids + n_legal) {
                            it.g.act(catan::END_TURN);
                            ++positions_;
                            continue;
                        }
                        if (it.g.current_player() == opp && it.opp_roll_p >= 0.08) {
                            if (cfg_.opp_win_reach > 0 &&
                                it.g.target() - it.g.actual_points(opp) <= cfg_.opp_win_reach &&
                                winning_move(it.g, opp, cfg_.opp_win_depth, cfg_.opp_win_nodes) >= 0) {
                                ++opp_wins_found_;
                                resolved = true;
                                break;
                            }
                            Tree p3;
                            p3.seat = seat;
                            p3.mover = opp;
                            p3.depth = cfg_.ply3_depth;
                            p3.beam = cfg_.ply3_beam;
                            p3.topk = cfg_.ply3_topk;
                            p3.pmin = cfg_.ply3_pmin >= 0.0 ? cfg_.ply3_pmin : cfg_.pmin;
                            p3.refine = rec;
                            p3.ply2_alt = alt_id;
                            p3.weight = it.w;
                            p3.nodes.push_back(Node{it.g, 0.0, {}, false, 0.0});
                            p3.frontier.push_back(0);
                            trees_.push_back(std::move(p3));
                            ++ply3_trees_;
                        } else {
                            terms_.push_back({rec_tree, rec_node, it.w, it.g.current_player(),
                                              it.g.current_player() != seat, rec, alt_id});
                            term_games_.push_back(it.g);
                        }
                        resolved = true;
                        break;
                    }
                    it.g.act(ids[0]);
                    ++positions_;
                }
                if (!resolved) at(ply2_alts_, alt_id).value += it.w * 0.5;
            }
        }
    }
    if (static_cast<int>(trees_.size()) > before || !terms_.empty()) {
        depth_ = 0;
        phase_ = Phase::ply3_plan;
    } else {
        finish_ply3();
    }
}

void FastDeepSearch::finish_ply3() {
    for (int ti = ply2_end_; ti < static_cast<int>(trees_.size()); ++ti) {
        Tree& p3 = at(trees_, ti);
        const double v_opp = node_value(p3, 0);                // for opponent (p3.mover == opp)
        if (p3.ply2_alt >= 0) {
            at(ply2_alts_, p3.ply2_alt).value += p3.weight * (1.0 - v_opp);
        }
    }
    for (const Ply2Group& grp : ply2_groups_) {
        if (grp.alts.empty() || grp.refine < 0 || !active_p3_rec_[static_cast<std::size_t>(grp.refine)]) continue;
        double min_v = 2.0;
        int worst_alt = grp.alts.front();
        for (int alt_id : grp.alts) {
            const double av = at(ply2_alts_, alt_id).value;
            if (av < min_v) {
                min_v = av;
                worst_alt = alt_id;
            }
        }
        double worst_for_us = min_v;
        if (cfg_.ply2_opp_temp > 0.0 && grp.alts.size() >= 2) {
            double wsum = 0.0, vsum = 0.0;
            for (int alt_id : grp.alts) {
                const double av = at(ply2_alts_, alt_id).value;
                const double z = -(av - min_v) / cfg_.ply2_opp_temp;
                const double w = z > -50.0 ? std::exp(z) : 0.0;
                wsum += w;
                vsum += w * av;
            }
            if (wsum > 0.0) worst_for_us = vsum / wsum;
        }
        at(refines_, grp.refine).value += grp.weight * worst_for_us;
        if (cfg_.rollout_from_reply && grp.reply_roll >= 0) {
            auto& rr = at(refines_, grp.refine).roll_replies;
            for (ReplyEntry& e : rr) {
                if (e.world_idx == grp.reply_world && e.roll_outcome == grp.reply_roll) {
                    e.val_us = worst_for_us;
                    const auto& best_post = at(ply2_alts_, worst_alt).post_opp;
                    if (best_post.has_value() && !best_post->over()) {
                        e.post_opp.emplace(*best_post);
                        e.terminal = false;
                        e.valid = true;
                    }
                    break;
                }
            }
        }
    }
    ply2_alts_.clear();
    ply2_groups_.clear();
    for (int ti = 0; ti < roots_; ++ti) {
        Tree& t = at(trees_, ti);
        if (t.decided) continue;
        const auto& sel3 = ply3_moves_[static_cast<std::size_t>(ti)];
        if (sel3.size() < 2) continue;
        const Node& root = at(t.nodes, 0);
        for (int k : sel3) {
            at(t.q, k) = line_value(t, root.kids[static_cast<std::size_t>(k)]);
        }
        std::vector<int> sorted3 = sel3;
        std::stable_sort(sorted3.begin(), sorted3.end(), [&](int a, int b) { return at(t.q, a) > at(t.q, b); });
        // Keep the 4-ply winner at t.alive[0] (incumbent), followed by other alive moves for rollouts
        std::vector<int> merged = sorted3;
        for (int k : t.alive) {
            if (std::find(merged.begin(), merged.end(), k) == merged.end()) merged.push_back(k);
        }
        t.alive = std::move(merged);
        t.checked = t.alive;
    }
    open_playoff();
}

void FastDeepSearch::open_playoff() {
    for (int ti = 0; ti < roots_; ++ti) {
        Tree& t = at(trees_, ti);
        if (t.decided) continue;
        const double best = at(t.q, t.alive[0]);
        std::vector<int> in;
        for (int k : t.alive) {
            if (static_cast<int>(in.size()) >= cfg_.finalists || at(t.q, k) < best - cfg_.gap) break;
            in.push_back(k);
        }
        if (in.size() < 2 || cfg_.rounds <= 0 || cfg_.samples <= 0) {
            decide(ti, t.alive[0], best);
            continue;
        }
        t.alive = in;
        t.round = 0;
        // the root's moves are kept in the network's order, so the lowest index is the one it likes best
        t.incumbent = cfg_.net_anchor ? *std::min_element(in.begin(), in.end()) : in[0];
    }
    start_round();
}

void FastDeepSearch::start_round() {
    rollouts_.clear();
    for (int ti = 0; ti < roots_; ++ti) {
        Tree& t = at(trees_, ti);
        if (t.decided) continue;
        const Node& root = at(t.nodes, 0);
        int base_samples = cfg_.samples;
        if (cfg_.close_samples > 0 && cfg_.close_gap > 0.0 && t.alive.size() >= 2) {
            // Check minimax gap between top two alive moves
            double hi1 = -1e9, hi2 = -1e9;
            for (int k : t.alive) {
                const double v = at(t.q, k);
                if (v > hi1) { hi2 = hi1; hi1 = v; }
                else if (v > hi2) { hi2 = v; }
            }
            if (hi1 - hi2 <= cfg_.close_gap) base_samples = cfg_.close_samples;
        }
        const int n = base_samples << t.round;
        std::vector<std::uint64_t> seeds;
        for (int s = 0; s < n; ++s) seeds.push_back(random_.next());
        std::vector<int> perm;
        if (cfg_.stratify_roll) {
            perm.resize(static_cast<std::size_t>(n));
            std::iota(perm.begin(), perm.end(), 0);
            catan::Rng perm_rng(random_.next());
            for (int i = n - 1; i > 0; --i) {
                const int j = static_cast<int>(perm_rng.next() % static_cast<std::uint64_t>(i + 1));
                std::swap(perm[static_cast<std::size_t>(i)], perm[static_cast<std::size_t>(j)]);
            }
        }
        const bool started_post_roll = root.game.turn_player() == t.seat && !root.game.state().pre_roll &&
                                       root.game.state().phase != catan::PLACE_SETTLEMENT &&
                                       root.game.state().phase != catan::PLACE_ROAD;
        for (int k : t.alive) {
            for (int s = 0; s < n; ++s) {
                Rollout r{ti, k, root.game, catan::Rng(seeds[static_cast<std::size_t>(s)]), 0, false, 0.0, -1, false};
                const std::uint64_t seed = seeds[static_cast<std::size_t>(s)];
                r.dice = catan::Rng(seed ^ 0x2dd79a409a716c17ULL);
                r.cards = catan::Rng(seed ^ 0x1cb875d064a0ba11ULL);
                r.theft = catan::Rng(seed ^ 0xe133ab27fc80150dULL);
                r.opp_rng = catan::Rng(seed ^ 0x7a2b5c8d1e3f4a9bULL);
                r.own_turn = started_post_roll ? root.game.num_turns() : -1;
                r.sample_slot = cfg_.stratify_roll ? perm[static_cast<std::size_t>(s)] : s;
                r.sample_count = n;
                r.first_roll_done = false;
                // Follow the best line from this first move to where it stops (chance by this sample).
                const Child* c = &root.kids[static_cast<std::size_t>(k)];
                int leaf_id = -1;
                while (true) {
                    if (c->kind == 0) {
                        r.done = true;
                        r.value = c->terminal;
                        break;
                    }
                    int id = c->node;
                    if (c->kind == 2) {
                        catan::Rng& stream = !cfg_.streams ? r.random
                            : c->chance_phase == catan::ROLL ? r.dice
                            : c->chance_phase == catan::DEV_DRAW ? r.cards : r.theft;
                        double u = uniform(stream), acc = 0;
                        id = c->outcomes.back().second;
                        for (const auto& [p, o] : c->outcomes) {
                            acc += p;
                            if (u < acc) {
                                id = o;
                                break;
                            }
                        }
                    }
                    const Node& node = at(t.nodes, id);
                    if (node.kids.empty()) {
                        r.game = node.game;
                        leaf_id = id;
                        break;
                    }
                    c = best_refined_child(t, node);
                }
                if (!r.done) {
                    bool used_reply = false;
                    if (cfg_.rollout_from_reply && leaf_id >= 0) {
                        const auto it_ref = t.refined.find(leaf_id);
                        if (it_ref != t.refined.end()) {
                            const Refine& ref = at(refines_, it_ref->second);
                            const int ui = ref.wi_to_uniq.empty()
                                               ? 0
                                               : ref.wi_to_uniq[static_cast<std::size_t>((t.dealt + s) % static_cast<int>(ref.wi_to_uniq.size()))];
                            std::vector<const ReplyEntry*> w_entries;
                            double sum_p = 0.0;
                            bool all_ok = true;
                            for (const ReplyEntry& e : ref.roll_replies) {
                                if (e.world_idx != ui) continue;
                                if (!e.valid) { all_ok = false; break; }
                                w_entries.push_back(&e);
                                sum_p += e.prob;
                            }
                            if (all_ok && !w_entries.empty() && sum_p >= 0.999) {
                                std::sort(w_entries.begin(), w_entries.end(),
                                          [](const ReplyEntry* a, const ReplyEntry* b) { return a->roll_outcome < b->roll_outcome; });
                                catan::Rng& stream = cfg_.streams ? r.dice : r.random;
                                double u = (cfg_.stratify_roll && n > 1)
                                               ? (static_cast<double>(r.sample_slot) + uniform(stream)) / static_cast<double>(n)
                                               : uniform(stream);
                                r.first_roll_done = true;
                                const double target = u * sum_p;
                                double acc = 0.0, mean_v = 0.0;
                                const ReplyEntry* chosen = w_entries.back();
                                bool picked = false;
                                for (const ReplyEntry* ep : w_entries) {
                                    mean_v += ep->prob * ep->val_us;
                                    acc += ep->prob;
                                    if (!picked && target < acc) {
                                        chosen = ep;
                                        picked = true;
                                    }
                                }
                                mean_v /= sum_p;
                                if (cfg_.control) r.correction = chosen->val_us - mean_v;
                                if (chosen->terminal) {
                                    r.done = true;
                                    r.value = chosen->term_val - r.correction;
                                } else if (chosen->post_opp.has_value()) {
                                    const int leaf_turn = r.game.num_turns();
                                    r.game = *chosen->post_opp;
                                    const int lead = std::max(r.game.actual_points(0), r.game.actual_points(1));
                                    const bool close = r.game.target() - lead <= cfg_.end_reach;
                                    r.start_turn = r.game.num_turns();
                                    r.is_endgame = close;
                                    r.stop_turn = std::max(r.start_turn + 1, leaf_turn + (close ? cfg_.end_turns : cfg_.turns));
                                }
                                used_reply = true;
                            }
                        }
                    }
                    if (!used_reply) {
                        if (cfg_.worlds > 1) deal(r.game, t.seat, t, (t.dealt + s) % cfg_.worlds);
                        const int lead = std::max(r.game.actual_points(0), r.game.actual_points(1));
                        const bool close = r.game.target() - lead <= cfg_.end_reach;
                        r.start_turn = r.game.num_turns();
                        r.is_endgame = close;
                        r.stop_turn = r.start_turn + (close ? cfg_.end_turns : cfg_.turns);
                    }
                }
                rollouts_.push_back(std::move(r));
                ++playouts_;
            }
        }
        t.dealt += n;
    }
    if (rollouts_.empty()) {
        phase_ = Phase::finished;
    } else {
        phase_ = Phase::rollouts;
    }
}

void FastDeepSearch::end_round() {
    for (const Rollout& r : rollouts_) at(at(trees_, r.tree).results, r.first).push_back(r.value);
    rollouts_.clear();
    for (int ti = 0; ti < roots_; ++ti) {
        Tree& t = at(trees_, ti);
        if (t.decided) continue;
        const auto mean = [&](int k) {
            const auto& v = at(t.results, k);
            return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
        };
        const auto score = [&](int k) { return (1.0 - cfg_.blend) * at(t.q, k) + cfg_.blend * mean(k); };
        std::stable_sort(t.alive.begin(), t.alive.end(), [&](int a, int b) { return score(a) > score(b); });
        const int leader = t.alive[0];
        const auto& lead = at(t.results, leader);
        std::vector<int> keep{leader};
        const bool defend = (cfg_.margin_z > 0 || cfg_.anchor_se > 0 || cfg_.anchor_margin > 0) && t.incumbent >= 0;
        for (std::size_t j = 1; j < t.alive.size(); ++j) {
            if (defend && t.alive[j] == t.incumbent) {
                keep.push_back(t.alive[j]);   // keep the defended incumbent on equal paired samples across rounds
                continue;
            }
            const auto& mine = at(t.results, t.alive[j]);
            const std::size_t n = std::min(lead.size(), mine.size());
            double sum = 0, squares = 0;
            for (std::size_t s = 0; s < n; ++s) {
                const double d = lead[s] - mine[s];
                sum += d;
                squares += d * d;
            }
            const double gap = sum / static_cast<double>(n);
            const double var = std::max(0.0, squares / static_cast<double>(n) - gap * gap);
            const double se = std::sqrt(var / static_cast<double>(n)) + 1e-9;
            const bool behind = n >= 8 && gap > 0 && gap > cfg_.stop_z * se;   // clearly worse on the same luck
            if (!behind) keep.push_back(t.alive[j]);
        }
        ++t.round;
        if (keep.size() < 2 || t.round >= cfg_.rounds) {
            int pick = leader;
            if ((cfg_.anchor_se > 0 || cfg_.anchor_margin > 0 || cfg_.prior_se > 0) && t.incumbent >= 0) {
                // Pig's rule (+ optional Gaussian Bayes precision-weighted minimax+rollout posterior fusion):
                const auto& kept = at(t.results, t.incumbent);
                pick = t.incumbent;
                double best_gain = 0;
                for (int k : t.alive) {
                    if (k == t.incumbent) continue;
                    const auto& mine = at(t.results, k);
                    const std::size_t n = std::min(kept.size(), mine.size());
                    if (n < 2) continue;
                    double sum = 0, squares = 0;
                    for (std::size_t s = 0; s < n; ++s) {
                        const double d = mine[s] - kept[s];
                        sum += d;
                        squares += d * d;
                    }
                    const double nn = static_cast<double>(n);
                    const double mean_d = sum / nn;
                    const double se = std::sqrt(std::max(0.0, squares - sum * sum / nn) / (nn * (nn - 1)));
                    double adjusted = 0.0;
                    if (cfg_.prior_se > 0.0) {
                        const bool inc_p2 = t.in_ply2.size() > static_cast<std::size_t>(t.incumbent) && at(t.in_ply2, t.incumbent);
                        const bool k_p2 = t.in_ply2.size() > static_cast<std::size_t>(k) && at(t.in_ply2, k);
                        double mu0 = at(t.q, k) - at(t.q, t.incumbent);
                        if (inc_p2 != k_p2 && t.q_reply.size() == t.q.size()) {
                            mu0 = std::min(0.0, at(t.q_reply, k) - at(t.q_reply, t.incumbent));
                        }
                        const double tau0 = 1.0 / (cfg_.prior_se * cfg_.prior_se);
                        const double se_eff = std::max(se, 1e-4);
                        const double tau_r = 1.0 / (se_eff * se_eff);
                        const double mu_post = (tau0 * mu0 + tau_r * mean_d) / (tau0 + tau_r);
                        const double sigma_post = 1.0 / std::sqrt(tau0 + tau_r);
                        const double thresh = std::max(cfg_.anchor_margin, cfg_.anchor_se * sigma_post);
                        adjusted = mu_post - thresh;
                    } else {
                        const double thresh = std::max(cfg_.anchor_margin, cfg_.anchor_se * se);
                        const double q_diff = cfg_.q_bonus * (at(t.q, k) - at(t.q, t.incumbent));
                        adjusted = mean_d + q_diff - thresh;
                    }
                    if (adjusted > best_gain) best_gain = adjusted, pick = k;
                }
                for (int k : t.alive) at(t.q, k) = std::clamp(mean(k), 0.000001, 0.999999);
                t.checked = t.alive;
                decide(ti, pick, at(t.q, pick));
                continue;
            }
            if (cfg_.margin_z > 0 && t.incumbent >= 0 && leader != t.incumbent) {
                const auto& kept = at(t.results, t.incumbent);
                const std::size_t n = std::min(lead.size(), kept.size());
                double sum = 0, squares = 0;
                for (std::size_t s = 0; s < n; ++s) {
                    const double d = lead[s] - kept[s];
                    sum += d;
                    squares += d * d;
                }
                const double gap = n ? sum / static_cast<double>(n) : 0.0;
                const double var = n ? std::max(0.0, squares / static_cast<double>(n) - gap * gap) : 0.0;
                const double se = std::sqrt(var / static_cast<double>(std::max<std::size_t>(1, n))) + 1e-9;
                if (!(n > 0 && gap > cfg_.margin_z * se)) pick = t.incumbent;   // not clearly better: no switch
            }
            for (int k : t.alive) at(t.q, k) = std::clamp(score(k), 0.0, 1.0);
            t.checked = t.alive;
            decide(ti, pick, at(t.q, pick));
            continue;
        }
        const std::size_t next_keep = std::max<std::size_t>(2, (keep.size() + 1) / 2);
        if (keep.size() > next_keep) {
            const bool had_inc = defend && std::find(keep.begin(), keep.end(), t.incumbent) != keep.end();
            keep.resize(next_keep);
            if (had_inc && std::find(keep.begin(), keep.end(), t.incumbent) == keep.end()) {
                keep.back() = t.incumbent;
            }
        }
        t.alive = keep;
    }
    start_round();
}

void FastDeepSearch::advance_rollout(Rollout& r) {
    const int seat = at(trees_, r.tree).seat;
    std::uint8_t ids[catan::ACTIONS];
    while (!r.done) {
        FastGame& g = r.game;
        if (g.winner() >= 0) {
            r.done = true;
            r.value = (g.winner() == seat ? 1.0 : 0.0) - r.correction;
            return;
        }
        if (g.over()) {
            r.done = true;
            r.value = 0.5 - r.correction;
            return;
        }
        if (g.chance_pending()) {
            const auto phase = g.state().phase;
            catan::Rng& stream = !cfg_.streams ? r.random : phase == catan::ROLL ? r.dice : phase == catan::DEV_DRAW ? r.cards : r.theft;
            int outcome;
            if (cfg_.stratify_roll && phase == catan::ROLL && !r.first_roll_done && r.sample_count > 1) {
                r.first_roll_done = true;
                outcome = sample_stratified(g, stream, r.sample_slot, r.sample_count);
            } else {
                outcome = g.sample_outcome(stream);
            }
            ++r.moved;
            const bool use_control = cfg_.control &&
                                     (!r.is_endgame || cfg_.end_control) &&
                                     (cfg_.control_turns <= 0 || g.num_turns() < r.start_turn + cfg_.control_turns);
            if (use_control) {
                std::uint32_t w[11];
                const int slots = g.chance_weights(w);
                int open = 0;
                for (int k = 0; k < slots; ++k) open += w[k] != 0;
                if (open > 1) {
                    r.ctl_games.clear(), r.ctl_weight.clear(), r.ctl_fixed.clear(), r.ctl_slot.clear();
                    r.ctl_games.reserve(static_cast<std::size_t>(open));
                    for (int k = 0; k < slots; ++k) {
                        if (!w[k]) continue;
                        FastGame o = g;
                        o.resolve(k);
                        while (!o.over() && !o.chance_pending() && o.legal(ids) == 1) o.act(ids[0]);
                        ++r.moved;
                        r.ctl_fixed.push_back(o.winner() >= 0 ? (o.winner() == seat ? 1.0 : 0.0) : o.over() ? 0.5 : -1.0);
                        r.ctl_weight.push_back(static_cast<double>(w[k]));
                        r.ctl_slot.push_back(k);
                        r.ctl_games.push_back(std::move(o));
                    }
                    r.outcome = outcome;
                    if (std::any_of(r.ctl_fixed.begin(), r.ctl_fixed.end(), [](double v) { return v < 0; })) {
                        r.wants_control = true;
                        return;   // needs the critic on the outcomes; the event is resolved when they are back
                    }
                    double total = 0, mean = 0, realized = 0;   // every outcome ends the game: no network needed
                    for (std::size_t j = 0; j < r.ctl_fixed.size(); ++j) {
                        mean += r.ctl_weight[j] * r.ctl_fixed[j];
                        total += r.ctl_weight[j];
                        if (r.ctl_slot[j] == outcome) realized = r.ctl_fixed[j];
                    }
                    r.correction += realized - mean / total;
                }
            }
            g.resolve(outcome);
            r.last_win_check_turn = -1;
            continue;
        }
        const int n = g.legal(ids);
        if (n == 1) {
            g.act(ids[0]);
            ++r.moved;
            continue;
        }
        if (cfg_.end_own && r.own_turn >= 0 && g.num_turns() == r.own_turn && g.current_player() == seat &&
            g.state().phase == catan::MAIN &&
            std::find(ids, ids + n, static_cast<std::uint8_t>(catan::END_TURN)) != ids + n) {
            g.act(catan::END_TURN);   // the plan chose this turn; it ends here
            ++r.moved;
            continue;
        }
        if (cfg_.rollout_win_reach > 0 && r.last_win_check_turn != g.num_turns()) {
            r.last_win_check_turn = g.num_turns();
            const int mover = g.current_player();
            if (g.target() - g.actual_points(mover) <= cfg_.rollout_win_reach &&
                winning_move_pure(g, mover, 6, 400, r.moved) >= 0) {
                r.done = true;
                r.value = (mover == seat ? 1.0 : 0.0) - r.correction;
                return;
            }
        }
        r.wants_value = g.num_turns() >= r.stop_turn;
        return;  // needs the actor (or, at the stop, the critic)
    }
}

std::pair<int, int> FastDeepSearch::next() {
    policy_req_.clear();
    value_req_.clear();
    while (true) {
        if (phase_ == Phase::plan || phase_ == Phase::reply_plan || phase_ == Phase::ply2_plan || phase_ == Phase::ply3_plan) {
            const int first = phase_ == Phase::plan ? 0 : phase_ == Phase::reply_plan ? roots_ : phase_ == Phase::ply2_plan ? reply_end_ : ply2_end_;
            const int last = phase_ == Phase::plan ? roots_ : static_cast<int>(trees_.size());
            for (int ti = first; ti < last; ++ti) {
                for (int id : at(trees_, ti).frontier) policy_req_.push_back({ti, id});
            }
            if (!policy_req_.empty()) return {static_cast<int>(policy_req_.size()), 0};
            const int ch = phase_ == Phase::plan ? 1 : phase_ == Phase::reply_plan ? cfg_.reply_chance : phase_ == Phase::ply2_plan ? cfg_.ply2_chance : cfg_.ply3_chance;
            gather_leaves(first, last, ch);
            phase_ = phase_ == Phase::plan ? Phase::leaves : phase_ == Phase::reply_plan ? Phase::reply_leaves : phase_ == Phase::ply2_plan ? Phase::ply2_leaves : Phase::ply3_leaves;
            continue;
        }
        if (phase_ == Phase::leaves || phase_ == Phase::reply_leaves || phase_ == Phase::ply2_leaves || phase_ == Phase::ply3_leaves) {
            for (std::size_t i = 0; i < terms_.size(); ++i) value_req_.push_back({&term_games_[i], terms_[i].view});
            if (!value_req_.empty()) return {0, static_cast<int>(value_req_.size())};
            if (phase_ == Phase::leaves) {
                after_leaves();
            } else if (phase_ == Phase::reply_leaves) {
                finish_replies();
            } else if (phase_ == Phase::ply2_leaves) {
                finish_ply2();
            } else {
                finish_ply3();
            }
            continue;
        }
        if (phase_ == Phase::rollouts) {
            // Each play-out steps on its own (its game, its random numbers), so they advance on separate threads.
            parallel_for(static_cast<int>(rollouts_.size()), cfg_.threads, [&](int i) {
                Rollout& r = at(rollouts_, i);
                if (!r.done && !r.wants_move_val) advance_rollout(r);
            });
            for (int i = 0; i < static_cast<int>(rollouts_.size()); ++i) {
                Rollout& r = at(rollouts_, i);
                positions_ += r.moved;
                r.moved = 0;
                if (r.done) continue;
                if (r.wants_move_val) {
                    r.request = static_cast<int>(value_req_.size());
                    for (std::size_t j = 0; j < r.mv_games.size(); ++j) {
                        if (r.mv_fixed[j] < 0) value_req_.push_back({&r.mv_games[j], r.mv_games[j].current_player()});
                    }
                } else if (r.wants_control) {
                    r.request = static_cast<int>(value_req_.size());
                    for (std::size_t j = 0; j < r.ctl_games.size(); ++j) {
                        if (r.ctl_fixed[j] < 0) value_req_.push_back({&r.ctl_games[j], r.ctl_games[j].current_player()});
                    }
                } else if (r.wants_value) {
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
            end_round();
            continue;
        }
        return {0, 0};
    }
}

void FastDeepSearch::encode(float* tiles, float* nodes, float* edges, float* players, float* global,
                            std::uint8_t* mask, float* v_tiles, float* v_nodes, float* v_edges,
                            float* v_players, float* v_global, float* v_oracle) const {
    const std::size_t ms = FastLayout::get().flat_size;
    const ObsShape shape = obs_shape(cfg_.observation);
    const auto tile_row = static_cast<std::size_t>(19 * shape.tile), node_row = static_cast<std::size_t>(54 * shape.node);
    const auto edge_row = static_cast<std::size_t>(72 * shape.edge), player_row = static_cast<std::size_t>(2 * shape.player);
    const auto global_row = static_cast<std::size_t>(shape.global);
    parallel_for(static_cast<int>(policy_req_.size()), cfg_.threads, [&](int k) {
        const auto i = static_cast<std::size_t>(k);
        const auto [ti, id] = policy_req_[i];
        const FastGame& g = ti >= 0 ? at(at(trees_, ti).nodes, id).game : at(rollouts_, id).game;
        g.encode(g.current_player(), tiles + i * tile_row, nodes + i * node_row, edges + i * edge_row,
                 players + i * player_row, global + i * global_row, mask + i * ms, cfg_.observation);
    });
    parallel_for(static_cast<int>(value_req_.size()), cfg_.threads, [&](int k) {
        const auto i = static_cast<std::size_t>(k);
        const auto [g, seat] = value_req_[i];
        g->encode(seat, v_tiles + i * tile_row, v_nodes + i * node_row, v_edges + i * edge_row,
                  v_players + i * player_row, v_global + i * global_row, nullptr, cfg_.observation);
        g->encode_oracle(seat, v_oracle + i * static_cast<std::size_t>(GraphObsSpec::kOracleFeatures));
    });
}

void FastDeepSearch::feed(const float* logp, const float* win) {
    const std::size_t ms = FastLayout::get().flat_size;
    policy_evals_ += static_cast<std::int64_t>(policy_req_.size());
    value_evals_ += static_cast<std::int64_t>(value_req_.size());
    if (phase_ == Phase::plan || phase_ == Phase::reply_plan || phase_ == Phase::ply2_plan || phase_ == Phase::ply3_plan) {
        const int first = phase_ == Phase::plan ? 0 : phase_ == Phase::reply_plan ? roots_ : phase_ == Phase::ply2_plan ? reply_end_ : ply2_end_;
        const int last = phase_ == Phase::plan ? roots_ : static_cast<int>(trees_.size());
        for (std::size_t i = 0; i < policy_req_.size(); ++i) {
            const auto [ti, id] = policy_req_[i];
            expand_plan(at(trees_, ti), id, logp + i * ms);
        }
        for (int ti = first; ti < last; ++ti) {
            Tree& t = at(trees_, ti);
            t.frontier.clear();
            std::sort(t.fresh.begin(), t.fresh.end(), [&](int a, int b) { return at(t.nodes, a).logp > at(t.nodes, b).logp; });
            for (std::size_t k = 0; k < t.fresh.size(); ++k) {
                (static_cast<int>(k) < t.beam ? t.frontier : t.leaves).push_back(t.fresh[k]);
            }
            t.fresh.clear();
        }
        ++depth_;
        return;
    }
    if (phase_ == Phase::leaves) {
        apply_terms(win);
        after_leaves();
        return;
    }
    if (phase_ == Phase::reply_leaves) {
        apply_terms(win);
        finish_replies();
        return;
    }
    if (phase_ == Phase::ply2_leaves) {
        apply_terms(win);
        finish_ply2();
        return;
    }
    if (phase_ == Phase::ply3_leaves) {
        apply_terms(win);
        finish_ply3();
        return;
    }
    if (phase_ == Phase::rollouts) {
        // First resolve any pending value requests (wants_move_val, wants_control, wants_value) from THIS tick,
        // AND apply policy requests (which may either act immediately or open wants_move_val for next tick).
        parallel_for(static_cast<int>(rollouts_.size()), cfg_.threads, [&](int ri) {
            Rollout& r = at(rollouts_, ri);
            const int seat = at(trees_, r.tree).seat;
            if (!r.done && r.wants_move_val && r.request >= 0) {
                int at_req = r.request;
                double v[2] = {0.5, 0.5};
                for (std::size_t j = 0; j < 2; ++j) {
                    if (r.mv_fixed[j] >= 0.0) {
                        v[j] = r.mv_fixed[j];
                    } else {
                        double val = win[at_req++];
                        if (r.mv_games[j].current_player() != r.mv_mover) val = 1.0 - val;
                        v[j] = val;
                    }
                }
                const int pick = (v[1] > v[0]) ? r.mv_ids[1] : r.mv_ids[0];
                r.game.act(pick);
                ++r.moved;
                r.wants_move_val = false;
                r.mv_games.clear();
                r.request = -1;
            } else if (!r.done && r.wants_control && r.request >= 0) {
                // what the outcome that happens is worth over the average outcome, for the searching seat
                double total = 0, mean = 0, realized = 0;
                int at_req = r.request;
                for (std::size_t j = 0; j < r.ctl_games.size(); ++j) {
                    double v = r.ctl_fixed[j];
                    if (v < 0) {
                        v = win[at_req++];
                        if (r.ctl_games[j].current_player() != seat) v = 1.0 - v;
                    }
                    mean += r.ctl_weight[j] * v;
                    total += r.ctl_weight[j];
                    if (r.ctl_slot[j] == r.outcome) realized = v;
                }
                r.correction += realized - mean / total;
                r.game.resolve(r.outcome);
                r.last_win_check_turn = -1;
                r.wants_control = false;
                r.ctl_games.clear();
                r.request = -1;
            } else if (!r.done && r.wants_value && r.request >= 0) {
                const double v = win[r.request];
                r.value = (r.game.current_player() == seat ? v : 1.0 - v) - r.correction;
                r.done = true;
                r.request = -1;
            }
        });
        // Now process policy requests (note: rollouts in policy_req_ had wants_move_val/control/value all false)
        parallel_for(static_cast<int>(policy_req_.size()), cfg_.threads, [&](int req) {
            const auto i = static_cast<std::size_t>(req);
            Rollout& r = at(rollouts_, policy_req_[i].second);
            const int seat = at(trees_, r.tree).seat;
            const int mover = r.game.current_player();
            const bool is_opp = mover != seat;
            const double temp = is_opp ? cfg_.opp_temp : cfg_.own_temp;
            const float* row = logp + i * ms;
            if (cfg_.rollout_val_ratio > 0.0 && cfg_.greedy && temp <= 0.0) {
                std::uint8_t ids[catan::ACTIONS];
                const int n = r.game.legal(ids);
                if (n >= 2) {
                    int id1 = ids[0], id2 = ids[1];
                    float lp1 = -1e30f, lp2 = -1e30f;
                    for (int k = 0; k < n; ++k) {
                        const int idx = r.game.flat_index(ids[k]);
                        const float lp = idx >= 0 ? row[idx] : -1e30f;
                        if (lp > lp1) {
                            lp2 = lp1; id2 = id1;
                            lp1 = lp;  id1 = ids[k];
                        } else if (lp > lp2) {
                            lp2 = lp;  id2 = ids[k];
                        }
                    }
                    if (std::exp(static_cast<double>(lp2 - lp1)) >= cfg_.rollout_val_ratio) {
                        FastGame g1 = r.game; g1.act(id1);
                        FastGame g2 = r.game; g2.act(id2);
                        std::uint8_t fids[catan::ACTIONS];
                        while (!g1.over() && !g1.chance_pending() && g1.legal(fids) == 1) g1.act(fids[0]);
                        while (!g2.over() && !g2.chance_pending() && g2.legal(fids) == 1) g2.act(fids[0]);
                        if (g1.winner() == mover) {
                            r.game.act(id1);
                            r.request = -1;
                            return;
                        }
                        if (g2.winner() == mover) {
                            r.game.act(id2);
                            r.request = -1;
                            return;
                        }
                        if (!g1.chance_pending() && !g2.chance_pending()) {
                            const double f0 = g1.winner() >= 0 ? (g1.winner() == mover ? 1.0 : 0.0) : g1.over() ? 0.5 : -1.0;
                            const double f1 = g2.winner() >= 0 ? (g2.winner() == mover ? 1.0 : 0.0) : g2.over() ? 0.5 : -1.0;
                            if (f0 >= 0.0 && f1 >= 0.0) {
                                r.game.act(f1 > f0 ? id2 : id1);
                                r.request = -1;
                                return;
                            }
                            r.mv_mover = mover;
                            r.mv_ids = {id1, id2};
                            r.mv_fixed = {f0, f1};
                            r.mv_games.clear();
                            r.mv_games.push_back(std::move(g1));
                            r.mv_games.push_back(std::move(g2));
                            r.wants_move_val = true;
                            r.request = -1;
                            return;
                        }
                    }
                }
            }
            catan::Rng& rng = is_opp ? r.opp_rng : r.random;
            const int pick = pick_rollout_move(r.game, row, cfg_.greedy, temp, rng);
            r.game.act(pick);
            r.request = -1;
        });
        positions_ += static_cast<std::int64_t>(policy_req_.size());
    }
}

FastRolloutJudge::FastRolloutJudge(FastRolloutConfig config, std::uint64_t seed)
    : cfg_(config), random_(seed) {}

void FastRolloutJudge::start(const std::vector<FastGame>& boards, const std::vector<int>& groups,
                             const std::vector<int>& seats) {
    rollouts_.clear();
    policy_req_.clear();
    value_req_.clear();
    num_boards_ = static_cast<int>(boards.size());
    const int S = std::max(1, cfg_.samples);
    results_.assign(static_cast<std::size_t>(num_boards_ * S), 0.5);
    if (boards.empty()) {
        active_ = false;
        return;
    }
    int max_group = 0;
    for (int g : groups) max_group = std::max(max_group, g);
    const int num_groups = max_group + 1;
    std::vector<std::vector<std::uint64_t>> group_seeds(static_cast<std::size_t>(num_groups));
    std::vector<std::vector<int>> group_perms(static_cast<std::size_t>(num_groups));
    for (int gr = 0; gr < num_groups; ++gr) {
        auto& gs = group_seeds[static_cast<std::size_t>(gr)];
        gs.reserve(static_cast<std::size_t>(S));
        for (int s = 0; s < S; ++s) gs.push_back(random_.next());
        auto& gp = group_perms[static_cast<std::size_t>(gr)];
        gp.resize(static_cast<std::size_t>(S));
        std::iota(gp.begin(), gp.end(), 0);
        if (cfg_.stratify_roll && S > 1) {
            catan::Rng prng(random_.next());
            for (int i = S - 1; i > 0; --i) {
                const int j = static_cast<int>(prng.next() % static_cast<std::uint64_t>(i + 1));
                std::swap(gp[static_cast<std::size_t>(i)], gp[static_cast<std::size_t>(j)]);
            }
        }
    }
    rollouts_.reserve(static_cast<std::size_t>(num_boards_ * S));
    for (int b = 0; b < num_boards_; ++b) {
        const int gr = groups[static_cast<std::size_t>(b)];
        const int seat = seats[static_cast<std::size_t>(b)];
        const auto& gs = group_seeds[static_cast<std::size_t>(gr)];
        const auto& gp = group_perms[static_cast<std::size_t>(gr)];
        for (int s = 0; s < S; ++s) {
            Rollout r(b, s, seat, boards[static_cast<std::size_t>(b)]);
            const std::uint64_t seed = gs[static_cast<std::size_t>(s)];
            if (cfg_.redeal_hidden) {
                const int opp = 1 - seat;
                const auto held = r.game.development_cards(opp);
                const int count = std::accumulate(held.begin(), held.end(), 0);
                if (count > 0) {
                    const auto deck = r.game.development_deck();
                    std::array<int, 5> pool{};
                    for (std::size_t c = 0; c < 5; ++c) pool[c] = held[c] + deck[c];
                    const int cap = std::max(0, r.game.target() - 1 - r.game.public_points(opp));
                    const int non_vp = pool[0] + pool[1] + pool[2] + pool[3];
                    catan::Rng drng(seed ^ 0x9E3779B97F4A7C15ULL);
                    std::array<int, 5> hand{};
                    bool ok = false;
                    for (int attempt = 0; attempt < 64; ++attempt) {
                        hand.fill(0);
                        std::array<int, 5> left = pool;
                        if (cap == 0 && non_vp >= count) left[4] = 0;
                        for (int k = 0; k < count; ++k) {
                            int tot = left[0] + left[1] + left[2] + left[3] + left[4];
                            if (tot <= 0) break;
                            int pick_n = static_cast<int>(drng.next() % static_cast<std::uint64_t>(tot));
                            std::size_t pick = 0;
                            for (std::size_t c = 0; c < 5; ++c) {
                                if (pick_n < left[c]) { pick = c; break; }
                                pick_n -= left[c];
                            }
                            ++hand[pick];
                            --left[pick];
                        }
                        if (hand[4] <= cap) { ok = true; break; }
                    }
                    if (!ok && non_vp + cap >= count) {
                        hand.fill(0);
                        std::array<int, 5> left = pool;
                        if (cap == 0) left[4] = 0;
                        for (int k = 0; k < count; ++k) {
                            if (hand[4] >= cap) left[4] = 0;
                            int tot = left[0] + left[1] + left[2] + left[3] + left[4];
                            if (tot <= 0) break;
                            int pick_n = static_cast<int>(drng.next() % static_cast<std::uint64_t>(tot));
                            std::size_t pick = 0;
                            for (std::size_t c = 0; c < 5; ++c) {
                                if (pick_n < left[c]) { pick = c; break; }
                                pick_n -= left[c];
                            }
                            ++hand[pick];
                            --left[pick];
                        }
                    }
                    r.game.set_development_cards(opp, hand);
                }
            }
            r.random = catan::Rng(seed);
            r.dice = catan::Rng(seed ^ 0x2dd79a409a716c17ULL);
            r.cards = catan::Rng(seed ^ 0x1cb875d064a0ba11ULL);
            r.theft = catan::Rng(seed ^ 0xe133ab27fc80150dULL);
            r.opp_rng = catan::Rng(seed ^ 0x7a2b5c8d1e3f4a9bULL);
            r.start_turn = r.game.num_turns();
            r.stop_turn = r.start_turn + cfg_.turns;
            r.sample_slot = gp[static_cast<std::size_t>(s)];
            r.sample_count = S;
            rollouts_.push_back(std::move(r));
        }
    }
    active_ = true;
}

void FastRolloutJudge::advance_rollout(Rollout& r) {
    std::uint8_t ids[catan::ACTIONS];
    while (!r.done) {
        FastGame& g = r.game;
        if (g.winner() >= 0) {
            r.done = true;
            r.value = (g.winner() == r.seat ? 1.0 : 0.0) - r.correction;
            return;
        }
        if (g.over()) {
            r.done = true;
            r.value = 0.5 - r.correction;
            return;
        }
        if (g.chance_pending()) {
            const auto phase = g.state().phase;
            catan::Rng& stream = !cfg_.streams ? r.random
                : phase == catan::ROLL ? r.dice : phase == catan::DEV_DRAW ? r.cards : r.theft;
            int outcome;
            if (cfg_.stratify_roll && phase == catan::ROLL && !r.first_roll_done && r.sample_count > 1) {
                r.first_roll_done = true;
                outcome = sample_stratified(g, stream, r.sample_slot, r.sample_count);
            } else {
                outcome = g.sample_outcome(stream);
            }
            ++r.moved;
            const bool use_control = cfg_.control &&
                                     (cfg_.control_turns <= 0 || g.num_turns() < r.start_turn + cfg_.control_turns);
            if (use_control) {
                std::uint32_t w[11];
                const int slots = g.chance_weights(w);
                int open = 0;
                for (int k = 0; k < slots; ++k) open += w[k] != 0;
                if (open > 1) {
                    r.ctl_games.clear(), r.ctl_weight.clear(), r.ctl_fixed.clear(), r.ctl_slot.clear();
                    r.ctl_games.reserve(static_cast<std::size_t>(open));
                    for (int k = 0; k < slots; ++k) {
                        if (!w[k]) continue;
                        FastGame o = g;
                        o.resolve(k);
                        while (!o.over() && !o.chance_pending() && o.legal(ids) == 1) o.act(ids[0]);
                        ++r.moved;
                        r.ctl_fixed.push_back(o.winner() >= 0 ? (o.winner() == r.seat ? 1.0 : 0.0) : o.over() ? 0.5 : -1.0);
                        r.ctl_weight.push_back(static_cast<double>(w[k]));
                        r.ctl_slot.push_back(k);
                        r.ctl_games.push_back(std::move(o));
                    }
                    r.outcome = outcome;
                    if (std::any_of(r.ctl_fixed.begin(), r.ctl_fixed.end(), [](double v) { return v < 0; })) {
                        r.wants_control = true;
                        return;
                    }
                    double total = 0, mean = 0, realized = 0;
                    for (std::size_t j = 0; j < r.ctl_fixed.size(); ++j) {
                        mean += r.ctl_weight[j] * r.ctl_fixed[j];
                        total += r.ctl_weight[j];
                        if (r.ctl_slot[j] == outcome) realized = r.ctl_fixed[j];
                    }
                    r.correction += realized - mean / total;
                }
            }
            g.resolve(outcome);
            continue;
        }
        const int n = g.legal(ids);
        if (n == 1) {
            g.act(ids[0]);
            ++r.moved;
            continue;
        }
        r.wants_value = g.num_turns() >= r.stop_turn;
        return;
    }
}

std::pair<int, int> FastRolloutJudge::next() {
    policy_req_.clear();
    value_req_.clear();
    if (!active_) return {0, 0};
    parallel_for(static_cast<int>(rollouts_.size()), cfg_.threads, [&](int i) {
        Rollout& r = at(rollouts_, i);
        if (!r.done) advance_rollout(r);
    });
    for (int i = 0; i < static_cast<int>(rollouts_.size()); ++i) {
        Rollout& r = at(rollouts_, i);
        positions_ += r.moved;
        r.moved = 0;
        if (r.done) continue;
        if (r.wants_control) {
            r.request = static_cast<int>(value_req_.size());
            for (std::size_t j = 0; j < r.ctl_games.size(); ++j) {
                if (r.ctl_fixed[j] < 0) value_req_.push_back({&r.ctl_games[j], r.ctl_games[j].current_player()});
            }
        } else if (r.wants_value) {
            r.request = static_cast<int>(value_req_.size());
            value_req_.push_back({&r.game, r.game.current_player()});
        } else {
            r.request = static_cast<int>(policy_req_.size());
            policy_req_.push_back(i);
        }
    }
    if (!policy_req_.empty() || !value_req_.empty()) {
        return {static_cast<int>(policy_req_.size()), static_cast<int>(value_req_.size())};
    }
    const int S = std::max(1, cfg_.samples);
    for (const Rollout& r : rollouts_) {
        results_[static_cast<std::size_t>(r.board * S + r.sample)] = r.value;
    }
    rollouts_.clear();
    active_ = false;
    return {0, 0};
}

void FastRolloutJudge::encode(float* tiles, float* nodes, float* edges, float* players, float* global,
                              std::uint8_t* mask, float* v_tiles, float* v_nodes, float* v_edges,
                              float* v_players, float* v_global, float* v_oracle) const {
    const std::size_t ms = FastLayout::get().flat_size;
    const ObsShape shape = obs_shape(cfg_.observation);
    const auto tile_row = static_cast<std::size_t>(19 * shape.tile), node_row = static_cast<std::size_t>(54 * shape.node);
    const auto edge_row = static_cast<std::size_t>(72 * shape.edge), player_row = static_cast<std::size_t>(2 * shape.player);
    const auto global_row = static_cast<std::size_t>(shape.global);
    parallel_for(static_cast<int>(policy_req_.size()), cfg_.threads, [&](int k) {
        const auto i = static_cast<std::size_t>(k);
        const FastGame& g = at(rollouts_, policy_req_[i]).game;
        g.encode(g.current_player(), tiles + i * tile_row, nodes + i * node_row, edges + i * edge_row,
                 players + i * player_row, global + i * global_row, mask + i * ms, cfg_.observation);
    });
    parallel_for(static_cast<int>(value_req_.size()), cfg_.threads, [&](int k) {
        const auto i = static_cast<std::size_t>(k);
        const auto [g, seat] = value_req_[i];
        g->encode(seat, v_tiles + i * tile_row, v_nodes + i * node_row, v_edges + i * edge_row,
                  v_players + i * player_row, v_global + i * global_row, nullptr, cfg_.observation);
        g->encode_oracle(seat, v_oracle + i * static_cast<std::size_t>(GraphObsSpec::kOracleFeatures));
    });
}

void FastRolloutJudge::feed(const float* logp, const float* win) {
    const std::size_t ms = FastLayout::get().flat_size;
    policy_evals_ += static_cast<std::int64_t>(policy_req_.size());
    value_evals_ += static_cast<std::int64_t>(value_req_.size());
    parallel_for(static_cast<int>(policy_req_.size()), cfg_.threads, [&](int req) {
        const auto i = static_cast<std::size_t>(req);
        Rollout& r = at(rollouts_, policy_req_[i]);
        const bool is_opp = r.game.current_player() != r.seat;
        const double temp = is_opp ? cfg_.opp_temp : cfg_.own_temp;
        catan::Rng& rng = is_opp ? r.opp_rng : r.random;
        const int pick = pick_rollout_move(r.game, logp + i * ms, cfg_.greedy, temp, rng);
        r.game.act(pick);
    });
    positions_ += static_cast<std::int64_t>(policy_req_.size());
    parallel_for(static_cast<int>(rollouts_.size()), cfg_.threads, [&](int ri) {
        Rollout& r = at(rollouts_, ri);
        if (!r.done && r.wants_control && r.request >= 0) {
            double total = 0, mean = 0, realized = 0;
            int at_req = r.request;
            for (std::size_t j = 0; j < r.ctl_games.size(); ++j) {
                double v = r.ctl_fixed[j];
                if (v < 0) {
                    v = win[at_req++];
                    if (r.ctl_games[j].current_player() != r.seat) v = 1.0 - v;
                }
                mean += r.ctl_weight[j] * v;
                total += r.ctl_weight[j];
                if (r.ctl_slot[j] == r.outcome) realized = v;
            }
            r.correction += realized - mean / total;
            r.game.resolve(r.outcome);
            r.wants_control = false;
            r.ctl_games.clear();
        } else if (!r.done && r.wants_value && r.request >= 0) {
            const double v = win[r.request];
            r.value = (r.game.current_player() == r.seat ? v : 1.0 - v) - r.correction;
            r.done = true;
        }
        r.request = -1;
    });
}

}  // namespace cppanatron
