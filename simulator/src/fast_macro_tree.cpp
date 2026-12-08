#include "cppanatron/fast_macro_tree.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "cppanatron/graph_obs.hpp"
#include "cppanatron/parallel.hpp"

namespace cppanatron {
namespace {

double uniform(catan::Rng& rng) { return static_cast<double>(rng.next() >> 11) * 0x1.0p-53; }

template <class T>
auto& at(T& v, int i) {
    return v[static_cast<std::size_t>(i)];
}

template <class T>
const auto& at(const T& v, int i) {
    return v[static_cast<std::size_t>(i)];
}

void advance_forced(FastGame& g, std::int64_t& positions) {
    std::uint8_t ids[catan::ACTIONS];
    for (int guard = 0; guard < 128; ++guard) {
        if (g.over() || g.chance_pending()) return;
        const int n = g.legal(ids);
        if (n != 1) return;
        g.act(ids[0]);
        ++positions;
    }
}

}  // namespace

FastMacroTreeSearch::FastMacroTreeSearch(FastMacroTreeConfig config, std::uint64_t seed)
    : cfg_(config), random_(seed) {}

std::uint64_t FastMacroTreeSearch::state_key(const FastGame& g) {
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

void FastMacroTreeSearch::deal(FastGame& world, int seat, const std::array<double, 5>& guess, bool has_guess,
                               std::uint64_t world_seed, int which) const {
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
    const bool use_guess = has_guess && alpha > 0.0 && (cfg_.guess_mask & 31) != 0;
    for (std::size_t c = 0; c < 5; ++c) {
        if (!use_guess) {
            weight[c] = 1.0;
        } else {
            const double unif = static_cast<double>(count) * static_cast<double>(pool[c]) /
                                static_cast<double>(std::max(1, pool_total));
            const bool masked = ((cfg_.guess_mask >> c) & 1) != 0;
            const double eff = masked ? ((1.0 - alpha) * unif + alpha * guess[c]) : unif;
            weight[c] = std::max(0.05, eff) / std::max(1, pool[c]);
        }
    }
    if (cfg_.bayes_belief > 0.0) {
        const int last_b = world.last_dev_bought_turn(opp);
        const int age = last_b >= 0 ? std::max(0, world.completed_turns() - last_b) : 0;
        const int opp_turns = std::min(8, age / 2);
        if (opp_turns > 0) {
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
    catan::Rng rng(world_seed + 0x9E3779B97F4A7C15ULL * static_cast<std::uint64_t>(which + 1));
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

int FastMacroTreeSearch::winning_move(const FastGame& root, int seat, int max_depth, int max_nodes) {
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
            ++positions_;
            --budget;
            if (g.winner() == seat) return flat;
            if (g.over() || g.chance_pending() || g.current_player() != seat || depth + 1 >= max_depth) continue;
            if (!seen.emplace(state_key(g), 1).second) continue;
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

int FastMacroTreeSearch::make_child_node(MacroTree& tr, FastGame g, int turn_depth, int first_flat,
                                         double prior, double init_val) {
    const int id = static_cast<int>(tr.nodes.size());
    Node nd(std::move(g));
    nd.turn_depth = turn_depth;
    nd.first_flat = first_flat;
    nd.prior = prior;
    nd.init_value = init_val;
    if (nd.game.winner() >= 0) {
        nd.kind = Kind::terminal;
        nd.value = nd.game.winner() == tr.seat ? 1.0 : 0.0;
        nd.init_value = nd.value;
    } else if (nd.game.over()) {
        nd.kind = Kind::terminal;
        nd.value = 0.5;
        nd.init_value = 0.5;
    } else if (nd.game.chance_pending()) {
        nd.kind = Kind::chance;
        nd.mover = nd.game.current_player();
        std::uint32_t w[11];
        const int slots = nd.game.chance_weights(w);
        double total = 0.0;
        for (int k = 0; k < slots; ++k) total += static_cast<double>(w[k]);
        for (int k = 0; k < slots; ++k) {
            if (!w[k]) continue;
            nd.outcomes.push_back(k);
            nd.probs.push_back(total > 0.0 ? static_cast<double>(w[k]) / total : 1.0);
            nd.kids.push_back(-1);
        }
    } else {
        nd.kind = Kind::decision;
        nd.mover = nd.game.current_player();
        // Check deterministic forced win at decision nodes near target VP
        const int reach = (nd.mover == tr.seat) ? cfg_.win_reach : cfg_.opp_win_reach;
        if (reach > 0 && nd.game.target() - nd.game.actual_points(nd.mover) <= reach) {
            const int md = (nd.mover == tr.seat) ? cfg_.win_depth : cfg_.opp_win_depth;
            const int mn = (nd.mover == tr.seat) ? cfg_.win_nodes : cfg_.opp_win_nodes;
            if (winning_move(nd.game, nd.mover, md, mn) >= 0) {
                nd.kind = Kind::terminal;
                nd.value = (nd.mover == tr.seat) ? 1.0 : 0.0;
                nd.init_value = nd.value;
                if (nd.mover == tr.seat) ++wins_found_;
                else ++opp_wins_found_;
            }
        }
    }
    tr.nodes.push_back(std::move(nd));
    return id;
}

void FastMacroTreeSearch::enqueue_beam(int ti, int ni, const SimPath* waiter) {
    MacroTree& tr = at(trees_, ti);
    Node& nd = at(tr.nodes, ni);
    if (nd.expanding && nd.beam_job >= 0) {
        if (waiter != nullptr) at(jobs_, nd.beam_job).waiters.push_back(*waiter);
        return;
    }
    const bool is_root = (ni == 0);
    BeamJob job;
    job.tree_idx = ti;
    job.node_idx = ni;
    job.mover = nd.game.current_player();
    job.max_depth = is_root ? cfg_.root_depth : cfg_.int_depth;
    job.beam_width = is_root ? cfg_.root_beam : cfg_.int_beam;
    job.topk = is_root ? cfg_.root_topk : cfg_.int_topk;
    job.pmin = is_root ? cfg_.root_pmin : cfg_.int_pmin;
    job.keep_k = is_root ? cfg_.root_k : cfg_.int_k;
    job.is_root = is_root;
    job.cur_depth = 0;
    job.frontier.push_back(BeamState{nd.game, 0.0, -1, nd.game.num_turns()});
    if (waiter != nullptr) job.waiters.push_back(*waiter);
    nd.expanding = true;
    nd.beam_job = static_cast<int>(jobs_.size());
    jobs_.push_back(std::move(job));
    ++macro_expansions_;
}

void FastMacroTreeSearch::start(const std::vector<FastGame>& roots, const std::vector<std::array<double, 5>>& guess) {
    trees_.clear();
    jobs_.clear();
    policy_req_.clear();
    val_reqs_.clear();
    num_games_ = static_cast<int>(roots.size());
    game_decided_.assign(roots.size(), false);
    choices_.assign(roots.size(), -1);
    root_values_.assign(roots.size(), 0.5);
    game_root_moves_.assign(roots.size(), {});

    for (std::size_t gi = 0; gi < roots.size(); ++gi) {
        const FastGame& g = roots[gi];
        if (g.over() || g.chance_pending()) {
            game_decided_[gi] = true;
            continue;
        }
        std::uint8_t ids[catan::ACTIONS];
        const int n_legal = g.legal(ids);
        if (n_legal <= 0) {
            game_decided_[gi] = true;
            continue;
        }
        if (n_legal == 1) {
            choices_[gi] = g.flat_index(ids[0]);
            root_values_[gi] = 0.5;
            game_decided_[gi] = true;
            continue;
        }
        const int seat = g.current_player();
        if (cfg_.win_reach > 0 && g.target() - g.actual_points(seat) <= cfg_.win_reach) {
            const int win_flat = winning_move(g, seat, cfg_.win_depth, cfg_.win_nodes);
            if (win_flat >= 0) {
                choices_[gi] = win_flat;
                root_values_[gi] = 1.0;
                game_decided_[gi] = true;
                ++wins_found_;
                continue;
            }
        }
        const bool has_g = gi < guess.size();
        const std::array<double, 5> g_arr = has_g ? guess[gi] : std::array<double, 5>{};
        const auto opp_held = g.development_cards(1 - seat);
        const int opp_cards = std::accumulate(opp_held.begin(), opp_held.end(), 0);
        const int n_worlds = (opp_cards > 0 && cfg_.worlds > 1) ? std::min(cfg_.worlds, 8) : 1;
        const std::uint64_t wseed = random_.next();

        std::vector<std::pair<std::array<int, 5>, FastGame>> uniq;
        std::vector<int> mults;
        if (n_worlds == 1) {
            FastGame w = g;
            deal(w, seat, g_arr, has_g, wseed, 0);
            uniq.emplace_back(w.development_cards(1 - seat), std::move(w));
            mults.push_back(1);
        } else {
            for (int wi = 0; wi < n_worlds; ++wi) {
                FastGame w = g;
                deal(w, seat, g_arr, has_g, wseed, wi);
                const auto h = w.development_cards(1 - seat);
                const auto it = std::find_if(uniq.begin(), uniq.end(), [&](const auto& p) { return p.first == h; });
                if (it == uniq.end()) {
                    uniq.emplace_back(h, std::move(w));
                    mults.push_back(1);
                } else {
                    ++mults[static_cast<std::size_t>(it - uniq.begin())];
                }
            }
        }
        const int n_uniq = static_cast<int>(uniq.size());
        const int sims_per_world = std::max(0, (cfg_.sims + n_uniq - 1) / n_uniq);
        for (int ui = 0; ui < n_uniq; ++ui) {
            MacroTree tr;
            tr.game_idx = static_cast<int>(gi);
            tr.seat = seat;
            tr.world_mult = mults[static_cast<std::size_t>(ui)];
            tr.sims_done = 0;
            tr.sims_target = sims_per_world;
            tr.root_turn = uniq[static_cast<std::size_t>(ui)].second.num_turns();
            Node root_nd(std::move(uniq[static_cast<std::size_t>(ui)].second));
            root_nd.kind = Kind::decision;
            root_nd.mover = seat;
            root_nd.turn_depth = 0;
            tr.nodes.push_back(std::move(root_nd));
            const int ti = static_cast<int>(trees_.size());
            trees_.push_back(std::move(tr));
            enqueue_beam(ti, 0, nullptr);
        }
    }

    if (jobs_.empty()) {
        finish();
    } else {
        phase_ = Phase::beam_plan;
    }
}

void FastMacroTreeSearch::step_beam_jobs(const float* logp) {
    const std::size_t ms = FastLayout::get().flat_size;
    std::vector<std::vector<BeamState>> next_frontiers(jobs_.size());
    std::uint8_t ids[catan::ACTIONS];

    for (std::size_t r = 0; r < policy_req_.size(); ++r) {
        const auto [ji, fi] = policy_req_[r];
        BeamJob& job = at(jobs_, ji);
        const BeamState& st = job.frontier[static_cast<std::size_t>(fi)];
        const float* row = logp + r * ms;
        const int n_legal = st.game.legal(ids);
        std::vector<std::pair<double, int>> ranked;
        ranked.reserve(static_cast<std::size_t>(n_legal));
        double best_lp = -1e30;
        for (int k = 0; k < n_legal; ++k) {
            const int flat = st.game.flat_index(ids[k]);
            const double lp = flat >= 0 ? static_cast<double>(row[flat]) : -1e30;
            if (lp > best_lp) best_lp = lp;
            ranked.push_back({lp, ids[k]});
        }
        std::stable_sort(ranked.begin(), ranked.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        const double lp_cut = job.pmin > 0.0 ? std::log(job.pmin) : -1e30;
        const int max_k = std::min<int>(job.topk, static_cast<int>(ranked.size()));
        for (int k = 0; k < max_k; ++k) {
            if (k > 0 && ranked[static_cast<std::size_t>(k)].first < lp_cut) break;
            const int fast_id = ranked[static_cast<std::size_t>(k)].second;
            const int flat = st.game.flat_index(fast_id);
            FastGame ng = st.game;
            ng.act(fast_id);
            ++positions_;
            advance_forced(ng, positions_);
            const int first_f = st.first_flat >= 0 ? st.first_flat : flat;
            const double nlp = st.logp + ranked[static_cast<std::size_t>(k)].first;
            const bool done_turn = ng.over() || ng.chance_pending() || ng.current_player() != job.mover ||
                                   ng.num_turns() != st.turn_start;
            if (done_turn) {
                job.leaves.push_back(BeamState{std::move(ng), nlp, first_f, st.turn_start});
            } else if (job.cur_depth + 1 >= job.max_depth) {
                // Depth cap reached while still in mover's turn: finish with END_TURN if legal so macro-action completes the turn
                std::uint8_t mids[catan::ACTIONS];
                const int mn = ng.legal(mids);
                if (ng.state().phase == catan::MAIN &&
                    std::find(mids, mids + mn, static_cast<std::uint8_t>(catan::END_TURN)) != mids + mn) {
                    ng.act(catan::END_TURN);
                    ++positions_;
                    advance_forced(ng, positions_);
                }
                job.leaves.push_back(BeamState{std::move(ng), nlp, first_f, st.turn_start});
            } else {
                const std::uint64_t sk = state_key(ng);
                // At root, distinguish states reached via different first moves so each first_flat keeps its best line
                const std::uint64_t key_dedup = job.is_root ? (sk ^ (static_cast<std::uint64_t>(first_f + 1) * 0x9E3779B97F4A7C15ULL)) : sk;
                auto it = job.seen.find(key_dedup);
                if (it == job.seen.end()) {
                    const int idx = static_cast<int>(next_frontiers[static_cast<std::size_t>(ji)].size());
                    job.seen.emplace(key_dedup, idx);
                    next_frontiers[static_cast<std::size_t>(ji)].push_back(BeamState{std::move(ng), nlp, first_f, st.turn_start});
                }
            }
        }
    }

    bool any_frontier = false;
    for (std::size_t ji = 0; ji < jobs_.size(); ++ji) {
        BeamJob& job = jobs_[ji];
        auto& nf = next_frontiers[ji];
        if (static_cast<int>(nf.size()) > job.beam_width) {
            std::stable_sort(nf.begin(), nf.end(),
                             [](const BeamState& a, const BeamState& b) { return a.logp > b.logp; });
            nf.erase(nf.begin() + job.beam_width, nf.end());
        }
        job.frontier = std::move(nf);
        job.seen.clear();
        ++job.cur_depth;
        if (!job.frontier.empty()) any_frontier = true;
    }

    if (!any_frontier) {
        prepare_beam_values();
    }
}

void FastMacroTreeSearch::prepare_beam_values() {
    // Keep any static depth-capped requests already in val_reqs_, append BeamJob leaf evals.
    for (std::size_t ji = 0; ji < jobs_.size(); ++ji) {
        BeamJob& job = jobs_[ji];
        const int root_seat = at(trees_, job.tree_idx).seat;
        // Deduplicate leaves before value eval to save GPU work!
        std::vector<BeamState> dedup;
        dedup.reserve(job.leaves.size());
        std::unordered_map<std::uint64_t, std::size_t> seen_leaf;
        for (auto& lf : job.leaves) {
            const std::uint64_t sk = state_key(lf.game);
            const std::uint64_t dk = job.is_root ? (sk ^ (static_cast<std::uint64_t>(lf.first_flat + 1) * 0x9E3779B97F4A7C15ULL)) : sk;
            auto it = seen_leaf.find(dk);
            if (it == seen_leaf.end()) {
                seen_leaf.emplace(dk, dedup.size());
                dedup.push_back(std::move(lf));
            } else if (lf.logp > dedup[it->second].logp) {
                dedup[it->second] = std::move(lf);
            }
        }
        job.leaves = std::move(dedup);
        for (std::size_t li = 0; li < job.leaves.size(); ++li) {
            const FastGame& g = job.leaves[li].game;
            if (!g.over()) {
                const int view = g.current_player();
                val_reqs_.push_back(ValReq{0, static_cast<int>(ji), static_cast<int>(li), view, view != root_seat, g, {}});
            }
        }
    }
    phase_ = Phase::beam_val;
}

double FastMacroTreeSearch::chance_q(const MacroTree& tr, int ni) const {
    const Node& nd = at(tr.nodes, ni);
    double acc = 0.0;
    for (std::size_t j = 0; j < nd.probs.size(); ++j) {
        const int cid = nd.kids[j];
        const double cv = (cid >= 0 && at(tr.nodes, cid).visits > 0) ? at(tr.nodes, cid).q() : nd.init_value;
        acc += nd.probs[j] * cv;
    }
    return acc;
}

double FastMacroTreeSearch::decision_minimax_q(const MacroTree& tr, int ni) const {
    const Node& nd = at(tr.nodes, ni);
    if (nd.kids.empty()) return nd.init_value;
    const bool mover_is_us = (nd.mover == tr.seat);
    double best = mover_is_us ? -1e30 : 1e30;
    for (int cid : nd.kids) {
        const double cv = at(tr.nodes, cid).q();
        if (mover_is_us ? (cv > best) : (cv < best)) best = cv;
    }
    return best;
}

void FastMacroTreeSearch::backup(int ti, const std::vector<int>& path, double v_root) {
    MacroTree& tr = at(trees_, ti);
    double cur_v = v_root;
    // Bottom-up backup: chance nodes maintain exact probability-weighted expectation
    // (using pre-roll init_value for unvisited outcomes) so a single extreme roll (e.g. Robber 7)
    // never causes 100% whiplash on the parent move's Q-value. When minimax_backup is enabled,
    // expanded decision nodes maintain exact max (us) / min (opponent) over children (best-first
    // expectiminimax) instead of diluting sharp refutations with MCTS visit averages.
    for (int idx = static_cast<int>(path.size()) - 1; idx >= 0; --idx) {
        const int ni = path[static_cast<std::size_t>(idx)];
        Node& nd = at(tr.nodes, ni);
        if (nd.out > 0) --nd.out;
        ++nd.visits;
        if (nd.kind == Kind::chance && !nd.probs.empty()) {
            const double exact_v = chance_q(tr, ni);
            nd.total = exact_v * static_cast<double>(nd.visits);
            cur_v = exact_v;
        } else if (cfg_.minimax_backup && nd.kind == Kind::decision && nd.expanded && !nd.kids.empty()) {
            const double exact_v = decision_minimax_q(tr, ni);
            nd.total = exact_v * static_cast<double>(nd.visits);
            cur_v = exact_v;
        } else {
            nd.total += cur_v;
        }
    }
    ++tr.sims_done;
    ++simulations_;
}

void FastMacroTreeSearch::finish_beam_values(const float* win) {
    // Gather leaf values (from root_seat's perspective) per BeamJob
    std::vector<std::vector<double>> leaf_vals(jobs_.size());
    for (std::size_t ji = 0; ji < jobs_.size(); ++ji) {
        const BeamJob& job = jobs_[ji];
        const int root_seat = at(trees_, job.tree_idx).seat;
        leaf_vals[ji].resize(job.leaves.size(), 0.5);
        for (std::size_t li = 0; li < job.leaves.size(); ++li) {
            const FastGame& g = job.leaves[li].game;
            if (g.winner() >= 0) {
                leaf_vals[ji][li] = (g.winner() == root_seat) ? 1.0 : 0.0;
            } else if (g.over()) {
                leaf_vals[ji][li] = 0.5;
            }
        }
    }
    for (std::size_t vi = 0; vi < val_reqs_.size(); ++vi) {
        const ValReq& req = val_reqs_[vi];
        const double v_root = req.flip ? (1.0 - static_cast<double>(win[vi])) : static_cast<double>(win[vi]);
        if (req.kind == 0) {
            leaf_vals[static_cast<std::size_t>(req.job_idx)][static_cast<std::size_t>(req.leaf_idx)] = v_root;
        } else {
            backup(req.path.tree_idx, req.path.nodes, v_root);
        }
    }

    // Install macro children for each finished BeamJob and back up waiting simulations
    for (std::size_t ji = 0; ji < jobs_.size(); ++ji) {
        BeamJob& job = jobs_[ji];
        MacroTree& tr = at(trees_, job.tree_idx);
        const int seat = tr.seat;
        const bool mover_is_us = (job.mover == seat);
        const int parent_td = at(tr.nodes, job.node_idx).turn_depth;

        struct Cand {
            int leaf_idx;
            int first_flat;
            double v_root;
            double v_mover;
            double logp;
        };
        std::vector<Cand> cands;
        if (job.is_root) {
            // Group by first_flat: each distinct first move keeps its best end-of-turn leaf!
            std::unordered_map<int, std::size_t> by_flat;
            for (std::size_t li = 0; li < job.leaves.size(); ++li) {
                const double vr = leaf_vals[ji][li];
                const double vm = mover_is_us ? vr : (1.0 - vr);
                const int ff = job.leaves[li].first_flat;
                auto it = by_flat.find(ff);
                if (it == by_flat.end()) {
                    by_flat.emplace(ff, cands.size());
                    cands.push_back(Cand{static_cast<int>(li), ff, vr, vm, job.leaves[li].logp});
                } else if (vm > cands[it->second].v_mover) {
                    cands[it->second] = Cand{static_cast<int>(li), ff, vr, vm, job.leaves[li].logp};
                }
            }
        } else {
            cands.reserve(job.leaves.size());
            for (std::size_t li = 0; li < job.leaves.size(); ++li) {
                const double vr = leaf_vals[ji][li];
                const double vm = mover_is_us ? vr : (1.0 - vr);
                cands.push_back(Cand{static_cast<int>(li), job.leaves[li].first_flat, vr, vm, job.leaves[li].logp});
            }
        }

        std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            if (a.v_mover != b.v_mover) return a.v_mover > b.v_mover;
            return a.logp > b.logp;
        });
        if (static_cast<int>(cands.size()) > job.keep_k) {
            cands.resize(static_cast<std::size_t>(job.keep_k));
        }

        // Softmax priors from v_mover over prior_temp
        std::vector<double> priors(cands.size(), 1.0);
        if (!cands.empty()) {
            const double best_vm = cands.front().v_mover;
            const double temp = std::max(1e-3, cfg_.prior_temp);
            double sum_p = 0.0;
            for (std::size_t k = 0; k < cands.size(); ++k) {
                const double z = (cands[k].v_mover - best_vm) / temp;
                priors[k] = z > -50.0 ? std::exp(z) : 0.0;
                sum_p += priors[k];
            }
            for (double& p : priors) p = sum_p > 0.0 ? p / sum_p : 1.0 / static_cast<double>(cands.size());
        }

        std::vector<int> child_ids;
        child_ids.reserve(cands.size());
        for (std::size_t k = 0; k < cands.size(); ++k) {
            FastGame cg = std::move(job.leaves[static_cast<std::size_t>(cands[k].leaf_idx)].game);
            const int cid = make_child_node(tr, std::move(cg), parent_td + 1, cands[k].first_flat, priors[k], cands[k].v_root);
            child_ids.push_back(cid);
        }

        Node& parent = at(tr.nodes, job.node_idx);
        parent.kids = std::move(child_ids);
        parent.expanded = true;
        parent.expanding = false;
        parent.beam_job = -1;
        const double best_v_root = (cfg_.minimax_backup && !parent.kids.empty())
                                       ? decision_minimax_q(tr, job.node_idx)
                                       : (cands.empty() ? parent.init_value : cands.front().v_root);
        parent.init_value = best_v_root;

        if (job.is_root) {
            parent.visits = 1;
            parent.total = best_v_root;
            // Skip sims if only 1 move or clear winner above early_gap
            if (cands.size() <= 1 || (cfg_.early_gap > 0.0 && cands.size() >= 2 &&
                                      cands[0].v_mover - cands[1].v_mover > cfg_.early_gap)) {
                tr.sims_done = tr.sims_target;
            }
        }
        for (const SimPath& sp : job.waiters) {
            backup(sp.tree_idx, sp.nodes, best_v_root);
        }
    }

    jobs_.clear();
    val_reqs_.clear();
    select_wave();
}

void FastMacroTreeSearch::select_wave() {
    bool any_work = false;
    const int max_wave = std::max(1, cfg_.wave);

    for (int ti = 0; ti < static_cast<int>(trees_.size()); ++ti) {
        MacroTree& tr = at(trees_, ti);
        if (tr.sims_done >= tr.sims_target) continue;
        const int todo = std::min(max_wave, tr.sims_target - tr.sims_done);

        for (int s = 0; s < todo; ++s) {
            std::vector<int> path;
            int cur = 0;
            bool stopped = false;

            for (int depth_guard = 0; depth_guard < 128; ++depth_guard) {
                path.push_back(cur);
                at(tr.nodes, cur).out += 1;
                const Kind k = at(tr.nodes, cur).kind;

                if (k == Kind::terminal) {
                    const double tv = at(tr.nodes, cur).value;
                    backup(ti, path, tv);
                    stopped = true;
                    break;
                }
                if (k == Kind::chance) {
                    const std::size_t m = at(tr.nodes, cur).probs.size();
                    if (m == 0) {
                        backup(ti, path, at(tr.nodes, cur).init_value);
                        stopped = true;
                        break;
                    }
                    const double parent_n = static_cast<double>(at(tr.nodes, cur).visits + at(tr.nodes, cur).out);
                    int best_j = 0;
                    double best_lag = -1e30;
                    for (std::size_t j = 0; j < m; ++j) {
                        const int cid = at(tr.nodes, cur).kids[j];
                        const double cn = cid >= 0 ? static_cast<double>(at(tr.nodes, cid).visits + at(tr.nodes, cid).out) : 0.0;
                        const double lag = at(tr.nodes, cur).probs[j] - cn / std::max(1.0, parent_n);
                        if (lag > best_lag) {
                            best_lag = lag;
                            best_j = static_cast<int>(j);
                        }
                    }
                    int cid = at(tr.nodes, cur).kids[static_cast<std::size_t>(best_j)];
                    if (cid < 0) {
                        FastGame og = at(tr.nodes, cur).game;
                        const int outcome = at(tr.nodes, cur).outcomes[static_cast<std::size_t>(best_j)];
                        const int next_td = at(tr.nodes, cur).turn_depth;
                        const double parent_iv = at(tr.nodes, cur).init_value;
                        og.resolve(outcome);
                        ++positions_;
                        advance_forced(og, positions_);
                        cid = make_child_node(tr, std::move(og), next_td, -1, 1.0, parent_iv);
                        at(tr.nodes, cur).kids[static_cast<std::size_t>(best_j)] = cid;
                    }
                    cur = cid;
                    continue;
                }
                // Kind::decision
                if (!at(tr.nodes, cur).expanded) {
                    if (at(tr.nodes, cur).turn_depth >= cfg_.max_turns) {
                        const FastGame& lg = at(tr.nodes, cur).game;
                        const int view = lg.current_player();
                        val_reqs_.push_back(ValReq{1, -1, -1, view, view != tr.seat, lg, SimPath{ti, std::move(path)}});
                        any_work = true;
                    } else {
                        SimPath sp{ti, std::move(path)};
                        enqueue_beam(ti, cur, &sp);
                        any_work = true;
                    }
                    stopped = true;
                    break;
                }
                if (at(tr.nodes, cur).kids.empty()) {
                    backup(ti, path, at(tr.nodes, cur).init_value);
                    stopped = true;
                    break;
                }
                const Node& nd = at(tr.nodes, cur);
                const bool mover_is_us = (nd.mover == tr.seat);
                const double sqrt_n = std::sqrt(static_cast<double>(std::max(1, nd.visits + nd.out)));
                int best_cid = nd.kids.front();
                double best_score = -1e30;
                for (int cid : nd.kids) {
                    const Node& ch = at(tr.nodes, cid);
                    const double q_root = ch.q();
                    const double q_mover = mover_is_us ? q_root : (1.0 - q_root);
                    const double u = cfg_.c_puct * ch.prior * sqrt_n / (1.0 + static_cast<double>(ch.visits + ch.out));
                    const double sc = q_mover + u;
                    if (sc > best_score) {
                        best_score = sc;
                        best_cid = cid;
                    }
                }
                cur = best_cid;
            }
            if (!stopped) {
                backup(ti, path, at(tr.nodes, cur).q());
            }
        }
    }

    if (!jobs_.empty()) {
        phase_ = Phase::beam_plan;
    } else if (!val_reqs_.empty()) {
        phase_ = Phase::beam_val;
    } else if (!any_work) {
        // Check if any tree still has sims remaining (e.g. if all sims hit terminals in this wave)
        bool more = false;
        for (const MacroTree& tr : trees_) {
            if (tr.sims_done < tr.sims_target) {
                more = true;
                break;
            }
        }
        if (more) {
            select_wave();
        } else {
            finish();
        }
    }
}

void FastMacroTreeSearch::finish() {
    struct Agg {
        double visits{};
        double q_sum{};
        double w_sum{};
        double init_sum{};
    };
    std::vector<std::unordered_map<int, Agg>> by_game(static_cast<std::size_t>(num_games_));
    for (const MacroTree& tr : trees_) {
        if (tr.nodes.empty()) continue;
        const Node& root = tr.nodes.front();
        const double mw = static_cast<double>(tr.world_mult);
        auto& tbl = by_game[static_cast<std::size_t>(tr.game_idx)];
        for (int cid : root.kids) {
            const Node& ch = at(tr.nodes, cid);
            Agg& a = tbl[ch.first_flat];
            a.visits += mw * static_cast<double>(ch.visits);
            a.q_sum += mw * ch.q();
            a.w_sum += mw;
            a.init_sum += mw * ch.init_value;
        }
    }

    for (int gi = 0; gi < num_games_; ++gi) {
        if (game_decided_[static_cast<std::size_t>(gi)]) continue;
        const auto& tbl = by_game[static_cast<std::size_t>(gi)];
        if (tbl.empty()) continue;
        double max_vis = 0.0;
        for (const auto& [flat, agg] : tbl) {
            (void)flat;
            if (agg.visits > max_vis) max_vis = agg.visits;
        }
        const double vis_floor = max_vis > 0.0 ? 0.25 * max_vis : 0.0;
        int best_flat = -1;
        double best_q = -1.0;
        double best_vis = -1.0;
        auto& moves_out = game_root_moves_[static_cast<std::size_t>(gi)];
        moves_out.clear();
        for (const auto& [flat, agg] : tbl) {
            const double q = agg.w_sum > 0.0 ? agg.q_sum / agg.w_sum : 0.5;
            moves_out.push_back({flat, q});
            if (agg.visits + 1e-9 >= vis_floor) {
                if (best_flat < 0 || q > best_q + 1e-12 || (std::abs(q - best_q) <= 1e-12 && agg.visits > best_vis)) {
                    best_flat = flat;
                    best_q = q;
                    best_vis = agg.visits;
                }
            }
        }
        std::stable_sort(moves_out.begin(), moves_out.end(),
                         [](const auto& a, const auto& b) { return a.second > b.second; });
        choices_[static_cast<std::size_t>(gi)] = best_flat;
        root_values_[static_cast<std::size_t>(gi)] = best_q;
    }
    phase_ = Phase::finished;
}

std::pair<int, int> FastMacroTreeSearch::next() {
    policy_req_.clear();
    if (phase_ == Phase::finished || phase_ == Phase::idle) return {0, 0};

    while (phase_ != Phase::finished) {
        if (phase_ == Phase::beam_plan) {
            policy_req_.clear();
            for (int ji = 0; ji < static_cast<int>(jobs_.size()); ++ji) {
                const BeamJob& job = at(jobs_, ji);
                for (int fi = 0; fi < static_cast<int>(job.frontier.size()); ++fi) {
                    policy_req_.push_back({ji, fi});
                }
            }
            if (!policy_req_.empty()) {
                return {static_cast<int>(policy_req_.size()), 0};
            }
            prepare_beam_values();
        }
        if (phase_ == Phase::beam_val) {
            if (!val_reqs_.empty()) {
                return {0, static_cast<int>(val_reqs_.size())};
            }
            finish_beam_values(nullptr);
        }
    }
    return {0, 0};
}

void FastMacroTreeSearch::encode(float* tiles, float* nodes, float* edges, float* players, float* global,
                                 std::uint8_t* mask, float* v_tiles, float* v_nodes, float* v_edges,
                                 float* v_players, float* v_global, float* v_oracle) const {
    const std::size_t ms = FastLayout::get().flat_size;
    const ObsShape shape = obs_shape(cfg_.observation);
    const auto tile_row = static_cast<std::size_t>(19 * shape.tile);
    const auto node_row = static_cast<std::size_t>(54 * shape.node);
    const auto edge_row = static_cast<std::size_t>(72 * shape.edge);
    const auto player_row = static_cast<std::size_t>(2 * shape.player);
    const auto global_row = static_cast<std::size_t>(shape.global);

    parallel_for(static_cast<int>(policy_req_.size()), cfg_.threads, [&](int k) {
        const auto i = static_cast<std::size_t>(k);
        const auto [ji, fi] = policy_req_[i];
        const FastGame& g = at(jobs_, ji).frontier[static_cast<std::size_t>(fi)].game;
        g.encode(g.current_player(), tiles + i * tile_row, nodes + i * node_row, edges + i * edge_row,
                 players + i * player_row, global + i * global_row, mask + i * ms, cfg_.observation);
    });
    parallel_for(static_cast<int>(val_reqs_.size()), cfg_.threads, [&](int k) {
        const auto i = static_cast<std::size_t>(k);
        const ValReq& req = val_reqs_[i];
        req.game.encode(req.view, v_tiles + i * tile_row, v_nodes + i * node_row, v_edges + i * edge_row,
                        v_players + i * player_row, v_global + i * global_row, nullptr, cfg_.observation);
        req.game.encode_oracle(req.view, v_oracle + i * static_cast<std::size_t>(GraphObsSpec::kOracleFeatures));
    });
}

void FastMacroTreeSearch::feed(const float* logp, const float* win) {
    policy_evals_ += static_cast<std::int64_t>(policy_req_.size());
    value_evals_ += static_cast<std::int64_t>(val_reqs_.size());
    if (phase_ == Phase::beam_plan) {
        step_beam_jobs(logp);
    } else if (phase_ == Phase::beam_val) {
        finish_beam_values(win);
    }
}

std::vector<std::pair<int, double>> FastMacroTreeSearch::root_moves(int i) const {
    if (i < 0 || i >= static_cast<int>(game_root_moves_.size())) return {};
    return game_root_moves_[static_cast<std::size_t>(i)];
}

std::vector<std::tuple<int, double, FastGame>> FastMacroTreeSearch::root_candidates(int i) const {
    std::vector<std::tuple<int, double, FastGame>> out;
    if (i < 0 || i >= num_games_ || game_decided_[static_cast<std::size_t>(i)]) return out;
    // Map each first_flat to a representative end-of-turn FastGame from the first matching world
    std::unordered_map<int, const FastGame*> end_by_flat;
    for (const MacroTree& tr : trees_) {
        if (tr.game_idx != i || tr.nodes.empty()) continue;
        const Node& root = tr.nodes.front();
        for (int cid : root.kids) {
            const Node& ch = at(tr.nodes, cid);
            if (end_by_flat.find(ch.first_flat) == end_by_flat.end()) {
                end_by_flat.emplace(ch.first_flat, &ch.game);
            }
        }
    }
    const int inc_flat = choices_[static_cast<std::size_t>(i)];
    const auto& moves = game_root_moves_[static_cast<std::size_t>(i)];
    // Put PUCT incumbent first (index 0), then remaining moves by Q descending
    for (const auto& [flat, q] : moves) {
        if (flat != inc_flat) continue;
        auto it = end_by_flat.find(flat);
        if (it != end_by_flat.end()) out.emplace_back(flat, q, *it->second);
        break;
    }
    for (const auto& [flat, q] : moves) {
        if (flat == inc_flat) continue;
        auto it = end_by_flat.find(flat);
        if (it != end_by_flat.end()) out.emplace_back(flat, q, *it->second);
    }
    return out;
}

}  // namespace cppanatron
