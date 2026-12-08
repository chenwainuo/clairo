#include "bindings.hpp"

#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <nanobind/stl/array.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include "cppanatron/dice.hpp"
#include "cppanatron/fast_deep.hpp"
#include "cppanatron/fast_tree.hpp"
#include "cppanatron/fast_macro_tree.hpp"
#include "cppanatron/fast_game.hpp"
#include "cppanatron/fast_opening.hpp"
#include "cppanatron/fast_search.hpp"
#include "cppanatron/graph_obs.hpp"
#include "cppanatron/parallel.hpp"

namespace cppanatron::python {
namespace {

template <std::size_t D>
using F32 = nb::ndarray<float, nb::ndim<D>, nb::c_contig, nb::device::cpu>;
using U8 = nb::ndarray<std::uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using U8v = nb::ndarray<std::uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I64 = nb::ndarray<std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using F32v = nb::ndarray<float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// Positions as FastGame.raw() bytes back to back, with their seats: for an outside judge of value.
nb::tuple raw_positions(const std::vector<std::pair<const FastGame*, int>>& req) {
    std::string out;
    nb::list seats;
    out.reserve(req.size() * (sizeof(catan::Board) + sizeof(catan::Config) + sizeof(catan::State)));
    for (const auto& [g, seat] : req) {
        out.append(reinterpret_cast<const char*>(&g->board()), sizeof(catan::Board));
        out.append(reinterpret_cast<const char*>(&g->config()), sizeof(catan::Config));
        out.append(reinterpret_cast<const char*>(&g->state()), sizeof(catan::State));
        seats.append(seat);
    }
    return nb::make_tuple(nb::bytes(out.data(), out.size()), seats);
}

void check(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(what);
}

// The buffers' feature widths must be those of the observation format being written.
template <class T, class N, class E, class P, class G>
void check_widths(int version, const T& tiles, const N& nodes, const E& edges, const P& players, const G& global) {
    check(version >= 1 && version <= 4, "observation format is 1, 2, 3 or 4");
    const ObsShape shape = obs_shape(version);
    const auto last = [](const auto& a) { return static_cast<int>(a.shape(a.ndim() - 1)); };
    check(last(tiles) == shape.tile && last(nodes) == shape.node && last(edges) == shape.edge &&
              last(players) == shape.player && last(global) == shape.global,
          "buffer widths do not match the observation format");
}

}  // namespace

void bind_fast(nb::module_& module) {
    // The second observation format's row widths (the first format's are GRAPH_*_FEATURES).
    module.attr("GRAPH2_TILE_FEATURES") = GraphObsSpec2::kTileFeatures;
    module.attr("GRAPH2_NODE_FEATURES") = GraphObsSpec2::kNodeFeatures;
    module.attr("GRAPH2_EDGE_FEATURES") = GraphObsSpec2::kEdgeFeatures;
    module.attr("GRAPH2_PLAYER_FEATURES") = GraphObsSpec2::kPlayerFeatures;
    module.attr("GRAPH2_GLOBAL_FEATURES") = GraphObsSpec2::kGlobalFeatures;
    module.attr("GRAPH3_NODE_FEATURES") = GraphObsSpec3::kNodeFeatures;
    module.attr("GRAPH3_PLAYER_FEATURES") = GraphObsSpec3::kPlayerFeatures;
    module.attr("GRAPH3_GLOBAL_FEATURES") = GraphObsSpec3::kGlobalFeatures;
    module.attr("GRAPH4_TILE_FEATURES") = GraphObsSpec4::kTileFeatures;
    module.attr("GRAPH4_NODE_FEATURES") = GraphObsSpec4::kNodeFeatures;
    module.attr("GRAPH4_PLAYER_FEATURES") = GraphObsSpec4::kPlayerFeatures;

    nb::class_<FastGame>(module, "FastGame",
                         "A two-player game on the fast engine, seen through cppanatron's numbering,\n"
                         "observation and flat action table (Colonist 1v1 rules).")
        .def(nb::init<std::uint64_t>(), nb::arg("seed"),
             "A fresh game on the base map dealt from `seed` (as `Game(2, seed=...)` deals it).")
        .def(nb::init<const Game&, std::uint64_t>(), nb::arg("game"), nb::arg("seed") = 0,
             "The position of a two-player cppanatron `Game`, hidden cards included.")
        .def("copy", [](const FastGame& g) { return FastGame(g); })
        .def_prop_ro("current_player_index", &FastGame::current_player)
        .def_prop_ro("turn_player_index", &FastGame::turn_player)
        .def_prop_ro("num_turns", &FastGame::num_turns)
        .def_prop_ro("winner", &FastGame::winner)
        .def_prop_ro("over", &FastGame::over)
        .def_prop_ro("chance_pending", &FastGame::chance_pending)
        .def_prop_ro("phase", [](const FastGame& g) { return static_cast<int>(g.state().phase); })
        .def("public_points", &FastGame::public_points)
        .def("actual_points", &FastGame::actual_points)
        .def("hand", [](const FastGame& g, int seat) {
            std::array<int, 5> out{};
            for (int r = 0; r < 5; ++r) out[static_cast<std::size_t>(r)] = g.state().p[seat].hand[r];
            return out;
        })
        .def_prop_ro("bank", [](const FastGame& g) {
            std::array<int, 5> out{};
            for (int r = 0; r < 5; ++r) out[static_cast<std::size_t>(r)] = g.state().bank[r];
            return out;
        })
        .def("development_cards", &FastGame::development_cards)
        .def("played_development_cards", &FastGame::played_development_cards)
        .def_prop_ro("development_deck", &FastGame::development_deck)
        .def("set_development_cards", &FastGame::set_development_cards)
        .def("roll_odds", &FastGame::roll_odds)
        .def("legal", [](const FastGame& g) {
            std::uint8_t ids[catan::ACTIONS];
            const int n = g.legal(ids);
            return std::vector<int>(ids, ids + n);
        }, "Legal moves as fast-engine ids.")
        .def("legal_flat", [](const FastGame& g) {
            std::uint8_t ids[catan::ACTIONS];
            const int n = g.legal(ids);
            std::vector<int> out;
            for (int i = 0; i < n; ++i) out.push_back(g.flat_index(ids[i]));
            return out;
        }, "Legal moves as flat-table indices.")
        .def("flat_index", &FastGame::flat_index)
        .def("fast_id", &FastGame::fast_id)
        .def("act", &FastGame::act, nb::arg("fast_id"))
        .def("act_flat", [](FastGame& g, int idx) { g.act(g.fast_id(idx)); }, nb::arg("index"),
             "Apply a flat index; chance it opens is left pending.")
        .def("resolve", &FastGame::resolve, nb::arg("outcome"),
             "Resolve pending chance: roll total - 2, a card (fast order: K, VP, RB, YOP, MONO) or a resource.")
        .def("resolve_random", &FastGame::resolve_random)
        .def("chance_weights", [](const FastGame& g) {
            std::uint32_t w[11];
            const int n = g.chance_weights(w);
            return std::vector<std::uint32_t>(w, w + n);
        }, "The odds of each outcome of the pending chance event, as weights (outcome k is `resolve(k)`).")
        .def_prop_ro("target", &FastGame::target)
        .def("advance", &FastGame::advance)
        .def("step_flat", &FastGame::step_flat, nb::arg("index"))
        .def(
            "encode",
            [](const FastGame& g, int seat, F32<2> tiles, F32<2> nodes, F32<2> edges, F32<2> players,
               F32v global, U8v mask, int version) {
                check_widths(version, tiles, nodes, edges, players, global);
                g.encode(seat, tiles.data(), nodes.data(), edges.data(), players.data(), global.data(),
                         mask.data(), version);
            },
            nb::arg("seat"), nb::arg("tiles"), nb::arg("nodes"), nb::arg("edges"), nb::arg("players"),
            nb::arg("global_"), nb::arg("mask"), nb::arg("version") = 1)
        .def_prop_ro("dice_deck", &FastGame::dice_deck, "Balanced Dice cards left for each total 2..12.")
        .def("raw", [](const FastGame& g) {
            // The fast engine's own board, settings and position, byte for byte: for another program
            // built on the same engine (deploy/pig_bridge.cpp) to read. It includes hidden cards.
            std::string out;
            out.append(reinterpret_cast<const char*>(&g.board()), sizeof(catan::Board));
            out.append(reinterpret_cast<const char*>(&g.config()), sizeof(catan::Config));
            out.append(reinterpret_cast<const char*>(&g.state()), sizeof(catan::State));
            return nb::bytes(out.data(), out.size());
        }, "The engine's board, settings and position as raw bytes (sizes: see raw_sizes).")
        .def("to_bytes", [](const FastGame& g) {
            static_assert(std::is_trivially_copyable_v<FastGame>, "FastGame is saved byte for byte");
            return nb::bytes(reinterpret_cast<const char*>(&g), sizeof(FastGame));
        }, "The whole game object as bytes, for FastGame.from_bytes of the same build (hidden cards included).")
        .def_static("from_bytes", [](nb::bytes data) {
            check(data.size() == sizeof(FastGame), "not a FastGame of this build");
            FastGame g(0);
            std::memcpy(static_cast<void*>(&g), data.c_str(), sizeof(FastGame));
            return g;
        }, nb::arg("data"))
        .def_static("byte_size", []() { return static_cast<int>(sizeof(FastGame)); })
        .def_static("raw_sizes", []() {
            return std::array<int, 3>{static_cast<int>(sizeof(catan::Board)), static_cast<int>(sizeof(catan::Config)),
                                      static_cast<int>(sizeof(catan::State))};
        })
        .def_prop_ro("robber_tile", [](const FastGame& g) {
            return FastLayout::get().tile_from_fast[g.state().robber];
        }, "The robber's hex, as an observation row.")
        .def(
            "encode_oracle",
            [](const FastGame& g, int seat, F32v out) { g.encode_oracle(seat, out.data()); },
            nb::arg("seat"), nb::arg("out"))
        .def("gpu_pack", [](const FastGame& g) {
            const gpu::GpuRootWire wire = g.pack_gpu();
            return nb::bytes(reinterpret_cast<const char*>(&wire), sizeof(wire));
        }, "Pack board, config, and full FastGame state into fixed-layout GPU wire bytes.");

    module.def("gpu_topology_bytes", []() {
        const gpu::GpuTopologyWire wire = FastGame::pack_gpu_topology();
        return nb::bytes(reinterpret_cast<const char*>(&wire), sizeof(wire));
    }, "Pack static board topology, FastLayout tables, and Balanced Dice settings into GPU wire bytes.");

    module.def(
        "set_openhex_dice",
        [](bool on) {
            BalancedDice::reshuffle_below = on ? 14 : BalancedDice::kReshuffleBelow;
            BalancedDice::streak_clears = on;
            catan::DICE_RESHUFFLE_BELOW = on ? 14 : 13;
            catan::DICE_STREAK_CLEARS = on;
        },
        nb::arg("on"),
        "Process-wide: balanced dice follow OpenHex's rules (reshuffle at 13 cards or fewer, a run of sevens "
        "ends at any other total) instead of Colonist's.");

    module.def(
        "encode_fast_batch",
        [](nb::list games, nb::list seats, F32<3> tiles, F32<3> nodes, F32<3> edges, F32<3> players,
           F32<2> global, U8 mask, std::optional<F32<2>> oracle, int threads, int version) {
            const std::size_t batch = games.size();
            check(seats.size() == batch, "one seat per game");
            check_widths(version, tiles, nodes, edges, players, global);
            const ObsShape shape = obs_shape(version);
            check(tiles.shape(0) >= batch && mask.shape(0) >= batch, "buffers are smaller than the batch");
            check(mask.shape(1) == FastLayout::get().flat_size, "mask width is not the action table");
            std::vector<const FastGame*> g(batch);
            std::vector<int> s(batch);
            for (std::size_t i = 0; i < batch; ++i) {
                g[i] = &nb::cast<const FastGame&>(games[i]);
                s[i] = nb::cast<int>(seats[i]);
            }
            float* hidden = oracle.has_value() ? oracle->data() : nullptr;
            nb::gil_scoped_release release;
            parallel_for(static_cast<int>(batch), threads, [&](int i) {
                const auto k = static_cast<std::size_t>(i);
                g[k]->encode(s[k], tiles.data() + k * static_cast<std::size_t>(19 * shape.tile),
                             nodes.data() + k * static_cast<std::size_t>(54 * shape.node),
                             edges.data() + k * static_cast<std::size_t>(72 * shape.edge),
                             players.data() + k * static_cast<std::size_t>(2 * shape.player),
                             global.data() + k * static_cast<std::size_t>(shape.global),
                             mask.data() + k * FastLayout::get().flat_size, version);
                if (hidden != nullptr) {
                    g[k]->encode_oracle(s[k], hidden + k * GraphObsSpec::kOracleFeatures);
                }
            });
        },
        nb::arg("games"), nb::arg("seats"), nb::arg("tiles"), nb::arg("nodes"), nb::arg("edges"),
        nb::arg("players"), nb::arg("global_"), nb::arg("mask"), nb::arg("oracle") = nb::none(),
        nb::arg("threads") = 1, nb::arg("version") = 1,
        "Encode FastGames like `encode_graph_batch` (and the oracle rows when given).");

    nb::class_<FastSearchConfig>(module, "FastSearchConfig")
        .def(nb::init<>())
        .def_rw("depth", &FastSearchConfig::depth)
        .def_rw("beam", &FastSearchConfig::beam)
        .def_rw("topk", &FastSearchConfig::topk)
        .def_rw("pmin", &FastSearchConfig::pmin)
        .def_rw("finalists", &FastSearchConfig::finalists)
        .def_rw("gap", &FastSearchConfig::gap)
        .def_rw("samples", &FastSearchConfig::samples)
        .def_rw("turns", &FastSearchConfig::turns)
        .def_rw("blend", &FastSearchConfig::blend)
        .def_rw("greedy", &FastSearchConfig::greedy)
        .def_rw("observation", &FastSearchConfig::observation);

    nb::class_<FastTurnSearch>(module, "FastTurnSearch",
                               "Whole-turn plan search plus rollouts on the fast engine, pull-based:\n"
                               "start(roots); loop: (p, v) = next(); if not p and not v: break; encode(...);\n"
                               "feed(logp[p, actions], win[v]); then choices().")
        .def(nb::init<FastSearchConfig, std::uint64_t, int>(), nb::arg("config"), nb::arg("seed") = 0,
             nb::arg("threads") = 1)
        .def("start", [](FastTurnSearch& self, nb::list roots) {
            std::vector<FastGame> games;
            for (nb::handle h : roots) games.push_back(nb::cast<const FastGame&>(h));
            self.start(games);
        }, nb::arg("roots"))
        .def("next", [](FastTurnSearch& self) {
            nb::gil_scoped_release release;
            return self.next();
        })
        .def(
            "encode",
            [](const FastTurnSearch& self, F32<3> tiles, F32<3> nodes, F32<3> edges, F32<3> players, F32<2> global,
               U8 mask, F32<3> v_tiles, F32<3> v_nodes, F32<3> v_edges, F32<3> v_players, F32<2> v_global,
               F32<2> v_oracle) {
                check(mask.shape(1) == FastLayout::get().flat_size, "mask width is not the action table");
                check_widths(self.observation(), tiles, nodes, edges, players, global);
                check_widths(self.observation(), v_tiles, v_nodes, v_edges, v_players, v_global);
                nb::gil_scoped_release release;
                self.encode(tiles.data(), nodes.data(), edges.data(), players.data(), global.data(), mask.data(),
                            v_tiles.data(), v_nodes.data(), v_edges.data(), v_players.data(), v_global.data(),
                            v_oracle.data());
            },
            nb::arg("tiles"), nb::arg("nodes"), nb::arg("edges"), nb::arg("players"), nb::arg("global_"),
            nb::arg("mask"), nb::arg("v_tiles"), nb::arg("v_nodes"), nb::arg("v_edges"), nb::arg("v_players"),
            nb::arg("v_global"), nb::arg("v_oracle"))
        .def(
            "feed",
            [](FastTurnSearch& self, F32<2> logp, F32v win) {
                nb::gil_scoped_release release;
                self.feed(logp.data(), win.data());
            },
            nb::arg("logp"), nb::arg("win"))
        .def("choices", &FastTurnSearch::choices)
        .def("root_values", &FastTurnSearch::root_values)
        .def_prop_ro("policy_evaluations", &FastTurnSearch::policy_evaluations)
        .def_prop_ro("value_evaluations", &FastTurnSearch::value_evaluations)
        .def_prop_ro("positions", &FastTurnSearch::positions);

    nb::class_<FastDeepConfig>(module, "FastDeepConfig")
        .def(nb::init<>())
        .def_rw("depth", &FastDeepConfig::depth)
        .def_rw("beam", &FastDeepConfig::beam)
        .def_rw("topk", &FastDeepConfig::topk)
        .def_rw("pmin", &FastDeepConfig::pmin)
        .def_rw("chance_plan", &FastDeepConfig::chance_plan)
        .def_rw("win_reach", &FastDeepConfig::win_reach)
        .def_rw("win_depth", &FastDeepConfig::win_depth)
        .def_rw("win_nodes", &FastDeepConfig::win_nodes)
        .def_rw("opp_win_reach", &FastDeepConfig::opp_win_reach)
        .def_rw("opp_win_depth", &FastDeepConfig::opp_win_depth)
        .def_rw("opp_win_nodes", &FastDeepConfig::opp_win_nodes)
        .def_rw("reply_plans", &FastDeepConfig::reply_plans)
        .def_rw("reply_depth", &FastDeepConfig::reply_depth)
        .def_rw("reply_beam", &FastDeepConfig::reply_beam)
        .def_rw("reply_topk", &FastDeepConfig::reply_topk)
        .def_rw("reply_pmin", &FastDeepConfig::reply_pmin)
        .def_rw("reply_chance", &FastDeepConfig::reply_chance)
        .def_rw("reply_leaf_k", &FastDeepConfig::reply_leaf_k)
        .def_rw("reply_leaf_gap", &FastDeepConfig::reply_leaf_gap)
        .def_rw("ply2_plans", &FastDeepConfig::ply2_plans)
        .def_rw("ply2_keep_all", &FastDeepConfig::ply2_keep_all)
        .def_rw("end_ply2_plans", &FastDeepConfig::end_ply2_plans)
        .def_rw("end_ply2_reach", &FastDeepConfig::end_ply2_reach)
        .def_rw("ply2_depth", &FastDeepConfig::ply2_depth)
        .def_rw("ply2_beam", &FastDeepConfig::ply2_beam)
        .def_rw("ply2_topk", &FastDeepConfig::ply2_topk)
        .def_rw("ply2_pmin", &FastDeepConfig::ply2_pmin)
        .def_rw("ply2_gap", &FastDeepConfig::ply2_gap)
        .def_rw("ply2_min_w", &FastDeepConfig::ply2_min_w)
        .def_rw("ply2_chance", &FastDeepConfig::ply2_chance)
        .def_rw("ply2_opp_k", &FastDeepConfig::ply2_opp_k)
        .def_rw("ply2_opp_gap", &FastDeepConfig::ply2_opp_gap)
        .def_rw("ply2_opp_min_w", &FastDeepConfig::ply2_opp_min_w)
        .def_rw("ply2_opp_temp", &FastDeepConfig::ply2_opp_temp)
        .def_rw("ply3_plans", &FastDeepConfig::ply3_plans)
        .def_rw("ply3_depth", &FastDeepConfig::ply3_depth)
        .def_rw("ply3_beam", &FastDeepConfig::ply3_beam)
        .def_rw("ply3_topk", &FastDeepConfig::ply3_topk)
        .def_rw("ply3_pmin", &FastDeepConfig::ply3_pmin)
        .def_rw("ply3_gap", &FastDeepConfig::ply3_gap)
        .def_rw("ply3_min_w", &FastDeepConfig::ply3_min_w)
        .def_rw("ply3_chance", &FastDeepConfig::ply3_chance)
        .def_rw("finalists", &FastDeepConfig::finalists)
        .def_rw("samples", &FastDeepConfig::samples)
        .def_rw("close_gap", &FastDeepConfig::close_gap)
        .def_rw("close_samples", &FastDeepConfig::close_samples)
        .def_rw("rounds", &FastDeepConfig::rounds)
        .def_rw("turns", &FastDeepConfig::turns)
        .def_rw("end_reach", &FastDeepConfig::end_reach)
        .def_rw("end_turns", &FastDeepConfig::end_turns)
        .def_rw("blend", &FastDeepConfig::blend)
        .def_rw("gap", &FastDeepConfig::gap)
        .def_rw("stop_z", &FastDeepConfig::stop_z)
        .def_rw("margin_z", &FastDeepConfig::margin_z)
        .def_rw("greedy", &FastDeepConfig::greedy)
        .def_rw("opp_temp", &FastDeepConfig::opp_temp)
        .def_rw("own_temp", &FastDeepConfig::own_temp)
        .def_rw("streams", &FastDeepConfig::streams)
        .def_rw("control", &FastDeepConfig::control)
        .def_rw("control_turns", &FastDeepConfig::control_turns)
        .def_rw("end_control", &FastDeepConfig::end_control)
        .def_rw("stratify_roll", &FastDeepConfig::stratify_roll)
        .def_rw("end_own", &FastDeepConfig::end_own)
        .def_rw("anchor_se", &FastDeepConfig::anchor_se)
        .def_rw("anchor_margin", &FastDeepConfig::anchor_margin)
        .def_rw("q_bonus", &FastDeepConfig::q_bonus)
        .def_rw("prior_se", &FastDeepConfig::prior_se)
        .def_rw("rollout_win_reach", &FastDeepConfig::rollout_win_reach)
        .def_rw("rollout_from_reply", &FastDeepConfig::rollout_from_reply)
        .def_rw("rollout_val_ratio", &FastDeepConfig::rollout_val_ratio)
        .def_rw("worlds", &FastDeepConfig::worlds)
        .def_rw("guess_alpha", &FastDeepConfig::guess_alpha)
        .def_rw("guess_mask", &FastDeepConfig::guess_mask)
        .def_rw("bayes_belief", &FastDeepConfig::bayes_belief)
        .def_rw("threads", &FastDeepConfig::threads)
        .def_rw("net_anchor", &FastDeepConfig::net_anchor)
        .def_rw("observation", &FastDeepConfig::observation);

    nb::class_<FastRolloutConfig>(module, "FastRolloutConfig")
        .def(nb::init<>())
        .def_rw("samples", &FastRolloutConfig::samples)
        .def_rw("turns", &FastRolloutConfig::turns)
        .def_rw("greedy", &FastRolloutConfig::greedy)
        .def_rw("opp_temp", &FastRolloutConfig::opp_temp)
        .def_rw("own_temp", &FastRolloutConfig::own_temp)
        .def_rw("streams", &FastRolloutConfig::streams)
        .def_rw("control", &FastRolloutConfig::control)
        .def_rw("control_turns", &FastRolloutConfig::control_turns)
        .def_rw("stratify_roll", &FastRolloutConfig::stratify_roll)
        .def_rw("redeal_hidden", &FastRolloutConfig::redeal_hidden)
        .def_rw("threads", &FastRolloutConfig::threads)
        .def_rw("observation", &FastRolloutConfig::observation);

    nb::class_<FastRolloutJudge>(module, "FastRolloutJudge",
                                 "Multi-threaded shared-stream controlled rollout judge for candidate boards.")
        .def(nb::init<FastRolloutConfig, std::uint64_t>(), nb::arg("config"), nb::arg("seed") = 0)
        .def("start", [](FastRolloutJudge& self, nb::list boards, std::vector<int> groups, std::vector<int> seats) {
            std::vector<FastGame> games;
            games.reserve(boards.size());
            for (nb::handle h : boards) games.push_back(nb::cast<const FastGame&>(h));
            check(groups.size() == games.size() && seats.size() == games.size(),
                  "boards, groups, and seats must have equal length");
            self.start(games, groups, seats);
        }, nb::arg("boards"), nb::arg("groups"), nb::arg("seats"))
        .def("next", [](FastRolloutJudge& self) {
            nb::gil_scoped_release release;
            return self.next();
        })
        .def(
            "encode",
            [](const FastRolloutJudge& self, F32<3> tiles, F32<3> nodes, F32<3> edges, F32<3> players, F32<2> global,
               U8 mask, F32<3> v_tiles, F32<3> v_nodes, F32<3> v_edges, F32<3> v_players, F32<2> v_global,
               F32<2> v_oracle) {
                check(mask.shape(1) == FastLayout::get().flat_size, "mask width is not the action table");
                check_widths(self.observation(), tiles, nodes, edges, players, global);
                check_widths(self.observation(), v_tiles, v_nodes, v_edges, v_players, v_global);
                nb::gil_scoped_release release;
                self.encode(tiles.data(), nodes.data(), edges.data(), players.data(), global.data(), mask.data(),
                            v_tiles.data(), v_nodes.data(), v_edges.data(), v_players.data(), v_global.data(),
                            v_oracle.data());
            },
            nb::arg("tiles"), nb::arg("nodes"), nb::arg("edges"), nb::arg("players"), nb::arg("global_"),
            nb::arg("mask"), nb::arg("v_tiles"), nb::arg("v_nodes"), nb::arg("v_edges"), nb::arg("v_players"),
            nb::arg("v_global"), nb::arg("v_oracle"))
        .def(
            "feed",
            [](FastRolloutJudge& self, F32<2> logp, F32v win) {
                nb::gil_scoped_release release;
                self.feed(logp.data(), win.data());
            },
            nb::arg("logp"), nb::arg("win"))
        .def("results", &FastRolloutJudge::results)
        .def_prop_ro("policy_evaluations", &FastRolloutJudge::policy_evaluations)
        .def_prop_ro("value_evaluations", &FastRolloutJudge::value_evaluations)
        .def_prop_ro("positions", &FastRolloutJudge::positions);

    nb::class_<FastDeepSearch::PlayoffEntry>(module, "FastPlayoffEntry",
                                             "One first move of a play-off (FastDeepSearch.playoff).")
        .def_ro("flat", &FastDeepSearch::PlayoffEntry::flat)
        .def_ro("samples", &FastDeepSearch::PlayoffEntry::samples)
        .def_ro("mean", &FastDeepSearch::PlayoffEntry::mean)
        .def_ro("lead_mean", &FastDeepSearch::PlayoffEntry::lead_mean)
        .def_ro("se", &FastDeepSearch::PlayoffEntry::se)
        .def_ro("fixed", &FastDeepSearch::PlayoffEntry::fixed)
        .def_ro("games", &FastDeepSearch::PlayoffEntry::games)
        .def_ro("weights", &FastDeepSearch::PlayoffEntry::weights)
        .def_ro("flips", &FastDeepSearch::PlayoffEntry::flips);

    nb::class_<FastDeepSearch::PlanEntry>(module, "FastPlanEntry", "One first move of a finished search (FastDeepSearch.plans).")
        .def_ro("flat", &FastDeepSearch::PlanEntry::flat)
        .def_ro("value", &FastDeepSearch::PlanEntry::value)
        .def_ro("before", &FastDeepSearch::PlanEntry::before)
        .def_ro("covered", &FastDeepSearch::PlanEntry::covered)
        .def_ro("ends", &FastDeepSearch::PlanEntry::ends)
        .def_ro("weights", &FastDeepSearch::PlanEntry::weights);

    nb::class_<FastDeepSearch>(module, "FastDeepSearch",
                               "The deeper whole-turn search: the opponent's reply, play-outs in halving rounds,\n"
                               "weighted deals of the hidden cards. Driven like FastTurnSearch.")
        .def(nb::init<FastDeepConfig, std::uint64_t>(), nb::arg("config"), nb::arg("seed") = 0)
        .def("start", [](FastDeepSearch& self, nb::list roots, F32<2> guess) {
            std::vector<FastGame> games;
            for (nb::handle h : roots) games.push_back(nb::cast<const FastGame&>(h));
            check(guess.shape(0) == 0 || (guess.shape(0) == games.size() && guess.shape(1) == 5),
                  "guess is empty or [roots, 5]");
            std::vector<std::array<double, 5>> g(guess.shape(0));
            for (std::size_t i = 0; i < g.size(); ++i) {
                for (std::size_t c = 0; c < 5; ++c) g[i][c] = guess.data()[i * 5 + c];
            }
            self.start(games, g);
        }, nb::arg("roots"), nb::arg("guess"))
        .def("next", [](FastDeepSearch& self) {
            nb::gil_scoped_release release;
            return self.next();
        })
        .def(
            "encode",
            [](const FastDeepSearch& self, F32<3> tiles, F32<3> nodes, F32<3> edges, F32<3> players, F32<2> global,
               U8 mask, F32<3> v_tiles, F32<3> v_nodes, F32<3> v_edges, F32<3> v_players, F32<2> v_global,
               F32<2> v_oracle) {
                check(mask.shape(1) == FastLayout::get().flat_size, "mask width is not the action table");
                check_widths(self.observation(), tiles, nodes, edges, players, global);
                check_widths(self.observation(), v_tiles, v_nodes, v_edges, v_players, v_global);
                nb::gil_scoped_release release;
                self.encode(tiles.data(), nodes.data(), edges.data(), players.data(), global.data(), mask.data(),
                            v_tiles.data(), v_nodes.data(), v_edges.data(), v_players.data(), v_global.data(),
                            v_oracle.data());
            },
            nb::arg("tiles"), nb::arg("nodes"), nb::arg("edges"), nb::arg("players"), nb::arg("global_"),
            nb::arg("mask"), nb::arg("v_tiles"), nb::arg("v_nodes"), nb::arg("v_edges"), nb::arg("v_players"),
            nb::arg("v_global"), nb::arg("v_oracle"))
        .def(
            "feed",
            [](FastDeepSearch& self, F32<2> logp, F32v win) {
                nb::gil_scoped_release release;
                self.feed(logp.data(), win.data());
            },
            nb::arg("logp"), nb::arg("win"))
        .def("choices", &FastDeepSearch::choices)
        .def("root_values", &FastDeepSearch::root_values)
        .def("root_moves", &FastDeepSearch::root_moves, nb::arg("index"))
        .def("plans", &FastDeepSearch::plans, nb::arg("index"), nb::arg("most") = 4,
             "Root `index`'s chosen move, then the other moves compared with it, best first: FastPlanEntry each.")
        .def("terms_of", &FastDeepSearch::terms_of, nb::arg("position"), nb::arg("seat"),
             "What the win estimate is asked about a position where a plan stops: a FastPlayoffEntry (games, weights, flips, fixed).")
        .def("playoff", &FastDeepSearch::playoff, nb::arg("index"), nb::arg("most") = 3,
             "Root `index`'s chosen move, then its rivals with the most shared play-outs: FastPlayoffEntry each.")
        .def_prop_ro("policy_evaluations", &FastDeepSearch::policy_evaluations)
        .def_prop_ro("value_evaluations", &FastDeepSearch::value_evaluations)
        .def("value_raw", [](const FastDeepSearch& self) { return raw_positions(self.value_positions()); },
             "The pending value requests: (raw positions back to back, their seats).")
        .def_prop_ro("positions", &FastDeepSearch::positions)
        .def_prop_ro("reply_trees", &FastDeepSearch::reply_trees)
        .def_prop_ro("ply2_trees", &FastDeepSearch::ply2_trees)
        .def_prop_ro("ply3_trees", &FastDeepSearch::ply3_trees)
        .def_prop_ro("playouts", &FastDeepSearch::playouts)
        .def_prop_ro("wins_found", &FastDeepSearch::wins_found)
        .def_prop_ro("opp_wins_found", &FastDeepSearch::opp_wins_found);

    nb::class_<FastTreeConfig>(module, "FastTreeConfig")
        .def(nb::init<>())
        .def_rw("sims", &FastTreeConfig::sims)
        .def_rw("considered", &FastTreeConfig::considered)
        .def_rw("c_visit", &FastTreeConfig::c_visit)
        .def_rw("c_scale", &FastTreeConfig::c_scale)
        .def_rw("wave", &FastTreeConfig::wave)
        .def_rw("threads", &FastTreeConfig::threads)
        .def_rw("observation", &FastTreeConfig::observation);

    nb::class_<FastTreeSearch>(module, "FastTreeSearch",
                               "A tree search for play (Gumbel-style halving play-off at the root, exact chance\n"
                               "odds below it). Driven like FastDeepSearch.")
        .def(nb::init<FastTreeConfig, std::uint64_t>(), nb::arg("config"), nb::arg("seed") = 0)
        .def("start", [](FastTreeSearch& self, nb::list roots, F32<2> guess) {
            std::vector<FastGame> games;
            for (nb::handle h : roots) games.push_back(nb::cast<const FastGame&>(h));
            check(guess.shape(0) == 0 || (guess.shape(0) == games.size() && guess.shape(1) == 5),
                  "guess is empty or [roots, 5]");
            std::vector<std::array<double, 5>> g(guess.shape(0));
            for (std::size_t i = 0; i < g.size(); ++i) {
                for (std::size_t c = 0; c < 5; ++c) g[i][c] = guess.data()[i * 5 + c];
            }
            self.start(games, g);
        }, nb::arg("roots"), nb::arg("guess"))
        .def("next", [](FastTreeSearch& self) {
            nb::gil_scoped_release release;
            return self.next();
        })
        .def(
            "encode",
            [](const FastTreeSearch& self, F32<3> tiles, F32<3> nodes, F32<3> edges, F32<3> players, F32<2> global,
               U8 mask, F32<3> v_tiles, F32<3> v_nodes, F32<3> v_edges, F32<3> v_players, F32<2> v_global,
               F32<2> v_oracle) {
                check(mask.shape(1) == FastLayout::get().flat_size, "mask width is not the action table");
                check_widths(self.observation(), tiles, nodes, edges, players, global);
                check_widths(self.observation(), v_tiles, v_nodes, v_edges, v_players, v_global);
                nb::gil_scoped_release release;
                self.encode(tiles.data(), nodes.data(), edges.data(), players.data(), global.data(), mask.data(),
                            v_tiles.data(), v_nodes.data(), v_edges.data(), v_players.data(), v_global.data(),
                            v_oracle.data());
            },
            nb::arg("tiles"), nb::arg("nodes"), nb::arg("edges"), nb::arg("players"), nb::arg("global_"),
            nb::arg("mask"), nb::arg("v_tiles"), nb::arg("v_nodes"), nb::arg("v_edges"), nb::arg("v_players"),
            nb::arg("v_global"), nb::arg("v_oracle"))
        .def(
            "feed",
            [](FastTreeSearch& self, F32<2> logp, F32v win) {
                nb::gil_scoped_release release;
                self.feed(logp.data(), win.data());
            },
            nb::arg("logp"), nb::arg("win"))
        .def("choices", &FastTreeSearch::choices)
        .def("root_values", &FastTreeSearch::root_values)
        .def("root_moves", &FastTreeSearch::root_moves, nb::arg("index"))
        .def("root_policy", &FastTreeSearch::root_policy, nb::arg("index"))
        .def_prop_ro("policy_evaluations", &FastTreeSearch::policy_evaluations)
        .def_prop_ro("value_evaluations", &FastTreeSearch::value_evaluations)
        .def(
            "encode_joint",
            [](const FastTreeSearch& self, F32<3> tiles, F32<3> nodes, F32<3> edges, F32<3> players, F32<2> global,
               U8 mask) {
                check(mask.shape(1) == FastLayout::get().flat_size, "mask width is not the action table");
                check_widths(self.observation(), tiles, nodes, edges, players, global);
                nb::gil_scoped_release release;
                self.encode_joint(tiles.data(), nodes.data(), edges.data(), players.data(), global.data(), mask.data());
            },
            nb::arg("tiles"), nb::arg("nodes"), nb::arg("edges"), nb::arg("players"), nb::arg("global_"), nb::arg("mask"))
        .def(
            "feed_joint",
            [](FastTreeSearch& self, F32<2> logp, F32v win) {
                nb::gil_scoped_release release;
                self.feed_joint(logp.data(), win.data());
            },
            nb::arg("logp"), nb::arg("win"))
        .def("value_raw", [](const FastTreeSearch& self) { return raw_positions(self.value_positions()); },
             "The pending value requests: (raw positions back to back, their seats).")
        .def_prop_ro("positions", &FastTreeSearch::positions)
        .def_prop_ro("simulations", &FastTreeSearch::simulations)
        .def("shape", &FastTreeSearch::shape, nb::arg("i"),
             "Root i's tree, a row per node: decisions above, chance events above, turns past the root, visits, is a leaf.");

    nb::class_<FastMacroTreeConfig>(module, "FastMacroTreeConfig")
        .def(nb::init<>())
        .def_rw("sims", &FastMacroTreeConfig::sims)
        .def_rw("wave", &FastMacroTreeConfig::wave)
        .def_rw("minimax_backup", &FastMacroTreeConfig::minimax_backup)
        .def_rw("root_k", &FastMacroTreeConfig::root_k)
        .def_rw("int_k", &FastMacroTreeConfig::int_k)
        .def_rw("root_depth", &FastMacroTreeConfig::root_depth)
        .def_rw("root_beam", &FastMacroTreeConfig::root_beam)
        .def_rw("root_topk", &FastMacroTreeConfig::root_topk)
        .def_rw("root_pmin", &FastMacroTreeConfig::root_pmin)
        .def_rw("int_depth", &FastMacroTreeConfig::int_depth)
        .def_rw("int_beam", &FastMacroTreeConfig::int_beam)
        .def_rw("int_topk", &FastMacroTreeConfig::int_topk)
        .def_rw("int_pmin", &FastMacroTreeConfig::int_pmin)
        .def_rw("c_puct", &FastMacroTreeConfig::c_puct)
        .def_rw("prior_temp", &FastMacroTreeConfig::prior_temp)
        .def_rw("early_gap", &FastMacroTreeConfig::early_gap)
        .def_rw("win_reach", &FastMacroTreeConfig::win_reach)
        .def_rw("win_depth", &FastMacroTreeConfig::win_depth)
        .def_rw("win_nodes", &FastMacroTreeConfig::win_nodes)
        .def_rw("opp_win_reach", &FastMacroTreeConfig::opp_win_reach)
        .def_rw("opp_win_depth", &FastMacroTreeConfig::opp_win_depth)
        .def_rw("opp_win_nodes", &FastMacroTreeConfig::opp_win_nodes)
        .def_rw("worlds", &FastMacroTreeConfig::worlds)
        .def_rw("guess_alpha", &FastMacroTreeConfig::guess_alpha)
        .def_rw("guess_mask", &FastMacroTreeConfig::guess_mask)
        .def_rw("bayes_belief", &FastMacroTreeConfig::bayes_belief)
        .def_rw("max_turns", &FastMacroTreeConfig::max_turns)
        .def_rw("observation", &FastMacroTreeConfig::observation)
        .def_rw("threads", &FastMacroTreeConfig::threads);

    nb::class_<FastMacroTreeSearch>(module, "FastMacroTreeSearch",
                                    "Whole-turn macro-action Expecti-PUCT search on the fast engine, pull-based.")
        .def(nb::init<FastMacroTreeConfig, std::uint64_t>(), nb::arg("config"), nb::arg("seed") = 0)
        .def("start", [](FastMacroTreeSearch& self, nb::list roots, F32<2> guess) {
            std::vector<FastGame> games;
            for (nb::handle h : roots) games.push_back(nb::cast<const FastGame&>(h));
            check(guess.shape(0) == 0 || (guess.shape(0) == games.size() && guess.shape(1) == 5),
                  "guess is empty or [roots, 5]");
            std::vector<std::array<double, 5>> g(guess.shape(0));
            for (std::size_t i = 0; i < g.size(); ++i) {
                for (std::size_t c = 0; c < 5; ++c) g[i][c] = guess.data()[i * 5 + c];
            }
            self.start(games, g);
        }, nb::arg("roots"), nb::arg("guess"))
        .def("next", [](FastMacroTreeSearch& self) {
            nb::gil_scoped_release release;
            return self.next();
        })
        .def(
            "encode",
            [](const FastMacroTreeSearch& self, F32<3> tiles, F32<3> nodes, F32<3> edges, F32<3> players, F32<2> global,
               U8 mask, F32<3> v_tiles, F32<3> v_nodes, F32<3> v_edges, F32<3> v_players, F32<2> v_global,
               F32<2> v_oracle) {
                check(mask.shape(1) == FastLayout::get().flat_size, "mask width is not the action table");
                check_widths(self.observation(), tiles, nodes, edges, players, global);
                check_widths(self.observation(), v_tiles, v_nodes, v_edges, v_players, v_global);
                nb::gil_scoped_release release;
                self.encode(tiles.data(), nodes.data(), edges.data(), players.data(), global.data(), mask.data(),
                            v_tiles.data(), v_nodes.data(), v_edges.data(), v_players.data(), v_global.data(),
                            v_oracle.data());
            },
            nb::arg("tiles"), nb::arg("nodes"), nb::arg("edges"), nb::arg("players"), nb::arg("global_"),
            nb::arg("mask"), nb::arg("v_tiles"), nb::arg("v_nodes"), nb::arg("v_edges"), nb::arg("v_players"),
            nb::arg("v_global"), nb::arg("v_oracle"))
        .def(
            "feed",
            [](FastMacroTreeSearch& self, F32<2> logp, F32v win) {
                nb::gil_scoped_release release;
                self.feed(logp.data(), win.data());
            },
            nb::arg("logp"), nb::arg("win"))
        .def("choices", &FastMacroTreeSearch::choices)
        .def("root_values", &FastMacroTreeSearch::root_values)
        .def("root_moves", &FastMacroTreeSearch::root_moves, nb::arg("index"))
        .def("root_candidates", &FastMacroTreeSearch::root_candidates, nb::arg("index"))
        .def_prop_ro("policy_evaluations", &FastMacroTreeSearch::policy_evaluations)
        .def_prop_ro("value_evaluations", &FastMacroTreeSearch::value_evaluations)
        .def_prop_ro("positions", &FastMacroTreeSearch::positions)
        .def_prop_ro("simulations", &FastMacroTreeSearch::simulations)
        .def_prop_ro("wins_found", &FastMacroTreeSearch::wins_found)
        .def_prop_ro("opp_wins_found", &FastMacroTreeSearch::opp_wins_found)
        .def_prop_ro("macro_expansions", &FastMacroTreeSearch::macro_expansions);

    nb::class_<FastOpeningConfig>(module, "FastOpeningConfig")
        .def(nb::init<>())
        .def_rw("root", &FastOpeningConfig::root)
        .def_rw("replies", &FastOpeningConfig::replies)
        .def_rw("temperature", &FastOpeningConfig::temperature)
        .def_rw("roads", &FastOpeningConfig::roads)
        .def_rw("root_roads", &FastOpeningConfig::root_roads)
        .def_rw("mover_view", &FastOpeningConfig::mover_view)
        .def_rw("seat1_widths", &FastOpeningConfig::seat1_widths)
        .def_rw("observation", &FastOpeningConfig::observation);

    nb::class_<FastOpeningSearch>(module, "FastOpeningSearch",
                                  "Search of the opening placements to the end of setup, pull-based like\n"
                                  "FastTurnSearch: start(roots); loop next / encode / feed; then choices(),\n"
                                  "considered(), targets().")
        .def(nb::init<FastOpeningConfig, std::uint64_t, int>(), nb::arg("config"), nb::arg("seed") = 0,
             nb::arg("threads") = 1)
        .def("start", [](FastOpeningSearch& self, nb::list roots) {
            std::vector<FastGame> games;
            for (nb::handle h : roots) games.push_back(nb::cast<const FastGame&>(h));
            self.start(games);
        }, nb::arg("roots"))
        .def("next", [](FastOpeningSearch& self) { return self.next(); })
        .def(
            "encode",
            [](const FastOpeningSearch& self, F32<3> tiles, F32<3> nodes, F32<3> edges, F32<3> players, F32<2> global,
               U8 mask, F32<3> v_tiles, F32<3> v_nodes, F32<3> v_edges, F32<3> v_players, F32<2> v_global,
               F32<2> v_oracle) {
                check(mask.shape(1) == FastLayout::get().flat_size, "mask width is not the action table");
                check_widths(self.observation(), tiles, nodes, edges, players, global);
                check_widths(self.observation(), v_tiles, v_nodes, v_edges, v_players, v_global);
                nb::gil_scoped_release release;
                self.encode(tiles.data(), nodes.data(), edges.data(), players.data(), global.data(), mask.data(),
                            v_tiles.data(), v_nodes.data(), v_edges.data(), v_players.data(), v_global.data(),
                            v_oracle.data());
            },
            nb::arg("tiles"), nb::arg("nodes"), nb::arg("edges"), nb::arg("players"), nb::arg("global_"),
            nb::arg("mask"), nb::arg("v_tiles"), nb::arg("v_nodes"), nb::arg("v_edges"), nb::arg("v_players"),
            nb::arg("v_global"), nb::arg("v_oracle"))
        .def(
            "feed",
            [](FastOpeningSearch& self, F32<2> logp, F32v win) {
                check(logp.shape(1) == FastLayout::get().flat_size, "logp width is not the action table");
                self.feed(logp.data(), win.data());
            },
            nb::arg("logp"), nb::arg("win"))
        .def("choices", [](const FastOpeningSearch& self) { return self.choices(); })
        .def("root_values", [](const FastOpeningSearch& self) { return self.root_values(); })
        .def("considered", [](const FastOpeningSearch& self) { return self.considered(); })
        .def(
            "targets",
            [](const FastOpeningSearch& self, F32<2> out) {
                check(out.shape(0) >= self.choices().size() && out.shape(1) == FastLayout::get().flat_size,
                      "targets wants [roots, action table]");
                self.targets(out.data());
            },
            nb::arg("out"))
        .def_prop_ro("policy_evaluations", &FastOpeningSearch::policy_evaluations)
        .def_prop_ro("value_evaluations", &FastOpeningSearch::value_evaluations);

    nb::class_<FastSelfPlay>(module, "FastSelfPlay",
                             "`SelfPlay` on the fast engine: same interface, observations, rules and actions.")
        .def(
            "__init__",
            [](FastSelfPlay* self, int num_envs, std::uint64_t seed, int vps_to_win, int discard_limit,
               int turn_cap, int threads, int observation) {
                new (self) FastSelfPlay(num_envs, seed, FastRules{vps_to_win, discard_limit, turn_cap}, threads,
                                        observation);
            },
            nb::arg("num_envs"), nb::kw_only(), nb::arg("seed") = 0, nb::arg("vps_to_win") = 15,
            nb::arg("discard_limit") = 9, nb::arg("turn_cap") = 400, nb::arg("threads") = 1,
            nb::arg("observation") = 1)
        .def_prop_ro("observation", &FastSelfPlay::observation)
        .def_prop_ro("num_envs", &FastSelfPlay::num_envs)
        .def("set_pool", &FastSelfPlay::set_pool, nb::arg("size"), nb::arg("fraction"),
             nb::arg("weights") = std::vector<double>{})
        .def("game", [](const FastSelfPlay& self, int i) { return FastGame(self.game(i)); }, nb::arg("index"))
        .def(
            "observe",
            [](const FastSelfPlay& self, F32<3> tiles, F32<3> nodes, F32<3> edges, F32<3> players,
               F32<2> global, U8 mask, I64 seat, I64 policy, I64 game_id, I64 hidden_vp, F32v margin,
               std::optional<I64> seats, std::optional<F32<2>> oracle) {
                const auto n = static_cast<std::size_t>(self.num_envs());
                check(tiles.shape(0) >= n && nodes.shape(0) >= n && edges.shape(0) >= n &&
                          players.shape(0) >= n && global.shape(0) >= n && mask.shape(0) >= n &&
                          seat.shape(0) >= n && policy.shape(0) >= n && game_id.shape(0) >= n &&
                          hidden_vp.shape(0) >= n && margin.shape(0) >= n,
                      "buffers are smaller than the number of games");
                check(mask.shape(1) == self.action_size(), "mask width is not the action table");
                check_widths(self.observation(), tiles, nodes, edges, players, global);
                const std::int64_t* forced = seats.has_value() ? seats->data() : nullptr;
                float* hidden = nullptr;
                if (oracle.has_value()) {
                    check(oracle->shape(0) >= n && oracle->shape(1) == GraphObsSpec::kOracleFeatures,
                          "oracle buffer has the wrong shape");
                    hidden = oracle->data();
                }
                nb::gil_scoped_release release;
                self.observe(tiles.data(), nodes.data(), edges.data(), players.data(), global.data(),
                             mask.data(), seat.data(), policy.data(), game_id.data(), hidden_vp.data(),
                             margin.data(), forced, hidden);
            },
            nb::arg("tiles"), nb::arg("nodes"), nb::arg("edges"), nb::arg("players"), nb::arg("global_"),
            nb::arg("mask"), nb::arg("seat"), nb::arg("policy"), nb::arg("game_id"), nb::arg("hidden_vp"),
            nb::arg("margin"), nb::arg("seats") = nb::none(), nb::arg("oracle") = nb::none())
        .def(
            "step",
            [](FastSelfPlay& self, I64 actions, U8v finished, I64 winner, F32v final_margin, I64 turns,
               I64 ended_id) {
                const auto n = static_cast<std::size_t>(self.num_envs());
                check(actions.shape(0) >= n && finished.shape(0) >= n && winner.shape(0) >= n &&
                          final_margin.shape(0) >= 2 * n && turns.shape(0) >= n && ended_id.shape(0) >= n,
                      "buffers are smaller than the number of games");
                nb::gil_scoped_release release;
                return self.step(actions.data(), finished.data(), winner.data(), final_margin.data(),
                                 turns.data(), ended_id.data());
            },
            nb::arg("actions"), nb::arg("finished"), nb::arg("winner"), nb::arg("final_margin"),
            nb::arg("turns"), nb::arg("ended_id"))
        .def("capture_chance", &FastSelfPlay::capture_chance, nb::arg("on") = true,
             "Record every chance event of each step with all the outcomes it could have had (see take_chance).")
        .def_prop_ro("chance_count", &FastSelfPlay::chance_count)
        .def(
            "take_chance",
            [](const FastSelfPlay& self, F32<3> tiles, F32<3> nodes, F32<3> edges, F32<3> players, F32<2> global,
               F32<2> oracle, I64 env, I64 event, F32v prob, U8v actual, I64 seat, F32v known) {
                const auto n = static_cast<std::size_t>(self.chance_count());
                check(tiles.shape(0) >= n && nodes.shape(0) >= n && edges.shape(0) >= n && players.shape(0) >= n &&
                          global.shape(0) >= n && oracle.shape(0) >= n && env.shape(0) >= n && event.shape(0) >= n &&
                          prob.shape(0) >= n && actual.shape(0) >= n && seat.shape(0) >= n && known.shape(0) >= n,
                      "buffers are smaller than chance_count");
                check(oracle.shape(1) == GraphObsSpec::kOracleFeatures, "oracle buffer has the wrong shape");
                check_widths(self.observation(), tiles, nodes, edges, players, global);
                nb::gil_scoped_release release;
                return self.take_chance(tiles.data(), nodes.data(), edges.data(), players.data(), global.data(),
                                        oracle.data(), env.data(), event.data(), prob.data(), actual.data(),
                                        seat.data(), known.data());
            },
            nb::arg("tiles"), nb::arg("nodes"), nb::arg("edges"), nb::arg("players"), nb::arg("global_"),
            nb::arg("oracle"), nb::arg("env"), nb::arg("event"), nb::arg("prob"), nb::arg("actual"),
            nb::arg("seat"), nb::arg("known"),
            "The outcome positions the last step recorded (see FastSelfPlay::take_chance); returns how many.")
        .def_prop_ro("turn_end_capacity", &FastSelfPlay::turn_end_capacity)
        .def("capture_turn_ends", &FastSelfPlay::capture_turn_ends, nb::arg("on") = true,
             "Record, at every step, the position a learner seat leaves when its move (chosen or forced)\n"
             "passes the turn, before the next roll, seen from that seat.")
        .def(
            "take_turn_ends",
            [](FastSelfPlay& self, F32<3> tiles, F32<3> nodes, F32<3> edges, F32<3> players, F32<2> global,
               F32<2> oracle, I64 seat, I64 game_id, std::optional<I64> events) {
                const auto n = static_cast<std::size_t>(self.turn_end_capacity());
                check(tiles.shape(0) >= n && nodes.shape(0) >= n && edges.shape(0) >= n &&
                          players.shape(0) >= n && global.shape(0) >= n && oracle.shape(0) >= n &&
                          seat.shape(0) >= n && game_id.shape(0) >= n,
                      "buffers are smaller than turn_end_capacity");
                check(oracle.shape(1) == GraphObsSpec::kOracleFeatures, "oracle buffer has the wrong shape");
                check_widths(self.observation(), tiles, nodes, edges, players, global);
                if (events.has_value()) check(events->shape(0) >= n, "events buffer is smaller than turn_end_capacity");
                return self.take_turn_ends(tiles.data(), nodes.data(), edges.data(), players.data(),
                                           global.data(), oracle.data(), seat.data(), game_id.data(),
                                           events.has_value() ? events->data() : nullptr);
            },
            nb::arg("tiles"), nb::arg("nodes"), nb::arg("edges"), nb::arg("players"), nb::arg("global_"),
            nb::arg("oracle"), nb::arg("seat"), nb::arg("game_id"), nb::arg("events") = nb::none(),
            "The positions the last step recorded, packed from row 0; returns how many.")
        .def(
            "final_awards",
            [](const FastSelfPlay& self, I64 road, I64 army) {
                const auto n = static_cast<std::size_t>(self.num_envs());
                check(road.shape(0) >= n && army.shape(0) >= n, "buffers are smaller than the number of games");
                self.final_awards(road.data(), army.data());
            },
            nb::arg("road"), nb::arg("army"),
            "For the games the last step finished: the seat holding Longest Road and Largest Army (-1 nobody).")
        .def(
            "final_board",
            [](const FastSelfPlay& self, nb::ndarray<std::int8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> nodes,
               nb::ndarray<std::int8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> edges) {
                const auto n = static_cast<std::size_t>(self.num_envs());
                check(nodes.shape(0) >= n && nodes.shape(1) == 54 && edges.shape(0) >= n && edges.shape(1) == 72,
                      "final_board wants [num_envs, 54] and [num_envs, 72]");
                self.final_board(nodes.data(), edges.data());
            },
            nb::arg("nodes"), nb::arg("edges"),
            "For the games the last step finished: the owner of each vertex and edge at the end\n"
            "(0 nobody, 1 seat 0, 2 seat 1), in the observation's row order.")
        .def(
            "final_players",
            [](const FastSelfPlay& self, F32<3> players) {
                check(players.shape(0) >= static_cast<std::size_t>(self.num_envs()) && players.shape(1) == 2 &&
                          players.shape(2) == GraphObsSpec::kPlayerFeatures,
                      "final_players wants [num_envs, 2, 45]");
                self.final_players(players.data());
            },
            nb::arg("players"),
            "For the games the last step finished: both players' rows of the final position in the\n"
            "first observation format, row 0 seat 0 and row 1 seat 1.");
}

}  // namespace cppanatron::python
