#include "bindings.hpp"

#include <cstring>
#include <stdexcept>
#include <vector>

#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include "cppanatron/action_space.hpp"
#include "cppanatron/graph_obs.hpp"
#include "cppanatron/selfplay.hpp"
#include "cppanatron/search_pool.hpp"

namespace cppanatron::python {
namespace {

template <std::size_t D>
using F32 = nb::ndarray<float, nb::ndim<D>, nb::c_contig, nb::device::cpu>;
using U8 = nb::ndarray<std::uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using U8v = nb::ndarray<std::uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I64 = nb::ndarray<std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using F32v = nb::ndarray<float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

void check(bool ok, const char* what) {
    if (!ok) {
        throw std::invalid_argument(what);
    }
}

}  // namespace

void bind_graph(nb::module_& module) {
    nb::class_<SearchPool>(module, "SearchPool",
                           "Many two-player MCTS searches stepped together; the caller evaluates leaves in batches.")
        .def(nb::init<int, double, std::uint64_t, int>(), nb::arg("sims"), nb::arg("c_puct") = 1.25,
             nb::arg("seed") = 0, nb::arg("threads") = 1)
        .def_prop_ro("num_searches", &SearchPool::num_searches)
        .def_prop_ro("num_actions", &SearchPool::num_actions)
        .def(
            "start",
            [](SearchPool& self, nb::list games, double alpha, double eps, bool gumbel_noise) {
                std::vector<const Game*> ptrs;
                for (auto g : games) {
                    ptrs.push_back(&nb::cast<const Game&>(g));
                }
                self.start(ptrs, alpha, eps, gumbel_noise);
            },
            nb::arg("games"), nb::arg("dirichlet_alpha") = 0.0, nb::arg("dirichlet_eps") = 0.0,
            nb::arg("gumbel_noise") = false)
        .def("set_gumbel", &SearchPool::set_gumbel, nb::arg("considered"), nb::arg("c_visit") = 50.0,
             nb::arg("c_scale") = 0.1,
             "Gumbel root search over `considered` sampled actions (0 = PUCT root).")
        .def(
            "collect",
            [](SearchPool& self, F32<3> at, F32<3> an, F32<3> ae, F32<3> ap, F32<2> ag, U8 am, F32<3> ct,
               F32<3> cn, F32<3> ce, F32<3> cp, F32<2> cg, F32<2> co, I64 owner) {
                const auto n = static_cast<std::size_t>(self.num_searches());
                check(at.shape(0) >= n && ct.shape(0) >= n && am.shape(0) >= n && co.shape(0) >= n &&
                          owner.shape(0) >= n && am.shape(1) == self.num_actions() &&
                          co.shape(1) == GraphObsSpec::kOracleFeatures,
                      "search buffers are too small or the wrong shape");
                nb::gil_scoped_release release;
                return self.collect(at.data(), an.data(), ae.data(), ap.data(), ag.data(), am.data(),
                                    ct.data(), cn.data(), ce.data(), cp.data(), cg.data(), co.data(),
                                    owner.data());
            },
            nb::arg("a_tiles"), nb::arg("a_nodes"), nb::arg("a_edges"), nb::arg("a_players"),
            nb::arg("a_global"), nb::arg("a_mask"), nb::arg("c_tiles"), nb::arg("c_nodes"),
            nb::arg("c_edges"), nb::arg("c_players"), nb::arg("c_global"), nb::arg("c_oracle"),
            nb::arg("owner"))
        .def(
            "apply",
            [](SearchPool& self, F32<2> logits, F32v values) {
                check(logits.shape(1) == self.num_actions(), "logits width is not the action table");
                nb::gil_scoped_release release;
                self.apply(logits.data(), values.data());
            },
            nb::arg("logits"), nb::arg("values"))
        .def(
            "result",
            [](const SearchPool& self, I64 chosen, F32<2> visits, std::optional<F32<2>> policy,
               std::optional<F32v> root_value) {
                const auto n = static_cast<std::size_t>(self.num_searches());
                check(chosen.shape(0) >= n && visits.shape(0) >= n && visits.shape(1) == self.num_actions(),
                      "result buffers are too small");
                check(!policy || (policy->shape(0) >= n && policy->shape(1) == self.num_actions()),
                      "policy buffer is too small");
                check(!root_value || root_value->shape(0) >= n, "root value buffer is too small");
                self.result(chosen.data(), visits.data(), policy ? policy->data() : nullptr,
                            root_value ? root_value->data() : nullptr);
            },
            nb::arg("chosen"), nb::arg("visits"), nb::arg("policy") = nb::none(),
            nb::arg("root_value") = nb::none());

    nb::class_<SelfPlay>(module, "SelfPlay",
                         "Two-player self-play games stepped together in C++ (threaded).")
        .def(
            "__init__",
            [](SelfPlay* self, int num_envs, std::uint64_t seed, int vps_to_win,
               int discard_limit, bool friendly_robber, bool balanced_dice, bool official_rules,
               NumberPlacement number_placement, int turn_cap, int threads) {
                new (self) SelfPlay(
                    num_envs, seed,
                    SelfPlayRules{vps_to_win, discard_limit, friendly_robber, balanced_dice,
                                  official_rules, number_placement, turn_cap},
                    threads);
            },
            nb::arg("num_envs"), nb::kw_only(), nb::arg("seed") = 0, nb::arg("vps_to_win") = 15,
            nb::arg("discard_limit") = 9, nb::arg("friendly_robber") = true,
            nb::arg("balanced_dice") = true, nb::arg("official_rules") = true,
            nb::arg("number_placement") = NumberPlacement::spiral_random_corner,
            nb::arg("turn_cap") = 400, nb::arg("threads") = 1)
        .def_prop_ro("num_envs", &SelfPlay::num_envs)
        .def("set_pool", &SelfPlay::set_pool, nb::arg("size"), nb::arg("fraction"),
             nb::arg("weights") = std::vector<double>{},
             "Pool size, share of games with a pool opponent, optional per-network weights.")
        .def("game", [](const SelfPlay& self, int i) { return Game(self.game(i)); }, nb::arg("index"),
             "A copy of game i.")
        .def(
            "observe",
            [](const SelfPlay& self, F32<3> tiles, F32<3> nodes, F32<3> edges, F32<3> players,
               F32<2> global, U8 mask, I64 seat, I64 policy, I64 game_id, I64 hidden_vp,
               F32v margin, std::optional<I64> seats, std::optional<F32<2>> oracle) {
                const auto n = static_cast<std::size_t>(self.num_envs());
                check(tiles.shape(0) >= n && nodes.shape(0) >= n && edges.shape(0) >= n &&
                          players.shape(0) >= n && global.shape(0) >= n && mask.shape(0) >= n &&
                          seat.shape(0) >= n && policy.shape(0) >= n && game_id.shape(0) >= n &&
                          hidden_vp.shape(0) >= n && margin.shape(0) >= n,
                      "buffers are smaller than the number of games");
                check(mask.shape(1) == self.space().size(), "mask width is not the action table");
                const std::int64_t* forced = seats.has_value() ? seats->data() : nullptr;
                float* hidden = nullptr;
                if (oracle.has_value()) {
                    check(oracle->shape(0) >= n &&
                              oracle->shape(1) == GraphObsSpec::kOracleFeatures,
                          "oracle buffer has the wrong shape");
                    hidden = oracle->data();
                }
                nb::gil_scoped_release release;
                self.observe(tiles.data(), nodes.data(), edges.data(), players.data(),
                             global.data(), mask.data(), seat.data(), policy.data(),
                             game_id.data(), hidden_vp.data(), margin.data(), forced, hidden);
            },
            nb::arg("tiles"), nb::arg("nodes"), nb::arg("edges"), nb::arg("players"),
            nb::arg("global_"), nb::arg("mask"), nb::arg("seat"), nb::arg("policy"),
            nb::arg("game_id"), nb::arg("hidden_vp"), nb::arg("margin"),
            nb::arg("seats") = nb::none(), nb::arg("oracle") = nb::none())
        .def(
            "step",
            [](SelfPlay& self, I64 actions, U8v finished, I64 winner, F32v final_margin,
               I64 turns, I64 ended_id) {
                const auto n = static_cast<std::size_t>(self.num_envs());
                check(actions.shape(0) >= n && finished.shape(0) >= n && winner.shape(0) >= n &&
                          final_margin.shape(0) >= 2 * n && turns.shape(0) >= n &&
                          ended_id.shape(0) >= n,
                      "buffers are smaller than the number of games");
                nb::gil_scoped_release release;
                return self.step(actions.data(), finished.data(), winner.data(),
                                 final_margin.data(), turns.data(), ended_id.data());
            },
            nb::arg("actions"), nb::arg("finished"), nb::arg("winner"), nb::arg("final_margin"),
            nb::arg("turns"), nb::arg("ended_id"));

    module.attr("GRAPH_TILE_FEATURES") = GraphObsSpec::kTileFeatures;
    module.attr("GRAPH_NODE_FEATURES") = GraphObsSpec::kNodeFeatures;
    module.attr("GRAPH_EDGE_FEATURES") = GraphObsSpec::kEdgeFeatures;
    module.attr("GRAPH_PLAYER_FEATURES") = GraphObsSpec::kPlayerFeatures;
    module.attr("GRAPH_GLOBAL_FEATURES") = GraphObsSpec::kGlobalFeatures;
    module.attr("GRAPH_ORACLE_FEATURES") = GraphObsSpec::kOracleFeatures;

    module.def(
        "graph_topology",
        [](const Game& game) {
            const GraphTopology topo = graph_topology(game.board().map());
            nb::list tiles;
            nb::list tile_nodes;
            for (std::size_t i = 0; i < topo.tiles.size(); ++i) {
                tiles.append(coordinate_to_python(topo.tiles[i]));
                tile_nodes.append(to_tuple(topo.tile_nodes[i]));
            }
            nb::list edges;
            for (const Edge& e : topo.edges) {
                edges.append(nb::make_tuple(e.a, e.b));
            }
            nb::dict out;
            out["tiles"] = tiles;
            out["tile_nodes"] = tile_nodes;
            out["edges"] = edges;
            out["num_nodes"] = topo.num_nodes;
            return out;
        },
        nb::arg("game"),
        "Row orders of the graph observation: land hex coordinates and their six\n"
        "nodes, land edges, and the node count. Fixed for a map type.");

    module.def(
        "encode_graph_batch",
        [](nb::list games, nb::list seats, const FlatActionSpace& space, F32<3> tiles,
           F32<3> nodes, F32<3> edges, F32<3> players, F32<2> global, U8 mask) {
            const std::size_t batch = games.size();
            check(seats.size() == batch, "one seat per game");
            check(tiles.shape(0) >= batch && nodes.shape(0) >= batch && edges.shape(0) >= batch &&
                      players.shape(0) >= batch && global.shape(0) >= batch &&
                      mask.shape(0) >= batch,
                  "buffers are smaller than the batch");
            check(tiles.shape(2) == GraphObsSpec::kTileFeatures &&
                      nodes.shape(2) == GraphObsSpec::kNodeFeatures &&
                      edges.shape(2) == GraphObsSpec::kEdgeFeatures &&
                      players.shape(1) == 2 && players.shape(2) == GraphObsSpec::kPlayerFeatures &&
                      global.shape(1) == GraphObsSpec::kGlobalFeatures &&
                      mask.shape(1) == space.size(),
                  "buffer feature widths do not match the graph observation");
            std::vector<const Game*> pointers;
            std::vector<Color> colors;
            pointers.reserve(batch);
            for (std::size_t i = 0; i < batch; ++i) {
                const Game& game = nb::cast<const Game&>(games[i]);
                pointers.push_back(&game);
                const int seat = nb::cast<int>(seats[i]);
                check(seat == 0 || seat == 1, "seat must be 0 or 1");
                colors.push_back(game.colors()[static_cast<std::size_t>(seat)]);
            }
            const std::size_t ts = tiles.shape(1) * tiles.shape(2);
            const std::size_t ns = nodes.shape(1) * nodes.shape(2);
            const std::size_t es = edges.shape(1) * edges.shape(2);
            const std::size_t ps = players.shape(1) * players.shape(2);
            const std::size_t gs = global.shape(1);
            const std::size_t ms = mask.shape(1);
            {
                nb::gil_scoped_release release;
                for (std::size_t i = 0; i < batch; ++i) {
                    const Game& game = *pointers[i];
                    encode_graph(game, colors[i], tiles.data() + i * ts, nodes.data() + i * ns,
                                 edges.data() + i * es, players.data() + i * ps,
                                 global.data() + i * gs);
                    std::uint8_t* m = mask.data() + i * ms;
                    std::memset(m, 0, ms);
                    if (game.current_color() == colors[i]) {
                        for (const Action& action : game.playable_actions()) {
                            m[space.index(action, game.colors())] = 1;
                        }
                    }
                }
            }
        },
        nb::arg("games"), nb::arg("seats"), nb::arg("space"), nb::arg("tiles"), nb::arg("nodes"),
        nb::arg("edges"), nb::arg("players"), nb::arg("global_"), nb::arg("mask"),
        "Encode each game from its seat's view into the batch buffers, with the\n"
        "seat's legal-action mask (all zero when it is not the seat's decision).");

    module.def(
        "encode_oracle_batch",
        [](nb::list games, nb::list seats, F32<2> out) {
            const std::size_t batch = games.size();
            check(seats.size() == batch, "one seat per game");
            check(out.shape(0) >= batch && out.shape(1) == GraphObsSpec::kOracleFeatures,
                  "oracle buffer is too small or the wrong width");
            for (std::size_t i = 0; i < batch; ++i) {
                encode_oracle(nb::cast<const Game&>(games[i]), nb::cast<int>(seats[i]),
                              out.data() + i * GraphObsSpec::kOracleFeatures);
            }
        },
        nb::arg("games"), nb::arg("seats"), nb::arg("out"),
        "Privileged-critic rows: each seat's opponent's hidden information (training only).");
}

}  // namespace cppanatron::python
