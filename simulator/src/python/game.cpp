#include "bindings.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <variant>

#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "cppanatron/action_space.hpp"
#include "cppanatron/board.hpp"
#include "cppanatron/game.hpp"
#include "cppanatron/map.hpp"
#include "cppanatron/value_player.hpp"

namespace cppanatron::python {
namespace {

using PlayerRef = std::variant<int, Color>;

/** PlayerState plus the turn-relative counters observations report. */
struct PlayerSnapshot {
    PlayerState state;
    int turns_since_last_knight{};
    int turns_since_last_development_card_bought{};
};

Color resolve_color(const Game& game, const PlayerRef& player) {
    if (const auto* color = std::get_if<Color>(&player)) {
        return *color;
    }
    const int index = std::get<int>(player);
    if (index < 0 || static_cast<std::size_t>(index) >= game.colors().size()) {
        throw std::out_of_range("player index is out of range");
    }
    return game.colors()[static_cast<std::size_t>(index)];
}

int turns_since(const Game& game, int completed_turn) {
    return completed_turn < 0 ? -1 : game.completed_turns() - completed_turn;
}

PlayerSnapshot snapshot(const Game& game, Color color) {
    const PlayerState& state = game.player(color);
    return {
        state,
        turns_since(game, state.last_knight_completed_turn),
        turns_since(game, state.last_development_card_bought_completed_turn),
    };
}

std::optional<int> player_index(const Game& game, std::optional<Color> color) {
    if (!color.has_value()) {
        return std::nullopt;
    }
    const auto& colors = game.colors();
    return static_cast<int>(std::find(colors.begin(), colors.end(), *color) - colors.begin());
}

std::vector<Color> game_colors(const std::variant<int, std::vector<Color>>& players) {
    if (const auto* colors = std::get_if<std::vector<Color>>(&players)) {
        return *colors;
    }
    const int count = std::get<int>(players);
    if (count < 1 || count > static_cast<int>(kColors.size())) {
        throw std::invalid_argument("a game needs between one and four players");
    }
    return {kColors.begin(), kColors.begin() + count};
}

nb::tuple edge_to_python(Edge edge) { return nb::make_tuple(edge.a, edge.b); }

Edge edge_from_python(const std::array<int, 2>& edge) { return Edge{edge[0], edge[1]}.normalized(); }

nb::dict buildings_to_python(const Board& board) {
    nb::dict result;
    for (const auto& [node, building] : board.buildings()) {
        result[nb::int_(node)] = nb::make_tuple(building.color, building.building);
    }
    return result;
}

nb::dict roads_to_python(const Board& board) {
    nb::dict result;
    for (const auto& [edge, color] : board.roads()) {
        result[edge_to_python(edge)] = nb::cast(color);
    }
    return result;
}

nb::dict tiles_to_python(const CatanMap& map, bool land_only) {
    nb::dict result;
    for (const auto& [coordinate, index] : map.coordinate_to_tile()) {
        const Tile& tile = map.tiles()[static_cast<std::size_t>(index)];
        if (!land_only || tile.kind == TileKind::land) {
            result[coordinate_to_python(coordinate)] = nb::cast(tile, nb::rv_policy::copy);
        }
    }
    return result;
}

Vector<bool> action_mask(const FlatActionSpace& space, const Game& game) {
    // std::vector<bool> is bit-packed, so NumPy needs its own byte-per-entry buffer.
    auto* legal = new bool[space.size()]();
    nb::capsule owner(legal, [](void* pointer) noexcept { delete[] static_cast<bool*>(pointer); });
    for (const Action& action : game.playable_actions()) {
        legal[space.index(action, game.colors())] = true;
    }
    return Vector<bool>(legal, {space.size()}, owner);
}

}  // namespace

void bind_game(nb::module_& module) {
    nb::class_<Tile>(module, "Tile", "A board hexagon: land, water or port.")
        .def_ro("kind", &Tile::kind)
        .def_ro("id", &Tile::id)
        .def_ro("resource", &Tile::resource)
        .def_ro("number", &Tile::number)
        .def_ro("port_direction", &Tile::port_direction)
        .def_prop_ro(
            "nodes", [](const Tile& tile) { return to_tuple(tile.nodes); },
            "Node ids ordered NORTH, NORTHEAST, SOUTHEAST, SOUTH, SOUTHWEST, NORTHWEST.")
        .def_prop_ro(
            "edges",
            [](const Tile& tile) {
                nb::list edges;
                for (Edge edge : tile.edges) {
                    edges.append(edge_to_python(edge));
                }
                return nb::tuple(edges);
            },
            "Edges ordered EAST, SOUTHEAST, SOUTHWEST, WEST, NORTHWEST, NORTHEAST.")
        .def("__repr__", [](const Tile& tile) {
            return nb::str("Tile({!r}, id={}, resource={!r}, number={!r})")
                .format(tile.kind, tile.id, nb::cast(tile.resource), nb::cast(tile.number));
        });

    nb::class_<CatanMap>(module, "CatanMap")
        .def_static(
            "build", &CatanMap::build, nb::arg("map_type"), nb::arg("seed") = 0,
            nb::arg("number_placement") = NumberPlacement::official_spiral)
        .def_prop_ro(
            "tiles", [](const CatanMap& map) { return tiles_to_python(map, false); },
            "Every tile keyed by cube coordinate, like Catanatron's CatanMap.tiles.")
        .def_prop_ro(
            "land_tiles", [](const CatanMap& map) { return tiles_to_python(map, true); })
        .def_prop_ro(
            "land_nodes",
            [](const CatanMap& map) {
                return nb::frozenset(nb::cast(std::vector<int>(
                    map.land_nodes().begin(), map.land_nodes().end())));
            })
        .def_prop_ro(
            "land_edges",
            [](const CatanMap& map) {
                nb::list edges;
                for (Edge edge : map.land_edges()) {
                    edges.append(edge_to_python(edge));
                }
                return edges;
            })
        .def(
            "tile_at",
            [](const CatanMap& map, nb::handle coordinate) {
                return map.tile_at(coordinate_from_python(coordinate));
            },
            nb::arg("coordinate"))
        .def_prop_ro("num_nodes", &CatanMap::num_nodes);

    nb::class_<Board>(module, "Board", "Live, read-only view of a game's board.")
        .def_prop_ro("map", &Board::map, nb::rv_policy::reference_internal)
        .def_prop_ro(
            "buildings", &buildings_to_python, "``{node: (Color, Building)}`` snapshot.")
        .def_prop_ro("roads", &roads_to_python, "``{(a, b): Color}`` snapshot with ``a < b``.")
        .def_prop_ro(
            "robber_coordinate",
            [](const Board& board) { return coordinate_to_python(board.robber_coordinate()); })
        .def(
            "buildable_node_ids", &Board::buildable_node_ids, nb::arg("color"),
            nb::arg("initial_build_phase") = false)
        .def(
            "buildable_edges",
            [](const Board& board, Color color) {
                nb::list edges;
                for (Edge edge : board.buildable_edges(color)) {
                    edges.append(edge_to_python(edge));
                }
                return edges;
            },
            nb::arg("color"))
        .def(
            "player_port_resources",
            [](const Board& board, Color color) {
                nb::set result;
                for (const auto& resource : board.player_port_resources(color)) {
                    result.add(nb::cast(resource));
                }
                return result;
            },
            nb::arg("color"), "Port resources a player can trade at; None is a 3:1 port.")
        .def("node_color", &Board::node_color, nb::arg("node"))
        .def(
            "edge_color",
            [](const Board& board, const std::array<int, 2>& edge) {
                return board.edge_color(edge_from_python(edge));
            },
            nb::arg("edge"))
        .def("longest_road", &Board::longest_road, nb::arg("color"))
        .def_prop_ro("longest_road_color", &Board::longest_road_color);

    nb::class_<PlayerSnapshot>(module, "PlayerState", "Snapshot of one player's state.")
        .def_prop_ro("victory_points", [](const PlayerSnapshot& p) { return p.state.victory_points; })
        .def_prop_ro(
            "actual_victory_points",
            [](const PlayerSnapshot& p) { return p.state.actual_victory_points; })
        .def_prop_ro("roads_available", [](const PlayerSnapshot& p) { return p.state.roads_available; })
        .def_prop_ro(
            "settlements_available",
            [](const PlayerSnapshot& p) { return p.state.settlements_available; })
        .def_prop_ro(
            "cities_available", [](const PlayerSnapshot& p) { return p.state.cities_available; })
        .def_prop_ro("has_road", [](const PlayerSnapshot& p) { return p.state.has_road; })
        .def_prop_ro("has_army", [](const PlayerSnapshot& p) { return p.state.has_army; })
        .def_prop_ro("has_rolled", [](const PlayerSnapshot& p) { return p.state.has_rolled; })
        .def_prop_ro(
            "has_played_development_card_in_turn",
            [](const PlayerSnapshot& p) { return p.state.has_played_development_card_in_turn; })
        .def_prop_ro(
            "longest_road_length",
            [](const PlayerSnapshot& p) { return p.state.longest_road_length; })
        .def_prop_ro(
            "resources", [](const PlayerSnapshot& p) { return to_tuple(p.state.resources); },
            "Hand counts ordered WOOD, BRICK, SHEEP, WHEAT, ORE.")
        .def_prop_ro(
            "development_cards",
            [](const PlayerSnapshot& p) { return to_tuple(p.state.development_cards); },
            "Unplayed card counts in DevelopmentCard order.")
        .def_prop_ro(
            "played_development_cards",
            [](const PlayerSnapshot& p) { return to_tuple(p.state.played_development_cards); })
        .def_prop_ro(
            "development_card_owned_at_start",
            [](const PlayerSnapshot& p) {
                return to_tuple(p.state.development_card_owned_at_start);
            },
            "Whether each playable card type was held at the start of the turn.")
        .def_prop_ro("settlements", [](const PlayerSnapshot& p) { return p.state.settlements; })
        .def_prop_ro("cities", [](const PlayerSnapshot& p) { return p.state.cities; })
        .def_prop_ro(
            "roads",
            [](const PlayerSnapshot& p) {
                nb::list roads;
                for (Edge edge : p.state.roads) {
                    roads.append(edge_to_python(edge));
                }
                return roads;
            })
        .def_ro("turns_since_last_knight", &PlayerSnapshot::turns_since_last_knight)
        .def_ro(
            "turns_since_last_development_card_bought",
            &PlayerSnapshot::turns_since_last_development_card_bought);

    nb::class_<Game>(
        module, "Game",
        "A complete game state. Copying a game copies its RNG, so copies replay\n"
        "identically; pass explicit chance outcomes to execute() to diverge.")
        .def(
            "__init__",
            [](Game* self, const std::variant<int, std::vector<Color>>& players, MapType map_type,
               std::uint64_t seed, std::optional<std::uint64_t> map_seed,
               NumberPlacement number_placement, int discard_limit, bool friendly_robber,
               int vps_to_win, bool balanced_dice, bool official_rules) {
                new (self) Game(
                    game_colors(players), map_type, seed, discard_limit, friendly_robber,
                    vps_to_win, number_placement, map_seed, balanced_dice, official_rules);
            },
            nb::arg("players") = 2, nb::kw_only(), nb::arg("map_type") = MapType::base,
            nb::arg("seed") = 0, nb::arg("map_seed") = nb::none(),
            nb::arg("number_placement") = NumberPlacement::official_spiral,
            nb::arg("discard_limit") = 7, nb::arg("friendly_robber") = false,
            nb::arg("vps_to_win") = 10, nb::arg("balanced_dice") = false,
            nb::arg("official_rules") = false,
            "Create a game for ``players`` (a count or explicit seating order).\n\n"
            "``seed`` drives dice, cards and steals; ``map_seed`` (default ``seed``)\n"
            "drives the board.")
        .def_static(
            "from_layout",
            [](const std::variant<int, std::vector<Color>>& players, nb::dict land,
               nb::dict ports, MapType map_type, std::uint64_t seed, int discard_limit,
               bool friendly_robber, int vps_to_win, bool balanced_dice, bool official_rules) {
                std::map<Coordinate, std::pair<std::optional<Resource>, std::optional<int>>>
                    land_layout;
                for (auto [key, value] : land) {
                    nb::tuple pair = nb::cast<nb::tuple>(value);
                    if (pair.size() != 2) {
                        throw std::invalid_argument("a land tile is (resource or None, number or None)");
                    }
                    land_layout[coordinate_from_python(key)] = {
                        nb::cast<std::optional<Resource>>(pair[0]),
                        nb::cast<std::optional<int>>(pair[1])};
                }
                std::map<Coordinate, std::optional<Resource>> port_layout;
                for (auto [key, value] : ports) {
                    port_layout[coordinate_from_python(key)] =
                        nb::cast<std::optional<Resource>>(value);
                }
                return Game(
                    game_colors(players), CatanMap::from_layout(map_type, land_layout, port_layout),
                    seed, discard_limit, friendly_robber, vps_to_win, balanced_dice,
                    official_rules);
            },
            nb::arg("players"), nb::arg("land"), nb::arg("ports"), nb::kw_only(),
            nb::arg("map_type") = MapType::base, nb::arg("seed") = 0,
            nb::arg("discard_limit") = 7, nb::arg("friendly_robber") = false,
            nb::arg("vps_to_win") = 10, nb::arg("balanced_dice") = false,
            nb::arg("official_rules") = false,
            "A game on a given board: ``land`` maps each land coordinate to\n"
            "``(resource or None, number or None)`` (None, None for the desert);\n"
            "``ports`` maps each port coordinate to its resource, None for 3:1.")
        .def(
            "swap_development_card",
            [](Game& game, const PlayerRef& player, DevelopmentCard give, DevelopmentCard take) {
                game.swap_development_card(resolve_color(game, player), give, take);
            },
            nb::arg("player"), nb::arg("give"), nb::arg("take"),
            "Hidden-card bookkeeping: trade one held card for one from the deck.")
        .def(
            "mark_development_card_playable",
            [](Game& game, const PlayerRef& player, DevelopmentCard card) {
                game.mark_development_card_playable(resolve_color(game, player), card);
            },
            nb::arg("player"), nb::arg("card"),
            "Hidden-card bookkeeping: let a held card be played this turn.")
        .def("__repr__", [](const Game& game) {
            return nb::str("Game(colors={!r}, current_color={!r}, current_prompt={!r}, num_turns={})")
                .format(game.colors(), game.current_color(), game.current_prompt(), game.num_turns());
        })
        .def("copy", [](const Game& game) { return Game(game); })
        .def("__copy__", [](const Game& game) { return Game(game); })
        .def("__deepcopy__", [](const Game& game, nb::handle) { return Game(game); }, nb::arg("memo"))
        .def_prop_ro("colors", &Game::colors, nb::rv_policy::copy)
        .def_prop_ro("num_players", [](const Game& game) { return game.colors().size(); })
        .def_prop_ro("current_color", &Game::current_color)
        .def_prop_ro("current_player_index", &Game::current_player_index)
        .def_prop_ro("current_turn_index", &Game::current_turn_index)
        .def_prop_ro("current_prompt", &Game::current_prompt)
        .def_prop_ro("num_turns", &Game::num_turns)
        .def_prop_ro("completed_turns", &Game::completed_turns)
        .def_prop_ro("is_initial_build_phase", &Game::is_initial_build_phase)
        .def_prop_ro("is_discarding", &Game::is_discarding)
        .def_prop_ro("is_moving_robber", &Game::is_moving_robber)
        .def_prop_ro("is_road_building", &Game::is_road_building)
        .def_prop_ro("vps_to_win", &Game::victory_points_to_win)
        .def_prop_ro("discard_limit", &Game::discard_limit)
        .def_prop_ro("friendly_robber", &Game::friendly_robber)
        .def_prop_ro("balanced_dice", &Game::balanced_dice)
        .def_prop_ro("official_rules", &Game::official_rules)
        .def(
            "roll_probabilities",
            [](const Game& game, std::optional<PlayerRef> player) {
                const Color color = player.has_value() ? resolve_color(game, *player)
                                                       : game.current_color();
                return to_tuple(game.roll_probabilities(color));
            },
            nb::arg("player") = nb::none(),
            "Probabilities of totals 2..12 for a player's next roll (default: the\n"
            "player to move): Balanced Dice odds, or the two-dice odds.")
        .def_prop_ro(
            "dice_deck",
            [](const Game& game) {
                const BalancedDice& d = game.dice_deck();
                nb::dict out;
                out["left"] = to_tuple(d.left());
                out["cards_left"] = d.cards_left();
                nb::list recent;
                for (int i = 0; i < d.recent_size(); ++i) {
                    recent.append(static_cast<int>(d.recent()[static_cast<std::size_t>(i)]));
                }
                out["recent"] = nb::tuple(recent);
                out["sevens"] = to_tuple(d.sevens());
                out["seen_mask"] = static_cast<int>(d.seen_mask());
                out["streak_player"] = d.streak_player();
                out["streak_length"] = d.streak_length();
                return out;
            },
            "Balanced Dice state: cards left per total 2..12, the last rolls, sevens\n"
            "per seat and the current run of sevens.")
        .def_prop_ro(
            "resource_bank", [](const Game& game) { return to_tuple(game.resource_bank()); })
        .def_prop_ro("development_cards_remaining", &Game::development_cards_remaining)
        .def_prop_ro(
            "development_deck",
            [](const Game& game) {
                nb::list out;
                for (DevelopmentCard card : game.development_deck()) {
                    out.append(nb::cast(card));
                }
                return nb::tuple(out);
            },
            "The development deck, top card last. Hidden information: a mirror\n"
            "or a determinized copy holds a guess here, not the host's deck.")
        // Copies: the game regenerates this vector on every transition.
        .def_prop_ro("playable_actions", &Game::playable_actions, nb::rv_policy::copy)
        .def_prop_ro("winning_color", &Game::winning_color)
        .def_prop_ro(
            "winning_player_index",
            [](const Game& game) { return player_index(game, game.winning_color()); })
        .def_prop_ro("board", &Game::board, nb::rv_policy::reference_internal)
        .def(
            "player",
            [](const Game& game, const PlayerRef& player) {
                return snapshot(game, resolve_color(game, player));
            },
            nb::arg("player"), "Snapshot of a player by seat index or Color.")
        .def_prop_ro(
            "players",
            [](const Game& game) {
                std::vector<PlayerSnapshot> players;
                for (Color color : game.colors()) {
                    players.push_back(snapshot(game, color));
                }
                return players;
            })
        .def(
            "remaining_discards",
            [](const Game& game, const PlayerRef& player) {
                return game.remaining_discards(resolve_color(game, player));
            },
            nb::arg("player"))
        .def(
            "execute",
            [](Game& game, const Action& action, std::optional<std::array<int, 2>> dice,
               std::optional<DevelopmentCard> development_card,
               std::optional<Resource> stolen_resource) {
                std::optional<Dice> replay_dice;
                if (dice.has_value()) {
                    const auto [first, second] = *dice;
                    if (first < 1 || first > 6 || second < 1 || second > 6) {
                        throw std::invalid_argument("dice must both be in [1, 6]");
                    }
                    replay_dice = Dice{first, second};
                }
                game.execute(
                    resolve_playable(game, action), replay_dice, development_card, stolen_resource);
            },
            nb::arg("action"), nb::kw_only(), nb::arg("dice") = nb::none(),
            nb::arg("development_card") = nb::none(), nb::arg("stolen_resource") = nb::none(),
            "Apply an action. Chance outcomes (dice, drawn card, stolen resource)\n"
            "come from the game's RNG unless given, as when replaying a record.\n"
            "Raises ValueError for actions that are not currently playable.")
        .def(
            "search_equivalent", &Game::search_equivalent, nb::arg("other"),
            "Exact state equality, including hidden state and RNG.")
        .def(
            "set_resources",
            [](Game& game, const PlayerRef& player, const std::array<int, 5>& resources) {
                game.set_resources(resolve_color(game, player), resources);
            },
            nb::arg("player"), nb::arg("resources"),
            "Scenario setup: overwrite a hand without debiting the bank.")
        .def(
            "set_resource_bank",
            [](Game& game, const std::array<int, 5>& bank) { game.set_resource_bank(bank); },
            nb::arg("bank"), "Scenario setup: overwrite the supply's resource counts.")
        .def(
            "set_development_cards",
            [](Game& game, const PlayerRef& player, const std::array<int, 5>& cards) {
                game.set_development_cards(resolve_color(game, player), cards);
            },
            nb::arg("player"), nb::arg("cards"),
            "Scenario setup: overwrite unplayed development cards, playable this turn.\n"
            "Victory point cards must be bought instead.")
        .def(
            "determinize_development_cards",
            [](Game& game, const PlayerRef& player, const std::array<int, 5>& cards,
               std::uint64_t seed) {
                game.determinize_development_cards(resolve_color(game, player), cards, seed);
            },
            nb::arg("player"), nb::arg("cards"), nb::arg("seed") = 0,
            "Information-set determinization: deal a player's hidden development cards\n"
            "from the cards they could hold (their hand plus the deck), return the rest\n"
            "to a reshuffled deck, and keep victory points consistent.");

    nb::class_<FlatActionSpace>(
        module, "FlatActionSpace",
        "CatanRL's fixed action table. Robber victims are relative seat offsets,\n"
        "so one table serves every seat.")
        .def(nb::init<int, MapType>(), nb::arg("num_players"), nb::arg("map_type"))
        .def("__len__", &FlatActionSpace::size)
        .def_prop_ro("size", &FlatActionSpace::size)
        .def_prop_ro("actions", &FlatActionSpace::actions, nb::rv_policy::copy)
        .def("__getitem__", &FlatActionSpace::at, nb::arg("index"), nb::rv_policy::copy)
        .def(
            "index",
            [](const FlatActionSpace& space, const Action& action, const Game& game) {
                return space.index(action, game.colors());
            },
            nb::arg("action"), nb::arg("game"), "Flat index of a game action.")
        .def(
            "decode",
            [](const FlatActionSpace& space, std::size_t index, const Game& game) {
                return space.decode(index, game.current_color(), game.colors());
            },
            nb::arg("index"), nb::arg("game"),
            "The action a flat index means for the game's current player.")
        .def("mask", &action_mask, nb::arg("game"), "Boolean legality mask over the table.");

    nb::class_<ValueWeights>(module, "ValueWeights", "Weights of Catanatron's value heuristic.")
        .def(nb::init<>())
        .def_rw("public_vps", &ValueWeights::public_vps)
        .def_rw("production", &ValueWeights::production)
        .def_rw("enemy_production", &ValueWeights::enemy_production)
        .def_rw("num_tiles", &ValueWeights::num_tiles)
        .def_rw("reachable_production_0", &ValueWeights::reachable_production_0)
        .def_rw("reachable_production_1", &ValueWeights::reachable_production_1)
        .def_rw("buildable_nodes", &ValueWeights::buildable_nodes)
        .def_rw("longest_road", &ValueWeights::longest_road)
        .def_rw("hand_synergy", &ValueWeights::hand_synergy)
        .def_rw("hand_resources", &ValueWeights::hand_resources)
        .def_rw("discard_penalty", &ValueWeights::discard_penalty)
        .def_rw("hand_devs", &ValueWeights::hand_devs)
        .def_rw("army_size", &ValueWeights::army_size);

    module.def(
        "value_action", &value_action, nb::arg("game"), nb::arg("weights") = ValueWeights{},
        nb::call_guard<nb::gil_scoped_release>(),
        "The action Catanatron's ValueFunctionPlayer would choose.");
    module.def(
        "value_score",
        [](const Game& game, const PlayerRef& player, const ValueWeights& weights) {
            return value_score(game, resolve_color(game, player), weights);
        },
        nb::arg("game"), nb::arg("player"), nb::arg("weights") = ValueWeights{},
        "Catanatron's value heuristic for a player by seat index or Color.");
}

}  // namespace cppanatron::python
