#include "cppanatron/graph_obs.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cppanatron {
namespace {

constexpr std::array<int, 5> kDevTotals{14, 2, 2, 2, 5};  // knight, yop, monopoly, rb, vp

int pips(int number) { return 6 - std::abs(7 - number); }

std::pair<int, int> port_nodes(const Tile& tile) {
    switch (*tile.port_direction) {
        case Direction::west: return {tile.nodes[5], tile.nodes[4]};
        case Direction::northwest: return {tile.nodes[0], tile.nodes[5]};
        case Direction::northeast: return {tile.nodes[1], tile.nodes[0]};
        case Direction::east: return {tile.nodes[2], tile.nodes[1]};
        case Direction::southeast: return {tile.nodes[3], tile.nodes[2]};
        case Direction::southwest: return {tile.nodes[4], tile.nodes[3]};
    }
    return {-1, -1};
}

std::size_t ri(Resource r) { return static_cast<std::size_t>(r); }

}  // namespace

GraphTopology graph_topology(const CatanMap& map) {
    GraphTopology topo;
    for (const auto& [coordinate, index] : map.coordinate_to_tile()) {
        const Tile& tile = map.tiles().at(static_cast<std::size_t>(index));
        if (tile.kind == TileKind::land) {
            topo.tiles.push_back(coordinate);
            topo.tile_nodes.push_back(tile.nodes);
        }
    }
    topo.edges = map.land_edges();
    topo.num_nodes = map.num_nodes();
    return topo;
}

void encode_graph(
    const Game& game,
    Color me,
    float* tiles,
    float* nodes,
    float* edges,
    float* players,
    float* global) {
    if (game.colors().size() != 2) {
        throw std::invalid_argument("the graph observation is for two-player games");
    }
    const Board& board = game.board();
    const CatanMap& map = board.map();
    const Color opp = game.colors()[0] == me ? game.colors()[1] : game.colors()[0];
    const std::array<Color, 2> seats{me, opp};
    const int num_nodes = map.num_nodes();
    const int target = game.victory_points_to_win();

    std::fill(tiles, tiles + 19 * GraphObsSpec::kTileFeatures, 0.0f);
    std::fill(nodes, nodes + num_nodes * GraphObsSpec::kNodeFeatures, 0.0f);
    std::fill(edges, edges + map.land_edges().size() * GraphObsSpec::kEdgeFeatures, 0.0f);
    std::fill(players, players + 2 * GraphObsSpec::kPlayerFeatures, 0.0f);
    std::fill(global, global + GraphObsSpec::kGlobalFeatures, 0.0f);

    // Who rolls next: the turn player if it has not rolled yet, else the other seat.
    const Color turn_color = game.colors()[static_cast<std::size_t>(game.current_turn_index())];
    const Color other_color = turn_color == me ? opp : me;
    const Color roller = game.player(turn_color).has_rolled ? other_color : turn_color;
    const auto roller_odds = game.roll_probabilities(roller);

    // Hexes; also each node's adjacent producing hexes for production sums.
    std::vector<std::array<float, 5>> node_pips(static_cast<std::size_t>(num_nodes));
    std::vector<std::vector<std::pair<int, float>>> node_production(  // (resource, per-roll)
        static_cast<std::size_t>(num_nodes));
    int t = 0;
    for (const auto& [coordinate, index] : map.coordinate_to_tile()) {
        const Tile& tile = map.tiles().at(static_cast<std::size_t>(index));
        if (tile.kind != TileKind::land) {
            continue;
        }
        float* row = tiles + t * GraphObsSpec::kTileFeatures;
        if (tile.resource.has_value()) {
            row[ri(*tile.resource)] = 1.0f;
        } else {
            row[5] = 1.0f;  // desert
        }
        const bool robbed = coordinate == board.robber_coordinate();
        if (tile.number.has_value()) {
            const int n = *tile.number;
            row[6] = n / 12.0f;
            row[7] = pips(n) / 5.0f;
            row[9] = static_cast<float>(roller_odds[static_cast<std::size_t>(n - 2)]) * 5.0f;
            for (int node : tile.nodes) {
                node_pips[static_cast<std::size_t>(node)][ri(*tile.resource)] += pips(n);
                if (!robbed) {
                    node_production[static_cast<std::size_t>(node)].push_back(
                        {static_cast<int>(ri(*tile.resource)), pips(n) / 36.0f});
                }
            }
        }
        row[8] = robbed ? 1.0f : 0.0f;
        ++t;
    }

    // Intersections.
    std::vector<int> port_kind(static_cast<std::size_t>(num_nodes), -1);  // 0 = 3:1, 1+r = 2:1
    for (const Tile& tile : map.tiles()) {
        if (tile.kind != TileKind::port || !tile.port_direction.has_value()) {
            continue;
        }
        const auto [a, b] = port_nodes(tile);
        const int kind = tile.resource.has_value() ? 1 + static_cast<int>(ri(*tile.resource)) : 0;
        port_kind[static_cast<std::size_t>(a)] = kind;
        port_kind[static_cast<std::size_t>(b)] = kind;
    }
    const bool initial = game.is_initial_build_phase();
    for (int s = 0; s < 2; ++s) {
        for (int node : board.buildable_node_ids(seats[static_cast<std::size_t>(s)], initial)) {
            nodes[node * GraphObsSpec::kNodeFeatures + 10 + s] = 1.0f;
        }
    }
    for (int node = 0; node < num_nodes; ++node) {
        float* row = nodes + node * GraphObsSpec::kNodeFeatures;
        const auto it = board.buildings().find(node);
        if (it != board.buildings().end()) {
            const int owner = it->second.color == me ? 0 : 2;
            row[owner + (it->second.building == Building::city ? 1 : 0)] = 1.0f;
        }
        const int kind = port_kind[static_cast<std::size_t>(node)];
        if (kind >= 0) {
            row[4 + kind] = 1.0f;
        }
        for (int r = 0; r < 5; ++r) {
            row[12 + r] = node_pips[static_cast<std::size_t>(node)][static_cast<std::size_t>(r)] / 10.0f;
        }
    }

    // Edges.
    const auto& land_edges = map.land_edges();
    std::array<std::vector<Edge>, 2> buildable{
        board.buildable_edges(me), board.buildable_edges(opp)};
    for (auto& v : buildable) {
        std::sort(v.begin(), v.end());
    }
    for (std::size_t e = 0; e < land_edges.size(); ++e) {
        float* row = edges + e * GraphObsSpec::kEdgeFeatures;
        const auto owner = board.edge_color(land_edges[e]);
        if (owner.has_value()) {
            row[*owner == me ? 0 : 1] = 1.0f;
        }
        for (int s = 0; s < 2; ++s) {
            const auto& v = buildable[static_cast<std::size_t>(s)];
            if (std::binary_search(v.begin(), v.end(), land_edges[e].normalized())) {
                row[2 + s] = 1.0f;
            }
        }
    }

    // Players.
    const int completed = game.completed_turns();
    std::array<int, 5> played_total{};
    for (int s = 0; s < 2; ++s) {
        const Color color = seats[static_cast<std::size_t>(s)];
        const PlayerState& p = game.player(color);
        float* row = players + s * GraphObsSpec::kPlayerFeatures;
        int total = 0;
        for (int r = 0; r < 5; ++r) {
            row[r] = p.resources[static_cast<std::size_t>(r)] / 10.0f;
            total += p.resources[static_cast<std::size_t>(r)];
        }
        row[5] = total / 20.0f;
        int held = 0;
        for (int c = 0; c < 5; ++c) {
            held += p.development_cards[static_cast<std::size_t>(c)];
            played_total[static_cast<std::size_t>(c)] += p.played_development_cards[static_cast<std::size_t>(c)];
        }
        row[6] = held / 5.0f;
        if (s == 0) {  // my own cards are mine to see
            for (int c = 0; c < 5; ++c) {
                row[7 + c] = p.development_cards[static_cast<std::size_t>(c)] / 5.0f;
            }
            for (int c = 0; c < 4; ++c) {
                row[12 + c] = (p.development_card_owned_at_start[static_cast<std::size_t>(c)] &&
                               p.development_cards[static_cast<std::size_t>(c)] > 0)
                    ? 1.0f : 0.0f;
            }
        }
        row[16] = p.last_development_card_bought_completed_turn == completed ? 1.0f : 0.0f;
        row[17] = p.played_development_cards[0] / 5.0f;
        row[18] = p.played_development_cards[1] / 2.0f;
        row[19] = p.played_development_cards[2] / 2.0f;
        row[20] = p.played_development_cards[3] / 2.0f;
        row[21] = static_cast<float>(p.victory_points) / target;
        row[22] = static_cast<float>(s == 0 ? p.actual_victory_points : p.victory_points) / target;
        row[23] = p.settlements_available / 5.0f;
        row[24] = p.cities_available / 4.0f;
        row[25] = p.roads_available / 15.0f;
        row[26] = p.longest_road_length / 15.0f;
        row[27] = p.has_road ? 1.0f : 0.0f;
        row[28] = p.has_army ? 1.0f : 0.0f;
        row[29] = game.remaining_discards(color) / 10.0f;
        row[30] = p.has_rolled ? 1.0f : 0.0f;
        row[31] = p.has_played_development_card_in_turn ? 1.0f : 0.0f;
        row[32] = color == turn_color ? 1.0f : 0.0f;
        row[33] = color == game.colors()[0] ? 1.0f : 0.0f;
        row[34] = p.last_development_card_bought_completed_turn < 0
            ? 1.0f
            : std::min(1.0f, (completed - p.last_development_card_bought_completed_turn) / 20.0f);
        std::array<float, 5> production{};
        for (int node : p.settlements) {
            for (const auto& [r, per_roll] : node_production[static_cast<std::size_t>(node)]) {
                production[static_cast<std::size_t>(r)] += per_roll;
            }
        }
        for (int node : p.cities) {
            for (const auto& [r, per_roll] : node_production[static_cast<std::size_t>(node)]) {
                production[static_cast<std::size_t>(r)] += 2.0f * per_roll;
            }
        }
        const auto ports = board.player_port_resources(color);
        const bool generic = ports.contains(std::nullopt);
        for (int r = 0; r < 5; ++r) {
            row[35 + r] = production[static_cast<std::size_t>(r)] * 3.0f;
            const int rate = ports.contains(static_cast<Resource>(r)) ? 2 : (generic ? 3 : 4);
            row[40 + r] = rate / 4.0f;
        }
    }

    // Global.
    const auto prompt = static_cast<std::size_t>(game.current_prompt());
    if (prompt < 7) {
        global[prompt] = 1.0f;
    }
    global[7] = initial ? 1.0f : 0.0f;
    global[8] = game.is_road_building() ? 1.0f : 0.0f;
    global[9] = game.num_turns() / 100.0f;
    for (int r = 0; r < 5; ++r) {
        global[10 + r] = game.resource_bank()[static_cast<std::size_t>(r)] / 19.0f;
    }
    global[15] = game.development_cards_remaining() / 25.0f;
    const PlayerState& mine = game.player(me);
    for (int c = 0; c < 5; ++c) {
        const int unseen = kDevTotals[static_cast<std::size_t>(c)] -
            mine.development_cards[static_cast<std::size_t>(c)] -
            played_total[static_cast<std::size_t>(c)];
        global[16 + c] = std::max(0, unseen) / 14.0f;
    }
    const auto my_odds = game.roll_probabilities(me);
    const auto opp_odds = game.roll_probabilities(opp);
    for (int i = 0; i < 11; ++i) {
        global[21 + i] = static_cast<float>(my_odds[static_cast<std::size_t>(i)]) * 5.0f;
        global[32 + i] = static_cast<float>(opp_odds[static_cast<std::size_t>(i)]) * 5.0f;
    }
    const BalancedDice& dice = game.dice_deck();
    const int my_index = game.colors()[0] == me ? 0 : 1;
    global[43] = dice.sevens()[static_cast<std::size_t>(my_index)] / 10.0f;
    global[44] = dice.sevens()[static_cast<std::size_t>(1 - my_index)] / 10.0f;
    if (dice.streak_player() == my_index) {
        global[45] = dice.streak_length() / 5.0f;
    } else if (dice.streak_player() >= 0) {
        global[46] = dice.streak_length() / 5.0f;
    }
    global[47] = dice.cards_left() / 36.0f;
    for (int i = 0; i < dice.recent_size(); ++i) {
        const int total = dice.recent()[static_cast<std::size_t>(i)];
        global[48 + total - 2] += 0.2f;
    }
    global[59] = target / 15.0f;
}

void encode_oracle(const Game& game, int seat, float* o) {
    const auto& them = game.players()[static_cast<std::size_t>(1 - seat)];
    std::fill(o, o + GraphObsSpec::kOracleFeatures, 0.0f);
    for (int c = 0; c < 5; ++c) {
        o[c] = them.development_cards[static_cast<std::size_t>(c)] / 5.0f;
    }
    for (int c = 0; c < 4; ++c) {
        o[5 + c] = (them.development_card_owned_at_start[static_cast<std::size_t>(c)] &&
                    them.development_cards[static_cast<std::size_t>(c)] > 0) ? 1.0f : 0.0f;
    }
    o[9] = static_cast<float>(them.actual_victory_points) /
           static_cast<float>(game.victory_points_to_win());
    o[10] = static_cast<float>(them.actual_victory_points - them.victory_points) / 5.0f;
    for (DevelopmentCard card : game.development_deck()) {
        o[11 + static_cast<int>(card)] += 1.0f / 14.0f;
    }
}

}  // namespace cppanatron
