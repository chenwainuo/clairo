#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "cppanatron/game.hpp"

namespace cppanatron {

/**
 * A seat-relative graph observation of a two-player game: what `me` can see,
 * as hex, intersection, edge, player and global feature rows, for a graph
 * network. Everything public is included, including the opponent's exact
 * hand (in 1v1 every resource movement is seen by both seats); the
 * opponent's development cards appear only as a count and the unseen pool.
 *
 * Row orders are fixed for a map: hexes by coordinate (land only), edges as
 * `CatanMap::land_edges()`, intersections by node id, players [me, opponent].
 */
struct GraphObsSpec {
    static constexpr int kTileFeatures = 10;
    static constexpr int kNodeFeatures = 17;
    static constexpr int kEdgeFeatures = 4;
    static constexpr int kPlayerFeatures = 45;
    static constexpr int kGlobalFeatures = 60;
    static constexpr int kPlayers = 2;
    /** Training-only hidden information for a privileged critic (see SelfPlay::observe). */
    static constexpr int kOracleFeatures = 16;
};

/**
 * The second observation format (fast engine only): every row starts with the first format's
 * values and adds hand-computed facts (see FastGame::encode). The hex number as a single value
 * (hex column 6) is always 0 here; ten switches replace it.
 *
 *   hex    +16: number switches (2,3,4,5,6,8,9,10,11,12); income each player loses per roll with
 *               the robber here; whether each player may put the robber here; each player's
 *               buildings on it
 *   vertex  +9: roads each player needs to reach it (nearness, and a reachable switch; 0 for
 *               spots closed by the distance rule); on each player's longest road; a rival
 *               building here would shorten that road; income at the dice deck's remaining odds
 *   edge    +2: each player's longest road if they built here
 *   player +43: can afford each purchase now / after bank trades; cards short of each; bank
 *               trades the hand can fund; income per resource on the next roll; income with the
 *               robber ignored; would discard on a 7 and cards lost; gaps to win and to each
 *               award; buildings on each dice number; development cards by type (the viewer's
 *               exactly, the opponent's as expected from the unseen pool)
 *   global  +6: chance the next development card is each type; free roads left
 */
struct GraphObsSpec2 {
    static constexpr int kTileFeatures = GraphObsSpec::kTileFeatures + 16;
    static constexpr int kNodeFeatures = GraphObsSpec::kNodeFeatures + 9;
    static constexpr int kEdgeFeatures = GraphObsSpec::kEdgeFeatures + 2;
    static constexpr int kPlayerFeatures = GraphObsSpec::kPlayerFeatures + 43;
    static constexpr int kGlobalFeatures = GraphObsSpec::kGlobalFeatures + 6;
};

/**
 * The third observation format (fast engine only): the second format with longer vertex, player and
 * global rows (see FastGame::encode). The additions are counts and measures of the position; none
 * ranks a spot or weighs one resource against another.
 *
 *   vertex  +2: how soon each player can pay for the roads to this open spot and a settlement on it
 *               ((11 - turns) / 11; 0 for a closed or unreachable spot)
 *   player +27: turns until the hand and the income pay for a road, a settlement, a city and a
 *               development card, the surplus traded at the bank and two rolls a turn (/ 11; 1 = not
 *               within ten turns); cards it expects to lose to a seven on the next roll; victory
 *               points it can add now (/ 4, capped: up to two cities and one settlement with bank
 *               trades, Longest Road with one more road, and the best development card it may play;
 *               the opponent's hidden cards at the chance that it holds them, plus the victory point
 *               cards it is expected to hold); open spots it reaches with fewer roads than the rival
 *               (count, their production summed, the best), spots both reach equally soon (count,
 *               the best), spots three and four roads away (count and best of each); income of its
 *               two best hexes, the share of its income on hexes the rival also uses, and its best
 *               hex the rival does not use; how near the closest open spot on each port is (generic,
 *               then the five resources; the ports it holds are in its trade ratios); how many
 *               resources it produces (/ 5); the most cards of one resource in the rival's hand, times
 *               the chance that it holds a Monopoly it may play
 *   global  +9: production of each resource over the whole board; the four best open spots
 */
struct GraphObsSpec3 {
    static constexpr int kTileFeatures = GraphObsSpec2::kTileFeatures;
    static constexpr int kNodeFeatures = GraphObsSpec2::kNodeFeatures + 2;
    static constexpr int kEdgeFeatures = GraphObsSpec2::kEdgeFeatures;
    static constexpr int kPlayerFeatures = GraphObsSpec2::kPlayerFeatures + 27;
    static constexpr int kGlobalFeatures = GraphObsSpec2::kGlobalFeatures + 9;
};

/**
 * The fourth observation format (fast engine only): the third format extended with short-horizon
 * Balanced Dice measures (leaving formats 1..3 bit-identical for frozen checkpoints):
 *
 *   hex     +2: income each player loses per roll with the robber here at the live dice deck's
 *               remaining odds (reshuffled below DICE_RESHUFFLE_BELOW)
 *   vertex  +2: how soon each player can pay for the roads to this open spot and a settlement on it
 *               using exact next-roll odds, live deck odds up to the next reshuffle, and plain odds
 *               after reshuffle ((11 - turns) / 11; 0 for closed or unreachable)
 *   player +16: [0..3] turns until the hand and short-horizon Balanced Dice income pay for a road,
 *               settlement, city and development card (/ 11); [4..7] robber exposure (top hex,
 *               second hex, rival-shared share, best solo hex) at live deck odds; [8] expected cards
 *               lost to a seven across all rolls before this player can next spend (/ 5, post-discard,
 *               capturing 2-roll danger when ending a turn at 8-9 cards); [9] chance of being sevened
 *               out before this player can next spend; [10..14] development cards by type conditioned
 *               on the ongoing game (< target VP cap on opponent's hidden VPs); [15] rival's largest
 *               single-resource stack times exact < target VP-conditioned playable Monopoly chance
 */
struct GraphObsSpec4 {
    static constexpr int kTileFeatures = GraphObsSpec3::kTileFeatures + 2;
    static constexpr int kNodeFeatures = GraphObsSpec3::kNodeFeatures + 2;
    static constexpr int kEdgeFeatures = GraphObsSpec3::kEdgeFeatures;
    static constexpr int kPlayerFeatures = GraphObsSpec3::kPlayerFeatures + 16;
    static constexpr int kGlobalFeatures = GraphObsSpec3::kGlobalFeatures;
};

/** Row widths of an observation format (1, 2, 3 or 4). */
struct ObsShape {
    int tile, node, edge, player, global;
};
[[nodiscard]] constexpr ObsShape obs_shape(int version) {
    return version == 4
        ? ObsShape{GraphObsSpec4::kTileFeatures, GraphObsSpec4::kNodeFeatures, GraphObsSpec4::kEdgeFeatures,
                   GraphObsSpec4::kPlayerFeatures, GraphObsSpec4::kGlobalFeatures}
        : version == 3
        ? ObsShape{GraphObsSpec3::kTileFeatures, GraphObsSpec3::kNodeFeatures, GraphObsSpec3::kEdgeFeatures,
                   GraphObsSpec3::kPlayerFeatures, GraphObsSpec3::kGlobalFeatures}
        : version == 2
        ? ObsShape{GraphObsSpec2::kTileFeatures, GraphObsSpec2::kNodeFeatures, GraphObsSpec2::kEdgeFeatures,
                   GraphObsSpec2::kPlayerFeatures, GraphObsSpec2::kGlobalFeatures}
        : ObsShape{GraphObsSpec::kTileFeatures, GraphObsSpec::kNodeFeatures, GraphObsSpec::kEdgeFeatures,
                   GraphObsSpec::kPlayerFeatures, GraphObsSpec::kGlobalFeatures};
}

/** The static topology of a map, in the observation's row orders. */
struct GraphTopology {
    std::vector<Coordinate> tiles;            // land hexes, by coordinate
    std::vector<std::array<int, 6>> tile_nodes;
    std::vector<Edge> edges;                  // land edges
    int num_nodes{};
};

[[nodiscard]] GraphTopology graph_topology(const CatanMap& map);

/**
 * Write `me`'s observation of `game` (two players) into the given rows:
 * tiles [T x kTileFeatures], nodes [N x kNodeFeatures], edges
 * [E x kEdgeFeatures], players [2 x kPlayerFeatures], global [kGlobalFeatures].
 */
void encode_graph(
    const Game& game,
    Color me,
    float* tiles,
    float* nodes,
    float* edges,
    float* players,
    float* global);

/**
 * Training-only hidden information about seat `seat`'s opponent, for a
 * privileged critic (GraphObsSpec::kOracleFeatures values): its development
 * cards by kind and which it could play, its true VP over the target, its
 * hidden VP cards, and the deck by kind.
 */
void encode_oracle(const Game& game, int seat, float* out);

}  // namespace cppanatron
