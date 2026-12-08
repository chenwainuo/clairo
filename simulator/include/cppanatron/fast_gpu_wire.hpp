#pragma once

#include <cstddef>
#include <cstdint>

namespace cppanatron::gpu {

constexpr int kNodes = 54;
constexpr int kEdges = 72;
constexpr int kTiles = 19;
constexpr int kActions = 249;
constexpr int kFlatMax = 320;

struct alignas(8) GpuTopologyWire {
    std::uint64_t neighbors[kNodes];
    std::uint64_t tile_mask[kTiles];
    std::uint64_t node_edge_mask_lo[kNodes];
    std::uint64_t node_edge_mask_hi[kNodes];

    std::int32_t flat_size;
    std::int32_t dice_reshuffle_below;

    std::int16_t plain_to_flat[kActions];
    std::int16_t robber_to_flat[kTiles][2];
    std::int16_t trade_to_flat[5][5][5];

    std::uint8_t tile_nodes[kTiles][6];
    std::uint8_t edge_nodes[kEdges][2];
    std::uint8_t node_edges[kNodes][3];
    std::uint8_t node_edge_count[kNodes];
    std::uint8_t node_tiles[kNodes][3];
    std::uint8_t node_tile_count[kNodes];
    std::uint8_t port_nodes[2][9][2];

    std::uint8_t node_to_fast[kNodes];
    std::uint8_t node_from_fast[kNodes];
    std::uint8_t edge_to_fast[kEdges];
    std::uint8_t edge_from_fast[kEdges];
    std::uint8_t tile_to_fast[kTiles];
    std::uint8_t tile_from_fast[kTiles];
    std::uint8_t dice_streak_clears;
    std::uint8_t _pad[7];
};

struct alignas(8) GpuBoardWire {
    std::int8_t resources[kTiles];        // fast tile order: -1 desert, 0..4
    std::uint8_t numbers[kTiles];         // fast tile order: 0 desert, 2..12
    std::int8_t port_resources[9];        // -1 generic, 0..4
    std::uint8_t alternate_ports;
    std::int8_t node_port[kNodes];        // fast node order: -2 none, -1 generic, 0..4
    std::uint8_t number_tiles[13][2];     // fast tile ids
    std::uint8_t number_tile_count[13];
    std::uint8_t node_pips[kNodes];       // fast node order
    std::int8_t tile_resource_obs[kTiles]; // cppanatron row order: -1 desert, 0..4
    std::uint8_t tile_number_obs[kTiles];  // cppanatron row order: 0 desert, 2..12
    std::int8_t node_port_obs[kNodes];     // cppanatron node order: -1 none, 0 generic, 1..5
    std::uint8_t _pad[1];
};

struct alignas(8) GpuConfigWire {
    std::uint32_t max_steps;
    std::int32_t turn_cap;
    std::uint8_t victory_points;
    std::uint8_t discard_threshold;
    std::uint8_t friendly_robber_points;
    std::uint8_t balanced_dice;
    std::uint8_t _pad[4];
};

struct alignas(8) GpuPlayerWire {
    std::uint64_t settlements;
    std::uint64_t cities;
    std::uint64_t roads_lo;
    std::uint64_t roads_hi;
    std::uint8_t hand[5];
    std::uint8_t dev[5];
    std::uint8_t bought[5];
    std::uint8_t played[5];
    std::uint8_t ratio[5];
    std::uint8_t played_dev;
    std::uint8_t owned_at_start_mask;  // bits 0..3: cppanatron dev order (knight, yop, mono, rb)
    std::uint8_t _pad[5];
};

struct alignas(8) GpuStateWire {
    GpuPlayerWire p[2];
    std::uint32_t turn;
    std::uint32_t steps;
    std::int32_t num_turns;
    std::int32_t completed_turns;
    std::int16_t last_bought[2];
    std::uint16_t total_sevens[2];
    std::uint16_t streak_count;
    std::uint16_t card_turns[2];
    std::uint8_t bank[5];
    std::uint8_t deck[5];
    std::uint8_t dice_deck[11];
    std::uint8_t dice_recent[5];
    std::uint8_t dice_recent_len;
    std::int8_t streak_player;
    std::uint8_t cur;
    std::uint8_t turn_player;
    std::uint8_t phase;
    std::uint8_t setup_count;
    std::uint8_t robber;
    std::uint8_t free_roads;
    std::uint8_t last_roll;
    std::uint8_t road_len[2];
    std::int8_t last_setup_node;
    std::int8_t longest_road;
    std::int8_t largest_army;
    std::int8_t winner;
    std::uint8_t pre_roll;
    std::uint8_t discard_count;
    std::uint8_t discard_player[2];
    std::uint8_t discard_remaining[2];
    std::uint8_t card_tested[2];
    std::uint8_t card_held[2];
    std::uint8_t card_since[2];
    std::uint8_t _pad[5];
};

struct alignas(8) GpuRootWire {
    GpuBoardWire board;
    GpuConfigWire config;
    GpuStateWire state;
};

static_assert(sizeof(GpuTopologyWire) == 3304, "GpuTopologyWire must be 3304 bytes");
static_assert(sizeof(GpuBoardWire) == 288, "GpuBoardWire must be 288 bytes");
static_assert(sizeof(GpuPlayerWire) == 64, "GpuPlayerWire must be 64 bytes");
static_assert(sizeof(GpuConfigWire) == 16, "GpuConfigWire must be 16 bytes");
static_assert(sizeof(GpuStateWire) == 216, "GpuStateWire must be 216 bytes");
static_assert(sizeof(GpuRootWire) == 520, "GpuRootWire must be 520 bytes");

}  // namespace cppanatron::gpu
