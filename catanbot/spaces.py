"""The action table and the graph rows, tied together.

cppanatron's flat action table (313 actions for two players) lists actions by
name, not by board position. The network scores actions on the tokens they
belong to (settlements and cities on intersections, roads on edges, robber
moves on hexes, everything else from the global token); this module builds the
permutation from those per-token scores to table order, once.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import cppanatron as cpp

AT = cpp.ActionType
COLONIST_1V1 = dict(
    map_type=cpp.MapType.BASE,
    vps_to_win=15,
    discard_limit=9,
    friendly_robber=True,
    balanced_dice=True,
    official_rules=True,
    number_placement=cpp.NumberPlacement.SPIRAL_RANDOM_CORNER,
)

NUM_NODES = 54
NUM_EDGES = 72
NUM_TILES = 19


@dataclass(frozen=True)
class Spaces:
    space: cpp.FlatActionSpace
    size: int
    num_global: int
    # perm[j] = position of table slot j in the concatenation
    #   [node logits (54 x 2: city, settlement) | edge (72) | tile (19 x 2: steal, no steal) | global]
    perm: np.ndarray
    tile_nodes: np.ndarray   # [19, 6]
    edge_nodes: np.ndarray   # [72, 2]


def build_spaces() -> Spaces:
    probe = cpp.Game(2, seed=0, **COLONIST_1V1)
    topo = cpp.graph_topology(probe)
    space = cpp.FlatActionSpace(2, cpp.MapType.BASE)
    tiles = [tuple(t) for t in topo["tiles"]]
    edges = [tuple(sorted(e)) for e in topo["edges"]]
    assert len(tiles) == NUM_TILES and len(edges) == NUM_EDGES and topo["num_nodes"] == NUM_NODES
    tile_pos = {t: i for i, t in enumerate(tiles)}
    edge_pos = {e: i for i, e in enumerate(edges)}

    node_off, edge_off, tile_off = 0, 2 * NUM_NODES, 2 * NUM_NODES + NUM_EDGES
    global_off = tile_off + 2 * NUM_TILES
    perm = np.empty(len(space), dtype=np.int64)
    num_global = 0
    for j, action in enumerate(space.actions):
        kind = action.action_type
        if kind == AT.BUILD_CITY:
            perm[j] = node_off + 2 * action.value + 0
        elif kind == AT.BUILD_SETTLEMENT:
            perm[j] = node_off + 2 * action.value + 1
        elif kind == AT.BUILD_ROAD:
            perm[j] = edge_off + edge_pos[tuple(sorted(action.value))]
        elif kind == AT.MOVE_ROBBER:
            coordinate, victim = action.value
            perm[j] = tile_off + 2 * tile_pos[tuple(coordinate)] + (0 if victim is not None else 1)
        else:
            perm[j] = global_off + num_global
            num_global += 1
    assert sorted(perm.tolist()) == list(range(len(space))), "every slot maps to one score"
    return Spaces(
        space=space,
        size=len(space),
        num_global=num_global,
        perm=perm,
        tile_nodes=np.array(topo["tile_nodes"], dtype=np.int64),
        edge_nodes=np.array(edges, dtype=np.int64),
    )


def obs_widths(version: int = 1) -> tuple[int, int, int, int, int]:
    """Feature widths (hex, vertex, edge, player, global) of an observation format: 1 is the
    original; 2 adds the hand-computed inputs (fast engine only; the first format's values come first);
    3 is 2 with longer vertex, player and global rows: counts and measures of the position (turns until each
    purchase is affordable, cards at risk to a seven, victory points the hand can add now, who reaches which open
    spots, robber exposure, ports, the board's supply of each resource); none ranks a spot or weighs a resource."""
    if version == 4:
        return (cpp.GRAPH4_TILE_FEATURES, cpp.GRAPH4_NODE_FEATURES, cpp.GRAPH2_EDGE_FEATURES,
                cpp.GRAPH4_PLAYER_FEATURES, cpp.GRAPH3_GLOBAL_FEATURES)
    if version == 3:
        return (cpp.GRAPH2_TILE_FEATURES, cpp.GRAPH3_NODE_FEATURES, cpp.GRAPH2_EDGE_FEATURES,
                cpp.GRAPH3_PLAYER_FEATURES, cpp.GRAPH3_GLOBAL_FEATURES)
    if version == 2:
        return (cpp.GRAPH2_TILE_FEATURES, cpp.GRAPH2_NODE_FEATURES, cpp.GRAPH2_EDGE_FEATURES,
                cpp.GRAPH2_PLAYER_FEATURES, cpp.GRAPH2_GLOBAL_FEATURES)
    return (cpp.GRAPH_TILE_FEATURES, cpp.GRAPH_NODE_FEATURES, cpp.GRAPH_EDGE_FEATURES,
            cpp.GRAPH_PLAYER_FEATURES, cpp.GRAPH_GLOBAL_FEATURES)


def obs_version(model) -> int:
    """The observation format a network reads."""
    return getattr(model, "obs_version", 1)


class ObsBuffers:
    """Reusable numpy buffers for one observation format."""

    def __init__(self, batch: int, actions: int, version: int = 1) -> None:
        tile, node, edge, player, glob = obs_widths(version)
        self.version = version
        self.tiles = np.zeros((batch, NUM_TILES, tile), np.float32)
        self.nodes = np.zeros((batch, NUM_NODES, node), np.float32)
        self.edges = np.zeros((batch, NUM_EDGES, edge), np.float32)
        self.players = np.zeros((batch, 2, player), np.float32)
        self.glob = np.zeros((batch, glob), np.float32)
        self.mask = np.zeros((batch, actions), np.uint8)
        self.oracle = np.zeros((batch, cpp.GRAPH_ORACLE_FEATURES), np.float32)

    def encode(self, games, seats, space: cpp.FlatActionSpace) -> int:
        n = len(games)
        if self.version >= 2:   # the later formats are written by the fast engine: copy each position across
            fast = [cpp.FastGame(g, 0) for g in games]
            cpp.encode_fast_batch(fast, list(seats), self.tiles, self.nodes, self.edges, self.players,
                                  self.glob, self.mask, None, 1, self.version)
            return n
        cpp.encode_graph_batch(list(games), list(seats), space, self.tiles, self.nodes,
                               self.edges, self.players, self.glob, self.mask)
        return n

    def slice(self, n: int) -> dict:
        return dict(tiles=self.tiles[:n], nodes=self.nodes[:n], edges=self.edges[:n],
                    players=self.players[:n], glob=self.glob[:n], mask=self.mask[:n],
                    oracle=self.oracle[:n])
