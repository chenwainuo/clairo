"""The 249-move list: every distinct move once.

The engine's flat table has 313 slots because some moves appear more than once:

- a bank trade once per rate (4:1, 3:1, 2:1), 60 slots for 20 distinct (give, receive) trades;
- a robber move with and without a steal, 38 slots for 19 hexes;
- Year of Plenty for a single card, 5 slots that are never legal under official rules.

The network scores each distinct move once (249 = 313 - 40 - 19 - 5). This module holds the fixed
map between the two, so the engine, the collector and the search keep their 313-slot interface:
every slot of a move carries that move's score, and when more than one slot of a move is legal
only the best one is offered (the lowest trade rate; the steal).

Order of the 249 moves:

    [ vertices 54 x (city, settlement) | edges 72 | hexes 19 | plain 5 | hand moves 45 ]
    plain      = roll, end turn, buy development card, play knight, play Road Building
    hand moves = 20 bank trades, 15 Year of Plenty pairs, 5 Monopoly, 5 discards
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import cppanatron as cpp

from .spaces import NUM_EDGES, NUM_NODES, NUM_TILES, Spaces

AT = cpp.ActionType
PLAIN = (AT.ROLL, AT.END_TURN, AT.BUY_DEVELOPMENT_CARD, AT.PLAY_KNIGHT_CARD, AT.PLAY_ROAD_BUILDING)
TRADE, PLENTY, MONOPOLY, DISCARD = 0, 1, 2, 3   # kinds of hand move
NUM_MOVES = 249
NUM_PLAIN = len(PLAIN)
NUM_HAND = 45
NODE_AT, EDGE_AT, TILE_AT = 0, 2 * NUM_NODES, 2 * NUM_NODES + NUM_EDGES
PLAIN_AT = TILE_AT + NUM_TILES
HAND_AT = PLAIN_AT + NUM_PLAIN


@dataclass(frozen=True)
class Moves:
    slot_move: np.ndarray   # [313] move of each engine slot, -1 for single-card Year of Plenty
    slot_rank: np.ndarray   # [313] preference among the slots of one move (0 = offered first)
    slot_peers: np.ndarray  # [313, 2] the slots of the same move that are preferred to this one, padded with 313
    move_slots: list        # [249] the engine slots of each move, best first
    # hand moves, in order (index into the 45): what each does to the mover's hand
    hand_kind: np.ndarray   # [45]
    hand_add: np.ndarray    # [45, 5] cards gained (+) or lost (-) whatever the position
    hand_give: np.ndarray   # [45, 5] one-hot: the resource a bank trade pays, times the mover's rate
    hand_take: np.ndarray   # [45, 5] one-hot: the resource a Monopoly takes, times the opponent's count


def build_moves(spaces: Spaces) -> Moves:
    actions = spaces.space.actions
    n = len(actions)
    slot_move = np.full(n, -1, np.int64)
    slot_rank = np.zeros(n, np.int64)
    topo_edges = [tuple(e) for e in spaces.edge_nodes.tolist()]
    edge_pos = {e: i for i, e in enumerate(topo_edges)}
    # hexes in the order the network's hex scores use (as spaces.perm does)
    tile_order: dict = {}
    for j, a in enumerate(actions):
        if a.action_type == AT.MOVE_ROBBER:
            tile_order.setdefault(tuple(a.value[0]), (int(spaces.perm[j]) - TILE_AT) // 2)
    hand_index: dict = {}
    kinds, add, give, take = [], [], [], []

    def hand_move(key, kind, add_row, give_r=None, take_r=None):
        if key not in hand_index:
            hand_index[key] = len(kinds)
            kinds.append(kind)
            add.append(add_row)
            g, t = np.zeros(5), np.zeros(5)
            if give_r is not None:
                g[give_r] = 1.0
            if take_r is not None:
                t[take_r] = 1.0
            give.append(g)
            take.append(t)
        return HAND_AT + hand_index[key]

    def unit(*resources):
        row = np.zeros(5)
        for r in resources:
            row[r.value] += 1.0
        return row

    # Fix the order of the hand moves first (trades, pairs, monopolies, discards), then fill slots.
    for wanted in (AT.MARITIME_TRADE, AT.PLAY_YEAR_OF_PLENTY, AT.PLAY_MONOPOLY, AT.DISCARD_RESOURCE):
        for j, a in enumerate(actions):
            if a.action_type != wanted:
                continue
            v = a.value
            if wanted == AT.MARITIME_TRADE:
                rate = sum(x is not None for x in v[:4])
                slot_move[j] = hand_move(("t", v[0], v[4]), TRADE, unit(v[4]), give_r=v[0].value)
                slot_rank[j] = rate - 2          # 2:1 first, then 3:1, then 4:1
            elif wanted == AT.PLAY_YEAR_OF_PLENTY:
                if len(v) == 2:
                    slot_move[j] = hand_move(("y", v), PLENTY, unit(*v))
            elif wanted == AT.PLAY_MONOPOLY:
                slot_move[j] = hand_move(("m", v), MONOPOLY, np.zeros(5), take_r=v.value)
            else:
                slot_move[j] = hand_move(("d", v), DISCARD, -unit(v))
    for j, a in enumerate(actions):
        kind = a.action_type
        if kind == AT.BUILD_CITY:
            slot_move[j] = NODE_AT + 2 * a.value
        elif kind == AT.BUILD_SETTLEMENT:
            slot_move[j] = NODE_AT + 2 * a.value + 1
        elif kind == AT.BUILD_ROAD:
            slot_move[j] = EDGE_AT + edge_pos[tuple(sorted(a.value))]
        elif kind == AT.MOVE_ROBBER:
            coordinate, victim = a.value
            slot_move[j] = TILE_AT + tile_order[tuple(coordinate)]
            slot_rank[j] = 0 if victim is not None else 1   # the steal first
        elif kind in PLAIN:
            slot_move[j] = PLAIN_AT + PLAIN.index(kind)
    assert len(kinds) == NUM_HAND
    move_slots = [[] for _ in range(NUM_MOVES)]
    for j in range(n):
        if slot_move[j] >= 0:
            move_slots[slot_move[j]].append(j)
    assert all(move_slots), "every move has a slot"
    slot_peers = np.full((n, 2), n, np.int64)
    for slots in move_slots:
        slots.sort(key=lambda j: slot_rank[j])
        for k, j in enumerate(slots):
            slot_peers[j, :k] = slots[:k]
    return Moves(slot_move=slot_move, slot_rank=slot_rank, slot_peers=slot_peers, move_slots=move_slots,
                 hand_kind=np.array(kinds, np.int64), hand_add=np.array(add, np.float32),
                 hand_give=np.array(give, np.float32), hand_take=np.array(take, np.float32))
