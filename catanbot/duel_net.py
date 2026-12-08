"""The duel network: HexN's small graph design (width 64, 3 rounds), one network for both the move
scores and the win estimate, with reach links, planning inputs and an opening branch added.

Tokens: 54 vertices, 19 hexes, two seat tokens (me, the opponent) and a board token. Unlike
net.py's FinalNet there are no edge tokens: an edge's inputs are embedded once and reach the
vertices as link features every round, and an edge's scores read that embedding with its two
ends' final states. Each round:

- a vertex hears itself, its neighbour vertices, its hexes, its edge links, the seat that owns a
  piece on it, the seats that can reach it (weighted by how few roads they need), and a context
  from the board and both seats;
- a hex hears its corners; a seat hears the other seat, the board, the average of the vertices it
  owns and of the vertices it can reach; the board hears the averages of the vertices and the hexes
  and both seats.

Planning inputs, computed here from the observation (`derived`), after Pig's features:

- per seat: rolls until it can afford each purchase (income and bank trades counted), what a
  Monopoly would take, which purchases a Year of Plenty completes, how many open spots two free
  roads reach;
- per vertex: which seat reaches it first, and by how much.

Heads are FinalNet's: a city and a settlement score on every vertex, a road score on every edge, a
robber score on every hex, the five plain moves, and the 45 hand moves scored by the hand they
leave and what it can buy; the win probability; FinalNet's extra predictions (the search's guess
of the opponent's hidden cards reads them).

The opening branch: while settlements and roads are being placed (the observation's setup switch),
the settlement scores, the road scores and the win estimate come from a separate branch: two more
rounds over the vertices alone (each spot sees two steps further), then its own heads. It runs
only on the setup positions of a batch.

It takes FinalNet's inputs and returns its outputs, so the searches and recorders use it
unchanged, as actor and critic at once (`oracle` is ignored).

Speed: tokens are kept token-first ([tokens, batch, width]); each kind of token gets one linear map
per round whose output is split into its own update and its messages; messages from the few seat
tokens are mapped before they are spread; the end-of-game ownership outputs are skipped outside
training.
"""
from __future__ import annotations

import torch
from torch import nn

from .moves import NUM_HAND, NUM_MOVES, NUM_PLAIN, build_moves
from .net import AUX_SUMMARY, COSTS, HAND_FEATURES, FinalNet, _adjacency
from .spaces import NUM_EDGES, NUM_NODES, Spaces, obs_widths

NODE_REACH = 17          # nodes[..., 17:19]: (6 - roads needed) / 6 for me, the opponent (0: out of reach)
P_HAND, P_INCOME, P_RATE, P_SHORT = 0, 35, 40, 53   # players: cards / 10, income per roll x 3, bank rate / 4, cards short / 3
G_SETUP = 7              # glob[:, 7]: settlements and roads are being placed
ROLLS = 12               # horizon of "rolls until affordable"
SEAT_DERIVED, NODE_DERIVED = 10, 3


class Head(nn.Module):
    """Linear -> ReLU -> Linear over the sum of one linear map per input (no concatenation)."""

    def __init__(self, sizes: list[int], hidden: int, out: int) -> None:
        super().__init__()
        self.parts = nn.ModuleList(nn.Linear(s, hidden, bias=(k == 0)) for k, s in enumerate(sizes))
        self.last = nn.Linear(hidden, out)

    def forward(self, *xs):
        y = self.parts[0](xs[0])
        for layer, x in zip(self.parts[1:], xs[1:]):
            y = y + layer(x)
        return self.last(torch.relu(y))


def mm(a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """A fixed [rows, tokens] matrix times token-first x [tokens, B, h] -> [rows, B, h], as one product."""
    k, b, h = x.shape
    return (a @ x.reshape(k, b * h)).reshape(a.shape[0], b, h)


class DuelRound(nn.Module):
    def __init__(self, h: int) -> None:
        super().__init__()
        self.h = h
        self.norm_n, self.norm_t, self.norm_s, self.norm_g = nn.LayerNorm(h), nn.LayerNorm(h), nn.LayerNorm(h), nn.LayerNorm(h)
        self.n_map = nn.Linear(h, 2 * h)               # a vertex's own update | its message to neighbour vertices
        self.t_map = nn.Linear(h, 2 * h)               # a hex's own update | its message to its corners
        self.t_in = nn.Linear(h, h, bias=False)        # a hex hears the average of its corners
        self.s_map = nn.Linear(h, 4 * h)               # a seat's own update | to the other seat | to owned | to reachable vertices
        self.s_in = nn.Linear(4 * h, h, bias=False)    # a seat hears its owned and its reachable vertices (both seats' rows)
        self.g_map = nn.Linear(h, 4 * h)               # the board's own update | to vertices | to hexes | to seats
        self.g_in = nn.Linear(4 * h, h, bias=False)    # the board hears the vertex and hex averages and both seats

    def forward(self, n, t, link, s, g, adj, spread, gather):
        h = self.h
        nn_, tt, ss, gg = self.norm_n(n), self.norm_t(t), self.norm_s(s), self.norm_g(g)
        n_self, n_msg = self.n_map(nn_).split(h, -1)
        t_self, t_msg = self.t_map(tt).split(h, -1)
        s_self, s_other, s_own, s_reach = self.s_map(ss).split(h, -1)        # each [2, B, h]
        g_self, g_n, g_t, g_s = self.g_map(gg).split(h, -1)                  # each [B, h]
        # what the seats and the board send each vertex: [B, 54, 5] x [B, 5, h]
        sent = torch.stack((s_own[0], s_own[1], s_reach[0], s_reach[1], g_n), 1)
        n_new = n_self + mm(adj["node_from_node"], n_msg) + mm(adj["node_from_tile"], t_msg) + link \
            + torch.bmm(spread, sent).transpose(0, 1)
        t_new = t_self + self.t_in(mm(adj["tile_from_node"], nn_)) + g_t
        heard = torch.bmm(gather, nn_.transpose(0, 1))                       # [B, 4, h]: own me, own opp, reach me, reach opp
        mine = torch.cat((heard[:, 0], heard[:, 2], heard[:, 1], heard[:, 3]), -1)      # each seat: its own first
        theirs = torch.cat((heard[:, 1], heard[:, 3], heard[:, 0], heard[:, 2]), -1)
        s_new = s_self + s_other.flip(0) + self.s_in(torch.stack((mine, theirs))) + g_s
        g_new = g_self + self.g_in(torch.cat((nn_.mean(0), tt.mean(0), ss[0], ss[1]), -1))
        return n + torch.relu(n_new), t + torch.relu(t_new), s + torch.relu(s_new), g + torch.relu(g_new)


class EdgeRound(DuelRound):
    """DuelRound with road tokens: an edge keeps a state, hears its two ends and the board, and tells its ends."""

    def __init__(self, h: int) -> None:
        super().__init__(h)
        self.norm_e = nn.LayerNorm(h)
        self.e_map = nn.Linear(h, 2 * h)               # an edge's own update | its message to its two ends
        self.e_in = nn.Linear(h, h, bias=False)        # an edge hears its two ends (summed)
        self.g_e = nn.Linear(h, h, bias=False)         # ... and the board

    def forward(self, n, t, e, s, g, adj, spread, gather, edge_ends):
        h = self.h
        e_self, e_msg = self.e_map(self.norm_e(e)).split(h, -1)
        e_new = e_self + self.e_in(mm(edge_ends, self.norm_n(n))) + self.g_e(self.norm_g(g))
        n, t, s, g = super().forward(n, t, mm(adj["node_from_edge"], e_msg), s, g, adj, spread, gather)
        return n, t, e + torch.relu(e_new), s, g


class Opening(nn.Module):
    """The placement branch: two more rounds over the vertices, then settlement, road and win outputs."""

    def __init__(self, h: int, head: int) -> None:
        super().__init__()
        self.h = h
        self.a = nn.Linear(h, 2 * h)
        self.a_t = nn.Linear(h, h, bias=False)
        self.a_c = nn.Linear(3 * h, h, bias=False)
        self.b = nn.Linear(h, 2 * h)
        self.norm = nn.LayerNorm(h)
        self.settle = Head([h], h, 1)
        self.road = Head([h, h], h, 1)             # edge embedding, its two ends (summed)
        self.win = Head([5 * h], head, 1)          # board, seats, mean and max of the spots
        with torch.no_grad():
            self.settle.last.weight.mul_(0.01)
            self.road.last.weight.mul_(0.01)

    def forward(self, n, t, e, s, g, adj, edge_ends):
        h = self.h
        x, m = self.a(n).split(h, -1)
        n1 = n + torch.relu(x + mm(adj["node_from_node"], m) + self.a_t(mm(adj["node_from_tile"], t))
                            + self.a_c(torch.cat((g, s[0], s[1]), -1)))
        x, m = self.b(n1).split(h, -1)
        n2 = self.norm(n1 + torch.relu(x + mm(adj["node_from_node"], m)))
        settle = self.settle(n2).squeeze(-1).transpose(0, 1)                         # [b, 54]
        road = self.road(e, mm(edge_ends, n2)).squeeze(-1).transpose(0, 1)           # [b, 72]
        win = self.win(torch.cat((g, s[0], s[1], n2.mean(0), n2.max(0).values), -1)).squeeze(-1)
        return settle, road, win


class DuelNet(FinalNet):
    # bf16 on a GPU is safe here. (FinalNet's batched adjacency products in bf16 hit a cuBLAS internal error on
    # the RTX PRO 6000 at some batch sizes; it stays in fp32.)
    bf16_ok = True
    def __init__(self, spaces: Spaces, hidden: int = 64, layers: int = 3, head: int = 96, obs: int = 2,
                 edge_tokens: int = 0, spots: int = 0, value_head: int = 0, value_depth: int = 0,
                 policy_head: int = 0) -> None:
        """The last five are for choosing moves by the win estimate (afterstate.py), all off by default:
        `edge_tokens`: roads keep a state through the rounds (else an edge is embedded once);
        `spots`: every vertex, hex and edge adds its own term to the win estimate (else it reads only
        averages and maxima over them, in which one road or settlement hardly shows);
        `value_head`, `value_depth`: the win estimate's width (0: `head`) and its extra hidden layers;
        `policy_head`: the width behind the plain and the hand moves' scores (0: `head`)."""
        nn.Module.__init__(self)
        h = hidden
        self.config = dict(hidden=hidden, layers=layers, head=head, obs=obs, edge_tokens=edge_tokens, spots=spots,
                           value_head=value_head, value_depth=value_depth, policy_head=policy_head)
        self.edge_tokens, self.spots = bool(edge_tokens), bool(spots)
        vh, ph = value_head or head, policy_head or head
        self.h, self.layers = h, layers
        self.oracle_dim = 0
        self.obs_version = obs
        tile, node, edge, player, glob = obs_widths(obs)
        self.num_actions = spaces.size
        moves = build_moves(spaces)
        slot = torch.as_tensor(moves.slot_move)
        self.register_buffer("slot_move", torch.where(slot < 0, torch.full_like(slot, NUM_MOVES), slot))
        self.register_buffer("slot_peers", torch.as_tensor(moves.slot_peers))
        self.register_buffer("hand_add", torch.as_tensor(moves.hand_add))
        self.register_buffer("hand_give", torch.as_tensor(moves.hand_give))
        self.register_buffer("hand_take", torch.as_tensor(moves.hand_take))
        self.register_buffer("hand_kind", torch.eye(4)[torch.as_tensor(moves.hand_kind)])
        self.register_buffer("costs", torch.tensor(COSTS, dtype=torch.float32))
        self.register_buffer("rolls", torch.arange(ROLLS, dtype=torch.float32))
        for name, m in _adjacency(spaces).items():
            self.register_buffer(name, m)
        self.n_in = nn.Linear(node + NODE_DERIVED, h)
        self.t_in = nn.Linear(tile, h)
        self.e_in = nn.Linear(edge, h)
        if not self.edge_tokens:
            self.link = nn.Linear(h, layers * h)           # the edge links each round's vertices hear
        self.s_in = nn.Sequential(nn.Linear(player + SEAT_DERIVED, head), nn.ReLU(), nn.Linear(head, h))
        self.s_role = nn.Parameter(torch.zeros(2, 1, h))
        self.g_in = nn.Sequential(nn.Linear(glob, head), nn.ReLU(), nn.Linear(head, h))
        self.rounds = nn.ModuleList((EdgeRound if self.edge_tokens else DuelRound)(h) for _ in range(layers))
        if self.edge_tokens:
            self.out_e = nn.LayerNorm(h)
        self.out_n, self.out_t, self.out_s, self.out_g = nn.LayerNorm(h), nn.LayerNorm(h), nn.LayerNorm(h), nn.LayerNorm(h)
        self.ctx_out = nn.Linear(3 * h, h)
        self.policy_sum = nn.Linear(7 * h, ph)     # board, seats, mean and max of vertices and of hexes
        self.value_sum = nn.Linear(7 * h, vh)
        self.value_more = nn.ModuleList(nn.Linear(vh, vh) for _ in range(value_depth))
        self.node_head = Head([h, h], h, 2)        # city, settlement
        self.edge_head = Head([h, h, h], h, 1)     # edge embedding, its two ends (summed), context
        self.tile_head = Head([h, h], h, 1)        # robber here
        self.plain_head = Head([ph], ph, NUM_PLAIN)
        self.hand_head = Head([ph, HAND_FEATURES], ph, 1)
        self.win_head = Head([vh], vh, 1)
        self.aux_head = Head([vh], head, AUX_SUMMARY)
        if self.spots:                             # each token's own term in the win estimate (token state, context)
            self.spot_n, self.spot_t, self.spot_e = Head([h, h], h, 1), Head([h, h], h, 1), Head([h, h], h, 1)
        self.own_node_head = nn.Linear(h, 3)
        self.own_edge_head = Head([h, h], h, 3)
        self.opening = Opening(h, head)
        with torch.no_grad():
            for m in (self.plain_head, self.hand_head, self.node_head, self.edge_head, self.tile_head):
                m.last.weight.mul_(0.01)
            if self.spots:
                for m in (self.spot_n, self.spot_t, self.spot_e):      # 145 terms are summed: start them near zero
                    m.last.weight.mul_(0.01)
                    m.last.bias.zero_()

    @torch.no_grad()
    def derived(self, nodes: torch.Tensor, players: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The planning inputs: per seat [B, 2, 10] and per vertex [B, 54, 3]."""
        players, nodes = players.float(), nodes.float()
        hand = players[..., P_HAND:P_HAND + 5] * 10.0
        income = players[..., P_INCOME:P_INCOME + 5] / 3.0
        rate = (players[..., P_RATE:P_RATE + 5] * 4.0).clamp_min(2.0)
        # rolls until each purchase is affordable: the cards short must be covered by bank trades of the spare ones
        held = hand.unsqueeze(2) + self.rolls.view(1, 1, -1, 1) * income.unsqueeze(2)       # [B, 2, rolls, 5]
        spare = held.unsqueeze(3) - self.costs                                               # [B, 2, rolls, 4, 5]
        short = (-spare).clamp_min(0.0).sum(-1)
        trades = torch.floor(spare.clamp_min(0.0) / rate[:, :, None, None, :] + 1e-4).sum(-1)
        wait = (short > trades + 1e-4).float().mean(2)                                       # [B, 2, 4]
        monopoly = players.flip(1)[..., P_HAND:P_HAND + 5].amax(-1, keepdim=True)            # the other seat's largest holding
        missing = players[..., P_SHORT:P_SHORT + 4] * 3.0
        plenty = ((missing > 0.5) & (missing < 2.5)).float()                                 # a Year of Plenty completes it
        near = nodes[..., NODE_REACH:NODE_REACH + 2]                                         # [B, 54, 2]
        two_roads = (near >= 4.0 / 6.0 - 1e-4).float().sum(1).unsqueeze(-1) / 20.0           # [B, 2, 1]
        seat = torch.cat((wait, monopoly, plenty, two_roads), -1)
        me, opp = near[..., 0], near[..., 1]
        node = torch.stack(((me > opp).float(), (opp > me).float(), me - opp), -1)
        return seat, node

    def trunk(self, tiles, nodes, edges, players, glob):
        """The rounds: final vertex, hex, edge, seat and board states, the context and the summary."""
        adj = self.adj()
        h, B = self.h, nodes.shape[0]
        seat_extra, node_extra = self.derived(nodes, players)
        own = torch.stack((nodes[..., 0] + nodes[..., 1], nodes[..., 2] + nodes[..., 3]), -1)        # [B, 54, 2]
        reach = nodes[..., NODE_REACH:NODE_REACH + 2]
        links4 = torch.cat((own, reach), -1)                                                          # [B, 54, 4]
        spread = torch.cat((links4, torch.ones_like(links4[..., :1])), -1)                           # + the board, to every vertex
        gather = (links4 / links4.sum(1, keepdim=True).clamp_min(1.0)).transpose(1, 2).contiguous()  # [B, 4, 54]: averages
        dtype = self.n_in.weight.dtype
        n = torch.relu(self.n_in(torch.cat((nodes, node_extra.to(nodes.dtype)), -1).transpose(0, 1)))
        t = torch.relu(self.t_in(tiles.transpose(0, 1)))
        e = torch.relu(self.e_in(edges.transpose(0, 1)))                                              # [72, B, h]
        if not self.edge_tokens:
            links = self.link(mm(adj["node_from_edge"], e)).split(h, -1)
        s = self.s_in(torch.cat((players, seat_extra.to(players.dtype)), -1).transpose(0, 1)) + self.s_role
        g = self.g_in(glob)
        spread, gather = spread.to(n.dtype), gather.to(n.dtype)
        if self.edge_tokens:
            for layer in self.rounds:
                n, t, e, s, g = layer(n, t, e, s, g, adj, spread, gather, self.edge_ends)
            e = self.out_e(e)
        else:
            for k, layer in enumerate(self.rounds):
                n, t, s, g = layer(n, t, links[k], s, g, adj, spread, gather)
        n, t, s, g = self.out_n(n), self.out_t(t), self.out_s(s), self.out_g(g)
        c = torch.relu(self.ctx_out(torch.cat((g, s[0], s[1]), -1)))
        summary = torch.cat((g, s[0], s[1], n.mean(0), n.max(0).values, t.mean(0), t.max(0).values), -1)
        return n, t, e, s, g, c, summary, adj

    def win_parts(self, tiles, nodes, edges, players, glob):
        """The fixed-shape part of the win estimate (what torch.compile can take whole): the main head's
        logit, the tokens' own terms, and the states the opening branch reads."""
        n, t, e, s, g, c, summary, adj = self.trunk(tiles, nodes, edges, players, glob)
        zv = torch.relu(self.value_sum(summary))
        for layer in self.value_more:
            zv = zv + torch.relu(layer(zv))
        win = self.win_head(zv).squeeze(-1)
        if self.spots:
            spot = (self.spot_n(n, c).sum(0) + self.spot_t(t, c).sum(0) + self.spot_e(e, c).sum(0)).squeeze(-1)
        else:
            spot = torch.zeros_like(win)
        return win, spot, n, t, e, s, g

    def win_logit(self, tiles, nodes, edges, players, glob, parts=None):
        """The win estimate alone (its logit): the move scores and the extra predictions are skipped.
        `parts`: a compiled `win_parts` to use."""
        win, spot, n, t, e, s, g = (parts or self.win_parts)(tiles, nodes, edges, players, glob)
        setup = torch.nonzero(glob[:, G_SETUP] > 0.5).squeeze(-1)
        if setup.numel():
            win_open = self.opening(n[:, setup], t[:, setup], e[:, setup], s[:, setup], g[setup], self.adj(), self.edge_ends)[2]
            win = win.index_copy(0, setup, win_open.to(win.dtype))
        return win + spot

    def scores(self, tiles, nodes, edges, players, glob, oracle=None):
        n, t, e, s, g, c, summary, adj = self.trunk(tiles, nodes, edges, players, glob)
        h, B = self.h, nodes.shape[0]
        zp = torch.relu(self.policy_sum(summary))
        zv = torch.relu(self.value_sum(summary))
        for layer in self.value_more:
            zv = zv + torch.relu(layer(zv))
        ends = mm(self.edge_ends, n)
        node_scores = self.node_head(n, c).transpose(0, 1)                                            # [B, 54, 2]
        edge_scores = self.edge_head(e, ends, c).squeeze(-1).transpose(0, 1)                          # [B, 72]
        tile_scores = self.tile_head(t, c).squeeze(-1).transpose(0, 1)
        win = self.win_head(zv).squeeze(-1)
        setup = torch.nonzero(glob[:, G_SETUP] > 0.5).squeeze(-1)
        if setup.numel():                                   # the opening branch, on the placement positions only
            settle, road, win_open = self.opening(n[:, setup], t[:, setup], e[:, setup], s[:, setup], g[setup],
                                                  adj, self.edge_ends)
            node_scores = torch.stack((node_scores[..., 0],
                                       node_scores[..., 1].index_copy(0, setup, settle.to(node_scores.dtype))), -1)
            edge_scores = edge_scores.index_copy(0, setup, road.to(edge_scores.dtype))
            win = win.index_copy(0, setup, win_open.to(win.dtype))
        if self.spots:
            win = win + (self.spot_n(n, c).sum(0) + self.spot_t(t, c).sum(0) + self.spot_e(e, c).sum(0)).squeeze(-1)
        plain_scores = self.plain_head(zp)
        mine_after, theirs_after, mine = self.hands_after(players)
        afford, short = self.purchases(mine_after)
        hand_in = torch.cat((mine_after / 10.0, theirs_after / 10.0, (mine_after - mine.unsqueeze(1)) / 4.0,
                             self.hand_kind.expand(B, -1, -1), afford, short / 3.0), -1).to(zp.dtype)
        hand_scores = self.hand_head(zp.unsqueeze(1), hand_in).reshape(B, -1)
        if self.training:
            owners = torch.cat((self.own_node_head(n).transpose(0, 1).reshape(B, -1),
                                self.own_edge_head(e, ends).transpose(0, 1).reshape(B, -1)), 1)
        else:                                               # nothing reads them outside training
            owners = zv.new_zeros(B, 3 * (NUM_NODES + NUM_EDGES))
        scores = torch.cat((node_scores.reshape(B, -1), edge_scores, tile_scores, plain_scores, hand_scores), 1)
        return scores, zv, owners, win

    def forward(self, tiles, nodes, edges, players, glob, mask=None, oracle=None):
        scores, zv, owners, win_logit = self.scores(tiles, nodes, edges, players, glob)
        never = torch.full_like(scores[:, :1], -1e9)                 # single-card Year of Plenty
        logits = torch.cat((scores, never), 1)[:, self.slot_move]
        if mask is not None:
            logits = logits.masked_fill(~self.offered(mask), -1e9)
        aux = torch.cat((self.aux_head(zv), owners), 1)
        return logits, torch.tanh(0.5 * win_logit), win_logit, aux


def save_duel(net: DuelNet, path: str, **extra) -> None:
    torch.save(dict(kind="duel", config=net.config, model=net.state_dict(), **extra), path)
