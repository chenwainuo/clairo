"""The network for the long run: the graph trunk of model.py with the agreed changes.

Trunk (4 rounds, about 1M parameters):

- tokens: 54 vertices, 19 hexes, 72 edges, two seat tokens (one per player) and a global token;
- the seat tokens carry each player's own numbers; a vertex or edge with a piece on it hears its
  owner's seat token, and each seat hears the pieces it owns;
- every round the global token reads the average *and* the maximum over the vertices, the hexes
  and the edges; the final summary does the same;
- edges hear their neighbouring edges directly (as well as their two ends).

Heads:

- one score per distinct move, 249 in all (moves.py): a city and a settlement score on every
  vertex, a road score on every edge, a robber score on every hex, five plain moves, and the 45
  hand moves (bank trades, Year of Plenty, Monopoly, discards) scored by the hand they leave
  and what that hand can buy;
- one value output: the win probability from public information (what the search reads). The
  PPO value is the same number on a -1..1 scale, which is exact with win-only reward;
- extra predictions: the opponent's hidden VP cards, the final VP margin, turns until the game
  ends, who holds Longest Road and who holds Largest Army at the end, the opponent's hidden
  development cards by type, what the opponent achieves on its next turn, and who owns every
  vertex and every edge at the end of the game.

The interface is CatanNet's: the scores come back in the engine's 313-slot order, so the
collector, PPO and the search need no change. The privileged critic is the same network with
the opponent's hidden information added to the opponent's seat token.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

import cppanatron as cpp

from .model import _mlp
from .moves import NUM_HAND, NUM_MOVES, NUM_PLAIN, build_moves
from .spaces import NUM_EDGES, NUM_NODES, NUM_TILES, Spaces, obs_widths

# Where the network reads facts straight from the inputs (graph_obs.cpp).
PLAYER_HAND = 0        # players[:, seat, 0:5]   resource cards / 10
PLAYER_RATE = 40       # players[:, seat, 40:45] bank rate / 4
NODE_OWNER = (0, 2)    # nodes[..., 0:2] my settlement, my city; [..., 2:4] the opponent's
EDGE_OWNER = (0, 1)    # edges[..., 0] my road; [..., 1] the opponent's
# What a hand can buy (resources in engine order: wood, brick, sheep, wheat, ore).
COSTS = ((1, 1, 0, 0, 0),   # road
         (1, 1, 1, 1, 0),   # settlement
         (0, 0, 0, 2, 3),   # city
         (0, 0, 1, 1, 1))   # development card
# my hand after, the opponent's after, my change, the kind of move, can afford each purchase, cards short of each
HAND_FEATURES = 5 + 5 + 5 + 4 + 4 + 4
# with hand_trades=True: can afford via port/bank trades, cards short after spare trades, complete trade bundles, port rates
HAND_TRADE_FEATURES = 4 + 4 + 1 + 5

# aux outputs
AUX_HIDDEN_VP = slice(0, 6)     # classes 0..5
AUX_MARGIN = 6
AUX_TURNS = 7                   # turns until the game ends / 100
AUX_ROAD = slice(8, 11)         # Longest Road at the end: mine, the opponent's, nobody's
AUX_ARMY = slice(11, 14)        # Largest Army at the end: mine, the opponent's, nobody's
AUX_CARDS = slice(14, 19)       # the opponent's hidden development cards by type / 5 (the oracle's order)
AUX_NEXT = slice(19, 25)        # on its next turn the opponent: builds a settlement, a city, a road,
NEXT_TURN = ("settlement", "city", "road", "card", "longest_road", "largest_army")   # buys a card, takes an award
AUX_OWN_NODES = slice(25, 25 + 3 * NUM_NODES)                  # each vertex at the end: mine, the opponent's, empty
AUX_OWN_EDGES = slice(AUX_OWN_NODES.stop, AUX_OWN_NODES.stop + 3 * NUM_EDGES)   # each edge, the same
AUX_SUMMARY = 25                # the outputs read from the summary; the ownership outputs sit on the tokens
AUX_SIZE = AUX_OWN_EDGES.stop

# Where the collector reads the opponent's public progress from the inputs (players[:, 1, ...]).
PLAYER_CARDS_HELD = 6          # development cards in hand / 5
PLAYER_PLAYED = ((17, 5.0), (18, 2.0), (19, 2.0), (20, 2.0))   # played knights, plenty, monopoly, road building
PLAYER_SETTLEMENTS_LEFT, PLAYER_CITIES_LEFT, PLAYER_ROADS_LEFT = (23, 5.0), (24, 4.0), (25, 15.0)
PLAYER_HAS_ROAD, PLAYER_HAS_ARMY, PLAYER_IS_TURN = 27, 28, 32


# The direct feed (FinalNet(direct=True)): where the hand-computed vertex columns it counts over sit, and how many
# counts it adds (three reach counts and the best production, for each seat).
NODE_CLOSE = cpp.GRAPH_NODE_FEATURES          # nodes[..., +0:+2] closeness per seat, +2:+4 reachable per seat
NODE_PAYS = cpp.GRAPH_NODE_FEATURES + 8       # the spot's chance of paying on a roll
DIRECT_COUNTS = 8


def mean_max(x: torch.Tensor) -> torch.Tensor:
    """[B, tokens, h] -> [B, 2h]: the average and the maximum over the tokens.

    The maximum is taken with `max(dim).values`, whose gradient goes to the element that won.
    (`amax` shares its gradient among the elements equal to the maximum; under torch.compile on
    CUDA that comparison can find none, and the gradient becomes 0/0.)"""
    return torch.cat((x.mean(1), x.max(1).values), -1)


# The products below are written without batched matrix multiplies: under bf16 autocast those fail on some GPUs
# (cublasGemmStridedBatchedEx on the RTX PRO 6000); these forms give the same values through one plain product
# or elementwise sums.
def fixed_mm(a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """A fixed [rows, tokens] matrix times x [B, tokens, h] -> [B, rows, h], as one product."""
    b, k, h = x.shape
    return (a @ x.transpose(0, 1).reshape(k, b * h)).reshape(a.shape[0], b, h).transpose(0, 1)


def from_seats(own: torch.Tensor, seats: torch.Tensor) -> torch.Tensor:
    """own [B, 2, tokens], seats [B, 2, h] -> [B, tokens, h]: each token gets the seat tokens of its owners."""
    return own[:, 0].unsqueeze(-1) * seats[:, 0].unsqueeze(1) + own[:, 1].unsqueeze(-1) * seats[:, 1].unsqueeze(1)


def owned_mean_max(x: torch.Tensor, own: torch.Tensor) -> torch.Tensor:
    """x [B, tokens, h], own [B, 2, tokens] (1 where the seat has a piece) -> [B, 2, 2h]:
    the average and the maximum over each seat's own pieces (zeros when it has none)."""
    count = own.sum(-1, keepdim=True)
    mean = (own.unsqueeze(-1) * x.unsqueeze(1)).sum(2) / count.clamp_min(1.0)
    held = own.unsqueeze(-1) > 0
    top = x.unsqueeze(1).masked_fill(~held, -1e4).max(2).values      # see mean_max on why not amax
    top = torch.where(count > 0, top, torch.zeros_like(top))
    return torch.cat((mean, top), -1)


def _adjacency(spaces: Spaces) -> dict[str, torch.Tensor]:
    tn = torch.zeros(NUM_TILES, NUM_NODES)
    for t, ns in enumerate(spaces.tile_nodes):
        tn[t, ns] = 1.0
    en = torch.zeros(NUM_EDGES, NUM_NODES)
    for e, (a, b) in enumerate(spaces.edge_nodes):
        en[e, a] = en[e, b] = 1.0
    nn_ = en.T @ en
    nn_.fill_diagonal_(0.0)
    nn_ = (nn_ > 0).float()
    ee = en @ en.T                     # edges that share a vertex
    ee.fill_diagonal_(0.0)
    ee = (ee > 0).float()

    def norm(m: torch.Tensor) -> torch.Tensor:
        return m / m.sum(-1, keepdim=True).clamp_min(1.0)

    return {
        "node_from_node": norm(nn_),
        "node_from_tile": norm(tn.T.clone()),
        "node_from_edge": norm(en.T.clone()),
        "tile_from_node": norm(tn),
        "edge_from_node": norm(en),
        "edge_from_edge": norm(ee),
        "edge_ends": en,
    }


ADJ = ("node_from_node", "node_from_tile", "node_from_edge", "tile_from_node", "edge_from_node",
       "edge_from_edge", "edge_ends")
ATT = ("att_bucket", "att_kind")       # with attention: each token pair's distance bucket, each token's kind
ATT_FAR = 12                           # board distances are capped here; the next bucket is "a seat or the global token"
ATT_TOKENS = NUM_NODES + NUM_TILES + NUM_EDGES + 3   # vertices, hexes, edges, the two seats, the global token


def _attention_tables(spaces: Spaces) -> dict[str, torch.Tensor]:
    """For attention over all tokens (vertices, hexes, edges, the two seats, the global token, in that order):
    each pair's bucket [tokens, tokens] -- the steps between two board tokens on the board graph, where a vertex
    touches its hexes and its edges (0..ATT_FAR), or ATT_FAR + 1 when either is a seat or the global token -- and
    each token's kind [tokens] (0 vertex, 1 hex, 2 edge, 3 seat, 4 global)."""
    board = NUM_NODES + NUM_TILES + NUM_EDGES
    touch = torch.zeros(board, board, dtype=torch.bool)
    for t, ns in enumerate(spaces.tile_nodes):
        for v in ns:
            touch[NUM_NODES + t, v] = touch[v, NUM_NODES + t] = True
    for e, (a, b) in enumerate(spaces.edge_nodes):
        for v in (a, b):
            touch[NUM_NODES + NUM_TILES + e, v] = touch[v, NUM_NODES + NUM_TILES + e] = True
    steps = torch.full((board, board), ATT_FAR, dtype=torch.long)
    reached = torch.eye(board, dtype=torch.bool)
    steps[reached] = 0
    frontier = reached.clone()
    for d in range(1, ATT_FAR):
        frontier = ((frontier.float() @ touch.float()) > 0) & ~reached
        steps[frontier] = d
        reached |= frontier
    bucket = torch.full((ATT_TOKENS, ATT_TOKENS), ATT_FAR + 1, dtype=torch.long)
    bucket[:board, :board] = steps
    kind = torch.cat((torch.zeros(NUM_NODES), torch.ones(NUM_TILES), torch.full((NUM_EDGES,), 2.0),
                      torch.full((2,), 3.0), torch.full((1,), 4.0))).long()
    return {"att_bucket": bucket, "att_kind": kind}


class Round(nn.Module):
    """One round of message passing over vertices n, hexes t, edges e, seats s and the global g."""

    def __init__(self, h: int, heads: int = 0, att_width: int = 0, signed: bool = False) -> None:
        super().__init__()
        self.signed = signed
        # heads > 0: every token also attends to every other token (no token is masked). The board enters as a
        # learned bias per head for each distance bucket and each pair of token kinds; it starts by favouring near
        # tokens, steeply in the first head and gently in the last, and the training is free to change it. The
        # attention's output starts at zero, so the round starts as plain message passing.
        # att_width > 0: the attention works at that inner width, and a processing step follows it: what a token
        # gathered is put through a small network together with the token's own value (the two steps of a
        # transformer layer). att_width = 0: the gathered values are added as they are, at the round's width.
        self.heads = heads
        if heads:
            d = att_width or h
            if d % heads:
                raise ValueError("the attention's width must divide by the number of attention heads")
            self.att_q, self.att_k, self.att_v = nn.Linear(h, d, bias=False), nn.Linear(h, d, bias=False), nn.Linear(h, d, bias=False)
            if att_width:
                self.att_1 = nn.Linear(h + d, 2 * d)
                self.att_o = nn.Linear(2 * d, h)
            else:
                self.att_o = nn.Linear(d, h)
            nn.init.zeros_(self.att_o.weight)
            nn.init.zeros_(self.att_o.bias)
            slope = torch.linspace(1.5, 0.25, heads) if heads > 1 else torch.tensor([0.75])
            start = -slope[:, None] * torch.arange(ATT_FAR + 2)[None, :].float()
            start[:, ATT_FAR + 1] = 0.0                      # a seat or the global token: no preference
            self.dist_bias = nn.Parameter(start)             # [heads, buckets]
            self.kind_bias = nn.Parameter(torch.zeros(heads, 5, 5))
        self.norm_n, self.norm_t, self.norm_e = nn.LayerNorm(h), nn.LayerNorm(h), nn.LayerNorm(h)
        self.norm_s, self.norm_g = nn.LayerNorm(h), nn.LayerNorm(h)
        self.n_cat = nn.Linear(5 * h, h)   # self, neighbour vertices, hexes, edges, the owner's seat
        self.t_cat = nn.Linear(2 * h, h)   # self, corner vertices
        self.e_cat = nn.Linear(4 * h, h)   # self, end vertices, neighbouring edges, the owner's seat
        self.s_cat = nn.Linear(7 * h, h)   # self, the other seat, global, own vertices (mean, max), own edges (mean, max)
        self.g_cat = nn.Linear(9 * h, h)   # self, mean+max of vertices, hexes, edges, my seat, the opponent's seat
        self.ctx = nn.Linear(3 * h, h)     # global and both seats, as one context for every board token
        self.n_c = nn.Linear(h, h, bias=False)
        self.t_c = nn.Linear(h, h, bias=False)
        self.e_c = nn.Linear(h, h, bias=False)
        if signed:
            self.n_out, self.t_out, self.e_out = nn.Linear(h, h), nn.Linear(h, h), nn.Linear(h, h)
            self.s_out, self.g_out = nn.Linear(h, h), nn.Linear(h, h)
            with torch.no_grad():
                for m in (self.n_out, self.t_out, self.e_out, self.s_out, self.g_out):
                    m.weight.mul_(0.1)
                    m.bias.zero_()

    def forward(self, n, t, e, s, g, adj, own_n, own_e):
        nn_, tt, ee = self.norm_n(n), self.norm_t(t), self.norm_e(e)
        ss, gg = self.norm_s(s), self.norm_g(g)
        c = torch.relu(self.ctx(torch.cat((gg, ss[:, 0], ss[:, 1]), -1))).unsqueeze(1)
        n_upd = self.n_cat(torch.cat((nn_, fixed_mm(adj["node_from_node"], nn_), fixed_mm(adj["node_from_tile"], tt),
                                      fixed_mm(adj["node_from_edge"], ee), from_seats(own_n, ss)), -1)) + self.n_c(c)
        t_upd = self.t_cat(torch.cat((tt, fixed_mm(adj["tile_from_node"], nn_)), -1)) + self.t_c(c)
        e_upd = self.e_cat(torch.cat((ee, fixed_mm(adj["edge_from_node"], nn_), fixed_mm(adj["edge_from_edge"], ee),
                                      from_seats(own_e, ss)), -1)) + self.e_c(c)
        s_upd = self.s_cat(torch.cat((ss, ss.flip(1), gg.unsqueeze(1).expand(-1, 2, -1),
                                      owned_mean_max(nn_, own_n), owned_mean_max(ee, own_e)), -1))
        g_upd = self.g_cat(torch.cat((gg, mean_max(nn_), mean_max(tt), mean_max(ee), ss[:, 0], ss[:, 1]), -1))
        if self.signed:
            n = n + self.n_out(torch.relu(n_upd))
            t = t + self.t_out(torch.relu(t_upd))
            e = e + self.e_out(torch.relu(e_upd))
            s = s + self.s_out(torch.relu(s_upd))
            g = g + self.g_out(torch.relu(g_upd))
        else:
            n, t, e, s, g = (n + torch.relu(n_upd), t + torch.relu(t_upd), e + torch.relu(e_upd),
                             s + torch.relu(s_upd), g + torch.relu(g_upd))
        if self.heads:
            x = torch.cat((nn_, tt, ee, ss, gg.unsqueeze(1)), 1)                       # [B, tokens, h]
            B, L, _ = x.shape
            split = lambda y: y.reshape(B, L, self.heads, -1).transpose(1, 2)               # [B, heads, tokens, width / heads]
            q, k, v = split(self.att_q(x)), split(self.att_k(x)), split(self.att_v(x))
            kind = adj["att_kind"]
            bias = self.dist_bias[:, adj["att_bucket"]] + self.kind_bias[:, kind[:, None], kind[None, :]]   # [heads, L, L]
            pad = (8 - (L % 8)) % 8
            if pad and x.is_cuda:
                # Pad sequence length to a multiple of 8 (148 -> 152) with 4D mask [1, H, L', L'] so cuDNN/mem_eff
                # Tensor Core SDPA kernels run at full speed; dummy columns are masked to -1e4 (mathematically exact).
                q = F.pad(q, (0, 0, 0, pad))
                k = F.pad(k, (0, 0, 0, pad))
                v = F.pad(v, (0, 0, 0, pad))
                b4 = F.pad(F.pad(bias, (0, pad, 0, 0), value=-1e4), (0, 0, 0, pad), value=0.0).unsqueeze(0).to(x.dtype)
            else:
                b4 = bias.unsqueeze(0).to(x.dtype)
            if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and not torch.is_grad_enabled():
                from torch.nn.attention import SDPBackend, sdpa_kernel
                with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH],
                                 set_priority=True):
                    a = F.scaled_dot_product_attention(q, k, v, attn_mask=b4)
            else:
                a = F.scaled_dot_product_attention(q, k, v, attn_mask=b4)
            if pad and x.is_cuda:
                a = a[:, :, :L, :]
            a = a.transpose(1, 2).reshape(B, L, -1)
            if hasattr(self, "att_1"):
                a = torch.relu(self.att_1(torch.cat((x, a), -1)))
            a = self.att_o(a)
            kn, kt, ke = n.shape[1], t.shape[1], e.shape[1]
            n, t, e = n + a[:, :kn], t + a[:, kn:kn + kt], e + a[:, kn + kt:kn + kt + ke]
            s, g = s + a[:, kn + kt + ke:kn + kt + ke + 2], g + a[:, -1]
        return n, t, e, s, g


class FinalNet(nn.Module):
    def __init__(self, spaces: Spaces, hidden: int = 72, layers: int = 4, head: int = 128,
                 oracle: int = 0, obs: int = 2, direct: bool = False, attention: int = 0, att_width: int = 0,
                 tie: int = 0, spots: bool = False, hand_trades: bool = False, signed: bool = False) -> None:
        super().__init__()
        h = hidden
        self.attention = attention  # attention heads in every round (0: message passing only)
        # direct: the two seats' and the global input rows, and counts of where each seat can still settle, also
        # reach the summaries and the board heads' context as given (a probe of the first long run found such facts
        # in the inputs but barely readable where the moves and the win estimate are scored).
        if direct and obs < 2:
            raise ValueError("the direct feed reads observation format 2 or later")
        self.direct = direct
        self.spots = spots              # every vertex, hex and edge adds its own residual term to win_logit
        self.hand_trades = hand_trades  # hand_head also sees port rates and multi-trade affordability/shortfalls
        self.signed = signed            # signed two-step residual updates in each message-passing round
        self.oracle_dim = oracle
        self.obs_version = obs      # 2: hand-computed inputs; 3: 2 + planning inputs; 4: 3 + short-horizon Balanced Dice
        tile, node, edge, player, glob = obs_widths(obs)
        extra = (2 * player + glob + DIRECT_COUNTS) if direct else 0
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
        for name, m in _adjacency(spaces).items():
            self.register_buffer(name, m)
        if attention:
            for name, m in _attention_tables(spaces).items():
                self.register_buffer(name, m, persistent=False)
        self.n_in = nn.Linear(node, h)
        self.t_in = nn.Linear(tile, h)
        self.e_in = nn.Linear(edge, h)
        self.s_in = nn.Sequential(nn.Linear(player, head), nn.ReLU(), nn.Linear(head, h))
        self.s_role = nn.Parameter(torch.zeros(2, h))      # me, the opponent
        self.g_in = nn.Sequential(nn.Linear(glob, head), nn.ReLU(), nn.Linear(head, h))
        if oracle:  # the opponent's hidden information, on the opponent's seat token (critic only)
            self.o_in = nn.Linear(oracle, h, bias=False)
        # tie > 0: only that many rounds have weights of their own, used in turn for `layers` passes. Information
        # then travels `layers` steps across the board (11 steps join any two vertices) at the size of a short network.
        self.passes = layers
        self.rounds = nn.ModuleList(Round(h, attention, att_width, signed=signed) for _ in range(tie or layers))
        if tie:
            self.register_buffer("n_passes", torch.tensor(layers))
        self.out_n, self.out_t, self.out_e = nn.LayerNorm(h), nn.LayerNorm(h), nn.LayerNorm(h)
        self.out_s, self.out_g = nn.LayerNorm(h), nn.LayerNorm(h)
        self.ctx = nn.Linear(3 * h + extra, h)              # global and both seats, for the board heads
        self.policy_sum = nn.Linear(9 * h + extra, head)    # summary for the plain and hand moves
        self.value_sum = nn.Linear(9 * h + extra, head)     # summary for the value outputs
        self.node_head = _mlp(2 * h, h, 2)                  # city, settlement
        self.edge_head = _mlp(3 * h, h, 1)                  # edge + its two ends (symmetric sum) + context
        self.tile_head = _mlp(2 * h, h, 1)                  # robber here
        self.plain_head = _mlp(head, head, NUM_PLAIN)
        hand_dim = HAND_FEATURES + (HAND_TRADE_FEATURES if hand_trades else 0)
        self.hand_head = _mlp(head + hand_dim, head, 1)
        self.win_head = _mlp(head, head, 1)                 # P(win) logit: the one value output
        if self.spots:                                      # per-token win terms so single roads/spots are not averaged out
            self.spot_n = _mlp(2 * h, h, 1)
            self.spot_t = _mlp(2 * h, h, 1)
            self.spot_e = _mlp(3 * h, h, 1)
        self.aux_head = _mlp(head, head, AUX_SUMMARY)
        self.own_node_head = nn.Linear(h, 3)                # who owns this vertex at the end
        self.own_edge_head = nn.Linear(h, 3)                # who owns this edge at the end
        with torch.no_grad():
            for m in (self.plain_head[-1], self.hand_head[-1], self.node_head[-1], self.edge_head[-1],
                      self.tile_head[-1]):
                m.weight.mul_(0.01)
            if self.spots:
                for m in (self.spot_n[-1], self.spot_t[-1], self.spot_e[-1]):
                    m.weight.mul_(0.01)
                    m.bias.zero_()

    def adj(self) -> dict[str, torch.Tensor]:
        return {k: getattr(self, k) for k in (ADJ + ATT if self.attention else ADJ)}

    @staticmethod
    def ownership(nodes: torch.Tensor, edges: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """[B, 2, 54] and [B, 2, 72]: where each seat (me, the opponent) has a building / a road."""
        a, b = NODE_OWNER
        own_n = torch.stack((nodes[..., a] + nodes[..., a + 1], nodes[..., b] + nodes[..., b + 1]), 1)
        own_e = torch.stack((edges[..., EDGE_OWNER[0]], edges[..., EDGE_OWNER[1]]), 1)
        return own_n, own_e

    def trunk(self, tiles, nodes, edges, players, glob, oracle=None, rounds: int | None = None):
        """The tokens after `rounds` rounds (all of them by default): vertices, hexes, edges, seats, global."""
        adj = self.adj()
        own_n, own_e = self.ownership(nodes, edges)
        n = torch.relu(self.n_in(nodes))
        t = torch.relu(self.t_in(tiles))
        e = torch.relu(self.e_in(edges))
        s = self.s_in(players) + self.s_role
        if self.oracle_dim:
            hidden = self.o_in(oracle)
            s = s + torch.stack((torch.zeros_like(hidden), hidden), 1)
        g = self.g_in(glob)
        for i in range(self.passes if rounds is None else rounds):
            n, t, e, s, g = self.rounds[i % len(self.rounds)](n, t, e, s, g, adj, own_n, own_e)
        return n, t, e, s, g

    @staticmethod
    def given(nodes: torch.Tensor, players: torch.Tensor, glob: torch.Tensor) -> torch.Tensor:
        """The direct feed [B, 2 * player + global + DIRECT_COUNTS]: both seats' rows, the global row, and per seat
        the open spots it can settle now, within one road and within two (each / 5) and the best production
        among those within two."""
        close = nodes[..., NODE_CLOSE:NODE_CLOSE + 2]                 # (6 - roads away) / 6 where the spot is open
        can = nodes[..., NODE_CLOSE + 2:NODE_CLOSE + 4] > 0
        pays = nodes[..., NODE_PAYS].unsqueeze(-1)
        counts = [((can & (close > lim)).to(nodes.dtype).sum(1) / 5.0) for lim in (0.99, 0.8, 0.6)]
        best = (pays * (can & (close > 0.6)).to(nodes.dtype)).max(1).values
        return torch.cat((players.flatten(1), glob, *counts, best), -1)

    def hands_after(self, players: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """For each of the 45 hand moves: the mover's hand after it, the opponent's hand after it,
        and the mover's hand now (card counts, [B, 45, 5] and [B, 5])."""
        mine = players[:, 0, PLAYER_HAND:PLAYER_HAND + 5] * 10.0
        theirs = players[:, 1, PLAYER_HAND:PLAYER_HAND + 5] * 10.0
        rate = players[:, 0, PLAYER_RATE:PLAYER_RATE + 5] * 4.0
        taken = self.hand_take * theirs.unsqueeze(1)
        mine_after = mine.unsqueeze(1) + self.hand_add - self.hand_give * rate.unsqueeze(1) + taken
        theirs_after = theirs.unsqueeze(1) - taken
        return mine_after, theirs_after, mine

    def purchases(self, hand: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """For hands [..., 5]: whether each purchase (road, settlement, city, card) is affordable
        [..., 4], and how many cards short of each the hand is [..., 4]."""
        short = (self.costs - hand.unsqueeze(-2)).clamp_min(0.0).sum(-1)
        return (short == 0).to(hand.dtype), short

    def trade_purchases(self, hand: torch.Tensor, rate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """For hands [..., M, 5] (or [..., 5]) and bank/port rates [..., 5] (2, 3 or 4): whether each
        purchase is affordable via further port/bank trades [..., 4], how many cards short remain after
        spending all spare trade bundles [..., 4], and complete trade bundles held [..., 1]."""
        h = hand.round().clamp_min(0.0)
        r = rate.round().clamp_min(2.0)
        if r.ndim == h.ndim - 1:
            r = r.unsqueeze(-2)
        missing = (self.costs - h.unsqueeze(-2)).clamp_min(0.0).sum(-1)
        spare = torch.div((h.unsqueeze(-2) - self.costs).clamp_min(0.0), r.unsqueeze(-2),
                          rounding_mode="floor").sum(-1)
        bundles = torch.div(h, r, rounding_mode="floor").sum(-1, keepdim=True).clamp_max(4.0)
        return (spare >= missing).to(hand.dtype), (missing - spare).clamp_min(0.0), bundles

    def _scores_and_spot(self, tiles, nodes, edges, players, glob, oracle=None):
        n, t, e, s, g = self.trunk(tiles, nodes, edges, players, glob, oracle)
        n, t, e, s, g = self.out_n(n), self.out_t(t), self.out_e(e), self.out_s(s), self.out_g(g)
        B = n.shape[0]
        seats = (g, s[:, 0], s[:, 1])
        summary = (g, s[:, 0], s[:, 1], mean_max(n), mean_max(t), mean_max(e))
        if self.direct:
            given = self.given(nodes, players, glob).to(g.dtype)
            seats, summary = (*seats, given), (*summary, given)
        c = torch.relu(self.ctx(torch.cat(seats, -1))).unsqueeze(1)
        summary = torch.cat(summary, -1)
        zp = torch.relu(self.policy_sum(summary))
        zv = torch.relu(self.value_sum(summary))
        n_ctx = torch.cat((n, c.expand(-1, n.shape[1], -1)), -1)
        ends = fixed_mm(self.edge_ends, n)                          # sum of the two ends: symmetric
        e_ctx = torch.cat((e, ends, c.expand(-1, e.shape[1], -1)), -1)
        t_ctx = torch.cat((t, c.expand(-1, t.shape[1], -1)), -1)
        node_scores = self.node_head(n_ctx).reshape(B, -1)
        edge_scores = self.edge_head(e_ctx).reshape(B, -1)
        tile_scores = self.tile_head(t_ctx).reshape(B, -1)
        spot = ((self.spot_n(n_ctx).sum(1) + self.spot_t(t_ctx).sum(1) + self.spot_e(e_ctx).sum(1)).squeeze(-1)
                 if self.spots else None)
        plain_scores = self.plain_head(zp)
        mine_after, theirs_after, mine = self.hands_after(players)
        afford, short = self.purchases(mine_after)
        hand_parts = [mine_after / 10.0, theirs_after / 10.0, (mine_after - mine.unsqueeze(1)) / 4.0,
                      self.hand_kind.expand(B, -1, -1), afford, short / 3.0]
        if self.hand_trades:
            rate_norm = players[:, 0, PLAYER_RATE:PLAYER_RATE + 5]
            afford_t, short_t, bundles = self.trade_purchases(mine_after, rate_norm * 4.0)
            hand_parts.extend((afford_t, short_t / 3.0, bundles / 2.0, rate_norm.unsqueeze(1).expand_as(mine_after)))
        hand_in = torch.cat(hand_parts, -1).to(zp.dtype)
        hand_scores = self.hand_head(torch.cat((zp.unsqueeze(1).expand(-1, NUM_HAND, -1), hand_in), -1)).reshape(B, -1)
        owners = torch.cat((self.own_node_head(n).reshape(B, -1), self.own_edge_head(e).reshape(B, -1)), 1)
        return torch.cat((node_scores, edge_scores, tile_scores, plain_scores, hand_scores), 1), zv, owners, spot

    def scores(self, tiles, nodes, edges, players, glob, oracle=None):
        """One score per distinct move [B, 249], the summary the value outputs read, and the
        end-of-game ownership scores of every vertex and edge [B, (54 + 72) x 3]."""
        move_scores, zv, owners, _ = self._scores_and_spot(tiles, nodes, edges, players, glob, oracle)
        return move_scores, zv, owners

    def offered(self, mask: torch.Tensor) -> torch.Tensor:
        """The legal slots with duplicates removed: of the legal slots of one move, only the best."""
        padded = torch.cat((mask, torch.zeros_like(mask[:, :1])), 1)
        better = padded[:, self.slot_peers[:, 0]] | padded[:, self.slot_peers[:, 1]]
        return mask & ~better

    def forward(self, tiles, nodes, edges, players, glob, mask=None, oracle=None):
        scores, zv, owners, spot = self._scores_and_spot(tiles, nodes, edges, players, glob, oracle)
        never = torch.full_like(scores[:, :1], -1e9)                 # single-card Year of Plenty
        logits = torch.cat((scores, never), 1)[:, self.slot_move]
        if mask is not None:
            logits = logits.masked_fill(~self.offered(mask), -1e9)
        win_logit = self.win_head(zv).squeeze(-1)
        if spot is not None:
            win_logit = win_logit + spot
        value = torch.tanh(0.5 * win_logit.float())                  # 2 * P(win) - 1 (fp32 to avoid bf16 saturation)
        aux = torch.cat((self.aux_head(zv), owners), 1)
        return logits, value, win_logit, aux

    def value_only(self, tiles, nodes, edges, players, glob, oracle=None) -> torch.Tensor:
        """Just `value = tanh(0.5 * win_logit)` [B], skipping policy, hand-trade and aux heads."""
        n, t, e, s, g = self.trunk(tiles, nodes, edges, players, glob, oracle)
        n, t, e, s, g = self.out_n(n), self.out_t(t), self.out_e(e), self.out_s(s), self.out_g(g)
        seats = (g, s[:, 0], s[:, 1])
        summary = (g, s[:, 0], s[:, 1], mean_max(n), mean_max(t), mean_max(e))
        if self.direct:
            given = self.given(nodes, players, glob).to(g.dtype)
            seats, summary = (*seats, given), (*summary, given)
        zv = torch.relu(self.value_sum(torch.cat(summary, -1)))
        win_logit = self.win_head(zv).squeeze(-1)
        if self.spots:
            c = torch.relu(self.ctx(torch.cat(seats, -1))).unsqueeze(1)
            n_ctx = torch.cat((n, c.expand(-1, n.shape[1], -1)), -1)
            ends = fixed_mm(self.edge_ends, n)
            e_ctx = torch.cat((e, ends, c.expand(-1, e.shape[1], -1)), -1)
            t_ctx = torch.cat((t, c.expand(-1, t.shape[1], -1)), -1)
            win_logit = win_logit + (self.spot_n(n_ctx).sum(1) + self.spot_t(t_ctx).sum(1) + self.spot_e(e_ctx).sum(1)).squeeze(-1)
        return torch.tanh(0.5 * win_logit.float())

    def win_and_aux(self, tiles, nodes, edges, players, glob, oracle=None) -> tuple[torch.Tensor, torch.Tensor]:
        """Just `(win_logit, aux)`, skipping policy and 45-way hand-trade heads (for waited end-of-game rows)."""
        n, t, e, s, g = self.trunk(tiles, nodes, edges, players, glob, oracle)
        n, t, e, s, g = self.out_n(n), self.out_t(t), self.out_e(e), self.out_s(s), self.out_g(g)
        B = n.shape[0]
        seats = (g, s[:, 0], s[:, 1])
        summary = (g, s[:, 0], s[:, 1], mean_max(n), mean_max(t), mean_max(e))
        if self.direct:
            given = self.given(nodes, players, glob).to(g.dtype)
            seats, summary = (*seats, given), (*summary, given)
        zv = torch.relu(self.value_sum(torch.cat(summary, -1)))
        win_logit = self.win_head(zv).squeeze(-1)
        if self.spots:
            c = torch.relu(self.ctx(torch.cat(seats, -1))).unsqueeze(1)
            n_ctx = torch.cat((n, c.expand(-1, n.shape[1], -1)), -1)
            ends = fixed_mm(self.edge_ends, n)
            e_ctx = torch.cat((e, ends, c.expand(-1, e.shape[1], -1)), -1)
            t_ctx = torch.cat((t, c.expand(-1, t.shape[1], -1)), -1)
            win_logit = win_logit + (self.spot_n(n_ctx).sum(1) + self.spot_t(t_ctx).sum(1) + self.spot_e(e_ctx).sum(1)).squeeze(-1)
        owners = torch.cat((self.own_node_head(n).reshape(B, -1), self.own_edge_head(e).reshape(B, -1)), 1)
        aux = torch.cat((self.aux_head(zv), owners), 1)
        return win_logit, aux


class ValueOnly(nn.Module):
    """Thin wrapper sharing a FinalNet's weights for compiled value-only chance evaluation."""

    def __init__(self, net: FinalNet) -> None:
        super().__init__()
        self.net = net

    def forward(self, tiles, nodes, edges, players, glob, oracle=None) -> torch.Tensor:
        return self.net.value_only(tiles, nodes, edges, players, glob, oracle=oracle)


class WinAux(nn.Module):
    """Thin wrapper sharing a FinalNet's weights for compiled `(win_logit, aux)` training on waited rows."""

    def __init__(self, net: FinalNet) -> None:
        super().__init__()
        self.net = net

    def forward(self, tiles, nodes, edges, players, glob, oracle=None) -> tuple[torch.Tensor, torch.Tensor]:
        return self.net.win_and_aux(tiles, nodes, edges, players, glob, oracle=oracle)


def upgrade_final_state(state: dict, target: FinalNet) -> dict:
    """Adapt a saved FinalNet state dict (e.g. obs=3, direct=False, spots=False) to `target` with
    zero step-0 change to logits, win_logit, value or aux: newly appended observation columns,
    direct-feed columns, oracle columns and spot-head output layers start at zero while keeping
    `target`'s hidden-layer weights so gradients flow from the first step."""
    dst_state = target.state_dict()
    h = target.n_in.out_features
    old_p = state["s_in.0.weight"].shape[1] if "s_in.0.weight" in state else target.s_in[0].in_features
    old_g = state["g_in.0.weight"].shape[1] if "g_in.0.weight" in state else target.g_in[0].in_features
    new_p = target.s_in[0].in_features
    new_g = target.g_in[0].in_features
    out = {}
    for k, dst in dst_state.items():
        if k in state:
            src = state[k].detach().to(device=dst.device, dtype=dst.dtype)
            if src.shape == dst.shape:
                out[k] = src.clone()
                continue
            if k in ("t_in.weight", "n_in.weight", "e_in.weight", "s_in.0.weight", "g_in.0.weight", "hand_head.0.weight") and src.shape[0] == dst.shape[0] and src.shape[1] < dst.shape[1]:
                w = torch.zeros_like(dst)
                w[:, :src.shape[1]] = src
                out[k] = w
                continue
            if k in ("ctx.weight", "policy_sum.weight", "value_sum.weight") and src.shape[0] == dst.shape[0] and src.shape[1] < dst.shape[1]:
                base = 3 * h if k == "ctx.weight" else 9 * h
                w = torch.zeros_like(dst)
                w[:, :base] = src[:, :base]
                if src.shape[1] > base:
                    # Both source and target had direct=True, with wider player/global rows in target.
                    w[:, base:base + old_p] = src[:, base:base + old_p]
                    w[:, base + new_p:base + new_p + old_p] = src[:, base + old_p:base + 2 * old_p]
                    w[:, base + 2 * new_p:base + 2 * new_p + old_g] = src[:, base + 2 * old_p:base + 2 * old_p + old_g]
                    w[:, -DIRECT_COUNTS:] = src[:, -DIRECT_COUNTS:]
                out[k] = w
                continue
            raise ValueError(f"cannot upgrade tensor {k} from {tuple(src.shape)} to {tuple(dst.shape)}")
        elif k.endswith((".n_out.weight", ".t_out.weight", ".e_out.weight", ".s_out.weight", ".g_out.weight")):
            out[k] = torch.eye(dst.shape[0], dtype=dst.dtype, device=dst.device)
        elif k.endswith((".n_out.bias", ".t_out.bias", ".e_out.bias", ".s_out.bias", ".g_out.bias")):
            out[k] = torch.zeros_like(dst)
        elif k == "o_in.weight" or (k.startswith(("spot_n.", "spot_t.", "spot_e.")) and (k.endswith(".2.weight") or k.endswith(".2.bias"))):
            out[k] = torch.zeros_like(dst)
        else:
            out[k] = dst.clone()
    return out


def final_critic_from_actor(actor_state: dict, spaces: Spaces, *, oracle: int, **sizes) -> FinalNet:
    """A privileged critic that starts as an exact copy of the actor's value function: the same
    weights, zero weight on the opponent's hidden information."""
    critic = FinalNet(spaces, oracle=oracle, **sizes)
    critic.load_state_dict(upgrade_final_state(actor_state, critic))
    return critic
