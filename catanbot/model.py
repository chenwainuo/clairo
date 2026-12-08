"""A ~1M-parameter graph network for Colonist-rules 1v1.

Marco's catanrl-v2 design (heterogeneous message passing over intersections,
hexes and edges, moves scored on their own tokens), written afresh, with:

- a global token (game state and both players) that is updated every layer and
  feeds every entity every layer, so far-apart facts meet early;
- inputs for the Balanced Dice state (in the observation);
- value outputs: a PPO critic, a calibrated win probability, and auxiliary
  predictions (the opponent's hidden VP cards, the final VP margin).
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

import cppanatron as cpp

from .spaces import NUM_EDGES, NUM_NODES, NUM_TILES, Spaces


def _adjacency(spaces: Spaces) -> dict[str, torch.Tensor]:
    """Row-normalised mean-aggregation matrices over the fixed BASE topology."""
    tn = torch.zeros(NUM_TILES, NUM_NODES)
    for t, ns in enumerate(spaces.tile_nodes):
        tn[t, ns] = 1.0
    en = torch.zeros(NUM_EDGES, NUM_NODES)
    for e, (a, b) in enumerate(spaces.edge_nodes):
        en[e, a] = en[e, b] = 1.0
    nn_ = en.T @ en
    nn_.fill_diagonal_(0.0)
    nn_ = (nn_ > 0).float()

    def norm(m: torch.Tensor) -> torch.Tensor:
        return m / m.sum(-1, keepdim=True).clamp_min(1.0)

    return {
        "node_from_node": norm(nn_),
        "node_from_tile": norm(tn.T.clone()),
        "node_from_edge": norm(en.T.clone()),
        "tile_from_node": norm(tn),
        "edge_from_node": norm(en),
        "edge_ends": en,
    }


class Layer(nn.Module):
    def __init__(self, h: int) -> None:
        super().__init__()
        self.norm_n, self.norm_t = nn.LayerNorm(h), nn.LayerNorm(h)
        self.norm_e, self.norm_g = nn.LayerNorm(h), nn.LayerNorm(h)
        # Each update's messages are concatenated and multiplied once (one large
        # matmul instead of several small ones; the same function as separate
        # linears summed). The global token's contribution is per position, so it
        # stays a separate small linear broadcast over the entities.
        self.n_cat = nn.Linear(4 * h, h)   # self, neighbour nodes, hexes, edges
        self.t_cat = nn.Linear(2 * h, h)   # self, corner nodes
        self.e_cat = nn.Linear(2 * h, h)   # self, end nodes
        self.g_cat = nn.Linear(4 * h, h)   # self, mean nodes, mean hexes, mean edges
        self.n_g = nn.Linear(h, h, bias=False)
        self.t_g = nn.Linear(h, h, bias=False)
        self.e_g = nn.Linear(h, h, bias=False)

    def forward(self, n, t, e, g, adj):
        nn_, tt, ee, gg = self.norm_n(n), self.norm_t(t), self.norm_e(e), self.norm_g(g)
        n_upd = self.n_cat(torch.cat((nn_, adj["node_from_node"] @ nn_, adj["node_from_tile"] @ tt,
                                      adj["node_from_edge"] @ ee), -1)) + self.n_g(gg).unsqueeze(1)
        t_upd = self.t_cat(torch.cat((tt, adj["tile_from_node"] @ nn_), -1)) + self.t_g(gg).unsqueeze(1)
        e_upd = self.e_cat(torch.cat((ee, adj["edge_from_node"] @ nn_), -1)) + self.e_g(gg).unsqueeze(1)
        g_upd = self.g_cat(torch.cat((gg, nn_.mean(1), tt.mean(1), ee.mean(1)), -1))
        return (n + torch.relu(n_upd), t + torch.relu(t_upd), e + torch.relu(e_upd),
                g + torch.relu(g_upd))


_FUSED = {  # fused linear -> (separate linear carrying the bias, then the bias-free ones)
    "n_cat": ("n_self", "n_n", "n_t", "n_e"),
    "t_cat": ("t_self", "t_n"),
    "e_cat": ("e_self", "e_n"),
    "g_cat": ("g_self", "g_n", "g_t", "g_e"),
}


def upgrade_state_dict(state: dict) -> dict:
    """Map a checkpoint from the unfused layer (separate linears) onto the fused
    one, exactly: concatenated weights, the self-linear's bias."""
    if not any(".n_self.weight" in k for k in state):
        return state
    out = {}
    fused_parts = {p for parts in _FUSED.values() for p in parts}
    for k, v in state.items():
        parts = k.split(".")
        if len(parts) < 2 or parts[-2] not in fused_parts:
            out[k] = v
    prefixes = {k.rsplit(".n_self.weight", 1)[0] for k in state if k.endswith(".n_self.weight")}
    for pre in prefixes:
        for fused, parts in _FUSED.items():
            out[f"{pre}.{fused}.weight"] = torch.cat([state[f"{pre}.{p}.weight"] for p in parts], 1)
            out[f"{pre}.{fused}.bias"] = state[f"{pre}.{parts[0]}.bias"]
    return out


def _mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


class CatanNet(nn.Module):
    def __init__(self, spaces: Spaces, hidden: int = 104, layers: int = 4, head: int = 128,
                 oracle: int = 0) -> None:
        super().__init__()
        h = hidden
        self.oracle_dim = oracle
        self.num_actions = spaces.size
        self.register_buffer("perm", torch.as_tensor(spaces.perm))
        for name, m in _adjacency(spaces).items():
            self.register_buffer(name, m)
        self.n_in = nn.Linear(cpp.GRAPH_NODE_FEATURES, h)
        self.t_in = nn.Linear(cpp.GRAPH_TILE_FEATURES, h)
        self.e_in = nn.Linear(cpp.GRAPH_EDGE_FEATURES, h)
        self.g_in = nn.Sequential(
            nn.Linear(cpp.GRAPH_GLOBAL_FEATURES + 2 * cpp.GRAPH_PLAYER_FEATURES + oracle, head), nn.ReLU(),
            nn.Linear(head, h))
        self.layers = nn.ModuleList(Layer(h) for _ in range(layers))
        self.out_norm = nn.LayerNorm(h)
        pooled = 4 * h
        self.node_head = _mlp(2 * h, h, 2)        # city, settlement
        self.edge_head = _mlp(3 * h, h, 1)        # edge + its two ends (symmetric sum) + global
        self.tile_head = _mlp(2 * h, h, 2)        # steal, no steal
        self.global_head = _mlp(pooled, head, spaces.num_global)
        self.value_head = _mlp(pooled, head, 1)   # PPO critic (shaped return), tanh
        self.win_head = _mlp(pooled, head, 1)     # P(win) logit, calibrated
        self.aux_head = _mlp(pooled, head, 6 + 1)  # opponent hidden VP cards 0..5, final VP margin
        with torch.no_grad():
            for m in (self.global_head[-1], self.node_head[-1], self.edge_head[-1], self.tile_head[-1]):
                m.weight.mul_(0.01)

    def adj(self) -> dict[str, torch.Tensor]:
        return {k: getattr(self, k) for k in
                ("node_from_node", "node_from_tile", "node_from_edge", "tile_from_node",
                 "edge_from_node", "edge_ends")}

    def forward(self, tiles, nodes, edges, players, glob, mask=None, oracle=None):
        adj = self.adj()
        n = torch.relu(self.n_in(nodes))
        t = torch.relu(self.t_in(tiles))
        e = torch.relu(self.e_in(edges))
        parts = [glob, players.flatten(1)]
        if self.oracle_dim:
            parts.append(oracle)
        g = self.g_in(torch.cat(parts, dim=1))
        for layer in self.layers:
            n, t, e, g = layer(n, t, e, g, adj)
        n, t, e, g = self.out_norm(n), self.out_norm(t), self.out_norm(e), self.out_norm(g)
        pooled = torch.cat((g, n.mean(1), t.mean(1), e.mean(1)), dim=1)
        B = n.shape[0]
        gx = g.unsqueeze(1)
        node_logits = self.node_head(torch.cat((n, gx.expand(-1, n.shape[1], -1)), -1)).reshape(B, -1)
        ends = adj["edge_ends"] @ n                                # sum of the two ends: symmetric
        edge_logits = self.edge_head(torch.cat((e, ends, gx.expand(-1, e.shape[1], -1)), -1)).reshape(B, -1)
        tile_logits = self.tile_head(torch.cat((t, gx.expand(-1, t.shape[1], -1)), -1)).reshape(B, -1)
        glob_logits = self.global_head(pooled)
        logits = torch.cat((node_logits, edge_logits, tile_logits, glob_logits), 1)[:, self.perm]
        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)
        value = torch.tanh(self.value_head(pooled)).squeeze(-1)
        win_logit = self.win_head(pooled).squeeze(-1)
        aux = self.aux_head(pooled)
        return logits, value, win_logit, aux


def critic_from_actor(actor_state: dict, spaces: Spaces, *, oracle: int, **sizes) -> "CatanNet":
    """A privileged critic that starts as an exact copy of the actor's value
    function: same weights, zero weight on the new oracle inputs."""
    critic = CatanNet(spaces, oracle=oracle, **sizes)
    state = {k: v.detach().cpu() for k, v in upgrade_state_dict(actor_state).items()}
    w = state["g_in.0.weight"]
    state["g_in.0.weight"] = torch.cat((w, torch.zeros(w.shape[0], oracle, dtype=w.dtype, device=w.device)), 1).cpu()
    critic.load_state_dict(state)
    return critic


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def load_actor(source, spaces: Spaces, *, critic: bool = False):
    """An actor (or the privileged critic) from a checkpoint path or state dict, either
    architecture: the graph network, or the transformer (transformer/, run from the repo root)."""
    st = torch.load(source, map_location="cpu", weights_only=False) if isinstance(source, (str, Path)) else source
    if isinstance(st, dict) and st.get("kind") == "duel":   # one network for moves and value (duel_net.py)
        from .duel_net import DuelNet
        net = DuelNet(spaces, **st["config"])
        net.load_state_dict(st["model"])
        return net
    state = st["critic"] if critic else st.get("model", st)
    if "rounds.0.s_cat.weight" in state:   # the long-run network (net.py)
        from .net import HAND_FEATURES, FinalNet
        distinct = len({k.split(".")[1] for k in state if k.startswith("rounds.")})
        head_dim = state["policy_sum.weight"].shape[0]
        net = FinalNet(spaces, hidden=state["n_in.weight"].shape[0],
                       layers=int(state["n_passes"]) if "n_passes" in state else distinct,
                       tie=distinct if "n_passes" in state else 0,
                       head=head_dim,
                       oracle=cpp.GRAPH_ORACLE_FEATURES if critic else 0,
                       obs=(4 if state["s_in.0.weight"].shape[1] == cpp.GRAPH4_PLAYER_FEATURES
                            else 3 if state["s_in.0.weight"].shape[1] == cpp.GRAPH3_PLAYER_FEATURES
                            else 2 if state["n_in.weight"].shape[1] == cpp.GRAPH2_NODE_FEATURES else 1),
                       direct=state["ctx.weight"].shape[1] != 3 * state["n_in.weight"].shape[0],
                       attention=state["rounds.0.dist_bias"].shape[0] if "rounds.0.dist_bias" in state else 0,
                       att_width=state["rounds.0.att_q.weight"].shape[0] if "rounds.0.att_1.weight" in state else 0,
                       spots="spot_n.2.weight" in state,
                       hand_trades=state["hand_head.0.weight"].shape[1] > head_dim + HAND_FEATURES,
                       signed="rounds.0.n_out.weight" in state)
        net.load_state_dict(state)
        return net
    if "split_mask" in state:
        from transformer.hybrid3 import Hybrid3Net
        net = Hybrid3Net(spaces, oracle=cpp.GRAPH_ORACLE_FEATURES if critic else 0)
    elif "local_count_id" in state:
        from transformer.hybrid2 import Hybrid2Net
        net = Hybrid2Net(spaces, oracle=cpp.GRAPH_ORACLE_FEATURES if critic else 0)
    elif "esa_mask" in state:
        from transformer.esa import ESANet
        net = ESANet(spaces, oracle=cpp.GRAPH_ORACLE_FEATURES if critic else 0)
    elif any(k.startswith("hblocks.") for k in state):
        from transformer.hybrid import HybridNet
        net = HybridNet(spaces, oracle=cpp.GRAPH_ORACLE_FEATURES if critic else 0)
    elif any(k.startswith("blocks.") for k in state):
        from transformer.tfnet import TransformerNet
        net = TransformerNet(spaces, oracle=cpp.GRAPH_ORACLE_FEATURES if critic else 0)
    else:
        state = upgrade_state_dict(state)
        net = CatanNet(spaces, oracle=cpp.GRAPH_ORACLE_FEATURES if critic else 0)
    net.load_state_dict(state)
    return net


def load_actor_and_critic(source, spaces: Spaces, *, own_value: bool = False):
    """Load `(actor, critic)` from a checkpoint path or state dict.

    When `own_value=True`, or when the checkpoint has no separate `"critic"` state dict (e.g.
    `ema_*.pt` or a `--critic shared` run), returns `(actor, actor)` so callers share a single
    instance and `TreeSearcher` uses its 2x faster joint policy+value forward pass.
    """
    st = torch.load(source, map_location="cpu", weights_only=False) if isinstance(source, (str, Path)) else source
    actor = load_actor(st, spaces)
    if own_value or not (isinstance(st, dict) and "critic" in st):
        return actor, actor
    critic = load_actor(st, spaces, critic=True)
    return actor, critic
