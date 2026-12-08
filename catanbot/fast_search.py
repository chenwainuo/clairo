"""Whole-turn search on the fast engine: the C++ form of turn_search.py, driven from Python.

The search runs in C++ (`cppanatron.FastTurnSearch`); this module only batches the network calls
it asks for: the actor's log-probabilities for positions where a seat must choose, and the
privileged critic's win probability for positions it values. The same rules, observations and
action table as `Game`, so the networks need no change.

    searcher = FastTurnSearcher(actor, critic, spaces, FastSearchConfig(finalists=4, samples=16), device="mps")
    actions = searcher.choose(games)   # cppanatron Games, the searching seat to move in each
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
import torch

import cppanatron as cpp

from .spaces import NUM_EDGES, NUM_NODES, NUM_TILES, Spaces, obs_version, obs_widths


@dataclass
class FastSearchConfig:
    depth: int = 6
    beam: int = 32
    topk: int = 8
    pmin: float = 0.02
    finalists: int = 4
    gap: float = 0.10
    samples: int = 16
    turns: int = 2
    blend: float = 0.5
    greedy: bool = False
    observation: int = 1    # set from the actor by FastTurnSearcher

    def native(self) -> cpp.FastSearchConfig:
        c = cpp.FastSearchConfig()
        for f in fields(self):
            setattr(c, f.name, getattr(self, f.name))
        return c


class _Buffers:
    def __init__(self, actions: int, version: int = 1, *, pin: bool = False) -> None:
        self.actions, self.cap, self.widths = actions, 0, obs_widths(version)
        self.pin = bool(pin and torch.cuda.is_available())
        self._pinned: list[torch.Tensor] = []

    def _alloc(self, shape: tuple[int, ...], dtype: np.dtype) -> np.ndarray:
        if self.pin:
            tdtype = torch.uint8 if dtype == np.uint8 else torch.float32
            t = torch.zeros(shape, dtype=tdtype, pin_memory=True)
            self._pinned.append(t)
            return t.numpy()
        return np.zeros(shape, dtype)

    def ensure(self, n: int) -> None:
        if n <= self.cap:
            return
        self.cap = max(n, 2 * self.cap, 256)
        c = self.cap
        tile, node, edge, player, glob = self.widths
        self._pinned = []
        self.tiles = self._alloc((c, NUM_TILES, tile), np.float32)
        self.nodes = self._alloc((c, NUM_NODES, node), np.float32)
        self.edges = self._alloc((c, NUM_EDGES, edge), np.float32)
        self.players = self._alloc((c, 2, player), np.float32)
        self.glob = self._alloc((c, glob), np.float32)
        self.mask = self._alloc((c, self.actions), np.uint8)
        self.oracle = self._alloc((c, cpp.GRAPH_ORACLE_FEATURES), np.float32)


class FastTurnSearcher:
    def __init__(self, actor, critic, spaces: Spaces, cfg: FastSearchConfig | None = None, *,
                 device="cpu", seed: int = 0, chunk: int = 2048) -> None:
        self.actor, self.critic, self.spaces = actor, critic, spaces
        self.cfg = cfg or FastSearchConfig()
        self.cfg.observation = obs_version(actor)
        if obs_version(critic) != self.cfg.observation:
            raise ValueError("the actor and the critic read different observation formats")
        self.device, self.chunk = device, chunk
        self.search = cpp.FastTurnSearch(self.cfg.native(), seed)
        self.seed = seed
        pin = str(device).startswith("cuda") and torch.cuda.is_available()
        self.p = _Buffers(spaces.size, self.cfg.observation, pin=pin)
        self.v = _Buffers(spaces.size, self.cfg.observation, pin=pin)
        self.stats = dict(searches=0, policy=0, value=0, positions=0, rounds=0)

    def _t(self, a: np.ndarray, n: int) -> torch.Tensor:
        return torch.as_tensor(a[:n]).to(self.device, non_blocking=True)

    @torch.no_grad()
    def _policy(self, n: int) -> np.ndarray:
        if n == 0:
            return np.empty((0, self.spaces.size), np.float32)
        b = self.p
        chunks = []
        for s in range(0, n, self.chunk):
            e = min(n, s + self.chunk)
            x = {k: torch.as_tensor(getattr(b, k)[s:e]).to(self.device, non_blocking=True)
                 for k in ("tiles", "nodes", "edges", "players", "glob")}
            mask = torch.as_tensor(b.mask[s:e]).to(self.device, non_blocking=True).bool()
            logits = self.actor(**x, mask=mask)[0]
            chunks.append(torch.log_softmax(logits.float(), -1))
        t = chunks[0] if len(chunks) == 1 else torch.cat(chunks, 0)
        return t.cpu().numpy()

    @torch.no_grad()
    def _value(self, n: int) -> np.ndarray:
        if n == 0:
            return np.empty(0, np.float32)
        b = self.v
        val_fn = getattr(self.critic, "value_only", None)
        chunks = []
        for s in range(0, n, self.chunk):
            e = min(n, s + self.chunk)
            x = {k: torch.as_tensor(getattr(b, k)[s:e]).to(self.device, non_blocking=True)
                 for k in ("tiles", "nodes", "edges", "players", "glob")}
            oracle = torch.as_tensor(b.oracle[s:e]).to(self.device, non_blocking=True)
            if val_fn is not None:
                chunks.append(0.5 * (val_fn(**x, oracle=oracle).float() + 1.0))
            else:
                chunks.append(torch.sigmoid(self.critic(**x, oracle=oracle)[2].float()))
        t = chunks[0] if len(chunks) == 1 else torch.cat(chunks, 0)
        return t.cpu().numpy()

    def choose_fast(self, roots: list) -> list[int]:
        """Flat-table indices for FastGames (the searching seat to move in each)."""
        if not roots:
            return []
        self.search.start(roots)
        while True:
            np_, nv = self.search.next()
            if np_ == 0 and nv == 0:
                break
            self.p.ensure(max(np_, 1))
            self.v.ensure(max(nv, 1))
            p, v = self.p, self.v
            self.search.encode(p.tiles, p.nodes, p.edges, p.players, p.glob, p.mask,
                               v.tiles, v.nodes, v.edges, v.players, v.glob, v.oracle)
            logp = self._policy(np_) if np_ else np.zeros((1, self.spaces.size), np.float32)
            win = self._value(nv) if nv else np.zeros(1, np.float32)
            self.search.feed(logp, win)
            self.stats["rounds"] += 1
        self.stats["searches"] += len(roots)
        self.stats["policy"] = self.search.policy_evaluations
        self.stats["value"] = self.search.value_evaluations
        self.stats["positions"] = self.search.positions
        return list(self.search.choices())

    def choose(self, games: list) -> list:
        """One action for each cppanatron Game (the searching seat to move, more than one legal move)."""
        roots = []
        for g in games:
            self.seed += 1
            roots.append(cpp.FastGame(g, self.seed))
        idx = self.choose_fast(roots)
        return [self.spaces.space.decode(int(i), g) for i, g in zip(idx, games)]
