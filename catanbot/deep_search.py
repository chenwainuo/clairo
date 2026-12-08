"""The deeper whole-turn search, driven from Python (the search itself is cppanatron.FastDeepSearch).

On top of fast_search.py's whole-turn search it adds the opponent's reply, play-outs in halving
rounds, a wide look for a winning line near the end, and deals of the opponent's hidden cards
weighted by the network's own guess of them. This module batches the network calls.

    searcher = DeepSearcher(actor, critic, spaces, DeepConfig.full(), device="cpu")
    flat = searcher.choose_fast(fast_games)    # the searching seat to move in each
"""
from __future__ import annotations

import contextlib

from dataclasses import dataclass, fields, replace

import numpy as np
import torch

import cppanatron as cpp

from .fast_search import _Buffers
from .net import AUX_CARDS
from .spaces import Spaces, obs_version


@dataclass
class DeepConfig:
    depth: int = 8
    beam: int = 32
    topk: int = 8
    pmin: float = 0.02
    chance_plan: int = 5
    win_reach: int = 3
    win_depth: int = 10
    win_nodes: int = 20000
    opp_win_reach: int = 0   # >0: check DFS forced opponent win in reply trees when opp within this many VPs
    opp_win_depth: int = 8
    opp_win_nodes: int = 6000
    reply_plans: int = 8
    reply_depth: int = 4
    reply_beam: int = 8
    reply_topk: int = 4
    reply_pmin: float = 0.002
    reply_chance: int = 1
    reply_leaf_k: int = 1    # >1: refine up to K close distinct turn continuations per root move through 2-ply reply
    reply_leaf_gap: float = 0.05
    ply2_plans: int = 0      # >0: top post-reply moves refined via our 2nd-turn expectiminimax beam
    ply2_keep_all: bool = False  # True: keep remaining post-reply finalists behind 3-ply top moves for rollouts
    end_ply2_plans: int = 0  # >0: boost ply2_plans in endgame when lead within end_ply2_reach of target
    end_ply2_reach: int = 4
    ply2_depth: int = 4
    ply2_beam: int = 6
    ply2_topk: int = 4
    ply2_pmin: float = 0.03
    ply2_gap: float = 0.08
    ply2_min_w: float = 0.004
    ply2_chance: int = 1
    ply2_opp_k: int = 1      # >1: minimax over top-K close opponent reply moves on heavy rolls (weight >= ply2_opp_min_w)
    ply2_opp_gap: float = 0.05
    ply2_opp_min_w: float = 0.08
    ply2_opp_temp: float = 0.0  # >0: Boltzmann soft-min temp over ply2_opp_k opponent replies (0 = exact hard min)
    ply3_plans: int = 0      # >0: selective 4-ply (opponent's 2nd reply after our 2nd turn) on close top-K moves
    ply3_depth: int = 2
    ply3_beam: int = 3
    ply3_topk: int = 3
    ply3_pmin: float = 0.02
    ply3_gap: float = 0.05
    ply3_min_w: float = 0.012
    ply3_chance: int = 1
    finalists: int = 8
    samples: int = 8
    close_gap: float = 0.0   # >0: use close_samples instead of samples when #1 - #2 <= close_gap
    close_samples: int = 0
    rounds: int = 3
    turns: int = 4
    end_reach: int = 3
    end_turns: int = 40
    blend: float = 0.5
    gap: float = 0.15
    stop_z: float = 2.0
    margin_z: float = 0.0    # play-outs overrule the earlier choice only beyond this many standard errors (0 = off)
    greedy: bool = False
    opp_temp: float = 0.0    # >0: sample opponent moves in rollouts from softmax(logp / opp_temp)
    own_temp: float = 0.0    # >0: sample our moves in rollouts from softmax(logp / own_temp)
    streams: bool = False    # Pig's method: own random numbers for dice, cards drawn and thefts in each future
    control: bool = False    # Pig's method: the luck correction
    control_turns: int = 0   # >0: cap luck correction to the first N turns of each play-out (0 = unlimited)
    end_control: bool = True # whether to apply luck correction during endgame play-outs (end_turns)
    stratify_roll: bool = False  # Latin-Hypercube stratify the first dice roll across the round's N samples
    end_own: bool = False    # Pig's method: our turn ends where the plan ends
    anchor_se: float = 0.0   # Pig's method: play-out results alone against the earlier choice, less this many SE
    anchor_margin: float = 0.0  # >0: fixed win-prob floor over the earlier choice alongside anchor_se
    q_bonus: float = 0.0     # >0: weight on (q[k] - q[incumbent]) added to rollout gain in playoff gating
    prior_se: float = 0.0    # >0: Gaussian Bayes precision-weighted fusion of minimax prior (std prior_se) + rollout diff
    rollout_win_reach: int = 0  # >0: fast deterministic forced-win check inside rollouts when mover within this many VPs
    rollout_from_reply: bool = False  # True: start rollouts after Turn 1's exact searched opponent reply + exact control variate
    rollout_val_ratio: float = 0.0    # >0: 1-ply critic rerank of top-2 rollout moves when p(#2)/p(#1) >= ratio
    worlds: int = 4
    guess_alpha: float = 1.0 # blend between uniform (0) and AUX_CARDS guess (1) in deal()
    guess_mask: int = 31     # 5-bit mask of dev cards using guess (31 = all, 17 = knight + vp only)
    bayes_belief: float = 0.0 # >0: opponent-agnostic Bayesian hidden-card survival weighting in deal()
    threads: int = 1         # C++ threads for the play-outs' game steps and the encoding (same choices for any number)
    net_anchor: bool = False # the margin rules defend the network's own top move (HexN's rule)
    observation: int = 2     # set from the actor by DeepSearcher
    guess: bool = True       # deal the hidden cards by the network's guess (not a search setting)
    cheat: bool = False      # an experiment: deal the opponent's TRUE hidden cards (the ceiling for any belief model)
    val_temp: float = 1.0    # value logit temperature scaling (>1 softens sharp value predictions)

    @classmethod
    def light(cls, **kw) -> "DeepConfig":
        """The opponent's reply, no play-outs."""
        return replace(cls(rounds=0), **kw)

    @classmethod
    def full(cls, **kw) -> "DeepConfig":
        """The opponent's reply, then play-outs in halving rounds."""
        return replace(cls(), **kw)

    @classmethod
    def pig(cls, **kw) -> "DeepConfig":
        """Pig's play-outs: the reply's best four first moves, one round on the same futures (dice, draws, thefts
        and the opponent's hidden cards), the top move throughout, this turn and four more, the luck correction,
        and the earlier choice kept unless another beats it by more than one standard error."""
        base = dict(reply_plans=4, finalists=4, gap=1.0, rounds=1, samples=128, turns=5, end_reach=-1, blend=1.0,
                    greedy=True, worlds=192, streams=True, control=True, end_own=True, anchor_se=1.0)
        return replace(cls(), **{**base, **kw})

    @classmethod
    def hexn(cls, **kw) -> "DeepConfig":
        """HexN's search as its blog describes it: the network's top six moves, each played on for eight turns on
        shared dice, the play-outs alone deciding, and the network's own move kept unless another beats it by more
        than 1.5 standard errors. No whole-turn plan and no reply."""
        base = dict(depth=1, topk=6, pmin=0.001, reply_plans=0, finalists=6, gap=1.0, rounds=1, samples=64, worlds=64,
                    turns=8, blend=1.0, margin_z=1.5, streams=True, net_anchor=True)
        return replace(cls(), **{**base, **kw})

    @classmethod
    def parse(cls, text: str) -> "DeepConfig":
        """"light", "full", "pig", "hexn", or any followed by settings: "full,samples=16,turns=6"."""
        parts = [p.strip() for p in text.split(",") if p.strip()]
        presets = {"light": cls.light, "full": cls.full, "pig": cls.pig, "hexn": cls.hexn}
        start = 0
        if parts and "=" not in parts[0]:
            if parts[0] not in presets:
                raise ValueError(f"unknown DeepConfig preset {parts[0]!r} (expected one of {sorted(presets)})")
            cfg = presets[parts[0]]()
            start = 1
        else:
            cfg = cls.full()
        kinds = {f.name: f.type for f in fields(cls)}
        for kv in parts[start:]:
            if "=" not in kv:
                raise ValueError(f"invalid DeepConfig setting {kv!r} (expected key=value)")
            k, v = (s.strip() for s in kv.split("=", 1))
            if k not in kinds:
                raise ValueError(f"unknown DeepConfig field {k!r}")
            kind = kinds[k]
            if kind == "bool":
                lv = v.lower()
                if lv in ("1", "true", "yes"):
                    val = True
                elif lv in ("0", "false", "no"):
                    val = False
                else:
                    raise ValueError(f"invalid bool for {k}: {v!r}")
            elif kind == "float":
                val = float(v)
            else:
                val = int(v)
            setattr(cfg, k, val)
        return cfg

    def native(self) -> cpp.FastDeepConfig:
        c = cpp.FastDeepConfig()
        for f in fields(self):
            if f.name not in ("guess", "cheat", "val_temp"):
                setattr(c, f.name, getattr(self, f.name))
        return c


class DeepSearcher:
    def __init__(self, actor, critic, spaces: Spaces, cfg: DeepConfig | None = None, *,
                 device="cpu", seed: int = 0, chunk: int = 2048, _init_search: bool = True) -> None:
        self.actor, self.critic, self.spaces = actor, critic, spaces
        obs = obs_version(actor)
        if obs_version(critic) != obs:
            raise ValueError("the actor and the critic read different observation formats")
        self.cfg = replace(cfg or DeepConfig(), observation=obs)
        if _init_search and self.cfg.reply_plans == 1 and self.cfg.rounds > 0 and self.cfg.samples > 0:
            raise ValueError("reply_plans=1 leaves only 1 candidate for play-outs (use reply_plans=0 or reply_plans>=2)")
        self.device, self.chunk = device, chunk
        self.search = cpp.FastDeepSearch(self.cfg.native(), seed) if _init_search else None
        pin = str(device).startswith("cuda") and torch.cuda.is_available()
        self.p = _Buffers(spaces.size, self.cfg.observation, pin=pin)
        self.v = _Buffers(spaces.size, self.cfg.observation, pin=pin)
        self.stats = dict(searches=0, policy=0, value=0, positions=0, rounds=0, reply_trees=0, playouts=0, wins_found=0)
        self.progress_cb = None

    def _fast(self):
        """bf16 on a GPU (the network's scores are read as log-probabilities and win chances, which
        bf16 keeps to well under the search's resolution); nothing on the CPU."""
        if str(self.device).startswith("cuda") and getattr(self.actor, "bf16_ok", False) and \
                getattr(self.critic, "bf16_ok", False):
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def _inputs(self, b, s, e):
        return {k: torch.as_tensor(getattr(b, k)[s:e]).to(self.device, non_blocking=True)
                for k in ("tiles", "nodes", "edges", "players", "glob")}

    @torch.no_grad()
    def _policy(self, n: int, *, _on_chunk=None) -> np.ndarray:
        if n == 0:
            return np.empty((0, self.spaces.size), np.float32)
        fn = getattr(self.actor, "_compiled_fwd", self.actor)
        step = min(self.chunk, 256) if _on_chunk is not None else self.chunk
        chunks = []
        for s in range(0, n, step):
            e = min(n, s + step)
            mask = torch.as_tensor(self.p.mask[s:e]).to(self.device, non_blocking=True).bool()
            with self._fast():
                logits = fn(**self._inputs(self.p, s, e), mask=mask)[0]
            chunks.append(torch.log_softmax(logits.float(), -1))
            if _on_chunk is not None:
                _on_chunk(e, n)
        t = chunks[0] if len(chunks) == 1 else torch.cat(chunks, 0)
        return t.cpu().numpy()

    @torch.no_grad()
    def _value(self, n: int, *, _on_chunk=None) -> np.ndarray:
        if n == 0:
            return np.empty(0, np.float32)
        base = getattr(self.critic, "net", self.critic)
        val_fn = getattr(base, "_compiled_val", None) or getattr(self.critic, "value_only", None)
        use_oracle = bool(getattr(base, "oracle_dim", 0))
        temp = float(getattr(self.cfg, "val_temp", 1.0))
        if temp <= 0.0:
            raise ValueError(f"val_temp must be > 0 (got {temp})")
        step = min(self.chunk, 256) if _on_chunk is not None else self.chunk
        chunks = []
        for s in range(0, n, step):
            e = min(n, s + step)
            kw = dict(oracle=torch.as_tensor(self.v.oracle[s:e]).to(self.device, non_blocking=True)) if use_oracle else {}
            with self._fast():
                if val_fn is not None:
                    p = 0.5 * (val_fn(**self._inputs(self.v, s, e), **kw).float() + 1.0)
                    if temp != 1.0:
                        p = torch.sigmoid(torch.logit(p.clamp(1e-6, 1.0 - 1e-6)) / temp)
                    chunks.append(p)
                else:
                    win = self.critic(**self._inputs(self.v, s, e), **kw)[2].float()
                    chunks.append(torch.sigmoid(win / temp if temp != 1.0 else win))
            if _on_chunk is not None:
                _on_chunk(e, n)
        t = chunks[0] if len(chunks) == 1 else torch.cat(chunks, 0)
        return t.cpu().numpy()

    # An outside judge blended into the win estimate (catanbot.vs_pig.PigValue): weight `pig_mix`.
    pig = None
    pig_mix = 0.0

    def _judge(self, n: int, *, _on_chunk=None) -> np.ndarray:
        if self.pig is None or self.pig_mix <= 0:
            return self._value(n, _on_chunk=_on_chunk)
        raw, seats = self.search.value_raw()
        theirs = self.pig.values(raw, seats)
        if self.pig_mix >= 1:
            return np.ascontiguousarray(theirs, np.float32)
        return ((1 - self.pig_mix) * self._value(n, _on_chunk=_on_chunk) + self.pig_mix * theirs).astype(np.float32)

    @torch.no_grad()
    def _guess(self, roots: list) -> np.ndarray:
        """The actor's guess of the opponent's hidden cards at each root: expected count by kind."""
        n = len(roots)
        need = [i for i, g in enumerate(roots) if sum(g.development_cards(1 - g.current_player_index)) > 0]
        if not need:
            return np.zeros((0, 5), np.float32)
        m = len(need)
        self.p.ensure(m)
        b = self.p
        for j, i in enumerate(need):
            g = roots[i]
            g.encode(g.current_player_index, b.tiles[j], b.nodes[j], b.edges[j], b.players[j], b.glob[j], b.mask[j],
                     self.cfg.observation)
        fn = getattr(self.actor, "_compiled_fwd", self.actor)
        chunks = []
        for s in range(0, m, self.chunk):
            e = min(m, s + self.chunk)
            mask = torch.as_tensor(b.mask[s:e]).to(self.device, non_blocking=True).bool()
            with self._fast():
                aux = fn(**self._inputs(b, s, e), mask=mask)[3]
            if aux.shape[1] < AUX_CARDS.stop:
                raise ValueError(f"actor aux output width {aux.shape[1]} does not include AUX_CARDS ({AUX_CARDS}); set guess=0")
            chunks.append((aux[:, AUX_CARDS].float() * 5.0).clamp(min=0.0))
        pred = (chunks[0] if len(chunks) == 1 else torch.cat(chunks, 0)).cpu().numpy()
        out = np.zeros((n, 5), np.float32)
        for j, i in enumerate(need):
            out[i] = pred[j]
        return out

    def choose_fast(self, roots: list) -> list[int]:
        """Flat-table indices for FastGames (the searching seat to move in each)."""
        if not roots:
            return []
        if getattr(self.cfg, "cheat", False):     # (the tree search shares this method and has no such setting)
            # the opponent's real hand by kind, scaled so far above the search's floor (0.05) that deals follow it
            guess = np.array([list(g.development_cards(1 - g.current_player_index)) for g in roots], np.float32) * 1000.0
        elif self.cfg.guess:
            guess = self._guess(roots)
        else:
            guess = np.zeros((0, 5), np.float32)
        self.search.start(roots, np.ascontiguousarray(guess))
        cb = self.progress_cb
        has_playouts = getattr(self.cfg, "samples", 0) > 0 and getattr(self.cfg, "rounds", 0) > 0
        expected_rollout_waves = max(6, 2 * int(getattr(self.cfg, "turns", 5)) + 2)
        in_playouts = False
        rollout_val_wave = 0
        local_round = 0
        last_prog = 0.0
        if cb is not None:
            cb(0.02)

        def _emit(frac: float) -> None:
            nonlocal last_prog
            frac = max(last_prog, min(0.98, float(frac)))
            last_prog = frac
            if cb is not None:
                cb(frac)

        while True:
            np_, nv = self.search.next()
            if np_ == 0 and nv == 0:
                break
            self.p.ensure(max(np_, 1))
            self.v.ensure(max(nv, 1))
            p, v = self.p, self.v
            self.search.encode(p.tiles, p.nodes, p.edges, p.players, p.glob, p.mask,
                               v.tiles, v.nodes, v.edges, v.players, v.glob, v.oracle)
            val_chunk_cb = None
            if cb is not None:
                if has_playouts:
                    if not in_playouts and nv >= max(384, int(getattr(self.cfg, "samples", 64)) * 4):
                        in_playouts = True
                    if in_playouts and nv > 0:
                        w0 = 0.14 + 0.84 * min(1.0, rollout_val_wave / expected_rollout_waves)
                        w1 = 0.14 + 0.84 * min(1.0, (rollout_val_wave + 1) / expected_rollout_waves)
                        val_chunk_cb = lambda done, total, a=w0, b=w1: _emit(a + (b - a) * (done / max(1, total)))
                        rollout_val_wave += 1
                    elif not in_playouts:
                        _emit(0.02 + 0.12 * min(1.0, (local_round + 1) / 8.0))
                else:
                    est = max(6.0, float(getattr(self.cfg, "depth", 8)))
                    _emit(min(0.95, (local_round + 1) / est))
            logp = self._policy(np_) if np_ else np.zeros((1, self.spaces.size), np.float32)
            win = self._judge(nv, _on_chunk=val_chunk_cb) if nv else np.zeros(1, np.float32)
            self.search.feed(logp, win)
            self.stats["rounds"] += 1
            local_round += 1
        self.stats["searches"] += len(roots)
        for k, attr in (("policy", "policy_evaluations"), ("value", "value_evaluations"), ("positions", "positions"),
                        ("reply_trees", "reply_trees"), ("ply2_trees", "ply2_trees"), ("playouts", "playouts"),
                        ("wins_found", "wins_found"), ("opp_wins_found", "opp_wins_found"), ("simulations", "simulations")):
            if hasattr(self.search, attr):
                self.stats[k] = getattr(self.search, attr)
        return list(self.search.choices())

    @property
    def root_values(self) -> list[float]:
        return list(self.search.root_values())
