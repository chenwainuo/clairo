"""Search of the opening placements (the C++ `cppanatron.FastOpeningSearch`), driven from Python.

Setup has no dice and no hidden cards, so the search looks through every remaining placement of
both players to the end of setup and asks the win estimate about the finished boards. This module
only batches the network calls: the actor's log-probabilities where a seat chooses a settlement or
a road, and the win probability of the boards at the end of setup.

    searcher = OpeningSearcher(spaces, OpeningConfig(root=12, replies=(3, 3, 2)), device="mps")
    choices, targets, values = searcher.search(roots, actor, critic)   # FastGames, a settlement to place
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass

import numpy as np
import torch

import cppanatron as cpp

from .fast_search import _Buffers
from .spaces import Spaces, obs_version


@dataclass
class OpeningDeepConfig:
    top_k: int = 6                 # top settlements from static opening search judged by shared-dice rollouts
    samples: int = 64              # shared-stream rollout futures per root
    turns: int = 10                # turns played forward from finished setup before critic evaluation
    control: bool = True           # Pig-style luck subtraction along opening rollouts
    control_turns: int = 0         # >0 caps luck subtraction to the first N turns (0 = all turns)
    stratify_roll: bool = True     # Latin-Hypercube stratify the first dice roll across the S futures
    anchor_se: float = 0.0         # >0 keeps static minimax winner unless a rival beats it by > anchor_se SE
    anchor_margin: float = 0.0     # >0 fixed win-prob gain floor over static minimax winner
    greedy: bool = True            # play top-1 actor moves during opening rollouts
    opp_temp: float = 0.0          # >0 samples opponent moves in rollouts from softmax(logp / opp_temp)
    own_temp: float = 0.0          # >0 samples our moves in rollouts from softmax(logp / own_temp)
    min_placed: int = 0            # only run rollout judge when total placed settlements >= min_placed (0..3)
    opp_k: int = 1                 # >1 evaluates each candidate against top opp_k opponent replies (minimax)
    judge_roads: bool = False      # also rollout-judge root PLACE_ROAD decisions when root_roads is enabled

    def native(self, observation: int, threads: int) -> cpp.FastRolloutConfig:
        c = cpp.FastRolloutConfig()
        c.samples = self.samples
        c.turns = self.turns
        c.greedy = self.greedy
        c.opp_temp = self.opp_temp
        c.own_temp = self.own_temp
        c.streams = True
        c.control = self.control
        c.control_turns = self.control_turns
        c.stratify_roll = self.stratify_roll
        c.threads = threads
        c.observation = observation
        return c


@dataclass
class OpeningConfig:
    root: int = 12                              # settlements considered for the placement being decided
    replies: tuple[int, int, int] = (3, 3, 2)   # ... and for each placement after it
    temperature: float = 0.05                   # 0: always the best; above 0: drawn by value (training)
    mover_view: bool = False                    # read finished boards from the seat to move (and turn the value round)
    roads: int = 1                              # roads tried with each settlement (1 = the actor's best); above 1,
                                                # a root may also be a road placement (the choice is then the road)
    root_roads: bool = False                    # try all legal roads at root PLACE_ROAD only (internal roads stay 1)
    seat1_widths: tuple[int, int, int] = (0, 0, 0)  # optional Seat-1 overrides (pick2_root, pick3_width, pick4_reply)
    deep: OpeningDeepConfig | None = None       # optional rollout judge over top-K candidate settlements

    @classmethod
    def parse(cls, text: str, *, mover_view: bool = False) -> "OpeningConfig | None":
        """Parse '30,10,10,6'[,roads][,rr][,s1=A:B:C][,mover] and optional '/K,S,T[,noc][,nostrat][,ct=N][,ase=X][,am=X][,ot=X][,mp=N][,ok=M][,jr]'."""
        s = text.strip()
        if not s or s.lower() in ("none", "off", "-"):
            return None
        deep_cfg = None
        if "/" in s:
            s, deep_s = s.split("/", 1)
            dparts = [p.strip() for p in deep_s.split(",") if p.strip()]
            dnums = []
            dctrl, dstrat, dgreedy, djr = True, True, True, False
            dct, dmp, dok = 0, 0, 1
            dase, dam, dot, dowt = 0.0, 0.0, 0.0, 0.0
            for p in dparts:
                lp = p.lower()
                if lp in ("noc", "control=0", "control=false"):
                    dctrl = False
                elif lp in ("ctrl", "control=1", "control=true"):
                    dctrl = True
                elif lp in ("nostrat", "stratify=0", "stratify_roll=0"):
                    dstrat = False
                elif lp in ("strat", "stratify=1", "stratify_roll=1"):
                    dstrat = True
                elif lp in ("sample", "greedy=0", "greedy=false"):
                    dgreedy = False
                elif lp in ("jr", "judge_roads=1", "judge_roads=true"):
                    djr = True
                elif lp.startswith(("ct=", "control_turns=")):
                    dct = int(lp.split("=", 1)[1])
                elif lp.startswith(("mp=", "min_placed=")):
                    dmp = int(lp.split("=", 1)[1])
                elif lp.startswith(("ok=", "opp_k=")):
                    dok = max(1, int(lp.split("=", 1)[1]))
                elif lp.startswith(("ase=", "anchor_se=")):
                    dase = float(lp.split("=", 1)[1])
                elif lp.startswith(("am=", "anchor_margin=")):
                    dam = float(lp.split("=", 1)[1])
                elif lp.startswith(("ot=", "opp_temp=")):
                    dot = float(lp.split("=", 1)[1])
                elif lp.startswith(("owt=", "own_temp=")):
                    dowt = float(lp.split("=", 1)[1])
                else:
                    dnums.append(int(p))
            if len(dnums) != 3:
                raise ValueError(f"opening deep spec {deep_s!r} must have 3 ints (top_k,samples,turns)")
            deep_cfg = OpeningDeepConfig(top_k=dnums[0], samples=dnums[1], turns=dnums[2],
                                         control=dctrl, control_turns=dct, stratify_roll=dstrat,
                                         anchor_se=dase, anchor_margin=dam, greedy=dgreedy,
                                         opp_temp=dot, own_temp=dowt, min_placed=dmp, opp_k=dok,
                                         judge_roads=djr)
        parts = [p.strip() for p in s.split(",") if p.strip()]
        mv = mover_view
        rr = False
        s1_widths = (0, 0, 0)
        nums = []
        for p in parts:
            lp = p.lower()
            if lp in ("mover", "mover_view=1", "mover_view=true"):
                mv = True
            elif lp in ("seat", "mover_view=0", "mover_view=false"):
                mv = False
            elif lp in ("rr", "root_roads=1", "root_roads=true"):
                rr = True
            elif lp.startswith(("s1=", "seat1=")):
                s1_parts = [int(x) for x in lp.split("=", 1)[1].split(":") if x.strip()]
                if len(s1_parts) != 3 or any(x < 0 for x in s1_parts):
                    raise ValueError(f"seat1 widths {p!r} must have 3 non-negative ints (e.g. s1=54:28:14)")
                s1_widths = (s1_parts[0], s1_parts[1], s1_parts[2])
            else:
                nums.append(int(p))
        if len(nums) not in (4, 5):
            raise ValueError(f"opening spec {text!r} must have 4 or 5 ints (root,r1,r2,r3[,roads])")
        return cls(root=nums[0], replies=(nums[1], nums[2], nums[3]), temperature=0.0,
                   roads=nums[4] if len(nums) == 5 else 1, root_roads=rr, mover_view=mv,
                   seat1_widths=s1_widths, deep=deep_cfg)

    def native(self, observation: int) -> cpp.FastOpeningConfig:
        c = cpp.FastOpeningConfig()
        c.root, c.replies, c.temperature, c.observation = self.root, list(self.replies), self.temperature, observation
        c.roads = self.roads
        c.root_roads = self.root_roads
        c.mover_view = self.mover_view
        c.seat1_widths = list(self.seat1_widths)
        return c


class OpeningSearcher:
    def __init__(self, spaces: Spaces, cfg: OpeningConfig | None = None, *, device="cpu", seed: int = 0,
                 threads: int = 1, observation: int = 1, chunk: int = 4096) -> None:
        self.spaces, self.cfg, self.device, self.chunk = spaces, cfg or OpeningConfig(), device, chunk
        self.observation = observation
        self.threads = max(1, int(threads))
        self.search_ = cpp.FastOpeningSearch(self.cfg.native(observation), seed, self.threads)
        self.deep_judge = (cpp.FastRolloutJudge(self.cfg.deep.native(observation, self.threads), seed + 977)
                           if self.cfg.deep is not None else None)
        pin = str(device).startswith("cuda") and torch.cuda.is_available()
        self.p = _Buffers(spaces.size, observation, pin=pin)
        self.v = _Buffers(spaces.size, observation, pin=pin)
        self.stats = dict(searches=0, rounds=0, deep_searches=0, deep_changed=0)
        self.progress_cb = None
        self._placed_hint: int | None = None

    @torch.no_grad()
    def _policy(self, actor, n: int, *, _on_chunk=None) -> np.ndarray:
        if n == 0:
            return np.empty((0, self.spaces.size), np.float32)
        b = self.p
        half = str(self.device).startswith("cuda") and getattr(actor, "bf16_ok", False)
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if half else contextlib.nullcontext()
        fn = getattr(actor, "_compiled_fwd", actor)
        step = min(self.chunk, 256) if _on_chunk is not None else self.chunk
        chunks = []
        for s in range(0, n, step):
            e = min(n, s + step)
            x = {k: torch.as_tensor(getattr(b, k)[s:e]).to(self.device, non_blocking=True)
                 for k in ("tiles", "nodes", "edges", "players", "glob")}
            mask = torch.as_tensor(b.mask[s:e]).to(self.device, non_blocking=True).bool()
            with ctx:
                logits = fn(**x, mask=mask)[0]
            chunks.append(torch.log_softmax(logits.float(), -1))
            if _on_chunk is not None:
                _on_chunk(e - s)
        t = chunks[0] if len(chunks) == 1 else torch.cat(chunks, 0)
        return t.cpu().numpy()

    @torch.no_grad()
    def _value(self, judge, n: int, *, _on_chunk=None) -> np.ndarray:
        if n == 0:
            return np.empty(0, np.float32)
        b = self.v
        half = str(self.device).startswith("cuda") and getattr(judge, "bf16_ok", False)
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if half else contextlib.nullcontext()
        base = getattr(judge, "net", judge)
        val_fn = getattr(base, "_compiled_val", None) or getattr(judge, "value_only", None)
        step = min(self.chunk, 256) if _on_chunk is not None else self.chunk
        chunks = []
        for s in range(0, n, step):
            e = min(n, s + step)
            x = {k: torch.as_tensor(getattr(b, k)[s:e]).to(self.device, non_blocking=True)
                 for k in ("tiles", "nodes", "edges", "players", "glob")}
            if getattr(base, "oracle_dim", 0):     # a privileged critic (nothing is hidden during setup)
                x["oracle"] = torch.as_tensor(b.oracle[s:e]).to(self.device, non_blocking=True)
            with ctx:
                if val_fn is not None:
                    chunks.append(0.5 * (val_fn(**x).float() + 1.0))
                else:
                    chunks.append(torch.sigmoid(judge(**x)[2].float()))
            if _on_chunk is not None:
                _on_chunk(e - s)
        t = chunks[0] if len(chunks) == 1 else torch.cat(chunks, 0)
        return t.cpu().numpy()

    def _static_search(self, roots: list, actor, judge):
        s = self.search_
        s.start(roots)
        cb = self.progress_cb
        done_units = 0.0
        total_units = 1.0
        val_weight = 0.16
        last_prog = 0.0
        if cb is not None:
            placed = self._placed_hint if self._placed_hint is not None else 0
            remaining = max(1, 4 - int(placed))
            widths = (self.cfg.root, *self.cfg.replies)[:remaining]
            cur = max(1, len(roots))
            pol_units = 0
            for w in widths:
                pol_units += cur
                cur *= max(1, int(w))
                pol_units += cur
            total_units = max(1.0, pol_units + cur * val_weight)
            last_prog = 0.01
            cb(last_prog)

        def _bump(count: int, weight: float) -> None:
            nonlocal done_units, last_prog
            done_units += count * weight
            if cb is not None:
                last_prog = max(last_prog, min(0.99, done_units / total_units))
                cb(last_prog)

        pol_cb = (lambda c: _bump(c, 1.0)) if cb is not None else None
        val_cb = (lambda c: _bump(c, val_weight)) if cb is not None else None

        while True:
            np_, nv = s.next()
            if np_ == 0 and nv == 0:
                break
            self.p.ensure(max(np_, 1))
            self.v.ensure(max(nv, 1))
            p, v = self.p, self.v
            s.encode(p.tiles, p.nodes, p.edges, p.players, p.glob, p.mask,
                     v.tiles, v.nodes, v.edges, v.players, v.glob, v.oracle)
            logp = self._policy(actor, np_, _on_chunk=pol_cb) if np_ else np.zeros((1, self.spaces.size), np.float32)
            win = self._value(judge, nv, _on_chunk=val_cb) if nv else np.zeros(1, np.float32)
            s.feed(logp, win)
            self.stats["rounds"] += 1
        targets = np.zeros((len(roots), self.spaces.size), np.float32)
        s.targets(targets)
        return np.asarray(s.choices(), np.int64), targets, np.asarray(s.root_values(), np.float32), s.considered()

    def _deep_refine(self, roots: list, choices: np.ndarray, values: np.ndarray, considered: list,
                     actor, judge, rollout_actor) -> None:
        deep = self.cfg.deep
        assert deep is not None and self.deep_judge is not None
        deep_roots = []
        for i, g in enumerate(roots):
            if len(considered[i]) < 2:
                continue
            if g.phase == 0:
                placed = int(g.actual_points(0)) + int(g.actual_points(1))
                if placed >= deep.min_placed:
                    deep_roots.append(i)
            elif g.phase == 1 and deep.judge_roads:
                placed = int(g.actual_points(0)) + int(g.actual_points(1))
                if placed >= deep.min_placed:
                    deep_roots.append(i)
        if not deep_roots:
            return
        cands = []
        root_to_group = {i: grp for grp, i in enumerate(deep_roots)}
        for i in deep_roots:
            for ci, (mv, _) in enumerate(considered[i][:deep.top_k]):
                h = roots[i].copy()
                h.act_flat(int(mv))
                cands.append(dict(root=i, grp=root_to_group[i], ci=ci, move=int(mv), game=h,
                                  seat=roots[i].current_player_index, opp_expanded=False))
        # Complete setup for every candidate along the searched minimax line (optionally branching
        # the first opponent settlement across its top `opp_k` replies for true minimax rollout judging).
        while True:
            for c in cands:
                g = c["game"]
                while not g.over and g.phase in (0, 1) and len(g.legal_flat()) == 1:
                    g.act_flat(int(g.legal_flat()[0]))
            roads = [c for c in cands if not c["game"].over and c["game"].phase == 1]
            if roads:
                m = len(roads)
                self.p.ensure(m)
                b = self.p
                seats = [c["game"].current_player_index for c in roads]
                cpp.encode_fast_batch([c["game"] for c in roads], seats, b.tiles, b.nodes, b.edges,
                                      b.players, b.glob, b.mask, None, self.threads, self.observation)
                picks = self._policy(actor, m).argmax(-1)
                for c, mv in zip(roads, picks):
                    c["game"].act_flat(int(mv))
                continue
            setts = [c for c in cands if not c["game"].over and c["game"].phase == 0]
            if not setts:
                break
            sc, _, _, s_cons = self._static_search([c["game"].copy() for c in setts], actor, judge)
            new_cands = []
            for c, mv, cons in zip(setts, sc, s_cons):
                if deep.opp_k > 1 and not c["opp_expanded"] and c["game"].current_player_index != c["seat"] and len(cons) > 1:
                    c["opp_expanded"] = True
                    # Keep first reply in-place and spawn copies for replies 1 .. opp_k-1
                    first_mv = int(cons[0][0])
                    for alt_mv, _ in cons[1:deep.opp_k]:
                        h2 = c["game"].copy()
                        h2.act_flat(int(alt_mv))
                        new_cands.append(dict(root=c["root"], grp=c["grp"], ci=c["ci"], move=c["move"],
                                              game=h2, seat=c["seat"], opp_expanded=True))
                    c["game"].act_flat(first_mv)
                else:
                    c["game"].act_flat(int(mv))
            if new_cands:
                cands.extend(new_cands)

        # Batched shared-stream controlled rollouts in C++ across all candidate finished setups.
        j = self.deep_judge
        j.start([c["game"] for c in cands], [c["grp"] for c in cands], [c["seat"] for c in cands])
        while True:
            np_, nv = j.next()
            if np_ == 0 and nv == 0:
                break
            self.p.ensure(max(np_, 1))
            self.v.ensure(max(nv, 1))
            p, v = self.p, self.v
            j.encode(p.tiles, p.nodes, p.edges, p.players, p.glob, p.mask,
                     v.tiles, v.nodes, v.edges, v.players, v.glob, v.oracle)
            logp = self._policy(rollout_actor, np_) if np_ else np.zeros((1, self.spaces.size), np.float32)
            win = self._value(judge, nv) if nv else np.zeros(1, np.float32)
            j.feed(logp, win)

        S = deep.samples
        res = np.asarray(j.results(), dtype=np.float64).reshape(len(cands), S)
        # Group finished boards by (root, candidate_index ci), picking each candidate's minimax worst reply
        by_root_ci: dict[int, dict[int, list[int]]] = {}
        for idx, c in enumerate(cands):
            by_root_ci.setdefault(c["root"], {}).setdefault(c["ci"], []).append(idx)
        for i in deep_roots:
            ci_map = by_root_ci[i]
            cis = sorted(ci_map.keys())
            worst_idx = [min(ci_map[ci], key=lambda k: float(res[k].mean())) for ci in cis]
            means = [float(res[k].mean()) for k in worst_idx]
            if (deep.anchor_se > 0.0 or deep.anchor_margin > 0.0) and S > 1:
                best_pos = 0
                best_gain = 0.0
                base = res[worst_idx[0]]
                for pos in range(1, len(worst_idx)):
                    diff = res[worst_idx[pos]] - base
                    se = float(diff.std(ddof=1) / np.sqrt(S))
                    thresh = max(deep.anchor_margin, deep.anchor_se * se)
                    adj = float(diff.mean()) - thresh
                    if adj > best_gain:
                        best_gain = adj
                        best_pos = pos
            else:
                best_pos = int(np.argmax(means))
            best_move = cands[worst_idx[best_pos]]["move"]
            self.stats["deep_searches"] += 1
            if best_move != int(choices[i]):
                self.stats["deep_changed"] += 1
            choices[i] = best_move
            values[i] = float(np.clip(means[best_pos], 0.0, 1.0))

    def search(self, roots: list, actor, judge, *, main_actor=None):
        """For FastGames where a settlement is to be placed in setup: the chosen settlements (flat
        indices), the distribution over settlements for the policy to learn [n, actions], and each
        root's best value. `judge` gives the win estimate (the critic, or the actor itself)."""
        n = len(roots)
        if n == 0:
            return np.zeros(0, np.int64), np.zeros((0, self.spaces.size), np.float32), np.zeros(0, np.float32)
        if obs_version(actor) != self.observation or obs_version(judge) != self.observation:
            raise ValueError("the networks read a different observation format from the opening search")
        choices, targets, values, considered = self._static_search(roots, actor, judge)
        self.stats["searches"] += n
        if self.deep_judge is not None:
            rollout_actor = main_actor if main_actor is not None else actor
            self._deep_refine(roots, choices, values, considered, actor, judge, rollout_actor)
        return choices, targets, values
