"""Strictly paired 1v1 Colonist-rules (15 VP) head-to-head benchmark between two Clairo checkpoints.

Usage (bare / zero search):
    python bench_mutant.py --a weights/ema_12000_mutant.pt --b weights/ema_12000.pt --pairs 100

Usage (matched whole-turn search):
    python bench_mutant.py --a weights/ema_12000_mutant.pt --b weights/ema_12000.pt --search "light,depth=8,beam=16,topk=6,reply_plans=0,win_reach=3,guess=0" --pairs 50
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

import cppanatron as cpp
from catanbot.deep_search import DeepConfig, DeepSearcher
from catanbot.fast_search import _Buffers
from catanbot.model import load_actor
from catanbot.net import ValueOnly
from catanbot.opening import OpeningConfig, OpeningSearcher
from catanbot.player import ROAD, SETTLEMENT, sibling_opener
from catanbot.spaces import build_spaces, obs_version
from catanbot.web.server import DEFAULT_OPENING, V53_FAST_SEARCH, V53_SEARCH


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Side:
    def __init__(self, checkpoint: str, *, opener: str = "weights/ema_opener_12000.pt",
                 search: str = "none", opening: str = "", device: str = "cpu", seed: int = 0, threads: int = 4):
        self.spaces = build_spaces()
        self.device = device
        self.actor = load_actor(checkpoint, self.spaces).to(device).eval()
        self.version = obs_version(self.actor)
        self.use_bf16 = device.startswith("cuda") and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        if self.use_bf16:
            self.actor.bf16_ok = True
            try:
                c_fwd = torch.compile(self.actor, dynamic=True)
                self.actor._compiled_fwd = lambda *a, **kw: c_fwd(*a, **kw)
                if hasattr(self.actor, "value_only"):
                    c_val = torch.compile(ValueOnly(self.actor), dynamic=True)
                    self.actor._compiled_val = lambda *a, **kw: c_val(*a, **kw)
            except Exception:
                pass

        self.opening_net = None
        if opener == "auto":
            sib = sibling_opener(checkpoint)
            if sib:
                self.opening_net = load_actor(sib, self.spaces).to(device).eval()
        elif opener and opener.lower() not in ("none", "off", "-") and Path(opener).exists():
            self.opening_net = load_actor(opener, self.spaces).to(device).eval()
        if self.opening_net is not None and self.use_bf16:
            self.opening_net.bf16_ok = True

        head = (search or "none").strip().split(",", 1)[0].strip().lower()
        if head in ("none", "bare", "off", "instant", ""):
            self.searcher = None
        else:
            s_str = V53_SEARCH if search == "v53" else (V53_FAST_SEARCH if search == "v53_fast" else search)
            cfg = DeepConfig.parse(s_str)
            if "guess=" not in s_str:
                cfg.guess = False
            cfg.threads = threads
            self.searcher = DeepSearcher(self.actor, self.actor, self.spaces, cfg, device=device, seed=seed)

        open_str = DEFAULT_OPENING if opening == "v53" else opening
        ocfg = OpeningConfig.parse(open_str) if open_str else None
        self.open_roads = ocfg.roads if ocfg else 1
        self.opener_searcher = (
            OpeningSearcher(self.spaces, ocfg, device=device, seed=seed, threads=threads, observation=self.version)
            if ocfg else None
        )
        self.buf = _Buffers(self.spaces.size, self.version)
        self.threads = threads

    @torch.no_grad()
    def _net_argmax(self, games: list[cpp.FastGame], net: torch.nn.Module) -> list[int]:
        n = len(games)
        b = self.buf
        b.ensure(n)
        seats = [g.current_player_index for g in games]
        cpp.encode_fast_batch(
            games, seats, b.tiles[:n], b.nodes[:n], b.edges[:n],
            b.players[:n], b.glob[:n], b.mask[:n], None, self.threads, self.version,
        )
        x = {k: torch.as_tensor(getattr(b, k)[:n], device=self.device) for k in ("tiles", "nodes", "edges", "players", "glob")}
        mask = torch.as_tensor(b.mask[:n], device=self.device).bool()
        if self.use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = net(**x, mask=mask)[0]
        else:
            logits = net(**x, mask=mask)[0]
        return logits.argmax(-1).tolist()

    @torch.no_grad()
    def choose_batch(self, games: list[cpp.FastGame]) -> list[int]:
        out = [0] * len(games)
        os_i, on_i, ms_i, mn_i = [], [], [], []
        for i, g in enumerate(games):
            legal = g.legal_flat()
            if len(legal) == 1:
                out[i] = int(legal[0])
                continue
            in_setup = g.phase in (SETTLEMENT, ROAD)
            if self.opener_searcher is not None and (g.phase == SETTLEMENT or (g.phase == ROAD and self.open_roads > 1)):
                os_i.append(i)
            elif in_setup:
                (on_i if self.opening_net is not None else mn_i).append(i)
            elif self.searcher is not None:
                ms_i.append(i)
            else:
                mn_i.append(i)
        if os_i:
            placer = self.opening_net if self.opening_net is not None else self.actor
            picks, _, _ = self.opener_searcher.search([games[i] for i in os_i], placer, self.actor)
            for i, p in zip(os_i, picks):
                out[i] = int(p)
        if on_i:
            for i, p in zip(on_i, self._net_argmax([games[i] for i in on_i], self.opening_net)):
                out[i] = p
        if mn_i:
            for i, p in zip(mn_i, self._net_argmax([games[i] for i in mn_i], self.actor)):
                out[i] = p
        if ms_i:
            for i, p in zip(ms_i, self.searcher.choose_fast([games[i] for i in ms_i])):
                out[i] = int(p)
        return out


def main():
    ap = argparse.ArgumentParser(description="Strictly paired 1v1 Catan benchmark between two checkpoints")
    ap.add_argument("--a", default="weights/ema_12000_mutant.pt", help="Challenger checkpoint")
    ap.add_argument("--b", default="weights/ema_12000.pt", help="Baseline checkpoint")
    ap.add_argument("--opener", default="weights/ema_opener_12000.pt")
    ap.add_argument("--search", default="none", help="'none', 'v53', 'v53_fast', or DeepConfig string")
    ap.add_argument("--opening", default="", help="'', 'v53', or OpeningConfig string")
    ap.add_argument("--pairs", type=int, default=100, help="Number of paired boards (total games = 2 * pairs)")
    ap.add_argument("--seed", type=int, default=7000000)
    ap.add_argument("--batch-pairs", type=int, default=32)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    print(f"Benchmarking A={args.a} vs B={args.b} | search={args.search!r} | {args.pairs*2} paired games on {args.device}", flush=True)
    side_a = Side(args.a, opener=args.opener, search=args.search, opening=args.opening, device=args.device, seed=1, threads=args.threads)
    side_b = Side(args.b, opener=args.opener, search=args.search, opening=args.opening, device=args.device, seed=2, threads=args.threads)

    t0 = time.time()
    pair_wins = np.zeros((args.pairs, 2), dtype=np.float32)
    vp_margins, turns_list = [], []

    for p0 in range(0, args.pairs, args.batch_pairs):
        p1 = min(args.pairs, p0 + args.batch_pairs)
        games, a_seats, meta = [], [], []
        for k in range(p1 - p0):
            seed = args.seed + p0 + k
            games.extend([cpp.FastGame(seed), cpp.FastGame(seed)])
            a_seats.extend([0, 1])
            meta.extend([(p0 + k, 0), (p0 + k, 1)])
        active = list(range(len(games)))
        while active:
            a_idx, b_idx, nxt = [], [], []
            for i in active:
                g = games[i]
                if g.over or g.num_turns >= 400:
                    continue
                nxt.append(i)
                (a_idx if g.current_player_index == a_seats[i] else b_idx).append(i)
            if not nxt:
                break
            if a_idx:
                for i, act in zip(a_idx, side_a.choose_batch([games[j] for j in a_idx])):
                    games[i].step_flat(act)
            if b_idx:
                for i, act in zip(b_idx, side_b.choose_batch([games[j] for j in b_idx])):
                    games[i].step_flat(act)
            active = [i for i in nxt if not games[i].over and games[i].num_turns < 400]
        for i, g in enumerate(games):
            pidx, a_seat = meta[i]
            pair_wins[pidx, a_seat] = 1.0 if g.winner == a_seat else (0.5 if g.winner < 0 else 0.0)
            vp_margins.append(g.actual_points(a_seat) - g.actual_points(1 - a_seat))
            turns_list.append(g.num_turns)
        print(f"[{p1*2:4d}/{args.pairs*2}] A win rate: {pair_wins[:p1].mean()*100:5.2f}% ({time.time()-t0:.1f}s)", flush=True)

    scores = pair_wins.mean(axis=1)
    wr = float(scores.mean())
    se = float(scores.std(ddof=1) / math.sqrt(args.pairs)) if args.pairs > 1 else 0.0
    z = (wr - 0.5) / se if se > 0 else 0.0
    print(
        f"RESULT: A={wr*100:.2f}% +/- {se*100:.2f}% (z={z:+.2f}) | "
        f"S0={pair_wins[:,0].mean()*100:.1f}% S1={pair_wins[:,1].mean()*100:.1f}% | "
        f"pairs 2-0:{int((scores==1).sum())} 1-1:{int((scores==0.5).sum())} 0-2:{int((scores==0).sum())} | "
        f"VP margin={float(np.mean(vp_margins)):+.2f} | turns={float(np.mean(turns_list)):.1f} | {time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
