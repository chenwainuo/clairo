"""Clairo player runtime: loads the neural network (plus opening network),
opening search for setup placements, and whole-turn plan-and-reply search.

    bot = Bot("weights/ema_12000.pt")
    action, info = bot.choose(game)
"""
from __future__ import annotations

import re
from pathlib import Path

import torch

import cppanatron as cpp

from .deep_search import DeepConfig, DeepSearcher
from .fast_search import _Buffers
from .model import load_actor
from .opening import OpeningConfig, OpeningSearcher
from .spaces import build_spaces, obs_version

DEFAULT_SEARCH = "light,guess=0"
HALF_WIDTH = "light,topk=4,beam=16,reply_plans=4,reply_beam=4,reply_topk=2,guess=0"
OPENING = (20, 6, 6, 4)
SETTLEMENT, ROAD = 0, 1          # the fast engine's setup phases


def sibling_opener(checkpoint: str | Path) -> str | None:
    """The opener saved beside an ema_/model_ checkpoint, if the run trained one."""
    path = Path(checkpoint)
    for marker, opener in (("ema_", "ema_opener"), ("model_", "opener")):
        match = re.match(rf"^(.*?){marker}(\d+)$", path.stem)
        if not match:
            continue
        candidate = path.with_name(f"{match.group(1)}{opener}_{match.group(2)}.pt")
        if candidate.exists():
            return str(candidate.resolve())
    return None


class Bot:
    def __init__(self, checkpoint, *, search: str = DEFAULT_SEARCH, opening: tuple | None = OPENING,
                 device: str = "cpu", seed: int = 0, nets=None, opener=None) -> None:
        self.spaces = build_spaces()
        st = None
        if nets is None:
            st = torch.load(checkpoint, map_location="cpu", weights_only=False) if isinstance(checkpoint, (str, Path)) else checkpoint
            try:
                nets = load_actor(st, self.spaces), load_actor(st, self.spaces, critic=True)
            except KeyError:
                # Single-network checkpoints carry only the actor; share one instance so TreeSearcher uses joint passes.
                actor = load_actor(st, self.spaces)
                nets = actor, actor
        self.actor, self.critic = (n.to(device).eval() for n in nets)
        self.device, self.seed = device, seed
        self.version = obs_version(self.actor)
        self._bf16 = str(device).startswith("cuda") and torch.cuda.is_available()
        if self._bf16:
            self.actor.bf16_ok = True
            self.critic.bf16_ok = True

        if isinstance(opener, str) and opener.strip().lower() in ("none", "off", "-"):
            opening_src = None
        elif opener is False:
            opening_src = None
        elif opener:
            opening_src = opener
        elif isinstance(st, dict) and ("ema_opener" in st or "opener" in st):
            opening_src = st.get("ema_opener", st.get("opener"))
        elif isinstance(checkpoint, (str, Path)):
            opening_src = sibling_opener(checkpoint)
        else:
            opening_src = None

        self.opening_net = ((load_actor(torch.load(opening_src, map_location="cpu", weights_only=False)
                                        if isinstance(opening_src, (str, Path)) else opening_src, self.spaces)
                             .to(device).eval()) if opening_src is not None else None)
        if self.opening_net is not None and self._bf16:
            self.opening_net.bf16_ok = True
        if self.opening_net is not None and obs_version(self.opening_net) != self.version:
            raise ValueError("the opening network reads a different observation format")

        head = search.strip().split(",", 1)[0].strip().lower()
        if head in ("none", "bare", "off", "instant"):
            self.searcher = None
        else:
            cfg = DeepConfig.parse(search)
            if "guess=" not in search:
                cfg.guess = False
            self.searcher = DeepSearcher(self.actor, self.critic, self.spaces, cfg, device=device, seed=seed)

        self.open_roads = opening[4] if (opening and len(opening) > 4) else 1
        self.opener = (OpeningSearcher(
            self.spaces,
            OpeningConfig(root=opening[0], replies=tuple(opening[1:4]), temperature=0.0,
                          mover_view=False, roads=self.open_roads),
            device=device, seed=seed, observation=self.version,
        ) if opening else None)
        self.buf = _Buffers(self.spaces.size, self.version)

    @torch.no_grad()
    def _network(self, fast, net=None) -> tuple[int, float]:
        """The network's own best move and win estimate."""
        b = self.buf
        b.ensure(1)
        fast.encode(fast.current_player_index, b.tiles[0], b.nodes[0], b.edges[0], b.players[0], b.glob[0], b.mask[0],
                    self.version)
        x = {k: torch.as_tensor(getattr(b, k)[:1], device=self.device) for k in ("tiles", "nodes", "edges", "players", "glob")}
        out = (net or self.actor)(**x, mask=torch.as_tensor(b.mask[:1], device=self.device).bool())
        return int(out[0].argmax(-1)), float(torch.sigmoid(out[2])[0])

    def choose(self, game, *, progress=None) -> tuple:
        """The move for the seat to move in `game`, and how it was found: (Action, {"how", "win"})."""
        self.seed += 1
        fast = cpp.FastGame(game, self.seed)
        legal = [int(a) for a in fast.legal_flat()]
        if not legal:
            raise ValueError("no legal move: the game is over or waits on chance")
        in_setup = fast.phase in (SETTLEMENT, ROAD)
        placer = self.opening_net if (in_setup and self.opening_net is not None) else self.actor
        actor_move, estimate = self._network(fast, self.actor)
        plain = self._network(fast, placer)[0] if placer is not self.actor else actor_move
        if len(legal) == 1:
            flat, how, win = legal[0], "forced", estimate
        elif self.opener is not None and (fast.phase == SETTLEMENT or (fast.phase == ROAD and self.open_roads > 1)):
            self.opener.progress_cb = progress
            self.opener._placed_hint = len(game.player(0).settlements) + len(game.player(1).settlements)
            try:
                picks, _, values = self.opener.search([fast], placer, self.critic)
            finally:
                self.opener.progress_cb = None
                self.opener._placed_hint = None
            flat, how, win = int(picks[0]), "opening search", float(values[0])
        elif in_setup or self.searcher is None:
            flat = plain
            how = "opener" if (in_setup and self.opening_net is not None) else "network"
            win = estimate
        else:
            if hasattr(self.searcher, "progress_cb"):
                self.searcher.progress_cb = progress
            try:
                flat = int(self.searcher.choose_fast([fast])[0])
            finally:
                if hasattr(self.searcher, "progress_cb"):
                    self.searcher.progress_cb = None
            how, win = "search", float(self.searcher.root_values[0])
        if progress is not None:
            progress(1.0)
        if flat not in legal:
            raise RuntimeError(f"the search chose an illegal move ({flat})")
        return self.spaces.space.decode(flat, game), dict(how=how, win=win, network_agrees=flat == plain)
