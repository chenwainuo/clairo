"""A seat at a two-player table hosted elsewhere (e.g. Colonist.io 1v1).

The host holds the true game and is the referee; this module keeps a
cppanatron ``Game`` in step with what one seat can see, so a policy and a
search can act from it. The idea follows HexSet's observed game and
``hexset.seat.Seat``.

At a two-player table every resource movement is public: production, builds,
bank and player trades, discards, Monopoly and Invention are announced, and a
steal shows its card to both players, the only two involved. The one hidden
thing is the opponent's development cards (and the deck's order). The mirror
therefore holds one *consistent guess* of the opponent's hidden hand:

- the opponent's purchases draw a guessed card from the deck;
- when the opponent plays a card, the guess is corrected to include it;
- when this seat draws a card the guess had given the opponent, the guess
  gives the opponent a different card instead;
- the guess never gives the opponent enough victory point cards to have
  already won, since the host would have ended the game.

Everything a seat can see stays exact; only the guessed hand differs from the
host's. ``sample()`` deals fresh guesses for a search.

Rolls, this seat's own draws and every steal come from the host: pass them to
``play``. Nothing is drawn from the mirror's own RNG except the opponent's
guessed cards.
"""
from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Optional, Union

from . import _core
from ._core import Action, ActionType, Color, DevelopmentCard, Game, Resource

__all__ = ["Mirror", "layout_of"]

Coordinate = tuple[int, int, int]
Dice = Union[int, tuple[int, int]]

_PLAYS = {
    ActionType.PLAY_KNIGHT_CARD: DevelopmentCard.KNIGHT,
    ActionType.PLAY_YEAR_OF_PLENTY: DevelopmentCard.YEAR_OF_PLENTY,
    ActionType.PLAY_MONOPOLY: DevelopmentCard.MONOPOLY,
    ActionType.PLAY_ROAD_BUILDING: DevelopmentCard.ROAD_BUILDING,
}
_CARDS = list(DevelopmentCard.__members__.values())
_VP = DevelopmentCard.VICTORY_POINT


def layout_of(game: Game) -> tuple[dict, dict]:
    """``(land, ports)`` of a game's board, as ``Game.from_layout`` takes them."""
    land, ports = {}, {}
    for coordinate, tile in game.board.map.tiles.items():
        if tile.kind == _core.TileKind.LAND:
            land[tuple(coordinate)] = (tile.resource, tile.number)
        elif tile.kind == _core.TileKind.PORT:
            ports[tuple(coordinate)] = tile.resource
    return land, ports


def _dice(dice: Dice) -> tuple[int, int]:
    if isinstance(dice, int):
        if not 2 <= dice <= 12:
            raise ValueError("a dice total is 2..12")
        first = max(1, dice - 6)
        return first, dice - first
    return tuple(dice)


class Mirror:
    """One seat's view of a two-player game hosted elsewhere.

    ``land``/``ports`` are the host's board (see ``Game.from_layout``);
    ``seat`` is this seat's index in turn order (0 places first). Rule
    options are ``Game``'s; for Colonist 1v1 pass ``vps_to_win=15,
    discard_limit=9, friendly_robber=True, balanced_dice=True,
    official_rules=True``.
    """

    def __init__(
        self,
        land: Mapping[Coordinate, tuple[Optional[Resource], Optional[int]]],
        ports: Mapping[Coordinate, Optional[Resource]],
        seat: int,
        *,
        seed: int = 0,
        **rules,
    ) -> None:
        if seat not in (0, 1):
            raise ValueError("a two-player table has seats 0 and 1")
        self.game = Game.from_layout(2, dict(land), dict(ports), seed=seed, **rules)
        self.me: Color = self.game.colors[seat]
        self.opponent: Color = self.game.colors[1 - seat]
        self._rng = random.Random(seed)

    # --- what this seat sees -------------------------------------------------

    @property
    def to_move(self) -> Color:
        """The seat the game is waiting on."""
        return self.game.current_color

    @property
    def my_turn(self) -> bool:
        return self.game.current_color == self.me

    def legal_actions(self) -> list[Action]:
        """This seat's legal actions, or [] while the host waits on the opponent."""
        return list(self.game.playable_actions) if self.my_turn else []

    # --- the host's events ---------------------------------------------------

    def play(
        self,
        action: Action,
        *,
        dice: Optional[Dice] = None,
        drawn: Optional[DevelopmentCard] = None,
        stolen: Optional[Resource] = None,
    ) -> None:
        """Apply one action the host executed, by either seat.

        ``dice`` (a total or two faces) is required for a roll; ``drawn`` for
        this seat's own development-card purchase (omit it for the opponent's,
        which stays hidden); ``stolen`` for a robber move that robs a player.
        """
        kind = action.action_type
        actor = action.color
        forced = {}
        if kind == ActionType.ROLL:
            if dice is None:
                raise ValueError("a roll needs the host's dice")
            forced["dice"] = _dice(dice)
        elif kind == ActionType.BUY_DEVELOPMENT_CARD:
            if actor == self.me:
                if drawn is None:
                    raise ValueError("this seat's purchase needs the card it drew")
                self._free_for_me(drawn)
                forced["development_card"] = drawn
            elif drawn is not None:
                raise ValueError("the opponent's card is hidden; do not pass it")
            else:
                forced["development_card"] = self._guess_draw()
        elif kind == ActionType.MOVE_ROBBER:
            _, victim = action.value
            if victim is not None:
                if stolen is None:
                    raise ValueError("a robbery needs the card the host moved")
                forced["stolen_resource"] = stolen
        elif kind in _PLAYS and actor == self.opponent:
            self._reveal(_PLAYS[kind])

        try:
            self.game.execute(action, **forced)
        except ValueError as error:
            raise ValueError(
                f"the host's {action} is not legal in the mirror: {error}") from error
        self._cap_hidden_points()

    def discard(self, color: Color, cards: Sequence[int]) -> None:
        """A whole discard (counts in Resource order), one card at a time."""
        resources = list(Resource.__members__.values())
        for index, count in enumerate(cards):
            for _ in range(count):
                self.play(Action(color, ActionType.DISCARD_RESOURCE, resources[index]))

    def trade(self, gave: Mapping[Color, Sequence[int]]) -> None:
        """A player trade the host executed: what each side gave (Resource order).

        Use this when the host reports only the exchange; a host that reports
        the offer and answers can replay them through ``play`` instead.
        """
        if set(gave) != {self.me, self.opponent}:
            raise ValueError("a trade names what both seats gave")
        a, b = self.me, self.opponent
        hand_a = list(self.game.player(a).resources)
        hand_b = list(self.game.player(b).resources)
        for i in range(5):
            hand_a[i] += gave[b][i] - gave[a][i]
            hand_b[i] += gave[a][i] - gave[b][i]
        if min(hand_a + hand_b) < 0:
            raise ValueError("a trade gives away cards the mirror does not hold")
        self.game.set_resources(a, tuple(hand_a))
        self.game.set_resources(b, tuple(hand_b))

    # --- searching from what this seat knows ---------------------------------

    def sample(self, seed: int, tries: int = 200) -> Game:
        """A copy with the opponent's hidden cards dealt afresh from the unseen
        ones, consistent with everything public (including that the opponent
        has not already won)."""
        rng = random.Random(seed)
        unseen = self._unseen()
        held = sum(self.game.player(self.opponent).development_cards)
        cap = self._vp_cap()
        for attempt in range(tries):
            pool = [card for card, n in unseen.items() for _ in range(n)]
            hand = rng.sample(pool, held)
            if hand.count(_VP) <= cap:
                break
        else:
            hand = self._capped_hand(unseen, held, cap)
        counts = tuple(hand.count(card) for card in _CARDS)
        world = self.game.copy()
        world.determinize_development_cards(self.opponent, counts, rng.getrandbits(64))
        return world

    # --- the guessed hand ----------------------------------------------------

    def _unseen(self) -> dict:
        """Cards this seat has not seen: the deck plus the opponent's hand."""
        out = {card: 0 for card in _CARDS}
        for card in self.game.development_deck:
            out[card] += 1
        for card, n in zip(_CARDS, self.game.player(self.opponent).development_cards):
            out[card] += n
        return out

    def _vp_cap(self) -> int:
        """Most VP cards the opponent can hold without having already won."""
        public = self.game.player(self.opponent).victory_points
        return max(0, self.game.vps_to_win - 1 - public)

    def _capped_hand(self, unseen: dict, held: int, cap: int) -> list:
        non_vp = [c for c, n in unseen.items() if c != _VP for _ in range(n)]
        vps = min(cap, unseen[_VP], held)
        need = held - vps
        if need > len(non_vp):
            raise RuntimeError("no hidden hand fits what is public")
        return self._rng.sample(non_vp, need) + [_VP] * vps

    def _held(self, color: Color) -> dict:
        return dict(zip(_CARDS, self.game.player(color).development_cards))

    def _guess_draw(self) -> DevelopmentCard:
        """The opponent's hidden purchase: a guessed card from the deck."""
        deck = list(self.game.development_deck)
        if not deck:
            raise ValueError("the deck is empty")
        held_vp = self._held(self.opponent)[_VP]
        choices = deck if held_vp + 1 <= self._vp_cap() else [c for c in deck if c != _VP] or deck
        return self._rng.choice(choices)

    def _free_for_me(self, card: DevelopmentCard) -> None:
        """This seat drew ``card``: if the guess put the deck's last one in the
        opponent's hand, give the opponent another card instead."""
        if card in self.game.development_deck:
            return
        if self._held(self.opponent)[card] == 0:
            raise ValueError(f"the host's {card} is neither in the deck nor hidden")
        others = [c for c in self.game.development_deck if c != card]
        if not others:
            raise ValueError("no other card to give the opponent")
        take = self._rng.choice([c for c in others if c != _VP] or others)
        self.game.swap_development_card(self.opponent, card, take)

    def _reveal(self, card: DevelopmentCard) -> None:
        """The opponent plays ``card``: make the guess hold it, playable now."""
        held = self._held(self.opponent)
        if held[card] == 0:
            if card not in self.game.development_deck:
                raise ValueError(f"the opponent cannot hold a {card}: none are unseen")
            give = [c for c, n in held.items() if n > 0 and c != card]
            if not give:
                raise ValueError("the opponent holds no hidden card to reveal")
            give.sort(key=lambda c: c == _VP)  # keep guessed VP cards last
            self.game.swap_development_card(self.opponent, give[0], card)
        self.game.mark_development_card_playable(self.opponent, card)

    def _cap_hidden_points(self) -> None:
        """While the host plays on, the opponent has not reached the target."""
        while self._held(self.opponent)[_VP] > self._vp_cap():
            non_vp = [c for c in self.game.development_deck if c != _VP]
            if not non_vp:
                break
            self.game.swap_development_card(self.opponent, _VP, self._rng.choice(non_vp))
