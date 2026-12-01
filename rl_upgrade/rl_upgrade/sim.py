"""Fast, direct-to-engine simulation layer.

Everything in ``rl_upgrade`` talks to :class:`jackdaw.core.game.Game` directly
instead of going through ``BalatroEnvironment``.  That matters for search: the
environment re-encodes an observation and rebuilds masks on every step, while
the bare engine gives us

* ``Game.clone()``            ~2 us      (search branching)
* ``Game.step()``             ~13 us     (one action)
* ``Game.preview_play()``     ~18 us     (exact score of a candidate hand)
* ``encode_observation()``    ~3 us      (235-dim global + entity rows)
* ``Game.to_dict()``          ~1.0 ms    (canonical snapshot, includes RNG)
* ``Game.replace_state()``    ~1.2 ms    (restore an edited snapshot)

The one expensive read is ``Game.deck`` (~0.7 ms, it materialises 52
``CardView`` objects), so :class:`Run` tracks deck composition incrementally:
it is read exactly once per round and then updated from the cards that leave
the deck, which is cheap and exact for a normal round.

A *run* is 8 antes of 3 blinds (small, big, boss).  We stop the run the moment
the ante-8 boss is cleared, so a run is ``won`` iff ``ante == 8 and
round % 3 == 2`` was cleared.  (The engine's own ``G.GAME.won`` flag is also
set when that boss *beats you*, so it cannot be used on its own.)
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Iterable, Sequence

from jackdaw.core.game import Game, IllegalActionError
from jackdaw.engine.actions import (
    BuyCard,
    Discard,
    GamePhase,
    PickPackCard,
    PlayHand,
    SellCard,
)
from jackdaw.env import ActionMask, get_action_mask

WIN_ANTE = 8
RED_DECK = "b_red"
WHITE_STAKE = 1


#: Key for the run bookkeeping inside `Run.snapshot()`.  The engine's own state
#: dict also contains a "game" key, so the wrapper needs a name it cannot
#: collide with.
_SNAPSHOT_RUN_KEY = "_run_state"


def is_run_win(bosses_cleared: int) -> bool:
    """A run is won once all ``WIN_ANTE`` bosses have been cleared.

    Deliberately independent of ``Game.round`` and of ``Game.ante``.  The round
    number only equals 24 (the ante-8 boss) when every blind is played, so
    skipping blinds shifted it and recorded genuine ante-8 clears as losses;
    and the engine's ``ante`` counter does not agree with the blind on the
    table (it read 7 while the ante-8 boss was being fought).  There is exactly
    one boss per ante and bosses cannot be skipped, so counting boss clears is
    the one signal that survives both.
    """
    return int(bosses_cleared) >= WIN_ANTE

_PHASE = {
    "blind_select": GamePhase.BLIND_SELECT,
    "selecting_hand": GamePhase.SELECTING_HAND,
    "round_eval": GamePhase.ROUND_EVAL,
    "shop": GamePhase.SHOP,
    "pack_opening": GamePhase.PACK_OPENING,
    "game_over": GamePhase.GAME_OVER,
}

RANK_CHIPS: dict[str, int] = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9,
    "10": 10, "Jack": 10, "Queen": 10, "King": 10, "Ace": 11,
}
RANKS: tuple[str, ...] = ("2", "3", "4", "5", "6", "7", "8", "9", "10", "Jack", "Queen", "King", "Ace")
SUITS: tuple[str, ...] = ("Spades", "Hearts", "Clubs", "Diamonds")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def new_game(seed: str | int, back: str = RED_DECK, stake: int = WHITE_STAKE) -> Game:
    """A fresh Red Deck / White Stake run at the blind-select screen."""
    return Game.new(back=back, stake=stake, seed=str(seed))


def phase_of(game: Game) -> str:
    return game.phase.value


def mask_of(game: Game) -> ActionMask:
    return get_action_mask(game)


def hand_combos(n_cards: int, max_cards: int = 5) -> list[tuple[int, ...]]:
    """Every 1..5 card selection out of ``n_cards`` (218 for a full hand)."""
    out: list[tuple[int, ...]] = []
    for k in range(1, min(max_cards, n_cards) + 1):
        out.extend(combinations(range(n_cards), k))
    return out  # type: ignore[return-value]


@dataclass(frozen=True)
class PlayOption:
    combo: tuple[int, ...]
    score: float
    hand_type: str

    @property
    def valid(self) -> bool:
        return bool(self.combo)


def best_play(
    game: Game,
    forced: int | None = None,
    min_cards: int = 1,
    max_cards: int = 5,
) -> PlayOption:
    """Highest-scoring 1..5 card play, using the engine's exact scoring.

    ``forced`` (Cerulean Bell's highlighted card) is prepended to every
    candidate, because the rules refuse a selection that omits it.
    """
    n = len(game.hand)
    if n == 0:
        return PlayOption((), 0.0, "")
    best = PlayOption((0,), -1.0, "")
    for k in range(1, min(max_cards, n) + 1):
        for combo in combinations(range(n), k):
            if forced is not None and forced not in combo:
                continue
            try:
                sc = game.preview_play(combo)
            except IllegalActionError:
                continue
            if sc.total > best.score:
                best = PlayOption(combo, float(sc.total), sc.hand_type)
    if best.score < 0:
        # Every multi-card selection was refused; fall back to a single card.
        combo = (forced if forced is not None else 0,)
        try:
            sc = game.preview_play(combo)
            return PlayOption(combo, float(sc.total), sc.hand_type)
        except IllegalActionError:
            return PlayOption(combo, 0.0, "")
    return best


def score_play(game: Game, combo: Sequence[int]) -> float:
    try:
        return float(game.preview_play(tuple(combo)).total)
    except IllegalActionError:
        return -1.0


def card_usefulness(card: Any) -> float:
    """Cheap 'how much do I want to keep this' score used for discard shortlists."""
    v = float(RANK_CHIPS.get(getattr(card, "rank", ""), 0))
    if getattr(card, "edition", None):
        v += 25.0
    if getattr(card, "seal", None):
        v += 12.0
    if getattr(card, "key", "c_base") not in ("c_base", "", None):
        # Enhanced / stone / steel / gold / wild / glass / lucky cards
        v += 15.0
    if getattr(card, "debuff", False):
        v -= 8.0
    return v


def choose_discard_indices(
    game: Game,
    keep: Iterable[int] = (),
    forced: int | None = None,
    limit: int = 5,
) -> tuple[int, ...]:
    """Discard the least useful cards that are not part of the kept play."""
    n = len(game.hand)
    keep_set = set(keep)
    cands = [i for i in range(n) if i not in keep_set]
    if not cands:
        cands = list(range(n))
    cands.sort(key=lambda i: (card_usefulness(game.hand[i]), i))
    picks = cands[:limit]
    if forced is not None and forced not in picks:
        picks = [forced] + [i for i in picks if i != forced][: max(0, limit - 1)]
    if not picks:
        return ()
    return tuple(sorted(picks))


# ---------------------------------------------------------------------------
# Round / run driven directly on the engine
# ---------------------------------------------------------------------------


@dataclass
class RoundOutcome:
    cleared: bool
    hands_left: int
    discards_left: int
    steps: int
    final_score: float = 0.0
    lost_hand_index: int | None = None

    @property
    def margin(self) -> float:
        return float(self.hands_left)


def shortlist_combos(hand: Sequence[Any], forced: int | None = None) -> list[tuple[int, ...]]:
    """~15 promising card selections instead of all 218.

    Covers flush, straight, trips/quads, full house, two pair, big high-card
    hands and the best single, so a rollout policy stays within a few percent
    of the exact best for a fraction of the cost (~0.25 ms vs ~4 ms).
    """
    n = len(hand)
    if n == 0:
        return []
    out: set[tuple[int, ...]] = {(i,) for i in range(n)}
    by_rank: dict[str, list[int]] = {}
    by_suit: dict[str, list[int]] = {}
    for i, c in enumerate(hand):
        by_rank.setdefault(c.rank, []).append(i)
        by_suit.setdefault(c.suit, []).append(i)

    for idx in by_rank.values():
        for k in range(2, min(5, len(idx)) + 1):
            for cb in combinations(idx, k):
                out.add(tuple(sorted(cb)))

    groups = sorted(by_rank.values(), key=len, reverse=True)
    pairs = [g for g in groups if len(g) >= 2]
    for a, b in combinations(pairs[:4], 2):
        # The actual 4-card two pair (this used to add only a 2-card combo,
        # which made the rollout policy miss two pair on most hands).
        out.add(tuple(sorted(tuple(a[:2]) + tuple(b[:2]))))
        for x in a:
            for y in b:
                if x != y:
                    out.add(tuple(sorted((x, y))))
    trips = [g for g in groups if len(g) >= 3]
    for t in trips[:2]:
        for p in pairs[:3]:
            if set(t) & set(p):
                continue
            out.add(tuple(sorted(tuple(t[:3]) + tuple(p[:2]))))

    for idx in by_suit.values():
        if len(idx) >= 5:
            top = sorted(idx, key=lambda i: card_usefulness(hand[i]), reverse=True)[:6]
            for cb in combinations(top, 5):
                out.add(tuple(sorted(cb)))

    rank_pos = {r: i for i, r in enumerate(RANKS)}
    windows = [list(range(s, s + 5)) for s in range(8)]
    windows.append([12, 0, 1, 2, 3])  # A-2-3-4-5
    for win in windows:
        picks: list[int] = []
        for r in win:
            cards = [i for i in range(n) if rank_pos.get(hand[i].rank) == r]
            if not cards:
                picks = []
                break
            picks.append(max(cards, key=lambda i: card_usefulness(hand[i])))
        if picks and len(set(picks)) == 5:
            out.add(tuple(sorted(picks)))

    top = sorted(range(n), key=lambda i: card_usefulness(hand[i]), reverse=True)[:6]
    for k in (3, 4, 5):
        for cb in combinations(top, k):
            out.add(tuple(sorted(cb)))

    if forced is not None:
        out = {c for c in out if forced in c}
        out.add((forced,))
    return sorted(out)


def quick_best_play(game: Game, forced: int | None = None) -> PlayOption:
    """Best play over the ~15-combo shortlist; the rollout policy's scorer."""
    hand = game.hand
    if not hand:
        return PlayOption((), 0.0, "")
    best = PlayOption((), -1.0, "")
    for combo in shortlist_combos(hand, forced):
        if forced is not None and forced not in combo:
            continue
        try:
            sc = game.preview_play(combo)
        except IllegalActionError:
            continue
        if sc.total > best.score:
            best = PlayOption(combo, float(sc.total), sc.hand_type)
    if best.score < 0:
        combo = (forced if forced is not None else 0,)
        try:
            return PlayOption(combo, float(game.preview_play(combo).total), "")
        except IllegalActionError:
            return PlayOption(combo, 0.0, "")
    return best


def play_round(
    game: Game,
    allow_discards: bool = True,
    max_steps: int = 40,
    forced: int | None = None,
    policy: Any = None,
) -> RoundOutcome:
    """Finish the current round with the cheap greedy policy.

    Plays the highest-scoring hand; when that will not clear the blind and a
    discard is available, throws away the least useful non-scoring cards first
    (the same rule the repo's scripted agent uses, minus its logging).

    Mutates ``game``.  Stops at ROUND_EVAL (cleared) or GAME_OVER (lost).
    """
    steps = 0
    lost_hand = None
    chooser = policy or quick_best_play
    while phase_of(game) == "selecting_hand" and steps < max_steps:
        mask = mask_of(game)
        f = mask.forced_card if forced is None else forced
        remaining = float(game.blind.chips) - float(game.chips)
        option = chooser(game, f)
        no_discards = (not allow_discards) or game.discards_left <= 0
        if option.score >= remaining or game.hands_left <= 1 or no_discards:
            lost_hand = int(game.hands_left) - 1
            game.step(PlayHand(card_indices=option.combo))
        else:
            disc = choose_discard_indices(game, keep=option.combo, forced=f)
            if not disc:
                lost_hand = int(game.hands_left) - 1
                game.step(PlayHand(card_indices=option.combo))
            else:
                game.step(Discard(card_indices=disc))
        steps += 1
    cleared = phase_of(game) == "round_eval"
    return RoundOutcome(
        cleared=cleared,
        hands_left=int(game.hands_left),
        discards_left=int(game.discards_left),
        steps=steps,
        final_score=float(game.chips),
        lost_hand_index=None if cleared else lost_hand,
    )


class Run:
    """A live run plus the bookkeeping the RL layer needs.

    ``Run`` owns a ``Game``.  Use :meth:`clone` for search branches and
    :meth:`snapshot` / :meth:`from_snapshot` for checkpoint restarts.

    Deck composition is tracked incrementally: read once when a round starts
    (``Game.deck`` is expensive) and then decreased by the cards that are drawn
    out of it during the round.  :attr:`deck_counts` is a 52-long vector in
    ``(rank, suit)`` order; :attr:`deck_extra` holds non-playing-card counts.
    """

    __slots__ = (
        "game", "seed", "back", "stake", "won", "dead", "steps",
        "cleared_rounds", "death_ante", "death_blind", "total_steps",
        "deck_counts", "deck_size", "_deck_ready", "_boss_key", "_boss_ante",
        "_feature_cache", "track_deck", "tags", "_pending_boss", "_bosses_cleared",
        "_round_hand_scores", "_last_best_hand_score", "_last_hands_used", "_last_blind_chips_per_hand",
    )

    def __init__(
        self,
        game: Game,
        seed: str | None = None,
        back: str = RED_DECK,
        stake: int = WHITE_STAKE,
        track_deck: bool = True,
    ) -> None:
        self.game = game
        self.seed = seed if seed is not None else str(getattr(game, "seed", ""))
        self.back = back
        self.stake = stake
        self.won = False
        self.dead = False
        self.steps = 0
        self.total_steps = 0
        self.cleared_rounds = 0
        self.death_ante: int | None = None
        self.death_blind: str | None = None
        self.deck_counts = [0] * 52
        self.deck_size = 0
        self._deck_ready = False
        self._boss_key: str | None = None
        self._boss_ante: int | None = None
        self._feature_cache: dict[str, Any] = {}
        self.track_deck = track_deck
        self.tags: tuple[str, ...] = ()
        # Whether the blind in play is a boss, and how many bosses have been
        # cleared.  `blind` is emptied by round_eval, so the flag has to be
        # captured while the blind is live.  The counter is what decides a win
        # (see `is_run_win`); infer it here so a snapshot resumed mid-run
        # (checkpoint restarts) still knows how far along the run is.
        live = getattr(game, "blind", None)
        in_hand = getattr(game, "phase", None) == GamePhase.SELECTING_HAND
        self._pending_boss = bool(getattr(live, "boss", False)) if in_hand else False
        # Fallback only: snapshots carry the real count, because `ante` lags by
        # one while the last boss is on the table.
        self._bosses_cleared = max(0, int(getattr(game, "ante", 1) or 1) - 1)
        self._round_hand_scores = []
        self._last_best_hand_score = 0.0
        self._last_hands_used = 0
        self._last_blind_chips_per_hand = 0.0
        if track_deck:
            self._refresh_deck()

    # -- construction -------------------------------------------------------
    @classmethod
    def new(cls, seed: str | int, back: str = RED_DECK, stake: int = WHITE_STAKE) -> "Run":
        return cls(new_game(seed, back=back, stake=stake), seed=str(seed), back=back, stake=stake)

    def clone(self) -> "Run":
        r = Run(self.game.clone(), self.seed, self.back, self.stake, track_deck=False)
        r.won = self.won
        r.dead = self.dead
        r.steps = self.steps
        r.total_steps = self.total_steps
        r.cleared_rounds = self.cleared_rounds
        r.death_ante = self.death_ante
        r.death_blind = self.death_blind
        r._pending_boss = self._pending_boss
        r._bosses_cleared = self._bosses_cleared
        r.deck_counts = list(self.deck_counts)
        r.deck_size = self.deck_size
        r._deck_ready = self._deck_ready
        r._round_hand_scores = list(self._round_hand_scores)
        r._last_best_hand_score = self._last_best_hand_score
        r._last_hands_used = self._last_hands_used
        r._last_blind_chips_per_hand = self._last_blind_chips_per_hand
        r._boss_key = self._boss_key
        r._boss_ante = self._boss_ante
        r.tags = self.tags
        return r

    def snapshot(self) -> dict:
        """Engine state plus the bookkeeping the engine cannot reconstruct.

        The boss count travels with the snapshot: a restart taken at the
        ante-8 boss cannot infer it (``ante`` reads one low there), and losing
        it would mean the resumed run could never register its win.
        """
        return {"game": self.game.to_dict(),
                _SNAPSHOT_RUN_KEY: {"bosses_cleared": int(self._bosses_cleared),
                                   "cleared_rounds": int(self.cleared_rounds)}}

    @classmethod
    def from_snapshot(
        cls,
        snapshot: dict,
        seed: str | None = None,
        back: str = RED_DECK,
        stake: int = WHITE_STAKE,
        track_deck: bool = True,
    ) -> "Run":
        # Older snapshots (and `snapshot_bytes`) are the bare engine dict.
        wrapped = isinstance(snapshot.get(_SNAPSHOT_RUN_KEY), dict)
        payload = snapshot["game"] if wrapped else snapshot
        run = cls(
            Game.from_dict(payload),
            seed=seed or str(payload.get("run", {}).get("seed", "")),
            back=back,
            stake=stake,
            track_deck=track_deck,
        )
        extra = snapshot.get(_SNAPSHOT_RUN_KEY) if wrapped else None
        if isinstance(extra, dict):
            if "bosses_cleared" in extra:
                run._bosses_cleared = int(extra["bosses_cleared"])
            if "cleared_rounds" in extra:
                run.cleared_rounds = int(extra["cleared_rounds"])
        return run

    # -- state --------------------------------------------------------------
    @property
    def phase(self) -> str:
        return self.game.phase.value

    @property
    def ante(self) -> int:
        return int(self.game.ante)

    @property
    def round(self) -> int:
        return int(self.game.round)

    @property
    def dollars(self) -> int:
        return int(self.game.dollars)

    @property
    def hands_left(self) -> int:
        return int(self.game.hands_left)

    @property
    def discards_left(self) -> int:
        return int(self.game.discards_left)

    @property
    def done(self) -> bool:
        return self.won or self.dead or self.phase == "game_over"

    @property
    def is_boss(self) -> bool:
        return bool(self.game.blind.boss) and self.phase == "selecting_hand"

    def mask(self) -> ActionMask:
        return get_action_mask(self.game)

    def legal(self) -> list[Any]:
        return list(self.game.legal_actions())

    def boss_key(self) -> str | None:
        """The boss for this ante (read once per ante from the snapshot)."""
        ante = self.ante
        if self._boss_ante != ante:
            self._boss_ante = ante
            try:
                d = self.game.to_dict()
                choices = d.get("round_resets", {}).get("blind_choices", {})
                self._boss_key = choices.get("Boss") or None
                self.tags = tuple(d.get("tags", ()) or ())
            except Exception:
                self._boss_key = None
        return self._boss_key

    def blind_key(self) -> str:
        try:
            return str(self.game.blind.key or "")
        except Exception:
            return ""

    # -- deck bookkeeping ---------------------------------------------------
    def _refresh_deck(self) -> None:
        if not self.track_deck:
            return
        counts = [0] * 52
        size = 0
        try:
            for c in self.game.deck:
                ri = _rank_index(c.rank)
                si = _suit_index(c.suit)
                if ri is not None and si is not None:
                    counts[ri * 4 + si] += 1
                size += 1
        except Exception:
            pass
        self.deck_counts = counts
        self.deck_size = size
        self._deck_ready = True

    def _consume_from_deck(self, drawn: Iterable[tuple[str, str]]) -> None:
        if not self._deck_ready:
            return
        for rank, suit in drawn:
            ri, si = _rank_index(rank), _suit_index(suit)
            if ri is None or si is None:
                continue
            idx = ri * 4 + si
            if self.deck_counts[idx] > 0:
                self.deck_counts[idx] -= 1
                self.deck_size = max(0, self.deck_size - 1)

    def deck_vector(self) -> list[float]:
        """52 counts normalised by the standard deck size."""
        return [v / 8.0 for v in self.deck_counts]

    # -- stepping -----------------------------------------------------------
    def step(self, action: Any) -> None:
        """Apply one engine action and update run bookkeeping."""
        if hasattr(action, "victim_index") and hasattr(action, "shop_index"):
            self.step(SellCard(area="jokers", card_index=action.victim_index))
            self.step(BuyCard(shop_index=action.shop_index))
            return
        if hasattr(action, "victim_index") and hasattr(action, "card_index"):
            self.step(SellCard(area="jokers", card_index=action.victim_index))
            self.step(PickPackCard(card_index=action.card_index))
            return

        prev_phase = self.game.phase
        prev_hand: tuple[tuple[str, str], ...] | None = None
        played: set[tuple[str, str]] = set()
        if self.track_deck and prev_phase == GamePhase.SELECTING_HAND:
            prev_hand = tuple((c.rank, c.suit) for c in self.game.hand)
            if isinstance(action, PlayHand):
                played = {prev_hand[i] for i in action.card_indices if i < len(prev_hand)}

        self.game.step(action)
        self.steps += 1
        self.total_steps += 1

        if prev_hand is not None:
            after = tuple((c.rank, c.suit) for c in self.game.hand)
            pool = list(prev_hand)
            if isinstance(action, (PlayHand, Discard)):
                for i in action.card_indices:
                    if i < len(prev_hand) and prev_hand[i] in pool:
                        pool.remove(prev_hand[i])
            drawn: list[tuple[str, str]] = []
            for card in after:
                if card in pool:
                    pool.remove(card)
                else:
                    drawn.append(card)
            self._consume_from_deck(drawn)

        new_phase = self.game.phase
        if prev_phase == GamePhase.SELECTING_HAND and new_phase == GamePhase.ROUND_EVAL:
            self.cleared_rounds += 1
            # Identify the win by the blind that was actually played, not by the
            # round number (skipped blinds shift it) and not by ``ante`` (it
            # disagrees with the blind on the table).  `blind` is already empty
            # by round_eval, so the boss flag was captured while it was live.
            if self._pending_boss:
                self._pending_boss = False       # count each boss once
                self._bosses_cleared += 1
                if is_run_win(self._bosses_cleared):
                    self.won = True
        if new_phase == GamePhase.GAME_OVER and not self.won:
            self.dead = True
            self.death_ante = self.ante
            self.death_blind = self.blind_key() or None
        if new_phase == GamePhase.SELECTING_HAND and prev_phase != GamePhase.SELECTING_HAND:
            self._pending_boss = bool(getattr(self.game.blind, "boss", False))
            self._refresh_deck()
            self._feature_cache.clear()

    def clear_feature_cache(self) -> None:
        self._feature_cache.clear()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"Run(seed={self.seed!r}, ante={self.ante}, round={self.round}, "
            f"phase={self.phase}, ${self.dollars}, won={self.won}, dead={self.dead})"
        )


def _rank_index(rank: str) -> int | None:
    try:
        return RANKS.index(rank)
    except ValueError:
        return None


def _suit_index(suit: str) -> int | None:
    try:
        return SUITS.index(suit)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Shared-shuffle imagined draws
# ---------------------------------------------------------------------------


class ShuffleSampler:
    """Imagined draws that do not touch the real run's randomness.

    The remaining deck is shuffled once per sample.  Every candidate action is
    then applied to a clone of that same shuffled state, so all candidates see
    the *same* future cards -- the trick that stops small real differences from
    drowning in sampling noise.

    Building a shuffled base costs one ``to_dict`` + ``deepcopy`` +
    ``replace_state`` (~1.3 ms); cloning a base afterwards is ~2 us, which is
    why the bases are built lazily and shared across candidates.
    """

    def __init__(self, run: Run, n_samples: int, seed: int = 0) -> None:
        self.run = run
        self.n_samples = int(n_samples)
        self.seed = int(seed)
        self._template: dict | None = None
        self._bases: dict[int, Game] = {}
        self.build_time_s = 0.0
        self._rng = random.Random(seed)

    def _get_template(self) -> dict:
        if self._template is None:
            self._template = self.run.game.to_dict()
        return self._template

    def base(self, i: int) -> Game:
        """The ``i``-th shuffled deck, as a fresh clone ready to be branched.

        Only the deck *order* differs between samples, so the snapshot's card
        dicts are shared and just the 52-entry list is shuffled and swapped in
        (``replace_state`` serialises the snapshot, so nothing is aliased).
        """
        cached = self._bases.get(i)
        if cached is not None:
            return cached.clone()
        t0 = time.perf_counter()
        template = self._get_template()
        deck = list(template.get("areas", {}).get("deck", []) or [])
        rng = random.Random((self.seed * 1_000_003) ^ (i * 7_919))
        rng.shuffle(deck)
        snap = dict(template)
        snap["areas"] = dict(template.get("areas", {}))
        snap["areas"]["deck"] = deck
        g = self.run.game.clone()
        g.replace_state(snap)
        self._bases[i] = g
        self.build_time_s += time.perf_counter() - t0
        return g.clone()

    def base_cached(self, i: int) -> Game:
        """A clone of the already-built base (builds it first if needed)."""
        if i not in self._bases:
            self.base(i)
        return self._bases[i].clone()

    def __len__(self) -> int:
        return self.n_samples


# ---------------------------------------------------------------------------
# Search primitives used by the player
# ---------------------------------------------------------------------------


@dataclass
class SimResult:
    cleared: bool
    value: float
    hands_left: int
    final_score: float
    steps: int


def simulate_action(
    base: Game,
    action: Any,
    value_fn: Any = None,
    ctx: Any = None,
    allow_discards: bool = True,
) -> SimResult:
    """Apply ``action`` to ``base`` and play the round out.

    ``value_fn`` is the fortune teller: called with the post-round ``Game``
    (or with the ``Run`` wrapper) and returns a win probability.  ``None``
    means the plan's fallback: 1.0 for clearing plus a small money bonus.
    """
    game = base.clone()
    try:
        game.step(action)
    except IllegalActionError:
        return SimResult(False, 0.0, 0, 0.0, 0)
    steps = 1
    if phase_of(game) == "game_over":
        return SimResult(False, 0.0, 0, float(game.chips), steps)
    if phase_of(game) == "selecting_hand":
        outcome = play_round(game, allow_discards=allow_discards)
        steps += outcome.steps
        if not outcome.cleared:
            return SimResult(False, 0.0, 0, float(game.chips), steps)
    # Cleared: ROUND_EVAL (or already past it).
    if value_fn is None:
        bonus = min(float(game.dollars), 40.0) / 200.0
        return SimResult(True, 1.0 + bonus, int(game.hands_left), float(game.chips), steps)
    try:
        v = float(value_fn(game, ctx))
    except TypeError:
        v = float(value_fn(game))
    return SimResult(True, v, int(game.hands_left), float(game.chips), steps)


def joker_keys(game: Game) -> tuple[str, ...]:
    return tuple(str(j.key) for j in game.jokers)


# Jokers whose value comes from what they remember between hands/rounds; a
# pure "highest score now" policy misplays them, which is exactly the case the
# search player has to fix.
GROWTH_JOKERS = frozenset(
    {
        "j_green_joker",
        "j_ride_the_bus",
        "j_runner",
        "j_ice_cream",
        "j_blue_joker",
        "j_abstract",
        "j_flash",
        "j_constellation",
        "j_hologram",
        "j_lucky_cat",
        "j_obelisk",
        "j_supernova",
        "j_red_card",
        "j_square",
        "j_ceremonial",
        "j_trousers",
        "j_spare_trousers",
        "j_wee",
    }
)


def has_growth_joker(game: Game) -> bool:
    return any(str(j.key) in GROWTH_JOKERS for j in game.jokers)


def has_counter_joker(game: Game) -> bool:
    """True when any held joker carries a non-default internal counter."""
    for j in game.jokers:
        try:
            ab = j.ability
        except Exception:
            continue
        for k in ("mult", "x_mult", "t_mult", "t_chips", "extra", "h_mult"):
            v = ab.get(k) if hasattr(ab, "get") else None
            if isinstance(v, (int, float)) and abs(float(v)) > 1e-6:
                return True
    return False


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------


def snapshot_bytes(game: Game) -> dict:
    return game.to_dict()


def restore(snapshot: dict, track_deck: bool = True) -> Run:
    return Run.from_snapshot(snapshot, track_deck=track_deck)


__all__ = [
    "GROWTH_JOKERS",
    "RED_DECK",
    "RANKS",
    "RANK_CHIPS",
    "RoundOutcome",
    "Run",
    "SUITS",
    "ShuffleSampler",
    "SimResult",
    "WHITE_STAKE",
    "WIN_ANTE",
    "best_play",
    "card_usefulness",
    "choose_discard_indices",
    "hand_combos",
    "has_counter_joker",
    "has_growth_joker",
    "joker_keys",
    "mask_of",
    "new_game",
    "phase_of",
    "play_round",
    "quick_best_play",
    "shortlist_combos",
    "restore",
    "score_play",
    "simulate_action",
    "snapshot_bytes",
]
