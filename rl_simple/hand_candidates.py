"""What the card player may do: one proposal per poker hand type, plus discards.

The greedy player's ``best_play`` enumerates every 1..5 card subset with the
engine's exact scoring and plays the highest total.  That is optimal for *this
hand's chips* and blind to everything that is not chips: leveling a hand type
(Pair has a different planet than Flush), feeding a scaling joker that triggers
on a specific hand or on cards held, and keeping cards for the next blind.

So the action set here is deliberately not "top-k by score".  It is:

* the best subset that *makes* each poker hand type it can make -- High Card
  (a single card), Pair, Two Pair, Three of a Kind, Straight, Flush, Full House,
  Four of a Kind, Straight Flush -- each verified against the engine, which
  also means a proposal that actually evaluates to another type (three cards
  that happen to be a flush) is kept under its real name;
* kicker variants for pair/trips, because a 5-card play scores more chips while
  a 2-card play leaves more cards for the next hand;
* discards that keep the best proposals intact, so discarding is a decision the
  policy makes rather than a heuristic.

Every proposal carries its exact engine score, so "play the lower one" is a
choice the policy can actually make and see the consequence of.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
from jackdaw.core.game import IllegalActionError
from jackdaw.engine.actions import Discard, PlayHand

from rl_upgrade.features import JOKER_ID
from rl_upgrade.player import choose_discard_indices, enumerate_candidates, score_all_combos
from rl_upgrade.sim import PlayOption

#: The hands the observation encodes, in the engine's own naming.
HAND_TYPES: tuple[str, ...] = (
    "High Card",
    "Pair",
    "Two Pair",
    "Three of a Kind",
    "Straight",
    "Flush",
    "Full House",
    "Four of a Kind",
    "Straight Flush",
)
HAND_TYPE_INDEX = {name: i for i, name in enumerate(HAND_TYPES)}

#: 8 plays + 3 discards fits; the spare slot keeps room for a forced play.
MAX_ACTIONS = 12
MAX_PLAYS = 8
MAX_DISCARDS = 3

#: Per-candidate columns: is_play, score/target, clears, cards/5, 9 hand-type
#: one-hot, that hand's level/10.
CANDIDATE_FEATURES = 4 + len(HAND_TYPES) + 1

#: Joker identities reported in the observation, one per owned joker.  The
#: columns hold raw catalogue ids and are embedded by the policy (see
#: HandObsExtractor); a policy cannot play toward a joker's trigger without
#: knowing which joker it holds, which is the whole point of offering a slot
#: per poker hand type in the first place.
JOKER_SLOTS = 5

#: The blind catalogue in engine order (jackdaw's blinds.json).  Identity is a
#: one-hot rather than a raw id because bosses change the rules of card
#: selection (The Psychic wants exactly five cards, The Eye forbids repeating a
#: hand type, The Mouth allows one type only), and those rules are otherwise
#: invisible to a policy that only sees chips and counts.
BLIND_KEYS: tuple[str, ...] = (
    "bl_small", "bl_big", "bl_hook", "bl_ox", "bl_house", "bl_wall",
    "bl_wheel", "bl_arm", "bl_club", "bl_fish", "bl_psychic", "bl_goad",
    "bl_water", "bl_window", "bl_manacle", "bl_eye", "bl_mouth", "bl_plant",
    "bl_serpent", "bl_pillar", "bl_needle", "bl_head", "bl_tooth",
    "bl_flint", "bl_mark", "bl_final_acorn", "bl_final_leaf",
    "bl_final_vessel", "bl_final_heart", "bl_final_bell",
)
BLIND_INDEX = {key: i for i, key in enumerate(BLIND_KEYS)}
#: Chip multiplier relative to the normal blind requirement.  Anything not
#: listed is a regular boss (x2); Small/Big and The Needle are the exceptions.
BLIND_MULT = {"bl_small": 1.0, "bl_big": 1.5, "bl_needle": 1.0,
              "bl_wall": 4.0, "bl_final_vessel": 6.0}
BLIND_DEFAULT_MULT = 2.0
BLIND_SUIT_DEBUFF = {"bl_club": "Clubs", "bl_goad": "Spades",
                     "bl_window": "Diamonds", "bl_head": "Hearts"}
BLIND_FACE_DEBUFF = frozenset({"bl_plant"})      # all face cards debuffed
BLIND_FIVE_CARD = frozenset({"bl_psychic"})      # hands must be >= 5 cards
SUITS: tuple[str, ...] = ("Spades", "Hearts", "Diamonds", "Clubs")
SUIT_INDEX = {suit: i for i, suit in enumerate(SUITS)}
SUIT_RANK_BLOCK = len(SUITS) + 13
#: blind one-hot + boss flag + chip multiplier + debuffed suits + face + >=5
BLIND_BLOCK = len(BLIND_KEYS) + 2 + len(SUITS) + 2

#: Offsets into the state block, exported so tests and the policy net can slice
#: the layout without re-deriving it.
LEVEL_START = 11
HIST_START = LEVEL_START + len(HAND_TYPES)
BLIND_START = HIST_START + SUIT_RANK_BLOCK
STATE_FEATURES = BLIND_START + BLIND_BLOCK
OBS_DIM = STATE_FEATURES + MAX_ACTIONS * CANDIDATE_FEATURES + MAX_ACTIONS + JOKER_SLOTS

_RANK_VALUE = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9,
    "10": 10, "T": 10, "J": 11, "Q": 12, "K": 13, "A": 14, "1": 14,
}


def card_rank(card: Any) -> int:
    """Face value 2..14, or 0 when the card does not expose one."""
    raw = getattr(card, "rank", None)
    if raw is None:
        return 0
    return _RANK_VALUE.get(str(raw).upper(), 0)


def card_suit(card: Any) -> str:
    raw = getattr(card, "suit", None)
    return str(raw).upper() if raw else ""


@dataclass(frozen=True)
class HandAction:
    """One thing the card policy can do, with the numbers it needs to judge it."""

    kind: str                     # "play" | "discard"
    action: Any
    label: str
    combo: tuple[int, ...]
    score: float = 0.0            # exact engine total for a play, 0 for a discard
    hand_type: str = ""           # what the engine calls it (plays only)
    level: float = 0.0            # that hand type's level (plays only)

    @property
    def is_play(self) -> bool:
        return self.kind == "play"


# ---------------------------------------------------------------------------
# Proposal construction
# ---------------------------------------------------------------------------


def _rank_groups(hand: Sequence[Any]) -> dict[int, list[int]]:
    groups: dict[int, list[int]] = {}
    for i, card in enumerate(hand):
        rank = card_rank(card)
        if rank:
            groups.setdefault(rank, []).append(i)
    return groups


def _suit_groups(hand: Sequence[Any]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for i, card in enumerate(hand):
        suit = card_suit(card)
        if suit:
            groups.setdefault(suit, []).append(i)
    return groups


def _by_rank_desc(hand: Sequence[Any], indices: Iterable[int]) -> list[int]:
    return sorted(indices, key=lambda i: -card_rank(hand[i]))


def _straight_run(hand: Sequence[Any], indices: Sequence[int]) -> list[int]:
    """Five cards making a run, or ``[]``; ace plays high and low."""
    by_rank: dict[int, list[int]] = {}
    for i in indices:
        by_rank.setdefault(card_rank(hand[i]), []).append(i)
    ranks = sorted(r for r in by_rank if r)
    if 14 in by_rank:
        ranks = sorted(set(ranks) | {1})  # wheel: A-2-3-4-5
    for start in range(len(ranks) - 4):
        window = ranks[start:start + 5]
        if window[-1] - window[0] != 4 or len(set(window)) != 5:
            continue
        combo: list[int] = []
        for rank in window:
            key = 14 if rank == 1 else rank
            if key in by_rank and key not in [card_rank(hand[i]) for i in combo]:
                combo.append(by_rank[key][0])
        if len(combo) == 5:
            return combo
    return []


def _play_proposals(hand: Sequence[Any]) -> list[tuple[int, ...]]:
    """Candidate subsets, hand type by hand type. Unverified by the engine."""
    n = len(hand)
    if n == 0:
        return []
    groups = _rank_groups(hand)
    suits = _suit_groups(hand)
    out: list[tuple[int, ...]] = []

    def add(combo: Iterable[int]) -> None:
        idx = tuple(sorted(set(int(i) for i in combo)))
        if idx and len(idx) <= 5 and all(0 <= i < n for i in idx):
            out.append(idx)

    ranks_desc = sorted(groups, reverse=True)
    pairs = [r for r in ranks_desc if len(groups[r]) >= 2]
    trips = [r for r in ranks_desc if len(groups[r]) >= 3]
    quads = [r for r in ranks_desc if len(groups[r]) >= 4]

    # High Card: the single best card.  Cheap, levels High Card, keeps the hand.
    add([_by_rank_desc(hand, range(n))[0]])

    if pairs:
        best_pair = groups[pairs[0]][:2]
        add(best_pair)                                   # Pair, 2 cards
        kickers = [i for i in _by_rank_desc(hand, range(n)) if i not in best_pair][:3]
        add(best_pair + kickers)                         # Pair, 5 cards
    if len(pairs) >= 2:
        add(groups[pairs[0]][:2] + groups[pairs[1]][:2])
    if trips:
        add(groups[trips[0]][:3])                        # Three of a Kind
        kickers = [i for i in _by_rank_desc(hand, range(n)) if i not in groups[trips[0]][:3]][:2]
        add(groups[trips[0]][:3] + kickers)
    if quads:
        kicker = [i for i in _by_rank_desc(hand, range(n)) if i not in groups[quads[0]][:4]][:1]
        add(groups[quads[0]][:4] + kicker)               # Four of a Kind
    if trips and pairs and pairs[0] != trips[0]:
        add(groups[trips[0]][:3] + groups[pairs[0]][:2])  # Full House

    for suit, idxs in sorted(suits.items(), key=lambda kv: -len(kv[1])):
        if len(idxs) >= 5:
            add(_by_rank_desc(hand, idxs)[:5])           # Flush
            run = _straight_run(hand, idxs)
            if run:
                add(run)                                 # Straight Flush
    run = _straight_run(hand, range(n))
    if run:
        add(run)                                         # Straight
    return out


# ---------------------------------------------------------------------------
# The action set
# ---------------------------------------------------------------------------


def _forced_card(game: Any) -> int | None:
    try:
        from jackdaw.env import get_action_mask

        mask = get_action_mask(game)
        return None if mask is None else mask.forced_card
    except Exception:
        return None


def _remaining(game: Any) -> float:
    try:
        target = float(getattr(game.blind, "chips", 0) or 0)
    except Exception:
        target = 0.0
    return max(0.0, target - float(getattr(game, "chips", 0) or 0.0))


def _discard_for(hand: Sequence[Any], keep: Sequence[int], limit: int = 5) -> tuple[int, ...]:
    """Discard up to ``limit`` of the cards that are not worth keeping."""
    keep_set = set(int(i) for i in keep)
    rest = [i for i in range(len(hand)) if i not in keep_set]
    if not rest:
        return ()
    # Weakest first: low rank, then off-suit.  Only a proposal -- the engine
    # and the mask have the final say.
    rest.sort(key=lambda i: (card_rank(hand[i]), card_suit(hand[i])))
    return tuple(sorted(rest[:limit]))


def greedy_choice(game: Any, best: PlayOption) -> tuple[str, tuple[int, ...]]:
    """The greedy player's rule at a hand decision, side-effect free.

    ``GreedyScorePlayer.act`` steps the run and returns a ``DecisionInfo``, so
    it cannot be called just to ask what it would do.  This is its rule:

    * play the best hand when it clears the blind or no discards are left;
    * discard toward that hand while it is worth less than half of what is
      still needed;
    * otherwise just play it.
    """
    if not best.combo:
        return "play", ()
    try:
        remaining = float(game.blind.chips) - float(game.chips)
    except Exception:
        remaining = 0.0
    discards_left = int(getattr(game, "discards_left", 0) or 0)
    if best.score >= remaining or discards_left <= 0:
        return "play", tuple(best.combo)
    if best.score < 0.5 * remaining:
        disc = choose_discard_indices(game, keep=best.combo, forced=_forced_card(game))
        if disc:
            return "discard", tuple(int(i) for i in disc)
    return "play", tuple(best.combo)


def hand_actions(run: Any) -> list[HandAction]:
    """Legal plays and discards at a ``selecting_hand`` decision.

    The exact enumeration the greedy uses is paid for once per decision (it is
    the same 218-2379 ``preview_play`` calls the greedy makes, which is what the
    shop env already spent on every hand it did not own), and its result feeds
    three sources of slots:

    * the greedy's own shortlist (:func:`enumerate_candidates`: top distinct
      plays, its growth single, and its discard shortlist) -- so the learned
      policy can always reproduce the greedy's choice, and the BC label always
      exists;
    * one proposal per poker hand type that the hand can make, which is what
      makes "play the lower-scoring hand because it feeds a scaling joker"
      reachable at all: a top-k-by-score list hides those;
    * nothing else -- sells are not part of this MDP.

    Slot ``0`` is the highest-scoring play, so ``argmax`` over the mask means
    "do what the greedy would do about this hand" at the play level.
    """
    game = run.game
    hand = tuple(game.hand)
    if not hand:
        return []
    forced = _forced_card(game)
    levels = getattr(game, "hand_levels", {}) or {}
    scored = score_all_combos(game, forced=forced)
    if not scored:
        return []
    by_combo = {tuple(sc.combo): sc for sc in scored}
    best = PlayOption(tuple(scored[0].combo), float(scored[0].score), str(scored[0].hand_type))

    greedy = enumerate_candidates(
        game, best, scored=scored,
        max_plays=MAX_PLAYS, max_discards=MAX_DISCARDS, allow_sells=False,
    )

    plays: list[HandAction] = []
    seen: set[tuple[int, ...]] = set()

    def add_play(combo: tuple[int, ...]) -> None:
        combo = tuple(sorted(combo))
        if combo in seen:
            return
        sc = by_combo.get(combo)
        if sc is None:
            return
        seen.add(combo)
        level = float(getattr(levels.get(sc.hand_type), "level", 0.0) or 0.0)
        plays.append(HandAction(
            kind="play",
            action=PlayHand(card_indices=combo),
            label=f"play:{sc.hand_type}:{','.join(map(str, combo))}",
            combo=combo,
            score=float(sc.score),
            hand_type=str(sc.hand_type),
            level=level,
        ))

    # The greedy's own pick is always a slot: without it the learned policy
    # could not even match the baseline it is graded against, and every policy
    # comparison would be measuring the candidate set instead of the learner.
    want_kind, want_cards = greedy_choice(game, best)
    if want_kind == "play":
        add_play(want_cards)

    # The greedy's shortlist next: slot 0 is its pick.  Three slots are held
    # back for hand-type coverage, otherwise eight near-identical kicker
    # variants of one pair fill the list and hide every other hand type.
    for cand in greedy:
        if cand.kind == "play" and len(plays) < MAX_PLAYS - 3:
            add_play(cand.combo)
    for combo in _play_proposals(hand):
        if len(plays) >= MAX_PLAYS:
            break
        if forced is not None and forced not in combo:
            continue
        add_play(combo)
    plays.sort(key=lambda a: -a.score)
    actions = plays[:MAX_PLAYS]

    # Discards live in Candidate.action.card_indices -- Candidate.combo is empty
    # for them -- and are only legal while the mask allows the discard type.
    discards = 0
    if want_kind == "discard" and want_cards:
        actions.append(HandAction(
            kind="discard",
            action=Discard(card_indices=tuple(want_cards)),
            label=f"discard:{','.join(map(str, want_cards))}",
            combo=tuple(want_cards),
        ))
        discards += 1
    for cand in greedy:
        if cand.kind != "discard" or discards >= MAX_DISCARDS:
            continue
        if len(actions) >= MAX_ACTIONS:
            break
        combo = tuple(int(i) for i in (getattr(cand.action, "card_indices", ()) or ()))
        if not combo:
            continue
        actions.append(HandAction(
            kind="discard",
            action=Discard(card_indices=combo),
            label=f"discard:{','.join(map(str, combo))}",
            combo=combo,
        ))
        discards += 1
    return actions


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------


def _clip(value: float, lo: float = 0.0, hi: float | None = None) -> float:
    if not math.isfinite(value):
        return 0.0
    if hi is not None:
        value = min(value, hi)
    return max(lo, value)


def _rank_full(card: Any) -> int:
    """Face value 2..14 from the engine's own naming (``"Queen"``) or a token.

    Deliberately separate from :func:`card_rank`: that one feeds the candidate
    generator, whose behaviour is held fixed across this comparison, while the
    histogram below has to describe the hand correctly or it reports nothing.
    """
    raw = getattr(card, "rank", None)
    if raw is None:
        return 0
    token = str(raw).upper()
    return _RANK_FULL.get(token, _RANK_VALUE.get(token, 0))


_RANK_FULL = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9,
    "10": 10, "J": 11, "JACK": 11, "Q": 12, "QUEEN": 12, "K": 13,
    "KING": 13, "A": 14, "ACE": 14, "1": 14,
}


def hand_histogram(hand: Sequence[Any]) -> np.ndarray:
    """Suit and rank composition of the hand, as fractions of its size.

    Without this the policy cannot see a flush draw it is one card short of, so
    "discard toward the draw" is not a decision it can make -- it only ever sees
    the finished proposals.
    """
    out = np.zeros(SUIT_RANK_BLOCK, dtype=np.float32)
    n = max(1, len(hand))
    for card in hand:
        suit = card_suit(card).title()
        idx = SUIT_INDEX.get(suit)
        if idx is not None:
            out[idx] += 1.0 / n
        rank = _rank_full(card)
        if 2 <= rank <= 14:
            out[len(SUITS) + rank - 2] += 1.0 / n
    return out


def blind_features(game: Any) -> np.ndarray:
    """Which blind is live, whether it is a boss, and what it debuffs.

    Chip target alone already reflects The Wall, but the *rules* a boss imposes
    (face cards debuffed, five-card hands, one hand type) change what a good
    card choice is, so identity goes in as a one-hot plus the few properties a
    policy can act on immediately.
    """
    out = np.zeros(BLIND_BLOCK, dtype=np.float32)
    blind = getattr(game, "blind", None)
    key = str(getattr(blind, "key", "") or "")
    known = key in BLIND_INDEX
    if known:
        out[BLIND_INDEX[key]] = 1.0
    out[len(BLIND_KEYS)] = 1.0 if getattr(blind, "boss", False) else 0.0
    out[len(BLIND_KEYS) + 1] = (
        BLIND_MULT.get(key, BLIND_DEFAULT_MULT) / 6.0 if known else 0.0
    )
    suit = BLIND_SUIT_DEBUFF.get(key, "")
    if suit in SUIT_INDEX:
        out[len(BLIND_KEYS) + 2 + SUIT_INDEX[suit]] = 1.0
    out[len(BLIND_KEYS) + 2 + len(SUITS)] = 1.0 if key in BLIND_FACE_DEBUFF else 0.0
    out[len(BLIND_KEYS) + 3 + len(SUITS)] = 1.0 if key in BLIND_FIVE_CARD else 0.0
    return out


def joker_ids(game: Any) -> np.ndarray:
    """Raw catalogue id per joker slot; 0 for an empty or unknown slot."""
    out = np.zeros(JOKER_SLOTS, dtype=np.float32)
    for slot, card in enumerate(tuple(getattr(game, "jokers", ()) or ())[:JOKER_SLOTS]):
        out[slot] = float(JOKER_ID.get(str(getattr(card, "key", "")), 0))
    return out


def joker_id_columns() -> np.ndarray:
    """Observation columns holding the joker ids (embedded, not fed to the MLP)."""
    return np.arange(OBS_DIM - JOKER_SLOTS, OBS_DIM)


def state_features(run: Any) -> np.ndarray:
    """Scalars that make the card decision make sense in context."""
    game = run.game
    hand = tuple(game.hand)
    out = np.zeros(STATE_FEATURES, dtype=np.float32)
    try:
        target = float(getattr(game.blind, "chips", 0) or 0.0)
    except Exception:
        target = 0.0
    chips = float(getattr(game, "chips", 0) or 0.0)
    remaining = max(0.0, target - chips)
    denom = target if target > 0 else 1.0
    out[0] = _clip(int(run.ante) / 8.0, hi=1.5)
    out[1] = _clip(int(getattr(game, "round", 0) or 0) / 24.0)
    out[2] = _clip(chips / denom, hi=2.0)
    out[3] = _clip(remaining / denom)
    out[4] = _clip(int(getattr(game, "hands_left", 0) or 0) / 6.0)
    out[5] = _clip(int(getattr(game, "discards_left", 0) or 0) / 6.0)
    out[6] = _clip(len(hand) / 13.0)
    out[7] = _clip(int(getattr(game, "dollars", 0) or 0) / 50.0, hi=4.0)
    jokers = tuple(getattr(game, "jokers", ()) or ())
    out[8] = _clip(len(jokers) / 5.0)
    out[9] = 1.0 if _has_growth_joker(game) else 0.0
    out[10] = _clip(math.log1p(target) / 10.0)
    levels = getattr(game, "hand_levels", {}) or {}
    for name, i in HAND_TYPE_INDEX.items():
        level = float(getattr(levels.get(name), "level", 0.0) or 0.0)
        out[LEVEL_START + i] = _clip((level - 1.0) / 10.0) if level >= 1 else 0.0
    out[HIST_START:HIST_START + SUIT_RANK_BLOCK] = hand_histogram(hand)
    out[BLIND_START:] = blind_features(game)
    return out


def _has_growth_joker(game: Any) -> bool:
    try:
        from rl_upgrade.sim import has_growth_joker

        return bool(has_growth_joker(game))
    except Exception:
        return False


def candidate_rows(run: Any, actions: Sequence[HandAction]) -> np.ndarray:
    """Fixed-width per-slot feature block; unused slots stay zero."""
    rows = np.zeros((MAX_ACTIONS, CANDIDATE_FEATURES), dtype=np.float32)
    remaining = _remaining(run.game)
    denom = remaining if remaining > 0 else 1.0
    for slot, act in enumerate(actions[:MAX_ACTIONS]):
        rows[slot, 0] = 1.0 if act.is_play else 0.0
        rows[slot, 1] = _clip(act.score / denom, hi=4.0)
        rows[slot, 2] = 1.0 if act.is_play and act.score >= remaining > 0 else 0.0
        rows[slot, 3] = _clip(len(act.combo) / 5.0)
        idx = HAND_TYPE_INDEX.get(act.hand_type)
        if idx is not None:
            rows[slot, 4 + idx] = 1.0
        rows[slot, 4 + len(HAND_TYPES)] = _clip(act.level / 10.0)
    return rows


def encode(run: Any, actions: Sequence[HandAction]) -> np.ndarray:
    """Observation: state, candidates, live slots, then the joker ids."""
    valid = np.zeros(MAX_ACTIONS, dtype=np.float32)
    valid[:len(actions[:MAX_ACTIONS])] = 1.0
    return np.concatenate([
        state_features(run),
        candidate_rows(run, actions).reshape(-1),
        valid,
        joker_ids(run.game),
    ]).astype(np.float32)


def action_mask(actions: Sequence[HandAction]) -> np.ndarray:
    mask = np.zeros(MAX_ACTIONS, dtype=bool)
    mask[:len(actions[:MAX_ACTIONS])] = True
    return mask


def describe(actions: Sequence[HandAction]) -> list[dict[str, Any]]:
    """Small dicts for logs/tests -- never used in the observation."""
    return [
        {"kind": a.kind, "label": a.label, "score": round(a.score, 1),
         "hand_type": a.hand_type, "level": a.level}
        for a in actions
    ]
