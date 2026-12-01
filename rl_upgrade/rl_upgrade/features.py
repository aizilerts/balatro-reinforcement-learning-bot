"""State encoder for the fortune teller.

The encoder deliberately reuses Jackdaw's own entity observation
(``encode_observation``, 3 us): it already exposes the 235-dim global context
and one 15-dim row per joker carrying the joker's *internal counters* (mult,
x_mult, chips, extra, position, edition, sell value, ...).  On top of it we add
the two things the stock observation lacks:

* **remaining deck contents** as a 52-bin (rank x suit) histogram, tracked
  incrementally by :class:`rl_upgrade.sim.Run` (``Game.deck`` itself costs
  ~0.7 ms, too much for search);
* **the upcoming boss** as a categorical id, read once per ante from the
  canonical snapshot and cached on the run (``Game.blind`` is an empty
  placeholder at the blind-select screen).

Jokers are a set, so the network gets them as a padded sequence with a mask,
their catalogue id (for an embedding), and their slot position (order matters).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from jackdaw.core.game import Game
from jackdaw.engine.data import load
from jackdaw.env.observation import D_GLOBAL, D_JOKER, encode_observation

from .sim import RANKS, SUITS, Run

_CENTERS: dict[str, Any] = load("centers")
_BLINDS: dict[str, Any] = load("blinds")

#: Joker catalogue ids start at 1 so 0 can mean "no joker / padding".
JOKER_KEYS: tuple[str, ...] = tuple(sorted(k for k in _CENTERS if k.startswith("j_")))
JOKER_ID: dict[str, int] = {k: i + 1 for i, k in enumerate(JOKER_KEYS)}
NUM_JOKER_IDS: int = len(JOKER_KEYS) + 1  # ~151, the 150 jokers + padding

BLIND_KEYS: tuple[str, ...] = tuple(sorted(_BLINDS))
BLIND_ID: dict[str, int] = {k: i + 1 for i, k in enumerate(BLIND_KEYS)}
NUM_BLIND_IDS: int = len(BLIND_KEYS) + 1

MAX_JOKERS = 5
NUM_RANKS = len(RANKS)  # 13
NUM_SUITS = len(SUITS)  # 4
DECK_DIM = NUM_RANKS * NUM_SUITS  # 52

# Extra scalar features appended to the engine's global context.
EXTRA_GLOBAL = 24 + NUM_RANKS + NUM_SUITS  # 41

#: One-hot partners of the blind-id embedding, kept for readability.
BLIND_ON_DECK = ("Small", "Big", "Boss")


@dataclass
class StateContext:
    """Cheap per-decision context shared by every search branch.

    ``deck_counts`` is the 52-bin histogram the run tracked when the round
    started.  During a simulated round it goes slightly stale (it does not see
    the cards drawn by the rollout) but it is *identical* for every candidate,
    which is what comparisons need.
    """

    deck_counts: list[int] | None = None
    deck_size: int = 0
    boss_key: str | None = None
    tags: tuple[str, ...] = ()

    def copy(self) -> "StateContext":
        return StateContext(
            deck_counts=list(self.deck_counts) if self.deck_counts is not None else None,
            deck_size=self.deck_size,
            boss_key=self.boss_key,
            tags=self.tags,
        )


def context_from_run(run: Run) -> StateContext:
    return StateContext(
        deck_counts=list(run.deck_counts) if run._deck_ready else None,
        deck_size=run.deck_size,
        boss_key=run.boss_key(),
        tags=run.tags,
    )


@dataclass
class Features:
    """Everything the value network sees about one state."""

    globals: np.ndarray          # (D_GLOBAL + EXTRA_GLOBAL,) float32
    jokers: np.ndarray           # (MAX_JOKERS, D_JOKER) float32, zero padded
    joker_ids: np.ndarray        # (MAX_JOKERS,) int64, 0 = padding
    joker_mask: np.ndarray       # (MAX_JOKERS,) float32
    boss_id: int
    blind_id: int
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def global_dim(self) -> int:
        return int(self.globals.shape[0])

    def as_batch(self) -> dict[str, np.ndarray]:
        return {
            "globals": self.globals[None, :],
            "jokers": self.jokers[None, :, :],
            "joker_ids": self.joker_ids[None, :],
            "joker_mask": self.joker_mask[None, :],
            "boss_id": np.array([self.boss_id], dtype=np.int64),
            "blind_id": np.array([self.blind_id], dtype=np.int64),
        }


class StateEncoder:
    """Game state -> :class:`Features`.  Stateless and cheap (~5 us)."""

    def __init__(self, max_jokers: int = MAX_JOKERS) -> None:
        self.max_jokers = max_jokers

    def encode(
        self,
        state: Game | Run,
        ctx: StateContext | None = None,
    ) -> Features:
        if isinstance(state, Run):
            if ctx is None:
                ctx = context_from_run(state)
            game = state.game
        else:
            game = state

        obs = encode_observation(game)
        g_engine = np.array(obs.global_context, dtype=np.float32, copy=True)

        jokers = np.zeros((self.max_jokers, D_JOKER), dtype=np.float32)
        counts = 0
        if obs.jokers.size:
            rows = np.asarray(obs.jokers, dtype=np.float32)
            counts = min(len(rows), self.max_jokers)
            jokers[:counts] = rows[:counts]

        joker_ids = np.zeros(self.max_jokers, dtype=np.int64)
        mask = np.zeros(self.max_jokers, dtype=np.float32)
        try:
            held = list(game.jokers)
        except Exception:
            held = []
        for i, j in enumerate(held[: self.max_jokers]):
            joker_ids[i] = JOKER_ID.get(str(j.key), 0)
            mask[i] = 1.0

        blind_key = ""
        try:
            blind_key = str(game.blind.key or "")
        except Exception:
            pass
        blind_id = BLIND_ID.get(blind_key, 0)
        boss_key = ctx.boss_key if ctx is not None else None
        boss_id = BLIND_ID.get(boss_key or "", 0)

        n_hand = int(obs.hand_cards.shape[0]) if obs.hand_cards.size else 0
        extras = self._extras(game, ctx, boss_key, counts, n_hand)
        glob = np.concatenate([g_engine, extras]).astype(np.float32, copy=False)

        return Features(
            globals=glob,
            jokers=jokers,
            joker_ids=joker_ids,
            joker_mask=mask,
            boss_id=boss_id,
            blind_id=blind_id,
            meta={
                "ante": int(game.ante),
                "round": int(game.round),
                "phase": game.phase.value,
                "blind_key": blind_key,
                "boss_key": boss_key,
                "dollars": int(game.dollars),
            },
        )

    # -- feature blocks ----------------------------------------------------
    def _extras(
        self,
        game: Game,
        ctx: StateContext | None,
        boss_key: str | None,
        n_jokers: int,
        n_hand: int,
    ) -> np.ndarray:
        out = np.zeros(EXTRA_GLOBAL, dtype=np.float32)
        ante = int(game.ante)
        rnd = int(game.round)
        phase = game.phase.value
        out[0] = ante / 8.0
        out[1 + (rnd % 3)] = 1.0
        try:
            blind = game.blind
            target = float(blind.chips or 0)
            is_boss = bool(blind.boss)
            on_deck = str(blind.key or "")
        except Exception:
            target, is_boss, on_deck = 0.0, False, ""
        chips = float(game.chips or 0)
        dollars = float(game.dollars)
        out[4] = 1.0 if is_boss else 0.0
        out[5] = min(dollars / 50.0, 2.0)
        out[6] = min(float(game.hands_left) / 4.0, 1.5)
        out[7] = min(float(game.discards_left) / 4.0, 1.5)
        out[8] = float(np.clip(chips / target, 0.0, 2.0)) if target > 0 else 0.0
        out[9] = float(np.log1p(target) / 12.0)
        out[10] = float(np.log1p(chips) / 15.0)
        out[11] = n_jokers / 5.0
        try:
            out[12] = len(game.consumables) / 2.0
        except Exception:
            pass
        deck_size = ctx.deck_size if ctx is not None and ctx.deck_size else 0
        out[13] = deck_size / 52.0
        out[14] = n_hand / 8.0
        out[15] = min(dollars // 5, 5) / 5.0
        out[16] = (ante - 1) / 8.0
        out[17] = 1.0 if (ctx is not None and ctx.boss_key) else 0.0
        out[18] = 1.0 if phase == "blind_select" else 0.0
        out[19] = 1.0 if phase == "shop" else 0.0
        out[20] = 1.0 if on_deck == "Boss" else 0.0
        out[21] = float(getattr(game, "hands_left", 0)) / 4.0
        out[22] = float(getattr(game, "discards_left", 0)) / 4.0
        out[23] = n_jokers / 5.0

        # Remaining deck composition.
        if ctx is not None and ctx.deck_counts is not None:
            counts = np.asarray(ctx.deck_counts, dtype=np.float32)
            ranks = counts.reshape(NUM_RANKS, NUM_SUITS).sum(axis=1) / 8.0
            suits = counts.reshape(NUM_RANKS, NUM_SUITS).sum(axis=0) / 13.0
            base = 24
            out[base: base + NUM_RANKS] = ranks
            out[base + NUM_RANKS: base + NUM_RANKS + NUM_SUITS] = suits
        return out


def deck_rank_counts(features: Features) -> np.ndarray:
    base = D_GLOBAL + 24
    return features.globals[base: base + NUM_RANKS]


def deck_suit_counts(features: Features) -> np.ndarray:
    base = D_GLOBAL + 24 + NUM_RANKS
    return features.globals[base: base + NUM_SUITS]


__all__ = [
    "BLIND_ID",
    "BLIND_KEYS",
    "DECK_DIM",
    "EXTRA_GLOBAL",
    "Features",
    "JOKER_ID",
    "JOKER_KEYS",
    "MAX_JOKERS",
    "NUM_BLIND_IDS",
    "NUM_JOKER_IDS",
    "StateContext",
    "StateEncoder",
    "context_from_run",
    "deck_rank_counts",
    "deck_suit_counts",
]
