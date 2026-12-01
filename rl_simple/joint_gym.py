"""Both halves of a run in one MDP: card play *and* shopping, one policy.

Why this exists
---------------
The two halves were trained separately only because each is cheap when the other
is scripted: the shop env replays whole rounds with a fixed player, and the hand
env hands every shop decision to ``HeuristicShopper``.  That split also makes the
halves blind to each other -- the shopper buys planets without knowing which
hands the card player will level (its planet valuation actually *prefers*
unleveled hands, so it spreads them), and the card player cannot influence what
gets bought.  A build and the play that uses it have to be learned together.

Action space (flat, masked by phase)
------------------------------------
    0 .. 11                  hand slots (play/discard candidates)
    12 .. 12 + ACTION_DIM-1  shop actions (buy/sell/open/pick/reroll/continue/
                             skip/voucher/use)

Only the live half is masked in, so ``argmax`` over the mask always means
something legal and ``HandObsMask``-style accidental cross-phase selections are
impossible.

Observation
-----------
``hand_encode`` block (state + candidate rows + live slots + joker ids) then the
shop block (``ShopFeatures.encode``) then a phase one-hot.  Both blocks carry
joker ids in their own columns; the policy net embeds both with one table (see
``JointObsExtractor``).

Reward
------
The same blind-clear reward both halves already use, so a joint return is
directly comparable with either half's report.
"""

from __future__ import annotations

import random
from typing import Any, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from jackdaw.core.game import IllegalActionError
from jackdaw.engine.actions import CashOut, NextRound, PlayHand, SelectBlind, SkipPack

from rl_upgrade.evaluate import TRAIN_SEEDS
from rl_upgrade.player import order_jokers_heuristic, use_planets
from rl_upgrade.runner import phase_of
from rl_upgrade.shopper import (
    ACTION_DIM,
    OBS_DIM as SHOP_OBS_DIM,
    ShopFeatures,
    legal_actions_indexed,
)
from rl_upgrade.sim import RED_DECK, Run

from .hand_candidates import (
    MAX_ACTIONS,
    OBS_DIM as HAND_OBS_DIM,
    HandAction,
    action_mask as hand_action_mask,
    encode as hand_encode,
    hand_actions,
)
from .shop_gym import BlindClear

#: The phases the joint policy owns.  Nothing is scripted except housekeeping.
HAND_PHASE = "selecting_hand"
SHOP_PHASES: tuple[str, ...] = ("shop", "blind_select", "pack_opening")
PHASES: tuple[str, ...] = (HAND_PHASE,) + SHOP_PHASES
PHASE_INDEX = {name: i for i, name in enumerate(PHASES)}
PHASE_BLOCK = len(PHASES)

#: Observation and action sizes of the joint MDP.
JOINT_OBS_DIM = HAND_OBS_DIM + SHOP_OBS_DIM + PHASE_BLOCK
JOINT_ACTION_DIM = MAX_ACTIONS + ACTION_DIM

#: Shop actions are offset past the hand slots.
SHOP_OFFSET = MAX_ACTIONS


class BalatroJointEnv(gym.Env):
    """One run; the learner makes every hand *and* every shop decision."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        seeds: Sequence[str] | None = None,
        seed: int = 0,
        blind_reward: float = 0.15,
        boss_bonus: float = 0.10,
        hands_left_reward: float = 0.0025,
        interest_reward: float = 0.006,
        score_progress: float = 0.002,
        win_bonus: float = 1.25,
        max_decisions: int = 800,
        max_engine_steps: int = 6000,
        features: ShopFeatures | None = None,
        back: str = RED_DECK,
    ) -> None:
        super().__init__()
        pool = list(seeds) if seeds is not None else list(TRAIN_SEEDS)
        if not pool:
            raise ValueError("BalatroJointEnv needs at least one seed")
        self.seed_pool = [str(s) for s in pool]
        self.rng = random.Random(int(seed))
        self._queue: list[str] = []
        self.blind_reward = float(blind_reward)
        self.boss_bonus = float(boss_bonus)
        self.hands_left_reward = float(hands_left_reward)
        self.interest_reward = float(interest_reward)
        self.score_progress = float(score_progress)
        self.win_bonus = float(win_bonus)
        self.max_decisions = int(max_decisions)
        self.max_engine_steps = int(max_engine_steps)
        self.back = str(back)
        self.features = features or ShopFeatures()
        self.observation_space = spaces.Box(
            low=-1e6, high=1e6, shape=(JOINT_OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(JOINT_ACTION_DIM)
        self.run: Run | None = None
        self.hand_acts: list[HandAction] = []
        self.shop_acts: dict[int, Any] = {}
        self.episode_seed = ""
        self.episodes = 0
        self.decisions = 0
        self.clears: list[BlindClear] = []
        self._win_paid = False
        self._last_bosses = 0

    # -- phase ------------------------------------------------------------
    @property
    def phase(self) -> str:
        return "" if self.run is None or self.run.done else phase_of(self.run.game)

    @property
    def is_hand_phase(self) -> bool:
        return self.phase == HAND_PHASE

    # -- introspection ------------------------------------------------------
    def action_masks(self) -> np.ndarray:
        mask = np.zeros(JOINT_ACTION_DIM, dtype=bool)
        if self.run is None or self.run.done:
            return mask
        if self.is_hand_phase:
            mask[:len(self.hand_acts)] = hand_action_mask(self.hand_acts)[
                :len(self.hand_acts)
            ]
        else:
            for idx in self.shop_acts:
                if 0 <= idx < ACTION_DIM:
                    mask[SHOP_OFFSET + idx] = True
        return mask

    def legal_actions(self) -> Any:
        """Hand slots at a hand decision, the shop's index map otherwise."""
        if self.run is None or self.run.done:
            return []
        return list(self.hand_acts) if self.is_hand_phase else dict(self.shop_acts)

    # -- gym API ------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng.seed(int(seed))
        self.episode_seed = self._next_seed()
        self.run = Run.new(self.episode_seed, back=self.back)
        self.decisions = 0
        self.clears = []
        self._win_paid = False
        self._last_bosses = int(getattr(self.run, "_bosses_cleared", 0))
        self.episodes += 1
        self._advance()
        self._prepare(self.run)
        self._refresh()
        info = {
            "seed": self.episode_seed,
            "phase": self.phase,
            "ante": int(self.run.ante),
            "episode": self.episodes,
        }
        return self._obs(), info

    def step(self, action: int):
        if self.run is None:
            raise RuntimeError("BalatroJointEnv.step() called before reset()")
        run = self.run
        a = int(action)
        info: dict[str, Any] = {"seed": self.episode_seed, "act": a, "phase": self.phase}
        clears_before = len(self.clears)

        label = ""
        if self.is_hand_phase:
            chosen = self.hand_acts[a] if 0 <= a < len(self.hand_acts) else None
            if chosen is not None:
                label = chosen.label
                info["hand_type"] = chosen.hand_type
                before = run.steps
                try:
                    run.step(chosen.action)
                except IllegalActionError:
                    info["refused"] = True
                if run.steps == before:
                    self._force(run)
            else:
                self._force(run)
                info["fallback"] = True
        else:
            idx = a - SHOP_OFFSET
            shop_action = self.shop_acts.get(idx)
            if shop_action is not None:
                label = f"shop:{idx}"
                before = run.steps
                try:
                    run.step(shop_action)
                except IllegalActionError:
                    info["refused"] = True
                if run.steps == before:
                    self._force(run)
            else:
                self._force(run)
                info["fallback"] = True
        info["label"] = label
        self.decisions += 1

        self._advance()
        self._prepare(run)
        self._refresh()

        reward = 0.0
        for clear in self.clears[clears_before:]:
            scale = max(1, int(clear.ante)) / 8.0
            reward += self.blind_reward * scale
            if clear.boss:
                reward += self.boss_bonus * scale
            reward += self.hands_left_reward * clear.hands_left
            reward += self.interest_reward * min(clear.dollars, 25) / 25.0
            if clear.target > 0.0:
                reward += self.score_progress * min(clear.chips_scored / clear.target, 1.0)
        if run.won and not self._win_paid:
            self._win_paid = True
            reward += self.win_bonus

        terminated = bool(run.done)
        truncated = bool(
            not terminated
            and (self.decisions >= self.max_decisions
                 or run.steps >= self.max_engine_steps)
        )
        info.update({
            "ante": int(run.ante),
            "blinds_cleared": len(self.clears) - clears_before,
            "dollars": int(run.dollars),
            "won": bool(run.won),
            "dead": bool(run.dead),
            "decision": self.decisions,
        })
        if terminated or truncated:
            info["ante_reached"] = int(run.ante)
        return self._obs(), float(reward), terminated, truncated, info

    # -- internals ----------------------------------------------------------
    @staticmethod
    def _prepare(run: Run) -> None:
        """Housekeeping both halves already got for free (planets, joker order).

        Kept free rather than learned so the joint agent is comparable with the
        card runs it is built on: those used planets and sorted jokers before
        every decision.
        """
        try:
            use_planets(run)
            order_jokers_heuristic(run)
        except Exception:
            pass

    def _refresh(self) -> None:
        run = self.run
        assert run is not None
        if run.done:
            self.hand_acts, self.shop_acts = [], {}
        elif self.is_hand_phase:
            self.hand_acts = hand_actions(run)
            self.shop_acts = {}
        else:
            self.hand_acts, self.shop_acts = [], legal_actions_indexed(run)

    def _obs(self) -> np.ndarray:
        if self.run is None or self.run.done:
            return np.zeros(JOINT_OBS_DIM, dtype=np.float32)
        hand_block = hand_encode(
            self.run, self.hand_acts if self.is_hand_phase else []
        )
        shop_block = self.features.encode(
            self.run, self.shop_acts if not self.is_hand_phase else {}
        )
        phase = np.zeros(PHASE_BLOCK, dtype=np.float32)
        idx = PHASE_INDEX.get(self.phase)
        if idx is not None:
            phase[idx] = 1.0
        return np.concatenate([hand_block, shop_block, phase]).astype(np.float32)

    def _advance(self) -> None:
        """Walk the engine to the next decision the policy owns."""
        run = self.run
        assert run is not None
        for _ in range(self.max_engine_steps):
            if run.done or run.steps >= self.max_engine_steps:
                return
            ph = phase_of(run.game)
            if ph in PHASE_INDEX:
                return
            if ph == "round_eval":
                self._record_clear()
                try:
                    run.step(CashOut())
                except IllegalActionError:
                    return
                continue
            # Unknown phase: never spin, let the caller truncate.
            return

    def _record_clear(self) -> None:
        """Capture a blind *before* CashOut resets hands and pays out."""
        run = self.run
        assert run is not None
        game = run.game
        try:
            target = float(getattr(game.blind, "chips", 0) or 0.0)
        except Exception:
            target = 0.0
        chips = float(getattr(game, "chips", 0) or 0.0)
        bosses = int(getattr(run, "_bosses_cleared", 0))
        self.clears.append(BlindClear(
            ante=int(run.ante),
            boss=bosses > self._last_bosses,
            hands_left=int(getattr(game, "hands_left", 0) or 0),
            dollars=int(run.dollars),
            chips_scored=chips if target <= 0 else min(chips, target),
            target=target,
        ))
        self._last_bosses = bosses

    @staticmethod
    def _force(run: Run) -> None:
        """Never stall on a decision nobody resolved."""
        phase = phase_of(run.game)
        fallback = {
            "round_eval": CashOut,
            "shop": NextRound,
            "blind_select": SelectBlind,
            "pack_opening": SkipPack,
        }
        try:
            if phase == HAND_PHASE:
                run.step(PlayHand(card_indices=(0,)))
            elif phase in fallback:
                run.step(fallback[phase]())
        except IllegalActionError:
            pass

    def _next_seed(self) -> str:
        if not self._queue:
            self._queue = list(self.seed_pool)
            self.rng.shuffle(self._queue)
        return self._queue.pop()


def assert_layout() -> None:
    """Fail loudly if the two blocks ever stop adding up to the joint size."""
    if JOINT_OBS_DIM != HAND_OBS_DIM + SHOP_OBS_DIM + PHASE_BLOCK:
        raise AssertionError((JOINT_OBS_DIM, HAND_OBS_DIM, SHOP_OBS_DIM, PHASE_BLOCK))
    if JOINT_ACTION_DIM != MAX_ACTIONS + ACTION_DIM:
        raise AssertionError((JOINT_ACTION_DIM, MAX_ACTIONS, ACTION_DIM))
