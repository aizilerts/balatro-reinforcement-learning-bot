"""Gymnasium + Stable-Baselines3 environment for the shop half of a run.

The split is the point.  :class:`~rl_upgrade.player.GreedyScorePlayer` keeps
playing the cards -- its ``Game.preview_play`` is exact and ~12 us, so card
selection is the one thing worth *not* learning.  The learned policy owns only
the shop / pack / blind-select decisions: about 34 flat actions and ~60
decisions per run instead of hundreds of card subsets.

:class:`~rl_upgrade.shopper.ShopEnv` already performs that split (it plays
whole rounds with the scripted player and stops at every shopper decision);
this module only wraps it as a Gymnasium MDP whose reward is paid per blind:

    blind_beaten      ``blind_reward`` x (ante / 8)      every blind cleared
    boss_beaten       ``boss_bonus`` x (ante / 8)        extra, when it's a boss
    hands_left        ``hands_left_reward`` x hands left  after the clearing hand
    interest          ``interest_reward`` x min($, 25)/25  flat, no ante scale
    score_progress    ``score_progress`` x min(chips/target, 1)
    win               ``win_bonus``                       once, on the eighth boss

``ante`` is the ante of the blind that just fell (``Run.ante`` has already
moved on when a boss dies, so the event captures it before the play).  The
chip term is capped at the blind's target, so a 10,000-chip overkill on a
300-chip blind pays the same as 301.

Priority is an invariant, not a preference: a blind clear is the unit.  The
boss bonus adds to it, and each auxiliary -- hands left, interest, chip
progress -- is worth less than the *ante-1* blind reward on its own, as is
their sum.  Nothing the shopper does with money, efficiency or near-misses can
out-earn actually clearing blinds.

There is deliberately no potential shaping here, so an episode's return is
readable straight off the events.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Sequence

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from torch import nn

from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from rl_upgrade.evaluate import TRAIN_SEEDS
from rl_upgrade.features import NUM_JOKER_IDS
from rl_upgrade.player import GreedyScorePlayer
from rl_upgrade.shopper import (
    ACTION_DIM,
    OBS_DIM,
    ShopEnv,
    ShopFeatures,
    action_mask,
    identity_columns,
    legal_actions_indexed,
)

#: Phases the learned policy owns; everything else belongs to the player.
POLICY_PHASES = ("blind_select", "shop", "pack_opening")


@dataclass(frozen=True)
class BlindClear:
    """One blind cleared by the hand player, captured as it falls.

    ``ShopEnv`` plays the whole round between shopper decisions and then cashes
    out, which resets ``hands_left`` and adds the payout to ``dollars`` -- the
    numbers a per-blind reward needs are already gone when the env sees the
    step, so they are recorded here instead.
    """

    ante: int
    """Ante of the blind that was just beaten (not the one after a boss)."""
    boss: bool
    hands_left: int
    dollars: int
    """Bankroll at the clear, before the blind payout."""
    chips_scored: float
    """Chips this hand added toward the blind."""
    target: float
    """The blind's chip target (0 when the engine does not expose it)."""


class _ClearingPlayer:
    """Wraps the hand player and records every blind clear it finishes.

    ``ShopEnv`` calls ``act`` once per hand played, so this sees the
    ``selecting_hand -> round_eval`` transition that clears a blind.  The
    reads used are plain attributes (~0.1 us each); boss-ness comes from the
    run's own counter because touching ``game.blind`` costs ~11 us.
    """

    def __init__(self, player: Any) -> None:
        self.player = player
        self.events: list[BlindClear] = []

    def act(self, run: Any) -> Any:
        ante = int(run.ante)
        bosses_before = int(run._bosses_cleared)
        chips_before = float(run.game.chips)
        target = float(getattr(run.game.blind, "chips", 0) or 0)
        try:
            return self.player.act(run)
        finally:
            if run.phase == "round_eval":
                self.events.append(BlindClear(
                    ante=ante,
                    boss=int(run._bosses_cleared) > bosses_before,
                    hands_left=int(run.game.hands_left),
                    dollars=int(run.dollars),
                    chips_scored=max(0.0, float(run.game.chips) - chips_before),
                    target=target,
                ))

    def drain(self) -> list[BlindClear]:
        """Take the clears recorded since the last call."""
        events, self.events = self.events, []
        return events

    def __getattr__(self, name: str) -> Any:
        return getattr(self.player, name)


class BalatroShopEnv(gym.Env):
    """One Balatro run, with the learner deciding only outside the round.

    ``reset`` starts a fresh run on the next seed from ``seeds`` (``TRAIN_*``
    by default, so validation and test seeds stay clean).  ``step`` takes a
    flat shop action, lets the greedy player finish the current round, and
    returns at the next shopper decision with the reward for whatever blinds
    that round cleared.  ``action_masks()`` is what ``sb3_contrib``'s
    ``MaskablePPO`` calls.
    """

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
        max_decisions: int = 400,
        max_engine_steps: int = 4000,
        quick_player: bool = False,
        features: ShopFeatures | None = None,
        player: Any = None,
    ) -> None:
        super().__init__()
        pool = list(seeds) if seeds is not None else list(TRAIN_SEEDS)
        if not pool:
            raise ValueError("BalatroShopEnv needs at least one seed")
        self.seed_pool = [str(s) for s in pool]
        self.rng = random.Random(int(seed))
        self._queue: list[str] = []
        # A blind clear is the unit; the auxiliaries are all below the ante-1
        # blind reward so money and efficiency cannot out-earn clearing.
        self.blind_reward = float(blind_reward)
        self.boss_bonus = float(boss_bonus)
        self.hands_left_reward = float(hands_left_reward)
        self.interest_reward = float(interest_reward)
        self.score_progress = float(score_progress)
        # 5x an ante-8 boss clear (0.25), the ratio the old boss_reward=1,
        # win_bonus=5 pair used.
        self.win_bonus = float(win_bonus)
        self.max_decisions = int(max_decisions)
        self.max_engine_steps = int(max_engine_steps)
        self.features = features or ShopFeatures()
        # Wrapped so every blind the player finishes is captured before CashOut
        # resets hands_left and pays out.
        self.player = _ClearingPlayer(player or GreedyScorePlayer(quick=quick_player))
        # value=None: the reward comes from blind events, not a potential.
        self.inner = ShopEnv(
            self.player,
            value=None,
            features=self.features,
            max_steps=self.max_engine_steps,
            seed=int(seed),
        )
        self.observation_space = spaces.Box(
            low=-1e6, high=1e6, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(ACTION_DIM)
        self.episode_seed = ""
        self.episodes = 0
        self.decisions = 0
        self.clears: list[BlindClear] = []
        self._win_paid = False

    # -- introspection ------------------------------------------------------
    @property
    def run(self) -> Any:
        """The live :class:`~rl_upgrade.sim.Run` (``None`` before reset)."""
        return self.inner.run

    def action_masks(self) -> np.ndarray:
        """Legal flat actions at the current decision point."""
        run = self.inner.run
        if run is None or run.done:
            return np.zeros(ACTION_DIM, dtype=bool)
        return action_mask(run)

    def legal_actions(self) -> dict[int, Any]:
        run = self.inner.run
        return {} if run is None or run.done else legal_actions_indexed(run)

    # -- gym API ------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng.seed(int(seed))
        self.episode_seed = self._next_seed()
        obs, _mask = self.inner.reset(self.episode_seed)
        run = self.inner.run
        self.player.drain()          # nothing can be owed across an episode
        self.clears = []
        self._win_paid = False
        self.decisions = 0
        self.episodes += 1
        info = {
            "seed": self.episode_seed,
            "phase": run.phase,
            "ante": int(run.ante),
            "bosses": int(getattr(run, "_bosses_cleared", 0)),
            "episode": self.episodes,
        }
        return np.asarray(obs, dtype=np.float32), info

    def step(self, action: int):
        if self.inner.run is None:
            raise RuntimeError("BalatroShopEnv.step() called before reset()")
        # Read the decision that is *about* to be made: after inner.step the run
        # has moved on, and the phase/action are what the metrics callback
        # needs to split shop decisions from blind and pack ones.
        run0 = self.inner.run
        phase_before = str(run0.phase)
        acts0 = legal_actions_indexed(run0) if phase_before in POLICY_PHASES else {}
        act_name = type(acts0[int(action)]).__name__ if int(action) in acts0 else ""
        obs, _mask, _shaped, _done, inner_info = self.inner.step(int(action))
        run = self.inner.run
        self.decisions += 1

        bosses = int(getattr(run, "_bosses_cleared", 0))
        clears = self.player.drain()
        self.clears.extend(clears)

        terminated = bool(run.done)
        truncated = bool(
            not terminated
            and (self.decisions >= self.max_decisions
                 or run.steps >= self.max_engine_steps)
        )
        reward = 0.0
        for clear in clears:
            scale = self._ante_scale(clear.ante)
            reward += self.blind_reward * scale
            if clear.boss:
                reward += self.boss_bonus * scale
            reward += self.hands_left_reward * clear.hands_left
            # Flat and continuous: it pays for money held, at any ante, and
            # $3 of bankroll is worth 3/25 of the first tier rather than zero.
            reward += self.interest_reward * min(clear.dollars, 25) / 25.0
            if clear.target > 0.0:
                reward += self.score_progress * min(
                    clear.chips_scored / clear.target, 1.0
                )
        if run.won and not self._win_paid:
            self._win_paid = True
            reward += self.win_bonus

        info = {
            "seed": self.episode_seed,
            "phase": run.phase,
            # Diagnostics: what was decided, and whether that decision was the
            # one that walked out of the shop (NextRound is the only way out).
            "kind": phase_before,
            "act": act_name,
            "shop_exit": bool(phase_before == "shop" and act_name == "NextRound"),
            "ante": int(run.ante),
            "bosses": bosses,
            "boss_cleared": sum(1 for c in clears if c.boss),
            "blinds_cleared": len(clears),
            "dollars": int(run.dollars),
            "won": bool(run.won),
            "dead": bool(run.dead),
            "fallback": bool(inner_info.get("fallback", False)),
            "decision": self.decisions,
        }
        return np.asarray(obs, dtype=np.float32), float(reward), terminated, truncated, info

    def _ante_scale(self, ante: int) -> float:
        """Reward multiplier for a blind at ``ante``: 1/8 at ante 1, 1 at ante 8.

        Linear on purpose.  A steeper curve (ante/8)**p, p > 1, shrinks the
        ante-1 unit the auxiliary weights are sized against, which would let
        banking out-earn clearing at the start of a run.
        """
        return max(1, int(ante)) / 8.0

    # -- seeds --------------------------------------------------------------
    def _next_seed(self) -> str:
        """Cycle through the pool in a shuffled order, so episodes differ."""
        if not self._queue:
            self._queue = list(self.seed_pool)
            self.rng.shuffle(self._queue)
        return self._queue.pop()


class ShopObsExtractor(BaseFeaturesExtractor):
    """Split the observation into numeric columns and joker-id columns.

    The shelf and pack rows carry raw joker catalogue ids (0..~150).  Feeding
    those straight into an MLP as numbers is meaningless, so they go through a
    small embedding while every other column stays numeric -- the same trick
    :class:`~rl_upgrade.ppo.ShopPolicyNet` uses, wired into SB3 instead.
    """

    def __init__(
        self,
        observation_space: spaces.Space,
        features_dim: int = 128,
        id_emb: int = 8,
    ) -> None:
        super().__init__(observation_space, features_dim)
        n = int(np.prod(observation_space.shape))
        cols = torch.as_tensor(identity_columns(), dtype=torch.long)
        keep = torch.ones(n, dtype=torch.bool)
        keep[cols] = False
        self.register_buffer("id_cols", cols, persistent=False)
        self.register_buffer("keep_cols", keep, persistent=False)
        self.id_emb = int(id_emb)
        self.id_table = nn.Embedding(NUM_JOKER_IDS, self.id_emb, padding_idx=0)
        width = int(keep.sum().item()) + len(cols) * self.id_emb
        self.net = nn.Sequential(nn.Linear(width, int(features_dim)), nn.ReLU())

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        ids = observations.index_select(1, self.id_cols).long()
        ids = ids.clamp_(0, NUM_JOKER_IDS - 1)
        emb = self.id_table(ids).flatten(1)
        x = torch.cat([observations[:, self.keep_cols], emb], dim=1)
        return self.net(x)


__all__ = ["BalatroShopEnv", "BlindClear", "POLICY_PHASES", "ShopObsExtractor"]
