"""The card-play MDP: the learner decides what to play and what to discard.

Mirror of :class:`~rl_simple.shop_gym.BalatroShopEnv` with the roles swapped.
There the greedy player finished every round and the learner only stepped
outside it; here the learner makes every ``selecting_hand`` decision and the
scripted shopper (:class:`~rl_upgrade.shopper.HeuristicShopper`) handles shop,
blind and pack -- so a card policy can be measured against the greedy player
with everything else held fixed.

The unit of reward is unchanged (per blind cleared, ante-scaled), which keeps
this comparable with the shop runs and keeps the invariant that no auxiliary
term can out-earn clearing an ante-1 blind.
"""

from __future__ import annotations

import random
from typing import Any, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from jackdaw.core.game import IllegalActionError
from jackdaw.engine.actions import CashOut, Discard, PlayHand

from rl_upgrade.evaluate import TRAIN_SEEDS
from rl_upgrade.player import (
    GreedyScorePlayer,
    SearchPlayer,
    best_play,
    choose_discard_indices,
    order_jokers_heuristic,
    use_planets,
)
from rl_upgrade.runner import ScriptedAgent, phase_of
from rl_upgrade.shopper import HeuristicShopper
from rl_upgrade.sim import RED_DECK, Run

from .hand_candidates import (
    MAX_ACTIONS,
    OBS_DIM,
    HandAction,
    _forced_card,
    action_mask,
    encode,
    greedy_choice,
    hand_actions,
)
from .shop_gym import BlindClear

#: The phase this env owns; everything else belongs to the scripted shopper.
POLICY_PHASE = "selecting_hand"
SHOP_PHASES = ("shop", "blind_select", "pack_opening")


class BalatroHandEnv(gym.Env):
    """One run, with the learner playing every hand and discard.

    ``step`` takes a slot index into :func:`~rl_simple.hand_candidates.hand_actions`,
    applies it, lets the shopper walk the shop, and returns at the next hand
    decision with the reward for any blinds that fell in between.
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
        shopper: Any = None,
        player_for_shop: Any = None,
        back: str = RED_DECK,
    ) -> None:
        super().__init__()
        pool = list(seeds) if seeds is not None else list(TRAIN_SEEDS)
        if not pool:
            raise ValueError("BalatroHandEnv needs at least one seed")
        self.seed_pool = [str(s) for s in pool]
        self.rng = random.Random(int(seed))
        self._queue: list[str] = []
        # Same sizes as the shop env: a blind clear is the unit, the
        # auxiliaries stay below an ante-1 blind (0.15 * 1/8 = 0.01875).
        self.blind_reward = float(blind_reward)
        self.boss_bonus = float(boss_bonus)
        self.hands_left_reward = float(hands_left_reward)
        self.interest_reward = float(interest_reward)
        self.score_progress = float(score_progress)
        self.win_bonus = float(win_bonus)
        self.max_decisions = int(max_decisions)
        self.max_engine_steps = int(max_engine_steps)
        self.back = str(back)
        # The greedy is here only so ScriptedAgent has a route for a phase the
        # learner does not own; it is never called at selecting_hand.
        self.shop_agent = ScriptedAgent(
            player_for_shop or GreedyScorePlayer(quick=True),
            shopper or HeuristicShopper(),
        )
        self.observation_space = spaces.Box(
            low=-1e6, high=1e6, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(MAX_ACTIONS)
        self.run: Run | None = None
        self.actions: list[HandAction] = []
        self.episode_seed = ""
        self.episodes = 0
        self.decisions = 0
        self.clears: list[BlindClear] = []
        self._win_paid = False
        self._last_bosses = 0

    # -- introspection ------------------------------------------------------
    def action_masks(self) -> np.ndarray:
        if self.run is None or self.run.done:
            return np.zeros(MAX_ACTIONS, dtype=bool)
        return action_mask(self.actions)

    def legal_actions(self) -> list[HandAction]:
        return [] if self.run is None or self.run.done else list(self.actions)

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
        self.actions = hand_actions(self.run) if not self.run.done else []
        info = {
            "seed": self.episode_seed,
            "phase": str(self.run.phase),
            "ante": int(self.run.ante),
            "episode": self.episodes,
            "candidates": len(self.actions),
        }
        return self._obs(), info

    def step(self, action: int):
        if self.run is None:
            raise RuntimeError("BalatroHandEnv.step() called before reset()")
        run = self.run
        slot = int(action)
        info: dict[str, Any] = {"seed": self.episode_seed, "slot": slot}
        chosen = self.actions[slot] if 0 <= slot < len(self.actions) else None

        clears_before = len(self.clears)
        if chosen is None:
            # Only reachable from an external caller; the mask never offers it.
            chosen = self.actions[0] if self.actions else None
            info["fallback"] = True
        if chosen is not None:
            before = run.steps
            try:
                self._apply(chosen)
            except IllegalActionError:
                info["refused"] = True
            if run.steps == before:
                self._force(run)
        self.decisions += 1

        self._advance()
        self._prepare(run)
        self.actions = hand_actions(run) if not run.done else []

        reward = 0.0
        for clear in self.clears[clears_before:]:
            scale = max(1, int(clear.ante)) / 8.0
            reward += self.blind_reward * scale
            if clear.boss:
                reward += self.boss_bonus * scale
            reward += self.hands_left_reward * clear.hands_left
            reward += self.interest_reward * min(clear.dollars, 25) / 25.0
            if clear.target > 0.0:
                reward += self.score_progress * min(
                    clear.chips_scored / clear.target, 1.0
                )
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
            "phase": str(run.phase),
            "ante": int(run.ante),
            "kind": chosen.kind if chosen is not None else "",
            "act": chosen.label if chosen is not None else "",
            "hand_type": chosen.hand_type if chosen is not None else "",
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
        """Free actions every arm gets: spend planets, sort jokers.

        The greedy does this at the top of every hand decision, so a policy
        that skipped it would be playing a different (weaker) game -- the
        comparison has to hold the housekeeping fixed.
        """
        try:
            use_planets(run)
            game = run.game
            if len(game.jokers) >= 2:
                from rl_upgrade.player import has_positional_or_xmult, optimize_joker_order
                if has_positional_or_xmult(game.jokers):
                    from .hand_candidates import _forced_card
                    best_now = best_play(game, forced=_forced_card(game))
                    if best_now.combo:
                        for a in optimize_joker_order(game, best_now.combo, max_evals=16):
                            try:
                                run.step(a)
                            except IllegalActionError:
                                break
                else:
                    order_jokers_heuristic(run)
        except Exception:
            pass

    def _obs(self) -> np.ndarray:
        if self.run is None or self.run.done:
            return np.zeros(OBS_DIM, dtype=np.float32)
        return encode(self.run, self.actions)

    def _apply(self, chosen: HandAction) -> None:
        assert self.run is not None
        self.run.step(chosen.action)

    def _advance(self) -> None:
        """Let everyone but the learner act, stopping at the next hand decision."""
        run = self.run
        assert run is not None
        stalls = 0
        while not run.done and run.steps < self.max_engine_steps:
            phase = phase_of(run.game)
            if phase == POLICY_PHASE:
                return
            if phase == "round_eval":
                self._record_clear()
                try:
                    run.step(CashOut())
                except IllegalActionError:
                    break
                continue
            if phase in SHOP_PHASES:
                before = run.steps
                try:
                    self.shop_agent.act(run)
                except IllegalActionError:
                    self._force(run)
                if run.steps == before:
                    stalls += 1
                    self._force(run)
                    if stalls > 5:
                        break
                else:
                    stalls = 0
                continue
            # Unknown phase: never spin, let the caller truncate.
            break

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
        """Never stall on a decision nobody owns."""
        from jackdaw.engine.actions import NextRound, PlayHand, SelectBlind, SkipPack

        phase = phase_of(run.game)
        fallback = {
            "round_eval": CashOut,
            "shop": NextRound,
            "blind_select": SelectBlind,
            "pack_opening": SkipPack,
        }
        try:
            if phase == POLICY_PHASE:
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


def greedy_decision(run: Any) -> tuple[str, tuple[int, ...]]:
    """The greedy player's choice at this hand decision, *without* stepping.

    ``GreedyScorePlayer.act`` advances the run itself and returns a
    ``DecisionInfo``, so calling it to find out what it *would* do both plays a
    hand and answers nothing.  The rule itself lives next to the action set.
    """
    game = run.game
    best = best_play(game, _forced_card(game))
    return greedy_choice(game, best)


def slot_for_action(actions: Sequence[HandAction], action: Any) -> int | None:
    """Which slot *is* this engine action, or ``None`` when the set lacks it.

    Matching is by kind and card set (card order carries no meaning), which is
    what makes an engine action comparable to a proposal at all.
    """
    if isinstance(action, PlayHand):
        kind = "play"
    elif isinstance(action, Discard):
        kind = "discard"
    else:
        return None
    cards = tuple(int(i) for i in (getattr(action, "card_indices", ()) or ()))
    if not cards:
        return None
    want = tuple(sorted(cards))
    for slot, act in enumerate(actions):
        if act.kind == kind and tuple(sorted(act.combo)) == want:
            return slot
    return None


def search_slot(run: Any, actions: Sequence[HandAction],
                search: SearchPlayer) -> int | None:
    """What the search teacher would do here, as a slot (or ``None``).

    ``SearchPlayer.choose`` samples on clones of the run, so asking it what it
    would do leaves the real run at the same ``steps`` -- the same contract
    :func:`greedy_slot` keeps.  Search may still name a combo the candidate set
    dropped (it ranks six plays and four discards before this env trims to
    eight and three), so ``None`` is a real answer and the caller counts it.
    """
    if not actions:
        return None
    picked, _info = search.choose(run)
    if not picked:
        return None
    return slot_for_action(actions, picked[0])


def greedy_slot(run: Any, actions: Sequence[HandAction]) -> int:
    """Which slot the greedy player would pick -- the greedy BC label.

    Matching is by action, not by score: the greedy may discard while a
    higher-scoring play exists, and that preference is exactly what the warm
    start should copy.
    """
    if not actions:
        return 0
    kind, cards = greedy_decision(run)
    if not cards:
        return 0
    for slot, act in enumerate(actions):
        if act.kind != kind:
            continue
        if tuple(int(i) for i in act.combo) == tuple(sorted(cards)):
            return slot
    # Discards can differ by ordering only; fall back to set equality.
    want = set(cards)
    for slot, act in enumerate(actions):
        if act.kind == kind and set(act.combo) == want:
            return slot
    return 0
