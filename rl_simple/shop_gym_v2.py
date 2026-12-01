"""Full-Observability Gymnasium + Stable-Baselines3 Shop Environment (V2).

Key Upgrades over V1:
1. Feature extraction via :class:`~rl_simple.shop_features_v2.ShopFeaturesV2` (OBS_DIM_V2 = 380).
2. Expanded action space ACTION_DIM_V2 = 53 covering:
   - BuyCard(0..9) [0..9]
   - SellJoker(0..7) [10..17]
   - OpenBooster(0..4) [18..22]
   - PickPackCard(0..4 via tarot_targeter) [23..27]
   - Reroll [28]
   - Continue (NextRound / SelectBlind) [29]
   - Skip (SkipBlind / SkipPack) [30]
   - RedeemVoucher(0..3) [31..34]
   - UseConsumable(0..3 via tarot_targeter) [35..38]
   - SellConsumable(0..3) [39..42]
   - BuyAndUse(0..9) [43..52] for Planets and no-target cards on shelf (even when consumables full).
3. 80/20 CheckpointArchive reset mix (p_archive=0.25) balanced by ante.
4. Convex ante + win-dominated reward:
   - 0.50 * (ante / 8)**2 per blind cleared
   - +0.35 * (ante / 8)**2 per boss cleared
   - +10.0 on Ante-8 win
   - +0.05 * min(1.0, chips / target) ONLY on loss.
5. Default hand player: Upgraded GreedyScorePlayer(order_jokers=True, use_tarots=True).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from jackdaw.core.game import Game, IllegalActionError
from jackdaw.engine.actions import (
    Action,
    BuyAndUse,
    BuyCard,
    CashOut,
    NextRound,
    OpenBooster,
    PickPackCard,
    RedeemVoucher,
    Reroll,
    SelectBlind,
    SellCard,
    SkipBlind,
    SkipPack,
    UseConsumable,
)
from rl_upgrade.evaluate import TRAIN_SEEDS
from rl_upgrade.joker_value import SCALING, UTILITY, joker_power, joker_stats
from rl_upgrade.player import GreedyScorePlayer
from rl_upgrade.shopper import PLANETS
from rl_upgrade.sim import Run

from .archive import CheckpointArchive, CheckpointRecord
from .shop_features_v2 import OBS_DIM_V2, ShopFeaturesV2
from .tarot_targeter import (
    NO_TARGET_SPECTRALS,
    NO_TARGET_TAROTS,
    is_tarot_or_spectral,
    tarot_action_for_consumable,
    tarot_action_for_pack,
    validate_action,
)

#: Phases the learned shop policy owns; selecting_hand and round_eval belong to player/env.
POLICY_PHASES = ("blind_select", "shop", "pack_opening")

# Flat action layout
A_BUY = 0          # 0..9: BuyCard(0..9)
A_SELL_JOKER = 10  # 10..17: SellCard(area="jokers", card_index=0..7)
A_OPEN = 18        # 18..22: OpenBooster(0..4)
A_PICK = 23        # 23..27: PickPackCard(0..4 via tarot_targeter)
A_REROLL = 28      # 28: Reroll
A_CONTINUE = 29    # 29: NextRound / SelectBlind
A_SKIP = 30        # 30: SkipBlind / SkipPack
A_VOUCHER = 31     # 31..34: RedeemVoucher(0..3)
A_USE = 35         # 35..38: UseConsumable(0..3 via tarot_targeter)
A_SELL_CONS = 39   # 39..42: SellCard(area="consumables", card_index=0..3)
A_BUY_AND_USE = 43 # 43..52: BuyAndUse(shop_index=0..9)
A_REPLACE_SHOP = 53 # 53..62: ReplaceJokerShop(shop_index=0..9)
A_REPLACE_PACK = 63 # 63..67: ReplaceJokerPack(card_index=0..4)
ACTION_DIM_V2 = 68

FOOD_JOKERS = frozenset({
    "j_popcorn", "j_gros_michel", "j_ice_cream", "j_turtle_bean", "j_seltzer"
})

ECON_JOKERS = frozenset({
    "j_golden", "j_delayed_grat", "j_to_the_moon", "j_cloud_9", "j_rocket",
    "j_satellite", "j_gift", "j_egg", "j_ticket", "j_faceless", "j_rough_gem",
    "j_mail", "j_trading"
})

XMULT_JOKER_KEYS = frozenset({
    "j_cavendish", "j_constellation", "j_card_sharp", "j_polite", "j_blackboard",
    "j_driver_license", "j_drivers_license", "j_steel_joker", "j_duo", "j_trio",
    "j_family", "j_order", "j_tribe", "j_baron", "j_ancient", "j_camp", "j_campfire",
    "j_ramen", "j_bloodstone", "j_acrobat", "j_sock_and_buskin", "j_swashbuckler",
    "j_throwback", "j_the_idol", "j_idol", "j_flower_pot", "j_blueprint", "j_brainstorm",
    "j_hit_the_road", "j_canio", "j_caino", "j_triboulet", "j_glass", "j_glass_joker",
    "j_obelisk", "j_seeing_double", "j_lucky_cat", "j_hologram", "j_vampire",
    "j_baseball", "j_loyalty_card", "j_stencil", "j_yorick", "j_madness", "j_photograph"
})


@dataclass(frozen=True)
class ReplaceJokerShop:
    victim_index: int
    shop_index: int


@dataclass(frozen=True)
class ReplaceJokerPack:
    victim_index: int
    card_index: int


def select_replace_victim(game: Any, ante: int = 1) -> int | None:
    """Pick lowest-priority non-Negative, non-Eternal owned joker to sell.

    Priority order (lowest sold first):
    - Tier 0: Decaying food jokers (j_popcorn, j_gros_michel, j_ice_cream...)
    - Tier 1: Plain flat mult / flat chips (not in SCALING, not in XMULT, not in UTILITY/ECON)
    - Tier 2: Economy / utility jokers
    - Tier 3: Scaling jokers (SCALING)
    - Tier 4: xMult jokers (XMULT_JOKER_KEYS or xm > 1.001)
    - Tier 5: Copy / positional (j_blueprint, j_brainstorm)

    Critical Balatro rule: Never pick a Negative joker (selling Negative reduces joker_slots by 1, freeing 0 slots).
    Never pick an Eternal joker (cannot be sold).
    """
    jokers = getattr(game, "jokers", []) or []
    if not jokers:
        return None

    eligible: list[tuple[int, tuple[int, float]]] = []
    for i, j in enumerate(jokers):
        if getattr(j, "edition", None) == "negative":
            continue
        if getattr(j, "eternal", False):
            continue
        k = str(getattr(j, "key", "") or "")
        xm, m, c = joker_stats(j)

        if k in ("j_blueprint", "j_brainstorm"):
            tier = 5
        elif k in XMULT_JOKER_KEYS or xm > 1.001:
            tier = 4
        elif k in SCALING and k not in FOOD_JOKERS:
            tier = 3
        elif k in UTILITY or k in ECON_JOKERS:
            tier = 2
        elif k in FOOD_JOKERS:
            tier = 0
        else:
            tier = 1

        pwr = joker_power(j, 0.0, ante)
        eligible.append((i, (tier, pwr)))

    if not eligible:
        return None

    # Minimum tier, minimum power, maximum index (sell latest slot first on tie)
    best_victim = min(eligible, key=lambda x: (x[1][0], x[1][1], -x[0]))
    return best_victim[0]


def is_no_target_card(key: str) -> bool:
    return key in NO_TARGET_TAROTS or key in NO_TARGET_SPECTRALS


def legal_actions_indexed_v2(run: Run) -> dict[int, Action]:
    """Map flat action IDs to validated engine Action objects."""
    out: dict[int, Action] = {}
    game = run.game
    phase = run.phase
    if phase not in POLICY_PHASES or run.done:
        return out

    legals = list(run.legal())
    dollars = run.dollars

    for a in legals:
        try:
            if isinstance(a, BuyCard) and 0 <= a.shop_index < 10:
                out.setdefault(A_BUY + a.shop_index, a)
            elif isinstance(a, BuyAndUse) and 0 <= a.shop_index < 10:
                out.setdefault(A_BUY_AND_USE + a.shop_index, a)
                # If BuyCard was blocked (e.g. consumables full), route A_BUY to BuyAndUse
                out.setdefault(A_BUY + a.shop_index, a)
            elif isinstance(a, SellCard):
                if a.area == "jokers" and 0 <= a.card_index < 8:
                    out.setdefault(A_SELL_JOKER + a.card_index, a)
                elif a.area == "consumables" and 0 <= a.card_index < 4:
                    out.setdefault(A_SELL_CONS + a.card_index, a)
            elif isinstance(a, OpenBooster) and 0 <= a.card_index < 5:
                out.setdefault(A_OPEN + a.card_index, a)
            elif isinstance(a, PickPackCard) and 0 <= a.card_index < 5:
                if 0 <= a.card_index < len(game.pack_cards):
                    pk_card = game.pack_cards[a.card_index]
                    pk_key = str(getattr(pk_card, "key", "") or "")
                    if is_tarot_or_spectral(pk_key):
                        target_act = tarot_action_for_pack(game, a.card_index, pk_key)
                        if target_act is not None:
                            out.setdefault(A_PICK + a.card_index, target_act)
                            continue
                out.setdefault(A_PICK + a.card_index, a)
            elif isinstance(a, Reroll):
                out.setdefault(A_REROLL, a)
            elif isinstance(a, (NextRound, SelectBlind)):
                out.setdefault(A_CONTINUE, a)
            elif isinstance(a, (SkipBlind, SkipPack)):
                out.setdefault(A_SKIP, a)
            elif isinstance(a, RedeemVoucher) and 0 <= a.card_index < 4:
                out.setdefault(A_VOUCHER + a.card_index, a)
            elif isinstance(a, UseConsumable) and 0 <= a.card_index < 4:
                if 0 <= a.card_index < len(game.consumables):
                    c_card = game.consumables[a.card_index]
                    c_key = str(getattr(c_card, "key", "") or "")
                    if is_tarot_or_spectral(c_key):
                        target_act = tarot_action_for_consumable(game, a.card_index, c_key)
                        if target_act is not None:
                            out.setdefault(A_USE + a.card_index, target_act)
                            continue
                out.setdefault(A_USE + a.card_index, a)
        except Exception:
            continue

    # Supplemental: If shop contains Planet or no-target card, expose BuyAndUse
    if phase == "shop":
        for i, c in enumerate(game.shop_jokers[:10]):
            key = str(getattr(c, "key", "") or "")
            cost = int(getattr(c, "cost", 99))
            if cost <= dollars and (key in PLANETS or is_no_target_card(key)):
                bu_act = BuyAndUse(shop_index=i)
                if (A_BUY_AND_USE + i) not in out:
                    if validate_action(game, bu_act):
                        out[A_BUY_AND_USE + i] = bu_act
                        out.setdefault(A_BUY + i, bu_act)

    # Supplemental: Replacement actions when joker slots are full
    jokers = list(game.jokers)
    non_neg_count = sum(1 for j in jokers if getattr(j, "edition", None) != "negative")
    max_non_neg_slots = int(getattr(game, "joker_slots", 5) or 5)
    slots_full = non_neg_count >= max_non_neg_slots

    if slots_full:
        victim_idx = select_replace_victim(game, int(run.ante))
        if victim_idx is not None and 0 <= victim_idx < len(jokers):
            victim = jokers[victim_idx]
            v_sell = float(getattr(victim, "sell_cost", 0) or 0)
            avail_dollars = dollars + v_sell

            if phase == "shop":
                shelf = list(game.shop_jokers)
                for s_idx in range(min(10, len(shelf))):
                    card = shelf[s_idx]
                    k = str(getattr(card, "key", "") or "")
                    c_cost = float(getattr(card, "cost", 99) or 99)
                    ed = getattr(card, "edition", None)
                    if k.startswith("j_") and ed != "negative" and avail_dollars >= c_cost:
                        out[A_REPLACE_SHOP + s_idx] = ReplaceJokerShop(victim_index=victim_idx, shop_index=s_idx)

            elif phase == "pack_opening":
                p_cards = list(game.pack_cards)
                for p_idx in range(min(5, len(p_cards))):
                    card = p_cards[p_idx]
                    k = str(getattr(card, "key", "") or "")
                    ed = getattr(card, "edition", None)
                    if k.startswith("j_") and ed != "negative":
                        out[A_REPLACE_PACK + p_idx] = ReplaceJokerPack(victim_index=victim_idx, card_index=p_idx)

    return out


def action_mask_v2(run: Run) -> np.ndarray:
    """Legal action mask for ACTION_DIM_V2."""
    mask = np.zeros(ACTION_DIM_V2, dtype=bool)
    if run is None or run.done:
        return mask
    for idx in legal_actions_indexed_v2(run).keys():
        if 0 <= idx < ACTION_DIM_V2:
            mask[idx] = True
    return mask


@dataclass(frozen=True)
class BlindClear:
    """One blind cleared by the hand player."""
    ante: int
    boss: bool
    hands_left: int
    dollars: int
    chips_scored: float
    target: float


class _ClearingPlayer:
    """Wraps hand player to capture blind clears as they happen."""

    def __init__(self, player: Any) -> None:
        self.player = player
        self.events: list[BlindClear] = []

    def act(self, run: Any) -> Any:
        ante = int(run.ante)
        bosses_before = int(getattr(run, "_bosses_cleared", 0))
        chips_before = float(run.game.chips)
        target = float(getattr(run.game.blind, "chips", 0) or 0)
        try:
            return self.player.act(run)
        finally:
            if run.phase == "round_eval":
                chips_scored = max(0.0, float(run.game.chips) - chips_before)
                self.events.append(
                    BlindClear(
                        ante=ante,
                        boss=int(getattr(run, "_bosses_cleared", 0)) > bosses_before,
                        hands_left=int(run.game.hands_left),
                        dollars=int(run.dollars),
                        chips_scored=chips_scored,
                        target=target,
                    )
                )
                if not hasattr(run, "_last_best_hand_score") or getattr(run, "_last_best_hand_score", 0.0) <= 0.0:
                    run._last_best_hand_score = chips_scored
                    run._last_hands_used = 1
                    run._last_blind_chips_per_hand = chips_scored

    def drain(self) -> list[BlindClear]:
        events, self.events = self.events, []
        return events

    def __getattr__(self, name: str) -> Any:
        return getattr(self.player, name)


class BalatroShopEnvV2(gym.Env):
    """Full-Observability Balatro Shop Environment V2."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        seeds: Sequence[str] | None = None,
        seed: int = 0,
        archive: CheckpointArchive | None = None,
        p_archive: float = 0.25,
        balanced_by: str = "ante",
        blind_reward: float = 0.50,
        boss_bonus: float = 0.35,
        win_bonus: float = 4.0,
        loss_progress: float = 0.10,
        max_decisions: int = 400,
        max_engine_steps: int = 4000,
        quick_player: bool = False,
        features: ShopFeaturesV2 | None = None,
        player: Any = None,
    ) -> None:
        super().__init__()
        pool = list(seeds) if seeds is not None else list(TRAIN_SEEDS)
        if not pool:
            raise ValueError("BalatroShopEnvV2 needs at least one seed")
        self.seed_pool = [str(s) for s in pool]
        self.rng = random.Random(int(seed))
        self._queue: list[str] = []

        self.archive = archive
        self.p_archive = float(p_archive)
        self.balanced_by = str(balanced_by)

        # Convex ante + win-dominated reward weights
        self.blind_reward = float(blind_reward)
        self.boss_bonus = float(boss_bonus)
        self.win_bonus = float(win_bonus)
        self.loss_progress = float(loss_progress)

        self.max_decisions = int(max_decisions)
        self.max_engine_steps = int(max_engine_steps)
        self.features = features or ShopFeaturesV2()

        # Upgraded GreedyScorePlayer with tarot support, joker ordering, and tactical mode
        default_player = GreedyScorePlayer(
            allow_discards=True,
            quick=quick_player,
            order_jokers=True,
            use_tarots=True,
            tactical_mode=True,
        )
        self.player = _ClearingPlayer(player or default_player)

        self.observation_space = spaces.Box(
            low=-1e6, high=1e6, shape=(OBS_DIM_V2,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(ACTION_DIM_V2)

        self.run: Run | None = None
        self.episode_seed = ""
        self.episodes = 0
        self.decisions = 0
        self.clears: list[BlindClear] = []
        self._win_paid = False
        self._loss_paid = False
        self._from_archive = False
        self._archive_record: CheckpointRecord | None = None

        # Live training statistics tracking
        self._stats_decisions = 0
        self._stats_buys = 0
        self._stats_replaces = 0
        self._stats_tarots = 0
        self._stats_packs = 0
        self._stats_rerolls = 0
        self._stats_exit_bankrolls: list[int] = []
        self._stats_wins_fresh = 0
        self._stats_wins_archive = 0

    # -- introspection ------------------------------------------------------
    def action_masks(self) -> np.ndarray:
        if self.run is None or self.run.done:
            return np.zeros(ACTION_DIM_V2, dtype=bool)
        return action_mask_v2(self.run)

    def legal_actions(self) -> dict[int, Action]:
        if self.run is None or self.run.done:
            return {}
        return legal_actions_indexed_v2(self.run)

    def set_p_archive(self, p: float) -> None:
        """Anneal archive sampling probability."""
        self.p_archive = float(p)

    def get_episode_stats(self, reset: bool = True) -> dict[str, Any]:
        """Return and optionally reset live step/action/win metrics."""
        stats = {
            "decisions": self._stats_decisions,
            "buys": self._stats_buys,
            "replaces": self._stats_replaces,
            "tarots": self._stats_tarots,
            "packs": self._stats_packs,
            "rerolls": self._stats_rerolls,
            "exit_bankrolls": list(self._stats_exit_bankrolls),
            "wins_fresh": self._stats_wins_fresh,
            "wins_archive": self._stats_wins_archive,
        }
        if reset:
            self._stats_decisions = 0
            self._stats_buys = 0
            self._stats_replaces = 0
            self._stats_tarots = 0
            self._stats_packs = 0
            self._stats_rerolls = 0
            self._stats_exit_bankrolls.clear()
            self._stats_wins_fresh = 0
            self._stats_wins_archive = 0
        return stats

    # -- gym API ------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng.seed(int(seed))

        use_archive = (
            self.archive is not None
            and len(self.archive) > 0
            and self.rng.random() < self.p_archive
        )
        if use_archive:
            try:
                record = self.archive.sample(
                    balanced_by=self.balanced_by, rng=self.rng
                )
                self.run = self.archive.restore(record, track_deck=True)
                self.episode_seed = record.root_seed
                self._from_archive = True
                self._archive_record = record
            except Exception:
                # Fallback to fresh seed if restore failed
                self.episode_seed = self._next_seed()
                self.run = Run.new(self.episode_seed)
                self._from_archive = False
                self._archive_record = None
        else:
            self.episode_seed = self._next_seed()
            self.run = Run.new(self.episode_seed)
            self._from_archive = False
            self._archive_record = None

        self._advance()
        self.player.drain()
        self.clears = []
        self._win_paid = False
        self._loss_paid = False
        self.decisions = 0
        self.episodes += 1

        obs = self.features.encode(self.run)
        info = {
            "seed": self.episode_seed,
            "phase": self.run.phase,
            "ante": int(self.run.ante),
            "bosses": int(getattr(self.run, "_bosses_cleared", 0)),
            "from_archive": self._from_archive,
            "episode": self.episodes,
        }
        return np.asarray(obs, dtype=np.float32), info

    def step(self, action: int):
        if self.run is None:
            raise RuntimeError("BalatroShopEnvV2.step() called before reset()")

        run0 = self.run
        phase_before = str(run0.phase)
        acts0 = legal_actions_indexed_v2(run0) if phase_before in POLICY_PHASES else {}
        act = acts0.get(int(action))
        fallback = False
        if act is None:
            fallback = True
            act = acts0.get(A_CONTINUE) or acts0.get(A_SKIP)
            if act is None:
                for a in run0.legal():
                    act = a
                    break

        act_name = type(act).__name__ if act is not None else ""
        before_steps = run0.steps
        if act is not None:
            try:
                run0.step(act)
            except IllegalActionError:
                fallback = True

        if run0.steps == before_steps:
            self._force(run0)

        self._advance()
        self.decisions += 1
        self._stats_decisions += 1

        # Action category tracking
        if (A_BUY <= action < A_BUY + 10) or (A_BUY_AND_USE <= action < A_BUY_AND_USE + 10):
            self._stats_buys += 1
        elif (A_REPLACE_SHOP <= action < A_REPLACE_SHOP + 10) or (A_REPLACE_PACK <= action < A_REPLACE_PACK + 5):
            self._stats_buys += 1
            self._stats_replaces += 1
        elif (A_USE <= action < A_USE + 4) or (A_PICK <= action < A_PICK + 5):
            self._stats_tarots += 1
        elif (A_OPEN <= action < A_OPEN + 5):
            self._stats_packs += 1
        elif action == A_REROLL:
            self._stats_rerolls += 1

        if phase_before == "shop" and act_name == "NextRound":
            self._stats_exit_bankrolls.append(int(run0.dollars))

        run = self.run
        clears = self.player.drain()
        self.clears.extend(clears)

        terminated = bool(run.done)
        truncated = bool(
            not terminated
            and (self.decisions >= self.max_decisions or run.steps >= self.max_engine_steps)
        )

        reward = 0.0
        # Smooth, well-conditioned reward for cleared blinds
        for clear in clears:
            ante_f = max(1, int(clear.ante)) / 8.0
            reward += (0.25 + 0.75 * ante_f)
            if clear.boss:
                reward += (0.25 * ante_f)

        # Win bonus on Ante-8 win
        if run.won and not self._win_paid:
            self._win_paid = True
            reward += self.win_bonus

        if terminated or truncated:
            if run.won:
                if self._from_archive:
                    self._stats_wins_archive += 1
                else:
                    self._stats_wins_fresh += 1

        # Loss progress bonus ONLY on episode loss
        if (terminated or run.dead) and not run.won and not self._loss_paid:
            self._loss_paid = True
            target = float(getattr(run.game.blind, "chips", 0) or 0)
            if target > 0.0:
                chips = max(0.0, float(getattr(run.game, "chips", 0) or 0))
                reward += self.loss_progress * min(chips / target, 1.0)

        obs = self.features.encode(run)
        info = {
            "seed": self.episode_seed,
            "phase": run.phase,
            "kind": phase_before,
            "act": act_name,
            "shop_exit": bool(phase_before == "shop" and act_name == "NextRound"),
            "ante": int(run.ante),
            "bosses": int(getattr(run, "_bosses_cleared", 0)),
            "boss_cleared": sum(1 for c in clears if c.boss),
            "blinds_cleared": len(clears),
            "dollars": int(run.dollars),
            "won": bool(run.won),
            "dead": bool(run.dead),
            "fallback": fallback,
            "from_archive": self._from_archive,
            "decision": self.decisions,
        }
        return np.asarray(obs, dtype=np.float32), float(reward), terminated, truncated, info

    # -- engine advance -----------------------------------------------------
    def _advance(self) -> None:
        run = self.run
        assert run is not None
        stalls = 0
        while not run.done and run.steps < self.max_engine_steps:
            ph = run.phase
            if ph == "round_eval":
                try:
                    run.step(CashOut())
                except IllegalActionError:
                    break
                continue
            if ph == "selecting_hand":
                before = run.steps
                try:
                    self.player.act(run)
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
            break

    @staticmethod
    def _force(run: Run) -> None:
        ph = run.phase
        try:
            if ph == "shop":
                run.step(NextRound())
            elif ph == "blind_select":
                run.step(SelectBlind())
            elif ph == "round_eval":
                run.step(CashOut())
            elif ph == "pack_opening":
                run.step(SkipPack())
            elif ph == "selecting_hand":
                from jackdaw.engine.actions import PlayHand
                run.step(PlayHand(card_indices=(0,)))
        except IllegalActionError:
            pass

    def _next_seed(self) -> str:
        if not self._queue:
            self._queue = list(self.seed_pool)
            self.rng.shuffle(self._queue)
        return self._queue.pop()


def make_shop_env_v2(
    rank: int,
    n_envs: int,
    seeds: Sequence[str] | None = None,
    base_seed: int = 0,
    **kwargs: Any,
) -> BalatroShopEnvV2:
    """Create a BalatroShopEnvV2 instance with disjoint seeds and RNG stream."""
    pool = list(seeds) if seeds is not None else list(TRAIN_SEEDS)
    worker_seeds = pool[rank::n_envs]
    worker_seed = int(base_seed) + 1013 * rank
    return BalatroShopEnvV2(seeds=worker_seeds, seed=worker_seed, **kwargs)


__all__ = [
    "A_BUY",
    "A_BUY_AND_USE",
    "A_CONTINUE",
    "A_OPEN",
    "A_PICK",
    "A_REROLL",
    "A_SELL_CONS",
    "A_SELL_JOKER",
    "A_SKIP",
    "A_USE",
    "A_VOUCHER",
    "ACTION_DIM_V2",
    "OBS_DIM_V2",
    "POLICY_PHASES",
    "BalatroShopEnvV2",
    "BlindClear",
    "action_mask_v2",
    "is_no_target_card",
    "legal_actions_indexed_v2",
    "make_shop_env_v2",
]
