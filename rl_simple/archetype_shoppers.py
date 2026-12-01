"""The 6 archetype shoppers for diverse trajectory harvesting and OOD evaluation.

1. heuristic     - HeuristicShopper (repo baseline)
2. scaling_first - Early scaling / xMult priority + $25 interest floor Ante 2+
3. planet_max    - Commits to 1 hand type by Ante 2; Planets + Celestial packs
4. econ_interest - Strict $25 reserve + econ jokers/tags; spend surplus Ante 4+
5. tarot_enhance - Arcana / Spectral packs + high-value Tarots via tarot_targeter
6. random_param  - Per-episode randomized thresholds and policy knobs
"""

from __future__ import annotations

import random
from typing import Any

from jackdaw.core.game import IllegalActionError
from jackdaw.engine.actions import (
    Action,
    BuyCard,
    NextRound,
    OpenBooster,
    PickPackCard,
    Reroll,
    SelectBlind,
    SellCard,
    SkipBlind,
    SkipPack,
    UseConsumable,
)

import rl_upgrade.shopper as S
from rl_upgrade.joker_value import SCALING, UTILITY, joker_power, joker_stats, owned_mult, weakest_owned
from rl_upgrade.shopper import (
    PLANETS,
    SKIP_TAG_THRESHOLD,
    TAG_VALUE,
    _PLANET_HAND,
    HeuristicShopper,
    legal_actions_indexed,
)
from rl_upgrade.sim import Run

from .shop_gym_v2 import ReplaceJokerPack, ReplaceJokerShop, select_replace_victim, XMULT_JOKER_KEYS
from .tarot_targeter import (
    is_tarot_or_spectral,
    tarot_action_for_consumable,
    tarot_action_for_pack,
    tarot_value,
)

HAND_ORDER = ["Flush", "Pair", "High Card", "Two Pair", "Three of a Kind", "Straight", "Full House", "Four of a Kind"]

ECON_JOKERS = frozenset({
    "j_golden", "j_rocket", "j_cloud_9", "j_mail_in_rebate", "j_to_the_moon",
    "j_delayed_gratification", "j_egg", "j_satellite", "j_trading", "j_faceless",
    "j_todo_list", "j_business",
})

ECON_TAGS = frozenset({"tag_economy", "tag_investment", "tag_gold", "tag_double", "tag_d_six"})


# ---------------------------------------------------------------------------
# 2. Scaling First Shopper
# ---------------------------------------------------------------------------

class ScalingShopper(HeuristicShopper):
    """Buy compounding power first, survivability second, $25 interest floor Ante 2+."""

    def __init__(self) -> None:
        super().__init__(buy_planets=True, open_packs=True, reroll_at=14)

    def select_blind(self, run: Run) -> None:
        # Protect interest floor Ante 2+
        self.reserve = 25 if run.ante >= 2 else 0
        super().select_blind(run)

    def _card_score(self, card: Any, ante: int) -> float:
        key = str(getattr(card, "key", ""))
        xm, m, c = joker_stats(card)
        if key in SCALING:
            return 1000.0 + 20.0 * xm + 2.0 * m
        if key in UTILITY:
            return 300.0
        if xm > 1.15:
            return 250.0 + 40.0 * xm
        if m >= 10.0:
            return 120.0 + m
        if m > 0.0:
            return 40.0 + m
        if c > 0.0:
            return 20.0 + c / 20.0
        return 0.0

    def _target_hand(self, run: Run) -> str:
        levels = getattr(run.game, "hand_levels", {}) or {}
        best, best_lvl = "", 1.0
        for hand in HAND_ORDER:
            hl = levels.get(hand)
            lvl = float(getattr(hl, "level", 1.0) or 1.0) if hl is not None else 1.0
            if lvl > best_lvl + 1e-9:
                best, best_lvl = hand, lvl
        return best or HAND_ORDER[0]

    def shop_action(self, run: Run) -> None:
        self.reserve = 25 if run.ante >= 2 else 0
        acts = legal_actions_indexed(run)
        game = run.game
        self.actions += 1

        # 1. Use held planets immediately
        for i, cons in enumerate(game.consumables):
            idx = S.A_USE + i
            if idx in acts and str(cons.key) in PLANETS:
                run.step(acts[idx])
                return

        # 2. Best joker on shelf by compounding score
        free = 5 - len(game.jokers)
        shelf = list(game.shop_jokers)
        scored: list[tuple[float, int, Any]] = []
        for i, card in enumerate(shelf):
            idx = S.A_BUY + i
            if idx not in acts or not str(getattr(card, "key", "")).startswith("j_"):
                continue
            if int(getattr(card, "cost", 99)) > run.dollars - self.reserve:
                continue
            scored.append((self._card_score(card, run.ante), idx, card))

        if scored:
            scored.sort(reverse=True, key=lambda t: t[0])
            best_score, best_idx, _ = scored[0]
            if free > 0 and best_score >= 20.0:
                run.step(acts[best_idx])
                return
            if free == 0:
                owned = [(self._card_score(j, run.ante), i) for i, j in enumerate(game.jokers)]
                worst_score, worst_i = min(owned)
                if best_score > worst_score * 1.15 + 5.0:
                    sell = S.A_SELL + worst_i
                    if sell in acts:
                        run.step(acts[sell])
                        return

        # 3. Level target hand
        target = self._target_hand(run)
        for i, card in enumerate(shelf):
            idx = S.A_BUY + i
            if idx not in acts:
                continue
            key = str(card.key)
            if key not in PLANETS:
                continue
            if _PLANET_HAND.get(key, "") != target:
                continue
            cost = int(getattr(card, "cost", 99))
            if cost + 4 <= run.dollars - self.reserve:
                run.step(acts[idx])
                return

        # 4. Open packs (Buffoon for jokers, Celestial for planets)
        if self.open_packs and free > 0:
            for i, b in enumerate(game.shop_boosters):
                idx = S.A_OPEN + i
                if idx in acts and "buffoon" in str(b.key) and int(b.cost) <= run.dollars - self.reserve:
                    run.step(acts[idx])
                    return
            for i, b in enumerate(game.shop_boosters):
                idx = S.A_OPEN + i
                if idx in acts and "celestial" in str(b.key) and int(b.cost) <= run.dollars - self.reserve:
                    run.step(acts[idx])
                    return

        # 5. Hunt for first scaling joker
        owned_scaling = sum(1 for j in game.jokers if str(j.key) in SCALING)
        if S.A_REROLL in acts and owned_scaling == 0 and run.dollars >= self.reserve + 8 and free > 0:
            run.step(acts[S.A_REROLL])
            return

        # 6. Vouchers
        for idx in range(S.A_VOUCHER, S.A_VOUCHER + 4):
            if idx in acts:
                vi = idx - S.A_VOUCHER
                cost = int(game.shop_vouchers[vi].cost) if vi < len(game.shop_vouchers) else 99
                if run.dollars >= cost + self.reserve:
                    run.step(acts[idx])
                    return

        # 7. Leave shop
        if S.A_CONTINUE in acts:
            run.step(acts[S.A_CONTINUE])
            return
        for a in run.legal():
            try:
                run.step(a)
                return
            except IllegalActionError:
                continue

    def pack_action(self, run: Run) -> None:
        acts = legal_actions_indexed(run)
        game = run.game
        free = 5 - len(game.jokers)
        best_idx, best = None, 0.0
        for i, card in enumerate(game.pack_cards):
            idx = S.A_PICK + i
            if idx not in acts:
                continue
            key = str(card.key)
            if key.startswith("j_"):
                if free <= 0:
                    continue
                score = self._card_score(card, run.ante)
            elif key in PLANETS:
                score = 80.0 if _PLANET_HAND.get(key, "") == self._target_hand(run) else 30.0
            else:
                score = 0.0
            if score > best:
                best_idx, best = idx, score
        if best_idx is not None and best >= 20.0:
            run.step(acts[best_idx])
            return
        if S.A_SKIP in acts:
            run.step(acts[S.A_SKIP])
            return
        for a in run.legal():
            try:
                run.step(a)
                return
            except IllegalActionError:
                continue


# ---------------------------------------------------------------------------
# 3. Planet Max Shopper
# ---------------------------------------------------------------------------

class PlanetMaxShopper(ScalingShopper):
    """Commit to 1 hand type by Ante 2; Planets + Celestial packs priority."""

    def __init__(self) -> None:
        super().__init__()
        self.committed_hand: str | None = None

    def _get_committed_hand(self, run: Run) -> str:
        if self.committed_hand:
            return self.committed_hand
        levels = getattr(run.game, "hand_levels", {}) or {}
        best, best_lvl = "Flush", 1.0
        for hand in HAND_ORDER:
            hl = levels.get(hand)
            lvl = float(getattr(hl, "level", 1.0) or 1.0) if hl is not None else 1.0
            if lvl > best_lvl:
                best, best_lvl = hand, lvl
        if run.ante >= 2:
            self.committed_hand = best
        return best

    def shop_action(self, run: Run) -> None:
        acts = legal_actions_indexed(run)
        game = run.game
        self.actions += 1

        for i, cons in enumerate(game.consumables):
            idx = S.A_USE + i
            if idx in acts and str(cons.key) in PLANETS:
                run.step(acts[idx])
                return

        target = self._get_committed_hand(run)

        # 1. Matching planet
        for i, card in enumerate(game.shop_jokers):
            idx = S.A_BUY + i
            key = str(card.key)
            if idx in acts and key in PLANETS and _PLANET_HAND.get(key, "") == target:
                if int(getattr(card, "cost", 99)) <= run.dollars:
                    run.step(acts[idx])
                    return

        # 2. Celestial packs
        for i, b in enumerate(game.shop_boosters):
            idx = S.A_OPEN + i
            if idx in acts and "celestial" in str(b.key) and int(b.cost) <= run.dollars:
                run.step(acts[idx])
                return

        # 3. Any other planet
        for i, card in enumerate(game.shop_jokers):
            idx = S.A_BUY + i
            key = str(card.key)
            if idx in acts and key in PLANETS and int(getattr(card, "cost", 99)) <= run.dollars:
                run.step(acts[idx])
                return

        # 4. Cheap survival jokers
        free = 5 - len(game.jokers)
        if free > 0:
            for i, card in enumerate(game.shop_jokers):
                idx = S.A_BUY + i
                if idx in acts and str(card.key).startswith("j_") and int(getattr(card, "cost", 99)) + 4 <= run.dollars:
                    score = self._card_score(card, run.ante)
                    if score >= 40.0:
                        run.step(acts[idx])
                        return

        if S.A_CONTINUE in acts:
            run.step(acts[S.A_CONTINUE])
            return
        for a in run.legal():
            try:
                run.step(a)
                return
            except IllegalActionError:
                continue

    def pack_action(self, run: Run) -> None:
        acts = legal_actions_indexed(run)
        game = run.game
        target = self._get_committed_hand(run)
        best_idx, best = None, 0.0
        free = 5 - len(game.jokers)
        for i, card in enumerate(game.pack_cards):
            idx = S.A_PICK + i
            if idx not in acts:
                continue
            key = str(card.key)
            if key in PLANETS:
                score = 200.0 if _PLANET_HAND.get(key, "") == target else 80.0
            elif key.startswith("j_") and free > 0:
                score = min(self._card_score(card, run.ante), 90.0)
            else:
                score = 0.0
            if score > best:
                best_idx, best = idx, score
        if best_idx is not None and best >= 20.0:
            run.step(acts[best_idx])
            return
        if S.A_SKIP in acts:
            run.step(acts[S.A_SKIP])
            return
        for a in run.legal():
            try:
                run.step(a)
                return
            except IllegalActionError:
                continue


# ---------------------------------------------------------------------------
# 4. Econ Interest Shopper
# ---------------------------------------------------------------------------

class EconShopper(HeuristicShopper):
    """Strict $25 reserve + econ jokers and tags; spend surplus Ante 4+."""

    def __init__(self) -> None:
        super().__init__(buy_planets=True, open_packs=True, reserve=25)

    def select_blind(self, run: Run) -> None:
        legals = run.legal()
        skip = next((a for a in legals if isinstance(a, SkipBlind)), None)
        play = next((a for a in legals if isinstance(a, SelectBlind)), None)
        if skip is not None and play is not None:
            tag = S._tag_for_blind(run.game, "small" if (run.round % 3) == 0 else "big")
            if tag in ECON_TAGS or TAG_VALUE.get(tag, 0.0) >= 5.0:
                run.step(skip)
                return
        super().select_blind(run)

    def shop_action(self, run: Run) -> None:
        # In early antes, build up to $25 reserve; after Ante 4, spend surplus above $25
        self.reserve = 25 if (run.ante >= 2 or run.dollars >= 25) else 0
        acts = legal_actions_indexed(run)
        game = run.game
        self.actions += 1

        # 1. Use planets
        for i, cons in enumerate(game.consumables):
            idx = S.A_USE + i
            if idx in acts and str(cons.key) in PLANETS:
                run.step(acts[idx])
                return

        # 2. Buy Econ jokers aggressively
        free = 5 - len(game.jokers)
        shelf = list(game.shop_jokers)
        for i, card in enumerate(shelf):
            idx = S.A_BUY + i
            if idx in acts and str(card.key) in ECON_JOKERS:
                if free > 0 and int(getattr(card, "cost", 99)) <= run.dollars:
                    run.step(acts[idx])
                    return

        # 3. Spend surplus on best available items if Ante 4+ or dollars > 35
        surplus = run.dollars - self.reserve
        if surplus > 0 and (run.ante >= 4 or run.dollars >= 35):
            joker_buy = self._best_joker_buy(run, acts)
            if joker_buy is not None:
                run.step(joker_buy)
                return

            planet_idx = self._best_planet(run, acts)
            if planet_idx is not None:
                run.step(acts[planet_idx])
                return

            booster = self._best_booster(run, acts)
            if booster is not None:
                run.step(acts[booster])
                return

        if S.A_CONTINUE in acts:
            run.step(acts[S.A_CONTINUE])
            return
        for a in run.legal():
            try:
                run.step(a)
                return
            except IllegalActionError:
                continue

    def pack_action(self, run: Run) -> None:
        acts = legal_actions_indexed(run)
        game = run.game
        free = 5 - len(game.jokers)
        for i, card in enumerate(game.pack_cards):
            idx = S.A_PICK + i
            if idx in acts and str(card.key) in ECON_JOKERS and free > 0:
                run.step(acts[idx])
                return
        super().pack_action(run)


# ---------------------------------------------------------------------------
# 5. Tarot Enhance Shopper
# ---------------------------------------------------------------------------

class TarotEnhanceShopper(HeuristicShopper):
    """Arcana/Spectral packs + high-value Tarots via tarot_targeter."""

    def __init__(self) -> None:
        super().__init__(buy_planets=True, open_packs=True)

    def shop_action(self, run: Run) -> None:
        acts = legal_actions_indexed(run)
        game = run.game
        self.actions += 1

        # 1. Use held consumables (planets, tarots)
        for i, cons in enumerate(game.consumables):
            key = str(cons.key)
            if key in PLANETS:
                idx = S.A_USE + i
                if idx in acts:
                    run.step(acts[idx])
                    return
            elif is_tarot_or_spectral(key):
                act = tarot_action_for_consumable(game, i, key)
                if act is not None:
                    try:
                        run.step(act)
                        return
                    except IllegalActionError:
                        pass

        # 2. Prioritize Arcana and Spectral boosters
        for i, b in enumerate(game.shop_boosters):
            idx = S.A_OPEN + i
            key = str(b.key)
            if idx in acts and ("arcana" in key or "spectral" in key):
                if int(b.cost) <= run.dollars:
                    run.step(acts[idx])
                    return

        # 3. Buy high-value tarots in shop if consumable slot open
        if len(game.consumables) < 2:
            best_tarot_i, best_val = -1, 0.0
            for i, card in enumerate(game.shop_jokers):
                idx = S.A_BUY + i
                key = str(card.key)
                if idx in acts and is_tarot_or_spectral(key) and int(getattr(card, "cost", 99)) <= run.dollars:
                    v = tarot_value(key)
                    if v > best_val:
                        best_tarot_i, best_val = idx, v
            if best_tarot_i >= 0 and best_val >= 8.0:
                run.step(acts[best_tarot_i])
                return

        # 4. Standard shop actions for jokers / planets
        joker_buy = self._best_joker_buy(run, acts)
        if joker_buy is not None:
            run.step(joker_buy)
            return

        planet_idx = self._best_planet(run, acts)
        if planet_idx is not None:
            run.step(acts[planet_idx])
            return

        booster = self._best_booster(run, acts)
        if booster is not None:
            run.step(acts[booster])
            return

        if S.A_CONTINUE in acts:
            run.step(acts[S.A_CONTINUE])
            return
        for a in run.legal():
            try:
                run.step(a)
                return
            except IllegalActionError:
                continue

    def pack_action(self, run: Run) -> None:
        acts = legal_actions_indexed(run)
        game = run.game

        # First evaluate Tarots/Spectrals in pack using tarot_targeter
        best_act = None
        best_score = 0.0
        for i, card in enumerate(game.pack_cards):
            key = str(card.key)
            if is_tarot_or_spectral(key):
                act = tarot_action_for_pack(game, i, key)
                if act is not None:
                    score = tarot_value(key)
                    if score > best_score:
                        best_act, best_score = act, score

        if best_act is not None and best_score >= 6.0:
            try:
                run.step(best_act)
                return
            except IllegalActionError:
                pass

        super().pack_action(run)


# ---------------------------------------------------------------------------
# 6. Random Param Shopper
# ---------------------------------------------------------------------------

class RandomParamShopper(HeuristicShopper):
    """Per-episode randomized thresholds and policy knobs."""

    def __init__(self, seed: int = 0) -> None:
        rng = random.Random(seed)
        reserve = rng.choice([0, 5, 10, 15, 20, 25])
        reroll_at = rng.choice([10, 14, 18, 22, 28])
        gain_thresh = rng.choice([3.0, 5.0, 6.0, 8.0, 10.0])
        buy_planets = rng.choice([True, True, True, False])
        open_packs = rng.choice([True, True, True, False])
        super().__init__(
            buy_planets=buy_planets,
            open_packs=open_packs,
            reroll_at=reroll_at,
            joker_gain_threshold=gain_thresh,
            reserve=reserve,
        )
        self.scaling_bias = rng.choice([0.0, 20.0, 100.0, 500.0])

    def _best_joker_buy(self, run: Run, acts: dict[int, Action]) -> Action | None:
        if self.scaling_bias <= 0.0:
            return super()._best_joker_buy(run, acts)
        game = run.game
        shelf = game.shop_jokers
        if not shelf:
            return None
        free_slots = max(0, 5 - len(game.jokers))
        base_mult = owned_mult(game.jokers)
        best_idx, best_gain = -1, -1.0
        for i, card in enumerate(shelf):
            idx = S.A_BUY + i
            if idx not in acts or not str(card.key).startswith("j_"):
                continue
            cost = int(card.cost)
            if cost > run.dollars - self.reserve:
                continue
            power = joker_power(card, base_mult, run.ante)
            if str(card.key) in SCALING:
                power += self.scaling_bias
            gain = power if free_slots > 0 else power - weakest_owned(game.jokers, run.ante)[1]
            if gain > best_gain:
                best_idx, best_gain = idx, gain
        if best_idx < 0 or best_gain < self.joker_gain_threshold:
            return None
        return acts[best_idx]


# ---------------------------------------------------------------------------
# 7. Economy + xMult Shopper
# ---------------------------------------------------------------------------

XMULT_KEYS = frozenset(XMULT_JOKER_KEYS) | frozenset({
    "j_blueprint", "j_brainstorm", "j_cavendish", "j_card_sharp", "j_blackboard",
    "j_acrobat", "j_duo", "j_trio", "j_family", "j_order", "j_tribe", "j_ramen",
    "j_photograph", "j_idol", "j_triboulet", "j_stencil", "j_ancient", "j_baron",
    "j_baseball", "j_bloodstone", "j_yorick", "j_madness", "j_campfire", "j_throwback",
    "j_steel_joker", "j_constellation", "j_hologram", "j_lucky_cat", "j_vampire", "j_obelisk"
})

PRIO_TAROTS = frozenset({"c_hermit", "c_temperance", "c_death", "c_justice", "c_chariot", "c_empress", "c_hierophant", "c_strength"})


FOCUS_HANDS = ["Pair", "Two Pair", "Flush", "High Card"]

JOKER_HAND_COMMIT = {
    "j_spare_trousers": "Two Pair",
    "j_duo": "Pair",
    "j_trio": "Three of a Kind",
    "j_family": "Four of a Kind",
    "j_order": "Straight",
    "j_tribe": "Flush",
    "j_droll": "Flush",
    "j_crafty": "Flush",
    "j_sly": "Pair",
    "j_wily": "Pair",
    "j_clever": "Two Pair",
    "j_devious": "Straight",
}


class EconXmultShopper(HeuristicShopper):
    """Aggressive $25 interest compounding + xMult/scaling hunt + surplus rerolling + early survival."""

    def __init__(self) -> None:
        super().__init__(buy_planets=True, open_packs=True, skip_tags=True, reserve=0)

    def _count_xmult(self, game: Any) -> int:
        cnt = 0
        for j in getattr(game, "jokers", []):
            xm, _, _ = joker_stats(j)
            key = str(getattr(j, "key", "") or "")
            if xm > 1.15 or key in XMULT_KEYS or key in ("j_blueprint", "j_brainstorm"):
                cnt += 1
        return cnt

    def _target_hand(self, run: Run) -> str:
        for j in getattr(run.game, "jokers", []):
            k = str(getattr(j, "key", "") or "")
            if k in JOKER_HAND_COMMIT:
                return JOKER_HAND_COMMIT[k]
        levels = getattr(run.game, "hand_levels", {}) or {}
        best_hand, best_lvl = "Flush", 1.0
        for hand in FOCUS_HANDS:
            hl = levels.get(hand)
            lvl = float(getattr(hl, "level", 1.0) or 1.0) if hl is not None else 1.0
            if lvl > best_lvl:
                best_hand, best_lvl = hand, lvl
        return best_hand

    def _eval_card_power(self, card: Any, run: Run, base_mult: float, free_slots: int) -> float:
        key = str(getattr(card, "key", ""))
        xm, m, c = joker_stats(card)
        pwr = joker_power(card, base_mult, run.ante)
        n_jokers = len(run.game.jokers)

        eff_pwr = pwr
        if n_jokers >= 1 or run.ante >= 2:
            if key in ("j_blueprint", "j_brainstorm"):
                eff_pwr += 300.0
            elif key in SCALING:
                eff_pwr += 100.0 + 20.0 * xm + 2.0 * m
            elif xm > 1.15 or key in XMULT_KEYS:
                eff_pwr += 50.0 * xm
        else:
            if key in ("j_blueprint", "j_brainstorm"):
                eff_pwr += 50.0
            elif key in SCALING and (m > 0 or c > 0):
                eff_pwr += 20.0
        return eff_pwr

    def _best_joker_buy(self, run: Run, acts: dict[int, Action]) -> Action | None:
        game = run.game
        shelf = game.shop_jokers
        if not shelf:
            return None
        free_slots = max(0, 5 - len(game.jokers))
        base_mult = owned_mult(game.jokers)
        best_idx, best_gain = -1, -1.0

        for i, card in enumerate(shelf):
            idx = S.A_BUY + i
            if idx not in acts or not str(card.key).startswith("j_"):
                continue
            cost = int(card.cost)
            if cost > run.dollars:
                continue

            eff_pwr = self._eval_card_power(card, run, base_mult, free_slots)
            gain = eff_pwr if free_slots > 0 else eff_pwr - weakest_owned(game.jokers, run.ante)[1]
            if gain > best_gain:
                best_idx, best_gain = idx, gain
        if best_idx < 0 or best_gain < self.joker_gain_threshold:
            return None
        return acts[best_idx]

    def _best_planet(self, run: Run, acts: dict[int, Action]) -> int | None:
        game = run.game
        target = self._target_hand(run)
        levels = getattr(game, "hand_levels", {}) or {}
        best_idx, best_val = None, 0.0
        for i, card in enumerate(game.shop_jokers):
            idx = S.A_BUY + i
            if idx not in acts:
                continue
            key = str(card.key)
            if key not in S.PLANETS:
                continue
            hand = S._PLANET_HAND.get(key, "")
            lvl = 1.0
            hl = levels.get(hand)
            if hl is not None:
                lvl = float(getattr(hl, "level", 1.0) or 1.0)
            val = (10.0 if hand == target else 6.0) / (1.0 + 0.15 * lvl)
            cost = int(card.cost)
            if cost + 5 <= run.dollars and val > best_val:
                best_idx, best_val = idx, val
        return best_idx

    def shop_action(self, run: Run) -> None:
        game = run.game
        self.reserve = 0
        acts = S.legal_actions_indexed(run)
        self.actions += 1

        # 1. Use held consumables
        for i, cons in enumerate(game.consumables):
            idx = S.A_USE + i
            if idx in acts:
                ckey = str(cons.key)
                if ckey in S.PLANETS or ckey in ("c_hermit", "c_temperance"):
                    run.step(acts[idx])
                    return
                t_act = tarot_action_for_consumable(game, i, ckey)
                if t_act is not None:
                    run.step(t_act)
                    return

        # 2. Best joker purchase (free slot)
        joker_buy = self._best_joker_buy(run, acts)
        if joker_buy is not None:
            run.step(joker_buy)
            return

        # 2b. If full (5/5), check replacing the weakest flat joker
        if len(game.jokers) >= 5:
            victim_i = select_replace_victim(game, run.ante)
            if victim_i is not None and victim_i >= 0:
                victim = game.jokers[victim_i]
                v_weak_p = joker_power(victim, owned_mult(game.jokers), run.ante)
                shelf = game.shop_jokers
                for i, card in enumerate(shelf):
                    key = str(getattr(card, "key", ""))
                    if not key.startswith("j_"):
                        continue
                    xm, m, _ = joker_stats(card)
                    pwr = joker_power(card, owned_mult(game.jokers), run.ante)
                    is_top = key in ("j_blueprint", "j_brainstorm") or key in SCALING or xm > 1.15
                    if is_top or pwr > v_weak_p * 1.25 + 6.0:
                        v_sell = int(getattr(victim, "sell_cost", 0) or 0)
                        cost = int(getattr(card, "cost", 99))
                        if cost <= run.dollars + v_sell:
                            rep_act = ReplaceJokerShop(victim_index=victim_i, shop_index=i)
                            run.step(rep_act)
                            return

        # 3. Focus planet
        if self.buy_planets:
            planet_idx = self._best_planet(run, acts)
            if planet_idx is not None:
                run.step(acts[planet_idx])
                return

        # 4. Boosters
        if self.open_packs:
            booster = self._best_booster(run, acts)
            if booster is not None:
                run.step(acts[booster])
                return

        # 5. Vouchers
        for idx in range(S.A_VOUCHER, S.A_VOUCHER + 4):
            if idx in acts:
                vi = idx - S.A_VOUCHER
                cost = int(game.shop_vouchers[vi].cost) if vi < len(game.shop_vouchers) else 99
                if run.dollars >= cost + 10:
                    run.step(acts[idx])
                    return

        # 6. Reroll above $25 when holding < 2 xMult (hunt for xMult/scaling!)
        reroll_cost = int(getattr(run.game, "current_reroll_cost", 5) or 5)
        has_cash_scaling = any(str(getattr(j, "key", "")) in ("j_bull", "j_bootstraps") for j in game.jokers)
        n_xmult = self._count_xmult(game)
        if S.A_REROLL in acts and not has_cash_scaling and n_xmult < 2:
            if run.dollars >= 25 + reroll_cost:
                run.step(acts[S.A_REROLL])
                return

        if S.A_CONTINUE in acts:
            run.step(acts[S.A_CONTINUE])
            return
        for a in run.legal():
            try:
                run.step(a)
                return
            except IllegalActionError:
                continue

    def pack_action(self, run: Run) -> None:
        acts = S.legal_actions_indexed(run)
        game = run.game
        free = max(0, 5 - len(game.jokers))
        target_hand = self._target_hand(run)
        best_act = None
        best_score = 0.0

        victim_i = select_replace_victim(game, run.ante) if free == 0 else None
        v_weak_p = joker_power(game.jokers[victim_i], owned_mult(game.jokers), run.ante) if victim_i is not None else 0.0

        for i, card in enumerate(game.pack_cards):
            idx = S.A_PICK + i
            key = str(getattr(card, "key", ""))
            if key.startswith("j_"):
                pwr = self._eval_card_power(card, run, owned_mult(game.jokers), free)
                if free > 0:
                    if idx in acts and pwr > best_score:
                        best_act, best_score = acts[idx], pwr
                else:
                    if victim_i is not None:
                        gain = pwr - v_weak_p
                        if gain > 6.0 and gain > best_score:
                            best_act, best_score = ReplaceJokerPack(victim_index=victim_i, card_index=i), gain
            elif key in S.PLANETS:
                if idx in acts:
                    score = 15.0 if S._PLANET_HAND.get(key, "") == target_hand else 7.0
                    if score > best_score:
                        best_act, best_score = acts[idx], score
            elif is_tarot_or_spectral(key):
                t_act = tarot_action_for_pack(game, i, key)
                score = tarot_value(key)
                if t_act is not None and score > best_score:
                    best_act, best_score = t_act, score
                elif idx in acts and score > best_score:
                    best_act, best_score = acts[idx], score

        if best_act is not None and best_score >= 6.0:
            try:
                run.step(best_act)
                return
            except IllegalActionError:
                pass
        if S.A_SKIP in acts:
            run.step(acts[S.A_SKIP])
            return
        for a in run.legal():
            try:
                run.step(a)
                return
            except IllegalActionError:
                continue
                return
            except IllegalActionError:
                continue
            try:
                run.step(best_act)
                return
            except IllegalActionError:
                pass

        if S.A_SKIP in acts:
            run.step(acts[S.A_SKIP])
            return
        for a in run.legal():
            try:
                run.step(a)
                return
            except IllegalActionError:
                continue


# ---------------------------------------------------------------------------
# Factory Registry
# ---------------------------------------------------------------------------

ARCHETYPES = {
    "heuristic": HeuristicShopper,
    "scaling_first": ScalingShopper,
    "planet_max": PlanetMaxShopper,
    "econ_interest": EconShopper,
    "tarot_enhance": TarotEnhanceShopper,
    "random_param": RandomParamShopper,
    "econ_xmult": EconXmultShopper,
}


def get_shopper(name: str, **kwargs: Any) -> HeuristicShopper:
    if name not in ARCHETYPES:
        raise ValueError(f"Unknown archetype {name!r}. Available: {list(ARCHETYPES.keys())}")
    cls = ARCHETYPES[name]
    return cls(**kwargs)
