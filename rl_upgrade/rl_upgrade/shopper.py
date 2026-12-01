"""The shopper: everything between rounds.

Three decision points are routed here by :class:`~rl_upgrade.runner.ScriptedAgent`:

* ``blind_select`` -- play the blind or skip it for a bonus tag;
* ``shop``         -- buy / sell / open boosters / redeem vouchers / use
  consumables / reroll / leave;
* ``pack_opening`` -- pick a card out of a booster or skip it.

``HeuristicShopper`` is the scripted baseline (used to bootstrap the value
network).  ``ShopEnv`` exposes the same decisions as a flat, masked MDP so a
PPO policy can learn them; :func:`test_drive` and :func:`lookahead_scores`
implement the plan's "test drive" and "try before you buy" ideas.
"""

from __future__ import annotations

import random
import zlib
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from jackdaw.core.game import Game, IllegalActionError
from jackdaw.engine.actions import (
    Action,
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
from .features import JOKER_ID
from .joker_value import SCALING, best_joker, joker_power, joker_stats, owned_mult, weakest_owned
from .sim import Run, ShuffleSampler, play_round

_PLANET_HAND = {
    "c_pluto": "High Card", "c_mercury": "Pair", "c_uranus": "Two Pair",
    "c_venus": "Three of a Kind", "c_saturn": "Straight", "c_jupiter": "Flush",
    "c_earth": "Full House", "c_mars": "Four of a Kind", "c_neptune": "Straight Flush",
    "c_ceres": "Flush House", "c_eris": "Flush Five", "c_planet_x": "Five of a Kind",
}
PLANETS = frozenset(_PLANET_HAND)

#: Tags worth giving up a blind for, roughly by how much they are worth.
TAG_VALUE = {
    "tag_negative": 10.0, "tag_rare": 8.0, "tag_foil": 5.0, "tag_holo": 6.0,
    "tag_poly": 7.0, "tag_investment": 5.0, "tag_buffoon": 4.0, "tag_charm": 4.0,
    "tag_meteor": 4.0, "tag_ethereal": 3.0, "tag_gold": 4.0, "tag_double": 4.0,
    "tag_uncommon": 4.0, "tag_top_up": 2.0, "tag_skip": 1.0, "tag_juggle": 3.0,
    "tag_d_six": 3.0, "tag_economy": 3.0, "tag_orbital": 3.0, "tag_handy": 2.0,
    "tag_garbage": 2.0, "tag_speed": 1.0, "tag_boss": 3.0, "tag_standard": 2.0,
}
#: A tag worth at least this much justifies skipping the Big Blind once money
#: is healthy; the Small Blind only for the very best tags.
SKIP_TAG_THRESHOLD = 4.5


# ---------------------------------------------------------------------------
# Flat action table  (shared by the scripted shopper and PPO)
# ---------------------------------------------------------------------------

A_BUY = 0          # 0..9   buy shop slot
A_SELL = 10        # 10..14 sell joker slot
A_OPEN = 15        # 15..19 open booster
A_PICK = 20        # 20..24 pick pack card
A_REROLL = 25
A_CONTINUE = 26    # next round / select blind
A_SKIP = 27        # skip blind / skip pack
A_VOUCHER = 28     # 28..31 redeem voucher
A_USE = 32         # 32..33 use consumable
ACTION_DIM = 34


def legal_actions_indexed(run: Run) -> dict[int, Action]:
    """Map flat action ids to the engine action objects that are legal now."""
    out: dict[int, Action] = {}
    for a in run.legal():
        try:
            if isinstance(a, BuyCard) and 0 <= a.shop_index < 10:
                out.setdefault(A_BUY + a.shop_index, a)
            elif isinstance(a, SellCard) and a.area == "jokers" and a.card_index < 5:
                out.setdefault(A_SELL + a.card_index, a)
            elif isinstance(a, OpenBooster) and a.card_index < 5:
                out.setdefault(A_OPEN + a.card_index, a)
            elif isinstance(a, PickPackCard) and a.card_index < 5:
                out.setdefault(A_PICK + a.card_index, a)
            elif isinstance(a, Reroll):
                out.setdefault(A_REROLL, a)
            elif isinstance(a, (NextRound, SelectBlind)):
                out.setdefault(A_CONTINUE, a)
            elif isinstance(a, (SkipBlind, SkipPack)):
                out.setdefault(A_SKIP, a)
            elif isinstance(a, RedeemVoucher) and a.card_index < 4:
                out.setdefault(A_VOUCHER + a.card_index, a)
            elif isinstance(a, UseConsumable) and a.card_index < 2:
                out.setdefault(A_USE + a.card_index, a)
        except Exception:
            continue
    return out


def action_mask(run: Run) -> np.ndarray:
    mask = np.zeros(ACTION_DIM, dtype=bool)
    for idx in legal_actions_indexed(run).keys():
        if 0 <= idx < ACTION_DIM:
            mask[idx] = True
    return mask


def _tag_for_blind(game: Game, blind: str) -> str:
    try:
        v = game.bot_view()
        info = v.get("blinds", {}).get(blind.lower(), {})
        name = str(info.get("tag_name", "") or "").lower().replace(" tag", "")
        return "tag_" + name.replace(" ", "_") if name else ""
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Test drive: how does the next round go with this purchase?
# ---------------------------------------------------------------------------


@dataclass
class TestDrive:
    clear_rate: float
    mean_hands_left: float
    mean_score_frac: float
    n: int

    def vector(self) -> list[float]:
        return [self.clear_rate, self.mean_hands_left / 4.0,
                min(self.mean_score_frac, 3.0) / 3.0, min(self.n, 8) / 8.0]


def _advance_to_next_round(run: Run, max_steps: int = 40) -> None:
    for _ in range(max_steps):
        if run.done or run.phase == "selecting_hand":
            return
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
            else:
                return
        except IllegalActionError:
            return


def test_drive(
    run: Run,
    action: Action,
    n_rounds: int = 4,
    allow_discards: bool = True,
) -> TestDrive | None:
    """Buy ``action``, then play the next round ``n_rounds`` times.

    Each imagined round uses a different shared shuffle.  Returns the clear
    rate, hands left and score-over-target, i.e. the extra inputs the plan
    feeds the shopper.
    """
    base = run.clone()
    try:
        base.step(action)
    except IllegalActionError:
        return None
    _advance_to_next_round(base)
    if base.done:
        return TestDrive(1.0 if base.won else 0.0, 0.0, 0.0, 0)
    if base.phase != "selecting_hand":
        return None
    sampler = ShuffleSampler(base, n_rounds, seed=zlib.crc32(f"td:{run.seed}:{run.steps}".encode()))
    outcomes = []
    for i in range(n_rounds):
        g = sampler.base_cached(i)
        try:
            target = float(g.blind.chips or 1.0)
        except Exception:
            target = 1.0
        out = play_round(g, allow_discards=allow_discards)
        outcomes.append((out.cleared, out.hands_left, out.final_score / max(target, 1.0)))
    n = len(outcomes)
    return TestDrive(
        clear_rate=float(np.mean([o[0] for o in outcomes])) if n else 0.0,
        mean_hands_left=float(np.mean([o[1] for o in outcomes])) if n else 0.0,
        mean_score_frac=float(np.mean([o[2] for o in outcomes])) if n else 0.0,
        n=n,
    )


# ---------------------------------------------------------------------------
# Scripted shopper
# ---------------------------------------------------------------------------


class HeuristicShopper:
    """Deterministic shop policy used as the bootstrap baseline.

    Deliberately ignores tarots and spectral cards (like the repo's scripted
    agent): they are hard to value statically and the shop's limited actions
    are better spent on jokers and planets.
    """

    def __init__(
        self,
        buy_planets: bool = True,
        open_packs: bool = True,
        reroll_at: int = 14,
        skip_tags: bool = True,
        joker_gain_threshold: float = 6.0,
        reserve: int = 0,
        n_test_drive: int = 0,
    ) -> None:
        self.buy_planets = buy_planets
        self.open_packs = open_packs
        self.reroll_at = reroll_at
        self.skip_tags = skip_tags
        self.joker_gain_threshold = joker_gain_threshold
        self.reserve = reserve
        self.n_test_drive = n_test_drive
        self.actions = 0
        self.test_drives = 0

    # -- blind select -------------------------------------------------------
    def select_blind(self, run: Run) -> None:
        legals = run.legal()
        skip = next((a for a in legals if isinstance(a, SkipBlind)), None)
        play = next((a for a in legals if isinstance(a, SelectBlind)), None)
        if skip is None or play is None or not self.skip_tags:
            if play is not None:
                run.step(play)
            return
        try:
            is_boss = bool(run.game.blind.boss)
        except Exception:
            is_boss = False
        if is_boss:
            run.step(play)
            return
        blind = "small" if (run.round % 3) == 0 else "big"
        tag = _tag_for_blind(run.game, blind)
        value = TAG_VALUE.get(tag, 0.0)
        need = SKIP_TAG_THRESHOLD if blind == "big" else SKIP_TAG_THRESHOLD + 2.0
        if value >= need and run.dollars >= 6:
            run.step(skip)
        else:
            run.step(play)

    # -- shop ---------------------------------------------------------------
    def shop_action(self, run: Run) -> None:
        acts = legal_actions_indexed(run)
        game = run.game
        self.actions += 1

        # 1. Use held planets immediately (permanent, free once bought).
        for i, c in enumerate(run.game.consumables):
            idx = A_USE + i
            if idx in acts and str(c.key) in PLANETS:
                run.step(acts[idx])
                return

        # 2. Best joker purchase (sell the weakest first when full).
        joker_buy = self._best_joker_buy(run, acts)
        if joker_buy is not None:
            run.step(joker_buy)
            return

        # 2b. If full and a clearly better joker is on the shelf, sell the weakest.
        if len(game.jokers) >= 5:
            weak_i, weak_p = weakest_owned(game.jokers, run.ante)
            shelf = game.shop_jokers
            bi, bp = best_joker(shelf, game.jokers, run.ante)
            if bi >= 0 and weak_i >= 0 and bp > weak_p * 1.25 + self.joker_gain_threshold:
                sell_idx = A_SELL + weak_i
                if sell_idx in acts:
                    run.step(acts[sell_idx])
                    return

        # 3. Cheap permanent planets.
        if self.buy_planets:
            planet_idx = self._best_planet(run, acts)
            if planet_idx is not None:
                run.step(acts[planet_idx])
                return

        # 4. Boosters: a Buffoon pack is a discounted joker, Celestial a planet.
        if self.open_packs:
            booster = self._best_booster(run, acts)
            if booster is not None:
                run.step(acts[booster])
                return

        # 5. Vouchers are permanent value when affordable.
        for idx in range(A_VOUCHER, A_VOUCHER + 4):
            if idx in acts:
                cost = 99
                vi = idx - A_VOUCHER
                if vi < len(game.shop_vouchers):
                    cost = int(game.shop_vouchers[vi].cost)
                if run.dollars >= cost + 4:
                    run.step(acts[idx])
                    return

        # 6. Reroll when rich and the shelf was useless.
        if A_REROLL in acts and run.dollars >= max(self.reroll_at, int(getattr(game, "reroll_cost", 5)) + 9):
            run.step(acts[A_REROLL])
            return

        if A_CONTINUE in acts:
            run.step(acts[A_CONTINUE])
            return
        # Nothing legal: take anything that moves the run on.
        for a in run.legal():
            try:
                run.step(a)
                return
            except IllegalActionError:
                continue

    def _best_joker_buy(self, run: Run, acts: dict[int, Action]) -> Action | None:
        game = run.game
        shelf = game.shop_jokers
        if not shelf:
            return None
        free_slots = max(0, 5 - len(game.jokers))
        base_mult = owned_mult(game.jokers)
        best_idx, best_gain, best_cost = -1, -1.0, 0
        for i, card in enumerate(shelf):
            idx = A_BUY + i
            if idx not in acts:
                continue
            key = str(card.key)
            if not key.startswith("j_"):
                continue
            cost = int(card.cost)
            if cost > run.dollars - self.reserve:
                continue
            power = joker_power(card, base_mult, run.ante)
            gain = power if free_slots > 0 else power - weakest_owned(game.jokers, run.ante)[1]
            if gain > best_gain:
                best_idx, best_gain, best_cost = idx, gain, cost
        if best_idx < 0:
            return None
        if best_gain < self.joker_gain_threshold:
            return None
        return acts[best_idx]

    def _best_planet(self, run: Run, acts: dict[int, Action]) -> int | None:
        game = run.game
        best_idx, best_val = None, 0.0
        levels = getattr(game, "hand_levels", {}) or {}
        for i, card in enumerate(game.shop_jokers):
            idx = A_BUY + i
            if idx not in acts:
                continue
            key = str(card.key)
            if key not in PLANETS:
                continue
            hand = _PLANET_HAND.get(key, "")
            lvl = 1.0
            hl = levels.get(hand)
            if hl is not None:
                lvl = float(getattr(hl, "level", 1.0) or 1.0)
            # Prefer planets for hands we actually play; cap runaway levels.
            # Keep $5 for the interest bracket before spending on a planet.
            val = 6.0 / (1.0 + 0.15 * lvl)
            cost = int(card.cost)
            if cost + 5 <= run.dollars - self.reserve and val > best_val:
                best_idx, best_val = idx, val
        return best_idx

    def _best_booster(self, run: Run, acts: dict[int, Action]) -> int | None:
        game = run.game
        free_slots = max(0, 5 - len(game.jokers))
        best_idx, best_prio = None, 0.0
        for i, b in enumerate(game.shop_boosters):
            idx = A_OPEN + i
            if idx not in acts:
                continue
            key = str(b.key)
            cost = int(b.cost)
            if cost > run.dollars - self.reserve:
                continue
            if "buffoon" in key:
                prio = 8.0 if free_slots > 0 else 3.0
            elif "celestial" in key and self.buy_planets:
                prio = 4.0
            else:
                prio = 0.0
            if prio > best_prio:
                best_idx, best_prio = idx, prio
        return best_idx

    # -- pack opening -------------------------------------------------------
    def pack_action(self, run: Run) -> None:
        acts = legal_actions_indexed(run)
        game = run.game
        cards = list(game.pack_cards)
        free_slots = max(0, 5 - len(game.jokers))
        base_mult = owned_mult(game.jokers)
        best_idx, best_score = None, 0.0
        for i, card in enumerate(cards):
            idx = A_PICK + i
            if idx not in acts:
                continue
            key = str(card.key)
            if key.startswith("j_"):
                if free_slots == 0:
                    continue
                score = joker_power(card, base_mult, run.ante)
            elif key in PLANETS:
                score = 7.0
            else:
                score = 0.0
            if score > best_score:
                best_idx, best_score = idx, score
        if best_idx is not None and best_score >= 4.0:
            run.step(acts[best_idx])
            return
        if A_SKIP in acts:
            run.step(acts[A_SKIP])
            return
        for a in run.legal():
            try:
                run.step(a)
                return
            except IllegalActionError:
                continue


# ---------------------------------------------------------------------------
# Observation for the learned shopper
# ---------------------------------------------------------------------------

D_GLOBAL = 12
N_JOKER, D_JOKER = 5, 8
N_SHOP, D_SHOP = 10, 6
N_BOOSTER, D_BOOSTER = 5, 4
N_VOUCHER, D_VOUCHER = 4, 3
N_CONS, D_CONS = 2, 4
N_PACK, D_PACK = 5, 6
N_TD, D_TD = 10, 4
#: Id columns carry a raw catalogue id (1..150, 0 = none); the shop net turns
#: them into an embedding.  Identity is not semantics.
N_ID = N_SHOP
_ID_SHOP_START = D_GLOBAL + N_JOKER * D_JOKER + N_SHOP * D_SHOP
_ID_PACK_START = (_ID_SHOP_START + N_ID + N_BOOSTER * D_BOOSTER
                  + N_VOUCHER * D_VOUCHER + N_CONS * D_CONS + N_PACK * D_PACK)
OBS_DIM = _ID_PACK_START + N_PACK + N_TD * D_TD


def joker_id(key: Any) -> int:
    """Catalogue id for a joker key; 0 for non-jokers and blanks."""
    return int(JOKER_ID.get(str(key), 0))


def identity_columns() -> np.ndarray:
    """Observation columns holding joker ids (shop shelves, then pack cards)."""
    shop = np.arange(_ID_SHOP_START, _ID_SHOP_START + N_ID)
    pack = np.arange(_ID_PACK_START, _ID_PACK_START + N_PACK)
    return np.concatenate([shop, pack])


def _edition_id(x: Any) -> float:
    return {"foil": 1.0, "holo": 2.0, "poly": 3.0, "polychrome": 3.0}.get(str(x or "").lower(), 0.0)


class ShopFeatures:
    """Flat observation vector + identity block + the test-drive block.

    Each shelf and pack row carries a raw joker id in a dedicated column, which
    :class:`~rl_upgrade.ppo.ShopPolicyNet` turns into an embedding -- so a
    policy can tell Blueprint from Brainstorm from Mime without any effect
    table.  The numeric price in the row is still ``joker_value``'s baseline.
    """

    def __init__(self, n_test_drive: int = 0) -> None:
        self.n_test_drive = int(n_test_drive)
        self._cache: dict[Any, TestDrive] = {}

    def encode(self, run: Run, acts: dict[int, Action] | None = None) -> np.ndarray:
        game = run.game
        out = np.zeros(OBS_DIM, dtype=np.float32)
        i = 0
        ante = run.ante
        out[i] = ante / 8.0; i += 1
        out[i] = (run.round % 3) / 3.0; i += 1
        out[i] = min(run.dollars / 50.0, 2.0); i += 1
        out[i] = len(game.jokers) / 5.0; i += 1
        out[i] = min(run.hands_left / 4.0, 1.0); i += 1
        out[i] = min(run.discards_left / 4.0, 1.0); i += 1
        target = float(getattr(game.blind, "chips", 0) or 0)
        out[i] = float(np.log1p(target) / 12.0); i += 1
        out[i] = float(getattr(game, "chips", 0) or 0) / target if target > 0 else 0.0; i += 1
        out[i] = 1.0 if getattr(game.blind, "boss", False) else 0.0; i += 1
        out[i] = min(len(game.consumables) / 2.0, 1.0); i += 1
        out[i] = min(float(getattr(game, "reroll_cost", 5)) / 10.0, 2.0); i += 1
        out[i] = 1.0 if run.phase == "pack_opening" else 0.0; i += 1

        base_mult = owned_mult(game.jokers)
        for k in range(N_JOKER):
            if k >= len(game.jokers):
                i += D_JOKER
                continue
            j = game.jokers[k]
            xm, m, c = joker_stats(j)
            out[i] = float(min(xm / 5.0, 2.0)); i += 1
            out[i] = min(m / 20.0, 2.0); i += 1
            out[i] = min(c / 200.0, 2.0); i += 1
            out[i] = min(float(getattr(j, "sell_cost", 0)) / 10.0, 2.0); i += 1
            out[i] = k / 5.0; i += 1
            out[i] = _edition_id(getattr(j, "edition", None)) / 3.0; i += 1
            out[i] = 1.0 if str(j.key) in SCALING else 0.0; i += 1
            out[i] = joker_power(j, base_mult, ante) / 60.0; i += 1

        for k in range(N_SHOP):
            if k >= len(game.shop_jokers):
                i += D_SHOP
                continue
            c = game.shop_jokers[k]
            key = str(c.key)
            out[i] = min(float(getattr(c, "cost", 0)) / 10.0, 2.0); i += 1
            out[i] = 1.0 if int(getattr(c, "cost", 99)) <= run.dollars else 0.0; i += 1
            out[i] = 1.0 if key.startswith("j_") else 0.0; i += 1
            out[i] = 1.0 if key in PLANETS else 0.0; i += 1
            out[i] = _edition_id(getattr(c, "edition", None)) / 3.0; i += 1
            out[i] = (joker_power(c, base_mult, ante) if key.startswith("j_") else 0.0) / 60.0; i += 1

        # Identity: which joker sits on each shelf (planets/blanks are 0).
        for k in range(N_ID):
            if k >= len(game.shop_jokers):
                i += 1
                continue
            out[i] = float(joker_id(game.shop_jokers[k].key)); i += 1

        for k in range(N_BOOSTER):
            if k >= len(game.shop_boosters):
                i += D_BOOSTER
                continue
            b = game.shop_boosters[k]
            key = str(b.key)
            out[i] = 1.0 if "buffoon" in key else 0.0; i += 1
            out[i] = 1.0 if "celestial" in key else 0.0; i += 1
            out[i] = min(float(getattr(b, "cost", 0)) / 10.0, 2.0); i += 1
            out[i] = 1.0 if int(getattr(b, "cost", 99)) <= run.dollars else 0.0; i += 1

        for k in range(N_VOUCHER):
            if k >= len(game.shop_vouchers):
                i += D_VOUCHER
                continue
            v = game.shop_vouchers[k]
            out[i] = min(float(getattr(v, "cost", 0)) / 10.0, 2.0); i += 1
            out[i] = 1.0 if int(getattr(v, "cost", 99)) <= run.dollars else 0.0; i += 1
            out[i] = 1.0; i += 1

        for k in range(N_CONS):
            if k >= len(game.consumables):
                i += D_CONS
                continue
            c = game.consumables[k]
            out[i] = 1.0 if str(c.key) in PLANETS else 0.0; i += 1
            out[i] = min(float(getattr(c, "sell_cost", 0)) / 10.0, 2.0); i += 1
            out[i] = 1.0; i += 1
            out[i] = _edition_id(getattr(c, "edition", None)) / 3.0; i += 1

        for k in range(N_PACK):
            if k >= len(game.pack_cards):
                i += D_PACK
                continue
            c = game.pack_cards[k]
            key = str(c.key)
            out[i] = 1.0 if key.startswith("j_") else 0.0; i += 1
            out[i] = 1.0 if key in PLANETS else 0.0; i += 1
            out[i] = 1.0 if key.startswith("c_") and key not in PLANETS else 0.0; i += 1
            out[i] = min(float(getattr(c, "cost", 0)) / 10.0, 2.0); i += 1
            out[i] = _edition_id(getattr(c, "edition", None)) / 3.0; i += 1
            out[i] = (joker_power(c, base_mult, ante) if key.startswith("j_") else 0.0) / 60.0; i += 1

        # Identity: which joker is in each pack (planets/blanks are 0).
        for k in range(N_PACK):
            if k >= len(game.pack_cards):
                i += 1
                continue
            out[i] = float(joker_id(game.pack_cards[k].key)); i += 1

        # Test-drive block: clear odds of the next round after buying this slot.
        for k in range(N_TD):
            if self.n_test_drive <= 0 or k >= len(game.shop_jokers):
                i += D_TD
                continue
            td = self._test_drive_for(run, acts, k)
            if td is None:
                i += D_TD
                continue
            for v in td.vector():
                out[i] = float(v); i += 1
        return out

    def _test_drive_for(self, run: Run, acts: dict[int, Action] | None, slot: int) -> TestDrive | None:
        if acts is None:
            acts = legal_actions_indexed(run)
        idx = A_BUY + slot
        if idx not in acts:
            return None
        try:
            card = run.game.shop_jokers[slot]
            key = (str(card.key), tuple(str(j.key) for j in run.game.jokers), run.ante)
        except Exception:
            return None
        if key in self._cache:
            return self._cache[key]
        td = test_drive(run, acts[idx], n_rounds=self.n_test_drive)
        self._cache[key] = td
        return td


# ---------------------------------------------------------------------------
# Shop MDP for PPO
# ---------------------------------------------------------------------------


def heuristic_potential(run: Run) -> float:
    """Progress-shaped potential in [0, 1): ante progress + money + power."""
    if run.done:
        return 0.0
    ante_part = (run.ante - 1) / 8.0
    round_part = (run.round % 3) / 24.0
    money_part = min(run.dollars, 60) / 600.0
    try:
        power = sum(joker_power(j, 0.0, run.ante) for j in run.game.jokers) / 400.0
    except Exception:
        power = 0.0
    return float(min(0.99, ante_part + round_part + money_part + power))


class ShopEnv:
    """Flat masked MDP over shop / blind / pack decisions.

    Each step is one shopper decision.  Between them the player plays the
    round with ``player`` (``GreedyScorePlayer`` while training the shopper),
    so the same run state flows through both components.
    """

    def __init__(
        self,
        player: Any,
        value: Any = None,
        features: ShopFeatures | None = None,
        gamma: float = 0.99,
        max_steps: int = 4000,
        seed: int = 0,
    ) -> None:
        self.player = player
        self.value = value
        self.features = features or ShopFeatures()
        self.gamma = gamma
        self.max_steps = max_steps
        self.rng = random.Random(seed)
        self.run: Run | None = None
        self._acts: dict[int, Action] = {}
        self._phi = 0.0
        self.episode_steps = 0

    # -- potential ---------------------------------------------------------
    def potential(self, run: Run) -> float:
        if run.done:
            return 0.0
        if self.value is not None:
            try:
                return float(self.value(run))
            except Exception:
                pass
        return heuristic_potential(run)

    # -- gym API -----------------------------------------------------------
    def reset(self, seed: str | int | None = None) -> tuple[np.ndarray, np.ndarray]:
        s = str(seed) if seed is not None else str(self.rng.randrange(1 << 30))
        self.run = Run.new(s)
        self.episode_steps = 0
        self._advance()
        self._phi = self.potential(self.run) if not self.run.done else 0.0
        self._acts = legal_actions_indexed(self.run)
        return self.features.encode(self.run, self._acts), action_mask(self.run)

    def step(self, action_idx: int) -> tuple[np.ndarray, np.ndarray, float, bool, dict[str, Any]]:
        assert self.run is not None
        run = self.run
        acts = legal_actions_indexed(run)
        action = acts.get(int(action_idx))
        info: dict[str, Any] = {"phase": run.phase, "ante": run.ante, "chosen": int(action_idx)}
        if action is None:
            # Illegal pick: fall back to a safe progressing action.
            action = acts.get(A_CONTINUE) or acts.get(A_SKIP)
            if action is None:
                for a in run.legal():
                    action = a
                    break
            info["fallback"] = True
        before = run.steps
        try:
            run.step(action)
        except IllegalActionError:
            info["refused"] = True
        if run.steps == before:
            self._force(run)
        self._advance()
        self.episode_steps += 1

        done = bool(run.done) or run.steps >= self.max_steps
        phi_next = self.potential(run) if not done else 0.0
        reward = self.gamma * phi_next - self._phi
        if run.won:
            reward += 1.0
        self._phi = phi_next
        self._acts = legal_actions_indexed(run)
        obs = self.features.encode(run, self._acts)
        mask = action_mask(run)
        info["won"] = run.won
        info["dead"] = run.dead
        return obs, mask, float(reward), done, info

    # -- internals ---------------------------------------------------------
    def _advance(self) -> None:
        run = self.run
        assert run is not None
        stalls = 0
        while not run.done and run.steps < self.max_steps:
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


# ---------------------------------------------------------------------------
# Lookahead ("try before you buy")
# ---------------------------------------------------------------------------


def lookahead_scores(
    run: Run,
    value: Any,
    player: Any,
    top_k: int = 4,
    phases: Iterable[str] = ("shop", "blind_select", "pack_opening"),
) -> list[tuple[int, float]]:
    """Grade the top few legal shopper actions by the state they lead to.

    1-step lookahead: apply the action, let the player finish the round, then
    ask the fortune teller for the resulting state's win probability.  Only
    the ``top_k`` actions pre-ranked by the scripted shopper are tried,
    because each rollout plays a whole round.
    """
    if run.phase not in phases:
        return []
    acts = legal_actions_indexed(run)
    if not acts:
        return []
    ranked = _prescore_actions(run, acts)[:top_k]
    out: list[tuple[int, float]] = []
    for idx, _ in ranked:
        action = acts[idx]
        branch = run.clone()
        try:
            branch.step(action)
        except IllegalActionError:
            continue
        _advance_branch(branch, player)
        if branch.done:
            grade = 1.0 if branch.won else 0.0
        else:
            try:
                grade = float(value(branch))
            except Exception:
                grade = heuristic_potential(branch)
        out.append((idx, grade))
    out.sort(key=lambda kv: kv[1], reverse=True)
    return out


def _advance_branch(run: Run, player: Any, max_steps: int = 60) -> None:
    stalls = 0
    for _ in range(max_steps):
        if run.done:
            return
        ph = run.phase
        if ph == "round_eval":
            run.step(CashOut())
        elif ph == "selecting_hand":
            before = run.steps
            try:
                player.act(run)
            except IllegalActionError:
                return
            if run.steps == before:
                stalls += 1
                if stalls > 3:
                    return
        else:
            # Advance past shop / blind / pack to the next round.
            if ph == "shop":
                run.step(NextRound())
            elif ph == "blind_select":
                run.step(SelectBlind())
            elif ph == "pack_opening":
                run.step(SkipPack())
            else:
                return


def _prescore_actions(run: Run, acts: dict[int, Action]) -> list[tuple[int, float]]:
    """Cheap heuristic ordering used to pick which actions get a lookahead."""
    game = run.game
    base_mult = owned_mult(game.jokers)
    scores: list[tuple[int, float]] = []
    free_slots = max(0, 5 - len(game.jokers))
    for idx in acts:
        s = 0.0
        if A_BUY <= idx < A_BUY + N_SHOP:
            slot = idx - A_BUY
            if slot < len(game.shop_jokers):
                c = game.shop_jokers[slot]
                key = str(c.key)
                if key.startswith("j_"):
                    s = joker_power(c, base_mult, run.ante) if free_slots else 0.1
                elif key in PLANETS:
                    s = 5.0
        elif A_OPEN <= idx < A_OPEN + N_BOOSTER:
            s = 4.0
        elif idx == A_REROLL:
            s = 1.0
        elif idx == A_CONTINUE:
            s = 0.5
        elif idx == A_SKIP:
            s = 0.4
        else:
            s = 0.2
        scores.append((idx, s))
    scores.sort(key=lambda kv: kv[1], reverse=True)
    return scores


__all__ = [
    "ACTION_DIM",
    "A_BUY", "A_CONS", "A_CONTINUE", "A_OPEN", "A_PICK", "A_REROLL",
    "A_SELL", "A_SKIP", "A_USE", "A_VOUCHER",
    "HeuristicShopper",
    "OBS_DIM",
    "PLANETS",
    "joker_id",
    "identity_columns",
    "ShopEnv",
    "ShopFeatures",
    "TAG_VALUE",
    "TestDrive",
    "action_mask",
    "heuristic_potential",
    "legal_actions_indexed",
    "lookahead_scores",
    "test_drive",
]
