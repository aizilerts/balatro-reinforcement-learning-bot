"""Full-Observability Shop Environment Features & Neural Extractor (V2).

Obs Layout (OBS_DIM_V2 = 380):
- Numeric Features (Cols 0..345, 346 total):
  * Global scalars: 24 (ante, round, dollars, interest progress/cap, joker/consumable counts & slots,
    hands/discards, target, progress, boss flag, reroll cost, free rerolls, phase flags, deck mod counts, bosses cleared)
  * Hand levels: 12 (12 standard poker hands, normalized)
  * Cached deck suit/rank histogram: 17 (4 suits + 13 ranks)
  * 8 owned-joker numeric rows: 8 * 10 = 80 (xm, m, c, sell_cost, slot, edition, scaling flag, scaling counter, power, positional)
  * 10 shop rows: 10 * 9 = 90 (cost, afford, is_joker, is_planet, is_tarot, is_spectral, edition, power/value, slot)
  * 5 booster rows: 5 * 8 = 40 (cost, afford, 5-way pack type one-hot: buffoon/celestial/arcana/spectral/standard, is_mega)
  * 4 vouchers: 4 * 3 = 12 (cost, afford, present)
  * 4 consumables: 4 * 5 = 20 (present, is_planet, is_tarot, is_spectral, sell_cost)
  * 5 pack card rows: 5 * 9 = 45 (present, is_joker, is_planet, is_tarot, is_spectral, is_card, edition, power/value, slot)
  * Skip tag & boss context: 6 (small tag value, big tag value, boss mult, debuff suit, debuff cards, sell joker boss)

- Discrete ID Columns (Cols 346..379, 34 total):
  * 8 owned jokers (346..353)
  * 10 shop items (354..363)
  * 5 pack cards (364..368)
  * 4 vouchers (369..372)
  * 4 consumables (373..376)
  * 1 upcoming skip tag (377)
  * 1 upcoming boss (378)
  * 1 best-leveled hand (379)

ShopObsExtractorV2:
- Shared unified item embedding (dim=16) for jokers/planets/tarots/spectrals (300 IDs)
- Small embeddings (dim=6) for vouchers (40 IDs), tags (35 IDs), bosses (35 IDs), hand types (15 IDs)
- 2-layer multi-head self-attention (2 heads, d_model=64) over [8 owned_jokers + 10 shop_items + 5 pack_cards] = 23 entity tokens
- Numeric MLP over the 346 numeric features concatenated with attention pooling & discrete embeddings -> features_dim=256.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from rl_upgrade.features import NUM_JOKER_IDS
from rl_upgrade.joker_value import SCALING, UTILITY, joker_power, joker_stats, owned_mult
from rl_upgrade.shopper import PLANETS, _PLANET_HAND
from rl_upgrade.sim import RANKS, SUITS, Run

from .tarot_targeter import TAROT_VALUES, is_tarot_or_spectral, tarot_value

# ---------------------------------------------------------------------------
# Catalogues and Dimensions
# ---------------------------------------------------------------------------

HAND_NAMES: tuple[str, ...] = (
    "High Card", "Pair", "Two Pair", "Three of a Kind", "Straight", "Flush",
    "Full House", "Four of a Kind", "Straight Flush", "Five of a Kind", "Flush House", "Flush Five",
)

NUM_GLOBAL = 24
NUM_HAND_LEVELS = 12
NUM_DECK_HIST = 17      # 4 suits + 13 ranks

N_OWNED_JOKERS, D_OWNED_JOKER = 8, 10
N_SHOP_ITEMS, D_SHOP_ITEM = 10, 9
N_BOOSTERS, D_BOOSTER = 5, 8
N_VOUCHERS, D_VOUCHER = 4, 3
N_CONSUMABLES, D_CONSUMABLE = 4, 5
N_PACK_CARDS, D_PACK_CARD = 5, 9
NUM_TAG_BOSS = 6

NUM_NUMERIC = (
    NUM_GLOBAL + NUM_HAND_LEVELS + NUM_DECK_HIST
    + N_OWNED_JOKERS * D_OWNED_JOKER
    + N_SHOP_ITEMS * D_SHOP_ITEM
    + N_BOOSTERS * D_BOOSTER
    + N_VOUCHERS * D_VOUCHER
    + N_CONSUMABLES * D_CONSUMABLE
    + N_PACK_CARDS * D_PACK_CARD
    + NUM_TAG_BOSS
)  # 24 + 12 + 17 + 80 + 90 + 40 + 12 + 20 + 45 + 6 = 346

# Discrete ID column layout
ID_OWNED_START = NUM_NUMERIC                           # 346
ID_SHOP_START = ID_OWNED_START + N_OWNED_JOKERS        # 354
ID_PACK_START = ID_SHOP_START + N_SHOP_ITEMS           # 364
ID_VOUCHER_START = ID_PACK_START + N_PACK_CARDS        # 369
ID_CONS_START = ID_VOUCHER_START + N_VOUCHERS          # 373
ID_TAG_COL = ID_CONS_START + N_CONSUMABLES             # 377
ID_BOSS_COL = ID_TAG_COL + 1                           # 378
ID_BEST_HAND_COL = ID_BOSS_COL + 1                     # 379

NUM_DISCRETE_IDS = 8 + 10 + 5 + 4 + 4 + 1 + 1 + 1     # 34
OBS_DIM_OLD = NUM_NUMERIC + NUM_DISCRETE_IDS          # 380

# V2.5 Feature Expansion: 42 new numeric columns appended at cols 380..421
NUM_SCORE_HEADROOM = 10
NUM_STD_PACK_COLS = 5 * 6                              # 30
NUM_ANTE8_URGENCY = 2
NUM_NEW_NUMERIC = NUM_SCORE_HEADROOM + NUM_STD_PACK_COLS + NUM_ANTE8_URGENCY  # 42

NEW_NUMERIC_START = OBS_DIM_OLD                        # 380
NUM_NUMERIC_V25 = NUM_NUMERIC + NUM_NEW_NUMERIC        # 346 + 42 = 388
OBS_DIM_V2 = OBS_DIM_OLD + NUM_NEW_NUMERIC             # 422
OBS_DIM_V25 = OBS_DIM_V2                               # 422

# Vocabulary sizes
NUM_UNIFIED_ITEM_IDS = 320
NUM_VOUCHER_IDS = 45
NUM_TAG_IDS = 40
NUM_BOSS_IDS = 40
NUM_HAND_IDS = 16

POSITIONAL_KEYS = frozenset({"j_blueprint", "j_brainstorm", "j_ceremonial"})


# ---------------------------------------------------------------------------
# ID Mapping Dictionaries
# ---------------------------------------------------------------------------

def _build_unified_catalogue() -> tuple[dict[str, int], dict[str, int], dict[str, int], dict[str, int]]:
    """Build unified item catalogue (jokers 1..150, planets 151..170, tarots/spectrals 171..220)."""
    from jackdaw.engine.data import load
    centers = load("centers")
    item_map: dict[str, int] = {}
    voucher_map: dict[str, int] = {}
    tag_map: dict[str, int] = {}
    boss_map: dict[str, int] = {}

    j_idx = 1
    p_idx = 151
    t_idx = 171
    v_idx = 1
    for k, v in sorted(centers.items()):
        typ = str(v.get("set", "") or "").lower()
        if typ == "joker":
            item_map[k] = j_idx
            j_idx += 1
        elif typ == "planet":
            item_map[k] = p_idx
            p_idx += 1
        elif typ in ("tarot", "spectral"):
            item_map[k] = t_idx
            t_idx += 1
        elif typ == "voucher":
            voucher_map[k] = v_idx
            v_idx += 1

    # Tags
    for i, tag in enumerate([
        "tag_uncommon", "tag_rare", "tag_negative", "tag_foil", "tag_holo", "tag_poly",
        "tag_investment", "tag_voucher", "tag_boss", "tag_standard", "tag_charm", "tag_meteor",
        "tag_buffoon", "tag_handy", "tag_garbage", "tag_ethereal", "tag_coupon", "tag_double",
        "tag_juggle", "tag_d_six", "tag_top_up", "tag_speed", "tag_orbital", "tag_economy",
    ], start=1):
        tag_map[tag] = i

    # Bosses
    for i, boss in enumerate([
        "bl_hook", "bl_ox", "bl_house", "bl_wheel", "bl_arm", "bl_club", "bl_fish",
        "bl_psychic", "bl_goad", "bl_water", "bl_window", "bl_manacle", "bl_eye",
        "bl_mouth", "bl_plant", "bl_serpent", "bl_pillar", "bl_needle", "bl_head",
        "bl_tooth", "bl_flint", "bl_mark", "bl_final_acorn", "bl_final_leaf",
        "bl_final_vessel", "bl_final_heart", "bl_final_bell",
    ], start=1):
        boss_map[boss] = i

    return item_map, voucher_map, tag_map, boss_map


_ITEM_MAP, _VOUCHER_MAP, _TAG_MAP, _BOSS_MAP = _build_unified_catalogue()


def unified_item_id(key: Any) -> int:
    return _ITEM_MAP.get(str(key or ""), 0)


def voucher_id(key: Any) -> int:
    return _VOUCHER_MAP.get(str(key or ""), 0)


def tag_id(key: Any) -> int:
    return _TAG_MAP.get(str(key or ""), 0)


def boss_id(key: Any) -> int:
    return _BOSS_MAP.get(str(key or ""), 0)


def hand_type_id(hand_name: str) -> int:
    try:
        return HAND_NAMES.index(hand_name) + 1
    except ValueError:
        return 0


def _edition_code(x: Any) -> float:
    ed = str(x or "").lower()
    if "foil" in ed:
        return 1.0
    if "holo" in ed:
        return 2.0
    if "poly" in ed:
        return 3.0
    if "negative" in ed:
        return 4.0
    return 0.0


# ---------------------------------------------------------------------------
# Card Modifiers & Blind Calculation Helpers for V2.5
# ---------------------------------------------------------------------------

BASE_ANTE_CHIPS: dict[int, float] = {
    1: 300.0, 2: 800.0, 3: 2000.0, 4: 5000.0,
    5: 11000.0, 6: 20000.0, 7: 35000.0, 8: 50000.0,
}


def get_upcoming_blind_target(run: Run) -> float:
    """Compute the chip target of the upcoming blind."""
    chips = float(getattr(run.game.blind, "chips", 0) or 0)
    if chips > 0.0:
        return chips
    ante = int(run.ante)
    base = BASE_ANTE_CHIPS.get(ante, 50000.0 * max(1, ante - 7))
    r_mod = run.round % 3
    if r_mod == 0:
        # Start of ante / round 0 or boss cleared: upcoming is Small Blind
        return base * 1.0
    elif r_mod == 1:
        # Small blind cleared: upcoming is Big Blind
        return base * 1.5
    else:
        # Big blind cleared: upcoming is Boss Blind
        boss_k = run.boss_key() or ""
        if boss_k == "bl_final_vessel":
            return base * 6.0
        elif boss_k == "bl_wall":
            return base * 4.0
        else:
            return base * 2.0


def _is_blue_seal(card: Any) -> bool:
    return str(getattr(card, "seal", "") or "").lower() == "blue"


def _is_purple_seal(card: Any) -> bool:
    return str(getattr(card, "seal", "") or "").lower() == "purple"


def _is_gold_seal(card: Any) -> bool:
    return str(getattr(card, "seal", "") or "").lower() == "gold"


def _is_red_seal(card: Any) -> bool:
    return str(getattr(card, "seal", "") or "").lower() == "red"


def _is_gold_card(card: Any) -> bool:
    k = str(getattr(card, "key", "") or "").lower()
    return (k == "m_gold" or "gold" in k or getattr(card, "ability", {}).get("h_dollars", 0) > 0)


def _is_steel_card(card: Any) -> bool:
    k = str(getattr(card, "key", "") or "").lower()
    return (k == "m_steel" or "steel" in k or getattr(card, "ability", {}).get("h_x_mult", 0) > 0)


def _is_glass_card(card: Any) -> bool:
    k = str(getattr(card, "key", "") or "").lower()
    return (k == "m_glass" or "glass" in k)


def _is_lucky_card(card: Any) -> bool:
    k = str(getattr(card, "key", "") or "").lower()
    return (k == "m_lucky" or "lucky" in k)


# ---------------------------------------------------------------------------
# ShopFeaturesV2 Feature Encoder
# ---------------------------------------------------------------------------

class ShopFeaturesV2:
    """Full-observability observation encoder for BalatroShopEnvV2 (380-dim)."""

    def __init__(self) -> None:
        self.obs_dim = OBS_DIM_V2
        self._last_ante = -1
        self._cached_boss_key: str = ""
        self._cached_tags: tuple[str, ...] = ()
        self._deck_mod_cache: dict[tuple[Any, ...], tuple[int, int, int, int, int, int, int]] = {}
        self._tag_cache: dict[tuple[int, int], tuple[str, str]] = {}

    def encode(self, run: Run) -> np.ndarray:
        game = run.game
        out = np.zeros(OBS_DIM_V2, dtype=np.float32)
        idx = 0

        # ===================================================================
        # 1. Global scalars (24)
        # ===================================================================
        dollars = float(run.dollars)
        ante = float(run.ante)
        target = float(getattr(game.blind, "chips", 0) or 0)
        chips = float(getattr(game, "chips", 0) or 0)

        out[idx] = ante / 8.0; idx += 1
        out[idx] = (run.round % 3) / 3.0; idx += 1
        out[idx] = min(dollars / 50.0, 2.0); idx += 1
        out[idx] = (dollars % 5.0) / 5.0; idx += 1               # interest progress
        out[idx] = min(dollars // 5.0, 5.0) / 5.0; idx += 1      # interest bracket
        out[idx] = len(game.jokers) / 8.0; idx += 1
        out[idx] = float(getattr(game, "joker_slots", 5) or 5) / 8.0; idx += 1
        out[idx] = float(run.hands_left) / 4.0; idx += 1
        out[idx] = float(run.discards_left) / 4.0; idx += 1
        out[idx] = float(math.log1p(max(0.0, target)) / 12.0); idx += 1
        out[idx] = float(min(1.0, chips / target)) if target > 0 else 0.0; idx += 1
        out[idx] = 1.0 if getattr(game.blind, "boss", False) else 0.0; idx += 1
        out[idx] = len(game.consumables) / 4.0; idx += 1
        out[idx] = float(getattr(game, "consumable_slots", 2) or 2) / 4.0; idx += 1
        out[idx] = float(getattr(game, "reroll_cost", 5) or 5) / 10.0; idx += 1
        out[idx] = float(getattr(game, "free_rerolls", 0) or 0) / 3.0; idx += 1
        out[idx] = 1.0 if run.phase == "pack_opening" else 0.0; idx += 1
        out[idx] = 1.0 if run.phase == "blind_select" else 0.0; idx += 1
        out[idx] = 1.0 if run.phase == "shop" else 0.0; idx += 1

        # Incremental deck stats
        deck_size = float(getattr(run, "deck_size", 52) or 52)
        out[idx] = deck_size / 52.0; idx += 1
        enhanced_cnt = 0
        sealed_cnt = 0
        edition_cnt = 0
        blue_seal_cnt = 0
        steel_cnt = 0
        glass_cnt = 0
        gold_cnt = 0
        cache_key = (id(game), int(run.ante), int(run.round), int(getattr(run, "cleared_rounds", 0)), len(game.consumables), str(run.phase))
        cached_mods = self._deck_mod_cache.get(cache_key)
        if cached_mods is not None:
            enhanced_cnt, sealed_cnt, edition_cnt, blue_seal_cnt, steel_cnt, glass_cnt, gold_cnt = cached_mods
        else:
            try:
                for c in game.deck:
                    if getattr(c, "key", "c_base") not in ("c_base", "", None):
                        enhanced_cnt += 1
                    if getattr(c, "seal", None):
                        sealed_cnt += 1
                        if _is_blue_seal(c):
                            blue_seal_cnt += 1
                    if getattr(c, "edition", None):
                        edition_cnt += 1
                    if _is_steel_card(c):
                        steel_cnt += 1
                    if _is_glass_card(c):
                        glass_cnt += 1
                    if _is_gold_card(c):
                        gold_cnt += 1
                if len(self._deck_mod_cache) > 2000:
                    self._deck_mod_cache.clear()
                self._deck_mod_cache[cache_key] = (enhanced_cnt, sealed_cnt, edition_cnt, blue_seal_cnt, steel_cnt, glass_cnt, gold_cnt)
            except Exception:
                pass
        out[idx] = enhanced_cnt / 52.0; idx += 1
        out[idx] = sealed_cnt / 52.0; idx += 1
        out[idx] = edition_cnt / 52.0; idx += 1
        out[idx] = float(getattr(run, "_bosses_cleared", 0) or 0) / 8.0; idx += 1
        assert idx == NUM_GLOBAL, f"Global scalars mismatch: {idx} vs {NUM_GLOBAL}"

        # ===================================================================
        # 2. Hand levels (12)
        # ===================================================================
        levels = getattr(game, "hand_levels", {}) or {}
        best_hand_name = "Flush"
        max_h_lvl = 1.0
        for h_name in HAND_NAMES:
            hl = levels.get(h_name)
            lvl = float(getattr(hl, "level", 1.0) or 1.0) if hl is not None else 1.0
            out[idx] = min(lvl, 20.0) / 20.0; idx += 1
            if lvl > max_h_lvl:
                max_h_lvl = lvl
                best_hand_name = h_name
        assert idx == NUM_GLOBAL + NUM_HAND_LEVELS

        # ===================================================================
        # 3. Cached deck suit/rank histogram (17)
        # ===================================================================
        # 4 suits (Spades, Hearts, Clubs, Diamonds)
        # 13 ranks (2..Ace)
        suit_counts = [0] * 4
        rank_counts = [0] * 13
        counts = getattr(run, "deck_counts", None)
        if counts and len(counts) == 52:
            for ri in range(13):
                for si in range(4):
                    c = counts[ri * 4 + si]
                    rank_counts[ri] += c
                    suit_counts[si] += c
        for si in range(4):
            out[idx] = suit_counts[si] / 13.0; idx += 1
        for ri in range(13):
            out[idx] = rank_counts[ri] / 4.0; idx += 1
        assert idx == NUM_GLOBAL + NUM_HAND_LEVELS + NUM_DECK_HIST

        # ===================================================================
        # 4. 8 Owned Jokers (8 * 10 = 80)
        # ===================================================================
        owned_jokers = list(game.jokers)
        base_mult = owned_mult(owned_jokers)
        for k in range(N_OWNED_JOKERS):
            if k < len(owned_jokers):
                j = owned_jokers[k]
                key = str(j.key)
                xm, m, c = joker_stats(j)
                ab = getattr(j, "ability", {}) or {}
                # Extract scaling counter (mult, chips, or x_mult stored in ability)
                scale_counter = 0.0
                if key in SCALING:
                    scale_counter = max(
                        float(ab.get("mult", 0.0) or 0.0) / 50.0,
                        float(ab.get("chips", 0.0) or 0.0) / 200.0,
                        float(ab.get("x_mult", 1.0) or 1.0) / 5.0,
                        float(ab.get("caino_xmult", 1.0) or 1.0) / 5.0,
                    )
                out[idx] = min(xm / 5.0, 2.0); idx += 1
                out[idx] = min(m / 20.0, 2.0); idx += 1
                out[idx] = min(c / 200.0, 2.0); idx += 1
                out[idx] = min(float(getattr(j, "sell_cost", 0) or 0) / 10.0, 2.0); idx += 1
                out[idx] = k / 8.0; idx += 1
                out[idx] = _edition_code(getattr(j, "edition", None)) / 4.0; idx += 1
                out[idx] = 1.0 if key in SCALING else 0.0; idx += 1
                out[idx] = min(scale_counter, 2.0); idx += 1
                out[idx] = min(joker_power(j, base_mult, int(ante)) / 60.0, 2.0); idx += 1
                out[idx] = 1.0 if key in POSITIONAL_KEYS else 0.0; idx += 1
            else:
                idx += D_OWNED_JOKER

        # ===================================================================
        # 5. 10 Shop Items (10 * 9 = 90)
        # ===================================================================
        shelf = list(game.shop_jokers)
        for k in range(N_SHOP_ITEMS):
            if k < len(shelf):
                card = shelf[k]
                key = str(card.key)
                cost = float(getattr(card, "cost", 99) or 99)
                out[idx] = min(cost / 10.0, 2.0); idx += 1
                out[idx] = 1.0 if cost <= dollars else 0.0; idx += 1
                out[idx] = 1.0 if key.startswith("j_") else 0.0; idx += 1
                out[idx] = 1.0 if key in PLANETS else 0.0; idx += 1
                out[idx] = 1.0 if (is_tarot_or_spectral(key) and "spectral" not in key) else 0.0; idx += 1
                out[idx] = 1.0 if "spectral" in key or key in ("c_cryptid", "c_immolate", "c_aura", "c_deja_vu", "c_trance", "c_medium") else 0.0; idx += 1
                out[idx] = _edition_code(getattr(card, "edition", None)) / 4.0; idx += 1
                pwr = joker_power(card, base_mult, int(ante)) if key.startswith("j_") else tarot_value(key)
                out[idx] = min(pwr / 60.0, 2.0); idx += 1
                out[idx] = k / 10.0; idx += 1
            else:
                idx += D_SHOP_ITEM

        # ===================================================================
        # 6. 5 Boosters (5 * 8 = 40)
        # ===================================================================
        boosters = list(game.shop_boosters)
        for k in range(N_BOOSTERS):
            if k < len(boosters):
                b = boosters[k]
                key = str(b.key).lower()
                cost = float(getattr(b, "cost", 99) or 99)
                out[idx] = min(cost / 10.0, 2.0); idx += 1
                out[idx] = 1.0 if cost <= dollars else 0.0; idx += 1
                out[idx] = 1.0 if "buffoon" in key else 0.0; idx += 1
                out[idx] = 1.0 if "celestial" in key else 0.0; idx += 1
                out[idx] = 1.0 if "arcana" in key else 0.0; idx += 1
                out[idx] = 1.0 if "spectral" in key else 0.0; idx += 1
                out[idx] = 1.0 if "standard" in key else 0.0; idx += 1
                out[idx] = 1.0 if ("mega" in key or "jumbo" in key) else 0.0; idx += 1
            else:
                idx += D_BOOSTER

        # ===================================================================
        # 7. 4 Vouchers (4 * 3 = 12)
        # ===================================================================
        vouchers = list(game.shop_vouchers)
        for k in range(N_VOUCHERS):
            if k < len(vouchers):
                v = vouchers[k]
                cost = float(getattr(v, "cost", 99) or 99)
                out[idx] = min(cost / 10.0, 2.0); idx += 1
                out[idx] = 1.0 if cost <= dollars else 0.0; idx += 1
                out[idx] = 1.0; idx += 1
            else:
                idx += D_VOUCHER

        # ===================================================================
        # 8. 4 Consumables (4 * 5 = 20)
        # ===================================================================
        consumables = list(game.consumables)
        for k in range(N_CONSUMABLES):
            if k < len(consumables):
                c = consumables[k]
                key = str(c.key)
                out[idx] = 1.0; idx += 1
                out[idx] = 1.0 if key in PLANETS else 0.0; idx += 1
                out[idx] = 1.0 if (is_tarot_or_spectral(key) and "spectral" not in key) else 0.0; idx += 1
                out[idx] = 1.0 if ("spectral" in key or key in ("c_cryptid", "c_immolate", "c_aura", "c_deja_vu", "c_trance", "c_medium")) else 0.0; idx += 1
                out[idx] = min(float(getattr(c, "sell_cost", 0) or 0) / 10.0, 2.0); idx += 1
            else:
                idx += D_CONSUMABLE

        # ===================================================================
        # 9. 5 Pack Cards (5 * 9 = 45)
        # ===================================================================
        pack_cards = list(game.pack_cards)
        for k in range(N_PACK_CARDS):
            if k < len(pack_cards):
                c = pack_cards[k]
                key = str(c.key)
                out[idx] = 1.0; idx += 1
                out[idx] = 1.0 if key.startswith("j_") else 0.0; idx += 1
                out[idx] = 1.0 if key in PLANETS else 0.0; idx += 1
                out[idx] = 1.0 if (is_tarot_or_spectral(key) and "spectral" not in key) else 0.0; idx += 1
                out[idx] = 1.0 if ("spectral" in key or key in ("c_cryptid", "c_immolate", "c_aura", "c_deja_vu", "c_trance", "c_medium")) else 0.0; idx += 1
                out[idx] = 1.0 if getattr(c, "rank", None) is not None else 0.0; idx += 1
                out[idx] = _edition_code(getattr(c, "edition", None)) / 4.0; idx += 1
                pwr = joker_power(c, base_mult, int(ante)) if key.startswith("j_") else tarot_value(key)
                out[idx] = min(pwr / 60.0, 2.0); idx += 1
                out[idx] = k / 5.0; idx += 1
            else:
                idx += D_PACK_CARD

        # ===================================================================
        # 10. Skip tag & Boss context (6)
        # ===================================================================
        boss_k = run.boss_key() or ""
        tag_val_small = 0.0
        tag_val_big = 0.0
        t_s = ""
        t_b = ""
        tag_cache_key = (id(game), int(run.ante))
        if tag_cache_key in self._tag_cache:
            t_s, t_b = self._tag_cache[tag_cache_key]
        else:
            try:
                from rl_upgrade.shopper import _tag_for_blind
                t_s = _tag_for_blind(game, "small")
                t_b = _tag_for_blind(game, "big")
                if len(self._tag_cache) > 200:
                    self._tag_cache.clear()
                self._tag_cache[tag_cache_key] = (t_s, t_b)
            except Exception:
                t_s, t_b = "", ""

        try:
            from rl_upgrade.shopper import TAG_VALUE
            tag_val_small = TAG_VALUE.get(t_s, 0.0)
            tag_val_big = TAG_VALUE.get(t_b, 0.0)
        except Exception:
            pass

        out[idx] = min(tag_val_small / 10.0, 2.0); idx += 1
        out[idx] = min(tag_val_big / 10.0, 2.0); idx += 1
        out[idx] = 2.0 if boss_k == "bl_final_vessel" else 1.0; idx += 1  # boss mult
        out[idx] = 1.0 if boss_k in ("bl_goad", "bl_window", "bl_head", "bl_club") else 0.0; idx += 1
        out[idx] = 1.0 if boss_k in ("bl_plant", "bl_pillar", "bl_flint", "bl_mark") else 0.0; idx += 1
        out[idx] = 1.0 if boss_k == "bl_final_leaf" else 0.0; idx += 1   # sell joker boss
        assert idx == NUM_NUMERIC, f"Numeric columns mismatch: {idx} vs {NUM_NUMERIC}"

        # ===================================================================
        # 11. Discrete ID Columns (34)
        # ===================================================================
        # Owned jokers (8)
        for k in range(N_OWNED_JOKERS):
            out[idx] = float(unified_item_id(owned_jokers[k].key)) if k < len(owned_jokers) else 0.0
            idx += 1

        # Shop items (10)
        for k in range(N_SHOP_ITEMS):
            out[idx] = float(unified_item_id(shelf[k].key)) if k < len(shelf) else 0.0
            idx += 1

        # Pack cards (5)
        for k in range(N_PACK_CARDS):
            out[idx] = float(unified_item_id(pack_cards[k].key)) if k < len(pack_cards) else 0.0
            idx += 1

        # Vouchers (4)
        for k in range(N_VOUCHERS):
            out[idx] = float(voucher_id(vouchers[k].key)) if k < len(vouchers) else 0.0
            idx += 1

        # Consumables (4)
        for k in range(N_CONSUMABLES):
            out[idx] = float(unified_item_id(consumables[k].key)) if k < len(consumables) else 0.0
            idx += 1

        # Skip tag ID (1)
        tag_key = t_s if (run.round % 3) == 0 else t_b
        out[idx] = float(tag_id(tag_key)); idx += 1

        # Boss ID (1)
        out[idx] = float(boss_id(boss_k)); idx += 1

        # Best leveled hand ID (1)
        out[idx] = float(hand_type_id(best_hand_name)); idx += 1

        assert idx == NEW_NUMERIC_START, f"New numeric start mismatch: {idx} vs {NEW_NUMERIC_START}"

        # ===================================================================
        # 12. Score Headroom Block (10 cols: 380..389)
        # ===================================================================
        last_best = float(getattr(run, "_last_best_hand_score", 0.0) or 0.0)
        last_chips_per_hand = float(getattr(run, "_last_blind_chips_per_hand", 0.0) or 0.0)
        last_hands = float(getattr(run, "_last_hands_used", 0.0) or 0.0)
        next_target = float(get_upcoming_blind_target(run))
        hands_left = float(getattr(run, "hands_left", 4.0) or 4.0)

        out[idx] = float(math.log1p(max(0.0, last_best)) / 14.0); idx += 1
        out[idx] = float(math.log1p(max(0.0, last_chips_per_hand)) / 14.0); idx += 1
        out[idx] = float(min(last_best / max(1.0, next_target), 4.0) / 4.0); idx += 1
        out[idx] = float(min((last_best * max(1.0, hands_left)) / max(1.0, next_target), 4.0) / 4.0); idx += 1
        out[idx] = float(min((last_best * max(1.0, hands_left)) / 100000.0, 4.0) / 4.0); idx += 1
        out[idx] = float(min(last_hands, 6.0) / 6.0); idx += 1
        out[idx] = float(min(blue_seal_cnt, 8) / 8.0); idx += 1
        out[idx] = float(min(steel_cnt, 12) / 12.0); idx += 1
        out[idx] = float(min(glass_cnt, 12) / 12.0); idx += 1
        out[idx] = float(min(gold_cnt, 12) / 12.0); idx += 1
        assert idx == NEW_NUMERIC_START + NUM_SCORE_HEADROOM, f"Headroom mismatch: {idx} vs {NEW_NUMERIC_START + NUM_SCORE_HEADROOM}"

        # ===================================================================
        # 13. Standard Pack Card Modifiers (30 cols: 390..419, 5 slots x 6 cols)
        # ===================================================================
        for k in range(N_PACK_CARDS):
            if k < len(pack_cards):
                c = pack_cards[k]
                is_std = getattr(c, "rank", None) is not None
                if is_std:
                    out[idx] = 1.0 if _is_blue_seal(c) else 0.0; idx += 1
                    out[idx] = 1.0 if _is_purple_seal(c) else 0.0; idx += 1
                    out[idx] = 1.0 if (_is_red_seal(c) or _is_gold_seal(c)) else 0.0; idx += 1
                    out[idx] = 1.0 if (_is_gold_card(c) or _is_steel_card(c)) else 0.0; idx += 1
                    out[idx] = 1.0 if (_is_glass_card(c) or _is_lucky_card(c)) else 0.0; idx += 1
                    rank_str = str(getattr(c, "rank", "") or "")
                    rank_val = (RANKS.index(rank_str) + 2) if rank_str in RANKS else 0
                    out[idx] = float(rank_val) / 14.0; idx += 1
                else:
                    idx += 6
            else:
                idx += 6
        assert idx == NEW_NUMERIC_START + NUM_SCORE_HEADROOM + NUM_STD_PACK_COLS, f"Pack cols mismatch: {idx}"

        # ===================================================================
        # 14. Upcoming Ante-8 Boss Urgency (2 cols: 420..421)
        # ===================================================================
        out[idx] = 1.0 if int(run.ante) == 8 else 0.0; idx += 1
        out[idx] = 1.0 if boss_k == "bl_final_vessel" else 0.0; idx += 1

        assert idx == OBS_DIM_V2, f"Total OBS_DIM_V2 mismatch: {idx} vs {OBS_DIM_V2}"
        return out


# ---------------------------------------------------------------------------
# Neural Feature Extractor with Multi-Head Self-Attention
# ---------------------------------------------------------------------------

class ShopObsExtractorV2(BaseFeaturesExtractor):
    """Shared item embedding + entity self-attention + numeric MLP (features_dim=256).

    Tokens: [8 owned_jokers + 10 shop_items + 5 pack_cards] = 23 entity tokens.
    Token vector = Linear(numeric_row_dim + 16, 64) -> TransformerEncoder (2 layers, 2 heads).
    Concatenated with 128-dim numeric MLP and small discrete embeddings (vouchers, tag, boss, hand).
    """

    def __init__(
        self,
        observation_space: spaces.Space,
        features_dim: int = 256,
        d_model: int = 64,
        nhead: int = 2,
        num_layers: int = 2,
    ) -> None:
        super().__init__(observation_space, features_dim)
        self.d_model = d_model
        obs_dim = observation_space.shape[0] if observation_space.shape else OBS_DIM_V2
        self.is_v25 = (obs_dim >= OBS_DIM_V2)
        num_inputs = NUM_NUMERIC_V25 if self.is_v25 else NUM_NUMERIC

        # Shared unified item embedding
        self.item_emb = nn.Embedding(NUM_UNIFIED_ITEM_IDS, 16, padding_idx=0)

        # Small embeddings for auxiliary discrete IDs
        self.voucher_emb = nn.Embedding(NUM_VOUCHER_IDS, 6, padding_idx=0)
        self.tag_emb = nn.Embedding(NUM_TAG_IDS, 6, padding_idx=0)
        self.boss_emb = nn.Embedding(NUM_BOSS_IDS, 6, padding_idx=0)
        self.hand_emb = nn.Embedding(NUM_HAND_IDS, 6, padding_idx=0)

        # Token input projections to d_model=64
        self.proj_owned = nn.Linear(D_OWNED_JOKER + 16, d_model)
        self.proj_shop = nn.Linear(D_SHOP_ITEM + 16, d_model)
        self.proj_pack = nn.Linear(D_PACK_CARD + 16, d_model)

        # 2-layer multi-head self-attention
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=128,
            dropout=0.0,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Numeric MLP over numeric features (346 for V2, 388 for V2.5)
        self.numeric_mlp = nn.Sequential(
            nn.Linear(num_inputs, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )

        # Combined representation projection:
        # numeric (128) + attention_pooled (64) + vouchers (4 * 6 = 24) + consumables (4 * 16 = 64) + tag (6) + boss (6) + hand (6)
        # = 128 + 64 + 24 + 64 + 6 + 6 + 6 = 298
        in_dim = 128 + d_model + 4 * 6 + 4 * 16 + 6 + 6 + 6
        self.out_proj = nn.Sequential(
            nn.Linear(in_dim, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        b = observations.shape[0]

        # 1. Numeric block
        if not self.is_v25:
            num_feat = observations[:, :NUM_NUMERIC]
        else:
            num_feat = torch.cat([
                observations[:, :NUM_NUMERIC],
                observations[:, NEW_NUMERIC_START:NEW_NUMERIC_START + NUM_NEW_NUMERIC]
            ], dim=-1)
        num_rep = self.numeric_mlp(num_feat)

        # 2. Extract item tokens [8 owned + 10 shop + 5 pack]
        # Owned jokers: numeric rows in cols 53..132 (NUM_GLOBAL+NUM_HAND_LEVELS+NUM_DECK_HIST = 53)
        off_owned = NUM_GLOBAL + NUM_HAND_LEVELS + NUM_DECK_HIST
        owned_num = observations[:, off_owned:off_owned + N_OWNED_JOKERS * D_OWNED_JOKER].view(b, N_OWNED_JOKERS, D_OWNED_JOKER)
        owned_ids = observations[:, ID_OWNED_START:ID_OWNED_START + N_OWNED_JOKERS].long().clamp(0, NUM_UNIFIED_ITEM_IDS - 1)
        owned_tok = self.proj_owned(torch.cat([owned_num, self.item_emb(owned_ids)], dim=-1))

        # Shop items: numeric rows in cols 133..222
        off_shop = off_owned + N_OWNED_JOKERS * D_OWNED_JOKER
        shop_num = observations[:, off_shop:off_shop + N_SHOP_ITEMS * D_SHOP_ITEM].view(b, N_SHOP_ITEMS, D_SHOP_ITEM)
        shop_ids = observations[:, ID_SHOP_START:ID_SHOP_START + N_SHOP_ITEMS].long().clamp(0, NUM_UNIFIED_ITEM_IDS - 1)
        shop_tok = self.proj_shop(torch.cat([shop_num, self.item_emb(shop_ids)], dim=-1))

        # Pack cards: numeric rows in cols 295..339
        off_pack = off_shop + N_SHOP_ITEMS * D_SHOP_ITEM + N_BOOSTERS * D_BOOSTER + N_VOUCHERS * D_VOUCHER + N_CONSUMABLES * D_CONSUMABLE
        pack_num = observations[:, off_pack:off_pack + N_PACK_CARDS * D_PACK_CARD].view(b, N_PACK_CARDS, D_PACK_CARD)
        pack_ids = observations[:, ID_PACK_START:ID_PACK_START + N_PACK_CARDS].long().clamp(0, NUM_UNIFIED_ITEM_IDS - 1)
        pack_tok = self.proj_pack(torch.cat([pack_num, self.item_emb(pack_ids)], dim=-1))

        # Concatenate 23 entity tokens and run self-attention
        tokens = torch.cat([owned_tok, shop_tok, pack_tok], dim=1)  # [b, 23, 64]
        attn_out = self.transformer(tokens)                         # [b, 23, 64]
        attn_pooled = attn_out.mean(dim=1)                          # [b, 64]

        # 3. Discrete embeddings for vouchers, consumables, tag, boss, hand
        v_ids = observations[:, ID_VOUCHER_START:ID_VOUCHER_START + N_VOUCHERS].long().clamp(0, NUM_VOUCHER_IDS - 1)
        v_rep = self.voucher_emb(v_ids).flatten(1)                  # [b, 24]

        c_ids = observations[:, ID_CONS_START:ID_CONS_START + N_CONSUMABLES].long().clamp(0, NUM_UNIFIED_ITEM_IDS - 1)
        c_rep = self.item_emb(c_ids).flatten(1)                     # [b, 64]

        t_id = observations[:, ID_TAG_COL].long().clamp(0, NUM_TAG_IDS - 1)
        tag_rep = self.tag_emb(t_id)                                # [b, 6]

        b_id = observations[:, ID_BOSS_COL].long().clamp(0, NUM_BOSS_IDS - 1)
        boss_rep = self.boss_emb(b_id)                              # [b, 6]

        h_id = observations[:, ID_BEST_HAND_COL].long().clamp(0, NUM_HAND_IDS - 1)
        hand_rep = self.hand_emb(h_id)                              # [b, 6]

        # Combine all representations
        all_rep = torch.cat([num_rep, attn_pooled, v_rep, c_rep, tag_rep, boss_rep, hand_rep], dim=-1)
        return self.out_proj(all_rep)


# ---------------------------------------------------------------------------
# Zero-Init Weight Transfer Loader (V2 -> V2.5)
# ---------------------------------------------------------------------------

def expand_and_load_v25(
    target_model_or_policy: Any,
    source_model_or_path: Any,
    device: str | torch.device = "cpu",
) -> None:
    """Transfer weights from V2 model (380-obs, 346-num) to V2.5 model (422-obs, 388-num).

    Guarantees bit-for-bit exact Step-0 parity:
    - Copies all attention projections, embeddings, MLP layers, and action/value heads 1:1.
    - Maps numeric_mlp[0].weight (128, 346) -> (128, 388) by copying cols 0..345 and zero-initializing cols 346..387.
    """
    from pathlib import Path
    from sb3_contrib import MaskablePPO

    if hasattr(target_model_or_policy, "policy"):
        target_policy = target_model_or_policy.policy
    else:
        target_policy = target_model_or_policy

    if isinstance(source_model_or_path, (str, Path)):
        source_model = MaskablePPO.load(str(source_model_or_path), device=device)
        source_policy = source_model.policy
    elif hasattr(source_model_or_path, "policy"):
        source_policy = source_model_or_path.policy
    else:
        source_policy = source_model_or_path

    # Transfer feature extractors (pi and vf)
    extractors = [("pi_features_extractor", target_policy.pi_features_extractor, source_policy.pi_features_extractor)]
    if hasattr(target_policy, "vf_features_extractor") and hasattr(source_policy, "vf_features_extractor"):
        extractors.append(("vf_features_extractor", target_policy.vf_features_extractor, source_policy.vf_features_extractor))

    for name, tgt_ext, src_ext in extractors:
        src_sd = src_ext.state_dict()
        tgt_sd = tgt_ext.state_dict()
        for k, v in src_sd.items():
            if k == "numeric_mlp.0.weight":
                # Shape: target is (128, 388), source is (128, 346)
                tgt_weight = tgt_sd[k].clone()
                tgt_weight[:, :NUM_NUMERIC] = v.to(tgt_weight.device)
                tgt_weight[:, NUM_NUMERIC:].zero_()
                tgt_sd[k] = tgt_weight
            elif k in tgt_sd:
                tgt_sd[k] = v.to(tgt_sd[k].device).clone()
        tgt_ext.load_state_dict(tgt_sd)

    # Transfer mlp_extractor, value_net, action_net
    target_policy.mlp_extractor.load_state_dict(source_policy.mlp_extractor.state_dict())
    target_policy.value_net.load_state_dict(source_policy.value_net.state_dict())
    target_policy.action_net.load_state_dict(source_policy.action_net.state_dict())

