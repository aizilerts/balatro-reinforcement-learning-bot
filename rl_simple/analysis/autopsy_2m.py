"""Autopsy & Bottleneck Analysis on 2M Trained Shop Policy (PR 3 Continuation Diagnostic).

Analytical Components:
1. Ante 7 & Ante 8 Death Autopsy:
   - Evaluates all 300 TEST_SEEDS and 100 VAL_SEEDS with shop_v2_2m/last.zip + GreedyScorePlayer(use_tarots=True).
   - Detailed inspection of the 4 winning vs 4 losing Ante-8 runs from TEST_SEEDS:
     boss key, jokers held, bankroll at boss entry, top hand level, chips vs target.
   - Specific check for bl_final_leaf (Verdant Leaf) and other gimmick bosses.
   - Detailed inspection of Ante-7 deaths.
2. Hand-Player Ceiling Check (100 VAL_SEEDS):
   - Paired comparison of GreedyScorePlayer(use_tarots=True) vs SearchPlayer(samples=8, budget=32, allow_sells=True).
   - Paired delta ante and delta wins.
3. Shop Economy & Scaling Diagnostics by Ante (100 VAL_SEEDS):
   - Table by Ante (1..8): Mean Exit $, % >= $25, Rerolls/Shop, Replace/Shop, Mean xMult, Mean Scaling Jokers, Top Hand Level.
   - Comparison against 1M autopsy table.
4. Clean Seed Counts:
   - len(TRAIN_SEEDS), len(VAL_SEEDS), len(TEST_SEEDS).
"""

from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sb3_contrib import MaskablePPO

from jackdaw.core.game import IllegalActionError
from jackdaw.engine.actions import (
    Action,
    BuyAndUse,
    BuyCard,
    CashOut,
    Discard,
    OpenBooster,
    PickPackCard,
    PlayHand,
    RedeemVoucher,
    Reroll,
    SelectBlind,
    SellCard,
    SkipBlind,
    SkipPack,
    UseConsumable,
)
from rl_upgrade.evaluate import SEED_SETS, TEST_SEEDS, TRAIN_SEEDS, VAL_SEEDS
from rl_upgrade.joker_value import joker_stats
from rl_upgrade.player import GreedyScorePlayer, SearchPlayer, use_planets, use_tarots_in_hand
from rl_upgrade.shopper import PLANETS
from rl_upgrade.sim import Run

from rl_simple.tarot_targeter import is_tarot_or_spectral
from rl_simple.shop_features_v2 import ShopFeaturesV2, ShopObsExtractorV2
from rl_simple.shop_gym_v2 import (
    A_CONTINUE,
    A_REROLL,
    A_SKIP,
    POLICY_PHASES,
    ReplaceJokerPack,
    ReplaceJokerShop,
    XMULT_JOKER_KEYS,
    action_mask_v2,
    legal_actions_indexed_v2,
)

SCALING_JOKER_KEYS = {
    "j_green_joker", "j_ride_the_bus", "j_red_card", "j_spare_trousers", "j_supernova",
    "j_square", "j_wee", "j_fortune_teller", "j_flash", "j_constellation", "j_vampire",
    "j_hologram", "j_lucky_cat", "j_swashbuckler", "j_madness", "j_castle", "j_runner",
    "j_ice_cream", "j_erosion", "j_caino", "j_yorick", "j_ceremonial"
}

GIMMICK_BOSSES = {
    "bl_final_leaf": "Verdant Leaf (all cards debuffed until 1 joker sold)",
    "bl_final_vessel": "Violet Vessel (very large blind, 3x target)",
    "bl_final_bell": "Cerulean Bell (forces 1 card always selected)",
    "bl_final_heart": "Crimson Heart (one random joker disabled each hand)",
    "bl_final_acorn": "Amber Acorn (flips and shuffles all jokers)",
    "bl_plant": "The Plant (all face cards debuffed)",
    "bl_needle": "The Needle (play only 1 hand)",
    "bl_eye": "The Eye (no repeat hand types)",
    "bl_mouth": "The Mouth (play only 1 hand type)",
    "bl_pillar": "The Pillar (cards played previously this ante debuffed)",
    "bl_water": "The Water (start with 0 discards)",
    "bl_manacle": "The Manacle (-1 hand size)",
    "bl_ox": "The Ox (playing most played hand sets money to $0)",
}


class SearchPlayerWithTarots:
    def __init__(self, **kwargs: Any) -> None:
        self.player = SearchPlayer(**kwargs)

    def act(self, run: Run) -> Any:
        if run.phase == "selecting_hand":
            use_planets(run)
            use_tarots_in_hand(run)
        return self.player.act(run)


def step_policy_action(model: MaskablePPO, feat: ShopFeaturesV2, run: Run) -> Action | None:
    acts = legal_actions_indexed_v2(run)
    if not acts:
        return None
    obs = feat.encode(run)
    mask = action_mask_v2(run)
    act_idx, _ = model.predict(obs, action_masks=mask, deterministic=True)
    act = acts.get(int(act_idx)) or acts.get(A_CONTINUE) or acts.get(A_SKIP) or next(iter(acts.values()))
    try:
        run.step(act)
        return act
    except IllegalActionError:
        return None


# ---------------------------------------------------------------------------
# 1. Ante 7 & Ante 8 Death Autopsy
# ---------------------------------------------------------------------------

def run_ante7_8_autopsy(
    model: MaskablePPO,
    feat: ShopFeaturesV2,
    seeds: Sequence[str],
    label: str = "TEST_SEEDS",
) -> list[dict[str, Any]]:
    player = GreedyScorePlayer(order_jokers=True, use_tarots=True, quick=True)
    runs_data = []

    print(f"Rolling out {len(seeds)} {label} for Ante 7 & 8 autopsy...")
    t0 = time.perf_counter()

    for seed in seeds:
        run = Run.new(seed)
        decisions = 0

        bankroll_at_boss_entry: dict[int, float] = {}
        boss_keys_by_ante: dict[int, str] = {}
        last_shop_bankroll = float(run.dollars)

        while not run.done and decisions < 400 and run.steps < 4000:
            phase = run.phase
            ante = int(run.ante)

            if phase == "shop":
                acts = legal_actions_indexed_v2(run)
                if not acts:
                    break
                obs = feat.encode(run)
                mask = action_mask_v2(run)
                act_idx, _ = model.predict(obs, action_masks=mask, deterministic=True)
                act = acts.get(int(act_idx)) or acts.get(A_CONTINUE) or next(iter(acts.values()))
                try:
                    run.step(act)
                except IllegalActionError:
                    pass
                decisions += 1
                last_shop_bankroll = float(run.dollars)

            elif phase == "blind_select":
                # Check if next blind is boss
                is_boss = bool(getattr(run.game.blind, "boss", False) or getattr(run.game, "round", 1) == 3)
                if is_boss:
                    bankroll_at_boss_entry[ante] = last_shop_bankroll
                    b_key = str(getattr(run.game.blind, "key", "") or "")
                    if b_key:
                        boss_keys_by_ante[ante] = b_key

                acts = legal_actions_indexed_v2(run)
                if not acts:
                    break
                obs = feat.encode(run)
                mask = action_mask_v2(run)
                act_idx, _ = model.predict(obs, action_masks=mask, deterministic=True)
                act = acts.get(int(act_idx)) or acts.get(A_CONTINUE) or next(iter(acts.values()))
                try:
                    run.step(act)
                except IllegalActionError:
                    pass
                decisions += 1

            elif phase == "pack_opening":
                acts = legal_actions_indexed_v2(run)
                if not acts:
                    break
                obs = feat.encode(run)
                mask = action_mask_v2(run)
                act_idx, _ = model.predict(obs, action_masks=mask, deterministic=True)
                act = acts.get(int(act_idx)) or acts.get(A_CONTINUE) or next(iter(acts.values()))
                try:
                    run.step(act)
                except IllegalActionError:
                    pass
                decisions += 1

            elif phase == "selecting_hand":
                is_boss = bool(getattr(run.game.blind, "boss", False))
                if is_boss and ante not in bankroll_at_boss_entry:
                    bankroll_at_boss_entry[ante] = float(run.dollars)
                try:
                    player.act(run)
                except IllegalActionError:
                    pass

            elif phase == "round_eval":
                try:
                    run.step(CashOut())
                except IllegalActionError:
                    pass
            else:
                break

        final_ante = int(run.ante)
        final_round = int(getattr(run, "round", 1))
        won = bool(run.won)
        dead = bool(run.dead)

        # Blind info at death/win
        blind_key = str(getattr(run.game.blind, "key", "") or boss_keys_by_ante.get(final_ante, ""))
        target_chips = float(getattr(run.game.blind, "chips", 0) or 0)
        chips_scored = float(getattr(run.game, "chips", 0) or 0)
        is_boss_round = bool(getattr(run.game.blind, "boss", False) or final_round == 3)

        # Jokers formatting
        jokers_summary = []
        for j in run.game.jokers:
            xm, m, c = joker_stats(j)
            k = str(getattr(j, "key", "") or "")
            stat_str = []
            if xm > 1.001: stat_str.append(f"x{xm:.1f}")
            if m > 0.01: stat_str.append(f"+{m:.0f}m")
            if c > 0.01: stat_str.append(f"+{c:.0f}c")
            s = f"{k}({', '.join(stat_str)})" if stat_str else k
            jokers_summary.append(s)

        # Hand levels
        levels = getattr(run.game, "hand_levels", {}) or {}
        top_hand = "High Card lvl 1"
        max_lvl = 1
        for h_name, h_info in levels.items():
            lvl = int(getattr(h_info, "level", 1) or 1)
            if lvl > max_lvl:
                max_lvl = lvl
                top_hand = f"{h_name} lvl {lvl}"

        runs_data.append({
            "seed": seed,
            "ante": final_ante,
            "round": final_round,
            "won": won,
            "dead": dead,
            "blind_key": blind_key,
            "is_boss": is_boss_round,
            "chips_scored": chips_scored,
            "target_chips": target_chips,
            "pct_target": (chips_scored / target_chips * 100) if target_chips > 0 else 0.0,
            "bankroll_at_boss": bankroll_at_boss_entry.get(final_ante, float(run.dollars)),
            "top_hand": top_hand,
            "jokers": jokers_summary,
            "raw_joker_keys": [str(getattr(j, "key", "") or "") for j in run.game.jokers],
        })

    elapsed = time.perf_counter() - t0
    print(f"  {label} autopsy rollout finished in {elapsed:.1f}s.")
    return runs_data


# ---------------------------------------------------------------------------
# 2. Hand-Player Ceiling Check (100 VAL_SEEDS)
# ---------------------------------------------------------------------------

def run_hand_player_ceiling(
    model: MaskablePPO,
    feat: ShopFeaturesV2,
    seeds: Sequence[str],
) -> dict[str, Any]:
    print("\n" + "="*70)
    print("SECTION 2: HAND-PLAYER CEILING CHECK (100 VAL_SEEDS)")
    print("="*70)

    greedy_player = GreedyScorePlayer(order_jokers=True, use_tarots=True, quick=True)
    search_player = SearchPlayerWithTarots(
        value=None,
        samples=8,
        budget=32,
        order_jokers=True,
        allow_sells=True,
        seed=42,
    )

    def eval_player(player_obj: Any, name: str) -> tuple[list[int], list[bool]]:
        print(f"Rolling out {name} on {len(seeds)} seeds...")
        t0 = time.perf_counter()
        antes = []
        wins = []
        for i, s in enumerate(seeds):
            run = Run.new(s)
            decs = 0
            while not run.done and decs < 400 and run.steps < 4000:
                if run.phase in POLICY_PHASES:
                    step_policy_action(model, feat, run)
                    decs += 1
                elif run.phase == "selecting_hand":
                    try:
                        player_obj.act(run)
                    except IllegalActionError:
                        pass
                elif run.phase == "round_eval":
                    try:
                        run.step(CashOut())
                    except IllegalActionError:
                        pass
                else:
                    break
            antes.append(int(run.ante))
            wins.append(bool(run.won))
        elapsed = time.perf_counter() - t0
        print(f"  {name} completed in {elapsed:.1f}s.")
        return antes, wins

    greedy_antes, greedy_wins = eval_player(greedy_player, "GreedyScorePlayer(use_tarots=True)")
    search_antes, search_wins = eval_player(search_player, "SearchPlayer(samples=8, budget=32)")

    n = len(seeds)
    m_g, se_g = float(np.mean(greedy_antes)), float(np.std(greedy_antes) / np.sqrt(n))
    m_s, se_s = float(np.mean(search_antes)), float(np.std(search_antes) / np.sqrt(n))
    diffs = [s - g for s, g in zip(search_antes, greedy_antes)]
    m_d, se_d = float(np.mean(diffs)), float(np.std(diffs) / np.sqrt(n))

    result = {
        "n_seeds": n,
        "greedy": {
            "mean_ante": m_g,
            "se_ante": se_g,
            "a5": sum(1 for a in greedy_antes if a >= 5),
            "a6": sum(1 for a in greedy_antes if a >= 6),
            "a7": sum(1 for a in greedy_antes if a >= 7),
            "a8": sum(1 for a in greedy_antes if a >= 8),
            "wins": sum(greedy_wins),
        },
        "search": {
            "mean_ante": m_s,
            "se_ante": se_s,
            "a5": sum(1 for a in search_antes if a >= 5),
            "a6": sum(1 for a in search_antes if a >= 6),
            "a7": sum(1 for a in search_antes if a >= 7),
            "a8": sum(1 for a in search_antes if a >= 8),
            "wins": sum(search_wins),
        },
        "paired_delta": {
            "mean_delta_ante": m_d,
            "se_delta_ante": se_d,
            "delta_wins": sum(search_wins) - sum(greedy_wins),
        },
    }

    print("\n--- Hand-Player Ceiling Results ---")
    print(f"GreedyScorePlayer: Mean Ante = {m_g:.2f} ± {se_g:.2f} | A5={result['greedy']['a5']} A6={result['greedy']['a6']} A7={result['greedy']['a7']} A8={result['greedy']['a8']} | Wins={result['greedy']['wins']}/{n}")
    print(f"SearchPlayer:      Mean Ante = {m_s:.2f} ± {se_s:.2f} | A5={result['search']['a5']} A6={result['search']['a6']} A7={result['search']['a7']} A8={result['search']['a8']} | Wins={result['search']['wins']}/{n}")
    print(f"Paired Delta:      Mean Delta = {m_d:+.2f} ± {se_d:.2f} | Delta Wins = {result['paired_delta']['delta_wins']:+d}")
    return result


# ---------------------------------------------------------------------------
# 3. Shop Economy & Scaling Diagnostics by Ante (100 VAL_SEEDS)
# ---------------------------------------------------------------------------

def run_shop_economy_diagnostics(
    model: MaskablePPO,
    feat: ShopFeaturesV2,
    seeds: Sequence[str],
) -> dict[str, Any]:
    print("\n" + "="*70)
    print("SECTION 3: SHOP ECONOMY & SCALING DIAGNOSTICS BY ANTE (100 VAL_SEEDS)")
    print("="*70)

    player = GreedyScorePlayer(order_jokers=True, use_tarots=True, quick=True)
    ante_shops = defaultdict(list)

    for seed in seeds:
        run = Run.new(seed)
        decisions = 0
        in_shop_flag = False
        cur_shop_rerolls = 0
        cur_shop_replaces = 0

        while not run.done and decisions < 400 and run.steps < 4000:
            phase = run.phase
            ante = int(run.ante)

            if phase == "shop":
                if not in_shop_flag:
                    in_shop_flag = True
                    cur_shop_rerolls = 0
                    cur_shop_replaces = 0

                acts = legal_actions_indexed_v2(run)
                if not acts:
                    break
                obs = feat.encode(run)
                mask = action_mask_v2(run)
                act_idx, _ = model.predict(obs, action_masks=mask, deterministic=True)
                act = acts.get(int(act_idx)) or acts.get(A_CONTINUE) or next(iter(acts.values()))

                if isinstance(act, Reroll) or int(act_idx) == A_REROLL:
                    cur_shop_rerolls += 1
                elif int(act_idx) >= 53 or isinstance(act, (ReplaceJokerShop, ReplaceJokerPack)):
                    cur_shop_replaces += 1

                try:
                    run.step(act)
                except IllegalActionError:
                    pass
                decisions += 1

            elif phase == "blind_select":
                if in_shop_flag:
                    in_shop_flag = False
                    bankroll = float(run.dollars)
                    j_count = len(run.game.jokers)
                    n_xm = sum(1 for j in run.game.jokers if joker_stats(j)[0] > 1.001 or str(j.key) in XMULT_JOKER_KEYS)
                    n_sc = sum(1 for j in run.game.jokers if str(j.key) in SCALING_JOKER_KEYS)
                    levels = getattr(run.game, "hand_levels", {}) or {}
                    max_lvl = max([int(getattr(hl, "level", 1) or 1) for hl in levels.values()]) if levels else 1

                    ante_shops[ante].append({
                        "bankroll": bankroll,
                        "ge_25": bankroll >= 25.0,
                        "rerolls": cur_shop_rerolls,
                        "replaces": cur_shop_replaces,
                        "jokers": j_count,
                        "xmult": n_xm,
                        "scaling": n_sc,
                        "max_hand_lvl": max_lvl,
                    })

                acts = legal_actions_indexed_v2(run)
                if not acts:
                    break
                obs = feat.encode(run)
                mask = action_mask_v2(run)
                act_idx, _ = model.predict(obs, action_masks=mask, deterministic=True)
                act = acts.get(int(act_idx)) or acts.get(A_CONTINUE) or next(iter(acts.values()))
                try:
                    run.step(act)
                except IllegalActionError:
                    pass
                decisions += 1

            elif phase == "pack_opening":
                acts = legal_actions_indexed_v2(run)
                if not acts:
                    break
                obs = feat.encode(run)
                mask = action_mask_v2(run)
                act_idx, _ = model.predict(obs, action_masks=mask, deterministic=True)
                act = acts.get(int(act_idx)) or acts.get(A_CONTINUE) or next(iter(acts.values()))
                if int(act_idx) >= 53 or isinstance(act, (ReplaceJokerShop, ReplaceJokerPack)):
                    cur_shop_replaces += 1
                try:
                    run.step(act)
                except IllegalActionError:
                    pass
                decisions += 1

            elif phase == "selecting_hand":
                if in_shop_flag:
                    in_shop_flag = False
                    bankroll = float(run.dollars)
                    j_count = len(run.game.jokers)
                    n_xm = sum(1 for j in run.game.jokers if joker_stats(j)[0] > 1.001 or str(j.key) in XMULT_JOKER_KEYS)
                    n_sc = sum(1 for j in run.game.jokers if str(j.key) in SCALING_JOKER_KEYS)
                    levels = getattr(run.game, "hand_levels", {}) or {}
                    max_lvl = max([int(getattr(hl, "level", 1) or 1) for hl in levels.values()]) if levels else 1

                    ante_shops[ante].append({
                        "bankroll": bankroll,
                        "ge_25": bankroll >= 25.0,
                        "rerolls": cur_shop_rerolls,
                        "replaces": cur_shop_replaces,
                        "jokers": j_count,
                        "xmult": n_xm,
                        "scaling": n_sc,
                        "max_hand_lvl": max_lvl,
                    })
                try:
                    player.act(run)
                except IllegalActionError:
                    pass

            elif phase == "round_eval":
                try:
                    run.step(CashOut())
                except IllegalActionError:
                    pass
            else:
                break

    ante_table = {}
    for a in range(1, 9):
        shops = ante_shops.get(a, [])
        if shops:
            ante_table[a] = {
                "n_shops": len(shops),
                "mean_bankroll": float(np.mean([s["bankroll"] for s in shops])),
                "pct_ge_25": float(np.mean([1.0 if s["ge_25"] else 0.0 for s in shops]) * 100),
                "rerolls_per_shop": float(np.mean([s["rerolls"] for s in shops])),
                "replaces_per_shop": float(np.mean([s["replaces"] for s in shops])),
                "mean_xmult": float(np.mean([s["xmult"] for s in shops])),
                "mean_scaling": float(np.mean([s["scaling"] for s in shops])),
                "mean_max_hand_lvl": float(np.mean([s["max_hand_lvl"] for s in shops])),
            }
        else:
            ante_table[a] = None

    return ante_table


# ---------------------------------------------------------------------------
# Main Diagnostic Runner
# ---------------------------------------------------------------------------

def main() -> None:
    model_path = Path("rl_simple/runs/shop_v2_2m/last.zip")
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        sys.exit(1)

    print(f"Loading policy from {model_path}...")
    custom_objects = {
        "features_extractor_class": ShopObsExtractorV2,
        "features_extractor_kwargs": dict(features_dim=256),
    }
    feat = ShopFeaturesV2()
    model = MaskablePPO.load(model_path, custom_objects=custom_objects)

    # 4. Check Dataset & Gate Seed Counts
    print("\n" + "="*70)
    print("SECTION 4: SEED SET SIZES (rl_upgrade/rl_upgrade/evaluate.py)")
    print("="*70)
    print(f"TRAIN_SEEDS count: {len(TRAIN_SEEDS)}")
    print(f"VAL_SEEDS count:   {len(VAL_SEEDS)}")
    print(f"TEST_SEEDS count:  {len(TEST_SEEDS)}")

    # 1. Ante 7 & Ante 8 Death Autopsy on TEST_SEEDS (300) and VAL_SEEDS (100)
    print("\n" + "="*70)
    print("SECTION 1: ANTE 7 & ANTE 8 DEATH AUTOPSY")
    print("="*70)
    test_autopsy = run_ante7_8_autopsy(model, feat, TEST_SEEDS, "TEST_SEEDS (300)")
    val_autopsy = run_ante7_8_autopsy(model, feat, VAL_SEEDS, "VAL_SEEDS (100)")

    test_a8 = [r for r in test_autopsy if r["ante"] >= 8]
    test_a7 = [r for r in test_autopsy if r["ante"] == 7]
    val_a8 = [r for r in val_autopsy if r["ante"] >= 8]
    val_a7 = [r for r in val_autopsy if r["ante"] == 7]

    print(f"\nTEST_SEEDS Ante 8 appearances: {len(test_a8)} (Wins: {sum(1 for r in test_a8 if r['won'])}, Losses: {sum(1 for r in test_a8 if not r['won'])})")
    print(f"TEST_SEEDS Ante 7 deaths: {len(test_a7)}")
    print(f"VAL_SEEDS Ante 8 appearances: {len(val_a8)}")
    print(f"VAL_SEEDS Ante 7 deaths: {len(val_a7)}")

    # Detailed report on TEST Ante 8 runs
    print("\n" + "-"*70)
    print("TEST_SEEDS ANTE 8 RUNS (4 WINS, 4 LOSSES):")
    print("-"*70)
    for idx, r in enumerate(test_a8, 1):
        outcome = "WON (Ante 8 Cleared)" if r["won"] else f"DIED (Round {r['round']})"
        b_key = r["blind_key"]
        b_desc = GIMMICK_BOSSES.get(b_key, b_key)
        print(f"[{idx}] Seed: {r['seed']} | Outcome: {outcome}")
        print(f"    Boss: {b_key} ({b_desc})")
        print(f"    Chips: {r['chips_scored']:,.0f} / {r['target_chips']:,.0f} ({r['pct_target']:.1f}%)")
        print(f"    Exit/Boss $: ${r['bankroll_at_boss']:.0f} | Top Hand: {r['top_hand']}")
        print(f"    Jokers ({len(r['jokers'])}): {', '.join(r['jokers'])}")
        if not r["won"]:
            if b_key == "bl_final_leaf":
                print("    >>> FATAL GIMMICK: Verdant Leaf (all cards debuffed, GreedyScorePlayer never sells jokers!)")
            elif b_key in GIMMICK_BOSSES:
                print(f"    >>> GIMMICK BOSS INVOLVED: {b_desc}")
        print()

    # Sample of TEST Ante 7 deaths
    print("-"*70)
    print(f"SAMPLE OF TEST_SEEDS ANTE 7 DEATHS (Sample of {min(8, len(test_a7))} of {len(test_a7)}):")
    print("-"*70)
    for idx, r in enumerate(test_a7[:8], 1):
        b_key = r["blind_key"]
        b_desc = GIMMICK_BOSSES.get(b_key, b_key)
        print(f"[{idx}] Seed: {r['seed']} | Ante: 7 Round: {r['round']} | Boss: {b_key} ({b_desc})")
        print(f"    Chips: {r['chips_scored']:,.0f} / {r['target_chips']:,.0f} ({r['pct_target']:.1f}%) | $: ${r['bankroll_at_boss']:.0f} | Top Hand: {r['top_hand']}")
        print(f"    Jokers: {', '.join(r['jokers'])}")
        if b_key in GIMMICK_BOSSES:
            print(f"    >>> GIMMICK BOSS INVOLVED: {b_desc}")
        print()

    # 2. Hand-Player Ceiling Check
    ceiling_res = run_hand_player_ceiling(model, feat, VAL_SEEDS)

    # 3. Shop Economy Diagnostics by Ante
    econ_table_2m = run_shop_economy_diagnostics(model, feat, VAL_SEEDS)

    # Print Compact Economy Table
    print("\n" + "="*70)
    print("COMPACT ANTE 1-8 ECONOMY & SCALING TABLE (100 VAL_SEEDS on shop_v2_2m/last.zip)")
    print("="*70)
    header = f"{'Ante':4s} | {'Shops':5s} | {'Mean Exit $':11s} | {'% >= $25':8s} | {'Rerolls/Shop':12s} | {'Replace/Shop':12s} | {'Mean xMult':10s} | {'Mean Scaling':12s} | {'Top Hand Lvl':12s}"
    print(header)
    print("-" * len(header))
    for a in range(1, 9):
        row = econ_table_2m.get(a)
        if row:
            print(f"A{a:<3d} | {row['n_shops']:<5d} | ${row['mean_bankroll']:<10.2f} | {row['pct_ge_25']:<7.1f}% | {row['rerolls_per_shop']:<12.2f} | {row['replaces_per_shop']:<12.2f} | {row['mean_xmult']:<10.2f} | {row['mean_scaling']:<12.2f} | {row['mean_max_hand_lvl']:<12.1f}")
        else:
            print(f"A{a:<3d} | {'--':<5s} | {'--':<11s} | {'--':<8s} | {'--':<12s} | {'--':<12s} | {'--':<10s} | {'--':<12s} | {'--':<12s}")

    # Save complete autopsy results
    out_file = Path("rl_simple/runs/shop_v2_2m/autopsy_2m.json")
    full_report = {
        "seed_counts": {
            "train": len(TRAIN_SEEDS),
            "val": len(VAL_SEEDS),
            "test": len(TEST_SEEDS),
        },
        "test_a8_runs": test_a8,
        "test_a7_runs": test_a7,
        "val_a8_runs": val_a8,
        "val_a7_runs": val_a7,
        "ceiling_res": ceiling_res,
        "econ_table_2m": econ_table_2m,
    }
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)
    print(f"\nSaved complete autopsy report to {out_file}")


if __name__ == "__main__":
    main()
