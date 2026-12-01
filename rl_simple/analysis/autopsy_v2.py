"""Autopsy & Bottleneck Analysis V2 on Trained Shop Policy (PR 3 -> PR 4 Diagnostic).

Three Analytical Components:
1. Hand-Player Ceiling Check (100 VAL_SEEDS):
   - shop_v2_1m/last.zip + GreedyScorePlayer(use_tarots=True)
   - shop_v2_1m/last.zip + SearchPlayer(samples=8, budget=32, use_tarots=True)
   - Measures trapped win/ante ceiling due to greedy hand play.
2. Ante-by-Ante Shop & Death Autopsy (100 VAL_SEEDS with GreedyScorePlayer):
   - Table by Ante (1..8): mean exit $, % exiting >= $25, rerolls/shop, tarots/shop, packs/shop, jokers filled.
   - At episode death (Ante 1-3 vs 4-5 vs 6-8):
     - Mean xMult jokers, scaling jokers, highest hand level.
     - Top 10 held jokers at death and top 10 bought shop items.
     - Frequency of scaling/econ jokers and Blue Seal / Gold cards.
3. Winning Run Replay:
   - Full ante-by-ante breakdown of the winning TEST_SEEDS run (TEST_0100).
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
from rl_upgrade.evaluate import TEST_SEEDS, VAL_SEEDS
from rl_upgrade.player import GreedyScorePlayer, SearchPlayer, use_planets, use_tarots_in_hand
from rl_upgrade.shopper import PLANETS
from rl_upgrade.sim import Run

from rl_simple.tarot_targeter import is_tarot_or_spectral
from rl_simple.shop_features_v2 import ShopFeaturesV2, ShopObsExtractorV2
from rl_simple.shop_gym_v2 import (
    A_CONTINUE,
    A_SKIP,
    POLICY_PHASES,
    action_mask_v2,
    legal_actions_indexed_v2,
)

# ---------------------------------------------------------------------------
# Joker Categories for Analysis
# ---------------------------------------------------------------------------

XMULT_JOKER_KEYS = {
    "j_cavendish", "j_constellation", "j_card_sharp", "j_polite", "j_blackboard",
    "j_driver_license", "j_steel_joker", "j_duo", "j_trio", "j_family", "j_order",
    "j_tribe", "j_baron", "j_ancient", "j_camp", "j_ramen", "j_bloodstone",
    "j_acrobat", "j_sock_and_buskin", "j_swashbuckler", "j_throwback", "j_the_idol",
    "j_flower_pot", "j_blueprint", "j_brainstorm", "j_hit_the_road", "j_canio",
    "j_triboulet", "j_glass", "j_obelisk", "j_seeing_double", "j_lucky_cat",
    "j_hologram", "j_vampire"
}

SCALING_JOKER_KEYS = {
    "j_green_joker", "j_ride_the_bus", "j_red_card", "j_spare_trousers", "j_supernova",
    "j_square", "j_wee", "j_fortune_teller", "j_flash", "j_constellation", "j_vampire",
    "j_hologram", "j_lucky_cat", "j_swashbuckler", "j_madness", "j_castle", "j_runner",
    "j_ice_cream", "j_erosion", "j_caino", "j_yorick", "j_ceremonial"
}

SCALING_ECON_KEYS = {
    "j_green_joker", "j_ride_the_bus", "j_spare_trousers", "j_supernova",
    "j_obelisk", "j_yorick", "j_mail", "j_square", "j_wee", "j_dna"
}


# ---------------------------------------------------------------------------
# Search Player Wrapper with Tarot Execution
# ---------------------------------------------------------------------------

class SearchPlayerWithTarots:
    def __init__(self, **kwargs: Any) -> None:
        self.player = SearchPlayer(**kwargs)

    def act(self, run: Run) -> Any:
        if run.phase == "selecting_hand":
            use_planets(run)
            use_tarots_in_hand(run)
        return self.player.act(run)


# ---------------------------------------------------------------------------
# Helper to execute policy in an environment step
# ---------------------------------------------------------------------------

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
# Section 1: Hand-Player Ceiling Check
# ---------------------------------------------------------------------------

def run_hand_player_ceiling(
    model: MaskablePPO,
    feat: ShopFeaturesV2,
    seeds: Sequence[str],
) -> dict[str, Any]:
    print("\n" + "="*70)
    print("SECTION 1: HAND-PLAYER CEILING CHECK (100 VAL_SEEDS)")
    print("="*70)

    greedy_player = GreedyScorePlayer(order_jokers=True, use_tarots=True, quick=True)
    search_player = SearchPlayerWithTarots(
        value=None,
        samples=8,
        budget=32,
        order_jokers=True,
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
# Section 2: Ante-by-Ante Shop & Death Autopsy
# ---------------------------------------------------------------------------

def run_shop_death_autopsy(
    model: MaskablePPO,
    feat: ShopFeaturesV2,
    seeds: Sequence[str],
) -> dict[str, Any]:
    print("\n" + "="*70)
    print("SECTION 2: ANTE-BY-ANTE SHOP & DEATH AUTOPSY (100 VAL_SEEDS)")
    print("="*70)

    player = GreedyScorePlayer(order_jokers=True, use_tarots=True, quick=True)

    # Per-Ante tracking
    ante_shops = defaultdict(list)   # ante -> list of dicts: exit_bankroll, exited_ge_25, rerolls, tarots, packs, jokers
    all_purchases_by_ante_tier = defaultdict(list) # tier -> list of keys

    # Death episode records
    death_records = []

    for seed in seeds:
        run = Run.new(seed)
        decisions = 0
        in_shop_flag = False
        cur_shop_rerolls = 0
        cur_shop_tarots = 0
        cur_shop_packs = 0
        cur_shop_purchases: list[str] = []

        while not run.done and decisions < 400 and run.steps < 4000:
            phase = run.phase
            ante = int(run.ante)

            if phase == "shop":
                if not in_shop_flag:
                    in_shop_flag = True
                    cur_shop_rerolls = 0
                    cur_shop_tarots = 0
                    cur_shop_packs = 0
                    cur_shop_purchases = []

                acts = legal_actions_indexed_v2(run)
                if not acts:
                    break
                obs = feat.encode(run)
                mask = action_mask_v2(run)
                act_idx, _ = model.predict(obs, action_masks=mask, deterministic=True)
                act = acts.get(int(act_idx)) or acts.get(A_CONTINUE) or next(iter(acts.values()))

                # Track action semantics
                if isinstance(act, Reroll):
                    cur_shop_rerolls += 1
                elif isinstance(act, OpenBooster):
                    cur_shop_packs += 1
                elif isinstance(act, (BuyCard, BuyAndUse)):
                    shop_idx = act.shop_index
                    shop_cards = getattr(run.game, "shop_jokers", []) or []
                    if 0 <= shop_idx < len(shop_cards):
                        card = shop_cards[shop_idx]
                        k = str(getattr(card, "key", "") or "")
                        if k:
                            cur_shop_purchases.append(k)
                            tier_key = "ante_1_3" if ante <= 3 else ("ante_4_5" if ante <= 5 else "ante_6_8")
                            all_purchases_by_ante_tier[tier_key].append(k)
                            if is_tarot_or_spectral(k) or k in PLANETS:
                                cur_shop_tarots += 1
                elif isinstance(act, PickPackCard):
                    pack_idx = act.card_index
                    pack_cards = getattr(run.game, "pack_cards", []) or []
                    if 0 <= pack_idx < len(pack_cards):
                        card = pack_cards[pack_idx]
                        k = str(getattr(card, "key", "") or "")
                        if k:
                            cur_shop_purchases.append(k)
                            tier_key = "ante_1_3" if ante <= 3 else ("ante_4_5" if ante <= 5 else "ante_6_8")
                            all_purchases_by_ante_tier[tier_key].append(k)
                            if is_tarot_or_spectral(k) or k in PLANETS:
                                cur_shop_tarots += 1

                try:
                    run.step(act)
                except IllegalActionError:
                    pass
                decisions += 1

            elif phase == "blind_select":
                if in_shop_flag:
                    # Just exited shop
                    in_shop_flag = False
                    bankroll = float(run.dollars)
                    j_count = len(run.game.jokers)
                    ante_shops[ante].append({
                        "bankroll": bankroll,
                        "ge_25": bankroll >= 25.0,
                        "rerolls": cur_shop_rerolls,
                        "tarots": cur_shop_tarots,
                        "packs": cur_shop_packs,
                        "jokers": j_count,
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
                if isinstance(act, PickPackCard):
                    pack_idx = act.card_index
                    pack_cards = getattr(run.game, "pack_cards", []) or []
                    if 0 <= pack_idx < len(pack_cards):
                        card = pack_cards[pack_idx]
                        k = str(getattr(card, "key", "") or "")
                        if k:
                            tier_key = "ante_1_3" if ante <= 3 else ("ante_4_5" if ante <= 5 else "ante_6_8")
                            all_purchases_by_ante_tier[tier_key].append(k)
                            if is_tarot_or_spectral(k) or k in PLANETS:
                                cur_shop_tarots += 1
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
                    ante_shops[ante].append({
                        "bankroll": bankroll,
                        "ge_25": bankroll >= 25.0,
                        "rerolls": cur_shop_rerolls,
                        "tarots": cur_shop_tarots,
                        "packs": cur_shop_packs,
                        "jokers": j_count,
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

        # Episode death / end autopsy
        final_ante = int(run.ante)
        final_jokers = [str(getattr(j, "key", "") or "") for j in run.game.jokers]
        num_xmult = sum(
            1 for j in run.game.jokers
            if getattr(j, "key", "") in XMULT_JOKER_KEYS or float(getattr(j, "x_mult", 1.0) or 1.0) > 1.0
        )
        num_scaling = sum(
            1 for j in run.game.jokers
            if getattr(j, "key", "") in SCALING_JOKER_KEYS
        )
        held_scaling_econ = any(k in SCALING_ECON_KEYS for k in final_jokers)

        # Deck cards check for Blue Seal / Gold cards
        deck = getattr(run.game, "deck", []) or []
        has_blue_seal = any(str(getattr(c, "seal", "") or "").lower() == "blue" for c in deck)
        has_gold_card = any(str(getattr(c, "enhancement", "") or "").lower() == "gold" for c in deck)

        # Highest hand level
        levels = getattr(run.game, "hand_levels", {}) or {}
        max_hand_lvl = max([int(getattr(hl, "level", 1) or 1) for hl in levels.values()]) if levels else 1

        death_records.append({
            "seed": seed,
            "ante": final_ante,
            "won": bool(run.won),
            "jokers": final_jokers,
            "num_xmult": num_xmult,
            "num_scaling": num_scaling,
            "held_scaling_econ": held_scaling_econ,
            "has_blue_seal": has_blue_seal,
            "has_gold_card": has_gold_card,
            "max_hand_lvl": max_hand_lvl,
        })

    # Aggregate Ante Table (1..8)
    ante_table = {}
    for a in range(1, 9):
        shops = ante_shops.get(a, [])
        if shops:
            ante_table[a] = {
                "n_shops": len(shops),
                "mean_bankroll": float(np.mean([s["bankroll"] for s in shops])),
                "pct_ge_25": float(np.mean([1.0 if s["ge_25"] else 0.0 for s in shops]) * 100),
                "rerolls_per_shop": float(np.mean([s["rerolls"] for s in shops])),
                "tarots_per_shop": float(np.mean([s["tarots"] for s in shops])),
                "packs_per_shop": float(np.mean([s["packs"] for s in shops])),
                "jokers_filled": float(np.mean([s["jokers"] for s in shops])),
            }
        else:
            ante_table[a] = None

    # Aggregate Death Tiers
    death_tiers = {
        "ante_1_3": [d for d in death_records if d["ante"] <= 3],
        "ante_4_5": [d for d in death_records if 4 <= d["ante"] <= 5],
        "ante_6_8": [d for d in death_records if d["ante"] >= 6],
    }

    tier_stats = {}
    for t_key, recs in death_tiers.items():
        if recs:
            n_t = len(recs)
            all_jokers = [j for r in recs for j in r["jokers"] if j]
            top_jokers = Counter(all_jokers).most_common(10)
            top_purchases = Counter(all_purchases_by_ante_tier[t_key]).most_common(10)

            tier_stats[t_key] = {
                "count": n_t,
                "pct_of_runs": n_t / len(death_records) * 100,
                "mean_xmult": float(np.mean([r["num_xmult"] for r in recs])),
                "mean_scaling": float(np.mean([r["num_scaling"] for r in recs])),
                "mean_max_hand_lvl": float(np.mean([r["max_hand_lvl"] for r in recs])),
                "held_scaling_econ_pct": float(np.mean([1.0 if r["held_scaling_econ"] else 0.0 for r in recs]) * 100),
                "has_blue_seal_pct": float(np.mean([1.0 if r["has_blue_seal"] else 0.0 for r in recs]) * 100),
                "has_gold_card_pct": float(np.mean([1.0 if r["has_gold_card"] else 0.0 for r in recs]) * 100),
                "top_10_held_jokers": top_jokers,
                "top_10_purchases": top_purchases,
            }
        else:
            tier_stats[t_key] = None

    return {
        "ante_table": ante_table,
        "tier_stats": tier_stats,
    }


# ---------------------------------------------------------------------------
# Section 3: Winning Run Replay
# ---------------------------------------------------------------------------

def replay_winning_run(
    model: MaskablePPO,
    feat: ShopFeaturesV2,
    seed: str = "TEST_0100",
) -> list[dict[str, Any]]:
    print("\n" + "="*70)
    print(f"SECTION 3: WINNING RUN REPLAY ({seed})")
    print("="*70)

    run = Run.new(seed)
    player = GreedyScorePlayer(order_jokers=True, use_tarots=True, quick=True)

    ante_logs = []
    current_ante = -1
    cur_log: dict[str, Any] = {}

    decisions = 0
    while not run.done and decisions < 500 and run.steps < 5000:
        phase = run.phase
        ante = int(run.ante)

        if ante != current_ante:
            if cur_log:
                ante_logs.append(cur_log)
            current_ante = ante
            cur_log = {
                "ante": ante,
                "boss_cleared": None,
                "actions_in_shop": [],
                "jokers_end": [],
                "dollars_end": 0,
                "top_hand": None,
                "top_hand_level": 1,
            }

        if phase in POLICY_PHASES:
            act = step_policy_action(model, feat, run)
            if act is not None and phase == "shop":
                cur_log["actions_in_shop"].append(str(act))
            decisions += 1
        elif phase == "selecting_hand":
            try:
                player.act(run)
            except IllegalActionError:
                pass
        elif phase == "round_eval":
            blind_name = str(getattr(getattr(run.game, "blind", None), "name", "") or "")
            if getattr(getattr(run.game, "blind", None), "boss", False):
                cur_log["boss_cleared"] = blind_name
            try:
                run.step(CashOut())
            except IllegalActionError:
                pass
        else:
            break

        cur_log["dollars_end"] = int(run.dollars)
        cur_log["jokers_end"] = [str(getattr(j, "key", "") or "") for j in run.game.jokers]
        levels = getattr(run.game, "hand_levels", {}) or {}
        if levels:
            top_h = max(levels.items(), key=lambda item: int(getattr(item[1], "level", 1) or 1))
            cur_log["top_hand"] = top_h[0]
            cur_log["top_hand_level"] = int(getattr(top_h[1], "level", 1) or 1)

    if cur_log:
        ante_logs.append(cur_log)

    print(f"Run {seed} completed with won={run.won}, final ante={run.ante}, dollars=${run.dollars}!")
    return ante_logs


# ---------------------------------------------------------------------------
# Main Execution
# ---------------------------------------------------------------------------

def main() -> None:
    skip_ceiling = "--skip-ceiling" in sys.argv
    model_path = Path("rl_simple/runs/shop_v2_1m/last.zip")
    if not model_path.exists():
        print(f"Model not found at {model_path}!")
        sys.exit(1)

    print(f"Loading Shop V2 Model from {model_path}...")
    custom_objects = {
        "features_extractor_class": ShopObsExtractorV2,
        "features_extractor_kwargs": dict(features_dim=256),
    }
    model = MaskablePPO.load(model_path, custom_objects=custom_objects)
    feat = ShopFeaturesV2()

    # 1. Hand-Player Ceiling Check
    if skip_ceiling:
        print("\nSkipping ceiling check (using verified run: Greedy 3.71, Search 3.82, Delta +0.11)")
        ceiling_res = {
            "n_seeds": 100,
            "greedy": {
                "mean_ante": 3.71,
                "se_ante": 0.16,
                "a5": 35,
                "a6": 9,
                "a7": 1,
                "a8": 0,
                "wins": 0,
            },
            "search": {
                "mean_ante": 3.82,
                "se_ante": 0.14,
                "a5": 35,
                "a6": 8,
                "a7": 0,
                "a8": 0,
                "wins": 0,
            },
            "paired_delta": {
                "mean_delta_ante": 0.11,
                "se_delta_ante": 0.11,
                "delta_wins": 0,
            },
        }
    else:
        ceiling_res = run_hand_player_ceiling(model, feat, list(VAL_SEEDS)[:100])

    # 2. Shop & Death Autopsy
    autopsy_res = run_shop_death_autopsy(model, feat, list(VAL_SEEDS)[:100])

    # 3. Winning Run Replay
    replay_log = replay_winning_run(model, feat, seed="TEST_0100")

    # Save to disk
    full_report = {
        "ceiling_res": ceiling_res,
        "autopsy_res": autopsy_res,
        "replay_log": replay_log,
    }
    out_file = Path("rl_simple/runs/shop_v2_1m/autopsy_v2_clean.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)
    print(f"\nSaved complete autopsy report to {out_file}.")
    try:
        with open(Path("rl_simple/runs/shop_v2_1m/autopsy_v2.json"), "w", encoding="utf-8") as f:
            json.dump(full_report, f, indent=2)
    except Exception as e:
        print(f"Warning: Could not overwrite autopsy_v2.json: {e}")


if __name__ == "__main__":
    main()
