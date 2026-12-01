import sys
sys.path.insert(0, ".")
sys.path.insert(0, "rl_upgrade")

from rl_upgrade.evaluate import TEST_SEEDS
from rl_upgrade.player import GreedyScorePlayer
from rl_upgrade.sim import Run
from rl_simple.shop_gym_v2 import ShopFeaturesV2, legal_actions_indexed_v2, action_mask_v2, A_CONTINUE, POLICY_PHASES
from sb3_contrib import MaskablePPO
from jackdaw.engine.actions import CashOut

model = MaskablePPO.load("rl_simple/runs/shop_v2_5m/last.zip")
features = ShopFeaturesV2()
player = GreedyScorePlayer(order_jokers=True, use_tarots=True, quick=True, tactical_mode=True)

antes = []
wins = []
a8_details = []

for s in TEST_SEEDS:
    r = Run.new(s)
    decs = 0
    boss_info = {}
    while not r.done and decs < 400 and r.steps < 4000:
        if r.phase in POLICY_PHASES:
            acts = legal_actions_indexed_v2(r)
            if not acts:
                break
            obs = features.encode(r)
            mask = action_mask_v2(r)
            act_idx, _ = model.predict(obs, action_masks=mask, deterministic=True)
            act = acts.get(int(act_idx)) or acts.get(A_CONTINUE) or next(iter(acts.values()))
            try:
                r.step(act)
            except:
                pass
            decs += 1
        elif r.phase == "selecting_hand":
            if r.ante == 8:
                boss_info["blind_key"] = getattr(r.game.blind, "key", "")
                boss_info["is_boss"] = getattr(r.game.blind, "boss", False)
                boss_info["target"] = float(getattr(r.game.blind, "chips", 0))
                boss_info["round"] = int(getattr(r.game, "round", 0))
                boss_info["dollars"] = float(getattr(r.game, "dollars", 0))
            try:
                player.act(r)
            except:
                pass
        elif r.phase == "round_eval":
            try:
                r.step(CashOut())
            except:
                pass
        else:
            break
    antes.append(int(r.ante))
    wins.append(bool(r.won))
    if r.ante >= 8:
        top_h = max(r.game.hand_levels.items(), key=lambda kv: kv[1].level)
        jkeys = [j.key for j in r.game.jokers]
        a8_details.append({
            "seed": s,
            "won": bool(r.won),
            "ante": int(r.ante),
            "chips": float(r.game.chips),
            "info": boss_info,
            "top_hand": f"{top_h[0]} lvl {top_h[1].level}",
            "jokers": jkeys
        })

print(f"Total seeds: {len(TEST_SEEDS)}, mean_ante: {sum(antes)/len(antes):.3f}, a8 count: {sum(1 for a in antes if a >= 8)}, wins: {sum(wins)}")
print(f"Number of a8_details: {len(a8_details)}")
print("\n=== All 17 Ante-8 Runs (7 Wins, 10 Losses) ===")
for d in a8_details:
    status = "WIN " if d["won"] else "LOSS"
    pct = (d['chips'] / max(1.0, d['info'].get('target', 1))) * 100
    print(f"[{status}] {d['seed']} | blind={d['info'].get('blind_key')} (boss={d['info'].get('is_boss')}) | chips={d['chips']:,.0f}/{d['info'].get('target',0):,.0f} ({pct:.1f}%) | ${d['info'].get('dollars',0):.1f} | {d['top_hand']} | jokers: {d['jokers']}")
