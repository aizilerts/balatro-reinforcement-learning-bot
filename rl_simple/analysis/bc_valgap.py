import rl_simple  # noqa: F401
import numpy as np, torch
from jackdaw.core.game import IllegalActionError
from jackdaw.engine.actions import CashOut, NextRound, SelectBlind, SkipPack
from rl_upgrade.evaluate import SEED_SETS
from rl_upgrade.player import GreedyScorePlayer
from rl_upgrade.shopper import HeuristicShopper, ShopFeatures, legal_actions_indexed, ACTION_DIM
from rl_upgrade.sim import Run
from rl_simple.shop_bc import _LegalCachedRun, _index_of
from rl_simple.shop_gym import POLICY_PHASES
from rl_simple.train_shop_sb3 import load_shop_model, mean_confidence

feats, player = ShopFeatures(), GreedyScorePlayer()
rows = []
for seed in SEED_SETS["val"]:
    run, shopper, guard = Run.new(seed), HeuristicShopper(), 0
    while not run.done and run.steps < 4000 and guard < 4000:
        guard += 1
        ph, before = run.phase, run.steps
        if ph in POLICY_PHASES:
            rec = _LegalCachedRun(run); acts = legal_actions_indexed(rec)
            if acts:
                obs = feats.encode(rec, acts)
                mask = np.zeros(ACTION_DIM, dtype=bool); mask[list(acts)] = True
                try:
                    if ph == "blind_select": shopper.select_blind(rec)
                    elif ph == "shop": shopper.shop_action(rec)
                    else: shopper.pack_action(rec)
                except IllegalActionError: pass
                idx = _index_of(acts, rec.action)
                if idx is not None:
                    rows.append((obs, mask, idx, ph))
        elif ph == "selecting_hand":
            try: player.act(run)
            except IllegalActionError: pass
        elif ph == "round_eval":
            try: run.step(CashOut())
            except IllegalActionError: pass
        else:
            try: run.step({"shop": NextRound, "blind_select": SelectBlind, "pack_opening": SkipPack}.get(ph, CashOut)())
            except IllegalActionError: break
        if run.steps == before:
            try: run.step({"shop": NextRound, "blind_select": SelectBlind, "round_eval": CashOut, "pack_opening": SkipPack}.get(ph, CashOut)())
            except IllegalActionError: break

O = np.stack([r[0] for r in rows]).astype(np.float32)
M = np.stack([r[1] for r in rows]); G = np.array([r[2] for r in rows])
P = np.array([r[3] for r in rows])
print("VAL states: %d (shop %d, blind %d, pack %d)" % (len(G), (P=="shop").sum(), (P=="blind_select").sum(), (P=="pack_opening").sum()), flush=True)
for tag, path in (("BC 60 games", "rl_simple/runs/shop_sb3_handoff_kl/bc.zip"),
                  ("BC 200 games", "rl_simple/runs/shop_sb3_bc200_200k/bc.zip")):
    m = load_shop_model(path)
    with torch.no_grad():
        pred = np.concatenate([m.policy.get_distribution(torch.as_tensor(O[i:i+2048]), action_masks=M[i:i+2048]).distribution.probs.argmax(-1).numpy() for i in range(0, len(O), 2048)])
    per = {p: 100*np.mean(pred[P==p] == G[P==p]) for p in ("shop","blind_select","pack_opening")}
    print("%-13s match %.1f%%  (shop %.1f%%, blind %.1f%%, pack %.1f%%)  conf %.3f" % (
        tag, 100*np.mean(pred==G), per["shop"], per["blind_select"], per["pack_opening"],
        mean_confidence(m.policy, O, M)), flush=True)
