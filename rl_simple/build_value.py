"""Predict a build's exact best-play score, then test whether it ranks purchases.

Why this exists
---------------
A shop decision's reward arrives 20-40 decisions later and is buried in shop and
deck luck, so PPO cannot learn "this joker is worth it" from 6k runs.  But the
engine can *score* any hypothetical build exactly: ``debug_add`` a joker, call
``best_play``, and the number is deterministic.  That makes build quality a
supervised target with no RNG in the label at all.

Input features are exactly the ones a shop-time planner has: joker ids in slot
order, the twelve hand levels, and the remaining deck as a 52-bin histogram.

    # 1. labels from the engine (writes data/build_value.npz)
    python -m rl_simple.build_value build --states 240 --hands 3

    # 2. fit the regressor
    python -m rl_simple.build_value train

    # 3. does it rank purchases the way the engine does?
    python -m rl_simple.build_value rank

``rank`` reports three things: score correlation, within-state top-1 agreement
with the engine, and the scaling-vs-flat question directly -- how often the
engine prefers a scaling joker at ante 2 and how often the model agrees.  It
also scores the hand-built ``joker_power`` price on the same pairs, so the model
has to beat the heuristic to be worth anything.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics as st
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "rl_simple" / "data"
NPZ = DATA / "build_value.npz"
CKPT = DATA / "build_value.pt"

HAND_TYPES = ("High Card", "Pair", "Two Pair", "Three of a Kind", "Straight",
              "Flush", "Full House", "Four of a Kind", "Straight Flush",
              "Five of a Kind", "Flush House", "Flush Five")
MAX_J = 5
N_LEVELS = len(HAND_TYPES)
DECK_BINS = 52
LOOPS = 3  # global joker id 0 is "empty"


def _engine():
    from jackdaw.engine.actions import NextRound, PlayHand, SelectBlind
    from jackdaw.engine.data import load

    from rl_upgrade.player import GreedyScorePlayer
    from rl_upgrade.runner import ScriptedAgent
    from rl_upgrade.shopper import HeuristicShopper
    from rl_upgrade.sim import Run, best_play, phase_of

    return dict(NextRound=NextRound, PlayHand=PlayHand, SelectBlind=SelectBlind,
                load=load, GreedyScorePlayer=GreedyScorePlayer,
                ScriptedAgent=ScriptedAgent, HeuristicShopper=HeuristicShopper,
                Run=Run, best_play=best_play, phase_of=phase_of)


def joker_id_map() -> dict[str, int]:
    centers = _engine()["load"]("centers")
    keys = sorted(k for k in centers if k.startswith("j_"))
    return {k: i + 1 for i, k in enumerate(keys)}


def candidate_panel(rng: random.Random, n_scaling: int = 5, n_flat: int = 5):
    """Scaling jokers and plain +mult commons, the two things worth ranking."""
    from rl_upgrade.joker_value import SCALING, UTILITY, joker_stats

    ids = joker_id_map()
    scaling = sorted(k for k in SCALING if k in ids)
    flat = sorted(k for k in ids
                  if k not in SCALING and k not in UTILITY
                  and joker_stats(k)[0] == 1.0 and joker_stats(k)[1] > 0
                  and joker_stats(k)[2] == 0.0)
    return rng.sample(scaling, min(n_scaling, len(scaling))), rng.sample(flat, min(n_flat, len(flat)))


# ---------------------------------------------------------------------------
# Dataset: real ante-N shops, scored exactly
# ---------------------------------------------------------------------------

def state_row(engine, run, ids) -> dict:
    from rl_upgrade.player import order_jokers_heuristic

    game = run.game
    # Record the build in the order the engine will actually score it: the card
    # env reorders jokers before every hand, so slot order in the features must
    # match the order used for the label.
    ordered = run.clone()
    try:
        order_jokers_heuristic(ordered)
    except Exception:
        pass
    keys = [str(j.key) for j in ordered.game.jokers][:MAX_J]
    slots = [ids.get(k, 0) for k in keys] + [0] * (MAX_J - len(keys))
    levels = np.zeros(N_LEVELS, dtype=np.float32)
    for i, name in enumerate(HAND_TYPES):
        hl = (game.hand_levels or {}).get(name)
        levels[i] = float(getattr(hl, "level", 1) or 1) / 10.0
    # The shop reshuffles, so refresh from the live deck rather than trusting the
    # end-of-round tally that incremental tracking would still hold.
    try:
        run._refresh_deck()
    except Exception:
        pass
    deck = np.asarray(run.deck_counts, dtype=np.float32) / 52.0
    meta = np.array([int(run.ante) / 8.0, float(run.deck_size) / 52.0], dtype=np.float32)
    return {"jokers": slots, "levels": levels, "deck": deck, "meta": meta,
            "keys": keys, "ante": int(run.ante)}


def to_hand(engine, run, back: str | None = None, max_steps: int = 12):
    """Clone a shop state forward until a hand is dealt."""
    r = run.clone()
    for _ in range(max_steps):
        ph = engine["phase_of"](r.game)
        if ph == "selecting_hand":
            return r
        if ph == "shop":
            r.step(engine["NextRound"]())
        elif ph == "blind_select":
            r.step(engine["SelectBlind"]())
        else:
            return None
    return None


def hand_states(engine, shop, k: int):
    """Up to ``k`` successive real hands, played greedily between them."""
    out = []
    r = to_hand(engine, shop)
    for _ in range(k):
        if r is None or engine["phase_of"](r.game) != "selecting_hand":
            break
        out.append(r.clone())
        bp = engine["best_play"](r.game)
        try:
            r.step(engine["PlayHand"](card_indices=tuple(bp.combo) or (0,)))
        except Exception:
            break
    return out


def score_build(engine, hands, candidate: str | None) -> list[float] | None:
    """Exact best-play score on each hand, with ``candidate`` appended if given."""
    scores = []
    for h in hands:
        r = h.clone()
        # Jokers score in slot order, and a fresh joker is appended on the right.
        if candidate is not None:
            try:
                r.game.debug_add(candidate)
            except Exception:
                return None
        from rl_upgrade.player import order_jokers_heuristic
        try:
            order_jokers_heuristic(r)
        except Exception:
            pass
        scores.append(float(engine["best_play"](r.game).score))
    if not scores or not all(np.isfinite(scores)):
        return None
    return scores


def build_dataset(states: int, ante: int, hands: int, deck: str, seed: int) -> dict:
    engine = _engine()
    from rl_upgrade.evaluate import TRAIN_SEEDS

    ids = joker_id_map()
    agent = engine["ScriptedAgent"](engine["GreedyScorePlayer"](), engine["HeuristicShopper"]())
    rng = random.Random(seed)
    seeds = list(TRAIN_SEEDS)
    rng.shuffle(seeds)

    rows = []
    skipped_full = skipped_short = failed = 0
    for si, run_seed in enumerate(seeds[:states]):
        run = engine["Run"].new(run_seed, back=deck)
        shop = None
        for _ in range(400):
            if run.done:
                break
            ph = engine["phase_of"](run.game)
            if ph == "shop" and int(run.ante) >= ante:
                shop = run.clone()
                break
            agent.act(run)
        if shop is None:
            skipped_short += 1
            continue
        if len(shop.game.jokers) >= MAX_J:
            skipped_full += 1
            continue
        hs = hand_states(engine, shop, hands)
        if not hs:
            skipped_short += 1
            continue
        scaling, flat = candidate_panel(rng)
        row = state_row(engine, shop, ids)
        base = score_build(engine, hs, None)
        if base is None:
            failed += 1
            continue
        base_log = float(np.mean([math.log1p(max(0.0, s)) for s in base]))
        for kind, keys in (("scaling", scaling), ("flat", flat)):
            for key in keys:
                vals = score_build(engine, hs, key)
                if vals is None:
                    failed += 1
                    continue
                log_with = float(np.mean([math.log1p(max(0.0, v)) for v in vals]))
                # The candidate has to be *in* the input, otherwise every row of a
                # state looks identical and the model can only predict the mean.
                slots = [ids.get(k, 0) for k in (row["keys"] + [key])][:MAX_J]
                slots += [0] * (MAX_J - len(slots))
                rows.append({"state": si, "key": key, "kind": kind,
                             "score": float(np.mean(vals)), "log": log_with,
                             "delta": log_with - base_log, "base": base_log,
                             "jokers": slots,
                             **{k: row[k] for k in ("levels", "deck", "meta", "ante")}})
        if (si + 1) % 20 == 0:
            print(f"  {si + 1}/{len(seeds[:states])} states, {len(rows)} rows, "
                  f"last base ante {row['ante']}, build {row['keys']}", flush=True)

    if not rows:
        raise SystemExit("no rows collected")
    # Split by *collected* states: the requested count can exceed the seed pool.
    n_states = max(r["state"] for r in rows) + 1
    split = np.array([1 if r["state"] >= int(0.8 * n_states) else 0 for r in rows], dtype=np.int8)
    out = {
        "jokers": np.stack([r["jokers"] for r in rows]).astype(np.int16),
        "levels": np.stack([r["levels"] for r in rows]).astype(np.float32),
        "deck": np.stack([r["deck"] for r in rows]).astype(np.float32),
        "meta": np.stack([r["meta"] for r in rows]).astype(np.float32),
        "y": np.array([r["log"] for r in rows], dtype=np.float32),
        "y_delta": np.array([r["delta"] for r in rows], dtype=np.float32),
        "score": np.array([r["score"] for r in rows], dtype=np.float64),
        "state": np.array([r["state"] for r in rows], dtype=np.int32),
        "split": split,
        "keys": np.array([r["key"] for r in rows]),
        "kind": np.array([r["kind"] for r in rows]),
    }
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(NPZ, **out)
    print(f"\nwrote {NPZ}: {len(rows)} rows, {len(set(out['state'].tolist()))} states, "
          f"ante<{ante} skips {skipped_short}, full-slot skips {skipped_full}, "
          f"failed candidates {failed}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def _torch():
    import torch
    from torch import nn
    return torch, nn


class BuildValueNet:
    """Id embedding per joker slot (order matters) + levels + deck + ante."""

    @staticmethod
    def make(num_jokers: int = 200, emb: int = 8, hidden: int = 96):
        _, nn = _torch()

        class Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = nn.Embedding(num_jokers + 1, emb)
                self.pos = nn.Embedding(MAX_J, emb)
                feat = MAX_J * emb + N_LEVELS + DECK_BINS + 2
                self.net = nn.Sequential(
                    nn.Linear(feat, hidden), nn.ReLU(),
                    nn.Linear(hidden, hidden), nn.ReLU(),
                    nn.Linear(hidden, 1),
                )

            def forward(self, jokers, levels, deck, meta):
                torch, _ = _torch()
                pos = torch.arange(MAX_J, device=jokers.device).unsqueeze(0)
                e = self.emb(jokers) + self.pos(pos)
                x = torch.cat([e.flatten(1), levels, deck, meta], dim=1)
                return self.net(x).squeeze(-1)

        return Net()


def train(epochs: int = 400, lr: float = 1e-3, seed: int = 0) -> None:
    torch, _ = _torch()
    d = np.load(NPZ)
    ids = joker_id_map()
    net = BuildValueNet.make(num_jokers=max(ids.values()) + 1, hidden=96)
    torch.manual_seed(seed)
    # Weight decay + a small net: 3k rows overfit an unregularised 192-wide MLP
    # (train 0.21 vs val 1.31) and the extra capacity bought nothing.
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = torch.nn.MSELoss()
    t = lambda a, dt=torch.float32: torch.from_numpy(np.ascontiguousarray(a)).to(dt)  # noqa: E731
    # A few jokers can produce a non-finite engine score; drop those rows so one
    # bad label cannot turn the whole validation loss into NaN.
    good = np.isfinite(d["y"]) & np.isfinite(d["y_delta"])
    if not good.all():
        print(f"  dropping {int((~good).sum())} non-finite labels")
    tr = (d["split"] == 0) & good
    va = (d["split"] == 1) & good
    if not va.any():
        raise SystemExit("no finite validation rows")
    Xtr = [t(d["jokers"][tr].astype(np.int64), torch.long), t(d["levels"][tr]),
           t(d["deck"][tr]), t(d["meta"][tr])]
    # Fit standardised targets so one learning rate works for every label scale.
    # Target the *marginal* gain of adding the joker.  Absolute score is dominated
    # by which hand was dealt, which no shop-time feature can see; the delta
    # cancels that intercept and is exactly what a purchase decision needs.
    target = d["y_delta"]
    mu, sd = float(target[tr].mean()), float(target[tr].std() + 1e-6)
    ytr = t((target[tr] - mu) / sd)
    Xva = [t(d["jokers"][va].astype(np.int64), torch.long), t(d["levels"][va]),
           t(d["deck"][va]), t(d["meta"][va])]
    yva = t((target[va] - mu) / sd)

    best = (float("inf"), -1)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(ytr))
        tot = 0.0
        for i in range(0, len(perm), 128):
            idx = perm[i:i + 128]
            opt.zero_grad()
            loss = loss_fn(net(*[x[idx] for x in Xtr]), ytr[idx])
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        if (ep + 1) % 40 == 0 or ep == epochs - 1:
            net.eval()
            with torch.no_grad():
                pv = net(*Xva)
                vloss = float(loss_fn(pv, yva))
            print(f"  epoch {ep + 1:4d} train {tot / len(ytr):.4f} val {vloss:.4f}", flush=True)
            if vloss < best[0]:
                best = (vloss, ep + 1)
                CKPT.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"state": net.state_dict(), "val": vloss, "epoch": ep + 1,
                            "n_ids": net.emb.num_embeddings - 1, "hidden": 96,
                            "mu": mu, "sd": sd}, CKPT)
    print(f"\nbest val {best[0]:.4f} at epoch {best[1]} -> {CKPT}")


def load_model(path: Path = CKPT):
    torch, _ = _torch()
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = BuildValueNet.make(num_jokers=int(ck["n_ids"]), hidden=int(ck.get("hidden", 96)))
    net.load_state_dict(ck["state"])
    net.eval()
    net.y_mu = float(ck.get("mu", 0.0))
    net.y_sd = float(ck.get("sd", 1.0))
    return net


def predict(net, d) -> np.ndarray:
    torch, _ = _torch()
    with torch.no_grad():
        out = net(
            torch.from_numpy(np.ascontiguousarray(d["jokers"].astype(np.int64))).long(),
            torch.from_numpy(np.ascontiguousarray(d["levels"])),
            torch.from_numpy(np.ascontiguousarray(d["deck"])),
            torch.from_numpy(np.ascontiguousarray(d["meta"])),
        )
    return (out.numpy().astype(np.float64) * net.y_sd + net.y_mu)


# ---------------------------------------------------------------------------
# Ranking report
# ---------------------------------------------------------------------------

def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    den = math.sqrt(float((ra ** 2).sum() * (rb ** 2).sum()))
    return float((ra * rb).sum() / den) if den else float("nan")


def heuristic_price(d, idx: np.ndarray) -> np.ndarray:
    """The hand-built ``joker_power`` price, the baseline the model must beat."""
    from rl_upgrade.joker_value import joker_power, owned_stats

    out = np.zeros(len(idx))
    id_map = {v: k for k, v in joker_id_map().items()}
    for n, i in enumerate(idx):
        owned = [id_map.get(int(j), "") for j in d["jokers"][i] if int(j)]
        xm, m, _c = owned_stats(owned)
        out[n] = joker_power(d["keys"][i], owned_mult=m, ante=int(round(d["meta"][i][0] * 8)))
    return out


def rank_report(val_only: bool = True) -> dict:
    d = np.load(NPZ)
    net = load_model()
    pred = predict(net, d)
    mask = (d["split"] == 1) if val_only else np.ones(len(d["y"]), dtype=bool)
    idx = np.where(mask)[0]
    # Ranking within a state is identical whether we compare absolute scores or
    # the delta (the base is constant), so use the delta the model was fit on.
    y = d["y_delta"]
    print(f"rows={len(idx)}  states={len(set(d['state'][idx].tolist()))}  "
          f"({'val seeds only' if val_only else 'all'})")
    print(f"overall spearman(pred, engine) = {spearman(pred[idx], y[idx]):+.3f}")
    sse = float(((pred[idx] - y[idx]) ** 2).sum())
    sst = float(((y[idx] - y[idx].mean()) ** 2).sum()) or 1.0
    print(f"regression: R2 {1 - sse / sst:+.3f}  MAE {float(np.abs(pred[idx] - y[idx]).mean()):.3f} "
          f"(log1p units)")

    states = sorted(set(d["state"][idx].tolist()))
    top1_model = top1_heur = 0
    within = []
    pair_tot = pair_agree = 0
    eng_scal = eng_scal_when_engine_prefers = model_scal_when_engine_prefers = 0
    agree_when_engine_prefers = agree_when_engine_flats = 0
    gains = []
    for s in states:
        sel = idx[d["state"][idx] == s]
        if len(sel) < 2:
            continue
        true = y[sel]
        if float(np.ptp(true)) == 0:
            continue
        pm = pred[sel]
        hp = heuristic_price(d, sel)
        if int(np.argmax(pm)) == int(np.argmax(true)):
            top1_model += 1
        if int(np.argmax(hp)) == int(np.argmax(true)):
            top1_heur += 1
        within.append(spearman(pm, true))
        kinds = d["kind"][sel]
        for i in np.where(kinds == "scaling")[0]:
            for j in np.where(kinds == "flat")[0]:
                pair_tot += 1
                eng_pref = true[i] > true[j]
                mdl_pref = pm[i] > pm[j]
                eng_scal += bool(eng_pref)
                if eng_pref:
                    eng_scal_when_engine_prefers += 1
                    model_scal_when_engine_prefers += bool(mdl_pref)
                    agree_when_engine_prefers += bool(mdl_pref)
                else:
                    agree_when_engine_flats += bool(not mdl_pref)
                pair_agree += bool(eng_pref == mdl_pref)
                gains.append(float(true[i] - true[j]))
    n = max(1, len(within))
    rep = {
        "rows": int(len(idx)),
        "states": len(states),
        "spearman_overall": round(spearman(pred[idx], y[idx]), 4),
        "spearman_within_state": round(float(np.nanmean(within)), 4),
        "top1_model": round(top1_model / n, 4),
        "top1_heuristic_price": round(top1_heur / n, 4),
        "pairs": pair_tot,
        "pair_agreement": round(pair_agree / max(1, pair_tot), 4),
        "engine_prefers_scaling": round(eng_scal / max(1, pair_tot), 4),
        "agree_when_engine_prefers_scaling": round(
            agree_when_engine_prefers / max(1, eng_scal_when_engine_prefers), 4),
        "agree_when_engine_prefers_flat": round(
            agree_when_engine_flats / max(1, pair_tot - eng_scal_when_engine_prefers), 4),
        "median_scaling_minus_flat_log": round(float(np.median(gains)), 4) if gains else None,
    }
    print(f"within-state spearman      = {rep['spearman_within_state']:+.3f}")
    print(f"top-1 vs engine: model {rep['top1_model']:.1%} | "
          f"joker_power price {rep['top1_heuristic_price']:.1%}")
    print(f"scaling-vs-flat pairs: {pair_tot}  agreement {rep['pair_agreement']:.1%}")
    print(f"engine prefers scaling in {rep['engine_prefers_scaling']:.1%} of pairs "
          f"(median log gain {rep['median_scaling_minus_flat_log']})")
    print(f"when engine prefers scaling, model agrees {rep['agree_when_engine_prefers_scaling']:.1%}")
    print(f"when engine prefers flat,    model agrees {rep['agree_when_engine_prefers_flat']:.1%}")
    out = DATA / "build_rank.json"
    out.write_text(json.dumps(rep, indent=1))
    print(f"\nwrote {out}")
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--states", type=int, default=240)
    b.add_argument("--ante", type=int, default=2)
    b.add_argument("--hands", type=int, default=3)
    b.add_argument("--deck", default="b_blue")
    b.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("train")
    t.add_argument("--epochs", type=int, default=400)
    t.add_argument("--lr", type=float, default=1e-3)
    r = sub.add_parser("rank")
    r.add_argument("--all", action="store_true")
    args = ap.parse_args()

    if args.cmd == "build":
        build_dataset(args.states, args.ante, args.hands, args.deck, args.seed)
    elif args.cmd == "train":
        train(args.epochs, args.lr)
    else:
        rank_report(val_only=not args.all)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
