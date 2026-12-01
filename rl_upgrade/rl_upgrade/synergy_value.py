"""Learn the engine's scoring function over joker *sets* (synergy, learned).

Every shop heuristic so far priced one card at a time.  Synergy is exactly the
part that a per-card price cannot express, so this takes the other route: treat
the engine's scorer as an oracle and distill it into a differentiable set model.

For a state (hand, deck, ante) and a joker multiset S, the engine returns an
exact best-play score.  That label already contains every interaction -- a
retrigger doubling an xMult, Blueprint copying its neighbour, a suit joker
paying only for the suit that is actually in hand -- so a model fitted to it
learns synergy without anyone writing a rule.

    python synergy_value.py build --samples 40000     # -> data/synergy.npz
    python synergy_value.py train                     # -> data/synergy.pt
    python synergy_value.py eval                      # correlation + marginals

The target is ``log1p(best_play.score)``: a *scoring* value, not a run value.
Economy jokers that pay at round end are worth ~0 here by construction.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from jackdaw.engine.data import load

from .sim import Run, best_play

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
DATASET = DATA / "synergy.npz"
CKPT = DATA / "synergy.pt"

MAX_J = 5
D_CTX = 24
SCORE_SCALE = 10.0

_CENTERS = load("centers")
JOKERS = tuple(sorted(k for k in _CENTERS if k.startswith("j_")))
JOKER_ID = {k: i + 1 for i, k in enumerate(JOKERS)}
NUM_IDS = len(JOKERS) + 1

_RANKS = ("2", "3", "4", "5", "6", "7", "8", "9", "10", "Jack", "Queen", "King", "Ace")
_SUITS = ("Spades", "Hearts", "Clubs", "Diamonds")


# ---------------------------------------------------------------------------
# Oracle dataset
# ---------------------------------------------------------------------------


def base_states(seeds: int = 24) -> list[Run]:
    """One dealt hand per seed, frozen at the first decision point."""
    states = []
    for i in range(seeds):
        run = Run.new(f"SYN_{i:02d}")
        for _ in range(30):
            if run.phase == "selecting_hand":
                states.append(run)
                break
            if run.done:
                break
            run.step(next(a for a in run.legal() if type(a).__name__ == "SelectBlind"))
    return states


def context_of(run: Run) -> np.ndarray:
    ctx = np.zeros(D_CTX, np.float32)
    hand = list(run.game.hand)
    for c in hand:
        r = str(c.rank)
        s = str(c.suit)
        if r in _RANKS:
            ctx[_RANKS.index(r)] += 1.0
        if s in _SUITS:
            ctx[13 + _SUITS.index(s)] += 1.0
    ctx[17] = len(hand) / 8.0
    ctx[18] = run.ante / 8.0
    ctx[19] = run.dollars / 50.0
    try:
        ctx[20] = float(run.game.blind.chips or 0) / 1e5
    except Exception:
        pass
    ctx[21] = len(run.game.jokers) / 5.0
    ctx[22] = 1.0 if getattr(run.game.blind, "boss", False) else 0.0
    ctx[23] = 1.0
    return ctx


def score_set(state: Run, keys: list[str]) -> float:
    run = state.clone()
    for k in keys:
        run.game.debug_add(k)
    return float(best_play(run.game).score)


def build(samples: int, seed: int = 0) -> None:
    rng = random.Random(seed)
    states = base_states()
    print(f"{len(states)} base states, {len(JOKERS)} jokers", flush=True)
    X_ids = np.zeros((samples, MAX_J), np.int64)
    X_mask = np.zeros((samples, MAX_J), np.float32)
    X_ctx = np.zeros((samples, D_CTX), np.float32)
    y = np.zeros((samples,), np.float32)
    n = kept = 0
    while n < samples:
        state = states[rng.randrange(len(states))]
        size = rng.choices([0, 1, 2, 3, 4, 5], weights=[1, 2, 4, 6, 5, 2])[0]
        keys = rng.sample(JOKERS, size)
        try:
            score = score_set(state, keys)
        except Exception:
            continue
        for i, k in enumerate(keys):
            X_ids[n, i] = JOKER_ID[k]
            X_mask[n, i] = 1.0
        X_ctx[n] = context_of(state)
        y[n] = np.log1p(max(score, 0.0))
        n += 1
        kept += 1
        if n % 5000 == 0:
            print(f"  {n}/{samples}", flush=True)
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATASET, ids=X_ids, mask=X_mask, ctx=X_ctx, y=y)
    print(f"wrote {DATASET}: {n} samples, kept {kept}, "
          f"y mean={y.mean():.2f} max={y.max():.2f}")


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class SetScorer(nn.Module):
    """Permutation-aware set model: 5 joker tokens + a context token."""

    def __init__(self, emb: int = 48, heads: int = 4, layers: int = 2) -> None:
        super().__init__()
        self.id_emb = nn.Embedding(NUM_IDS, emb, padding_idx=0)
        self.pos = nn.Embedding(MAX_J, emb)
        self.ctx = nn.Sequential(nn.Linear(D_CTX, emb), nn.ReLU(), nn.Linear(emb, emb))
        layer = nn.TransformerEncoderLayer(
            d_model=emb, nhead=heads, dim_feedforward=emb * 2,
            dropout=0.0, batch_first=True, activation="gelu", norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.head = nn.Sequential(nn.Linear(emb, emb), nn.ReLU(), nn.Linear(emb, 1))

    def forward(self, ids, mask, ctx):
        B = ids.shape[0]
        pos = torch.arange(MAX_J, device=ids.device).unsqueeze(0).expand(B, MAX_J)
        x = self.id_emb(ids) + self.pos(pos)
        c = self.ctx(ctx).unsqueeze(1)
        seq = torch.cat([c, x], dim=1)
        keep = torch.cat([torch.ones(B, 1, device=mask.device), mask], dim=1).bool()
        out = self.encoder(seq, src_key_padding_mask=~keep)
        pooled = (out * keep.unsqueeze(-1)).sum(1) / keep.sum(1, keepdim=True)
        return (self.head(pooled) * SCORE_SCALE).squeeze(-1)


def load_dataset() -> tuple[torch.Tensor, ...]:
    d = np.load(DATASET)
    t = lambda k: torch.from_numpy(d[k])
    return t("ids"), t("mask"), t("ctx"), t("y")


def train(epochs: int = 12, batch: int = 512, lr: float = 3e-3) -> None:
    ids, mask, ctx, y = load_dataset()
    n = len(y)
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(n, generator=g)
    cut = int(n * 0.9)
    tr, va = perm[:cut], perm[cut:]
    model = SetScorer()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.MSELoss()
    for ep in range(epochs):
        model.train()
        idx = tr[torch.randperm(len(tr), generator=g)]
        total = 0.0
        for i in range(0, len(idx), batch):
            b = idx[i : i + batch]
            opt.zero_grad()
            pred = model(ids[b], mask[b], ctx[b])
            loss = lossf(pred, y[b])
            loss.backward()
            opt.step()
            total += float(loss) * len(b)
        model.eval()
        with torch.no_grad():
            pv = model(ids[va], mask[va], ctx[va])
            rmse = float(torch.sqrt(lossf(pv, y[va])))
            corr = float(torch.corrcoef(torch.stack([pv, y[va]]))[0, 1])
        print(f"epoch {ep+1:2d}  train_mse={total/len(idx):.4f}  val_rmse={rmse:.4f}  pearson={corr:.3f}",
              flush=True)
    DATA.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "jokers": JOKERS}, CKPT)
    print(f"wrote {CKPT}")


# ---------------------------------------------------------------------------
# Inference + evaluation
# ---------------------------------------------------------------------------


@dataclass
class SynergyValue:
    model: SetScorer
    jokers: tuple[str, ...]

    @classmethod
    def load(cls, path: Path = CKPT) -> "SynergyValue":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = SetScorer()
        m.load_state_dict(ck["state"])
        m.eval()
        return cls(m, tuple(ck["jokers"]))

    @torch.no_grad()
    def batch(self, sets: list[list[str]], ctx: np.ndarray) -> np.ndarray:
        out = np.zeros(len(sets), np.float32)
        for i, keys in enumerate(sets):
            ids = np.zeros((1, MAX_J), np.int64)
            mask = np.zeros((1, MAX_J), np.float32)
            for j, k in enumerate(keys[:MAX_J]):
                ids[0, j] = JOKER_ID.get(k, 0)
                mask[0, j] = 1.0
            out[i] = float(self.model(torch.from_numpy(ids), torch.from_numpy(mask),
                                      torch.from_numpy(ctx[i : i + 1]))[0])
        return out

    def __call__(self, keys: list[str], ctx: np.ndarray) -> float:
        return float(self.batch([keys], ctx[None, :])[0])


def evaluate(seed: int = 1) -> None:
    """Held-out correlation, plus the marginal-value test that matters.

    The marginal test asks the practical question: given an owned set, does the
    model rank candidate additions the same way the engine does?
    """
    rng = random.Random(seed)
    states = base_states()
    value = SynergyValue.load()
    ctxs = np.stack([context_of(s) for s in states])

    true_v, pred_v = [], []
    for _ in range(300):
        s = rng.randrange(len(states))
        keys = rng.sample(JOKERS, rng.choice([0, 1, 2, 3, 4]))
        true_v.append(np.log1p(score_set(states[s], keys)))
        pred_v.append(value(keys, ctxs[s]))
    tv, pv = np.array(true_v), np.array(pred_v)
    rank_corr = float(np.corrcoef(np.argsort(np.argsort(tv)), np.argsort(np.argsort(pv)))[0, 1])
    print(f"absolute: n={len(tv)} pearson={np.corrcoef(tv, pv)[0,1]:.3f} "
          f"spearman={rank_corr:.3f}")

    # Marginal value: base set + candidate -> does the sign/ranking agree?
    agree = total = 0
    examples = []
    for _ in range(120):
        s = rng.randrange(len(states))
        base = rng.sample(JOKERS, rng.choice([0, 1, 2, 3]))
        cands = rng.sample(JOKERS, 4)
        t = [score_set(states[s], base + [c]) - score_set(states[s], base) for c in cands]
        p = list(value.batch([base + [c] for c in cands], np.repeat(ctxs[s:s+1], 4, 0))
                 - value(base, ctxs[s]))
        if max(range(4), key=lambda i: t[i]) == max(range(4), key=lambda i: p[i]):
            agree += 1
        total += 1
        if len(examples) < 3 and any("j_blueprint" in (base + [c]) for c in cands):
            examples.append((base, cands, t, p))
    print(f"marginal argmax agreement: {agree}/{total} = {agree/total:.1%}")

    # The Blueprint check: its marginal value must depend on the neighbour.
    s = states[0]
    ctx = ctxs[0]
    solo = value(["j_blueprint"], ctx)
    left = value(["j_blueprint", "j_jolly"], ctx)
    right = value(["j_jolly", "j_blueprint"], ctx)
    print(f"blueprint marginal: alone={solo:.3f} | left-of-jolly={left:.3f} | "
          f"right-of-jolly={right:.3f}")
    print(f"  engine truth: alone={np.log1p(score_set(s, ['j_blueprint'])):.3f} | "
          f"left={np.log1p(score_set(s, ['j_blueprint', 'j_jolly'])):.3f} | "
          f"right={np.log1p(score_set(s, ['j_jolly', 'j_blueprint'])):.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--samples", type=int, default=40000)
    b.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("train")
    t.add_argument("--epochs", type=int, default=12)
    sub.add_parser("eval")
    args = ap.parse_args()

    if args.cmd == "build":
        build(args.samples, args.seed)
    elif args.cmd == "train":
        train(epochs=args.epochs)
    else:
        evaluate()


if __name__ == "__main__":
    main()
