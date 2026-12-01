"""The fortune teller: value network, ensemble, training and calibration.

A small transformer over the joker set (with slot-position and catalogue-id
embeddings, so a joker's *behaviour* is learned rather than only its name)
plus an MLP over the global context.  Trained with binary cross-entropy on the target recorded in the checkpoint's
``meta`` (``label_mode``: ``win`` | ``ante`` | ``relative``), with an auxiliary
head for the ante reached.  Always check ``meta`` before comparing or mixing
checkpoints: a ``win`` net and an ``ante`` net answer different questions.

Calibration is a first-class output: :func:`calibration_report` returns ECE,
Brier and an AUC, and :func:`fit_temperature` fits a single temperature on
held-out games.  The ensemble's search score is ``mean - penalty * std``: when
the 3-5 copies disagree, search is told to distrust that state.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor, nn

from .features import (
    MAX_JOKERS,
    NUM_BLIND_IDS,
    NUM_JOKER_IDS,
    Features,
    StateContext,
    StateEncoder,
)
from .sim import Run

D_GLOBAL_ENGINE = 235
try:  # keep in sync with jackdaw if it ever changes
    from jackdaw.env.observation import D_GLOBAL as _D_GLOBAL

    D_GLOBAL_ENGINE = int(_D_GLOBAL)
except Exception:  # pragma: no cover
    pass

D_JOKER = 15


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------


@dataclass
class SampleBatch:
    """Flat arrays of encoded states plus their run-level labels."""

    globals: np.ndarray
    jokers: np.ndarray
    joker_ids: np.ndarray
    joker_mask: np.ndarray
    boss_id: np.ndarray
    blind_id: np.ndarray
    label: np.ndarray
    ante: np.ndarray
    game_id: np.ndarray
    weight: np.ndarray | None = None
    #: Ante the run was in when each state was sampled (diagnostics only).
    cur_ante: np.ndarray | None = None
    #: Hindsight label: projected blinds of surplus left at this state, from
    #: the run's own log-surplus slope.  Dense where "ante reached" is one bit.
    runway: np.ndarray | None = None
    #: Chips scored / blind target for the blind this state belongs to.
    blind_surplus: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.globals.shape[0])

    def subset(self, idx: np.ndarray) -> "SampleBatch":
        w = None if self.weight is None else self.weight[idx]
        return SampleBatch(
            globals=self.globals[idx],
            jokers=self.jokers[idx],
            joker_ids=self.joker_ids[idx],
            joker_mask=self.joker_mask[idx],
            boss_id=self.boss_id[idx],
            blind_id=self.blind_id[idx],
            label=self.label[idx],
            ante=self.ante[idx],
            game_id=self.game_id[idx],
            weight=w,
            cur_ante=None if self.cur_ante is None else self.cur_ante[idx],
            runway=None if self.runway is None else self.runway[idx],
            blind_surplus=None if self.blind_surplus is None else self.blind_surplus[idx],
        )

    @staticmethod
    def concat(batches: Sequence["SampleBatch"]) -> "SampleBatch":
        batches = [b for b in batches if b is not None and len(b) > 0]
        if not batches:
            return empty_batch()
        if any(b.weight is None for b in batches):
            batches = [_with_weights(b) for b in batches]
        return SampleBatch(
            globals=np.concatenate([b.globals for b in batches]),
            jokers=np.concatenate([b.jokers for b in batches]),
            joker_ids=np.concatenate([b.joker_ids for b in batches]),
            joker_mask=np.concatenate([b.joker_mask for b in batches]),
            boss_id=np.concatenate([b.boss_id for b in batches]),
            blind_id=np.concatenate([b.blind_id for b in batches]),
            label=np.concatenate([b.label for b in batches]),
            ante=np.concatenate([b.ante for b in batches]),
            game_id=np.concatenate([b.game_id for b in batches]),
            weight=np.concatenate([b.weight for b in batches]),
            cur_ante=(np.concatenate([b.cur_ante for b in batches])
                      if all(b.cur_ante is not None for b in batches) else None),
            runway=(np.concatenate([b.runway for b in batches])
                    if all(b.runway is not None for b in batches) else None),
            blind_surplus=(np.concatenate([b.blind_surplus for b in batches])
                           if all(b.blind_surplus is not None for b in batches) else None),
        )

    @staticmethod
    def from_features(
        feats: Sequence[Features],
        labels: Sequence[float],
        antes: Sequence[int],
        game_ids: Sequence[int],
        weights: Sequence[float] | None = None,
        cur_antes: Sequence[int] | None = None,
        runways: Sequence[float] | None = None,
        surpluses: Sequence[float] | None = None,
    ) -> "SampleBatch":
        if not feats:
            return empty_batch()
        return SampleBatch(
            globals=np.stack([f.globals for f in feats]),
            jokers=np.stack([f.jokers for f in feats]),
            joker_ids=np.stack([f.joker_ids for f in feats]),
            joker_mask=np.stack([f.joker_mask for f in feats]),
            boss_id=np.asarray([f.boss_id for f in feats], dtype=np.int64),
            blind_id=np.asarray([f.blind_id for f in feats], dtype=np.int64),
            label=np.asarray(labels, dtype=np.float32),
            ante=np.asarray(antes, dtype=np.float32),
            game_id=np.asarray(game_ids, dtype=np.int64),
            weight=np.asarray(weights, dtype=np.float32) if weights is not None else None,
            cur_ante=np.asarray(cur_antes, dtype=np.int64) if cur_antes is not None else None,
            runway=np.asarray(runways, dtype=np.float32) if runways is not None else None,
            blind_surplus=(np.asarray(surpluses, dtype=np.float32)
                           if surpluses is not None else None),
        )


def _with_weights(b: SampleBatch) -> SampleBatch:
    return SampleBatch(
        b.globals, b.jokers, b.joker_ids, b.joker_mask, b.boss_id, b.blind_id,
        b.label, b.ante, b.game_id, np.ones(len(b), dtype=np.float32),
        None, b.runway, b.blind_surplus,
    )


def empty_batch() -> SampleBatch:
    return SampleBatch(
        globals=np.zeros((0, D_GLOBAL_ENGINE + 41), np.float32),
        jokers=np.zeros((0, MAX_JOKERS, D_JOKER), np.float32),
        joker_ids=np.zeros((0, MAX_JOKERS), np.int64),
        joker_mask=np.zeros((0, MAX_JOKERS), np.float32),
        boss_id=np.zeros(0, np.int64),
        blind_id=np.zeros(0, np.int64),
        label=np.zeros(0, np.float32),
        ante=np.zeros(0, np.float32),
        game_id=np.zeros(0, np.int64),
        weight=np.zeros(0, np.float32),
        cur_ante=np.zeros(0, np.int64),
        runway=np.zeros(0, np.float32),
        blind_surplus=np.zeros(0, np.float32),
    )


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------


class ValueNet(nn.Module):
    """Joker-set transformer + global MLP -> logit of the checkpoint's target."""

    def __init__(
        self,
        global_dim: int,
        hidden: int = 128,
        emb: int = 32,
        heads: int = 4,
        layers: int = 1,
        num_joker_ids: int = NUM_JOKER_IDS,
        num_blinds: int = NUM_BLIND_IDS,
    ) -> None:
        super().__init__()
        self.global_dim = int(global_dim)
        self.hidden = hidden
        self.emb = emb
        self.num_joker_ids = num_joker_ids
        self.num_blinds = num_blinds

        self.joker_numeric = nn.Sequential(
            nn.Linear(D_JOKER, emb), nn.ReLU(), nn.Linear(emb, emb)
        )
        self.joker_id = nn.Embedding(num_joker_ids, emb, padding_idx=0)
        self.joker_pos = nn.Embedding(MAX_JOKERS, emb)
        self.null_token = nn.Parameter(torch.randn(1, 1, emb) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=emb, nhead=heads, dim_feedforward=emb * 2,
            dropout=0.0, batch_first=True, activation="gelu", norm_first=True,
        )
        self.joker_attention = nn.TransformerEncoder(layer, num_layers=layers)

        self.boss_emb = nn.Embedding(num_blinds, emb)
        self.blind_emb = nn.Embedding(num_blinds, emb)

        self.global_mlp = nn.Sequential(
            nn.Linear(global_dim + 2 * emb, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.combine = nn.Sequential(
            nn.Linear(hidden + 2 * emb, hidden), nn.ReLU(),
        )
        self.win_head = nn.Linear(hidden, 1)
        self.ante_head = nn.Linear(hidden, 1)
        self.clear_head = nn.Linear(hidden, 1)

    def forward(
        self,
        globals: Tensor,
        jokers: Tensor,
        joker_ids: Tensor,
        joker_mask: Tensor,
        boss_id: Tensor,
        blind_id: Tensor,
    ) -> dict[str, Tensor]:
        B = globals.shape[0]
        if B == 0:
            z = torch.zeros(0)
            return {"win_logit": z, "ante": z, "clear": z, "embedding": torch.zeros(0, self.hidden)}

        pos = torch.arange(MAX_JOKERS, device=globals.device).unsqueeze(0).expand(B, -1)
        x = (
            self.joker_numeric(jokers)
            + self.joker_id(joker_ids)
            + self.joker_pos(pos)
        )

        null = self.null_token.expand(B, 1, -1)
        full = torch.cat([null, x], dim=1)
        mask = torch.cat(
            [torch.ones(B, 1, device=globals.device), joker_mask], dim=1
        )
        attended = self.joker_attention(full, src_key_padding_mask=~mask.bool())
        attended = torch.nan_to_num(attended, nan=0.0)
        null_out = attended[:, 0, :]
        ent = attended[:, 1:, :]
        m = joker_mask.unsqueeze(-1)
        pooled_mean = (ent * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        pooled_max = (ent + (m - 1.0) * 1e4).max(dim=1).values
        has = (joker_mask.sum(dim=1, keepdim=True) > 0).float()
        pooled_mean = pooled_mean * has + null_out * (1 - has)
        pooled_max = pooled_max * has + null_out * (1 - has)

        g = self.global_mlp(
            torch.cat([globals, self.boss_emb(boss_id), self.blind_emb(blind_id)], dim=-1)
        )
        h = self.combine(torch.cat([g, pooled_mean, pooled_max], dim=-1))
        return {
            "win_logit": self.win_head(h).squeeze(-1),
            "ante": self.ante_head(h).squeeze(-1),
            "clear": self.clear_head(h).squeeze(-1),
            "embedding": h,
        }


# ---------------------------------------------------------------------------
# Ensemble
# ---------------------------------------------------------------------------


class ValueEnsemble:
    """3-5 independently seeded nets; score = mean - penalty * std."""

    def __init__(
        self,
        models: Sequence[ValueNet],
        encoder: StateEncoder | None = None,
        penalty: float = 0.15,
        temperature: float = 1.0,
        shape: float = 0.25,
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.models = list(models)
        for m in self.models:
            m.eval()
        self.encoder = encoder or StateEncoder()
        self.penalty = float(penalty)
        self.temperature = float(temperature)
        # Potential-based shaping from the ante head.  At the start of the loop
        # every game is a loss, so the win head is constant and search would be
        # blind; "how far will this run get" still ranks states, and because it
        # is a potential (a function of the state alone) it does not change the
        # optimal policy the win head is trained toward.
        self.shape = float(shape)
        self.meta = meta or {}

    # -- construction ------------------------------------------------------
    @classmethod
    def untrained(
        cls,
        global_dim: int,
        n_models: int = 3,
        seed: int = 0,
        penalty: float = 0.15,
        **kwargs: Any,
    ) -> "ValueEnsemble":
        torch.manual_seed(seed)
        return cls([ValueNet(global_dim, **kwargs) for _ in range(n_models)], penalty=penalty)

    # -- inference ---------------------------------------------------------
    @torch.no_grad()
    def logits(self, batch: SampleBatch | dict[str, np.ndarray]) -> np.ndarray:
        """(n_models, N) calibrated logits for the target in ``self.meta``."""
        t = _to_tensors(batch)
        outs = [m(**t)["win_logit"] for m in self.models]
        return torch.stack(outs, dim=0).numpy() / max(self.temperature, 1e-3)

    @torch.no_grad()
    def predict_batch(self, batch: SampleBatch | dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        lg = self.logits(batch)
        p = _sigmoid(lg)
        return p.mean(axis=0), p.std(axis=0)

    @torch.no_grad()
    def predict_full(
        self, batch: SampleBatch | dict[str, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(target probability, expected ante reached, P(reach the endgame))."""
        t = _to_tensors(batch)
        wins, antes, clears = [], [], []
        for m in self.models:
            out = m(**t)
            wins.append(_sigmoid(out["win_logit"] / max(self.temperature, 1e-3)).numpy())
            antes.append(_sigmoid(out["ante"]).numpy() * 8.0)
            clears.append(_sigmoid(out["clear"]).numpy())
        return np.stack(wins), np.stack(antes), np.stack(clears)

    def predict_features(self, feats: Features) -> float:
        mean, _ = self.predict_batch(feats.as_batch())
        return float(mean[0])

    def score(self, feats: Features) -> float:
        """Target probability (mean - disagreement penalty) plus ante potential."""
        claim = feats.as_batch()
        p, ante, _ = self.predict_full(claim)
        win = float(p.mean(axis=0)[0] - self.penalty * p.std(axis=0)[0])
        potential = float(np.clip(ante.mean(axis=0)[0] / 9.0, 0.0, 1.0))
        return float(np.clip(win + self.shape * potential, 0.0, 1.0))

    # -- the plan's V(state) ----------------------------------------------
    def __call__(
        self,
        state: torch.Tensor | Any,
        ctx: StateContext | None = None,
    ) -> float:
        if isinstance(state, Run):
            if ctx is None:
                ctx = _ctx_from_run(state)
            game = state.game
        else:
            game = state
        return self.score(self.encoder.encode(game, ctx))

    # -- persistence -------------------------------------------------------
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        torch.save(
            {
                "models": [m.state_dict() for m in self.models],
                "config": {
                    "global_dim": self.models[0].global_dim if self.models else 0,
                    "hidden": self.models[0].hidden if self.models else 128,
                    "emb": self.models[0].emb if self.models else 32,
                },
                "penalty": self.penalty,
                "temperature": self.temperature,
                "shape": self.shape,
                "meta": self.meta,
            },
            path,
        )

    @classmethod
    def load(cls, path: str, encoder: StateEncoder | None = None) -> "ValueEnsemble":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        models = [ValueNet(cfg["global_dim"], hidden=cfg["hidden"], emb=cfg["emb"]) for _ in ck["models"]]
        for m, sd in zip(models, ck["models"]):
            m.load_state_dict(sd)
        return cls(models, encoder=encoder, penalty=ck.get("penalty", 0.15),
                   temperature=ck.get("temperature", 1.0),
                   shape=ck.get("shape", 0.25), meta=ck.get("meta", {}))


class HeuristicValue:
    """The plan's no-fortune-teller objective: 1 if cleared + a money bonus."""

    def __init__(self, money_scale: float = 200.0, ante_bonus: float = 0.01) -> None:
        self.money_scale = money_scale
        self.ante_bonus = ante_bonus

    def __call__(self, state: Any, ctx: StateContext | None = None) -> float:
        game = state.game if isinstance(state, Run) else state
        if game.phase.value == "game_over":
            return 0.0
        return 1.0 + min(float(game.dollars), 40.0) / self.money_scale + float(game.ante) * self.ante_bonus


def _ctx_from_run(run: Run) -> StateContext:
    from .features import context_from_run

    return context_from_run(run)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


@dataclass
class TrainReport:
    epochs: int
    train_loss: float
    val_loss: float
    val_brier: float
    val_ece: float
    val_auc: float
    val_accuracy: float
    temperature: float
    n_train: int
    n_val: int
    label_mode: str = ""
    label_ante: int = 0
    val_within_ante_auc: float = float("nan")

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _to_tensors(batch: SampleBatch | dict[str, np.ndarray]) -> dict[str, Tensor]:
    if isinstance(batch, dict):
        return {
            "globals": torch.as_tensor(batch["globals"], dtype=torch.float32),
            "jokers": torch.as_tensor(batch["jokers"], dtype=torch.float32),
            "joker_ids": torch.as_tensor(batch["joker_ids"], dtype=torch.long),
            "joker_mask": torch.as_tensor(batch["joker_mask"], dtype=torch.float32),
            "boss_id": torch.as_tensor(batch["boss_id"], dtype=torch.long),
            "blind_id": torch.as_tensor(batch["blind_id"], dtype=torch.long),
        }
    return {
        "globals": torch.as_tensor(batch.globals, dtype=torch.float32),
        "jokers": torch.as_tensor(batch.jokers, dtype=torch.float32),
        "joker_ids": torch.as_tensor(batch.joker_ids, dtype=torch.long),
        "joker_mask": torch.as_tensor(batch.joker_mask, dtype=torch.float32),
        "boss_id": torch.as_tensor(batch.boss_id, dtype=torch.long),
        "blind_id": torch.as_tensor(batch.blind_id, dtype=torch.long),
    }


def split_by_game(batch: SampleBatch, val_fraction: float = 0.25) -> tuple[SampleBatch, SampleBatch]:
    ids = np.unique(batch.game_id)
    if len(ids) < 2:
        return batch, batch
    rng = np.random.default_rng(0)
    rng.shuffle(ids)
    n_val = max(1, int(round(len(ids) * val_fraction)))
    val_ids = set(ids[:n_val].tolist())
    mask = np.array([g in val_ids for g in batch.game_id])
    return batch.subset(~mask), batch.subset(mask)


def train_value(
    batch: SampleBatch,
    n_models: int = 3,
    epochs: int = 40,
    lr: float = 1e-3,
    batch_size: int = 256,
    seed: int = 0,
    hidden: int = 128,
    emb: int = 32,
    aux_weight: float = 0.2,
    val_fraction: float = 0.25,
    penalty: float = 0.15,
    label_mode: str = "ante",
    label_ante: int = 6,
    rank_coef: float = 0.5,
    verbose: bool = False,
) -> tuple[ValueEnsemble, TrainReport]:
    """Train an ensemble with BCE on ``label`` plus an ante-reached auxiliary head.

    ``rank_coef`` adds a within-ante pairwise ranking loss: two states from the
    same current ante with different labels are pushed apart.  BCE alone is
    minimised by predicting each ante's base rate, which ranks nothing *within*
    an ante -- that is the signal search needs.

    ``label_mode``/``label_ante`` are only recorded in the checkpoint's meta so
    a reader knows what the head predicts; the labels are already in ``batch``.
    """
    if len(batch) == 0:
        raise ValueError("train_value: empty batch")
    train_b, val_b = split_by_game(batch, val_fraction)
    if len(val_b) == 0:
        val_b = train_b
    global_dim = int(batch.globals.shape[1])

    models: list[ValueNet] = []
    ds = _TensorDataset(train_b)
    rng = np.random.default_rng(seed)
    val_losses: list[float] = []
    for mi in range(max(1, n_models)):
        torch.manual_seed(seed + 1000 * mi)
        model = ValueNet(global_dim, hidden=hidden, emb=emb)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        best_val = float("inf")
        for ep in range(epochs):
            model.train()
            order = rng.permutation(len(train_b))
            for start in range(0, len(order), batch_size):
                idx = order[start: start + batch_size]
                mb = ds.take(idx)
                out = model(**mb)
                w = torch.as_tensor(train_b.weight[idx] if train_b.weight is not None
                                    else np.ones(len(idx), np.float32), dtype=torch.float32)
                y = torch.as_tensor(train_b.label[idx], dtype=torch.float32)
                bce = nn.functional.binary_cross_entropy_with_logits(
                    out["win_logit"], y, reduction="none"
                )
                bce = (bce * w).sum() / w.sum().clamp(min=1.0)
                aux = nn.functional.mse_loss(
                    torch.sigmoid(out["ante"]),
                    torch.as_tensor(train_b.ante[idx] / 8.0, dtype=torch.float32),
                )
                clear_target = (train_b.ante[idx] >= 7.5).astype(np.float32)
                aux2 = nn.functional.binary_cross_entropy_with_logits(
                    out["clear"], torch.as_tensor(clear_target, dtype=torch.float32)
                )
                loss = bce + aux_weight * aux + 0.1 * aux2
                if rank_coef > 0 and getattr(train_b, "cur_ante", None) is not None:
                    cur = torch.as_tensor(train_b.cur_ante[idx], dtype=torch.long)
                    rank = _within_ante_rank_loss(out["win_logit"], y, cur)
                    if rank is not None:
                        loss = loss + rank_coef * rank
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            model.eval()
            with torch.no_grad():
                vo = model(**_to_tensors(val_b))
                vl = nn.functional.binary_cross_entropy_with_logits(
                    vo["win_logit"], torch.as_tensor(val_b.label, dtype=torch.float32)
                ).item()
            if vl < best_val:
                best_val = vl
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if verbose and (ep % 10 == 0 or ep == epochs - 1):
                print(f"  model {mi} epoch {ep:3d} val_bce={vl:.4f}")
        model.load_state_dict(best_state)
        models.append(model)
        val_losses.append(best_val)

    ens = ValueEnsemble(
        models, penalty=penalty,
        meta={"label_mode": str(label_mode), "label_ante": int(label_ante)},
    )
    # Fit a temperature on the held-out games so probabilities mean what they say.
    lg = ens.logits(val_b).mean(axis=0)
    temp = fit_temperature(lg, val_b.label)
    ens.temperature = temp
    probs = _sigmoid(lg / temp)
    rep = calibration_report(probs, val_b.label)
    within = float("nan")
    if getattr(val_b, "cur_ante", None) is not None:
        within = within_ante_auc(val_b.label, probs, val_b.cur_ante)
    report = TrainReport(
        epochs=epochs,
        train_loss=float(np.mean(val_losses)),
        val_loss=float(np.mean(val_losses)),
        val_brier=rep["brier"],
        val_ece=rep["ece"],
        val_auc=rep["auc"],
        val_within_ante_auc=within,
        val_accuracy=rep["accuracy"],
        temperature=float(temp),
        n_train=len(train_b),
        n_val=len(val_b),
        label_mode=str(label_mode),
        label_ante=int(label_ante),
    )
    return ens, report


def _within_ante_rank_loss(logits: Tensor, labels: Tensor, antes: Tensor) -> Tensor | None:
    """RankNet-style loss over same-ante pairs with different labels."""
    terms: list[Tensor] = []
    for a in torch.unique(antes):
        mask = antes == a
        s, y = logits[mask], labels[mask]
        pos, neg = s[y > 0.5], s[y <= 0.5]
        if pos.numel() == 0 or neg.numel() == 0:
            continue
        diff = pos.unsqueeze(1) - neg.unsqueeze(0)
        terms.append(nn.functional.softplus(-diff).mean())
    if not terms:
        return None
    return torch.stack(terms).mean()


def within_ante_auc(labels: np.ndarray, scores: np.ndarray, antes: np.ndarray) -> float:
    """Pair-weighted mean AUC of the states at each current ante."""
    labels = np.asarray(labels, float)
    scores = np.asarray(scores, float)
    antes = np.asarray(antes)
    total = 0.0
    acc = 0.0
    for a in np.unique(antes):
        mask = antes == a
        y, s = labels[mask], scores[mask]
        n1 = float(y.sum())
        n0 = float(len(y) - n1)
        if n1 == 0 or n0 == 0:
            continue
        _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
        ranks = np.zeros(len(s), float)
        seen = 0.0
        for k, c in enumerate(counts):
            ranks[inv == k] = seen + (c - 1) / 2.0
            seen += c
        auc = (ranks[y == 1].sum() - n1 * (n1 - 1) / 2.0) / (n1 * n0)
        acc += auc * n1 * n0
        total += n1 * n0
    return float(acc / total) if total else float("nan")


class _TensorDataset:
    def __init__(self, batch: SampleBatch) -> None:
        self.t = _to_tensors(batch)

    def take(self, idx: np.ndarray) -> dict[str, Tensor]:
        it = torch.as_tensor(idx, dtype=torch.long)
        return {k: v[it] for k, v in self.t.items()}


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Pick the temperature that minimises BCE on held-out data (grid search)."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if logits.size == 0:
        return 1.0
    best_t, best_loss = 1.0, float("inf")
    for t in np.concatenate([np.linspace(0.25, 1.0, 16), np.linspace(1.1, 4.0, 30)]):
        p = np.clip(_sigmoid(logits / t), 1e-7, 1 - 1e-7)
        loss = -np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p))
        if loss < best_loss:
            best_loss, best_t = loss, float(t)
    return best_t


def calibration_report(probs: np.ndarray, labels: np.ndarray, bins: int = 10) -> dict[str, Any]:
    """Brier, ECE, MCE, accuracy, AUC and a reliability table."""
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if p.size == 0:
        return {"brier": 0.0, "ece": 0.0, "mce": 0.0, "accuracy": 0.0, "auc": 0.5,
                "n": 0, "reliability": []}
    brier = float(np.mean((p - y) ** 2))
    acc = float(np.mean((p >= 0.5) == (y >= 0.5)))
    edges = np.linspace(0.0, 1.0, bins + 1)
    table = []
    ece, mce = 0.0, 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p < hi if i < bins - 1 else p <= hi)
        if not m.any():
            table.append({"bin": (float(lo), float(hi)), "n": 0, "conf": 0.0, "acc": 0.0})
            continue
        conf = float(p[m].mean())
        actual = float(y[m].mean())
        frac = float(m.mean())
        gap = abs(conf - actual)
        ece += frac * gap
        mce = max(mce, gap)
        table.append({"bin": (float(lo), float(hi)), "n": int(m.sum()),
                      "conf": conf, "acc": actual})
    return {
        "brier": brier,
        "ece": float(ece),
        "mce": float(mce),
        "accuracy": acc,
        "auc": _auc(p, y),
        "n": int(p.size),
        "reliability": table,
    }


def _auc(p: np.ndarray, y: np.ndarray) -> float:
    pos = y >= 0.5
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(p)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(p) + 1)
    # Midrank for ties.
    _, inv, counts = np.unique(p, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / counts)[inv]
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


__all__ = [
    "D_GLOBAL_ENGINE",
    "D_JOKER",
    "HeuristicValue",
    "SampleBatch",
    "TrainReport",
    "ValueEnsemble",
    "ValueNet",
    "calibration_report",
    "empty_batch",
    "fit_temperature",
    "split_by_game",
    "train_value",
]
