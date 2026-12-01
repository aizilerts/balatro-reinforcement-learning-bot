"""Masked PPO for the shopper, plus the lookahead behaviour-cloning term.

The repo's baseline is a large hierarchical MaskablePPO over the raw engine
action space.  The shopper here is deliberately much smaller: one flat masked
categorical over :data:`rl_upgrade.shopper.ACTION_DIM` actions, fed by
:class:`~rl_upgrade.shopper.ShopFeatures`.  Everything is in this file so the
training loop has no SB3 dependency (SB3 is not installed in this venv).

The reward is win/loss (plus potential-based shaping from :class:`ShopEnv`),
and ``lookahead_targets`` adds the plan's "try before you buy" signal: a
cross-entropy term toward the action whose resulting state the fortune teller
grades highest.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from .features import NUM_JOKER_IDS
from .shopper import (
    ACTION_DIM,
    A_CONTINUE,
    A_SKIP,
    OBS_DIM,
    ShopEnv,
    action_mask,
    identity_columns,
    legal_actions_indexed,
)


@dataclass
class PPOConfig:
    rollout_steps: int = 512
    total_steps: int = 8192
    epochs: int = 4
    minibatch: int = 128
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    ent_coef: float = 0.02
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    seed: int = 0
    bc_coef: float = 0.5
    bc_coef_final: float | None = None  # anneal the BC anchor to this by the last step
    bc_pretrain_epochs: int = 8   # fit the behaviour-cloning set before PPO
    lr_final_frac: float = 0.1    # linear decay to lr * this by the last step
    device: str = "cpu"
    id_emb: int = 8               # width of the joker-id embedding


class ShopPolicyNet(nn.Module):
    """Masked categorical over shop actions.

    The numeric observation feeds the trunk directly; the joker-id columns are
    embedded instead, so identity costs one lookup rather than 150 mostly-zero
    inputs per slot.
    """

    def __init__(self, obs_dim: int = OBS_DIM, n_actions: int = ACTION_DIM,
                 hidden: int = 128, id_emb: int = 8) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.id_emb_dim = id_emb
        cols = torch.as_tensor(identity_columns(), dtype=torch.long)
        keep = torch.ones(obs_dim, dtype=torch.bool)
        keep[cols] = False
        self.register_buffer("id_cols", cols, persistent=False)
        self.register_buffer("keep_cols", keep, persistent=False)
        self.id_table = nn.Embedding(NUM_JOKER_IDS, id_emb, padding_idx=0)
        width = int(keep.sum()) + len(cols) * id_emb
        self.trunk = nn.Sequential(
            nn.Linear(width, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.pi = nn.Linear(hidden, n_actions)
        self.value = nn.Linear(hidden, 1)

    def forward(self, obs: Tensor, mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        ids = obs.index_select(1, self.id_cols).long().clamp_(0, NUM_JOKER_IDS - 1)
        emb = self.id_table(ids).flatten(1)
        x = torch.cat([obs[:, self.keep_cols], emb], dim=1)
        h = self.trunk(x)
        logits = self.pi(h)
        if mask is not None:
            logits = logits.masked_fill(~mask.bool(), -1e9)
            empty = ~mask.bool().any(dim=-1, keepdim=True)
            logits = torch.where(empty, torch.zeros_like(logits), logits)
        return logits, self.value(h).squeeze(-1)

    def act(self, obs: np.ndarray, mask: np.ndarray, greedy: bool = False) -> tuple[int, float, float]:
        with torch.no_grad():
            o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            m = torch.as_tensor(mask, dtype=torch.bool).unsqueeze(0)
            logits, value = self(o, m)
            dist = Categorical(logits=logits)
            a = int(logits.argmax(dim=-1).item()) if greedy else int(dist.sample().item())
            return a, float(dist.log_prob(torch.tensor([a])).item()), float(value.item())


@dataclass
class _Rollout:
    obs: list[np.ndarray] = field(default_factory=list)
    mask: list[np.ndarray] = field(default_factory=list)
    action: list[int] = field(default_factory=list)
    logp: list[float] = field(default_factory=list)
    reward: list[float] = field(default_factory=list)
    done: list[bool] = field(default_factory=list)
    value: list[float] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.obs)


def _gae(roll: _Rollout, last_value: float, cfg: PPOConfig) -> tuple[np.ndarray, np.ndarray]:
    n = len(roll)
    adv = np.zeros(n, dtype=np.float32)
    ret = np.zeros(n, dtype=np.float32)
    gae = 0.0
    for t in reversed(range(n)):
        nonterminal = 0.0 if roll.done[t] else 1.0
        next_v = last_value if t == n - 1 else roll.value[t + 1]
        delta = roll.reward[t] + cfg.gamma * next_v * nonterminal - roll.value[t]
        gae = delta + cfg.gamma * cfg.lam * nonterminal * gae
        adv[t] = gae
        ret[t] = gae + roll.value[t]
    return adv, ret


def collect_rollout(
    policy: ShopPolicyNet,
    env: ShopEnv,
    seed: int | str | None,
    n_steps: int,
) -> tuple[_Rollout, dict[str, Any]]:
    roll = _Rollout()
    obs, mask = env.reset(seed)
    stats = {"wins": 0, "games": 0, "antes": []}
    for _ in range(n_steps):
        a, logp, v = policy.act(obs, mask, greedy=False)
        nobs, nmask, r, done, info = env.step(a)
        roll.obs.append(obs)
        roll.mask.append(mask)
        roll.action.append(a)
        roll.logp.append(logp)
        roll.reward.append(r)
        roll.done.append(done)
        roll.value.append(v)
        obs, mask = nobs, nmask
        if done:
            stats["games"] += 1
            stats["wins"] += int(bool(info.get("won")))
            stats["antes"].append(int(info.get("ante", env.run.ante if env.run else 1)))
            obs, mask = env.reset()
    with torch.no_grad():
        _, last_v = policy(
            torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0),
            torch.as_tensor(mask, dtype=torch.bool).unsqueeze(0),
        )
    return roll, {**stats, "last_value": float(last_v.item())}


def train_shop_ppo(
    env: ShopEnv,
    cfg: PPOConfig | None = None,
    seed_prefix: str = "SHOP",
    bc_samples: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    verbose: bool = True,
    policy: ShopPolicyNet | None = None,
    on_rollout: Callable[[int, int, ShopPolicyNet, dict[str, Any]], bool | None] | None = None,
) -> tuple[ShopPolicyNet, list[dict[str, Any]]]:
    """PPO on :class:`ShopEnv`; ``bc_samples`` are (obs, mask, target) labels.

    Pass ``policy`` to continue training an existing net (its BC pretraining is
    skipped).  ``on_rollout(rollout_id, steps_done, policy, record)`` is called
    after every update; returning ``False`` stops training (used for periodic
    validation + ratcheting).
    """
    cfg = cfg or PPOConfig()
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    fresh = policy is None
    policy = policy if policy is not None else ShopPolicyNet(id_emb=cfg.id_emb).to(cfg.device)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)

    # Start from the demonstrated actions.  From scratch, 2,000 steps learned
    # to open boosters and leave the shop without ever buying a joker; a short
    # supervised fit gives PPO a sane prior to improve on.
    if fresh and bc_samples is not None and cfg.bc_pretrain_epochs > 0 and len(bc_samples[2]):
        b_obs = torch.as_tensor(bc_samples[0], dtype=torch.float32)
        b_mask = torch.as_tensor(bc_samples[1], dtype=torch.bool)
        b_target = torch.as_tensor(bc_samples[2], dtype=torch.long)
        for _ in range(cfg.bc_pretrain_epochs):
            order = rng.permutation(len(b_target))
            for start in range(0, len(order), cfg.minibatch):
                bidx = torch.as_tensor(order[start: start + cfg.minibatch], dtype=torch.long)
                b_logits, _ = policy(b_obs[bidx], b_mask[bidx])
                bc_loss = nn.functional.cross_entropy(b_logits, b_target[bidx])
                opt.zero_grad()
                bc_loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
                opt.step()

    history: list[dict[str, Any]] = []
    rollout_id = 0
    steps_done = 0
    t0 = time.perf_counter()

    while steps_done < cfg.total_steps:
        rollout_id += 1
        roll, stats = collect_rollout(
            policy, env, f"{seed_prefix}_{rollout_id}", cfg.rollout_steps
        )
        steps_done += len(roll)
        frac = min(1.0, steps_done / max(cfg.total_steps, 1))
        lr_now = cfg.lr * (1.0 - frac + cfg.lr_final_frac * frac)
        for group in opt.param_groups:
            group["lr"] = lr_now
        bc_now = cfg.bc_coef
        if cfg.bc_coef_final is not None:
            bc_now = cfg.bc_coef + (cfg.bc_coef_final - cfg.bc_coef) * frac
        adv, ret = _gae(roll, stats["last_value"], cfg)
        if len(adv) > 1:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        obs = torch.as_tensor(np.stack(roll.obs), dtype=torch.float32)
        masks = torch.as_tensor(np.stack(roll.mask), dtype=torch.bool)
        actions = torch.as_tensor(roll.action, dtype=torch.long)
        old_logp = torch.as_tensor(roll.logp, dtype=torch.float32)
        adv_t = torch.as_tensor(adv, dtype=torch.float32)
        ret_t = torch.as_tensor(ret, dtype=torch.float32)

        n = len(roll)
        losses = []
        for _ in range(cfg.epochs):
            order = rng.permutation(n)
            for start in range(0, n, cfg.minibatch):
                idx = order[start: start + cfg.minibatch]
                it = torch.as_tensor(idx, dtype=torch.long)
                logits, values = policy(obs[it], masks[it])
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(actions[it])
                ratio = torch.exp(new_logp - old_logp[it])
                s1 = ratio * adv_t[it]
                s2 = torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv_t[it]
                pi_loss = -torch.min(s1, s2).mean()
                v_loss = 0.5 * ((values - ret_t[it]) ** 2).mean()
                ent = dist.entropy().mean()
                loss = pi_loss + cfg.vf_coef * v_loss - cfg.ent_coef * ent

                if bc_samples is not None and bc_now > 0:
                    b_obs, b_mask, b_target = bc_samples
                    bidx = rng.integers(0, len(b_target), size=min(len(idx), len(b_target)))
                    bit = torch.as_tensor(bidx, dtype=torch.long)
                    b_logits, _ = policy(
                        torch.as_tensor(b_obs[bit], dtype=torch.float32),
                        torch.as_tensor(b_mask[bit], dtype=torch.bool),
                    )
                    loss = loss + bc_now * nn.functional.cross_entropy(
                        b_logits, torch.as_tensor(b_target[bit], dtype=torch.long)
                    )

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
                opt.step()
                losses.append(float(loss.item()))

        rec = {
            "rollout": rollout_id,
            "steps": steps_done,
            "games": stats["games"],
            "wins": stats["wins"],
            "loss": float(np.mean(losses)) if losses else 0.0,
            "lr": lr_now,
            "bc": bc_now,
            "sps": int(steps_done / max(time.perf_counter() - t0, 1e-6)),
        }
        history.append(rec)
        if verbose:
            print(
                f"[shopper {rollout_id:3d}] steps={steps_done:6d} games={stats['games']:3d} "
                f"wins={stats['wins']:2d} loss={rec['loss']:.3f} sps={rec['sps']} "
                f"bc={bc_now:.3f}",
                flush=True,
            )
        if on_rollout is not None and on_rollout(rollout_id, steps_done, policy, rec) is False:
            break
    return policy, history


# ---------------------------------------------------------------------------
# Behaviour cloning sets
# ---------------------------------------------------------------------------


def concat_bc(
    a: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    b: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Concatenate two (obs, mask, target) sets, ignoring empty ones."""
    parts = [p for p in (a, b) if p is not None and len(p[2])]
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    return tuple(np.concatenate([p[i] for p in parts]) for i in range(3))  # type: ignore[return-value]


def _expert_index(run: Any, expert: Any) -> int | None:
    """Which legal action index reproduces the scripted shopper's choice?

    The scripted shopper applies its action to the run instead of returning it,
    so replay each legal action on a clone and match the resulting state hash.
    """
    from .shopper import legal_actions_indexed

    acts = legal_actions_indexed(run)
    if not acts:
        return None
    branch = run.clone()
    phase = branch.phase
    try:
        if phase == "blind_select":
            expert.select_blind(branch)
        elif phase == "shop":
            expert.shop_action(branch)
        elif phase == "pack_opening":
            expert.pack_action(branch)
        else:
            return None
    except Exception:
        return None
    target = branch.game.state_hash()
    for idx, action in acts.items():
        probe = run.clone()
        try:
            probe.step(action)
        except Exception:
            continue
        if probe.game.state_hash() == target:
            return int(idx)
    return None


def heuristic_bc_dataset(
    n_games: int = 6,
    seed_prefix: str = "EXPERT",
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Behaviour-clone the scripted shopper: (obs, mask, action index) triples.

    This is the prior the PPO policy is initialised from: buy jokers and
    planets, keep a reserve, open packs, leave.  Collected in the same feature
    and action space PPO uses, so the labels are directly trainable.
    """
    from .player import GreedyScorePlayer
    from .shopper import HeuristicShopper, ShopEnv

    expert = HeuristicShopper()
    obs_l: list[np.ndarray] = []
    mask_l: list[np.ndarray] = []
    tgt_l: list[int] = []
    for g in range(max(1, n_games)):
        env = ShopEnv(GreedyScorePlayer(), value=None, seed=seed + g)
        obs, mask = env.reset(f"{seed_prefix}_{g}")
        steps = 0
        while not env.run.done and steps < 200:
            idx = _expert_index(env.run, expert)
            if idx is None:
                break
            obs_l.append(obs)
            mask_l.append(mask)
            tgt_l.append(idx)
            obs, mask, _, done, _ = env.step(idx)
            steps += 1
            if done:
                break
    if not tgt_l:
        return (np.zeros((0, OBS_DIM), np.float32),
                np.zeros((0, ACTION_DIM), bool),
                np.zeros((0,), np.int64))
    return (np.stack(obs_l).astype(np.float32),
            np.stack(mask_l).astype(bool),
            np.asarray(tgt_l, dtype=np.int64))


# ---------------------------------------------------------------------------
# Lookahead labels
# ---------------------------------------------------------------------------


def lookahead_dataset(
    make_env: Callable[[], ShopEnv],
    value: Any,
    player: Any,
    n_games: int = 4,
    top_k: int = 4,
    seed_prefix: str = "LOOK",
    verbose: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run games and label each shop decision with its lookahead-best action."""
    from .shopper import lookahead_scores

    obs_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    target_list: list[int] = []
    for g in range(n_games):
        env = make_env()
        obs, mask = env.reset(f"{seed_prefix}_{g}")
        stalls = 0
        while not env.run.done and stalls < 400:
            scores = lookahead_scores(env.run, value, player, top_k=top_k)
            if scores:
                obs_list.append(obs)
                mask_list.append(mask)
                target_list.append(int(scores[0][0]))
            # Move on with the best lookahead action when we have one,
            # otherwise with the current policy's most likely legal action.
            if scores:
                idx = int(scores[0][0])
            else:
                legal = np.nonzero(mask)[0]
                idx = int(legal[0]) if len(legal) else A_CONTINUE
            obs, mask, _, done, _ = env.step(idx)
            if done:
                break
            stalls += 1
        if verbose:
            print(f"  lookahead game {g}: ante {env.run.ante} won={env.run.won}")
    if not target_list:
        return (np.zeros((0, OBS_DIM), np.float32), np.zeros((0, ACTION_DIM), bool),
                np.zeros((0,), np.int64))
    return (np.stack(obs_list).astype(np.float32), np.stack(mask_list).astype(bool),
            np.asarray(target_list, dtype=np.int64))


class ShopPolicyAgent:
    """Adapter: a trained :class:`ShopPolicyNet` acting as a shopper."""

    def __init__(self, policy: ShopPolicyNet, greedy: bool = True, use_identity: bool = True) -> None:
        self.policy = policy
        self.greedy = greedy
        self.use_identity = use_identity

    def _choose(self, run: Any) -> int:
        from .shopper import ShopFeatures, identity_columns

        feats = ShopFeatures()
        obs = feats.encode(run, legal_actions_indexed(run))
        if not self.use_identity:
            obs[identity_columns()] = 0.0
        mask = action_mask(run)
        a, _, _ = self.policy.act(obs, mask, greedy=self.greedy)
        return int(a)

    def _apply(self, run: Any) -> None:
        idx = self._choose(run)
        acts = legal_actions_indexed(run)
        action = acts.get(idx) or acts.get(A_CONTINUE) or acts.get(A_SKIP)
        if action is None:
            for a in run.legal():
                action = a
                break
        if action is not None:
            run.step(action)

    def select_blind(self, run: Any) -> None:
        self._apply(run)

    def shop_action(self, run: Any) -> None:
        self._apply(run)

    def pack_action(self, run: Any) -> None:
        self._apply(run)


__all__ = [
    "PPOConfig",
    "ShopPolicyAgent",
    "ShopPolicyNet",
    "collect_rollout",
    "lookahead_dataset",
    "train_shop_ppo",
]
