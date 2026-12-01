"""Scaled Elite-BC + Offline Critic Pretraining + SubprocVecEnv MaskablePPO (PR 3).

Pipeline Stages:
1. Stage 3A: Diverse trajectory collection across 6 archetype shoppers on TRAIN_SEEDS
   using GreedyScorePlayer(use_tarots=True), topped up with late-ante (Ante 7-8)
   branching rollouts to harvest real wins into the archive and dataset.
   - Elite Soft BC on coherent high-performing trajectories (heuristic & tarot_enhance
     with Ante >= 4, plus any winning run from any archetype), label_smoothing=0.08.
   - Offline Critic pretraining with unshared feature extractor (share_features_extractor=False)
     using exact return-to-go (gamma=0.998) on coherent and late-game rollouts.
2. Stage 3B: Windows-safe SubprocVecEnv MaskablePPO with:
   - Rollout buffer 4,096 (n_steps=512, n_envs=8), batch_size=512
   - Cosine LR schedule 1.5e-4 -> 3e-5
   - Linear ent_coef schedule 0.02 -> 0.006
   - p_archive linear annealing 0.25 -> 0.10 over 2nd half
   - Resuming, periodic gating on fixed VAL_SEEDS, and live PPO metric logging.
"""

from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import copy
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "rl_upgrade") not in sys.path:
    sys.path.insert(0, str(_ROOT / "rl_upgrade"))
from typing import Any, Callable, Sequence

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

from jackdaw.core.game import IllegalActionError
from jackdaw.engine.actions import (
    Action,
    BuyAndUse,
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
from rl_upgrade.evaluate import TEST_SEEDS, TRAIN_SEEDS, VAL_SEEDS
from rl_upgrade.player import GreedyScorePlayer, SearchPlayer, use_planets, use_tarots_in_hand
from rl_upgrade.shopper import HeuristicShopper
from rl_upgrade.sim import Run

from rl_simple.archetype_shoppers import ARCHETYPES, get_shopper
from rl_simple.archive import CheckpointArchive, CheckpointRecord
from rl_simple.shop_features_v2 import OBS_DIM_V2, ShopFeaturesV2, ShopObsExtractorV2, expand_and_load_v25, _is_blue_seal
from rl_simple.shop_gym_v2 import (
    A_BUY,
    A_BUY_AND_USE,
    A_CONTINUE,
    A_OPEN,
    A_PICK,
    A_REROLL,
    A_SELL_CONS,
    A_SELL_JOKER,
    A_SKIP,
    A_USE,
    A_VOUCHER,
    A_REPLACE_SHOP,
    A_REPLACE_PACK,
    ReplaceJokerPack,
    ACTION_DIM_V2,
    POLICY_PHASES,
    BalatroShopEnvV2,
    _ClearingPlayer,
    action_mask_v2,
    legal_actions_indexed_v2,
)


# ---------------------------------------------------------------------------
# Configuration Dataclass
# ---------------------------------------------------------------------------

@dataclass
class ShopV2Config:
    # Stage 3A: Collection & BC
    bc_games_per_archetype: int = 800   # 3 * 800 = 2400 total games (heuristic, tarot_enhance, econ_xmult)
    bc_epochs: int = 20
    bc_lr: float = 3e-4
    bc_batch: int = 256
    bc_label_smoothing: float = 0.08
    bc_val_entropy_target: float = 0.55
    # Stage 3A: Critic Offline Pretraining
    critic_epochs: int = 20
    critic_lr: float = 5e-4
    critic_batch: int = 256
    share_features_extractor: bool = False
    topup_late_ante: bool = False
    actor_init_path: str = ""
    actor_warmup_rollouts: int = 4
    warm_start_from: str = "rl_simple/runs/shop_v2_2m/last.zip"
    # Stage 3B: PPO (Step 3 3M pure on-policy continuation)
    total_steps: int = 3_000_000
    n_envs: int = 8
    n_steps: int = 1024
    batch_size: int = 512
    n_epochs: int = 4
    gamma: float = 0.998
    gae_lambda: float = 0.97
    lr_start: float = 8e-5
    lr_end: float = 1.5e-5
    ent_start: float = 0.015
    ent_end: float = 0.004
    clip_range: float = 0.2
    target_kl: float = 0.025
    p_archive_start: float = 0.00
    p_archive_end: float = 0.00
    win_bonus: float = 6.0
    use_10k_seeds: bool = True
    use_20k_seeds: bool = True
    use_40k_seeds: bool = True
    # Paths & Checkpointing
    archive_path: str = "rl_simple/runs/harvest_pr1/harvest_archive_v4.json.gz"
    dataset_path: str = "rl_simple/runs/shop_v2_5m/shop_v2_dataset.npz"
    out_dir: str = "rl_simple/runs/shop_v2_5m"
    # Gating & Evaluation
    eval_every: int = 250_000
    eval_games: int = 100
    resume: bool = False
    eval_test: bool = False
    seed: int = 42


def make_train2_seeds(n: int = 10_000) -> list[str]:
    """Generate 10,000 deterministic seed strings (TRAIN2_00000..TRAIN2_09999).
    
    Strictly asserts zero overlap with TRAIN_SEEDS, VAL_SEEDS, and TEST_SEEDS.
    """
    seeds = [f"TRAIN2_{i:05d}" for i in range(n)]
    s_set = set(seeds)
    assert len(s_set & set(TRAIN_SEEDS)) == 0, "Overlap with legacy TRAIN_SEEDS detected!"
    assert len(s_set & set(VAL_SEEDS)) == 0, "Overlap with VAL_SEEDS detected!"
    assert len(s_set & set(TEST_SEEDS)) == 0, "Overlap with TEST_SEEDS detected!"
    return seeds


def make_train3_seeds(n: int = 20_000) -> list[str]:
    """Generate 20,000 deterministic seed strings (TRAIN3_00000..TRAIN3_19999).
    
    Strictly asserts zero overlap with TRAIN_SEEDS, VAL_SEEDS, TEST_SEEDS, and TRAIN2_SEEDS.
    """
    seeds = [f"TRAIN3_{i:05d}" for i in range(n)]
    s_set = set(seeds)
    assert len(s_set & set(TRAIN_SEEDS)) == 0, "Overlap with legacy TRAIN_SEEDS detected!"
    assert len(s_set & set(VAL_SEEDS)) == 0, "Overlap with VAL_SEEDS detected!"
    assert len(s_set & set(TEST_SEEDS)) == 0, "Overlap with TEST_SEEDS detected!"
    train2_sample = {f"TRAIN2_{i:05d}" for i in range(10_000)}
    assert len(s_set & train2_sample) == 0, "Overlap with TRAIN2_SEEDS detected!"
    return seeds


def make_train4_seeds(n: int = 40_000) -> list[str]:
    """Generate 40,000 deterministic seed strings (TRAIN4_00000..TRAIN4_39999).
    
    Strictly asserts zero overlap with TRAIN_SEEDS, VAL_SEEDS, TEST_SEEDS, TRAIN2_SEEDS, and TRAIN3_SEEDS.
    """
    seeds = [f"TRAIN4_{i:05d}" for i in range(n)]
    s_set = set(seeds)
    assert len(s_set & set(TRAIN_SEEDS)) == 0, "Overlap with legacy TRAIN_SEEDS detected!"
    assert len(s_set & set(VAL_SEEDS)) == 0, "Overlap with VAL_SEEDS detected!"
    assert len(s_set & set(TEST_SEEDS)) == 0, "Overlap with TEST_SEEDS detected!"
    train2_sample = {f"TRAIN2_{i:05d}" for i in range(10_000)}
    assert len(s_set & train2_sample) == 0, "Overlap with TRAIN2_SEEDS detected!"
    train3_sample = {f"TRAIN3_{i:05d}" for i in range(20_000)}
    assert len(s_set & train3_sample) == 0, "Overlap with TRAIN3_SEEDS detected!"
    return seeds


def make_val2_seeds(n: int = 300) -> list[str]:
    """Generate 300 deterministic seed strings (VAL2_0000..VAL2_0299).
    
    Strictly asserts zero overlap with TRAIN*, VAL*, and TEST* pools.
    """
    seeds = [f"VAL2_{i:04d}" for i in range(n)]
    s_set = set(seeds)
    assert len(s_set & set(TRAIN_SEEDS)) == 0, "Overlap with legacy TRAIN_SEEDS detected!"
    assert len(s_set & set(VAL_SEEDS)) == 0, "Overlap with VAL_SEEDS detected!"
    assert len(s_set & set(TEST_SEEDS)) == 0, "Overlap with TEST_SEEDS detected!"
    train2_sample = {f"TRAIN2_{i:05d}" for i in range(10_000)}
    assert len(s_set & train2_sample) == 0, "Overlap with TRAIN2_SEEDS detected!"
    train3_sample = {f"TRAIN3_{i:05d}" for i in range(20_000)}
    assert len(s_set & train3_sample) == 0, "Overlap with TRAIN3_SEEDS detected!"
    train4_sample = {f"TRAIN4_{i:05d}" for i in range(40_000)}
    assert len(s_set & train4_sample) == 0, "Overlap with TRAIN4_SEEDS detected!"
    return seeds


VAL2_SEEDS = make_val2_seeds(300)


# ---------------------------------------------------------------------------
# Action Indexer Helper
# ---------------------------------------------------------------------------

def index_of_action_v2(acts: dict[int, Action], action: Action | None) -> int | None:
    """Robustly map an executed Action instance to a flat action index in acts."""
    if action is None:
        return None
    # 1. Identity or exact equality
    for idx, cand in acts.items():
        if cand is action or cand == action:
            return idx

    # 2. Match by type and slot attributes
    if isinstance(action, BuyCard):
        idx = A_BUY + action.shop_index
        if idx in acts:
            return idx
        idx_bu = A_BUY_AND_USE + action.shop_index
        if idx_bu in acts:
            return idx_bu
    elif isinstance(action, BuyAndUse):
        idx_bu = A_BUY_AND_USE + action.shop_index
        if idx_bu in acts:
            return idx_bu
        idx_b = A_BUY + action.shop_index
        if idx_b in acts:
            return idx_b
    elif isinstance(action, SellCard):
        if action.area == "jokers":
            idx = A_SELL_JOKER + action.card_index
            if idx in acts:
                return idx
        elif action.area == "consumables":
            idx = A_SELL_CONS + action.card_index
            if idx in acts:
                return idx
    elif isinstance(action, OpenBooster):
        idx = A_OPEN + action.card_index
        if idx in acts:
            return idx
    elif isinstance(action, PickPackCard):
        idx = A_PICK + action.card_index
        if idx in acts:
            return idx
    elif isinstance(action, Reroll) and A_REROLL in acts:
        return A_REROLL
    elif isinstance(action, (NextRound, SelectBlind)) and A_CONTINUE in acts:
        return A_CONTINUE
    elif isinstance(action, (SkipBlind, SkipPack)) and A_SKIP in acts:
        return A_SKIP
    elif isinstance(action, RedeemVoucher):
        idx = A_VOUCHER + action.card_index
        if idx in acts:
            return idx
    elif isinstance(action, UseConsumable):
        idx = A_USE + action.card_index
        if idx in acts:
            return idx
    elif hasattr(action, "victim_index") and hasattr(action, "shop_index"):
        idx = A_REPLACE_SHOP + action.shop_index
        if idx in acts:
            return idx
    elif hasattr(action, "victim_index") and hasattr(action, "card_index"):
        idx = A_REPLACE_PACK + action.card_index
        if idx in acts:
            return idx
    return None


class _LegalCachedRun:
    """Intercepts action execution during collection to record chosen action."""
    def __init__(self, run: Run) -> None:
        self.run = run
        self.action: Action | None = None
        self._cached_legal: list[Action] | None = None

    def legal(self) -> list[Action]:
        if self._cached_legal is None:
            self._cached_legal = list(self.run.legal())
        return self._cached_legal

    def step(self, act: Action) -> None:
        self.action = act
        self._cached_legal = None
        return self.run.step(act)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.run, name)


# ---------------------------------------------------------------------------
# Stage 3A: Diverse Dataset Collection & Late-Ante Top Up
# ---------------------------------------------------------------------------

@dataclass
class ShopV2TransitionDataset:
    obs: np.ndarray             # (N, OBS_DIM_V2) float32
    masks: np.ndarray           # (N, ACTION_DIM_V2) bool
    actions: np.ndarray         # (N,) int64
    rewards: np.ndarray         # (N,) float32
    dones: np.ndarray           # (N,) bool
    episode_ids: np.ndarray     # (N,) int64
    episode_returns: np.ndarray # (N,) float32
    antes_reached: np.ndarray   # (N,) int32
    wons: np.ndarray            # (N,) bool
    archetypes: np.ndarray | None = None # (N,) str

    def __len__(self) -> int:
        return int(self.actions.shape[0])

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = dict(
            obs=self.obs,
            masks=self.masks,
            actions=self.actions,
            rewards=self.rewards,
            dones=self.dones,
            episode_ids=self.episode_ids,
            episode_returns=self.episode_returns,
            antes_reached=self.antes_reached,
            wons=self.wons,
        )
        if self.archetypes is not None:
            data["archetypes"] = np.asarray(self.archetypes, dtype=object)
        np.savez_compressed(p, **data)

    @classmethod
    def load(cls, path: str | Path) -> ShopV2TransitionDataset:
        with np.load(Path(path), allow_pickle=True) as d:
            archetypes = d["archetypes"] if "archetypes" in d else None
            ep_ids = d["episode_ids"].astype(np.int64)
            if archetypes is None:
                # Infer from episode_ids (350 games per archetype in ARCHETYPES order)
                arch_map = ["heuristic", "scaling_first", "planet_max", "econ_interest", "tarot_enhance", "random_param"]
                archetypes = np.array([arch_map[min(len(arch_map) - 1, int(ep // 350))] for ep in ep_ids], dtype=object)
            masks = d["masks"].astype(bool)
            if masks.shape[1] < ACTION_DIM_V2:
                pad_w = ((0, 0), (0, ACTION_DIM_V2 - masks.shape[1]))
                masks = np.pad(masks, pad_w, mode="constant", constant_values=False)
            return cls(
                obs=d["obs"].astype(np.float32),
                masks=masks,
                actions=d["actions"].astype(np.int64),
                rewards=d["rewards"].astype(np.float32),
                dones=d["dones"].astype(bool),
                episode_ids=ep_ids,
                episode_returns=d["episode_returns"].astype(np.float32),
                antes_reached=d["antes_reached"].astype(np.int32),
                wons=d["wons"].astype(bool),
                archetypes=archetypes,
            )

    def merge(self, other: ShopV2TransitionDataset) -> ShopV2TransitionDataset:
        if len(other) == 0:
            return self
        if len(self) == 0:
            return other
        base_max_ep = int(np.max(self.episode_ids)) if len(self.episode_ids) > 0 else 0
        unique_other_eps = list(dict.fromkeys(other.episode_ids))
        ep_map = {old: base_max_ep + 1 + i for i, old in enumerate(unique_other_eps)}
        remapped_ep_ids = np.array([ep_map[ep] for ep in other.episode_ids], dtype=np.int64)

        self_archs = self.archetypes if self.archetypes is not None else np.array(["unknown"] * len(self), dtype=object)
        other_archs = other.archetypes if other.archetypes is not None else np.array(["unknown"] * len(other), dtype=object)

        m_self = self.masks
        m_other = other.masks
        if m_self.shape[1] < m_other.shape[1]:
            m_self = np.pad(m_self, ((0, 0), (0, m_other.shape[1] - m_self.shape[1])), mode="constant", constant_values=False)
        elif m_other.shape[1] < m_self.shape[1]:
            m_other = np.pad(m_other, ((0, 0), (0, m_self.shape[1] - m_other.shape[1])), mode="constant", constant_values=False)

        return ShopV2TransitionDataset(
            obs=np.concatenate([self.obs, other.obs]),
            masks=np.concatenate([m_self, m_other]),
            actions=np.concatenate([self.actions, other.actions]),
            rewards=np.concatenate([self.rewards, other.rewards]),
            dones=np.concatenate([self.dones, other.dones]),
            episode_ids=np.concatenate([self.episode_ids, remapped_ep_ids]),
            episode_returns=np.concatenate([self.episode_returns, other.episode_returns]),
            antes_reached=np.concatenate([self.antes_reached, other.antes_reached]),
            wons=np.concatenate([self.wons, other.wons]),
            archetypes=np.concatenate([self_archs, other_archs]),
        )


def top_up_late_ante_archive(
    archive_path: str | Path,
    target_a7: int = 100,
    num_a6_sample: int = 40,
) -> tuple[int, int, int, dict[str, list[Any]]]:
    """Branch rollouts from Ante 6 archive snapshots to harvest Ante 7/8 states and winning trajectories."""
    archive_p = Path(archive_path)
    if not archive_p.exists():
        return 0, 0, 0, {}

    archive = CheckpointArchive.load(archive_p, max_per_ante=400)
    current_a7 = len(archive._by_ante.get(7, []))
    a6_recs = archive._by_ante.get(6, [])
    if not a6_recs:
        print("[Archive Top-Up] No Ante 6 records found to branch from.")
        return 0, 0, 0, {}

    print(f"[Archive Top-Up] Current Ante 7 states: {current_a7}. Branching from {min(num_a6_sample, len(a6_recs))} Ante 6 states...")
    rng = random.Random(42)
    selected_a6 = list(a6_recs)
    rng.shuffle(selected_a6)
    selected_a6 = selected_a6[:num_a6_sample]

    branch_shoppers = ["heuristic", "tarot_enhance", "scaling_first", "planet_max"]
    features = ShopFeaturesV2()
    player = _ClearingPlayer(GreedyScorePlayer(order_jokers=True, use_tarots=True, quick=True))

    new_a7 = 0
    new_a8 = 0
    new_wins = 0

    trans_obs: list[np.ndarray] = []
    trans_masks: list[np.ndarray] = []
    trans_acts: list[int] = []
    trans_rews: list[float] = []
    trans_dones: list[bool] = []
    trans_ep_ids: list[int] = []
    trans_ep_rets: list[float] = []
    trans_antes: list[int] = []
    trans_wons: list[bool] = []
    trans_archs: list[str] = []

    ep_id = 9000
    t0 = time.perf_counter()

    for rec in selected_a6:
        for arch_name in branch_shoppers:
            run = archive.restore(rec)
            shopper = get_shopper(arch_name)
            visited_shops: set[tuple[int, int]] = set()

            ep_obs: list[np.ndarray] = []
            ep_masks: list[np.ndarray] = []
            ep_acts: list[int] = []
            ep_rews: list[float] = []
            ep_dones: list[bool] = []

            win_paid = False
            loss_paid = False
            decisions = 0

            while not run.done and decisions < 300 and run.steps < 4000:
                phase = run.phase

                # Snapshot capture on initial entry into Ante 7+ shop
                if phase == "shop" and run.ante >= 7:
                    shop_key = (int(run.ante), int(run.round))
                    if shop_key not in visited_shops:
                        visited_shops.add(shop_key)
                        state_id = f"topup_{arch_name}_{rec.root_seed}_a{run.ante}_r{run.round}_{run.steps}_{random.randint(100, 999)}"
                        if archive.get(state_id) is None:
                            new_rec = CheckpointRecord(
                                state_id=state_id,
                                root_seed=rec.root_seed,
                                ante=int(run.ante),
                                round=int(run.round),
                                archetype=arch_name,
                                snapshot=run.snapshot(),
                                dollars=int(run.dollars),
                                jokers=[str(j.key) for j in run.game.jokers],
                                bosses_cleared=int(getattr(run, "_bosses_cleared", 0)),
                                cleared_rounds=int(run.cleared_rounds),
                            )
                            archive.add(new_rec)
                            if run.ante == 7:
                                new_a7 += 1
                            elif run.ante >= 8:
                                new_a8 += 1

                if phase in POLICY_PHASES:
                    rec_run = _LegalCachedRun(run)
                    acts = legal_actions_indexed_v2(rec_run)
                    if not acts:
                        break
                    obs = features.encode(run)
                    mask = action_mask_v2(run)

                    before_steps = run.steps
                    try:
                        if phase == "blind_select":
                            shopper.select_blind(rec_run)
                        elif phase == "shop":
                            shopper.shop_action(rec_run)
                        elif phase == "pack_opening":
                            shopper.pack_action(rec_run)
                    except IllegalActionError:
                        pass

                    action = rec_run.action
                    if action is None or run.steps == before_steps:
                        action = acts.get(A_CONTINUE) or acts.get(A_SKIP) or next(iter(run.legal()), None)
                        if action is not None:
                            try:
                                run.step(action)
                            except IllegalActionError:
                                break

                    act_idx = index_of_action_v2(acts, action)
                    if act_idx is None or not mask[act_idx]:
                        act_idx = A_CONTINUE if A_CONTINUE in acts else next(iter(acts.keys()))

                    # Advance hand player if entered round
                    stalls = 0
                    while not run.done and run.steps < 4000:
                        ph = run.phase
                        if ph == "round_eval":
                            try:
                                run.step(CashOut())
                            except IllegalActionError:
                                break
                            continue
                        if ph == "selecting_hand":
                            before_h = run.steps
                            try:
                                player.act(run)
                            except IllegalActionError:
                                break
                            if run.steps == before_h:
                                stalls += 1
                                if stalls > 5:
                                    break
                            else:
                                stalls = 0
                            continue
                        break

                    clears = player.drain()
                    rew = 0.0
                    for c in clears:
                        ante_f = max(1, c.ante) / 8.0
                        rew += (0.25 + 0.75 * ante_f)
                        if c.boss:
                            rew += (0.25 * ante_f)

                    if run.won and not win_paid:
                        win_paid = True
                        rew += 4.0

                    if run.dead and not loss_paid:
                        loss_paid = True
                        target = float(getattr(run.game.blind, "chips", 0) or 0)
                        if target > 0:
                            chips = max(0.0, float(getattr(run.game, "chips", 0) or 0))
                            rew += 0.10 * min(chips / target, 1.0)

                    ep_obs.append(obs)
                    ep_masks.append(mask)
                    ep_acts.append(act_idx)
                    ep_rews.append(rew)
                    ep_dones.append(bool(run.done))
                    decisions += 1
                else:
                    break

            if ep_acts:
                ep_ret = sum(ep_rews)
                ante_reached = int(run.ante)
                won = bool(run.won)
                if won:
                    new_wins += 1

                n_steps_ep = len(ep_acts)
                trans_obs.extend(ep_obs)
                trans_masks.extend(ep_masks)
                trans_acts.extend(ep_acts)
                trans_rews.extend(ep_rews)
                trans_dones.extend(ep_dones)
                trans_ep_ids.extend([ep_id] * n_steps_ep)
                trans_ep_rets.extend([ep_ret] * n_steps_ep)
                trans_antes.extend([ante_reached] * n_steps_ep)
                trans_wons.extend([won] * n_steps_ep)
                trans_archs.extend([arch_name] * n_steps_ep)
                ep_id += 1

    elapsed = time.perf_counter() - t0
    print(f"[Archive Top-Up] Completed in {elapsed:.1f}s: added {new_a7} Ante 7 states, {new_a8} Ante 8 states, {new_wins} wins.")
    archive.save(archive_p)

    # Also update compact cache if it exists or create it
    fast_path = archive_p.with_name("harvest_archive_train.json.gz")
    compact_archive = CheckpointArchive()
    for r in archive.records.values():
        if r.ante < 6:
            if len(compact_archive._by_ante.get(r.ante, [])) < 400:
                compact_archive.add(r)
        else:
            compact_archive.add(r)
    compact_archive.save(fast_path)
    print(f"[Archive Top-Up] Updated compact archive cache {fast_path} ({len(compact_archive)} records).")

    trans_dict = {
        "obs": trans_obs,
        "masks": trans_masks,
        "actions": trans_acts,
        "rewards": trans_rews,
        "dones": trans_dones,
        "episode_ids": trans_ep_ids,
        "episode_returns": trans_ep_rets,
        "antes_reached": trans_antes,
        "wons": trans_wons,
        "archetypes": trans_archs,
    }
    return new_a7, new_a8, new_wins, trans_dict


def _collect_archetype_chunk(
    arch_name: str,
    seeds: list[str],
    ep_start: int,
) -> tuple[
    list[np.ndarray],
    list[np.ndarray],
    list[int],
    list[float],
    list[bool],
    list[int],
    list[float],
    list[int],
    list[bool],
    list[str],
    int,
    int,
]:
    """Worker function to collect an archetype chunk in parallel."""
    features = ShopFeaturesV2()
    player = _ClearingPlayer(GreedyScorePlayer(order_jokers=True, use_tarots=True, quick=True))
    shopper = get_shopper(arch_name)

    obs_list: list[np.ndarray] = []
    masks_list: list[np.ndarray] = []
    actions_list: list[int] = []
    rewards_list: list[float] = []
    dones_list: list[bool] = []
    ep_ids_list: list[int] = []
    ep_rets_list: list[float] = []
    antes_list: list[int] = []
    wons_list: list[bool] = []
    arch_list: list[str] = []

    wins = 0
    a6_count = 0
    ep_id = ep_start

    for seed in seeds:
        run = Run.new(seed)
        ep_obs: list[np.ndarray] = []
        ep_masks: list[np.ndarray] = []
        ep_acts: list[int] = []
        ep_rews: list[float] = []
        ep_dones: list[bool] = []
        win_paid = False
        loss_paid = False
        decisions = 0

        while not run.done and decisions < 400 and run.steps < 4000:
            phase = run.phase
            if phase in POLICY_PHASES:
                rec = _LegalCachedRun(run)
                acts = legal_actions_indexed_v2(rec)
                if not acts:
                    break
                obs = features.encode(run)
                mask = action_mask_v2(run)

                before_steps = run.steps
                try:
                    if phase == "blind_select":
                        shopper.select_blind(rec)
                    elif phase == "shop":
                        shopper.shop_action(rec)
                    elif phase == "pack_opening":
                        shopper.pack_action(rec)
                except IllegalActionError:
                    pass

                action = rec.action
                if action is None or run.steps == before_steps:
                    action = acts.get(A_CONTINUE) or acts.get(A_SKIP) or next(iter(run.legal()), None)
                    if action is not None:
                        try:
                            run.step(action)
                        except IllegalActionError:
                            break

                act_idx = index_of_action_v2(acts, action)
                if act_idx is None or not mask[act_idx]:
                    act_idx = A_CONTINUE if A_CONTINUE in acts else next(iter(acts.keys()))

                # Advance hand player if entered round
                stalls = 0
                while not run.done and run.steps < 4000:
                    ph = run.phase
                    if ph == "round_eval":
                        try:
                            run.step(CashOut())
                        except IllegalActionError:
                            break
                        continue
                    if ph == "selecting_hand":
                        before_h = run.steps
                        try:
                            player.act(run)
                        except IllegalActionError:
                            break
                        if run.steps == before_h:
                            stalls += 1
                            if stalls > 5:
                                break
                        else:
                            stalls = 0
                        continue
                    break

                clears = player.drain()
                rew = 0.0
                for c in clears:
                    ante_f = max(1, c.ante) / 8.0
                    rew += (0.25 + 0.75 * ante_f)
                    if c.boss:
                        rew += (0.25 * ante_f)

                if run.won and not win_paid:
                    win_paid = True
                    rew += 4.0

                if run.dead and not loss_paid:
                    loss_paid = True
                    target = float(getattr(run.game.blind, "chips", 0) or 0)
                    if target > 0:
                        chips = max(0.0, float(getattr(run.game, "chips", 0) or 0))
                        rew += 0.10 * min(chips / target, 1.0)

                ep_obs.append(obs)
                ep_masks.append(mask)
                ep_acts.append(act_idx)
                ep_rews.append(rew)
                ep_dones.append(bool(run.done))
                decisions += 1
            else:
                break

        if ep_acts:
            ep_ret = sum(ep_rews)
            ante_reached = int(run.ante)
            won = bool(run.won)
            if won:
                wins += 1
            if ante_reached >= 6:
                a6_count += 1
            n_steps = len(ep_acts)
            obs_list.extend(ep_obs)
            masks_list.extend(ep_masks)
            actions_list.extend(ep_acts)
            rewards_list.extend(ep_rews)
            dones_list.extend(ep_dones)
            ep_ids_list.extend([ep_id] * n_steps)
            ep_rets_list.extend([ep_ret] * n_steps)
            antes_list.extend([ante_reached] * n_steps)
            wons_list.extend([won] * n_steps)
            arch_list.extend([arch_name] * n_steps)
            ep_id += 1

    return (
        obs_list,
        masks_list,
        actions_list,
        rewards_list,
        dones_list,
        ep_ids_list,
        ep_rets_list,
        antes_list,
        wons_list,
        arch_list,
        a6_count,
        wins,
    )


def collect_single_archetype_dataset(
    arch_name: str,
    n_games: int,
    seeds: Sequence[str],
    ep_start: int = 0,
    max_workers: int = 8,
) -> ShopV2TransitionDataset:
    """Collect full games for a single archetype shopper in parallel with GreedyScorePlayer(use_tarots=True)."""
    from concurrent.futures import ProcessPoolExecutor

    t0 = time.perf_counter()
    n_workers = min(max_workers, os.cpu_count() or 4, n_games)
    chunk_size = math.ceil(n_games / n_workers)

    chunks = []
    curr_ep = ep_start
    for i in range(0, n_games, chunk_size):
        chunk_seeds = list(seeds[i : min(i + chunk_size, n_games)])
        chunks.append((arch_name, chunk_seeds, curr_ep))
        curr_ep += len(chunk_seeds)

    obs_all: list[np.ndarray] = []
    masks_all: list[np.ndarray] = []
    acts_all: list[int] = []
    rews_all: list[float] = []
    dones_all: list[bool] = []
    ep_ids_all: list[int] = []
    ep_rets_all: list[float] = []
    antes_all: list[int] = []
    wons_all: list[bool] = []
    arch_all: list[str] = []
    total_a6 = 0
    total_wins = 0

    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = [executor.submit(_collect_archetype_chunk, a, s, ep) for (a, s, ep) in chunks]
            for fut in futures:
                res = fut.result()
                obs_all.extend(res[0])
                masks_all.extend(res[1])
                acts_all.extend(res[2])
                rews_all.extend(res[3])
                dones_all.extend(res[4])
                ep_ids_all.extend(res[5])
                ep_rets_all.extend(res[6])
                antes_all.extend(res[7])
                wons_all.extend(res[8])
                arch_all.extend(res[9])
                total_a6 += res[10]
                total_wins += res[11]
    else:
        for a, s, ep in chunks:
            res = _collect_archetype_chunk(a, s, ep)
            obs_all.extend(res[0])
            masks_all.extend(res[1])
            acts_all.extend(res[2])
            rews_all.extend(res[3])
            dones_all.extend(res[4])
            ep_ids_all.extend(res[5])
            ep_rets_all.extend(res[6])
            antes_all.extend(res[7])
            wons_all.extend(res[8])
            arch_all.extend(res[9])
            total_a6 += res[10]
            total_wins += res[11]

    elapsed = time.perf_counter() - t0
    print(f"  [{arch_name:14s}] {n_games} games in {elapsed:.1f}s | A6+: {total_a6} | Wins: {total_wins}")
    return ShopV2TransitionDataset(
        obs=np.asarray(obs_all, dtype=np.float32),
        masks=np.asarray(masks_all, dtype=bool),
        actions=np.asarray(acts_all, dtype=np.int64),
        rewards=np.asarray(rews_all, dtype=np.float32),
        dones=np.asarray(dones_all, dtype=bool),
        episode_ids=np.asarray(ep_ids_all, dtype=np.int64),
        episode_returns=np.asarray(ep_rets_all, dtype=np.float32),
        antes_reached=np.asarray(antes_all, dtype=np.int32),
        wons=np.asarray(wons_all, dtype=bool),
        archetypes=np.asarray(arch_all, dtype=object),
    )


def collect_diverse_dataset(
    cfg: ShopV2Config,
    archetypes: Sequence[str] | None = None,
    games_per_arch: int | None = None,
    dataset_path: str | None = None,
) -> ShopV2TransitionDataset:
    target_path = Path(dataset_path or cfg.dataset_path)
    if target_path.exists():
        print(f"[Stage 3A] Loading existing dataset from {target_path} ...")
        ds = ShopV2TransitionDataset.load(target_path)
        print(f"[Stage 3A] Loaded dataset: {len(ds)} transitions across {len(np.unique(ds.episode_ids))} episodes, {np.sum(ds.wons)} win transitions.")
        return ds

    # Clean collection across 3 core archetypes under smooth reward
    arch_list = list(archetypes) if archetypes is not None else ["heuristic", "tarot_enhance", "econ_xmult"]
    n_per_arch = int(games_per_arch if games_per_arch is not None else cfg.bc_games_per_archetype)
    total_games = len(arch_list) * n_per_arch
    print(f"[Stage 3A] Collecting {total_games} games across {len(arch_list)} archetypes ({n_per_arch}/arch) under smooth reward...")

    ds = None
    seed_idx = 0
    ep_id = 0
    for arch in arch_list:
        arch_seeds = TRAIN_SEEDS[seed_idx : seed_idx + n_per_arch]
        if len(arch_seeds) < n_per_arch:
            arch_seeds = list(arch_seeds) + [f"SYNTH_TRAIN_{i:05d}" for i in range(len(arch_seeds), n_per_arch)]
        seed_idx += n_per_arch
        arch_ds = collect_single_archetype_dataset(arch, n_per_arch, arch_seeds, ep_start=ep_id)
        ep_id += n_per_arch
        ds = arch_ds if ds is None else ds.merge(arch_ds)

    ds.save(target_path)
    print(f"[Stage 3A] Composite dataset saved to {target_path}: {len(ds)} transitions, {np.sum(ds.wons)} wins.")

    # Check if late-ante top-up needed
    if cfg.topup_late_ante and (np.sum(ds.wons) == 0 or int(np.max(ds.antes_reached)) < 8):
        print("[Stage 3A] Running late-ante archive top up...")
        _, _, _, trans_dict = top_up_late_ante_archive(cfg.archive_path)
        if trans_dict.get("actions"):
            topup_ds = ShopV2TransitionDataset(
                obs=np.asarray(trans_dict["obs"], dtype=np.float32),
                masks=np.asarray(trans_dict["masks"], dtype=bool),
                actions=np.asarray(trans_dict["actions"], dtype=np.int64),
                rewards=np.asarray(trans_dict["rewards"], dtype=np.float32),
                dones=np.asarray(trans_dict["dones"], dtype=bool),
                episode_ids=np.asarray(trans_dict["episode_ids"], dtype=np.int64),
                episode_returns=np.asarray(trans_dict["episode_returns"], dtype=np.float32),
                antes_reached=np.asarray(trans_dict["antes_reached"], dtype=np.int32),
                wons=np.asarray(trans_dict["wons"], dtype=bool),
                archetypes=np.asarray(trans_dict["archetypes"], dtype=object),
            )
            ds = ds.merge(topup_ds)
            ds.save(target_path)

    print(f"[Stage 3A] Final dataset: {len(ds)} transitions across {len(np.unique(ds.episode_ids))} episodes, {np.sum(ds.wons)} win transitions.")
    return ds


# ---------------------------------------------------------------------------
# Stage 3A: Elite Soft BC
# ---------------------------------------------------------------------------

def elite_soft_bc(
    policy: MaskableActorCriticPolicy,
    dataset: ShopV2TransitionDataset,
    cfg: ShopV2Config,
    device: torch.device,
) -> dict[str, float]:
    """Train actor with label smoothing on coherent trajectories (heuristic/tarot_enhance >= 4 or won)."""
    # 1. Filter strictly to coherent high-performing trajectories
    unique_ep_ids = np.unique(dataset.episode_ids)
    elite_ep_ids: list[int] = []

    for ep_id in unique_ep_ids:
        idx = np.where(dataset.episode_ids == ep_id)[0][0]
        if dataset.archetypes is not None:
            arch = str(dataset.archetypes[idx])
        else:
            arch_map = ["heuristic", "scaling_first", "planet_max", "econ_interest", "tarot_enhance", "random_param", "econ_xmult"]
            arch = arch_map[min(len(arch_map) - 1, int(ep_id // 350))]
        ante = int(dataset.antes_reached[idx])
        won = bool(dataset.wons[idx])

        # Coherent filter: heuristic, tarot_enhance, or econ_xmult with Ante >= 4, plus all winning runs
        if won or (arch in ("heuristic", "tarot_enhance", "econ_xmult") and ante >= 4):
            elite_ep_ids.append(ep_id)

    print(f"[Stage 3A Elite BC] Filtered to {len(elite_ep_ids)} / {len(unique_ep_ids)} coherent episodes "
          f"(heuristic/tarot_enhance/econ_xmult Ante >= 4 or won).")

    # 2. Split train/val by episode ID (85/15)
    rng = random.Random(cfg.seed)
    rng.shuffle(elite_ep_ids)
    n_train = max(1, int(len(elite_ep_ids) * 0.85))
    train_ids = set(elite_ep_ids[:n_train])
    val_ids = set(elite_ep_ids[n_train:])

    train_indices = np.where(np.isin(dataset.episode_ids, list(train_ids)))[0]
    val_indices = np.where(np.isin(dataset.episode_ids, list(val_ids)))[0]
    print(f"  Transitions: {len(train_indices)} train ({len(train_ids)} eps), {len(val_indices)} val ({len(val_ids)} eps).")

    train_obs = torch.as_tensor(dataset.obs[train_indices], dtype=torch.float32)
    train_masks = torch.as_tensor(dataset.masks[train_indices], dtype=torch.bool)
    train_acts = torch.as_tensor(dataset.actions[train_indices], dtype=torch.long)

    val_obs = torch.as_tensor(dataset.obs[val_indices], dtype=torch.float32).to(device)
    val_masks = torch.as_tensor(dataset.masks[val_indices], dtype=torch.bool).to(device)
    val_acts = torch.as_tensor(dataset.actions[val_indices], dtype=torch.long).to(device)

    # Actor parameters only
    if hasattr(policy, "pi_features_extractor") and policy.pi_features_extractor is not None:
        actor_params = list(policy.pi_features_extractor.parameters()) + list(policy.mlp_extractor.policy_net.parameters()) + list(policy.action_net.parameters())
    else:
        actor_params = list(policy.features_extractor.parameters()) + list(policy.mlp_extractor.policy_net.parameters()) + list(policy.action_net.parameters())

    optimizer = torch.optim.AdamW(actor_params, lr=cfg.bc_lr, weight_decay=1e-4)
    batch_size = cfg.bc_batch
    n_batches = math.ceil(len(train_indices) / batch_size)
    smoothing = cfg.bc_label_smoothing

    best_val_loss = float("inf")
    best_weights = copy.deepcopy(policy.state_dict())
    final_val_acc = 0.0
    final_val_ent = 0.0

    policy.to(device)
    for epoch in range(cfg.bc_epochs):
        policy.train()
        perm = torch.randperm(len(train_indices))
        train_loss = 0.0

        for b in range(n_batches):
            idx_b = perm[b * batch_size : (b + 1) * batch_size]
            b_obs = train_obs[idx_b].to(device)
            b_masks = train_masks[idx_b].to(device)
            b_acts = train_acts[idx_b].to(device)

            # Forward pass
            if hasattr(policy, "pi_features_extractor") and policy.pi_features_extractor is not None:
                features = policy.pi_features_extractor(b_obs)
            else:
                features = policy.extract_features(b_obs)
                if isinstance(features, tuple):
                    features = features[0]
            latent_pi = policy.mlp_extractor.forward_actor(features)
            logits = policy.action_net(latent_pi)

            # Masked logits
            masked_logits = logits.masked_fill(~b_masks, -1e9)
            log_probs = F.log_softmax(masked_logits, dim=-1)

            # Label smoothed target distribution over legal actions strictly
            num_legal = b_masks.sum(dim=-1, keepdim=True).float().clamp_min(1.0)
            target_dist = torch.zeros_like(logits)
            target_dist.scatter_(1, b_acts.unsqueeze(1), 1.0 - smoothing)
            target_dist += (smoothing / num_legal) * b_masks.float()

            loss = - (target_dist * log_probs).sum(dim=-1).mean()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
            optimizer.step()
            train_loss += loss.item()

        # Validation evaluation
        policy.eval()
        with torch.no_grad():
            if hasattr(policy, "pi_features_extractor") and policy.pi_features_extractor is not None:
                v_feats = policy.pi_features_extractor(val_obs)
            else:
                v_feats = policy.extract_features(val_obs)
                if isinstance(v_feats, tuple):
                    v_feats = v_feats[0]
            v_latent_pi = policy.mlp_extractor.forward_actor(v_feats)
            v_logits = policy.action_net(v_latent_pi).masked_fill(~val_masks, -1e9)
            v_log_probs = F.log_softmax(v_logits, dim=-1)
            v_probs = F.softmax(v_logits, dim=-1)

            v_num_legal = val_masks.sum(dim=-1, keepdim=True).float().clamp_min(1.0)
            v_target = torch.zeros_like(v_logits)
            v_target.scatter_(1, val_acts.unsqueeze(1), 1.0 - smoothing)
            v_target += (smoothing / v_num_legal) * val_masks.float()
            val_loss = float((- (v_target * v_log_probs).sum(dim=-1).mean()).item())

            preds = v_logits.argmax(dim=-1)
            val_acc = float((preds == val_acts).float().mean().item())
            val_ent = float((- (v_probs * v_log_probs.clamp_min(-20.0)).sum(dim=-1).mean()).item())

        final_val_acc = val_acc
        final_val_ent = val_ent
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(policy.state_dict())

        if (epoch + 1) % 5 == 0 or epoch == cfg.bc_epochs - 1:
            print(f"  [Epoch {epoch+1:02d}/{cfg.bc_epochs:02d}] Train: {train_loss/n_batches:.4f} | "
                  f"Val Loss: {val_loss:.4f} | Val Match: {val_acc*100:.1f}% | Entropy: {val_ent:.3f} nats")

    policy.load_state_dict(best_weights)
    return {
        "val_match": final_val_acc,
        "val_entropy": final_val_ent,
        "val_loss": best_val_loss,
        "elite_episodes": len(elite_ep_ids),
    }


# ---------------------------------------------------------------------------
# Stage 3A: Offline Critic Pretraining
# ---------------------------------------------------------------------------

def offline_critic_pretrain(
    policy: MaskableActorCriticPolicy,
    dataset: ShopV2TransitionDataset,
    cfg: ShopV2Config,
    device: torch.device,
) -> float:
    """Fit value head and critic extractor using exact return-to-go (gamma=0.998)."""
    print("[Stage 3A] Computing exact return-to-go on episodes (gamma=0.998)...")

    # If unshared, initialize vf_features_extractor from the pretrained pi_features_extractor
    if not cfg.share_features_extractor and hasattr(policy, "vf_features_extractor") and hasattr(policy, "pi_features_extractor"):
        policy.vf_features_extractor.load_state_dict(policy.pi_features_extractor.state_dict())
        print("  Copied pretrained representation from pi_features_extractor to vf_features_extractor.")

    # Filter to coherent archetypes + all winning rollouts
    ep_ids = np.unique(dataset.episode_ids)
    critic_eps: list[int] = []
    for ep in ep_ids:
        idx = np.where(dataset.episode_ids == ep)[0][0]
        if dataset.archetypes is not None:
            arch = str(dataset.archetypes[idx])
        else:
            arch_map = ["heuristic", "scaling_first", "planet_max", "econ_interest", "tarot_enhance", "random_param", "econ_xmult"]
            arch = arch_map[min(len(arch_map) - 1, int(ep // 350))]
        won = bool(dataset.wons[idx])
        if won or arch in ("heuristic", "tarot_enhance", "scaling_first", "planet_max", "econ_xmult"):
            critic_eps.append(ep)

    mc_returns = np.zeros(len(dataset), dtype=np.float32)
    for ep_id in critic_eps:
        indices = np.where(dataset.episode_ids == ep_id)[0]
        G = 0.0
        for i in reversed(indices):
            G = float(dataset.rewards[i]) + cfg.gamma * G
            mc_returns[i] = G

    # Split 85/15 by episode ID
    rng = random.Random(cfg.seed)
    rng.shuffle(critic_eps)
    n_train = max(1, int(len(critic_eps) * 0.85))
    train_ids = set(critic_eps[:n_train])
    val_ids = set(critic_eps[n_train:])

    train_idx = np.where(np.isin(dataset.episode_ids, list(train_ids)))[0]
    val_idx = np.where(np.isin(dataset.episode_ids, list(val_ids)))[0]

    # Freeze actor parameters
    if not cfg.share_features_extractor and hasattr(policy, "pi_features_extractor"):
        for p in policy.pi_features_extractor.parameters():
            p.requires_grad = False
    elif hasattr(policy, "features_extractor"):
        for p in policy.features_extractor.parameters():
            p.requires_grad = False
    for p in policy.mlp_extractor.policy_net.parameters():
        p.requires_grad = False
    for p in policy.action_net.parameters():
        p.requires_grad = False

    # Unfreeze critic parameters
    if not cfg.share_features_extractor and hasattr(policy, "vf_features_extractor"):
        for p in policy.vf_features_extractor.parameters():
            p.requires_grad = True
        value_params = list(policy.vf_features_extractor.parameters()) + list(policy.mlp_extractor.value_net.parameters()) + list(policy.value_net.parameters())
    else:
        value_params = list(policy.mlp_extractor.value_net.parameters()) + list(policy.value_net.parameters())

    for p in value_params:
        p.requires_grad = True

    optimizer = torch.optim.AdamW(value_params, lr=cfg.critic_lr, weight_decay=1e-3)
    batch_size = cfg.critic_batch
    n_batches = math.ceil(len(train_idx) / batch_size)

    train_obs = torch.as_tensor(dataset.obs[train_idx], dtype=torch.float32)
    train_targets = torch.as_tensor(mc_returns[train_idx], dtype=torch.float32)

    val_obs = torch.as_tensor(dataset.obs[val_idx], dtype=torch.float32).to(device)
    val_targets = torch.as_tensor(mc_returns[val_idx], dtype=torch.float32).to(device)

    print(f"  Critic dataset: {len(train_idx)} train ({len(train_ids)} eps), {len(val_idx)} val ({len(val_ids)} eps). "
          f"Target mean={mc_returns[train_idx].mean():.2f}, std={mc_returns[train_idx].std():.2f}, max={mc_returns[train_idx].max():.2f}")

    best_ev = -float("inf")
    best_weights = copy.deepcopy(policy.state_dict())

    policy.to(device)
    for epoch in range(cfg.critic_epochs):
        policy.train()
        perm = torch.randperm(len(train_idx))
        train_loss = 0.0

        for b in range(n_batches):
            idx_b = perm[b * batch_size : (b + 1) * batch_size]
            b_obs = train_obs[idx_b].to(device)
            b_t = train_targets[idx_b].to(device)

            if not cfg.share_features_extractor and hasattr(policy, "vf_features_extractor"):
                features = policy.vf_features_extractor(b_obs)
            else:
                features = policy.features_extractor(b_obs)
            latent_vf = policy.mlp_extractor.forward_critic(features) if hasattr(policy.mlp_extractor, "forward_critic") else policy.mlp_extractor.value_net(features)
            values = policy.value_net(latent_vf).squeeze(-1)

            loss = F.mse_loss(values, b_t)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(value_params, 1.0)
            optimizer.step()
            train_loss += loss.item()

        # Validation explained variance
        policy.eval()
        with torch.no_grad():
            if not cfg.share_features_extractor and hasattr(policy, "vf_features_extractor"):
                v_feats = policy.vf_features_extractor(val_obs)
            else:
                v_feats = policy.features_extractor(val_obs)
            v_latent = policy.mlp_extractor.forward_critic(v_feats) if hasattr(policy.mlp_extractor, "forward_critic") else policy.mlp_extractor.value_net(v_feats)
            val_preds = policy.value_net(v_latent).squeeze(-1).cpu().numpy()
            val_true = val_targets.cpu().numpy()

            var_y = np.var(val_true)
            ev = float(1.0 - np.var(val_true - val_preds) / var_y) if var_y > 0 else 0.0

        if ev > best_ev:
            best_ev = ev
            best_weights = copy.deepcopy(policy.state_dict())

        if (epoch + 1) % 5 == 0 or epoch == cfg.critic_epochs - 1:
            print(f"  [Critic Epoch {epoch+1:02d}/{cfg.critic_epochs:02d}] MSE Loss: {train_loss/n_batches:.4f} | Val Explained Var: {ev:.4f}")

    # Unfreeze all parameters for PPO
    for p in policy.parameters():
        p.requires_grad = True

    policy.load_state_dict(best_weights)
    print(f"[Stage 3A] Critic pretraining complete: Best Val Explained Variance = {best_ev:.4f}")
    return best_ev


# ---------------------------------------------------------------------------
# Stage 3B: Windows-Safe SubprocVecEnv Thunk
# ---------------------------------------------------------------------------

class EnvThunk:
    """Pickleable environment constructor for Windows SubprocVecEnv."""

    def __init__(
        self,
        rank: int,
        n_envs: int,
        seeds: list[str],
        base_seed: int,
        archive_path: str,
        p_archive: float,
        win_bonus: float = 6.0,
    ) -> None:
        self.rank = rank
        self.n_envs = n_envs
        self.seeds = seeds
        self.base_seed = base_seed
        self.archive_path = archive_path
        self.p_archive = p_archive
        self.win_bonus = float(win_bonus)

    def __call__(self) -> BalatroShopEnvV2:
        import os
        import sys
        from pathlib import Path
        _r = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path(".").resolve()
        if str(_r) not in sys.path:
            sys.path.insert(0, str(_r))
        if str(_r / "rl_upgrade") not in sys.path:
            sys.path.insert(0, str(_r / "rl_upgrade"))
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["NUMEXPR_NUM_THREADS"] = "1"
        import torch
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        from rl_simple.archive import CheckpointArchive
        from rl_simple.shop_gym_v2 import BalatroShopEnvV2

        archive = CheckpointArchive.load(self.archive_path, max_per_ante=400) if self.archive_path and os.path.exists(self.archive_path) else None
        worker_seeds = self.seeds[self.rank::self.n_envs]
        worker_seed = int(self.base_seed) + 1013 * self.rank
        return BalatroShopEnvV2(
            seeds=worker_seeds,
            seed=worker_seed,
            archive=archive,
            p_archive=self.p_archive,
            balanced_by="ante",
            win_bonus=self.win_bonus,
        )


# ---------------------------------------------------------------------------
# Stage 3B: Callbacks
# ---------------------------------------------------------------------------

class ActorWarmupCallback(BaseCallback):
    """Freezes actor parameters for the first N rollouts so the unshared critic adapts to live rollouts."""

    def __init__(self, warmup_rollouts: int, rollout_size: int = 4096) -> None:
        super().__init__()
        self.warmup_rollouts = int(warmup_rollouts)
        self.warmup_steps = self.warmup_rollouts * int(rollout_size)
        self.actor_frozen = False
        self.actor_unfrozen = False

    def _freeze_actor(self) -> None:
        if hasattr(self.model.policy, "pi_features_extractor") and self.model.policy.pi_features_extractor is not None:
            for p in self.model.policy.pi_features_extractor.parameters():
                p.requires_grad = False
        for p in self.model.policy.mlp_extractor.policy_net.parameters():
            p.requires_grad = False
        for p in self.model.policy.action_net.parameters():
            p.requires_grad = False
        self.actor_frozen = True
        print(f"[ActorWarmup] Actor frozen for first {self.warmup_rollouts} rollouts ({self.warmup_steps:,} steps). Critic warms up freely.")

    def _unfreeze_actor(self) -> None:
        if hasattr(self.model.policy, "pi_features_extractor") and self.model.policy.pi_features_extractor is not None:
            for p in self.model.policy.pi_features_extractor.parameters():
                p.requires_grad = True
        for p in self.model.policy.mlp_extractor.policy_net.parameters():
            p.requires_grad = True
        for p in self.model.policy.action_net.parameters():
            p.requires_grad = True
        self.actor_unfrozen = True
        print(f"\n[ActorWarmup @ Step {self.num_timesteps:,}] Unfreezing actor parameters! Full PPO joint training resumed.")

    def _on_training_start(self) -> None:
        if self.warmup_rollouts > 0 and self.num_timesteps < self.warmup_steps:
            self._freeze_actor()

    def _on_step(self) -> bool:
        if self.actor_frozen and not self.actor_unfrozen and self.num_timesteps >= self.warmup_steps:
            self._unfreeze_actor()
        return True


class EntCoefCallback(BaseCallback):
    """Linearly decays ent_coef from ent_start -> ent_end."""

    def __init__(self, total_steps: int, ent_start: float = 0.02, ent_end: float = 0.005) -> None:
        super().__init__()
        self.total_steps = int(total_steps)
        self.ent_start = float(ent_start)
        self.ent_end = float(ent_end)

    def _on_step(self) -> bool:
        prog = max(0.0, 1.0 - (self.num_timesteps / max(1, self.total_steps)))
        self.model.ent_coef = float(self.ent_end + prog * (self.ent_start - self.ent_end))
        return True


class ArchiveAnnealCallback(BaseCallback):
    """Linearly anneals p_archive from p_start -> p_end over anneal_steps (default first 1.2M steps)."""

    def __init__(
        self,
        anneal_steps: int = 1_200_000,
        p_start: float = 0.15,
        p_end: float = 0.00,
        total_steps: int | None = None,
    ) -> None:
        super().__init__()
        self.anneal_steps = int(total_steps if total_steps is not None else anneal_steps)
        self.p_start = float(p_start)
        self.p_end = float(p_end)
        self.current_p = float(p_start)

    def _on_step(self) -> bool:
        frac = min(1.0, self.num_timesteps / max(1, self.anneal_steps))
        new_p = self.p_start - frac * (self.p_start - self.p_end)
        if abs(new_p - self.current_p) >= 0.005 or self.num_timesteps >= self.anneal_steps:
            self.current_p = new_p
            self.training_env.env_method("set_p_archive", new_p)
        return True


class ShopV2GateCallback(BaseCallback):
    """Gates and evaluates policy every eval_every steps on fixed VAL_SEEDS with detailed diagnostics."""

    def __init__(
        self,
        eval_every: int,
        eval_games: int,
        out_dir: str,
        total_steps: int,
        val_seeds: Sequence[str] | None = None,
        initial_eval: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.eval_every = int(eval_every)
        self.eval_games = int(eval_games)
        self.out_dir = Path(out_dir)
        self.total_steps = int(total_steps)
        self.val_seeds = list(val_seeds or (VAL2_SEEDS if (self.eval_games == 300 or self.total_steps >= 8_000_000) else VAL_SEEDS))[: self.eval_games]
        self.best_mean_ante = -1.0
        self.best_wins = -1
        self.eval_history: list[dict[str, Any]] = []
        if initial_eval is not None:
            self.eval_history.append(initial_eval)
            self.best_mean_ante = float(initial_eval.get("mean_ante", -1.0))
            self.best_wins = int(initial_eval.get("wins", 0))
        self._last_eval_step = 0
        self._checked_200k_gate = False
        self._gate_passed = True
        self.t_start = time.perf_counter()
        self.prior_elapsed = 0.0

        # When resuming, preserve prior evaluation history, best scores, and gate interval offset
        report_file = self.out_dir / "report.json"
        if report_file.exists():
            try:
                with open(report_file, "r", encoding="utf-8") as f:
                    rep_data = json.load(f)
                    self.best_mean_ante = float(rep_data.get("best_mean_ante", self.best_mean_ante))
                    self.best_wins = int(rep_data.get("best_wins", self.best_wins))
                    loaded_history = rep_data.get("evaluations", [])
                    if loaded_history:
                        self.eval_history = list(loaded_history)
                        last_eval = loaded_history[-1]
                        self._last_eval_step = int(last_eval.get("step", 0))
                        self.prior_elapsed = float(last_eval.get("elapsed_s", 0.0))
                        print(f"[GateCallback] Resuming with {len(self.eval_history)} prior evaluations from {report_file}. "
                              f"Last eval step = {self._last_eval_step:,}, Best Ante = {self.best_mean_ante:.2f}, Best Wins = {self.best_wins}.")
            except Exception as e:
                print(f"[GateCallback Warning] Could not parse existing report.json: {e}")

    def _on_step(self) -> bool:
        is_interval = (self.num_timesteps - self._last_eval_step >= self.eval_every)
        is_final = (self.num_timesteps >= self.total_steps and not getattr(self, "_done_final_eval", False))
        if is_interval or is_final:
            if self.num_timesteps >= self.total_steps:
                self._done_final_eval = True
            self._last_eval_step = self.num_timesteps
            gate_ok = self._run_eval_gate()
            if gate_ok is False:
                return False
        return True

    def _run_eval_gate(self) -> bool:
        step = self.num_timesteps
        elapsed = self.prior_elapsed + (time.perf_counter() - self.t_start)
        sps = step / max(0.1, elapsed)

        print(f"\n[Gate Eval @ Step {step:,} / {self.total_steps:,} | {sps:.1f} steps/s] Evaluating on {len(self.val_seeds)} VAL_SEEDS...")
        eval_metrics = evaluate_policy_on_seeds(self.model, self.val_seeds, quick_player=True)
        eval_metrics["step"] = step
        eval_metrics["sps"] = sps
        eval_metrics["elapsed_s"] = elapsed

        # Extract PPO training logger metrics
        logger_dict = getattr(self.model, "logger", None)
        name_to_val = getattr(logger_dict, "name_to_value", {}) if logger_dict else {}

        explained_var = name_to_val.get("train/explained_variance", None)
        approx_kl = name_to_val.get("train/approx_kl", None)
        clip_frac = name_to_val.get("train/clip_fraction", None)
        loss = name_to_val.get("train/loss", None)

        eval_metrics["train_explained_variance"] = float(explained_var) if explained_var is not None else None
        eval_metrics["train_approx_kl"] = float(approx_kl) if approx_kl is not None else None
        eval_metrics["train_clip_fraction"] = float(clip_frac) if clip_frac is not None else None
        eval_metrics["train_loss"] = float(loss) if loss is not None else None

        # Query live worker action stats & training win counts
        worker_stats = self.training_env.env_method("get_episode_stats", reset=True)
        total_decisions = sum(s.get("decisions", 0) for s in worker_stats)
        total_buys = sum(s.get("buys", 0) for s in worker_stats)
        total_tarots = sum(s.get("tarots", 0) for s in worker_stats)
        total_packs = sum(s.get("packs", 0) for s in worker_stats)
        total_rerolls = sum(s.get("rerolls", 0) for s in worker_stats)
        all_bankrolls = []
        for s in worker_stats:
            all_bankrolls.extend(s.get("exit_bankrolls", []))
        avg_bankroll = float(np.mean(all_bankrolls)) if all_bankrolls else 0.0

        total_wins_fresh = sum(s.get("wins_fresh", 0) for s in worker_stats)
        total_wins_archive = sum(s.get("wins_archive", 0) for s in worker_stats)

        total_replaces = sum(s.get("replaces", 0) for s in worker_stats)
        buy_rate = total_buys / max(1, total_decisions)
        replace_rate = total_replaces / max(1, total_decisions)
        tarot_rate = total_tarots / max(1, total_decisions)
        pack_rate = total_packs / max(1, total_decisions)
        reroll_rate = total_rerolls / max(1, total_decisions)

        eval_metrics["action_stats"] = {
            "total_decisions": total_decisions,
            "buy_rate": buy_rate,
            "replace_rate": replace_rate,
            "tarot_rate": tarot_rate,
            "pack_rate": pack_rate,
            "reroll_rate": reroll_rate,
            "avg_exit_bankroll": avg_bankroll,
            "wins_fresh": total_wins_fresh,
            "wins_archive": total_wins_archive,
        }

        self.eval_history.append(eval_metrics)

        m_ante = eval_metrics["mean_ante"]
        se_ante = eval_metrics["se_ante"]
        a5 = eval_metrics["a5"]
        a6 = eval_metrics["a6"]
        a7 = eval_metrics["a7"]
        a8 = eval_metrics["a8"]
        wins = eval_metrics["wins"]
        rep_val = eval_metrics.get("replace_rate", 0.0)
        reroll_a4_val = eval_metrics.get("rerolls_per_shop_a4", 0.0)
        xm_death_val = eval_metrics.get("mean_xmult_at_death", 0.0)
        std_pack_pct = eval_metrics.get("std_pack_open_pct", 0.0) * 100.0
        blue_seals = eval_metrics.get("blue_seals_taken", 0)
        avg_eval_exit = eval_metrics.get("avg_exit_dollars", 0.0)

        pool_name = "VAL2" if len(self.val_seeds) == 300 else "VAL"
        print(f"  Result: {pool_name} Ante = {m_ante:.2f} ± {se_ante:.2f} | A5={a5} A6={a6} A7={a7} A8={a8} | Wins={wins}/{len(self.val_seeds)}")
        ev_str = f"{explained_var:.4f}" if explained_var is not None else "N/A"
        kl_str = f"{approx_kl:.5f}" if approx_kl is not None else "N/A"
        clip_str = f"{clip_frac:.4f}" if clip_frac is not None else "N/A"
        loss_str = f"{loss:.4f}" if loss is not None else "N/A"
        print(f"  PPO Train: EV={ev_str} | KL={kl_str} | ClipFrac={clip_str} | Loss={loss_str}")
        print(f"  Gate Metrics: replace_rate={rep_val*100:.2f}% | rerolls_per_shop(A4+)={reroll_a4_val:.2f} | std_pack_open={std_pack_pct:.1f}% | blue_seals_taken={blue_seals} | mean_xmult_at_death={xm_death_val:.2f}")
        print(f"  Live Actions: Buy={buy_rate*100:.1f}% Replace={replace_rate*100:.1f}% Tarot={tarot_rate*100:.1f}% Pack={pack_rate*100:.1f}% Reroll={reroll_rate*100:.1f} | AvgExit$={avg_bankroll:.1f} (EvalExit$={avg_eval_exit:.1f})")
        print(f"  Training Wins: Fresh={total_wins_fresh} | Archive={total_wins_archive}")

        # Checkpoint handling
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.model.save(self.out_dir / "last.zip")

        state_data = {
            "num_timesteps": step,
            "total_steps": self.total_steps,
            "best_mean_ante": self.best_mean_ante,
            "latest_ante": m_ante,
            "sps": sps,
            "updated_at": time.time(),
        }
        with open(self.out_dir / "state.json", "w", encoding="utf-8") as f:
            json.dump(state_data, f, indent=2)

        heartbeat = {
            "step": step,
            "total_steps": self.total_steps,
            "elapsed_s": elapsed,
            "sps": sps,
            "latest_mean_ante": m_ante,
            "wins": wins,
            "timestamp": time.time(),
        }
        with open(self.out_dir / "heartbeat.json", "w", encoding="utf-8") as f:
            json.dump(heartbeat, f, indent=2)

        is_new_best = (wins > self.best_wins) or (wins == self.best_wins and m_ante > self.best_mean_ante)
        if is_new_best:
            print(f"  >>> New best! (Wins: {self.best_wins}->{wins}, Ante: {self.best_mean_ante:.2f}->{m_ante:.2f}). Saving best.zip.")
            self.best_wins = wins
            self.best_mean_ante = m_ante
            self.model.save(self.out_dir / "best.zip")

        report_data = {
            "best_mean_ante": self.best_mean_ante,
            "best_wins": self.best_wins,
            "evaluations": self.eval_history,
        }
        with open(self.out_dir / "report.json", "w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=2)

        return True


# ---------------------------------------------------------------------------
# Evaluation Helpers
# ---------------------------------------------------------------------------

def evaluate_policy_on_seeds(
    model: Any,
    seeds: Sequence[str],
    quick_player: bool = True,
    features: ShopFeaturesV2 | None = None,
    tactical_mode: bool = True,
) -> dict[str, Any]:
    """Pure Python rollout of model decisions on given seeds."""
    from rl_upgrade.joker_value import joker_stats
    from rl_simple.shop_gym_v2 import XMULT_JOKER_KEYS

    feat = features or ShopFeaturesV2()
    player = GreedyScorePlayer(
        order_jokers=True,
        use_tarots=True,
        quick=quick_player,
        tactical_mode=tactical_mode,
    )

    antes: list[int] = []
    wins: list[bool] = []
    bosses: list[int] = []
    total_eval_decisions = 0
    replaces_count = 0
    rerolls_a4 = 0
    shops_a4 = 0
    xmult_at_death: list[int] = []
    std_packs_offered = 0
    std_packs_opened = 0
    blue_seals_taken = 0
    exit_dollars_list: list[float] = []

    for seed in seeds:
        run = Run.new(seed)
        decisions = 0
        while not run.done and decisions < 400 and run.steps < 4000:
            phase = run.phase
            if phase in POLICY_PHASES:
                total_eval_decisions += 1
                acts = legal_actions_indexed_v2(run)
                if not acts:
                    break
                obs = feat.encode(run)
                mask = action_mask_v2(run)
                act_idx, _ = model.predict(obs, action_masks=mask, deterministic=True)
                act_idx = int(act_idx)
                if act_idx >= 53:
                    replaces_count += 1
                if phase == "shop":
                    for b in getattr(run.game, "shop_boosters", []):
                        if "standard" in str(getattr(b, "key", "")).lower():
                            std_packs_offered += 1
                            break
                    if isinstance(acts.get(act_idx), OpenBooster):
                        b_idx = getattr(acts.get(act_idx), "card_index", -1)
                        boosters = list(getattr(run.game, "shop_boosters", []))
                        if 0 <= b_idx < len(boosters):
                            if "standard" in str(getattr(boosters[b_idx], "key", "")).lower():
                                std_packs_opened += 1
                    if run.ante >= 4:
                        if act_idx == A_REROLL:
                            rerolls_a4 += 1
                        elif act_idx == A_CONTINUE or isinstance(acts.get(act_idx), NextRound):
                            shops_a4 += 1
                elif phase == "pack_opening":
                    chosen_act = acts.get(act_idx)
                    if isinstance(chosen_act, (PickPackCard, ReplaceJokerPack)):
                        c_idx = getattr(chosen_act, "card_index", -1)
                        p_cards = list(getattr(run.game, "pack_cards", []))
                        if 0 <= c_idx < len(p_cards):
                            if _is_blue_seal(p_cards[c_idx]):
                                blue_seals_taken += 1

                act = acts.get(act_idx)
                if act is None:
                    act = acts.get(A_CONTINUE) or acts.get(A_SKIP)
                    if act is None:
                        for a in run.legal():
                            act = a
                            break
                try:
                    run.step(act)
                except IllegalActionError:
                    pass
                decisions += 1
            elif phase == "selecting_hand":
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

        antes.append(int(run.ante))
        wins.append(bool(run.won))
        bosses.append(int(getattr(run, "_bosses_cleared", max(0, run.ante - 1))))
        exit_dollars_list.append(float(run.dollars))

        # Count xmult jokers held at end of run
        n_xm = 0
        for j in getattr(run.game, "jokers", []):
            xm, _, _ = joker_stats(j)
            k = str(getattr(j, "key", "") or "")
            if xm > 1.15 or k in XMULT_JOKER_KEYS or k in ("j_blueprint", "j_brainstorm"):
                n_xm += 1
        xmult_at_death.append(n_xm)

    n = len(seeds)
    m_ante = float(np.mean(antes))
    se_ante = float(np.std(antes) / np.sqrt(n)) if n > 1 else 0.0
    return {
        "n_games": n,
        "mean_ante": m_ante,
        "se_ante": se_ante,
        "a5": sum(1 for a in antes if a >= 5),
        "a6": sum(1 for a in antes if a >= 6),
        "a7": sum(1 for a in antes if a >= 7),
        "a8": sum(1 for a in antes if a >= 8),
        "wins": sum(1 for w in wins if w),
        "replace_rate": replaces_count / max(1, total_eval_decisions),
        "rerolls_per_shop_a4": rerolls_a4 / max(1, shops_a4),
        "mean_xmult_at_death": float(np.mean(xmult_at_death)) if xmult_at_death else 0.0,
        "std_pack_open_pct": float(std_packs_opened / max(1, std_packs_offered)),
        "blue_seals_taken": blue_seals_taken,
        "avg_exit_dollars": float(np.mean(exit_dollars_list)) if exit_dollars_list else 0.0,
    }


class SearchPlayerWithTarots:
    def __init__(self, **kwargs: Any) -> None:
        self.player = SearchPlayer(**kwargs)

    def act(self, run: Run) -> Any:
        if run.phase == "selecting_hand":
            use_planets(run)
            use_tarots_in_hand(run)
        return self.player.act(run)


def extract_run_summaries(runs: list[Run], seeds: Sequence[str]) -> list[dict[str, Any]]:
    summaries = []
    for r, s in zip(runs, seeds):
        top_h_level = 1
        top_h_name = "High Card"
        if hasattr(r, "game") and hasattr(r.game, "hand_levels") and r.game.hand_levels:
            top_h = max(r.game.hand_levels.items(), key=lambda kv: kv[1].level)
            top_h_name, top_h_level = top_h[0], top_h[1].level
        blind_k = str(getattr(getattr(r.game, "blind", None), "key", "") or "")
        target = float(getattr(getattr(r.game, "blind", None), "chips", 0) or 0)
        chips = float(getattr(r.game, "chips", 0) or 0)
        jkeys = [getattr(j, "key", str(j)) for j in getattr(r.game, "jokers", [])]
        summaries.append({
            "seed": s,
            "ante": int(r.ante),
            "won": bool(r.won),
            "round": int(getattr(r, "round", 0)),
            "dollars": float(getattr(r, "dollars", 0.0)),
            "blind_key": blind_k,
            "chips": chips,
            "target": target,
            "top_hand": f"{top_h_name} lvl {top_h_level}",
            "jokers": jkeys,
        })
    return summaries


def evaluate_test_300(
    out_dir: str | Path,
    n_seeds: int = 300,
) -> dict[str, Any]:
    """Final Evaluation on 300 untouched TEST_SEEDS across:
    1. HeuristicShopper + GreedyScorePlayer(tactical_mode=False) (original baseline)
    2. HeuristicShopper + GreedyScorePlayer(tactical_mode=True) (isolates tactical hand gain)
    3. shop_v2_5m/best.zip + GreedyScorePlayer(tactical_mode=True)
    4. shop_v2_5m/last.zip + GreedyScorePlayer(tactical_mode=True)
    5. Bonus eval: top policy + SearchPlayer(samples=8, budget=32)
    """
    seeds = list(TEST_SEEDS)[:n_seeds]
    out_p = Path(out_dir)
    print(f"\n=======================================================")
    print(f"Final Evaluation on {len(seeds)} TEST_SEEDS")
    print(f"Directory: {out_p}")
    print(f"=======================================================")

    features = ShopFeaturesV2()
    custom_objects = {
        "features_extractor_class": ShopObsExtractorV2,
        "features_extractor_kwargs": dict(features_dim=256),
    }

    p_legacy = GreedyScorePlayer(order_jokers=True, use_tarots=True, quick=True, tactical_mode=False)
    p_tactical = GreedyScorePlayer(order_jokers=True, use_tarots=True, quick=True, tactical_mode=True)
    base_shopper = HeuristicShopper()

    def rollout_shopper(shopper: Any, player: Any, name: str) -> list[Run]:
        print(f"Rolling out {name} on {len(seeds)} TEST_SEEDS...")
        runs = []
        for s in seeds:
            r = Run.new(s)
            decs = 0
            while not r.done and decs < 400 and r.steps < 4000:
                if r.phase in POLICY_PHASES:
                    if r.phase == "blind_select": shopper.select_blind(r)
                    elif r.phase == "shop": shopper.shop_action(r)
                    elif r.phase == "pack_opening": shopper.pack_action(r)
                    decs += 1
                elif r.phase == "selecting_hand":
                    try: player.act(r)
                    except IllegalActionError: pass
                elif r.phase == "round_eval":
                    try: r.step(CashOut())
                    except IllegalActionError: pass
                else: break
            runs.append(r)
        return runs

    def rollout_model(model: Any, player: Any, name: str) -> list[Run]:
        print(f"Rolling out {name} on {len(seeds)} TEST_SEEDS...")
        runs = []
        for s in seeds:
            r = Run.new(s)
            decs = 0
            while not r.done and decs < 400 and r.steps < 4000:
                if r.phase in POLICY_PHASES:
                    acts = legal_actions_indexed_v2(r)
                    if not acts: break
                    obs = features.encode(r)
                    if hasattr(model, "observation_space") and model.observation_space.shape[0] < len(obs):
                        obs = obs[:model.observation_space.shape[0]]
                    mask = action_mask_v2(r)
                    act_idx, _ = model.predict(obs, action_masks=mask, deterministic=True)
                    act = acts.get(int(act_idx)) or acts.get(A_CONTINUE) or next(iter(acts.values()))
                    try: r.step(act)
                    except IllegalActionError: pass
                    decs += 1
                elif r.phase == "selecting_hand":
                    try: player.act(r)
                    except IllegalActionError: pass
                elif r.phase == "round_eval":
                    try: r.step(CashOut())
                    except IllegalActionError: pass
                else: break
            runs.append(r)
        return runs

    # 1. Baseline 1: Heuristic + Legacy Greedy (tactical_mode=False)
    base_runs = rollout_shopper(base_shopper, p_legacy, "HeuristicShopper + Greedy(tactical=False)")
    base_antes = [int(r.ante) for r in base_runs]
    base_wins = [bool(r.won) for r in base_runs]
    n = len(seeds)
    m_base, se_base = float(np.mean(base_antes)), float(np.std(base_antes) / np.sqrt(n))
    w_base = sum(base_wins)

    # 2. Baseline 2: Heuristic + Tactical Greedy (tactical_mode=True)
    tact_runs = rollout_shopper(base_shopper, p_tactical, "HeuristicShopper + Greedy(tactical=True)")
    tact_antes = [int(r.ante) for r in tact_runs]
    tact_wins = [bool(r.won) for r in tact_runs]
    m_tact, se_tact = float(np.mean(tact_antes)), float(np.std(tact_antes) / np.sqrt(n))
    w_tact = sum(tact_wins)

    # 3. Evaluate candidate models (best.zip and last.zip, plus shop_v2_10m/last.zip if present)
    candidates = []
    prior_10m = Path("rl_simple/runs/shop_v2_10m/last.zip")
    if prior_10m.exists() and prior_10m.resolve() != (out_p / "last.zip").resolve():
        candidates.append(("shop_v2_10m_last", prior_10m))
    best_p = out_p / "best.zip"
    last_p = out_p / "last.zip"
    if best_p.exists():
        candidates.append(("best", best_p))
    if last_p.exists():
        candidates.append(("last", last_p))

    models_report: dict[str, Any] = {}
    top_model = None
    top_model_tag = ""
    top_m_ante = -1.0
    top_wins = -1

    for tag, p in candidates:
        m = MaskablePPO.load(p, custom_objects=custom_objects)
        pol_runs = rollout_model(m, p_tactical, f"Shop V2 ({tag}) + Greedy(tactical=True)")
        pol_antes = [int(r.ante) for r in pol_runs]
        pol_wins = [bool(r.won) for r in pol_runs]
        m_pol, se_pol = float(np.mean(pol_antes)), float(np.std(pol_antes) / np.sqrt(n))
        w_pol = sum(pol_wins)

        # 95% Wilson score interval for policy wins
        p_val = w_pol / n
        z = 1.96
        denom = 1.0 + (z**2) / n
        center = (p_val + (z**2) / (2 * n)) / denom
        half = (z * math.sqrt((p_val * (1 - p_val) + (z**2) / (4 * n)) / n)) / denom
        wilson_ci = [max(0.0, center - half), min(1.0, center + half)]

        diffs = [p_a - b_a for p_a, b_a in zip(pol_antes, base_antes)]
        models_report[tag] = {
            "model_path": str(p),
            "mean_ante": m_pol,
            "se_ante": se_pol,
            "a5": sum(1 for a in pol_antes if a >= 5),
            "a6": sum(1 for a in pol_antes if a >= 6),
            "a7": sum(1 for a in pol_antes if a >= 7),
            "a8": sum(1 for a in pol_antes if a >= 8),
            "wins": w_pol,
            "wilson_95_ci": wilson_ci,
            "mean_delta_ante": float(np.mean(diffs)),
            "se_delta_ante": float(np.std(diffs) / np.sqrt(n)),
            "delta_wins": w_pol - w_base,
            "antes": pol_antes,
            "wins_list": pol_wins,
            "runs": extract_run_summaries(pol_runs, seeds),
        }

        if (w_pol > top_wins) or (w_pol == top_wins and m_pol > top_m_ante):
            top_model = m
            top_model_tag = tag
            top_m_ante = m_pol
            top_wins = w_pol

    # 4. Bonus eval: top model + SearchPlayer(samples=8, budget=32)
    if top_model is not None:
        p_search = SearchPlayerWithTarots(samples=8, budget=32, allow_sells=True, order_jokers=True, seed=42)
        search_runs = rollout_model(top_model, p_search, f"Top Policy ({top_model_tag}) + SearchPlayer(samples=8, budget=32)")
        search_antes = [int(r.ante) for r in search_runs]
        search_wins = [bool(r.won) for r in search_runs]
        m_search, se_search = float(np.mean(search_antes)), float(np.std(search_antes) / np.sqrt(n))
        w_search = sum(search_wins)
        p_val_s = w_search / n
        z = 1.96
        denom_s = 1.0 + (z**2) / n
        center_s = (p_val_s + (z**2) / (2 * n)) / denom_s
        half_s = (z * math.sqrt((p_val_s * (1 - p_val_s) + (z**2) / (4 * n)) / n)) / denom_s
        diffs_s = [s_a - b_a for s_a, b_a in zip(search_antes, base_antes)]
        models_report[f"{top_model_tag}_search"] = {
            "model_path": f"{top_model_tag} + SearchPlayer",
            "mean_ante": m_search,
            "se_ante": se_search,
            "a5": sum(1 for a in search_antes if a >= 5),
            "a6": sum(1 for a in search_antes if a >= 6),
            "a7": sum(1 for a in search_antes if a >= 7),
            "a8": sum(1 for a in search_antes if a >= 8),
            "wins": w_search,
            "wilson_95_ci": [max(0.0, center_s - half_s), min(1.0, center_s + half_s)],
            "mean_delta_ante": float(np.mean(diffs_s)),
            "se_delta_ante": float(np.std(diffs_s) / np.sqrt(n)),
            "delta_wins": w_search - w_base,
            "antes": search_antes,
            "wins_list": search_wins,
            "runs": extract_run_summaries(search_runs, seeds),
        }

    diffs_tact = [t_a - b_a for t_a, b_a in zip(tact_antes, base_antes)]
    report = {
        "n_seeds": n,
        "baseline_legacy": {
            "name": "HeuristicShopper + Greedy(tactical=False)",
            "mean_ante": m_base,
            "se_ante": se_base,
            "a5": sum(1 for a in base_antes if a >= 5),
            "a6": sum(1 for a in base_antes if a >= 6),
            "a7": sum(1 for a in base_antes if a >= 7),
            "a8": sum(1 for a in base_antes if a >= 8),
            "wins": w_base,
            "antes": base_antes,
            "wins_list": base_wins,
            "runs": extract_run_summaries(base_runs, seeds),
        },
        "baseline_tactical": {
            "name": "HeuristicShopper + Greedy(tactical=True)",
            "mean_ante": m_tact,
            "se_ante": se_tact,
            "a5": sum(1 for a in tact_antes if a >= 5),
            "a6": sum(1 for a in tact_antes if a >= 6),
            "a7": sum(1 for a in tact_antes if a >= 7),
            "a8": sum(1 for a in tact_antes if a >= 8),
            "wins": w_tact,
            "mean_delta_ante": float(np.mean(diffs_tact)),
            "se_delta_ante": float(np.std(diffs_tact) / np.sqrt(n)),
            "delta_wins": w_tact - w_base,
            "antes": tact_antes,
            "wins_list": tact_wins,
            "runs": extract_run_summaries(tact_runs, seeds),
        },
        "models": models_report,
    }

    print(f"\n=== TEST_SEEDS ({n}) FINAL REPORT ===")
    print(f"Baseline Legacy (Greedy tactical=False):   Mean Ante = {m_base:.3f} ± {se_base:.3f} | A5={report['baseline_legacy']['a5']} A6={report['baseline_legacy']['a6']} A7={report['baseline_legacy']['a7']} A8={report['baseline_legacy']['a8']} | Wins={w_base}/{n}")
    print(f"Baseline Tactical (Greedy tactical=True): Mean Ante = {m_tact:.3f} ± {se_tact:.3f} | A5={report['baseline_tactical']['a5']} A6={report['baseline_tactical']['a6']} A7={report['baseline_tactical']['a7']} A8={report['baseline_tactical']['a8']} | Wins={w_tact}/{n} | Delta = {report['baseline_tactical']['mean_delta_ante']:+.3f}")
    for tag, res in models_report.items():
        w_ci = res["wilson_95_ci"]
        print(f"Policy ({tag:12s}):                  Mean Ante = {res['mean_ante']:.3f} ± {res['se_ante']:.3f} | A5={res['a5']} A6={res['a6']} A7={res['a7']} A8={res['a8']} | Wins={res['wins']}/{n} (95% CI: [{w_ci[0]*100:.1f}%, {w_ci[1]*100:.1f}%]) | Delta = {res['mean_delta_ante']:+.3f} ± {res['se_delta_ante']:.3f}")

    rep_path = out_p / f"test_report_{n}.json"
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(out_p / "test_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved complete test report to {rep_path}\n")
    return report

# Alias for backwards compatibility
evaluate_test_400 = evaluate_test_300


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------

def train_shop_v2(cfg: ShopV2Config) -> MaskablePPO:
    """Execute Stage 3A (Collection + Elite BC + Offline Critic) and Stage 3B (PPO)."""
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    device = torch.device("cpu")

    out_path = Path(cfg.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Pre-flight archive verification
    if cfg.p_archive_start > 0.0 or cfg.p_archive_end > 0.0:
        archive_p = Path(cfg.archive_path)
        if not archive_p.exists():
            print(f"[PRE-FLIGHT GATE FAILED] Archive not found at {archive_p}")
            sys.exit(1)
        arch = CheckpointArchive.load(archive_p, max_per_ante=400)
        a7_count = len(arch._by_ante.get(7, []))
        a8_count = len(arch._by_ante.get(8, []))
        if a7_count < 100 or a8_count < 20:
            print(f"[PRE-FLIGHT GATE FAILED] Archive has {a7_count} Ante 7 states (need >= 100) and {a8_count} Ante 8 states (need >= 20). Aborting.")
            sys.exit(1)
        print(f"[PRE-FLIGHT GATE] Archive verified: {a7_count} Ante 7 states (>= 100) and {a8_count} Ante 8 states (>= 20).")
    else:
        print("[Stage 3B] Pure On-Policy Mode (p_archive=0.0). Archive sampling disabled.")

    # 1. Check for resume
    last_ckpt = out_path / "last.zip"
    state_file = out_path / "state.json"
    bc_ckpt = out_path / "bc.zip"

    steps_done = 0
    if cfg.resume and state_file.exists():
        with open(state_file, "r", encoding="utf-8") as f:
            st = json.load(f)
            steps_done = int(st.get("num_timesteps", 0))

    obs_space = spaces.Box(low=-1e6, high=1e6, shape=(OBS_DIM_V2,), dtype=np.float32)
    act_space = spaces.Discrete(ACTION_DIM_V2)

    # Cosine LR schedule callable
    def lr_schedule(progress_remaining: float) -> float:
        lr_min = cfg.lr_end
        lr_max = cfg.lr_start
        return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * (1.0 - progress_remaining)))

    policy_kwargs = dict(
        features_extractor_class=ShopObsExtractorV2,
        features_extractor_kwargs=dict(features_dim=256),
        net_arch=dict(pi=[128, 128], vf=[128, 128]),
        share_features_extractor=cfg.share_features_extractor,
    )

    custom_objects = {
        "features_extractor_class": ShopObsExtractorV2,
        "features_extractor_kwargs": dict(features_dim=256),
    }

    if getattr(cfg, "use_40k_seeds", False) or cfg.total_steps >= 8_000_000:
        train_seeds = make_train4_seeds(40_000)
    elif getattr(cfg, "use_20k_seeds", False) or cfg.total_steps >= 4_000_000:
        train_seeds = make_train3_seeds(20_000)
    elif cfg.use_10k_seeds:
        train_seeds = make_train2_seeds(10_000)
    else:
        train_seeds = list(TRAIN_SEEDS)

    thunks = [
        EnvThunk(
            rank=i,
            n_envs=cfg.n_envs,
            seeds=train_seeds,
            base_seed=cfg.seed,
            archive_path=cfg.archive_path,
            p_archive=cfg.p_archive_start,
            win_bonus=cfg.win_bonus,
        )
        for i in range(cfg.n_envs)
    ]
    venv = SubprocVecEnv(thunks)

    initial_eval_metrics = None

    try:
        if cfg.resume and last_ckpt.exists():
            print(f"\n[Resume] Found existing checkpoint at {last_ckpt} (steps_done={steps_done:,}). Loading...")
            model = MaskablePPO.load(last_ckpt, env=venv, custom_objects=custom_objects)
        elif cfg.resume and bc_ckpt.exists():
            print(f"\n[Resume] Found BC checkpoint at {bc_ckpt}. Loading...")
            model = MaskablePPO.load(bc_ckpt, env=venv, custom_objects=custom_objects)
        else:
            # ===================================================================
            # Stage 3A: Collection, Elite Soft BC, Offline Critic
            # ===================================================================
            print("\n=======================================================")
            print("STAGE 3A: Trajectory Collection & Elite Warm Start")
            print("=======================================================")
            if cfg.warm_start_from and Path(cfg.warm_start_from).exists():
                print(f"[Stage 3A] Warm-starting directly from {cfg.warm_start_from}; skipping dataset collection.")
                dataset = None
            else:
                dataset = collect_diverse_dataset(cfg)

            print(f"\nInitializing MaskableActorCriticPolicy (share_features_extractor={cfg.share_features_extractor})...")
            temp_policy = MaskableActorCriticPolicy(
                observation_space=obs_space,
                action_space=act_space,
                lr_schedule=lambda p: cfg.bc_lr,
                **policy_kwargs,
            ).to(device)

            # Actor initialization / Warm start
            if cfg.warm_start_from and Path(cfg.warm_start_from).exists():
                print(f"\n[Stage 3A] Warm-starting model from {cfg.warm_start_from} (via expand_and_load_v25)...")
                prior_m = MaskablePPO.load(cfg.warm_start_from, custom_objects=custom_objects)
                expand_and_load_v25(temp_policy, prior_m, device=device)
                old_action_net = prior_m.policy.action_net
                if old_action_net.weight.shape[0] != temp_policy.action_net.weight.shape[0]:
                    print(f"  Mapping action_net from {old_action_net.weight.shape[0]} actions to {temp_policy.action_net.weight.shape[0]} actions...")
                    with torch.no_grad():
                        n_copy = min(old_action_net.weight.shape[0], temp_policy.action_net.weight.shape[0])
                        temp_policy.action_net.weight[:n_copy].copy_(old_action_net.weight[:n_copy])
                        temp_policy.action_net.bias[:n_copy].copy_(old_action_net.bias[:n_copy])
                        if old_action_net.weight.shape[0] == 53 and temp_policy.action_net.weight.shape[0] == 68:
                            temp_policy.action_net.weight[53:63].copy_(old_action_net.weight[0:10])
                            temp_policy.action_net.bias[53:63].copy_(old_action_net.bias[0:10])
                            temp_policy.action_net.weight[63:68].copy_(old_action_net.weight[23:28])
                            temp_policy.action_net.bias[63:68].copy_(old_action_net.bias[23:28])
                bc_stats = {"source": cfg.warm_start_from, "warm_started": True}
                critic_ev = 0.50
            elif cfg.actor_init_path and Path(cfg.actor_init_path).exists():
                print(f"\n[Stage 3A] Initializing actor directly from {cfg.actor_init_path} (keeping 0.688 nats entropy)...")
                prior_m = MaskablePPO.load(cfg.actor_init_path, custom_objects=custom_objects)
                if hasattr(temp_policy, "pi_features_extractor") and hasattr(prior_m.policy, "pi_features_extractor"):
                    temp_policy.pi_features_extractor.load_state_dict(prior_m.policy.pi_features_extractor.state_dict())
                temp_policy.mlp_extractor.policy_net.load_state_dict(prior_m.policy.mlp_extractor.policy_net.state_dict())
                old_action_net = prior_m.policy.action_net
                if old_action_net.weight.shape[0] == temp_policy.action_net.weight.shape[0]:
                    temp_policy.action_net.load_state_dict(old_action_net.state_dict())
                else:
                    print(f"  Mapping action_net from {old_action_net.weight.shape[0]} actions to {temp_policy.action_net.weight.shape[0]} actions...")
                    with torch.no_grad():
                        n_copy = min(old_action_net.weight.shape[0], temp_policy.action_net.weight.shape[0])
                        temp_policy.action_net.weight[:n_copy].copy_(old_action_net.weight[:n_copy])
                        temp_policy.action_net.bias[:n_copy].copy_(old_action_net.bias[:n_copy])
                        if old_action_net.weight.shape[0] == 53 and temp_policy.action_net.weight.shape[0] == 68:
                            temp_policy.action_net.weight[53:63].copy_(old_action_net.weight[0:10])
                            temp_policy.action_net.bias[53:63].copy_(old_action_net.bias[0:10])
                            temp_policy.action_net.weight[63:68].copy_(old_action_net.weight[23:28])
                            temp_policy.action_net.bias[63:68].copy_(old_action_net.bias[23:28])
                bc_stats = {"val_match": 0.8036, "val_entropy": 0.6881, "source": cfg.actor_init_path}
                # Offline Critic Pretraining
                critic_ev = offline_critic_pretrain(temp_policy, dataset, cfg, device)
            else:
                bc_stats = elite_soft_bc(temp_policy, dataset, cfg, device)
                # Offline Critic Pretraining
                critic_ev = offline_critic_pretrain(temp_policy, dataset, cfg, device)

            # Create fresh MaskablePPO and copy pretrained weights
            print("\nCreating base MaskablePPO model with SubprocVecEnv...")
            model = MaskablePPO(
                policy=MaskableActorCriticPolicy,
                env=venv,
                learning_rate=lr_schedule,
                n_steps=cfg.n_steps,
                batch_size=cfg.batch_size,
                n_epochs=cfg.n_epochs,
                gamma=cfg.gamma,
                gae_lambda=cfg.gae_lambda,
                clip_range=cfg.clip_range,
                ent_coef=cfg.ent_start,
                target_kl=cfg.target_kl,
                policy_kwargs=policy_kwargs,
                verbose=0,
                seed=cfg.seed,
                device=device,
            )
            model.policy.load_state_dict(temp_policy.state_dict())
            model.save(bc_ckpt)
            print(f"[Stage 3A] Pretrained policy and value head saved to {bc_ckpt}.")

            # Initial gate evaluation of policy on VAL2_SEEDS / VAL_SEEDS
            val_eval_pool = VAL2_SEEDS if (cfg.eval_games == 300 or cfg.total_steps >= 8_000_000) else VAL_SEEDS
            val_eval_seeds = list(val_eval_pool)[: cfg.eval_games]
            pool_name = "VAL2_SEEDS" if len(val_eval_seeds) == 300 else "VAL_SEEDS"
            print(f"\nEvaluating initial policy on {len(val_eval_seeds)} {pool_name}...")
            init_val = evaluate_policy_on_seeds(model, val_eval_seeds, tactical_mode=True)
            init_val["step"] = 0
            init_val["sps"] = 0.0
            init_val["elapsed_s"] = 0.0
            init_val["train_explained_variance"] = float(critic_ev)
            init_val["train_approx_kl"] = 0.0
            init_val["train_clip_fraction"] = 0.0
            init_val["bc_stats"] = bc_stats
            initial_eval_metrics = init_val
            print(f"  Initial {pool_name}: Mean Ante = {init_val['mean_ante']:.2f} ± {init_val['se_ante']:.2f} | "
                  f"A5={init_val['a5']} A6={init_val['a6']} A7={init_val['a7']} A8={init_val.get('a8', 0)} | Wins={init_val['wins']}/{len(val_eval_seeds)}")

        # ===================================================================
        # Stage 3B: Windows-Safe SubprocVecEnv PPO
        # ===================================================================
        if cfg.resume and hasattr(model, "num_timesteps"):
            steps_done = int(model.num_timesteps)

        remaining_steps = cfg.total_steps - steps_done
        if remaining_steps <= 0:
            print(f"\nTraining already reached target steps ({steps_done:,} >= {cfg.total_steps:,}).")
            return model

        print("\n=======================================================")
        print(f"STAGE 3B: SubprocVecEnv MaskablePPO ({cfg.n_envs} workers, remaining {remaining_steps:,} steps)")
        print(f"Rollout buffer: {cfg.n_envs * cfg.n_steps:,} | Batch size: {cfg.batch_size} | LR: {cfg.lr_start} -> {cfg.lr_end}")
        print("=======================================================")

        warmup_rollouts = 0 if (cfg.resume and steps_done >= cfg.actor_warmup_rollouts * (cfg.n_envs * cfg.n_steps)) else cfg.actor_warmup_rollouts
        if cfg.resume and warmup_rollouts == 0 and cfg.actor_warmup_rollouts > 0:
            print(f"[Resume] Skipping actor warmup (already completed {steps_done:,} steps).")

        warmup_cb = ActorWarmupCallback(
            warmup_rollouts=warmup_rollouts,
            rollout_size=cfg.n_envs * cfg.n_steps,
        )
        ent_cb = EntCoefCallback(
            total_steps=cfg.total_steps,
            ent_start=cfg.ent_start,
            ent_end=cfg.ent_end,
        )
        anneal_cb = ArchiveAnnealCallback(
            anneal_steps=min(1_200_000, cfg.total_steps),
            p_start=cfg.p_archive_start,
            p_end=cfg.p_archive_end,
        )
        val_eval_pool = VAL2_SEEDS if (cfg.eval_games == 300 or cfg.total_steps >= 8_000_000) else VAL_SEEDS
        val_eval_seeds = list(val_eval_pool)[: cfg.eval_games]
        gate_cb = ShopV2GateCallback(
            eval_every=cfg.eval_every,
            eval_games=cfg.eval_games,
            out_dir=cfg.out_dir,
            total_steps=cfg.total_steps,
            val_seeds=val_eval_seeds,
            initial_eval=initial_eval_metrics,
        )

        model.learn(
            total_timesteps=remaining_steps,
            reset_num_timesteps=False,
            callback=[warmup_cb, ent_cb, anneal_cb, gate_cb],
        )
    finally:
        venv.close()

    print(f"\n[Stage 3B] Training finished! Model saved to {out_path / 'last.zip'}.")
    if cfg.total_steps >= 100_000:
        print("\nRunning automated final evaluation on 300 untouched TEST_SEEDS...")
        evaluate_test_300(out_dir=cfg.out_dir, n_seeds=300)
    return model


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> ShopV2Config:
    parser = argparse.ArgumentParser(description="Train Shop Policy V2 (PR 3 Continuation)")
    parser.add_argument("--total-steps", type=int, default=3_000_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--n-steps", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--eval-every", type=int, default=250_000)
    parser.add_argument("--eval-games", type=int, default=100)
    parser.add_argument("--archive-path", type=str, default="rl_simple/runs/harvest_pr1/harvest_archive_v4.json.gz")
    parser.add_argument("--dataset-path", type=str, default="rl_simple/runs/shop_v2_5m/shop_v2_dataset.npz")
    parser.add_argument("--out-dir", type=str, default="rl_simple/runs/shop_v2_5m")
    parser.add_argument("--actor-init-path", type=str, default="")
    parser.add_argument("--actor-warmup-rollouts", type=int, default=4)
    parser.add_argument("--warm-start-from", type=str, default="rl_simple/runs/shop_v2_2m/last.zip")
    parser.add_argument("--win-bonus", type=float, default=6.0)
    parser.add_argument("--p-archive-start", type=float, default=0.0)
    parser.add_argument("--p-archive-end", type=float, default=0.0)
    parser.add_argument("--lr-start", type=float, default=8e-5)
    parser.add_argument("--lr-end", type=float, default=1.5e-5)
    parser.add_argument("--ent-start", type=float, default=0.015)
    parser.add_argument("--ent-end", type=float, default=0.004)
    parser.add_argument("--target-kl", type=float, default=0.025)
    parser.add_argument("--use-10k-seeds", action="store_true", default=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    return ShopV2Config(
        total_steps=args.total_steps,
        n_envs=args.n_envs,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        eval_every=args.eval_every,
        eval_games=args.eval_games,
        archive_path=args.archive_path,
        dataset_path=args.dataset_path,
        out_dir=args.out_dir,
        actor_init_path=args.actor_init_path,
        actor_warmup_rollouts=args.actor_warmup_rollouts,
        warm_start_from=args.warm_start_from,
        win_bonus=args.win_bonus,
        p_archive_start=args.p_archive_start,
        p_archive_end=args.p_archive_end,
        lr_start=args.lr_start,
        lr_end=args.lr_end,
        ent_start=args.ent_start,
        ent_end=args.ent_end,
        target_kl=args.target_kl,
        use_10k_seeds=args.use_10k_seeds,
        resume=args.resume,
        eval_test=args.eval_test,
        seed=args.seed,
    )


if __name__ == "__main__":
    cfg = parse_args()
    if cfg.eval_test:
        evaluate_test_300(cfg.out_dir, n_seeds=300)
    else:
        train_shop_v2(cfg)
