"""The BC -> RL handoff: critic warmup, then a decaying KL anchor to BC.

BC leaves a strong actor and an uncalibrated critic.  Running PPO straight away
lets noisy advantage estimates overwrite the actor in the first few updates, and
the actor is the part BC got right (playing hands, clearing antes 1-2).  So the
handoff has two stages:

1. :class:`CriticWarmupCallback` freezes the actor -- the policy head, the
   action head and the shared feature extractor -- and trains only the value
   head until ``explained_variance`` clears a threshold, with a hard rollout cap
   so the run cannot spend itself frozen.
2. :class:`KLAnchoredMaskablePPO` adds ``beta * KL(pi_theta || pi_BC)`` to the
   PPO loss against a frozen copy of the BC policy, annealing ``beta`` linearly
   to exactly 0 over the first ``kl_frac`` of the run.  Once beta is 0 nothing
   holds the shop policy to the greedy habits any more.

The KL is a **loss** term, never a reward term: it does not enter returns, the
advantage or the value target.
"""

from __future__ import annotations

import numpy as np
import torch as th
import torch.nn.functional as F
from gymnasium import spaces

from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import explained_variance


class KLAnchoredMaskablePPO(MaskablePPO):
    """``MaskablePPO`` with a decaying KL penalty to a frozen BC policy.

    ``train`` is sb3-contrib 2.9.2's implementation with one term added to the
    loss, so action masking, ``target_kl`` early stopping, clipping, advantage
    normalisation and logging all behave exactly as upstream.  If
    ``sb3-contrib`` is upgraded, diff this method against the installed version.
    """

    def __init__(
        self,
        *args,
        kl_beta: float = 0.0,
        kl_frac: float = 0.0,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.kl_beta0 = float(kl_beta)
        self.kl_frac = float(kl_frac)
        # When the actor was unfrozen.  The anneal runs from here, not from
        # step 0: during the critic warmup the actor cannot move, so a KL term
        # there is exactly zero and its whole budget would be spent doing
        # nothing.  ``None`` means "still frozen", hence beta 0.
        self.kl_start_step: int | None = None
        # Original run length, kept across a resume: SB3 rewrites
        # ``_total_timesteps`` to the remaining budget, which would otherwise
        # shorten the anneal horizon and end the KL early.
        self._kl_total: int | None = None
        self._bc_anchor: MaskablePPO | None = None
        self.bc_kls: list[float] = []

    # -- anchor -------------------------------------------------------------
    def set_bc_anchor(self, policy) -> None:
        """Freeze ``policy`` and use it as the KL reference."""
        for param in policy.parameters():
            param.requires_grad_(False)
        policy.set_training_mode(False)
        self._bc_anchor = policy

    def start_kl_anneal(self, step: int) -> None:
        """Begin the anneal now (the critic warmup just unfroze the actor)."""
        if self.kl_start_step is None:
            self.kl_start_step = int(step)

    def kl_beta(self) -> float:
        """Penalty weight: ``kl_beta0`` when the actor unfreezes, 0 after ``kl_frac``.

        ``kl_frac`` is a fraction of the whole run, measured from the unfreeze,
        so the anchor is active exactly while the actor is learning to leave
        the BC distribution -- and is provably 0 by the end.
        """
        if self._bc_anchor is None or self.kl_beta0 <= 0.0 or self.kl_frac <= 0.0:
            return 0.0
        if self.kl_start_step is None:
            return 0.0
        total = self._kl_total or int(getattr(self, "_total_timesteps", 0) or 1)
        horizon = max(1.0, self.kl_frac * float(total))
        elapsed = float(self.num_timesteps - self.kl_start_step)
        return self.kl_beta0 * max(0.0, 1.0 - elapsed / horizon)

    def _kl_to_bc(self, observations, action_masks) -> th.Tensor:
        """``KL(pi_theta || pi_BC)`` per minibatch, masked to legal actions.

        Computed from the action probabilities rather than
        ``torch.distributions.kl_divergence`` so it works with the masked
        categorical, whose support differs between states.
        """
        with th.no_grad():
            bc = self._bc_anchor.get_distribution(observations, action_masks=action_masks)
            q = bc.distribution.probs.detach()
        p = self.policy.get_distribution(observations, action_masks=action_masks).distribution.probs
        return th.sum(p * (th.log(p.clamp_min(1e-8)) - th.log(q.clamp_min(1e-8))), dim=-1).mean()

    # -- pickling -----------------------------------------------------------
    def save(self, path, exclude=None, include=None):  # type: ignore[override]
        """Save without the anchor, so checkpoints stay loadable as plain PPO."""
        anchor, self._bc_anchor = self._bc_anchor, None
        try:
            return super().save(path, exclude=exclude, include=include)
        finally:
            self._bc_anchor = anchor

    # -- PPO update, plus the KL term --------------------------------------
    def train(self) -> None:
        """sb3-contrib 2.9.2 ``MaskablePPO.train`` + ``beta * KL(pi || pi_BC)``."""
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)  # type: ignore[operator]
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)  # type: ignore[operator]

        beta = self.kl_beta()
        entropy_losses: list[float] = []
        pg_losses, value_losses, clip_fractions = [], [], []
        kl_terms: list[float] = []
        continue_training = True

        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = rollout_data.actions.long().flatten()

                values, log_prob, entropy = self.policy.evaluate_actions(
                    rollout_data.observations,
                    actions,
                    action_masks=rollout_data.action_masks,
                )
                values = values.flatten()
                advantages = rollout_data.advantages
                if self.normalize_advantage:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                ratio = th.exp(log_prob - rollout_data.old_log_prob)
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()

                pg_losses.append(policy_loss.item())
                clip_fraction = th.mean((th.abs(ratio - 1) > clip_range).float()).item()
                clip_fractions.append(clip_fraction)

                if self.clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = rollout_data.old_values + th.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                    )
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())

                if entropy is None:
                    entropy_loss = -th.mean(-log_prob)
                else:
                    entropy_loss = -th.mean(entropy)
                entropy_losses.append(entropy_loss.item())

                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss

                # The anchor: pull the policy distribution back toward BC while
                # beta is non-zero.  Identical to 0 once the anneal finishes.
                if beta > 0.0:
                    kl = self._kl_to_bc(rollout_data.observations, rollout_data.action_masks)
                    loss = loss + beta * kl
                    kl_terms.append(float(kl.item()))

                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = th.mean((th.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)

                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(f"Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}")
                    break

                self.policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(
            self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten()
        )
        self.bc_kls.extend(kl_terms)

        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        self.logger.record("train/kl_beta", beta)
        if kl_terms:
            self.logger.record("train/bc_kl", float(np.mean(kl_terms)))
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)


class CriticWarmupCallback(BaseCallback):
    """Freeze the actor after BC and train only the critic until V is useful.

    The actor is ``features_extractor`` + ``mlp_extractor.policy_net`` +
    ``action_net``; the value head (``mlp_extractor.value_net`` + ``value_net``)
    stays trainable throughout.  With the value head alone taking gradient,
    PPO's update is a plain regression on the shaped returns, so the BC weights
    survive the first, noisiest advantages.

    Unfreezing happens at the first rollout end (after ``min_rollouts``) where
    ``explained_variance`` clears ``ev_target``, or forcibly at
    ``max_rollouts`` so a run cannot spend its whole budget frozen.
    """

    def __init__(
        self,
        min_rollouts: int = 5,
        max_rollouts: int = 10,
        ev_target: float = 0.5,
    ) -> None:
        super().__init__(verbose=0)
        self.min_rollouts = max(1, int(min_rollouts))
        self.max_rollouts = max(self.min_rollouts, int(max_rollouts))
        self.ev_target = float(ev_target)
        self.rollouts = 0
        self.frozen = True
        self.history: list[dict] = []

    def _actor_params(self):
        policy = self.model.policy
        for group in (
            getattr(policy, "features_extractor", None),
            getattr(getattr(policy, "mlp_extractor", None), "policy_net", None),
            getattr(policy, "action_net", None),
        ):
            if group is not None:
                for param in group.parameters():
                    yield param

    def _explained_variance(self) -> float | None:
        value = self.model.logger.name_to_value.get("train/explained_variance")
        return None if value is None else float(value)

    def _set_frozen(self, frozen: bool) -> None:
        for param in self._actor_params():
            param.requires_grad_(not frozen)
        self.frozen = bool(frozen)
        self.history.append({
            "rollout": self.rollouts,
            "step": int(self.num_timesteps),
            "frozen": self.frozen,
            "explained_variance": self._explained_variance(),
        })

    def _on_step(self) -> bool:
        return True

    def _on_training_start(self) -> None:
        self._set_frozen(True)

    def _on_rollout_end(self) -> None:
        self.rollouts += 1
        if not self.frozen or self.rollouts < self.min_rollouts:
            return
        ev = self._explained_variance()
        if self.rollouts >= self.max_rollouts or (ev is not None and ev >= self.ev_target):
            self._set_frozen(False)
            # The KL budget starts here, so it is not consumed while the actor
            # could not move anyway.
            if hasattr(self.model, "start_kl_anneal"):
                self.model.start_kl_anneal(self.num_timesteps)


__all__ = ["CriticWarmupCallback", "KLAnchoredMaskablePPO"]
