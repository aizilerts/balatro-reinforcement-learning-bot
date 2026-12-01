"""Training callbacks for reward breakdowns and fixed-seed evaluations."""

from __future__ import annotations

import csv
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from stable_baselines3.common.callbacks import BaseCallback, CallbackList

from action_history import PreviousActionObservation
from candidate_actions import CandidateActionObservation
from env_factory import DEFAULT_SHAPED_REWARD, make_env
from evaluate import _aggregate_action_counts, episode as evaluate_episode
from joker_features import JokerEffectObservation


class RewardComponentCallback(BaseCallback):
    """Accumulate per-transition reward terms into per-episode records."""

    def __init__(self, output_path: Path, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.output_path = output_path
        self._totals: list[Counter[str]] = []
        self._episode_rewards: list[float] = []
        self._stream: Any = None
        self._episode_index = 0

    def _on_training_start(self) -> None:
        self._totals = [Counter() for _ in range(self.training_env.num_envs)]
        self._episode_rewards = [0.0 for _ in range(self.training_env.num_envs)]
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = self.output_path.open("a", encoding="utf-8")

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        rewards = self.locals.get("rewards", [])
        dones = self.locals.get("dones", [])
        for index, info in enumerate(infos):
            components = info.get("reward_components", {})
            self._totals[index].update({key: float(value) for key, value in components.items()})
            if index < len(rewards):
                self._episode_rewards[index] += float(rewards[index])
            if index < len(dones) and dones[index]:
                totals = dict(self._totals[index])
                row = {
                    "timesteps": int(self.num_timesteps),
                    "episode": self._episode_index,
                    "episode_reward": self._episode_rewards[index],
                    "reward_components": totals,
                }
                self._stream.write(json.dumps(row) + "\n")
                self._stream.flush()
                for name, value in totals.items():
                    self.logger.record_mean(f"reward_components/{name}_episode", value)
                self._episode_index += 1
                self._totals[index] = Counter()
                self._episode_rewards[index] = 0.0
        return True

    def _on_training_end(self) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None


class FixedSeedEvaluationCallback(BaseCallback):
    """Evaluate periodic checkpoints on the same deterministic seed set."""

    def __init__(
        self,
        *,
        config: dict[str, Any],
        run_dir: Path,
        frequency: int,
        episodes: int,
        seed_start: int,
        reward_name: str = "blind_progress",
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        if frequency < 1 or episodes < 1:
            raise ValueError("evaluation frequency and episode count must be positive")
        self.config = config
        self.run_dir = run_dir
        self.frequency = int(frequency)
        self.episodes = int(episodes)
        self.seed_start = int(seed_start)
        self.reward_name = reward_name
        self.eval_env: Any = None
        self._next_evaluation = 0
        self._last_evaluated_step = -1

    def _on_training_start(self) -> None:
        env_cfg = self.config["environment"]

        def make_eval_env():
            env = make_env(
                reward_name=self.reward_name,
                reward_kwargs=env_cfg.get("reward_kwargs", DEFAULT_SHAPED_REWARD),
                max_steps=int(env_cfg["max_steps"]),
                seed_prefix=f"EVAL_{self.seed_start}",
                max_free_moves=int(env_cfg["max_free_moves"]),
                on_refusal=env_cfg["on_refusal"],
            )
            env = JokerEffectObservation(env)
            env = PreviousActionObservation(
                env,
                max_joker_swaps_per_blind=int(env_cfg.get("max_joker_swaps_per_blind", 5)),
            )
            return CandidateActionObservation(env)

        self.eval_env = make_eval_env()
        self._next_evaluation = (self.num_timesteps // self.frequency + 1) * self.frequency

    def _evaluate(self) -> None:
        step = int(self.num_timesteps)
        checkpoint_dir = self.run_dir / "evaluation" / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = checkpoint_dir / f"maskable_ppo_{step:09d}_steps.zip"
        self.model.save(checkpoint.with_suffix(""))

        rows = [
            evaluate_episode(self.eval_env, self.model, seed)
            for seed in range(self.seed_start, self.seed_start + self.episodes)
        ]
        output_dir = self.run_dir / "evaluation" / f"step_{step:09d}"
        output_dir.mkdir(parents=True, exist_ok=True)
        numeric = lambda key: statistics.fmean(float(row[key]) for row in rows)
        all_actions: Counter[str] = Counter()
        for row in rows:
            all_actions.update(row["action_type_counts"])
        summary = {
            "checkpoint": str(checkpoint.resolve()),
            "timesteps": step,
            "reward": self.reward_name,
            "seed_start": self.seed_start,
            "episodes": self.episodes,
            "results": {
                "win_rate": numeric("won"),
                "mean_ante_reached": numeric("ante_reached"),
                "median_ante_reached": statistics.median(row["ante_reached"] for row in rows),
                "mean_blinds_beaten": numeric("blinds_beaten"),
                "mean_return": numeric("return"),
                "mean_episode_steps": numeric("steps"),
                "refused_actions": sum(bool(row["refused"]) for row in rows),
            },
            "action_type_counts": dict(all_actions),
            "action_counts_by_phase": _aggregate_action_counts(rows, "action_counts_by_phase"),
            "action_counts_by_ante": _aggregate_action_counts(rows, "action_counts_by_ante"),
            "episode_results": rows,
        }
        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        with (output_dir / "episodes.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        for name, value in summary["results"].items():
            if isinstance(value, (int, float)):
                self.logger.record(f"eval/{name}", float(value))
        self._last_evaluated_step = step
        if self.verbose:
            print(
                f"Fixed-seed evaluation at {step} steps: "
                f"mean_blinds={summary['results']['mean_blinds_beaten']:.2f}, "
                f"win_rate={summary['results']['win_rate']:.3f}"
            )

    def _on_step(self) -> bool:
        if self.num_timesteps >= self._next_evaluation:
            self._evaluate()
            while self._next_evaluation <= self.num_timesteps:
                self._next_evaluation += self.frequency
        return True

    def _on_training_end(self) -> None:
        if self.num_timesteps != self._last_evaluated_step:
            self._evaluate()
        if self.eval_env is not None:
            self.eval_env.close()
            self.eval_env = None


def make_diagnostics_callback(
    *,
    config: dict[str, Any],
    run_dir: Path,
    enabled: bool = True,
) -> CallbackList:
    if not enabled:
        return CallbackList([])
    diag = config.get("diagnostics", {})
    callbacks: list[BaseCallback] = [
        RewardComponentCallback(run_dir / "diagnostics" / "reward_components.jsonl")
    ]
    evaluation = diag.get("checkpoint_evaluation", {})
    if evaluation.get("enabled", True):
        callbacks.append(
            FixedSeedEvaluationCallback(
                config=config,
                run_dir=run_dir,
                frequency=int(evaluation.get("frequency", 50_000)),
                episodes=int(evaluation.get("episodes", 20)),
                seed_start=int(evaluation.get("seed_start", config["evaluation"]["seed_start"])),
                reward_name=str(evaluation.get("reward", config["evaluation"].get("reward", "blind_progress"))),
                verbose=1,
            )
        )
    return CallbackList(callbacks)
