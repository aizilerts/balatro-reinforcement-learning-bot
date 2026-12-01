"""Run driver: walks a :class:`~rl_upgrade.sim.Run` through every phase.

The engine's phases are blind select -> hand select -> round eval -> shop ->
(next blind).  Pack opening appears inside a shop when a booster is bought.
:class:`ScriptedAgent` routes each phase to the right component; the rest of
the package only has to implement ``act(run)``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from jackdaw.core.game import IllegalActionError
from jackdaw.engine.actions import CashOut, NextRound, PlayHand, SelectBlind, SkipPack

from .sim import Run, phase_of


class Agent(Protocol):
    def act(self, run: Run) -> Any: ...


class ShopperLike(Protocol):
    def select_blind(self, run: Run) -> None: ...
    def shop_action(self, run: Run) -> None: ...
    def pack_action(self, run: Run) -> None: ...


@dataclass
class EpisodeResult:
    seed: str
    won: bool
    ante_reached: int
    death_ante: int | None
    death_blind: str | None
    steps: int
    duration_s: float
    dollars: int
    jokers: tuple[str, ...] = ()
    blind_trace: list[tuple[int, int, str, float, int]] = field(default_factory=list)
    agent: str = ""

    def as_row(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "won": self.won,
            "ante": self.ante_reached,
            "death_ante": self.death_ante,
            "death_blind": self.death_blind,
            "steps": self.steps,
            "duration_s": self.duration_s,
            "dollars": self.dollars,
            "jokers": ",".join(self.jokers),
            "agent": self.agent,
        }


class ScriptedAgent:
    """Routes each phase to the player / shopper."""

    def __init__(self, player: Any, shopper: ShopperLike | None = None) -> None:
        self.player = player
        self.shopper = shopper

    def act(self, run: Run) -> Any:
        phase = phase_of(run.game)
        if phase == "selecting_hand":
            return self.player.act(run)
        if phase == "round_eval":
            run.step(CashOut())
            return None
        if phase == "blind_select":
            if self.shopper is not None:
                self.shopper.select_blind(run)
            else:
                run.step(SelectBlind())
            return None
        if phase == "shop":
            if self.shopper is not None:
                self.shopper.shop_action(run)
            else:
                run.step(NextRound())
            return None
        if phase == "pack_opening":
            if self.shopper is not None:
                self.shopper.pack_action(run)
            else:
                run.step(SkipPack())
            return None
        return None


def _force_progress(run: Run) -> None:
    """Never let a stuck decision point stall a run."""
    phase = phase_of(run.game)
    defaults = {
        "round_eval": CashOut,
        "shop": NextRound,
        "blind_select": SelectBlind,
        "pack_opening": SkipPack,
    }
    if phase == "selecting_hand":
        try:
            run.step(PlayHand(card_indices=(0,)))
        except IllegalActionError:
            pass
        return
    cls = defaults.get(phase)
    if cls is not None:
        try:
            run.step(cls())
        except IllegalActionError:
            pass


def play_run(
    agent: Agent,
    seed: str | int,
    run: Run | None = None,
    max_steps: int = 4000,
    observer: Callable[[Run], None] | None = None,
    name: str = "",
) -> EpisodeResult:
    """Play one run, calling ``observer(run)`` at every decision point."""
    if run is None:
        run = Run.new(seed)
    t0 = time.perf_counter()
    trace: list[tuple[int, int, str, float, int]] = []
    last_round = -1
    amax = run.ante
    stalls = 0

    while not run.done and run.steps < max_steps:
        phase = phase_of(run.game)
        if observer is not None:
            try:
                observer(run)
            except Exception:
                pass
        if phase == "blind_select" and run.round != last_round:
            last_round = run.round
            try:
                trace.append(
                    (run.ante, run.round, run.game.blind.key or "", float(run.game.blind.chips or 0),
                     int(run.dollars))
                )
            except Exception:
                pass
        amax = max(amax, run.ante)
        before = run.steps
        try:
            agent.act(run)
        except IllegalActionError:
            _force_progress(run)
        if run.steps == before:
            stalls += 1
            _force_progress(run)
            if stalls > 20:
                break
        else:
            stalls = 0
        amax = max(amax, run.ante)

    duration = time.perf_counter() - t0
    return EpisodeResult(
        seed=str(run.seed),
        won=bool(run.won),
        ante_reached=int(amax),
        death_ante=run.death_ante,
        death_blind=run.death_blind,
        steps=int(run.steps),
        duration_s=duration,
        dollars=int(run.dollars),
        jokers=tuple(str(j.key) for j in run.game.jokers),
        blind_trace=trace,
        agent=name or type(agent).__name__,
    )


def play_from_snapshot(
    agent: Agent,
    snapshot: dict,
    seed: str | None = None,
    max_steps: int = 4000,
    observer: Callable[[Run], None] | None = None,
    name: str = "",
) -> EpisodeResult:
    """Resume a saved mid-run situation (checkpoint restart)."""
    run = Run.from_snapshot(snapshot, seed=seed)
    return play_run(agent, seed or run.seed, run=run, max_steps=max_steps,
                    observer=observer, name=name)


__all__ = ["Agent", "EpisodeResult", "ScriptedAgent", "ShopperLike", "play_from_snapshot", "play_run"]
