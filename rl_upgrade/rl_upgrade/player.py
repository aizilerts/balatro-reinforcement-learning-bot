"""The player: one round, played by lookahead search.

Implements the plan's levels 3A-3E:

* **3A** enumerate every 1-5 card play, exact engine score (218 for a full hand);
* **3B** sample imagined draws with one shuffle shared by every candidate;
* **3C** play the imagined round out, then rate the *post-round* state with
  the fortune teller instead of only chasing the current score;
* **3D** order the jokers first (free actions) so every candidate is scored in
  the best arrangement;
* **3E** keep only moves within ``epsilon`` of the best clear probability and
  pick the one the fortune teller likes best; ``epsilon`` shrinks with ante.

Speed: the *real* decision gets the full exact scan; rollouts use a ~15-combo
shortlist (:func:`quick_best_play`) because they run hundreds of times, and
the sample count comes from a per-decision budget so tight rounds get more
rollouts than easy ones.
"""

from __future__ import annotations

import math
import random
import time
import zlib
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Sequence

import numpy as np

from jackdaw.core.game import Game, IllegalActionError
from jackdaw.engine.actions import (
    Action,
    Discard,
    PlayHand,
    SellCard,
    SwapJokersLeft,
    UseConsumable,
)

from .features import context_from_run
from .joker_value import SCALING, UTILITY, joker_power, joker_stats, owned_stats
from .sim import (
    PlayOption,
    Run,
    ShuffleSampler,
    best_play,
    card_usefulness,
    choose_discard_indices,
    has_growth_joker,
    phase_of,
    quick_best_play,
    shortlist_combos,
    simulate_action,
)

#: Bosses whose effect is cleared by selling a joker.  The engine calls
#: Verdant Leaf ``bl_final_leaf`` (see jackdaw's boss_blinds scenario table);
#: getting this string wrong silently disables the sell candidate.
SELL_BOSSES = frozenset({"bl_final_leaf"})


# ---------------------------------------------------------------------------
# Candidate scoring
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScoredCombo:
    combo: tuple[int, ...]
    score: float
    hand_type: str


def score_all_combos(
    game: Game,
    forced: int | None = None,
    max_cards: int = 5,
) -> list[ScoredCombo]:
    """Exact engine score for every legal 1-5 card play (218 for a full hand)."""
    n = len(game.hand)
    out: list[ScoredCombo] = []
    for k in range(1, min(max_cards, n) + 1):
        for combo in combinations(range(n), k):
            if forced is not None and forced not in combo:
                continue
            try:
                sc = game.preview_play(combo)
            except IllegalActionError:
                continue
            out.append(ScoredCombo(combo, float(sc.total), sc.hand_type))
    out.sort(key=lambda c: c.score, reverse=True)
    return out


def dedupe_combos(scored: Sequence[ScoredCombo], k: int) -> list[ScoredCombo]:
    """Top ``k`` distinct card sets plus the best single-card (growth) play.

    ``k <= 0`` means "no plays at all".  The trailing growth play must not
    survive that request: :func:`enumerate_candidates` asks for zero plays in
    exactly the state where the player is behind and has to dig, and a leaked
    play carries a non-negative score against every discard's ``-1``, so it
    wins the tie-break and the player throws a lone card instead of discarding.
    """
    if k <= 0:
        return []
    seen: set[frozenset[int]] = set()
    out: list[ScoredCombo] = []
    for c in scored:
        if len(out) >= k:
            break
        key = frozenset(c.combo)
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    singles = [c for c in scored if len(c.combo) == 1 and frozenset(c.combo) not in seen]
    if singles:
        out.append(singles[0])
    return out


def _flush_keep(hand: Sequence[Any]) -> set[int]:
    by_suit: dict[str, list[int]] = {}
    for i, c in enumerate(hand):
        by_suit.setdefault(c.suit, []).append(i)
    if not by_suit:
        return set()
    idxs = max(by_suit.values(), key=len)
    if len(idxs) < 2:
        return set()
    ranked = sorted(idxs, key=lambda i: card_usefulness(hand[i]), reverse=True)
    return set(ranked[:5])


def _rank_keep(hand: Sequence[Any]) -> set[int]:
    by_rank: dict[str, list[int]] = {}
    for i, c in enumerate(hand):
        by_rank.setdefault(c.rank, []).append(i)
    if not by_rank:
        return set()
    idxs = max(by_rank.values(), key=len)
    return set(idxs) if len(idxs) >= 2 else set()


@dataclass(frozen=True)
class Candidate:
    kind: str                      # "play" | "discard" | "sell"
    action: Action
    label: str
    combo: tuple[int, ...] = ()
    score: float = 0.0


def enumerate_candidates(
    game: Game,
    best: PlayOption,
    scored: Sequence[ScoredCombo] | None = None,
    max_plays: int = 6,
    max_discards: int = 4,
    allow_sells: bool = True,
    allow_discards: bool = True,
) -> list[Candidate]:
    """Plays, discards and (rarely) a joker sale, deduplicated."""
    mask = _safe_mask(game)
    forced = mask.forced_card if mask is not None else None
    if scored is None:
        scored = score_all_combos(game, forced=forced)
    hand = game.hand
    cands: list[Candidate] = []

    for sc in dedupe_combos(scored, max_plays):
        label = f"play:{sc.hand_type}:{','.join(map(str, sc.combo))}"
        cands.append(Candidate("play", PlayHand(card_indices=sc.combo), label, sc.combo, sc.score))

    if allow_discards and game.discards_left > 0 and mask is not None and bool(mask.type_mask[1]):
        keep = set(best.combo)
        raw: list[tuple[int, ...]] = [choose_discard_indices(game, keep=keep, forced=forced)]
        fl = _flush_keep(hand)
        if fl:
            raw.append(choose_discard_indices(game, keep=fl, forced=forced))
        rk = _rank_keep(hand)
        if rk:
            raw.append(choose_discard_indices(game, keep=rk, forced=forced))
        worst = raw[0]
        if worst:
            raw.append(tuple(sorted(worst[:1])))
            raw.append(tuple(sorted(worst[:3])))
        seen: set[tuple[int, ...]] = set()
        for d in raw:
            d = tuple(sorted(set(d)))
            if not d or d in seen or len(d) > 5:
                continue
            seen.add(d)
            cands.append(Candidate("discard", Discard(card_indices=d), f"discard:{','.join(map(str, d))}", (), -1.0))
            if len(seen) >= max_discards:
                break

    # Gate on the *active* blind, not the upcoming boss: during the ante's
    # small/big blinds `boss_key()` already reports the boss, and selling a
    # joker there is just a wasted action.
    active_blind = str(getattr(game.blind, "key", "") or "")
    if allow_sells and active_blind in SELL_BOSSES and game.jokers:
        weak = min(range(len(game.jokers)), key=lambda i: card_usefulness(game.jokers[i]))
        cands.append(
            Candidate(
                "sell", SellCard(area="jokers", card_index=weak),
                f"sell:{game.jokers[weak].key}", (), -1.0,
            )
        )
    return cands


def _safe_mask(game: Game):
    try:
        from jackdaw.env import get_action_mask

        return get_action_mask(game)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Joker ordering
# ---------------------------------------------------------------------------


def _joker_tier(joker: Any) -> int:
    try:
        from .joker_value import joker_stats
        xm, m, c = joker_stats(joker)
    except Exception:
        return 0
    if xm > 1.001:
        return 2
    if m > 0:
        return 1
    if c > 0:
        return 0
    return 0


def _swaps_for(n_jokers: int, target_order: Sequence[int]) -> list[Action]:
    """Adjacent swaps that realise ``target_order`` (indices of current jokers)."""
    cur = list(range(n_jokers))
    actions: list[Action] = []
    for pos, want in enumerate(target_order):
        j = cur.index(want, pos)
        while j > pos:
            actions.append(SwapJokersLeft(idx=j))
            cur[j - 1], cur[j] = cur[j], cur[j - 1]
            j -= 1
    return actions


def _score_order(game: Game, order: Sequence[int], combo: tuple[int, ...]) -> float:
    g = game.clone()
    for a in _swaps_for(len(game.jokers), order):
        try:
            g.step(a)
        except IllegalActionError:
            return -1.0
    try:
        return float(g.preview_play(combo).total)
    except IllegalActionError:
        return -1.0


POSITIONAL_JOKERS = frozenset({"j_blueprint", "j_brainstorm", "j_ceremonial"})


def has_positional_or_xmult(jokers: Sequence[Any]) -> bool:
    """True if any joker is positional (Blueprint, Brainstorm, Ceremonial) or has x_mult > 1."""
    from .joker_value import joker_stats
    for j in jokers:
        key = str(getattr(j, "key", "") or "")
        if key in POSITIONAL_JOKERS:
            return True
        try:
            if joker_stats(j)[0] > 1.001:
                return True
        except Exception:
            pass
    return False


def optimize_joker_order(
    game: Game,
    play_hint: tuple[int, ...] | None = None,
    max_evals: int = 24,
) -> list[Action]:
    """Hill-climb adjacent joker swaps to maximise the score of ``play_hint``.

    Starts from the repo's scripted heuristic (chips -> flat mult -> xMult,
    ascending) and then climbs; this fixes Blueprint, Brainstorm and
    Ceremonial Dagger, whose correct slots the static heuristic gets wrong.
    Returns [] when the current order is already at least as good.
    """
    n = len(game.jokers)
    if n < 2:
        return []
    if play_hint is None:
        play_hint = best_play(game).combo
    if not play_hint:
        return []

    tiers = [_joker_tier(j) for j in game.jokers]
    start = sorted(range(n), key=lambda i: (tiers[i], i))
    best_order = list(start)
    best_score = _score_order(game, best_order, play_hint)
    current_score = _score_order(game, list(range(n)), play_hint)
    evals = 2
    improved = True
    while improved and evals < max_evals:
        improved = False
        for i in range(n - 1):
            cand = list(best_order)
            cand[i], cand[i + 1] = cand[i + 1], cand[i]
            s = _score_order(game, cand, play_hint)
            evals += 1
            if s > best_score + 1e-9:
                best_score, best_order, improved = s, cand, True
            if evals >= max_evals:
                break
    if best_score <= current_score + 1e-9:
        return []
    return _swaps_for(n, best_order)


# ---------------------------------------------------------------------------
# Search player
# ---------------------------------------------------------------------------


@dataclass
class DecisionInfo:
    phase: str
    candidates: int
    samples: int
    simulations: int
    elapsed_s: float
    early_exit: bool
    chosen: str
    p_clear: dict[str, float] = field(default_factory=dict)
    mean_value: dict[str, float] = field(default_factory=dict)
    #: The conservative clear probability that actually ranks candidates.
    p_eff: dict[str, float] = field(default_factory=dict)


class SearchPlayer:
    """Plays a round by lookahead, optionally guided by a fortune teller."""

    def __init__(
        self,
        value: Any = None,
        epsilon: float = 0.10,
        samples: int = 8,
        budget: int = 32,
        max_play_candidates: int = 6,
        max_discard_candidates: int = 4,
        allow_discards: bool = True,
        order_jokers: bool = True,
        allow_sells: bool = True,
        fallback_when_no_value: bool = True,
        no_discard_when_on_track: bool = True,
        follow_scripted_choice: bool = True,
        legacy_tiebreak: bool = False,
        seed: int = 0,
    ) -> None:
        self.value = value
        self.fallback_when_no_value = bool(fallback_when_no_value)
        self.no_discard_when_on_track = bool(no_discard_when_on_track)
        self.follow_scripted_choice = bool(follow_scripted_choice)
        #: Ablation switch: restore the old "highest mean_value inside the band"
        #: tie-break, i.e. the rule the score/p_eff tie-break replaced.
        self.legacy_tiebreak = bool(legacy_tiebreak)
        self.epsilon = float(epsilon)
        self.samples = int(samples)
        self.budget = int(budget)
        self.max_play_candidates = int(max_play_candidates)
        self.max_discard_candidates = int(max_discard_candidates)
        self.allow_discards = bool(allow_discards)
        self.order_jokers = bool(order_jokers)
        self.allow_sells = bool(allow_sells)
        self.seed = int(seed)
        self.last_info: DecisionInfo | None = None
        self.decisions = 0
        self.simulations = 0
        self.order_decisions = 0

    # -- public API --------------------------------------------------------
    def act(self, run: Run) -> DecisionInfo:
        """Use held planets, order the jokers if worthwhile, apply the action."""
        t0 = time.perf_counter()
        game = run.game
        if phase_of(game) != "selecting_hand":
            info = DecisionInfo(phase_of(game), 0, 0, 0, 0.0, True, "noop")
            self.last_info = info
            return info

        use_planets(run)

        if self.order_jokers and len(game.jokers) >= 2:
            best_now = best_play(game, forced=_forced(game))
            for a in optimize_joker_order(game, best_now.combo):
                try:
                    run.step(a)
                    self.order_decisions += 1
                except IllegalActionError:
                    break

        actions, info = self.choose(run)
        info.elapsed_s += time.perf_counter() - t0
        for a in actions:
            try:
                run.step(a)
            except IllegalActionError:
                if isinstance(a, PlayHand):
                    fallback = best_play(run.game).combo or (0,)
                    run.step(PlayHand(card_indices=fallback))
                return info
        return info

    def choose(self, run: Run) -> tuple[list[Action], DecisionInfo]:
        """Pick the action for the current hand (no joker reordering)."""
        t0 = time.perf_counter()
        game = run.game
        if phase_of(game) != "selecting_hand":
            info = DecisionInfo(phase_of(game), 0, 0, 0, 0.0, True, "noop")
            self.last_info = info
            return [], info

        forced = _forced(game)
        scored = score_all_combos(game, forced=forced)
        if scored:
            best = PlayOption(scored[0].combo, scored[0].score, scored[0].hand_type)
        else:
            best = best_play(game, forced=forced)
        remaining = float(game.blind.chips) - float(game.chips)

        # A play that clears the blind is never worth searching: discarding or
        # playing something smaller only adds variance, and the money term of
        # the value function is then pure sampling noise.  Take the highest
        # scoring clearing play (levels the hand up for later rounds too).
        # Without a fortune teller the plan's objective is only "maximize the
        # chance of clearing, break ties by money".  The sampler estimates that
        # chance noisily, and at equal compute the deterministic threshold rule
        # below is strictly better at it, so the bootstrap player uses that rule
        # and the lookahead only turns on once a value network can price the
        # *post-round* state (which is where search pays for itself).
        if self.value is None and self.fallback_when_no_value:
            return self._greedy_fallback(run, scored)

        # (Growth jokers are the exception: Green Joker's stored mult is worth
        # more than the highest score now, so those rounds go through search.)
        if remaining > 0 and not has_growth_joker(game):
            clearing = [c for c in scored if c.score >= remaining]
            if clearing:
                pick = max(clearing, key=lambda c: c.score)
                label = f"play:{pick.hand_type}:{','.join(map(str, pick.combo))}"
                info = DecisionInfo(
                    phase_of(game), len(clearing), 0, 0, time.perf_counter() - t0,
                    True, label, {label: 1.0}, {label: 1.0},
                )
                self.last_info = info
                self.decisions += 1
                return [PlayHand(card_indices=pick.combo)], info

        # Early exit: this play clears with room to spare and nothing carries
        # value into the next round, so search would only add noise.
        if best.score >= remaining * 1.5 and remaining > 0 and not has_growth_joker(game):
            label = f"play:{best.hand_type}:{','.join(map(str, best.combo))}"
            info = DecisionInfo(
                phase_of(game), 1, 0, 0, time.perf_counter() - t0, True, label,
                {label: 1.0}, {label: 1.0},
            )
            self.last_info = info
            self.decisions += 1
            return [PlayHand(card_indices=best.combo)], info

        # When the round is already on track (the best play covers half of what
        # is left), a discard is a variance play: it only helps if it improves
        # the clear chance by more than the sampler can resolve.  The plan's
        # epsilon rule would say the same thing with infinite samples; with a
        # handful, the safe reading is "do not throw cards away on noise".
        on_track_now = remaining > 0 and best.score >= 0.5 * remaining
        discard_limit = self.max_discard_candidates if self.allow_discards else 0
        if on_track_now and self.no_discard_when_on_track:
            discard_limit = 0

        # The rollout that prices a candidate finishes the round with the
        # scripted rule, so a candidate is only comparable to its siblings if
        # the real agent would also stay in that category.  If the scripted
        # rule would dig (far behind), compare discards only; otherwise
        # compare plays only.  Search then improves *which* card set to use,
        # which is where the value function has something to say, instead of
        # second-guessing the category on a handful of samples.
        if self.follow_scripted_choice and remaining > 0 and not has_growth_joker(game):
            behind = best.score < 0.5 * remaining and game.discards_left > 0 \
                and self.allow_discards
            keep = "discard" if behind else "play"
            plays = self.max_play_candidates if keep == "play" else 0
            discards = discard_limit if keep == "discard" else 0
        else:
            plays, discards = self.max_play_candidates, discard_limit

        cands = enumerate_candidates(
            game, best, scored=scored,
            max_plays=plays,
            max_discards=discards,
            allow_sells=self.allow_sells,
            allow_discards=self.allow_discards,
        )
        if not cands:
            combo = best.combo or (0,)
            info = DecisionInfo(phase_of(game), 0, 0, 0, 0.0, True, "forced")
            self.last_info = info
            return [PlayHand(card_indices=combo)], info

        n_samples = max(1, min(self.samples, self.budget // max(1, len(cands))))
        sampler_seed = zlib.crc32(f"{run.seed}:{run.steps}:{self.seed}".encode())
        sampler = ShuffleSampler(run, n_samples, seed=sampler_seed)
        ctx = context_from_run(run)

        stats = _Stats()
        for target in self._sample_plan(len(cands), n_samples):
            for ci, cand in enumerate(cands):
                while stats.count(ci) < target:
                    base = sampler.base_cached(stats.count(ci))
                    res = simulate_action(
                        base, cand.action, value_fn=self.value, ctx=ctx,
                        allow_discards=self.allow_discards,
                    )
                    stats.add(ci, res)
                    self.simulations += 1

        # A discard has to be *clearly* better to be worth it while the round
        # is already on track: with a handful of samples a lucky draw otherwise
        # looks like a plan and the run burns its discards for nothing.
        on_track = remaining > 0 and best.score >= 0.5 * remaining
        # Use a conservative lower bound on the clear probability, not the raw
        # sample mean: with 3-8 samples a single lucky draw (1/4) otherwise
        # reads as a 25% plan and search burns the run on it.  A play that
        # already reaches the target is a guaranteed clear and gets 1.0.
        p_eff = {
            ci: stats.p_lower(ci) - (0.25 if (on_track and cands[ci].kind == "discard") else 0.0)
            for ci in range(len(cands))
        }
        for ci, c in enumerate(cands):
            if c.kind == "play" and remaining > 0 and c.score >= remaining:
                p_eff[ci] = 1.0
        p_best = max(p_eff.values())
        eps = self.epsilon_for_ante(run.ante)
        safe = [ci for ci in range(len(cands))
                if stats.count(ci) > 0 and p_eff[ci] >= p_best - eps]
        if not safe:
            safe = [ci for ci in range(len(cands)) if stats.count(ci) > 0]

        if p_best < 0.5:
            # The round is probably lost.  Chasing a 1-in-8 discard line is
            # how search burns a run on a lucky sample; let the fortune teller
            # (or, without one, the immediate score) decide what the state
            # after this round is worth instead.  The epsilon filter is
            # deliberately ignored here: only the post-round value matters.
            pool = [ci for ci in range(len(cands)) if stats.count(ci) > 0]
            top_value = max(stats.mean_value(ci) for ci in pool)
            contenders = [ci for ci in pool if stats.mean_value(ci) >= top_value - 0.02]
            # Inside 0.02 the value estimates are indistinguishable (their
            # within-state spread is ~0.003), and every discard carries the same
            # score of -1, so the old key reduced to the *noisiest* mean_value:
            # with a handful of samples that picked discards at random and threw
            # away rounds the scripted keep rule would have saved.  Candidates
            # are enumerated best-scripted-first, so a value tie takes the first
            # one instead of a lucky sample.
            best_ci = self._break_tie(contenders, cands, p_eff, stats, hopeless=True)
        else:
            # Values that differ by less than the sampler's noise are a tie;
            # a tie is broken by the immediate play score, not by a lucky roll.
            top_value = max(stats.mean_value(ci) for ci in safe)
            contenders = [ci for ci in safe if stats.mean_value(ci) >= top_value - 0.02]
            # Same rule on the p_eff tie: clear probability, then score, then the
            # scripted order -- never a mean_value that is inside its own noise.
            best_ci = self._break_tie(contenders, cands, p_eff, stats, hopeless=False)
        chosen = cands[best_ci]
        info = DecisionInfo(
            phase=phase_of(game),
            candidates=len(cands),
            samples=n_samples,
            simulations=stats.total,
            elapsed_s=time.perf_counter() - t0,
            early_exit=False,
            chosen=chosen.label,
            p_clear={c.label: stats.p_clear(i) for i, c in enumerate(cands)},
            mean_value={c.label: stats.mean_value(i) for i, c in enumerate(cands)},
            p_eff={c.label: p_eff[i] for i, c in enumerate(cands)},
        )
        self.last_info = info
        self.decisions += 1
        return [chosen.action], info

    # -- helpers -----------------------------------------------------------
    def _greedy_fallback(self, run: Run, scored: list[Any]) -> tuple[list[Action], DecisionInfo]:
        """The no-fortune-teller objective: clear now, discard when far behind."""
        game = run.game
        if not scored:
            best = best_play(game, forced=_forced(game))
        else:
            best = scored[0]
        remaining = float(game.blind.chips) - float(game.chips)
        action: Action
        if best.score >= remaining or game.discards_left <= 0 or not self.allow_discards:
            action = PlayHand(card_indices=best.combo)
            label = f"play:{best.hand_type}:{','.join(str(i) for i in best.combo)}"
        elif best.score < 0.5 * remaining:
            disc = choose_discard_indices(game, keep=best.combo, forced=_forced(game))
            if disc:
                action = Discard(card_indices=disc)
                label = "discard:" + ",".join(str(i) for i in disc)
            else:
                action = PlayHand(card_indices=best.combo)
                label = f"play:{best.hand_type}:{','.join(str(i) for i in best.combo)}"
        else:
            action = PlayHand(card_indices=best.combo)
            label = f"play:{best.hand_type}:{','.join(str(i) for i in best.combo)}"
        info = DecisionInfo(
            phase=phase_of(game), candidates=1, samples=0, simulations=0,
            elapsed_s=0.0, early_exit=True, chosen=label,
        )
        self.last_info = info
        self.decisions += 1
        return [action], info

    def _break_tie(
        self,
        contenders: list[int],
        cands: list[Candidate],
        p_eff: dict[int, float],
        stats: "_Stats",
        hopeless: bool,
    ) -> int:
        """Pick among candidates whose values are inside the 0.02 band.

        The fixed rule uses the evidence that is not sampler noise: clear
        probability, then the exact play score, then the scripted order (the
        candidate list is already best-scripted-first).  ``legacy_tiebreak``
        restores the pre-fix rule so the fix can be ablated on its own.
        """
        if self.legacy_tiebreak:
            return max(contenders, key=stats.mean_value)
        if hopeless:
            return min(contenders)
        return min(contenders, key=lambda ci: (-p_eff[ci], -cands[ci].score))

    def epsilon_for_ante(self, ante: int) -> float:
        """Shrink the safety margin in the late antes, as the plan asks."""
        return self.epsilon * max(0.15, 1.0 - 0.12 * (ante - 1))

    @staticmethod
    def _sample_plan(n_cands: int, n_samples: int) -> list[int]:
        if n_cands <= 1 or n_samples <= 1:
            return [n_samples]
        stage1 = 1 if n_samples <= 2 else 2
        return [stage1, n_samples]


class _Stats:
    def __init__(self) -> None:
        self.results: list[list[Any]] = []
        self.total = 0

    def add(self, ci: int, res: Any) -> None:
        while len(self.results) <= ci:
            self.results.append([])
        self.results[ci].append(res)
        self.total += 1

    def count(self, ci: int) -> int:
        return len(self.results[ci]) if ci < len(self.results) else 0

    def p_lower(self, ci: int, z: float = 1.0) -> float:
        """One-sigma lower bound on the clear probability (0 for no data)."""
        n = self.count(ci)
        if n <= 0:
            return 0.0
        p = self.p_clear(ci)
        if p >= 1.0:
            return 1.0
        return max(0.0, p - z * math.sqrt(max(p * (1.0 - p), 1e-6) / n))

    def p_clear(self, ci: int) -> float:
        rs = self.results[ci] if ci < len(self.results) else []
        return float(np.mean([1.0 if r.cleared else 0.0 for r in rs])) if rs else 0.0

    def mean_value(self, ci: int) -> float:
        rs = self.results[ci] if ci < len(self.results) else []
        return float(np.mean([r.value for r in rs])) if rs else 0.0


def _forced(game: Game) -> int | None:
    mask = _safe_mask(game)
    return mask.forced_card if mask is not None else None


PLANET_KEYS = frozenset(
    {"c_pluto", "c_mercury", "c_uranus", "c_venus", "c_saturn", "c_jupiter",
     "c_earth", "c_mars", "c_neptune", "c_ceres", "c_eris", "c_planet_x"}
)


def use_tarots_in_hand(run: Run, max_uses: int = 4) -> int:
    """Spend held usable Tarots/Spectrals in selecting_hand via tarot_targeter."""
    used = 0
    try:
        from rl_simple.tarot_targeter import is_tarot_or_spectral, tarot_action_for_consumable
    except Exception:
        return used

    for _ in range(max_uses):
        game = run.game
        if not game.consumables or run.phase != "selecting_hand":
            break
        target_act = None
        for i, c in enumerate(game.consumables):
            key = str(getattr(c, "key", "") or "")
            if is_tarot_or_spectral(key):
                act = tarot_action_for_consumable(game, i, key)
                if act is not None:
                    target_act = act
                    break
        if target_act is None:
            break
        try:
            run.step(target_act)
            used += 1
        except IllegalActionError:
            break
    return used


def use_planets(run: Run) -> int:
    """Spend held Planet cards — free permanent value, never a downside."""
    used = 0
    while True:
        acts = None
        try:
            from .shopper import legal_actions_indexed

            acts = legal_actions_indexed(run)
        except Exception:
            return used
        target = None
        for idx, act in acts.items():
            if isinstance(act, UseConsumable):
                cons = run.game.consumables
                if act.card_index < len(cons) and str(cons[act.card_index].key) in PLANET_KEYS:
                    target = act
                    break
        if target is None:
            return used
        try:
            run.step(target)
            used += 1
        except IllegalActionError:
            return used
        if used > 4:
            return used


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------


def order_jokers_heuristic(run: Run) -> int:
    """Free joker reorder (chips -> flat mult -> xMult, ascending)."""
    game = run.game
    n = len(game.jokers)
    if n < 2:
        return 0
    tiers = [_joker_tier(j) for j in game.jokers]
    target = sorted(range(n), key=lambda i: (tiers[i], i))
    swaps = _swaps_for(n, target)
    applied = 0
    for a in swaps:
        try:
            run.step(a)
            applied += 1
        except IllegalActionError:
            break
    return applied


_FOOD_JOKERS = frozenset({
    "j_popcorn", "j_gros_michel", "j_ice_cream", "j_turtle_bean", "j_seltzer"
})

_ECON_JOKERS = frozenset({
    "j_golden", "j_delayed_grat", "j_to_the_moon", "j_cloud_9", "j_rocket",
    "j_satellite", "j_gift", "j_egg", "j_ticket", "j_faceless", "j_rough_gem",
    "j_mail", "j_trading"
})

_XMULT_JOKER_KEYS = frozenset({
    "j_cavendish", "j_constellation", "j_card_sharp", "j_polite", "j_blackboard",
    "j_driver_license", "j_drivers_license", "j_steel_joker", "j_duo", "j_trio",
    "j_family", "j_order", "j_tribe", "j_baron", "j_ancient", "j_camp", "j_campfire",
    "j_ramen", "j_bloodstone", "j_acrobat", "j_sock_and_buskin", "j_swashbuckler",
    "j_throwback", "j_the_idol", "j_idol", "j_flower_pot", "j_blueprint", "j_brainstorm",
    "j_hit_the_road", "j_canio", "j_caino", "j_triboulet", "j_glass", "j_glass_joker",
    "j_obelisk", "j_seeing_double", "j_lucky_cat", "j_hologram", "j_vampire",
    "j_baseball", "j_loyalty_card", "j_stencil", "j_yorick", "j_madness", "j_photograph"
})


def _select_leaf_victim(game: Game, ante: int = 8) -> int | None:
    """Pick lowest-priority non-Negative, non-Eternal owned joker to sell on Verdant Leaf.

    Matches victim priority of select_replace_victim:
    Tier 0: Decaying food jokers
    Tier 1: Plain flat mult / flat chips
    Tier 2: Economy / utility jokers
    Tier 3: Scaling jokers (SCALING)
    Tier 4: xMult jokers (XMULT_JOKER_KEYS or xm > 1.001)
    Tier 5: Copy / positional (j_blueprint, j_brainstorm)
    """
    jokers = getattr(game, "jokers", []) or []
    if not jokers:
        return None

    eligible: list[tuple[int, tuple[int, float]]] = []
    for i, j in enumerate(jokers):
        if getattr(j, "edition", None) == "negative":
            continue
        if getattr(j, "eternal", False):
            continue
        k = str(getattr(j, "key", "") or "")
        xm, m, c = joker_stats(j)

        if k in ("j_blueprint", "j_brainstorm"):
            tier = 5
        elif k in _XMULT_JOKER_KEYS or xm > 1.001:
            tier = 4
        elif k in SCALING and k not in _FOOD_JOKERS:
            tier = 3
        elif k in UTILITY or k in _ECON_JOKERS:
            tier = 2
        elif k in _FOOD_JOKERS:
            tier = 0
        else:
            tier = 1

        pwr = joker_power(j, 0.0, ante)
        eligible.append((i, (tier, pwr)))

    if not eligible:
        return None
    eligible.sort(key=lambda item: item[1])
    return eligible[0][0]


_FACE_RANKS = frozenset({"Jack", "Queen", "King"})
_NO_FARM_BOSSES = frozenset({"bl_needle", "bl_tooth", "bl_hook", "bl_arm"})
_FARM_KEYS = frozenset({"j_green_joker", "j_spare_trousers", "j_ride_the_bus", "j_supernova", "j_square"})


def _is_junk_kicker(card: Any, held_keys: set[str]) -> bool:
    """True if card is an unenhanced, non-seal, non-edition junk card safe to append as kicker."""
    if getattr(card, "seal", None):
        return False
    if getattr(card, "edition", None):
        return False
    k = str(getattr(card, "key", "") or "").lower()
    if k not in ("c_base", "", "none"):
        return False
    if _is_blue_seal(card) or _is_gold_card(card) or _is_steel_card(card):
        return False
    if held_keys & {"j_ride_the_bus", "j_baron", "j_shoot_the_moon"}:
        if str(getattr(card, "rank", "")) in _FACE_RANKS:
            return False
    return True


def _augment_with_kickers(
    game: Game,
    best: PlayOption,
    remaining: float,
    hands_left: int,
) -> PlayOption:
    """When picking a non-clearing play with < 5 cards and hands_left >= 2:
    Greedily append up to 5 - len(best.combo) junk cards to dig for future hands,
    ONLY if preview_play keeps total >= best.score and preserves the exact same hand_type.
    """
    if best.score >= remaining or len(best.combo) >= 5 or hands_left < 2:
        return best
    held_keys = {getattr(j, "key", "") for j in game.jokers}
    if "j_half" in held_keys or "j_square" in held_keys:
        return best

    target_ht = best.hand_type
    curr_combo = list(best.combo)
    curr_score = float(best.score)
    used = set(curr_combo)

    cands = [i for i in range(len(game.hand)) if i not in used]
    eligible = [i for i in cands if _is_junk_kicker(game.hand[i], held_keys)]
    if not eligible:
        return best

    eligible.sort(key=lambda i: card_usefulness(game.hand[i]))
    n_needed = 5 - len(curr_combo)
    top_batch = eligible[:n_needed]
    if len(top_batch) > 1:
        cand_batch = tuple(sorted(curr_combo + top_batch))
        try:
            sc = game.preview_play(cand_batch)
            if sc.hand_type == target_ht and float(sc.total) >= curr_score:
                return PlayOption(cand_batch, float(sc.total), target_ht)
        except IllegalActionError:
            pass

    for idx in eligible:
        if len(curr_combo) >= 5:
            break
        cand_cb = tuple(sorted(curr_combo + [idx]))
        try:
            sc = game.preview_play(cand_cb)
            if sc.hand_type == target_ht and float(sc.total) >= curr_score:
                curr_combo.append(idx)
                curr_score = float(sc.total)
        except IllegalActionError:
            continue

    if len(curr_combo) > len(best.combo):
        return PlayOption(tuple(sorted(curr_combo)), curr_score, target_ht)
    return best


def _is_blue_seal(card: Any) -> bool:
    return str(getattr(card, "seal", "") or "").lower() == "blue"


def _is_purple_seal(card: Any) -> bool:
    return str(getattr(card, "seal", "") or "").lower() == "purple"


def _is_gold_seal(card: Any) -> bool:
    return str(getattr(card, "seal", "") or "").lower() == "gold"


def _is_gold_card(card: Any) -> bool:
    k = str(getattr(card, "key", "") or "").lower()
    if k == "m_gold" or "gold" in k:
        return True
    if getattr(card, "ability", {}).get("h_dollars", 0) > 0:
        return True
    return False


def _is_steel_card(card: Any) -> bool:
    k = str(getattr(card, "key", "") or "").lower()
    if k == "m_steel" or "steel" in k:
        return True
    if getattr(card, "ability", {}).get("h_x_mult", 0) > 0:
        return True
    return False


def _count_valuable_held_cards(hand: Sequence[Any], combo: tuple[int, ...] | Sequence[int]) -> int:
    """Count how many Blue Seal and Gold cards remain in hand if combo is played."""
    played = set(combo)
    cnt = 0
    for i, c in enumerate(hand):
        if i not in played:
            if _is_blue_seal(c) or _is_gold_card(c):
                cnt += 1
    return cnt


def choose_tactical_discard_indices(
    game: Game,
    keep: Iterable[int] = (),
    forced: int | None = None,
    hands_left: int = 1,
    limit: int = 5,
) -> tuple[int, ...]:
    """Discard selection with seal and enhancement awareness.
    - Purple Seal cards are prioritized for discard (generates free Tarot).
    - Blue Seal, Gold, and Steel cards are protected from discard unless hands_left <= 1.
    """
    n = len(game.hand)
    keep_set = set(keep)
    cands = [i for i in range(n) if i not in keep_set]
    if not cands:
        cands = list(range(n))

    def discard_weight(i: int) -> tuple[float, float]:
        c = game.hand[i]
        # 1. Purple seal: ALWAYS discard first for free tarot
        if _is_purple_seal(c):
            return (1000.0, -card_usefulness(c))
        # 2. Protect blue seal, gold, and steel cards unless hands_left <= 1
        if hands_left > 1:
            if _is_blue_seal(c) or _is_gold_card(c) or _is_steel_card(c):
                return (-1000.0, -card_usefulness(c))
        return (0.0, -card_usefulness(c))

    cands.sort(key=discard_weight, reverse=True)
    picks = cands[:limit]
    if forced is not None and forced not in picks:
        picks = [forced] + [i for i in picks if i != forced][: max(0, limit - 1)]
    if not picks:
        return ()
    return tuple(sorted(picks))


def _estimate_hand_ev(game: Game, hand_type: str) -> float:
    hl = getattr(game, "hand_levels", {}).get(hand_type)
    if hl is None:
        return 0.0
    xm, m, c = owned_stats(game.jokers)
    return float((float(hl.chips) + c + 25.0) * (float(hl.mult) + m) * xm)


def _select_tactical_keep(
    game: Game, best: PlayOption, forced: int | None = None
) -> tuple[int, ...]:
    """Evaluate keep candidates among:
    (a) best.combo
    (b) 4-to-a-flush (_flush_keep if len >= 4)
    (c) best rank group (_rank_keep if len >= 2)
    (d) cards matching highest-leveled hand type (if level >= 3)
    """
    hand = game.hand
    n = len(hand)
    if n == 0:
        return ()

    candidates: list[tuple[tuple[int, ...], float]] = []

    # (a) best.combo
    combo = tuple(sorted(best.combo)) if best.combo else ()
    combo_ev = max(1.0, float(best.score))
    if best.hand_type in ("Two Pair", "Three of a Kind"):
        combo_ev = max(combo_ev, 0.30 * _estimate_hand_ev(game, "Full House") + 0.70 * float(best.score))
    candidates.append((combo, combo_ev))

    # (b) 4-to-a-flush (_flush_keep if len >= 4)
    by_suit: dict[str, list[int]] = {}
    for i, c in enumerate(hand):
        by_suit.setdefault(c.suit, []).append(i)
    for suit, idxs in by_suit.items():
        if len(idxs) >= 4:
            flush_keep = tuple(sorted(idxs, key=lambda i: card_usefulness(hand[i]), reverse=True)[:4])
            flush_ev = 0.60 * _estimate_hand_ev(game, "Flush") + 0.40 * _estimate_hand_ev(game, "High Card")
            candidates.append((tuple(sorted(flush_keep)), flush_ev))

    # (c) best rank group (_rank_keep if len >= 2)
    by_rank: dict[str, list[int]] = {}
    for i, c in enumerate(hand):
        by_rank.setdefault(c.rank, []).append(i)
    best_rank_idxs: list[int] = []
    for rk, idxs in by_rank.items():
        if len(idxs) >= 2:
            if len(idxs) > len(best_rank_idxs):
                best_rank_idxs = idxs
            elif len(idxs) == len(best_rank_idxs) and card_usefulness(hand[idxs[0]]) > card_usefulness(hand[best_rank_idxs[0]]):
                best_rank_idxs = idxs
    if best_rank_idxs:
        k_len = len(best_rank_idxs)
        if k_len == 2:
            rank_ev = (0.35 * _estimate_hand_ev(game, "Two Pair") +
                       0.22 * _estimate_hand_ev(game, "Three of a Kind") +
                       0.43 * _estimate_hand_ev(game, "Pair"))
        else:
            rank_ev = (0.30 * _estimate_hand_ev(game, "Full House") +
                       0.15 * _estimate_hand_ev(game, "Four of a Kind") +
                       0.55 * _estimate_hand_ev(game, "Three of a Kind"))
        candidates.append((tuple(sorted(best_rank_idxs)), rank_ev))

    # (d) cards matching highest-leveled hand type (if level >= 3)
    levels = getattr(game, "hand_levels", {}) or {}
    if levels:
        top_ht, top_hl = max(levels.items(), key=lambda item: int(getattr(item[1], "level", 1) or 1))
        if int(getattr(top_hl, "level", 1) or 1) >= 3:
            lvl_ev = _estimate_hand_ev(game, top_ht)
            if top_ht == "Flush":
                max_suit_idxs = max(by_suit.values(), key=len) if by_suit else list(range(n))
                if len(max_suit_idxs) >= 3:
                    candidates.append((tuple(sorted(max_suit_idxs[:5])), 0.50 * lvl_ev))
            elif top_ht in ("Pair", "Two Pair", "Three of a Kind", "Full House", "Four of a Kind"):
                pairs_or_better = [idxs for idxs in by_rank.values() if len(idxs) >= 2]
                if pairs_or_better:
                    pairs_or_better.sort(key=len, reverse=True)
                    matched_idxs: list[int] = []
                    for g in pairs_or_better[:2]:
                        matched_idxs.extend(g)
                    candidates.append((tuple(sorted(matched_idxs[:5])), 0.70 * lvl_ev))
            elif top_ht == "High Card":
                best_card_i = max(range(n), key=lambda i: card_usefulness(hand[i]))
                candidates.append(((best_card_i,), 0.90 * lvl_ev))

    if forced is not None:
        forced_cands = [c for c in candidates if forced in c[0]]
        if forced_cands:
            candidates = forced_cands

    candidates.sort(key=lambda item: item[1], reverse=True)
    res = candidates[0][0] if candidates else combo
    res_no_purple = tuple(i for i in res if not _is_purple_seal(hand[i]))
    return res_no_purple if res_no_purple else ()


class GreedyScorePlayer:
    """No search: order jokers, play the best-scoring hand, discard when far behind."""

    def __init__(self, allow_discards: bool = True, quick: bool = False,
                 order_jokers: bool = True, use_tarots: bool = False,
                 tactical_mode: bool = False, kicker_dig: bool = True,
                 leaf_clone: bool = True) -> None:
        self.allow_discards = allow_discards
        self.quick = quick
        self.order_jokers = order_jokers
        self.use_tarots = bool(use_tarots)
        self.tactical_mode = bool(tactical_mode)
        self.kicker_dig = bool(kicker_dig)
        self.leaf_clone = bool(leaf_clone)
        self.decisions = 0

    def act(self, run: Run) -> DecisionInfo:
        game = run.game
        if phase_of(game) != "selecting_hand":
            return DecisionInfo(phase_of(game), 0, 0, 0, 0.0, True, "noop")
        use_planets(run)
        if self.use_tarots:
            use_tarots_in_hand(run)
        if self.order_jokers and len(game.jokers) >= 2:
            if has_positional_or_xmult(game.jokers):
                best_now = quick_best_play(game, _forced(game)) if self.quick else best_play(game, _forced(game))
                if best_now.combo:
                    for a in optimize_joker_order(game, best_now.combo, max_evals=16):
                        try:
                            run.step(a)
                        except IllegalActionError:
                            break
            else:
                order_jokers_heuristic(run)
        forced = _forced(game)
        best = quick_best_play(game, forced) if self.quick else best_play(game, forced)
        remaining = float(game.blind.chips) - float(game.chips)
        self.decisions += 1

        if not self.tactical_mode:
            # Legacy mode
            if best.score >= remaining or game.discards_left <= 0 or not self.allow_discards:
                run.step(PlayHand(card_indices=best.combo))
                return DecisionInfo("selecting_hand", 1, 0, 0, 0.0, True, "play")
            if best.score < 0.5 * remaining:
                disc = choose_discard_indices(game, keep=best.combo, forced=forced)
                if disc:
                    run.step(Discard(card_indices=disc))
                    return DecisionInfo("selecting_hand", 1, 0, 0, 0.0, True, "discard")
            run.step(PlayHand(card_indices=best.combo))
            return DecisionInfo("selecting_hand", 1, 0, 0, 0.0, True, "play")

        # Tactical mode (Path A+)
        # 1. Exact Clone-Based Verdant Leaf check: sell joker to un-debuff deck before playing
        active_blind = str(getattr(game.blind, "key", "") or "")
        if (
            active_blind in SELL_BOSSES
            and any(getattr(c, "debuff", False) for c in game.hand)
            and best.score < remaining
            and len(game.jokers) >= 2
        ):
            if not self.leaf_clone:
                victim = _select_leaf_victim(game, ante=int(run.ante))
                if victim is not None:
                    run.step(SellCard(area="jokers", card_index=victim))
                    return DecisionInfo("selecting_hand", 1, 0, 0, 0.0, True, "sell")
            else:
                best_sell_idx: int | None = None
                best_sell_score = float(best.score)
                best_clears = False
                best_tier = 999
                ante_int = int(run.ante)

                for idx, j in enumerate(game.jokers):
                    if getattr(j, "edition", None) == "negative":
                        continue
                    if getattr(j, "eternal", False):
                        continue
                    k = str(getattr(j, "key", "") or "")
                    xm, m, c = joker_stats(j)
                    if k in ("j_blueprint", "j_brainstorm"):
                        tier = 5
                    elif k in _XMULT_JOKER_KEYS or xm > 1.001:
                        tier = 4
                    elif k in SCALING and k not in _FOOD_JOKERS:
                        tier = 3
                    elif k in UTILITY or k in _ECON_JOKERS:
                        tier = 2
                    elif k in _FOOD_JOKERS:
                        tier = 0
                    else:
                        tier = 1

                    try:
                        g_clone = game.clone()
                        g_clone.step(SellCard(area="jokers", card_index=idx))
                        fc = _forced(g_clone)
                        post_play = quick_best_play(g_clone, fc) if self.quick else best_play(g_clone, fc)
                        post_score = float(post_play.score)
                    except Exception:
                        continue

                    clears = (post_score >= remaining)
                    if clears:
                        if not best_clears:
                            best_clears = True
                            best_sell_idx = idx
                            best_sell_score = post_score
                            best_tier = tier
                        else:
                            if (tier < best_tier) or (tier == best_tier and post_score > best_sell_score):
                                best_sell_idx = idx
                                best_sell_score = post_score
                                best_tier = tier
                    elif not best_clears:
                        if post_score > best_sell_score:
                            best_sell_idx = idx
                            best_sell_score = post_score
                            best_tier = tier

                if best_sell_idx is not None and (best_clears or best_sell_score > float(best.score)):
                    run.step(SellCard(area="jokers", card_index=best_sell_idx))
                    return DecisionInfo("selecting_hand", 1, 0, 0, 0.0, True, "sell")

        hands_left = int(game.hands_left)
        pace_threshold = remaining / max(1, hands_left)

        # Candidate combos generator for tactical evaluations
        candidate_combos: list[tuple[int, ...]] | None = None

        def get_candidates() -> list[tuple[int, ...]]:
            nonlocal candidate_combos
            if candidate_combos is None:
                if self.quick:
                    candidate_combos = shortlist_combos(game.hand, forced)
                else:
                    candidate_combos = [
                        cb for k in range(1, min(5, len(game.hand)) + 1)
                        for cb in combinations(range(len(game.hand)), k)
                        if forced is None or forced in cb
                    ]
            return candidate_combos

        # Rule 2: Protect j_ride_the_bus
        has_bus = any(getattr(j, "key", "") == "j_ride_the_bus" for j in game.jokers)
        if has_bus and any(game.hand[i].rank in _FACE_RANKS for i in best.combo):
            cands = get_candidates()
            non_face_clearing: list[tuple[float, tuple[int, ...], str]] = []
            non_face_on_pace: list[tuple[float, tuple[int, ...], str]] = []

            for cb in cands:
                if any(game.hand[i].rank in _FACE_RANKS for i in cb):
                    continue
                try:
                    sc = game.preview_play(cb)
                except IllegalActionError:
                    continue
                sc_tot = float(sc.total)
                if sc_tot >= remaining:
                    non_face_clearing.append((sc_tot, cb, sc.hand_type))
                elif sc_tot >= pace_threshold:
                    non_face_on_pace.append((sc_tot, cb, sc.hand_type))

            if non_face_clearing:
                non_face_clearing.sort(key=lambda it: it[0], reverse=True)
                top = non_face_clearing[0]
                best = PlayOption(top[1], top[0], top[2])
            elif non_face_on_pace:
                non_face_on_pace.sort(key=lambda it: it[0], reverse=True)
                top = non_face_on_pace[0]
                best = PlayOption(top[1], top[0], top[2])

        # Rule 1: Preserve Gold Cards & Blue Seals on Clearing Hands
        if best.score >= remaining:
            total_valuable = sum(1 for c in game.hand if _is_blue_seal(c) or _is_gold_card(c))
            best_preserved = _count_valuable_held_cards(game.hand, best.combo)
            if total_valuable > 0 and best_preserved < total_valuable:
                cands = get_candidates()
                best_tactical = best
                max_preserved = best_preserved
                max_score = best.score

                for cb in cands:
                    cb_preserved = _count_valuable_held_cards(game.hand, cb)
                    if cb_preserved < max_preserved:
                        continue
                    if has_bus and any(game.hand[i].rank in _FACE_RANKS for i in cb):
                        if not any(game.hand[i].rank in _FACE_RANKS for i in best.combo):
                            continue
                    try:
                        sc = game.preview_play(cb)
                    except IllegalActionError:
                        continue
                    sc_tot = float(sc.total)
                    if sc_tot >= remaining:
                        if cb_preserved > max_preserved or (cb_preserved == max_preserved and sc_tot > max_score):
                            max_preserved = cb_preserved
                            max_score = sc_tot
                            best_tactical = PlayOption(cb, sc_tot, sc.hand_type)
                best = best_tactical

        # Rule 3: Safe Scaling-Joker Farming (One Extra Trigger Hand)
        if (
            best.score >= remaining
            and hands_left >= 2
            and active_blind not in _NO_FARM_BOSSES
            and forced is None
        ):
            held_farm = {getattr(j, "key", "") for j in game.jokers} & _FARM_KEYS
            if held_farm:
                unused = [i for i in range(len(game.hand)) if i not in best.combo]
                farm_combo: tuple[int, ...] | None = None

                # (a) j_spare_trousers: Two Pair
                if "j_spare_trousers" in held_farm and len(unused) >= 4:
                    rank_map: dict[str, list[int]] = {}
                    for idx in unused:
                        rank_map.setdefault(game.hand[idx].rank, []).append(idx)
                    pairs = [idxs for idxs in rank_map.values() if len(idxs) >= 2]
                    if len(pairs) >= 2:
                        candidate_tp = tuple(sorted(pairs[0][:2] + pairs[1][:2]))
                        if not (has_bus and any(game.hand[i].rank in _FACE_RANKS for i in candidate_tp)):
                            try:
                                sc = game.preview_play(candidate_tp)
                                if float(sc.total) < remaining:
                                    farm_combo = candidate_tp
                            except IllegalActionError:
                                pass

                # (b) j_square: exactly 4 cards
                if farm_combo is None and "j_square" in held_farm and len(unused) >= 4:
                    non_face_unused = [i for i in unused if game.hand[i].rank not in _FACE_RANKS] if has_bus else unused
                    if len(non_face_unused) >= 4:
                        candidate_sq = tuple(sorted(non_face_unused[:4]))
                        try:
                            sc = game.preview_play(candidate_sq)
                            if float(sc.total) < remaining:
                                farm_combo = candidate_sq
                        except IllegalActionError:
                            pass

                # (c) j_green_joker, j_supernova, j_ride_the_bus: 1 cheap non-face card
                if farm_combo is None and (held_farm & {"j_green_joker", "j_supernova", "j_ride_the_bus"}) and unused:
                    non_face_unused = [i for i in unused if game.hand[i].rank not in _FACE_RANKS] if has_bus else unused
                    if non_face_unused:
                        best_single = min(
                            non_face_unused,
                            key=lambda i: (
                                10 if (_is_blue_seal(game.hand[i]) or _is_gold_card(game.hand[i])) else 0,
                                card_usefulness(game.hand[i]),
                            ),
                        )
                        candidate_single = (best_single,)
                        try:
                            sc = game.preview_play(candidate_single)
                            if float(sc.total) < remaining:
                                farm_combo = candidate_single
                        except IllegalActionError:
                            pass

                if farm_combo is not None:
                    run.step(PlayHand(card_indices=farm_combo))
                    return DecisionInfo("selecting_hand", 1, 0, 0, 0.0, True, "play")

        def _step_play_hand(play_opt: PlayOption) -> DecisionInfo:
            sc_val = float(play_opt.score)
            sc_list = getattr(run, "_round_hand_scores", None)
            if sc_list is None:
                sc_list = []
                run._round_hand_scores = sc_list
            sc_list.append(sc_val)

            run.step(PlayHand(card_indices=play_opt.combo))

            if run.phase == "round_eval" or sc_val >= remaining:
                run._last_best_hand_score = max(sc_list) if sc_list else sc_val
                run._last_hands_used = len(sc_list)
                run._last_blind_chips_per_hand = (sum(sc_list) / max(1, len(sc_list))) if sc_list else sc_val
                run._round_hand_scores = []
            return DecisionInfo("selecting_hand", 1, 0, 0, 0.0, True, "play")

        # 2. Play immediately if clearing or cannot discard
        if best.score >= remaining or game.discards_left <= 0 or not self.allow_discards:
            if self.kicker_dig:
                best = _augment_with_kickers(game, best, remaining, hands_left)
            return _step_play_hand(best)

        # 3. Pace-aware and last-hand discarding
        is_off_pace = (hands_left <= 1) or (best.score < pace_threshold)

        if is_off_pace:
            has_preserve = any(getattr(j, "key", "") in ("j_green_joker", "j_ramen") for j in game.jokers)
            should_discard = True
            if has_preserve:
                # avoid discarding if holding Green Joker or Ramen UNLESS hands_left == 1 or severely off pace
                if not (hands_left <= 1 or best.score < 0.65 * pace_threshold):
                    should_discard = False

            if should_discard:
                best_keep = _select_tactical_keep(game, best, forced=forced)
                disc = choose_tactical_discard_indices(
                    game, keep=best_keep, forced=forced, hands_left=hands_left
                )
                if disc:
                    run.step(Discard(card_indices=disc))
                    return DecisionInfo("selecting_hand", 1, 0, 0, 0.0, True, "discard")

        if self.kicker_dig:
            best = _augment_with_kickers(game, best, remaining, hands_left)
        return _step_play_hand(best)


class RandomPlayer:
    """Uniform over legal actions, for a floor baseline."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.decisions = 0

    def act(self, run: Run) -> DecisionInfo:
        game = run.game
        mask = _safe_mask(game)
        if mask is None:
            self._fallback(run)
            return DecisionInfo(phase_of(game), 1, 0, 0, 0.0, True, "random")
        types = [int(i) for i in np.nonzero(mask.type_mask)[0]]
        if not types:
            return DecisionInfo(phase_of(game), 0, 0, 0, 0.0, True, "none")
        t = self.rng.choice(types)
        self.decisions += 1
        if t in (0, 1):
            legal = [int(i) for i in np.nonzero(mask.card_mask)[0]]
            if not legal:
                return DecisionInfo(phase_of(game), 0, 0, 0, 0.0, True, "none")
            hi = max(1, min(5, int(mask.max_card_select), len(legal)))
            lo = max(1, min(int(mask.min_card_select), hi))
            k = self.rng.randint(lo, hi)
            picks = set(self.rng.sample(legal, min(k, len(legal))))
            if mask.forced_card is not None:
                picks.add(int(mask.forced_card))
            combo = tuple(sorted(picks))
            run.step(PlayHand(card_indices=combo) if t == 0 else Discard(card_indices=combo))
            return DecisionInfo(phase_of(game), 1, 0, 0, 0.0, True, "random cards")
        em = mask.entity_masks.get(t)
        entity = None
        if em is not None:
            idx = np.nonzero(em)[0]
            if len(idx):
                entity = int(self.rng.choice(idx))
        from jackdaw.env import FactoredAction, factored_to_engine_action

        try:
            action = factored_to_engine_action(FactoredAction(action_type=t, entity_target=entity), game)
        except Exception:
            self._fallback(run)
            return DecisionInfo(phase_of(game), 1, 0, 0, 0.0, True, "random fallback")
        try:
            run.step(action)
        except IllegalActionError:
            self._fallback(run)
        return DecisionInfo(phase_of(game), 1, 0, 0, 0.0, True, "random")

    def _fallback(self, run: Run) -> None:
        for a in run.legal():
            if not isinstance(a, (PlayHand, Discard)):
                try:
                    run.step(a)
                    return
                except IllegalActionError:
                    continue
        if phase_of(run.game) == "selecting_hand":
            forced = _forced(run.game)
            combo = (forced,) if forced is not None else (0,)
            try:
                run.step(PlayHand(card_indices=combo))
            except IllegalActionError:
                pass


__all__ = [
    "Candidate",
    "DecisionInfo",
    "GreedyScorePlayer",
    "RandomPlayer",
    "ScoredCombo",
    "SearchPlayer",
    "dedupe_combos",
    "enumerate_candidates",
    "optimize_joker_order",
    "score_all_combos",
    "use_planets",
]
