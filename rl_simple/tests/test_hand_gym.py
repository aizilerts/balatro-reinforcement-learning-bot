"""Contract tests for the card-play MDP.

The action set has to be a superset of what the greedy does, or every later
number measures the candidate generator instead of the learner; and the env has
to reproduce a reference greedy run exactly when the greedy picks the slots.
"""

from __future__ import annotations

import numpy as np

from rl_upgrade.evaluate import VAL_SEEDS
from rl_upgrade.player import GreedyScorePlayer
from rl_upgrade.runner import ScriptedAgent, play_run
from rl_upgrade.shopper import HeuristicShopper

from rl_simple.hand_candidates import (
    MAX_ACTIONS,
    OBS_DIM,
    action_mask,
    encode,
    greedy_choice,
    hand_actions,
)
from rl_simple.hand_gym import BalatroHandEnv, greedy_decision, greedy_slot

SEEDS = ["VAL_0000", "VAL_0001", "VAL_0002"]


def env_for(seed: str) -> BalatroHandEnv:
    env = BalatroHandEnv(seeds=[seed], seed=0)
    env.reset()
    return env


def test_every_candidate_is_legal():
    for seed in SEEDS:
        env = env_for(seed)
        for step in range(6):
            assert env.legal_actions(), f"{seed} step {step}: no candidates"
            for act in env.legal_actions():
                why = env.run.game.check(act.action)
                assert why is None, f"{seed}: {act.label} refused: {why}"
            obs, _r, term, trunc, _i = env.step(0)
            if term or trunc:
                break


def test_action_set_contains_the_greedy_choice():
    for seed in SEEDS:
        env = env_for(seed)
        for _ in range(6):
            if not env.legal_actions():
                break
            kind, cards = greedy_decision(env.run)
            chosen = env.legal_actions()[greedy_slot(env.run, env.legal_actions())]
            assert chosen.kind == kind, f"{seed}: greedy wants {kind}, got {chosen.kind}"
            assert set(chosen.combo) == set(cards), f"{seed}: {chosen.combo} != {cards}"
            _o, _r, term, trunc, _i = env.step(greedy_slot(env.run, env.legal_actions()))
            if term or trunc:
                break


def test_observation_and_mask_shapes():
    env = env_for(SEEDS[0])
    obs = env._obs()
    mask = env.action_masks()
    assert obs.shape == (OBS_DIM,)
    assert obs.dtype == np.float32
    assert mask.shape == (MAX_ACTIONS,)
    assert mask.any()
    assert np.isfinite(obs).all()
    # encode() and the env agree, so a policy sees exactly one layout.
    assert np.allclose(obs, encode(env.run, env.legal_actions()))
    assert (action_mask(env.legal_actions()) == mask).all()


def test_rewards_are_non_negative_and_paid_on_clears():
    env = env_for(SEEDS[0])
    total = 0.0
    seen_clear = False
    for _ in range(20):
        mask = env.action_masks()
        _o, reward, term, trunc, info = env.step(int(np.argmax(mask)))
        assert reward >= 0.0
        total += reward
        if info["blinds_cleared"]:
            seen_clear = True
            # At least the ante-scaled blind reward for the blind just beaten.
            ante = max(1, info["ante"] - 1)
            assert reward >= env.blind_reward * ante / 8.0, (reward, ante)
        if term or trunc:
            break
    # Playing only the best-scoring slot is deliberately myopic (it never
    # discards), so a clear is not guaranteed; when one happens it pays the
    # ante-scaled blind reward checked above.
    assert total >= 0.0
    assert env.blind_reward > 0.0


def test_auxiliary_rewards_cannot_out_earn_an_ante_one_blind():
    # Same invariant as the shop env: a clear spends a hand, so at most three
    # are left; with full interest and a full score bar the auxiliaries must
    # still stay under one ante-1 blind (0.15 * 1/8).
    env = BalatroHandEnv(seeds=[SEEDS[0]], seed=0)
    ante1 = env.blind_reward / 8.0
    assert env.hands_left_reward * 3 < ante1
    assert env.interest_reward < ante1
    assert env.score_progress < ante1
    aux = env.hands_left_reward * 3 + env.interest_reward + env.score_progress
    assert aux < ante1, aux
    assert env.win_bonus > env.blind_reward + env.boss_bonus


def test_greedy_in_slots_reproduces_the_reference_run():
    for seed in SEEDS:
        ref = int(play_run(ScriptedAgent(GreedyScorePlayer(), HeuristicShopper()),
                           seed).ante_reached)
        env = BalatroHandEnv(seeds=[seed], seed=0)
        env.reset()
        done = False
        while not done:
            slot = greedy_slot(env.run, env.legal_actions())
            _o, _r, term, trunc, _i = env.step(slot)
            done = term or trunc
        assert int(env.run.ante) == ref, f"{seed}: env {env.run.ante} != ref {ref}"


# ---------------------------------------------------------------------------
# Seed split: the gate may not select on the seeds the report scores.
# ---------------------------------------------------------------------------

from rl_upgrade.evaluate import TEST_SEEDS, TRAIN_SEEDS  # noqa: E402

from rl_simple.train_hand_sb3 import (  # noqa: E402
    HandConfig,
    _check_seed_split,
    _final_seeds,
    _gate_seeds,
)


def _raises(fn, *args) -> bool:
    try:
        fn(*args)
    except ValueError:
        return True
    return False


def test_gate_and_report_seeds_are_disjoint_by_default():
    cfg = HandConfig()
    gate, final = _gate_seeds(cfg), _final_seeds(cfg)
    assert gate and final
    assert not (set(gate) & set(final))
    assert not (set(gate) & set(TRAIN_SEEDS))
    assert not (set(final) & set(TRAIN_SEEDS))
    _check_seed_split(gate, final)          # must not raise
    assert final == TEST_SEEDS[: cfg.final_games]


def test_report_seeds_refuse_the_selection_and_cloning_pools():
    # VAL is the gate slice and TRAIN is where the BC labels came from.
    for bad in ("val", "train", "Test", ""):
        assert _raises(_final_seeds, HandConfig(final_seed_set=bad)), bad
    assert _raises(_final_seeds, HandConfig(final_games=len(TEST_SEEDS) + 1))


def test_gate_seeds_refuse_a_slice_past_val():
    # A silent truncation here is how a "120-game gate" becomes a 100-game one.
    assert _raises(_gate_seeds, HandConfig(eval_games=120))
    assert _raises(_gate_seeds, HandConfig(eval_seed_offset=90, eval_games=20))
    assert len(_gate_seeds(HandConfig(eval_seed_offset=20, eval_games=20))) == 20


def test_overlapping_or_bc_seeds_are_refused():
    assert _raises(_check_seed_split, ["VAL_0000"], ["VAL_0000"])
    assert _raises(_check_seed_split, ["TRAIN_0007"], ["TEST_0000"])
    assert _raises(_check_seed_split, ["VAL_0000"], ["TRAIN_0007"])


# ---------------------------------------------------------------------------
# BC teacher: the warm start may copy search instead of the greedy.
# ---------------------------------------------------------------------------

from jackdaw.engine.actions import Discard, PlayHand  # noqa: E402
from rl_upgrade.player import SearchPlayer  # noqa: E402

from rl_simple.hand_candidates import HandAction  # noqa: E402
from rl_simple.hand_gym import search_slot, slot_for_action  # noqa: E402
from rl_simple.train_hand_sb3 import bc_teacher  # noqa: E402


def test_slot_for_action_matches_by_kind_and_cards():
    # Card order carries no meaning, and a play never matches a discard with the
    # same cards -- otherwise the search label would land on the wrong slot.
    actions = [
        HandAction("play", None, "play:Pair:0,1", (0, 1), score=10.0),
        HandAction("play", None, "play:Flush:0,1,2,3,4", (0, 1, 2, 3, 4), score=60.0),
        HandAction("discard", None, "discard:0,2", (0, 2)),
    ]
    assert slot_for_action(actions, PlayHand(card_indices=(4, 3, 2, 1, 0))) == 1
    assert slot_for_action(actions, Discard(card_indices=(2, 0))) == 2
    assert slot_for_action(actions, PlayHand(card_indices=(5,))) is None
    assert slot_for_action(actions, Discard(card_indices=(0, 1))) is None


def test_search_label_is_a_real_slot_and_never_steps_the_run():
    env = env_for(SEEDS[0])
    # Samples/budget dialled down only to keep the test cheap; the contract is
    # the same one the trainer's 8/32 arm relies on.
    search = SearchPlayer(value=None, fallback_when_no_value=False,
                          samples=2, budget=4, seed=0)
    for _ in range(3):
        actions = env.legal_actions()
        before = env.run.steps
        slot = search_slot(env.run, actions, search)
        assert env.run.steps == before, "labelling played the hand it was asked about"
        assert slot is None or 0 <= slot < len(actions)
        _o, _r, term, trunc, _i = env.step(slot if slot is not None else 0)
        if term or trunc:
            break


# ---------------------------------------------------------------------------
# Observation: joker identity, the boss blind and the cards themselves.
# ---------------------------------------------------------------------------

from rl_upgrade.features import JOKER_ID  # noqa: E402

from rl_simple.hand_candidates import (  # noqa: E402
    BLIND_INDEX,
    BLIND_KEYS,
    BLIND_START,
    JOKER_SLOTS,
    SUITS,
    SUIT_INDEX,
    blind_features,
    hand_histogram,
    joker_id_columns,
)


class _Card:
    def __init__(self, rank, suit):
        self.rank = rank
        self.suit = suit


class _Blind:
    def __init__(self, key, boss=False):
        self.key = key
        self.boss = boss


class _Game:
    def __init__(self, key, boss=False):
        self.blind = _Blind(key, boss)


def test_observation_reports_joker_identities():
    # Without these the policy cannot know it holds a joker whose trigger it
    # should be feeding -- the reason the hand-type slots exist at all.
    env = env_for(SEEDS[0])
    obs = env._obs()
    cols = joker_id_columns()
    assert len(cols) == JOKER_SLOTS
    assert int(cols[0]) + JOKER_SLOTS == OBS_DIM, "ids must be the tail block"
    want = [float(JOKER_ID.get(str(j.key), 0)) for j in env.run.game.jokers]
    want += [0.0] * (JOKER_SLOTS - len(want))
    assert list(obs[cols]) == want[:JOKER_SLOTS]


def test_blind_features_flag_the_boss_and_its_rule():
    base = len(BLIND_KEYS)
    psychic = blind_features(_Game("bl_psychic", True))
    assert psychic[BLIND_INDEX["bl_psychic"]] == 1.0
    assert psychic[base] == 1.0, "boss flag"
    assert psychic[base + 3 + len(SUITS)] == 1.0, "five-card rule"
    club = blind_features(_Game("bl_club", True))
    assert club[base + 2 + SUIT_INDEX["Clubs"]] == 1.0, "debuffed suit"
    assert club[base + 2 + SUIT_INDEX["Spades"]] == 0.0
    wall = blind_features(_Game("bl_wall", True))
    assert abs(wall[base + 1] - 4.0 / 6.0) < 1e-6, "The Wall is x4 chips"
    small = blind_features(_Game("bl_small", False))
    assert small[base] == 0.0
    assert abs(small[base + 1] - 1.0 / 6.0) < 1e-6
    assert blind_features(_Game("")).sum() == 0.0, "no blind yet -> all zero"
    # exactly one blind is live, never none-or-two
    assert blind_features(_Game("bl_big", False))[:base].sum() == 1.0


def test_hand_histogram_counts_suits_and_ranks():
    # The engine names ranks in full ("Queen"); a token-only parser would put
    # every face card in no bucket at all and report an empty rank histogram.
    hand = (_Card("Queen", "Diamonds"), _Card("5", "Hearts"),
            _Card("5", "Clubs"), _Card("2", "Spades"))
    h = hand_histogram(hand)
    assert abs(h[:len(SUITS)].sum() - 1.0) < 1e-6
    assert abs(h[len(SUITS):].sum() - 1.0) < 1e-6
    assert abs(h[SUIT_INDEX["Diamonds"]] - 0.25) < 1e-6
    assert abs(h[len(SUITS) + 12 - 2] - 0.25) < 1e-6, "Queen == 12"
    assert abs(h[len(SUITS) + 5 - 2] - 0.5) < 1e-6, "two fives"
    assert hand_histogram(()).sum() == 0.0


def test_policy_extractor_embeds_the_id_columns():
    import torch
    from gymnasium import spaces

    from rl_simple.train_hand_sb3 import HandObsExtractor

    space = spaces.Box(-1e6, 1e6, shape=(OBS_DIM,), dtype=np.float32)
    extractor = HandObsExtractor(space, features_dim=32, id_emb=4)
    obs = torch.zeros(2, OBS_DIM)
    obs[:, joker_id_columns()[0]] = 7.0
    out = extractor(obs)
    assert out.shape == (2, 32)
    # The id column feeds the embedding and not the numeric trunk.
    assert not bool(extractor.keep_cols[joker_id_columns()[0]])
    other = obs.clone()
    other[:, joker_id_columns()[0]] = 8.0
    assert not torch.allclose(out, extractor(other)), "identity must matter"


def test_bc_teacher_names_are_checked_and_label_in_range():
    assert _raises(bc_teacher, HandConfig(bc_teacher="greedy-ish"))
    env = env_for(SEEDS[0])
    actions = env.legal_actions()
    for name in ("greedy", "search"):
        # reset() has already walked the shop to the first hand decision, so
        # the contract is "unchanged", not "zero".
        before = env.run.steps
        slot, exact = bc_teacher(HandConfig(bc_teacher=name))(env.run, actions)
        assert 0 <= slot < len(actions), (name, slot)
        assert exact is True, name
        assert env.run.steps == before, f"{name} labeler advanced the run"
