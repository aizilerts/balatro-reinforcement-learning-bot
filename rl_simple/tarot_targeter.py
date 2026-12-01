"""Deterministic, legal card targeter for Tarots and Spectrals.

Covers no-target Tarots/Spectrals, 1-card enhancements/editions/seals,
Death (2 cards: convert left to right), Hanged Man (up to 2 cards destroyed),
Strength (up to 2 cards rank incremented), and suit changers (up to 3 cards).

Every returned action is verified against the engine before being handed out.
"""

from __future__ import annotations

from typing import Any, Sequence

from jackdaw.core.game import Game, IllegalActionError
from jackdaw.engine.actions import Action, PickPackCard, UseConsumable

from rl_upgrade.sim import Run, card_usefulness

# ---------------------------------------------------------------------------
# Card categories
# ---------------------------------------------------------------------------

NO_TARGET_TAROTS = frozenset({
    "c_fool",
    "c_hermit",
    "c_wheel_of_fortune",
    "c_temperance",
    "c_judgement",
    "c_emperor",
    "c_high_priestess",
})

NO_TARGET_SPECTRALS = frozenset({
    "c_familiar",
    "c_grim",
    "c_incantation",
    "c_wraith",
    "c_sigil",
    "c_ouija",
    "c_ectoplasm",
    "c_immolate",
    "c_ankh",
    "c_hex",
    "c_black_hole",
    "c_soul",
})

ONE_TARGET_CARDS = frozenset({
    # Enhancements
    "c_chariot",   # Steel
    "c_justice",   # Glass
    "c_tower",     # Stone
    "c_lovers",    # Wild
    "c_devil",     # Gold
    # Spectrals
    "c_talisman",  # Gold seal
    "c_aura",      # Foil/Holo/Poly
    "c_deja_vu",   # Red seal
    "c_trance",    # Blue seal
    "c_medium",    # Purple seal
    "c_cryptid",   # 2 copies
})

TWO_TARGET_ENHANCE = frozenset({
    "c_magician",    # Lucky (up to 2)
    "c_empress",     # Mult (up to 2)
    "c_heirophant",  # Bonus (up to 2 in jackdaw centers)
    "c_hierophant",  # Bonus
})

SUIT_CHANGERS = {
    "c_world": "Spades",
    "c_sun": "Hearts",
    "c_moon": "Clubs",
    "c_star": "Diamonds",
}

RANK_ORDER: dict[str, int] = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9,
    "10": 10, "Jack": 11, "Queen": 12, "King": 13, "Ace": 14,
}

TAROT_VALUES: dict[str, float] = {
    "c_hermit": 15.0,
    "c_temperance": 12.0,
    "c_death": 18.0,
    "c_hanged_man": 16.0,
    "c_chariot": 12.0,
    "c_justice": 10.0,
    "c_magician": 8.0,
    "c_empress": 8.0,
    "c_hierophant": 7.0,
    "c_strength": 8.0,
    "c_judgement": 10.0,
    "c_wheel_of_fortune": 6.0,
    "c_devil": 8.0,
    "c_sun": 9.0,
    "c_world": 9.0,
    "c_moon": 9.0,
    "c_star": 9.0,
    "c_fool": 8.0,
    "c_cryptid": 20.0,
    "c_immolate": 18.0,
    "c_deja_vu": 16.0,
    "c_medium": 15.0,
    "c_talisman": 14.0,
    "c_trance": 14.0,
    "c_aura": 12.0,
    "c_wraith": 10.0,
}


def is_tarot_or_spectral(card_key: str) -> bool:
    key = str(card_key or "")
    return (
        key in NO_TARGET_TAROTS
        or key in NO_TARGET_SPECTRALS
        or key in ONE_TARGET_CARDS
        or key in TWO_TARGET_ENHANCE
        or key in SUIT_CHANGERS
        or key in ("c_death", "c_hanged_man", "c_strength")
    )


def tarot_value(card_key: str) -> float:
    return TAROT_VALUES.get(str(card_key or ""), 5.0)


# ---------------------------------------------------------------------------
# Target selection
# ---------------------------------------------------------------------------

def _rank_val(card: Any) -> int:
    return RANK_ORDER.get(getattr(card, "rank", ""), 0)


def choose_card_targets(game: Game, card_key: str) -> tuple[int, ...] | None:
    """Deterministic selection of card target indices in game.hand for card_key."""
    key = str(card_key or "")
    hand = list(game.hand)
    n = len(hand)
    if n == 0:
        return None

    # 1. No target needed
    if key in NO_TARGET_TAROTS or key in NO_TARGET_SPECTRALS:
        return None

    # 2. Death: converts left card (target 0) into right card (target 1)
    if key == "c_death":
        if n < 2:
            return None
        # Best card: highest usefulness / rank (right card, source to clone)
        # Worst card: lowest usefulness / rank (left card, target to overwrite)
        ranked = sorted(range(n), key=lambda i: (card_usefulness(hand[i]), _rank_val(hand[i]), i))
        worst_idx = ranked[0]
        best_idx = ranked[-1]
        if worst_idx == best_idx:
            worst_idx, best_idx = 0, 1
        return (worst_idx, best_idx)

    # 3. Hanged Man: destroy up to 2 worst cards
    if key == "c_hanged_man":
        ranked = sorted(range(n), key=lambda i: (card_usefulness(hand[i]), _rank_val(hand[i]), i))
        k = min(2, n)
        return tuple(sorted(ranked[:k]))

    # 4. Strength: increase rank of up to 2 cards
    if key == "c_strength":
        # Target cards not yet Aces (so rank increases: e.g. King/Queen/lower)
        non_aces = [i for i in range(n) if _rank_val(hand[i]) < 14]
        if not non_aces:
            non_aces = list(range(n))
        non_aces.sort(key=lambda i: (_rank_val(hand[i]), i), reverse=True)
        k = min(2, len(non_aces))
        return tuple(sorted(non_aces[:k]))

    # 5. Suit changers: up to 3 cards
    if key in SUIT_CHANGERS:
        target_suit = SUIT_CHANGERS[key]
        non_suit = [i for i in range(n) if getattr(hand[i], "suit", "") != target_suit]
        if not non_suit:
            non_suit = list(range(n))
        # Convert lowest rank first
        non_suit.sort(key=lambda i: (_rank_val(hand[i]), card_usefulness(hand[i]), i))
        k = min(3, len(non_suit))
        return tuple(sorted(non_suit[:k]))

    # 6. One target card
    if key in ONE_TARGET_CARDS:
        if key == "c_tower":
            # Stone card: convert lowest rank/usefulness card
            ranked = sorted(range(n), key=lambda i: (card_usefulness(hand[i]), _rank_val(hand[i]), i))
            return (ranked[0],)
        if key in ("c_chariot", "c_devil"):
            # Steel/Gold: card to hold in hand, prefer high rank cards without enhancement
            unenhanced = [i for i in range(n) if getattr(hand[i], "key", "c_base") in ("c_base", "", None)]
            pool = unenhanced if unenhanced else list(range(n))
            pool.sort(key=lambda i: (_rank_val(hand[i]), i), reverse=True)
            return (pool[0],)
        # Glass / seals / cryptid / aura: prefer top usefulness / rank cards
        ranked = sorted(range(n), key=lambda i: (card_usefulness(hand[i]), _rank_val(hand[i]), i), reverse=True)
        return (ranked[0],)

    # 7. Two target enhancements (Lucky, Mult, Bonus)
    if key in TWO_TARGET_ENHANCE:
        unenhanced = [i for i in range(n) if getattr(hand[i], "key", "c_base") in ("c_base", "", None)]
        pool = unenhanced if unenhanced else list(range(n))
        pool.sort(key=lambda i: (_rank_val(hand[i]), card_usefulness(hand[i]), i), reverse=True)
        k = min(2, len(pool))
        return tuple(sorted(pool[:k]))

    return None


# ---------------------------------------------------------------------------
# Action builders with engine validation
# ---------------------------------------------------------------------------

def validate_action(game: Game, action: Action) -> bool:
    """Test action on a clone; returns True if the action succeeds without IllegalActionError."""
    try:
        g = game.clone()
        g.step(action)
        return True
    except (IllegalActionError, Exception):
        return False


def tarot_action_for_pack(game: Game, pack_slot: int, card_key: str) -> PickPackCard | None:
    """Build a legally verified PickPackCard action for pack_slot."""
    # Ensure this pack slot is offering a PickPackCard
    legals = list(game.legal_actions())
    pack_legal = any(isinstance(a, PickPackCard) and a.card_index == pack_slot for a in legals)
    if not pack_legal:
        return None

    targets = choose_card_targets(game, card_key)
    action = PickPackCard(card_index=pack_slot, target_indices=targets)
    if validate_action(game, action):
        return action

    # If targeting failed (e.g. hand empty or insufficient targets), try default from legals
    for a in legals:
        if isinstance(a, PickPackCard) and a.card_index == pack_slot:
            if validate_action(game, a):
                return a
    return None


def tarot_action_for_consumable(game: Game, consumable_slot: int, card_key: str) -> UseConsumable | None:
    """Build a legally verified UseConsumable action for held consumable at consumable_slot."""
    legals = list(game.legal_actions())
    cons_legal = any(isinstance(a, UseConsumable) and a.card_index == consumable_slot for a in legals)
    if not cons_legal:
        return None

    targets = choose_card_targets(game, card_key)
    action = UseConsumable(card_index=consumable_slot, target_indices=targets)
    if validate_action(game, action):
        return action

    for a in legals:
        if isinstance(a, UseConsumable) and a.card_index == consumable_slot:
            if validate_action(game, a):
                return a
    return None
