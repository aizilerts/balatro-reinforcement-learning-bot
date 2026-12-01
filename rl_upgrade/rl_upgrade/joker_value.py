"""Static joker valuation for the scripted shopper.

Shopping is the part where "is this joker good?" depends on what you already
own, so the score blends the joker's own multipliers with the mult you already
have: an xMult joker is worth much more once your additive mult is large.

Values are the same kind the repo's ``simple_engine`` uses -- (xmult, mult,
chips) -- taken from the engine's ``centers`` table with a curated override for
jokers whose effect is conditional (Cavendish, Green Joker, ...).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from jackdaw.engine.data import load

_CENTERS: dict[str, Any] = load("centers")

# (xmult, mult, chips) for jokers whose centre config does not state a flat value.
_KNOWN: dict[str, tuple[float, float, float]] = {
    # xMult
    "j_family": (4.0, 0.0, 0.0), "j_loyalty_card": (4.0, 0.0, 0.0),
    "j_cavendish": (3.0, 0.0, 0.0), "j_card_sharp": (3.0, 0.0, 0.0),
    "j_blackboard": (3.0, 0.0, 0.0), "j_order": (3.0, 0.0, 0.0),
    "j_trio": (3.0, 0.0, 0.0), "j_acrobat": (3.0, 0.0, 0.0),
    "j_drivers_license": (3.0, 0.0, 0.0), "j_flower_pot": (3.0, 0.0, 0.0),
    "j_duo": (2.0, 0.0, 0.0), "j_tribe": (2.0, 0.0, 0.0),
    "j_ramen": (2.0, 0.0, 0.0), "j_photograph": (2.0, 0.0, 0.0),
    "j_idol": (2.0, 0.0, 0.0), "j_triboulet": (2.0, 0.0, 0.0),
    "j_seeing_double": (2.0, 0.0, 0.0), "j_caino": (2.0, 0.0, 0.0),
    "j_canio": (2.0, 0.0, 0.0), "j_glass_joker": (1.5, 0.0, 0.0),
    "j_stencil": (2.0, 0.0, 0.0), "j_ancient": (1.5, 0.0, 0.0),
    "j_baron": (1.5, 0.0, 0.0), "j_baseball": (1.5, 0.0, 0.0),
    "j_bloodstone": (1.5, 0.0, 0.0), "j_yorick": (1.5, 0.0, 0.0),
    "j_glass": (1.5, 0.0, 0.0), "j_madness": (1.5, 0.0, 0.0),
    "j_campfire": (1.5, 0.0, 0.0), "j_throwback": (1.5, 0.0, 0.0),
    "j_steel_joker": (1.4, 0.0, 0.0), "j_constellation": (1.3, 0.0, 0.0),
    "j_hologram": (1.3, 0.0, 0.0), "j_lucky_cat": (1.3, 0.0, 0.0),
    "j_vampire": (1.3, 0.0, 0.0), "j_obelisk": (1.2, 0.0, 0.0),
    "j_hit_the_road": (1.2, 0.0, 0.0),
    # Flat mult
    "j_popcorn": (1.0, 20.0, 0.0), "j_half": (1.0, 20.0, 0.0),
    "j_gros_michel": (1.0, 15.0, 0.0), "j_mystic_summit": (1.0, 15.0, 0.0),
    "j_shoot_the_moon": (1.0, 13.0, 0.0), "j_crazy": (1.0, 12.0, 0.0),
    "j_zany": (1.0, 12.0, 0.0), "j_misprint": (1.0, 11.5, 0.0),
    "j_mad": (1.0, 10.0, 0.0), "j_droll": (1.0, 10.0, 0.0),
    "j_fibonacci": (1.0, 8.0, 0.0), "j_jolly": (1.0, 8.0, 0.0),
    "j_onyx_agate": (1.0, 7.0, 0.0), "j_smiley": (1.0, 5.0, 0.0),
    "j_even_steven": (1.0, 4.0, 0.0), "j_joker": (1.0, 4.0, 0.0),
    "j_erosion": (1.0, 4.0, 0.0), "j_scholar": (1.0, 4.0, 20.0),
    "j_walkie_talkie": (1.0, 4.0, 10.0), "j_abstract": (1.0, 9.0, 0.0),
    "j_greedy_joker": (1.0, 3.0, 0.0), "j_lusty_joker": (1.0, 3.0, 0.0),
    "j_wrathful_joker": (1.0, 3.0, 0.0), "j_red_card": (1.0, 3.0, 0.0),
    "j_bootstraps": (1.0, 2.0, 0.0), "j_trousers": (1.0, 2.0, 0.0),
    "j_ride_the_bus": (1.0, 2.0, 0.0), "j_green_joker": (1.0, 2.0, 0.0),
    "j_fortune_teller": (1.0, 2.0, 0.0), "j_flash": (1.0, 2.0, 0.0),
    "j_swashbuckler": (1.0, 1.0, 0.0), "j_supernova": (1.0, 1.0, 0.0),
    "j_ceremonial": (1.0, 1.0, 0.0),
    # Chips
    "j_stuntman": (1.0, 0.0, 250.0), "j_ice_cream": (1.0, 0.0, 100.0),
    "j_devious": (1.0, 0.0, 100.0), "j_wily": (1.0, 0.0, 100.0),
    "j_clever": (1.0, 0.0, 80.0), "j_crafty": (1.0, 0.0, 80.0),
    "j_arrowhead": (1.0, 0.0, 50.0), "j_sly": (1.0, 0.0, 50.0),
    "j_odd_todd": (1.0, 0.0, 31.0), "j_banner": (1.0, 0.0, 30.0),
    "j_scary_face": (1.0, 0.0, 30.0), "j_stone": (1.0, 0.0, 25.0),
    "j_blue_joker": (1.0, 0.0, 30.0), "j_bull": (1.0, 0.0, 20.0),
    "j_runner": (1.0, 0.0, 15.0), "j_castle": (1.0, 0.0, 15.0),
}

#: Jokers whose value compounds between rounds; the shopper pays a premium.
SCALING = frozenset(
    {"j_green_joker", "j_ride_the_bus", "j_ice_cream", "j_flash", "j_constellation",
     "j_hologram", "j_lucky_cat", "j_obelisk", "j_supernova", "j_red_card",
     "j_abstract", "j_ceremonial", "j_trousers", "j_wee", "j_campfire",
     "j_vampire", "j_yorick", "j_hit_the_road", "j_caino", "j_egg"}
)

#: Effects that do not score directly; kept cheap on purpose.
UTILITY = frozenset(
    {"j_blueprint", "j_brainstorm", "j_mime", "j_burglar", "j_sock_and_buskin",
     "j_hanging_chad", "j_dusk", "j_four_fingers", "j_shortcut", "j_splash",
     "j_retrigger", "j_midas_mask", "j_fortune_teller"}
)


def joker_stats(card_or_key: Any, edition: str | None = None) -> tuple[float, float, float]:
    key = card_or_key if isinstance(card_or_key, str) else getattr(card_or_key, "key", "")
    ed = edition if edition is not None else getattr(card_or_key, "edition", None)

    if key in _KNOWN:
        xm, m, c = _KNOWN[key]
    else:
        cfg = (_CENTERS.get(key, {}) or {}).get("config", {}) or {}
        extra = cfg.get("extra") if isinstance(cfg, dict) else None
        xm, m, c = 1.0, 0.0, 0.0

        def take(d: Any, names: tuple[str, ...], cur: float) -> float:
            if not isinstance(d, dict):
                return cur
            for n in names:
                try:
                    if n in d and isinstance(d[n], (int, float)):
                        cur = max(cur, float(d[n]))
                except Exception:
                    pass
            return cur

        xm = take(cfg, ("Xmult", "x_mult"), xm)
        m = take(cfg, ("mult", "t_mult"), m)
        c = take(cfg, ("chips", "t_chips"), c)
        if isinstance(extra, dict):
            xm = take(extra, ("Xmult", "x_mult"), xm)
            m = take(extra, ("mult", "s_mult"), m)
            c = take(extra, ("chips",), c)
        if key in UTILITY:
            xm, m, c = 1.0, 0.0, 0.0

    # If a live card object is passed, extract current/effective counters from its ability dict
    ab = getattr(card_or_key, "ability", None)
    if isinstance(ab, (dict, Mapping)):
        live_xm = ab.get("x_mult")
        if live_xm is None:
            live_xm = ab.get("caino_xmult")
        if isinstance(live_xm, (int, float)):
            lx = float(live_xm)
            if key in ("j_constellation", "j_hologram", "j_lucky_cat", "j_vampire", "j_obelisk", "j_hit_the_road", "j_campfire", "j_madness", "j_throwback", "j_caino", "j_glass"):
                xm = lx
            elif key == "j_ramen":
                xm = lx
            elif key == "j_stencil":
                if lx >= 1.0:
                    xm = lx
            elif lx > 1.0:
                xm = max(xm, lx)
        # Live mult
        live_m = ab.get("mult")
        if live_m is None:
            live_m = ab.get("t_mult")
        if isinstance(live_m, (int, float)) and float(live_m) > 0.0:
            m = max(m, float(live_m))
        # Live chips
        live_c = ab.get("chips")
        if live_c is None:
            live_c = ab.get("t_chips")
        if isinstance(live_c, (int, float)) and float(live_c) > 0.0:
            c = max(c, float(live_c))

    if ed == "polychrome":
        xm *= 1.5
    elif ed == "holo":
        m += 10.0
    elif ed == "foil":
        c += 50.0
    return float(xm), float(m), float(c)


def joker_power(card: Any, owned_mult: float = 0.0, ante: int = 1) -> float:
    """Context-aware scalar value: how much this joker adds to a run.

    Roughly the multiplicative gain over the current additive mult, so xMult
    jokers get better as the joker set gets stronger (the thing plain
    trial-and-error has trouble learning from raw rewards).
    """
    key = getattr(card, "key", str(card))
    xm, m, c = joker_stats(card)
    base_mult = 10.0 + owned_mult
    if xm <= 1.001 and m <= 0.0 and c <= 0.0:
        # No direct scoring effect (Babylon, 8 Ball, Blueprint, ...): cheap
        # filler, not a real purchase -- the old formula priced every such
        # joker at the base mult and filled the slots with junk.
        gain = 2.2
    else:
        gain = xm * (base_mult + m) + c / 30.0
    if key in SCALING:
        gain *= 1.0 + 0.08 * max(0, ante - 1)
    if key in UTILITY:
        gain *= 0.6
    if getattr(card, "eternal", False):
        gain *= 0.9  # an eternal joker cannot be replaced later
    return float(gain)


def owned_stats(jokers: Any) -> tuple[float, float, float]:
    xm, m, c = 1.0, 0.0, 0.0
    for j in jokers:
        a, b, d = joker_stats(j)
        xm *= a
        m += b
        c += d
    return xm, m, c


def owned_mult(jokers: Any) -> float:
    _, m, _ = owned_stats(jokers)
    return m


def best_joker(cards: Any, owned: Any = (), ante: int = 1) -> tuple[int, float]:
    """Index and power of the best joker among ``cards``."""
    base = owned_mult(owned)
    best_i, best_p = -1, -1.0
    for i, card in enumerate(cards):
        p = joker_power(card, base, ante)
        if p > best_p:
            best_i, best_p = i, p
    return best_i, best_p


def weakest_owned(jokers: Any, ante: int = 1) -> tuple[int, float]:
    if not jokers:
        return -1, 0.0
    stats = [joker_power(j, 0.0, ante) for j in jokers]
    i = min(range(len(stats)), key=lambda k: stats[k])
    return i, stats[i]


__all__ = [
    "SCALING",
    "UTILITY",
    "best_joker",
    "joker_power",
    "joker_stats",
    "owned_mult",
    "owned_stats",
    "weakest_owned",
]
