"""rl_upgrade — a search, value-function and shop-policy stack for Balatro RL.

The repository already had two useful pieces: Jackdaw's Rust engine (fast,
cloneable, exact scoring) and a flat MaskablePPO baseline.  This package adds
what the plan calls for on top of them:

* :mod:`rl_upgrade.sim`      engine wrappers, shared-shuffle imagined draws,
                             round rollouts, run snapshots;
* :mod:`rl_upgrade.features`  state encoder (joker counters, deck, boss);
* :mod:`rl_upgrade.value`     the fortune teller (ensemble, calibration);
* :mod:`rl_upgrade.player`    lookahead player with the epsilon safety rule;
* :mod:`rl_upgrade.shopper`   shop / blind / pack policy (heuristic + PPO);
* :mod:`rl_upgrade.evaluate`  fixed seeds, Wilson intervals, death analysis;
* :mod:`rl_upgrade.loop`      bootstrap -> value -> search -> retrain.
"""

__version__ = "1.0.0"
