"""rl_simple -- greedy plays the cards, a learned policy owns the shop.

This folder holds one approach end to end:

* :mod:`rl_simple.shop_gym` -- Gymnasium env over the shop half of a run
  (``MaskablePPO`` action masks, reward = bosses cleared + win bonus);
* :mod:`rl_simple.shop_bc` -- record the greedy shopper and behaviour-clone it;
* :mod:`rl_simple.train_shop_sb3` -- BC warm start, then PPO, with ratcheted
  validation checkpoints;
* :mod:`rl_simple.cli` -- ``collect``, ``train`` and ``eval`` commands.

The Balatro engine wrappers it builds on (``Run``, ``GreedyScorePlayer``,
``ShopEnv``, ``evaluate``) already live and are tested in ``rl_upgrade``; they
are shared, not duplicated.  ``rl_upgrade``'s package sits one level down
(``rl_upgrade/rl_upgrade``), so this module puts that parent directory on
``sys.path`` -- which is what makes ``import rl_simple`` work from the
repository root.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_UPGRADE_DIR = _REPO_ROOT / "rl_upgrade"

if (_UPGRADE_DIR / "rl_upgrade").is_dir() and str(_UPGRADE_DIR) not in sys.path:
    sys.path.insert(0, str(_UPGRADE_DIR))

__version__ = "0.1.0"
