"""
Entry point of the physics-driven prior: one call = one sampled physical state theta,
one synthesized signal, and the parameters needed to write its formula.
"""

from typing import Dict, Tuple

import numpy as np

from .bearing import make_ball_fault, make_compound, make_inner_race, make_outer_race
from .gear import make_gear_broken, make_gear_crack, make_gear_missing, make_gear_wear
from .healthy import make_healthy

FAULT_TYPES = ['healthy', 'outer_race', 'inner_race', 'ball_fault', 'compound',
               'gear_wear', 'gear_crack', 'gear_missing', 'gear_broken']
LABEL_MAP   = {t: i for i, t in enumerate(FAULT_TYPES)}

_GENERATORS = {
    'healthy':      make_healthy,
    'outer_race':   make_outer_race,
    'inner_race':   make_inner_race,
    'ball_fault':   make_ball_fault,
    'compound':     make_compound,
    'gear_wear':    make_gear_wear,
    'gear_crack':   make_gear_crack,
    'gear_missing': make_gear_missing,
    'gear_broken':  make_gear_broken,
}


class SignalGenerator:
    """Instantiate once; call generate(fault_type, seed) repeatedly. No real data is used."""

    def generate(self, fault_type: str, seed: int) -> Tuple[np.ndarray, Dict, int]:
        """Returns (signal [N], params, fs); params feeds prior.formula.make_formula_text."""
        if fault_type not in _GENERATORS:
            raise ValueError(f"Unknown fault_type: {fault_type}")
        return _GENERATORS[fault_type](seed)
