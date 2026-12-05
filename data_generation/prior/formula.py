"""
Physics-informed formula text generator.
Converts the params dict from SignalGenerator into the formula string paired with each signal
(tokenized by DistilBERT for the formula encoder).

Format: "{fault_type}: h(t)=t*exp(-{decay}t)*sin({wd}t) {AM_expr} {key_params}"
  - fault_type   : semantic anchor (DistilBERT understands this)
  - h(t) formula : doubly-damped impulse response with representative decay/wd values
  - AM_expr      : amplitude modulation formula
  - key_params   : fault_freq, fn, zeta, fr, fs (each unique per signal)

Each formula string is unique (different numerical values per sample).
Representative decay = 1.65 * zeta * wn  (midpoint of alpha ∈ [0.3,1.0] * zeta*wn)
"""

import numpy as np
from typing import Dict


def make_formula_text(params: Dict) -> str:
    ft = params['fault_type']
    if   ft == 'healthy':      return _formula_healthy(params)
    elif ft == 'outer_race':   return _formula_outer(params)
    elif ft == 'inner_race':   return _formula_inner(params)
    elif ft == 'ball_fault':   return _formula_ball(params)
    elif ft == 'compound':     return _formula_compound(params)
    elif ft == 'gear_wear':    return _formula_gear_wear(params)
    elif ft == 'gear_crack':   return _formula_gear_crack(params)
    elif ft == 'gear_missing': return _formula_gear_missing(params)
    elif ft == 'gear_broken':  return _formula_gear_broken(params)
    else: raise ValueError(f"Unknown fault_type: {ft}")


# ── helpers ────────────────────────────────────────────────────────────────────

def _decay_wd(fn: float, zeta: float):
    """Representative decay rate and damped freq for formula text."""
    wn    = 2 * np.pi * fn
    wd    = wn * np.sqrt(max(1.0 - zeta**2, 0.001))
    decay = 1.65 * zeta * wn   # E[alpha] = 0.65*zeta*wn → total = 1.65*zeta*wn
    return round(decay), round(wd)


# ── per-type formula builders ──────────────────────────────────────────────────

def _formula_healthy(p: Dict) -> str:
    return (
        f"healthy: harmonic_bg fr={p['fr']:.1f}Hz "
        f"n_harm={p['n_harmonics']} n_modes={p['n_modes']} fs={p['fs']}"
    )


def _formula_outer(p: Dict) -> str:
    decay, wd = _decay_wd(p['fn1'], p['zeta1'])
    return (
        f"outer_race: h=t*exp(-{decay}t)*sin({wd}t) "
        f"A_k=const(static_load_zone) "
        f"BPFO={p['fault_freq']:.1f}Hz fn={p['fn1']:.0f}Hz "
        f"z={p['zeta1']:.4f} fr={p['fr']:.1f}Hz fs={p['fs']}"
    )


def _formula_inner(p: Dict) -> str:
    decay, wd = _decay_wd(p['fn1'], p['zeta1'])
    return (
        f"inner_race: h=t*exp(-{decay}t)*sin({wd}t) "
        f"rotAM=1+{p['beta']:.2f}*cos(2pi*{p['fr']:.1f}t)+{p['beta']*p['a2_coeff']:.2f}*cos(4pi*{p['fr']:.1f}t) "
        f"BPFI={p['fault_freq']:.1f}Hz fn={p['fn1']:.0f}Hz "
        f"z={p['zeta1']:.4f} fr={p['fr']:.1f}Hz fs={p['fs']}"
    )


def _formula_ball(p: Dict) -> str:
    decay, wd = _decay_wd(p['fn'], p['zeta'])
    return (
        f"ball_fault: h=t*exp(-{decay}t)*sin({wd}t) "
        f"ftfAM=1+{p['beta']:.2f}*cos(2pi*{p['ftf']:.1f}t)+{p['beta']*p['a2_coeff']:.2f}*cos(4pi*{p['ftf']:.1f}t) "
        f"BSF={p['fault_freq']:.1f}Hz FTF={p['ftf']:.1f}Hz fn={p['fn']:.0f}Hz "
        f"z={p['zeta']:.4f} fr={p['fr']:.1f}Hz fs={p['fs']}"
    )


def _formula_gear_wear(p: Dict) -> str:
    return (
        f"gear_wear: GMF_harmonics K={p['k_max']} "
        f"AM=1+{p['beta_am']:.2f}*cos(2pi*{p['fr']:.1f}t)+... n_am={p['n_am_harm']} "
        f"GMF={p['gmf']:.0f}Hz Z={p['n_teeth']} "
        f"fr={p['fr']:.1f}Hz fs={p['fs']}"
    )


def _formula_gear_crack(p: Dict) -> str:
    decay, wd = _decay_wd(p['fn1'], p['zeta1'])
    return (
        f"gear_crack: GMF_harmonics K={p['k_max']} "
        f"FM_dominant=cos(kGMF*t+{p['beta_fm']:.2f}*cos(2pi*{p['fr']:.1f}t)) "
        f"AM_beta={p['beta_am']:.2f} "
        f"fr_impulse_moderate=h=t*exp(-{decay}t)*sin({wd}t) "
        f"GMF={p['gmf']:.0f}Hz Z={p['n_teeth']} fn={p['fn1']:.0f}Hz "
        f"z={p['zeta1']:.4f} fr={p['fr']:.1f}Hz fs={p['fs']}"
    )


def _formula_gear_missing(p: Dict) -> str:
    decay, wd = _decay_wd(p['fn1'], p['zeta1'])
    return (
        f"gear_missing: GMF_harmonics K={p['k_max']} "
        f"AM_strong=1+{p['beta_am']:.2f}*cos(2pi*{p['fr']:.1f}t)+... "
        f"FM_beta={p['beta_fm']:.2f} "
        f"fr_impulse_strong=h=t*exp(-{decay}t)*sin({wd}t) "
        f"GMF={p['gmf']:.0f}Hz Z={p['n_teeth']} fn={p['fn1']:.0f}Hz "
        f"z={p['zeta1']:.4f} fr={p['fr']:.1f}Hz fs={p['fs']}"
    )


def _formula_gear_broken(p: Dict) -> str:
    decay, wd = _decay_wd(p['fn1'], p['zeta1'])
    return (
        f"gear_broken: GMF_weak K={p['k_max']} "
        f"AM_strong=1+{p['beta_am']:.2f}*cos(2pi*{p['fr']:.1f}t)+... "
        f"FM=cos(kGMF*t+{p['beta_fm']:.2f}*cos(2pi*{p['fr']:.1f}t)) "
        f"fr_impulse_dominant=h=t*exp(-{decay}t)*sin({wd}t) "
        f"GMF={p['gmf']:.0f}Hz Z={p['n_teeth']} fn={p['fn1']:.0f}Hz "
        f"z={p['zeta1']:.4f} fr={p['fr']:.1f}Hz fs={p['fs']}"
    )


def _formula_compound(p: Dict) -> str:
    decay_o, wd_o = _decay_wd(p['fn_o'], p['zeta_o'])
    decay_i, wd_i = _decay_wd(p['fn_i'], p['zeta_i'])
    return (
        f"compound: "
        f"OR h=t*exp(-{decay_o}t)*sin({wd_o}t) BPFO={p['ff_o']:.1f}Hz fn_o={p['fn_o']:.0f}Hz "
        f"IR h=t*exp(-{decay_i}t)*sin({wd_i}t) BPFI={p['ff_i']:.1f}Hz fn_i={p['fn_i']:.0f}Hz "
        f"fr={p['fr']:.1f}Hz fs={p['fs']}"
    )
