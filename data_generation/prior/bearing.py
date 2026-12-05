"""
Bearing signal model (paper Sec. 3.1; Appendix A "Bearing structural response",
"Bearing amplitude modulation").

  x(t) = sum_k A_k h(t - t_k) + b(t) + eta(t)              Eq. (1)
  t_k  = k / f_fault + eps_k                                Eq. (2)
  f_fault in {BPFO, BPFI, BSF}                              Eqs. (3)-(5)
  Outer: A_k = A;  Inner: A_k = A[1 + beta cos(2 pi f_r t_k) + ...];
  Ball:  A_k = A[1 + beta cos(pi f_r (1 - d/D cos alpha) t_k) + ...]   Eqs. (6)-(8)
"""

from typing import Dict, Tuple

import numpy as np

from .condition_space import (DURATION, sample_ball_damage, sample_bearing_geometry,
                              sample_fs_fr, sample_inner_race_damage, sample_primary_resonance,
                              sample_secondary_resonance, sample_snr)
from .gear import maybe_add_gearbox_background
from .measurement import measure
from .perturbation import drift_times
from .response import impulse_train, superpose_single_mode, superpose_two_mode

# timing jitter eps_k (relative std of the inter-impulse interval)
JITTER = dict(outer_race=0.040, inner_race=0.055, ball_fault=0.090)


def _bearing_setup(seed):
    rng = np.random.RandomState(seed)
    fs, fr = sample_fs_fr(rng)
    geo = sample_bearing_geometry(rng, fr)
    snr = sample_snr(rng)
    n   = int(fs*DURATION); t = np.arange(n)/fs
    return rng, fs, fr, geo, snr, n, t


def _amplitude_jitter(amps, rng, floor=0.05):
    amps *= (1 + rng.normal(0, 0.15, len(amps)))
    return np.maximum(amps, floor)


def _intermittent(amps, rng, p, drop_range):
    """With probability p, a random subset of impulses is nearly suppressed (intermittent contact)."""
    if rng.rand() < p:
        mask  = rng.rand(len(amps)) > rng.uniform(*drop_range)
        amps *= mask + 0.05 * ~mask
    return amps


def _outer_amplitudes(times, geo, rng):
    """A_k = A; 30% of signals carry a weak load-zone modulation."""
    if rng.rand() < 0.70:
        return np.ones(len(times))
    beta_o = rng.uniform(0.2, 0.5)
    return 1.0 + beta_o * np.cos(2*np.pi*geo.fr*times + rng.uniform(0, 2*np.pi))


# ─── bearing fault generators ─────────────────────────────────────────────────

def make_outer_race(seed: int) -> Tuple[np.ndarray, Dict, int]:
    rng, fs, fr, geo, snr, n, t = _bearing_setup(seed)
    ff        = geo.bpfo
    T_fault_s = int(fs/max(ff,1.0))
    fn1, z1        = sample_primary_resonance(rng, fs, ff)
    fn2r, z2r, rho = sample_secondary_resonance(rng)

    times = impulse_train(t, ff, JITTER['outer_race'], rng, cumulative=True)
    times = drift_times(times, t[-1], ff, rng)                         # Drift
    amps  = _amplitude_jitter(_outer_amplitudes(times, geo, rng), rng)
    amps  = _intermittent(amps, rng, 0.20, (0.05, 0.20))

    fault = superpose_two_mode(t,times,amps,fn1,z1,fn2r,z2r,rho,fs,rng,T_fault_s)
    fault = maybe_add_gearbox_background(fault, geo, t, fs, rng)
    sig   = measure(fault, geo, t, n, fs, rng, snr)

    params = dict(fault_type='outer_race', fn1=fn1, zeta1=z1,
                  fn2_ratio=fn2r, z2_ratio=z2r, A2=rho,
                  fault_freq=ff, fr=fr, fs=fs, snr=snr)
    return sig, params, fs


def make_inner_race(seed: int) -> Tuple[np.ndarray, Dict, int]:
    rng, fs, fr, geo, snr, n, t = _bearing_setup(seed)
    ff        = geo.bpfi
    T_fault_s = int(fs/max(ff,1.0))
    fn1, z1        = sample_primary_resonance(rng, fs, ff)
    fn2r, z2r, rho = sample_secondary_resonance(rng)

    times = impulse_train(t, ff, JITTER['inner_race'], rng, cumulative=True)
    times = drift_times(times, t[-1], ff, rng)                         # Drift
    beta, a2, a3 = sample_inner_race_damage(rng)
    ph1,ph2,ph3  = rng.uniform(0,2*np.pi,3)
    amps  = (1.0 + beta*np.cos(2*np.pi*geo.fr*times+ph1)               # rotational modulation, Eq. (7)
                 + beta*a2*np.cos(4*np.pi*geo.fr*times+ph2)
                 + beta*a3*np.cos(6*np.pi*geo.fr*times+ph3))
    amps  = _amplitude_jitter(amps, rng)
    amps  = _intermittent(amps, rng, 0.30, (0.15, 0.40))

    fault = superpose_two_mode(t,times,amps,fn1,z1,fn2r,z2r,rho,fs,rng,T_fault_s)
    fault = maybe_add_gearbox_background(fault, geo, t, fs, rng)
    sig   = measure(fault, geo, t, n, fs, rng, snr)

    params = dict(fault_type='inner_race', fn1=fn1, zeta1=z1,
                  fn2_ratio=fn2r, z2_ratio=z2r, A2=rho,
                  fault_freq=ff, fr=fr, fs=fs, snr=snr,
                  beta=beta, a2_coeff=a2, a3_coeff=a3)
    return sig, params, fs


def make_ball_fault(seed: int) -> Tuple[np.ndarray, Dict, int]:
    rng, fs, fr, geo, snr, n, t = _bearing_setup(seed)
    # a defective ball may strike both races per revolution: impulses recur at f_BSF or 2 f_BSF
    bsf_mult  = float(rng.choice([1.0, 2.0], p=[0.35, 0.65]))
    ff        = geo.bsf * bsf_mult
    T_fault_s = int(fs/max(ff,1.0))
    fn, zeta  = sample_primary_resonance(rng, fs, ff)

    times = impulse_train(t, ff, JITTER['ball_fault'], rng, cumulative=True)
    times = drift_times(times, t[-1], ff, rng)                         # Drift
    beta, a2 = sample_ball_damage(rng)
    ph1,ph2  = rng.uniform(0,2*np.pi,2)
    amps  = (1.0 + beta*np.cos(2*np.pi*geo.ftf*times+ph1)              # cage-rate modulation, Eq. (8)
                 + beta*a2*np.cos(4*np.pi*geo.ftf*times+ph2))
    amps  = _amplitude_jitter(amps, rng)
    amps  = _intermittent(amps, rng, 0.35, (0.15, 0.45))
    if bsf_mult == 2.0:   # alternate inner/outer-race contacts have different transfer paths
        amps[1::2] *= rng.uniform(0.4, 0.9)

    fault = superpose_single_mode(t,times,amps,fn,zeta,fs,rng,T_fault_s)
    fault = maybe_add_gearbox_background(fault, geo, t, fs, rng)
    sig   = measure(fault, geo, t, n, fs, rng, snr)

    params = dict(fault_type='ball_fault', fn=fn, zeta=zeta,
                  fault_freq=ff, ftf=geo.ftf, bsf_mult=bsf_mult,
                  fr=fr, fs=fs, snr=snr,
                  beta=beta, a2_coeff=a2)
    return sig, params, fs


def make_compound(seed: int) -> Tuple[np.ndarray, Dict, int]:
    """Compound fault: independent outer-race and inner-race components superimposed."""
    rng, fs, fr, geo, snr, n, t = _bearing_setup(seed)

    # outer-race component
    ff_o = geo.bpfo; Tf_o = int(fs/max(ff_o,1.0))
    fn_o, z_o = sample_primary_resonance(rng, fs, ff_o)
    t_o  = impulse_train(t, ff_o, JITTER['outer_race'], rng, cumulative=True)
    t_o  = drift_times(t_o, t[-1], ff_o, rng)                          # Drift
    a_o  = _amplitude_jitter(_outer_amplitudes(t_o, geo, rng), rng)
    fn2r, z2r, rho_o = sample_secondary_resonance(rng)
    fault = superpose_two_mode(t,t_o,a_o,fn_o,z_o,fn2r,z2r,rho_o,fs,rng,Tf_o)

    # inner-race component
    ff_i = geo.bpfi; Tf_i = int(fs/max(ff_i,1.0))
    fn_i, z_i = sample_primary_resonance(rng, fs, ff_i)
    t_i  = impulse_train(t, ff_i, JITTER['inner_race'], rng, cumulative=True)
    t_i  = drift_times(t_i, t[-1], ff_i, rng)                          # Drift
    a2_i = rng.uniform(0.15,0.30)
    b_i  = min(rng.uniform(0.55,0.90), 0.95/(1.0+a2_i))
    ph_i1,ph_i2 = rng.uniform(0,2*np.pi,2)
    a_i  = (1+b_i*np.cos(2*np.pi*geo.fr*t_i+ph_i1)+b_i*a2_i*np.cos(4*np.pi*geo.fr*t_i+ph_i2))*rng.uniform(0.3,0.7)
    a_i  = _amplitude_jitter(a_i, rng, floor=0.02)
    a_i  = _intermittent(a_i, rng, 0.25, (0.10, 0.35))
    fn2r_i, z2r_i, rho_i = sample_secondary_resonance(rng)
    fault += superpose_two_mode(t,t_i,a_i,fn_i,z_i,fn2r_i,z2r_i,rho_i,fs,rng,Tf_i)

    fault = maybe_add_gearbox_background(fault, geo, t, fs, rng)
    sig   = measure(fault, geo, t, n, fs, rng, snr)

    params = dict(fault_type='compound',
                  fn_o=fn_o, zeta_o=z_o, ff_o=ff_o,
                  fn_i=fn_i, zeta_i=z_i, ff_i=ff_i,
                  fr=fr, fs=fs, snr=snr, beta_i=b_i)
    return sig, params, fs
