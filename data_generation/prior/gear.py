"""
Gear signal model (paper Sec. 3.2; Appendix A "Gear structural response", "Gear modulation").

  x(t) = sum_k A_k(t) cos(2 pi k f_GMF t + phi_k(t)) + p(t) + eta(t)    Eq. (9)
  p(t) = sum_k A_p h_g(t - t_k)                                        Eq. (10)
  A_k(t) = 1 + beta_AM cos(2 pi f_r t),   phi_k(t) = beta_FM cos(2 pi f_r t),   f_GMF = Z f_r

Fault patterns: wear = AM; crack = FM + intermittent impulses;
missing tooth = strong AM + persistent impulses; broken tooth = strong AM/FM + dominant impulses.
"""

from typing import Dict, Tuple

import numpy as np
from scipy.signal import fftconvolve

from .condition_space import (DURATION, GEAR_FS_RATIO, TEETH_RANGE, sample_bearing_geometry,
                              sample_gear_kinematics, sample_primary_resonance,
                              sample_secondary_resonance, sample_snr)
from .measurement import measure
from .perturbation import cyclic_gain, drift_envelope, drift_times, sample_tooth_gains
from .response import h_single_mode, impulse_train, normalize, superpose_two_mode


# ─── meshing harmonics: sum_k A_k(t) cos(2 pi k f_GMF t + phi_k(t)) ────────────

def gear_carrier(t, fr, n_teeth, fs, rng, beta_am, beta_fm, n_am_harm,
                 k_cap=6, A_k_range=(0.3, 1.0)):
    """
    GMF carrier with amplitude modulation A_k(t) (multi-harmonic in f_r), phase modulation
    phi_k(t), Drift and Cyclic perturbations, a slow load envelope, and filtering through
    1-2 gear structural resonances (f_n,g, zeta_g).
    Harmonics above 0.45 f_s are discarded.
    """
    n   = len(t)
    gmf = n_teeth * fr
    k_nyq = max(1, int(fs * 0.40 / max(gmf, 1.0)))
    k_max = rng.randint(1, max(2, min(k_nyq + 1, k_cap + 1)))

    # amplitude modulation A_k(t); beta_AM capped so that A_k(t) > 0
    alphas  = [rng.uniform(0.4, 1.0) / m for m in range(1, n_am_harm + 1)]
    beta_am = min(beta_am, 0.95 / max(sum(alphas), 1e-6))
    a_mod   = np.ones(n)
    for m, alpha in enumerate(alphas, 1):
        a_mod += beta_am * alpha * np.cos(2*np.pi*m*fr*t + rng.uniform(0, 2*np.pi))
    a_mod  *= drift_envelope(t, rng)                       # Drift

    g_t = cyclic_gain(t, gmf, n_teeth, fs, rng)            # Cyclic

    slow  = np.cumsum(rng.normal(0, 1, n)); slow -= slow.mean()
    slow /= (np.abs(slow).max() + 1e-10)
    load  = 1.0 + rng.uniform(0.05, 0.30) * slow

    # phase modulation phi_k(t)
    phi_t = beta_fm * np.cos(2*np.pi*fr*t + rng.uniform(0, 2*np.pi))

    sig = np.zeros(n)
    for k in range(1, k_max + 1):
        if k * gmf > fs * 0.45:
            break
        A_k = rng.uniform(*A_k_range) / k
        sig += A_k * np.cos(2*np.pi*k*gmf*t + k*phi_t + rng.uniform(0, 2*np.pi))
    sig *= a_mod * g_t * load

    # gear structural resonance (Theta_struct: f_n,g, zeta_g)
    freqs = np.fft.rfftfreq(n, 1/fs); freqs[0] = 1e-6
    H     = np.ones(len(freqs)) * rng.uniform(0.2, 0.6)
    for _ in range(rng.randint(1, 3)):
        fn_g   = rng.uniform(max(200.0, gmf * 0.5), fs * 0.42)
        zeta_g = rng.uniform(0.03, 0.17)
        f_r    = freqs / fn_g
        H     += rng.uniform(0.5, 1.5) / np.sqrt((1-f_r**2)**2 + (2*zeta_g*f_r)**2 + 1e-12)
    sig = np.fft.irfft(np.fft.rfft(sig) * H, n)
    return normalize(sig), k_max, beta_am


def mesh_impacts(t, gmf, n_teeth, fs, rng):
    """Per-tooth micro-impacts: mesh stiffness variation excites a high-frequency resonance."""
    tooth_gain = sample_tooth_gains(rng, n_teeth)
    Tm      = 1.0 / max(gmf, 1.0)
    times   = np.arange(0, t[-1], Tm)
    times  += rng.normal(0, 0.02 * Tm, len(times))
    times   = times[(times >= 0) & (times <= t[-1])]
    tooth_i = (np.round(times * gmf) % n_teeth).astype(int)
    amps    = 0.3 + np.abs(tooth_gain[tooth_i] - 1.0) * 4.0
    amps   *= (1 + rng.normal(0, 0.20, len(times))); amps = np.maximum(amps, 0.05)

    fn_i  = rng.uniform(min(2000.0, fs*0.30), fs * 0.42)
    z_i   = rng.uniform(0.02, 0.08)
    h     = h_single_mode(fn_i, z_i, fs, None, rng)
    spike = np.zeros(len(t))
    idx   = np.clip((times * fs).round().astype(int), 0, len(t) - 1)
    np.add.at(spike, idx, amps)
    sig   = fftconvolve(spike, h)[:len(t)]
    return normalize(sig)


def clean_mesh(t, fr, fs, rng):
    """Healthy gear mesh: shallow AM, no FM/impulse. Returns (signal, n_teeth, gmf) or None."""
    z_max = min(TEETH_RANGE[1], int(fs * GEAR_FS_RATIO / max(fr, 1e-6)))
    if z_max < TEETH_RANGE[0]:
        return None
    n_teeth = int(rng.randint(TEETH_RANGE[0], z_max + 1))
    gmf     = n_teeth * fr
    sig, _, _ = gear_carrier(t, fr, n_teeth, fs, rng,
                             beta_am=rng.uniform(0.03, 0.15),
                             beta_fm=rng.uniform(0.0, 0.05),
                             n_am_harm=rng.randint(1, 3), k_cap=4)
    sig = sig + rng.uniform(0.05, 0.20) * mesh_impacts(t, gmf, n_teeth, fs, rng)
    return normalize(sig), n_teeth, gmf


def maybe_add_gearbox_background(fault, geo, t, fs, rng):
    """25% of bearing signals come from a gearbox-type installation: clean mesh superimposed."""
    if rng.rand() < 0.25:
        cm = clean_mesh(t, geo.fr, fs, rng)
        if cm is not None:
            fault = fault + rng.uniform(0.3, 1.2) * fault.std() * cm[0] / (cm[0].std() + 1e-10)
    return fault


# ─── localized fault impulses p(t) (Eq. (10)) ─────────────────────────────────

def fault_impulses(t, fs, fr, rng, jitter, amp_range, load_range, load_cycles_max,
                   amp_noise, amp_floor, mask_range=None) -> Tuple[np.ndarray, float, float, float, float]:
    """Once-per-revolution impulses A_p h_g(t - t_k) of the damaged tooth.
    Returns (p(t), f_n, zeta, r_zeta, rho)."""
    fn1, z1        = sample_primary_resonance(rng, fs, fr)
    fn2r, z2r, rho = sample_secondary_resonance(rng)
    T_fault_s = int(fs / max(fr, 1.0))
    times     = impulse_train(t, fr, jitter, rng, cumulative=False)   # phase-locked to rotation
    times     = drift_times(times, t[-1], fr, rng)                    # Drift
    n_imp     = len(times)
    A_p       = rng.uniform(*amp_range)
    beta_load = rng.uniform(*load_range)
    ph_load   = rng.uniform(0, 2*np.pi)
    load_mod  = 1.0 + beta_load * np.cos(2*np.pi * rng.uniform(1.0, load_cycles_max) * np.arange(n_imp) / max(n_imp-1, 1) + ph_load)
    amps      = A_p * load_mod * (1 + rng.normal(0, amp_noise, n_imp))
    amps      = np.maximum(amps, amp_floor)
    if mask_range is not None and rng.rand() < 0.25:   # intermittent contact (crack)
        mask  = rng.rand(n_imp) > rng.uniform(*mask_range)
        amps *= mask + 0.05 * ~mask
    p = superpose_two_mode(t, times, amps, fn1, z1, fn2r, z2r, rho, fs, rng, T_fault_s)
    return p, fn1, z1, z2r, rho


# ─── gear fault generators ────────────────────────────────────────────────────

def _gear_setup(seed):
    rng = np.random.RandomState(seed)
    fs, fr, n_teeth = sample_gear_kinematics(rng)
    snr = sample_snr(rng)
    n   = int(fs * DURATION); t = np.arange(n) / fs
    geo = sample_bearing_geometry(rng, fr)     # shaft carrying the gear (background harmonics)
    return rng, fs, fr, n_teeth, snr, n, t, geo


def make_gear_wear(seed: int) -> Tuple[np.ndarray, Dict, int]:
    """Tooth surface wear: AM-driven meshing harmonics + per-tooth micro-impacts; no impulses p(t)."""
    rng, fs, fr, n_teeth, snr, n, t, geo = _gear_setup(seed)
    gmf       = n_teeth * fr
    beta_am   = rng.uniform(0.25, 0.65)
    n_am_harm = rng.randint(2, 5)

    fault, k_max, beta_am = gear_carrier(t, fr, n_teeth, fs, rng,
                                         beta_am, rng.uniform(0.0, 0.15), n_am_harm)
    fault += rng.uniform(0.10, 0.40) * mesh_impacts(t, gmf, n_teeth, fs, rng)

    sig = measure(fault, geo, t, n, fs, rng, snr)
    params = dict(fault_type='gear_wear', gmf=gmf, n_teeth=n_teeth,
                  k_max=k_max, beta_am=beta_am, n_am_harm=n_am_harm,
                  fr=fr, fs=fs, snr=snr)
    return sig, params, fs


def make_gear_crack(seed: int) -> Tuple[np.ndarray, Dict, int]:
    """Root crack: FM-dominant meshing harmonics + moderate, intermittent impulses."""
    rng, fs, fr, n_teeth, snr, n, t, geo = _gear_setup(seed)
    gmf       = n_teeth * fr
    beta_fm   = rng.uniform(0.30, 0.80)
    beta_am   = rng.uniform(0.10, 0.35)
    n_am_harm = rng.randint(1, 4)

    carrier, k_max, beta_am = gear_carrier(t, fr, n_teeth, fs, rng,
                                           beta_am, beta_fm, n_am_harm, k_cap=5)
    fault = carrier * rng.uniform(0.50, 0.90)
    p, fn1, z1, z2r, rho = fault_impulses(t, fs, fr, rng, jitter=0.040, amp_range=(0.30, 0.70),
                                          load_range=(0.25, 0.55), load_cycles_max=4.0,
                                          amp_noise=0.15, amp_floor=0.05, mask_range=(0.15, 0.40))
    fault += p

    sig = measure(fault, geo, t, n, fs, rng, snr)
    params = dict(fault_type='gear_crack', gmf=gmf, n_teeth=n_teeth,
                  k_max=k_max, beta_fm=beta_fm, beta_am=beta_am,
                  fn1=fn1, zeta1=z1, z2_ratio=z2r, A2=rho,
                  fr=fr, fs=fs, snr=snr)
    return sig, params, fs


def make_gear_missing(seed: int) -> Tuple[np.ndarray, Dict, int]:
    """Missing tooth: strong AM + strong, persistent impulses."""
    rng, fs, fr, n_teeth, snr, n, t, geo = _gear_setup(seed)
    gmf       = n_teeth * fr
    beta_am   = rng.uniform(0.45, 0.85)
    beta_fm   = rng.uniform(0.10, 0.35)
    n_am_harm = rng.randint(2, 5)

    carrier, k_max, beta_am = gear_carrier(t, fr, n_teeth, fs, rng,
                                           beta_am, beta_fm, n_am_harm, k_cap=5)
    fault = carrier * rng.uniform(0.15, 0.45)
    p, fn1, z1, _, rho = fault_impulses(t, fs, fr, rng, jitter=0.025, amp_range=(0.60, 1.20),
                                        load_range=(0.20, 0.45), load_cycles_max=3.0,
                                        amp_noise=0.15, amp_floor=0.05)
    fault += p

    sig = measure(fault, geo, t, n, fs, rng, snr)
    params = dict(fault_type='gear_missing', gmf=gmf, n_teeth=n_teeth,
                  k_max=k_max, beta_am=beta_am, beta_fm=beta_fm,
                  fn1=fn1, zeta1=z1, A2=rho,
                  fr=fr, fs=fs, snr=snr)
    return sig, params, fs


def make_gear_broken(seed: int) -> Tuple[np.ndarray, Dict, int]:
    """Broken tooth: weak meshing harmonics + very strong AM/FM + dominant impulses."""
    rng, fs, fr, n_teeth, snr, n, t, geo = _gear_setup(seed)
    gmf       = n_teeth * fr
    beta_am   = rng.uniform(0.60, 0.95)
    beta_fm   = rng.uniform(0.25, 0.60)
    n_am_harm = rng.randint(2, 5)

    carrier, k_max, beta_am = gear_carrier(t, fr, n_teeth, fs, rng,
                                           beta_am, beta_fm, n_am_harm,
                                           k_cap=4, A_k_range=(0.2, 0.6))
    fault = carrier * rng.uniform(0.05, 0.20)
    p, fn1, z1, _, rho = fault_impulses(t, fs, fr, rng, jitter=0.020, amp_range=(1.20, 2.50),
                                        load_range=(0.15, 0.35), load_cycles_max=2.5,
                                        amp_noise=0.12, amp_floor=0.20)
    fault += p

    sig = measure(fault, geo, t, n, fs, rng, snr)
    params = dict(fault_type='gear_broken', gmf=gmf, n_teeth=n_teeth,
                  k_max=k_max, beta_am=beta_am, beta_fm=beta_fm,
                  fn1=fn1, zeta1=z1, A2=rho,
                  fr=fr, fs=fs, snr=snr)
    return sig, params, fs
