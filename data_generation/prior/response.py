"""
Structural impulse response and impulse superposition.

  x_imp(t) = sum_k A_k h(t - t_k)                      (paper Eq. (1), bearing; Eq. (10), gear p(t))
  t_k      = k / f_fault + eps_k                       (Eq. (2))
  h(t)     = primary damped mode + rho * secondary mode (Appendix A)

Shared by bearing faults and localized gear-fault impulses.
"""

from typing import Optional

import numpy as np

from .perturbation import residual


def normalize(h: np.ndarray) -> np.ndarray:
    pk = np.max(np.abs(h)); return h / pk if pk > 1e-10 else h


def h_length(fn: float, zeta: float, fs: int, T_fault_s: Optional[int] = None) -> int:
    decay = int(5.0 / (2*np.pi * fn * max(zeta, 0.005)) * fs)
    L     = max(32, min(decay, int(fs * 0.10)))
    return max(L, T_fault_s) if T_fault_s else L


# ─── impulse times t_k (Eq. (2)) ──────────────────────────────────────────────

def impulse_train(t: np.ndarray, f_fault: float, jitter: float,
                  rng: np.random.RandomState, cumulative: bool = False) -> np.ndarray:
    """cumulative=True -> bearing random-walk slip; False -> gear phase-locked jitter."""
    Tf    = 1.0 / max(f_fault, 0.5)
    n_imp = int(t[-1] / Tf) + 2
    if cumulative:
        gaps  = Tf * (1.0 + rng.normal(0, jitter, n_imp))
        times = np.cumsum(gaps) - gaps[0]
    else:
        times = np.arange(n_imp) * Tf + rng.normal(0, jitter * Tf, n_imp)
    return times[(times >= 0) & (times <= t[-1])]


# ─── structural response h(t) (Appendix A) ────────────────────────────────────

def h_single_mode(fn, zeta, fs, T_fault_s, rng):
    """Single damped resonance mode."""
    wn    = 2*np.pi*fn
    wd    = wn * np.sqrt(max(1.0 - zeta**2, 0.001))
    alpha = zeta * wn * rng.uniform(0.3, 1.0)
    L     = h_length(fn, zeta, fs, T_fault_s)
    tv    = np.arange(L) / fs
    h     = tv * np.exp(-(alpha + zeta*wn)*tv) * np.sin(wd*tv)
    return normalize(h)


def h_two_mode(fn1, z1, fn2_ratio, z2_ratio, rho, fs, T_fault_s, rng):
    """Primary mode + secondary mode (omega_n2 = r_f omega_n, zeta_2 = r_zeta zeta, amplitude rho)."""
    fn2 = min(fn1*fn2_ratio, fs*0.40, 12000.0);  z2 = z1*z2_ratio
    wn1 = 2*np.pi*fn1; wd1 = wn1*np.sqrt(max(1-z1**2, 0.001))
    wn2 = 2*np.pi*fn2; wd2 = wn2*np.sqrt(max(1-z2**2, 0.001))
    a1  = z1*wn1*rng.uniform(0.3,1.0);  a2 = z2*wn2*rng.uniform(0.3,1.0)
    L   = max(h_length(fn1,z1,fs,T_fault_s), h_length(fn2,z2,fs))
    tv  = np.arange(L)/fs
    h   = (tv*np.exp(-(a1+z1*wn1)*tv)*np.sin(wd1*tv)
         + rho*tv*np.exp(-(a2+z2*wn2)*tv)*np.sin(wd2*tv))
    return normalize(h)


# ─── superposition sum_k A_k h(t - t_k) ───────────────────────────────────────

def superpose_single_mode(sig_t, times, amps, fn, zeta, fs, rng, T_fault_s, fn_j=0.04, z_j=0.15):
    sig = np.zeros(len(sig_t));  dt = sig_t[1]-sig_t[0]
    for ti, ai in zip(times, amps):
        fn_i = fn*(1+rng.normal(0,fn_j))
        z_i  = float(np.clip(zeta*(1+rng.normal(0,z_j)), 0.003, 0.90))
        hi   = residual(h_single_mode(fn_i,z_i,fs,T_fault_s,rng), rng)
        idx  = int(round(ti/dt)); end=min(idx+len(hi),len(sig)); seg=end-idx
        if 0<=idx and seg>0: sig[idx:end] += ai*hi[:seg]
    return sig


def superpose_two_mode(sig_t, times, amps, fn1, z1, fn2_ratio, z2_ratio, rho,
                       fs, rng, T_fault_s, fn_j=0.04, z_j=0.15):
    sig = np.zeros(len(sig_t));  dt = sig_t[1]-sig_t[0]
    for ti, ai in zip(times, amps):
        fn1_i = fn1*(1+rng.normal(0,fn_j))
        z1_i  = float(np.clip(z1*(1+rng.normal(0,z_j)), 0.003, 0.45))
        hi    = residual(h_two_mode(fn1_i,z1_i,fn2_ratio,z2_ratio,rho,fs,T_fault_s,rng), rng)
        idx   = int(round(ti/dt)); end=min(idx+len(hi),len(sig)); seg=end-idx
        if 0<=idx and seg>0: sig[idx:end] += ai*hi[:seg]
    return sig
