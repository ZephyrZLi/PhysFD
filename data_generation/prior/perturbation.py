"""
Stochastic perturbations (paper Sec. 3.4; Appendix C, Table "perturbation strength").

  Residual : h(t - t_k) * (1 + sigma_res,k),  sigma_res,k ~ U(0.05, 0.40) per impulse
  Cyclic   : per-tooth gain (1 + sigma_cyc u_z), u_z ~ N(0, 1), sigma_cyc ~ U(0.06, 0.25)  (gear only)
  Drift    : A_k(t) * (1 + sigma_drift t/T)   and   t_k + sigma_drift (t_k/T) / f_fault,
             sigma_drift ~ U(0.05, 0.30)

These introduce instance-level variability under a fixed physical state theta.
"""

import numpy as np

RES_RANGE   = (0.05, 0.40)
CYC_RANGE   = (0.06, 0.25)
DRIFT_RANGE = (0.05, 0.30)


# ─── Residual ─────────────────────────────────────────────────────────────────

def residual(h: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    sigma_res = rng.uniform(*RES_RANGE)
    return h * (1.0 + sigma_res)


# ─── Cyclic ───────────────────────────────────────────────────────────────────

def sample_tooth_gains(rng: np.random.RandomState, n_teeth: int) -> np.ndarray:
    return 1.0 + rng.normal(0, rng.uniform(*CYC_RANGE), n_teeth)


def cyclic_gain(t: np.ndarray, gmf: float, n_teeth: int, fs: int,
                rng: np.random.RandomState) -> np.ndarray:
    """Gain of the tooth in mesh at time t, z(t) = floor(f_GMF t) mod Z, lightly smoothed."""
    tooth_gain = sample_tooth_gains(rng, n_teeth)
    tooth_idx  = (np.floor(t * gmf) % n_teeth).astype(int)
    g_t        = tooth_gain[tooth_idx]
    w          = max(3, int(fs / max(gmf, 1.0) * 0.3)) | 1
    return np.convolve(g_t, np.ones(w) / w, mode='same')


# ─── Drift ────────────────────────────────────────────────────────────────────

def drift_times(times: np.ndarray, T: float, f_fault: float, rng: np.random.RandomState) -> np.ndarray:
    """Impulse timing drift: t_k + sigma_drift * (t_k/T) * (1/f_fault)."""
    sigma_drift = rng.uniform(*DRIFT_RANGE)
    drifted = times + sigma_drift * (times / T) * (1.0 / max(f_fault, 1e-6))
    return drifted[(drifted >= 0) & (drifted <= T)]


def drift_envelope(t: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """Amplitude drift factor (1 + sigma_drift * t/T) applied to the gear modulation A_k(t)."""
    sigma_drift = rng.uniform(*DRIFT_RANGE)
    return 1.0 + sigma_drift * t / t[-1]
