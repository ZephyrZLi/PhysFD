"""
Measurement process (paper Appendix A, "Measurement Process"; Theta_meas in Appendix B).

  eta(t) : colored noise, S(f) ~ 1/f^gamma, plus 0-3 narrowband resonance peaks (f_Q, Q)
  b(t)   : operational background (shaft-synchronous harmonics)
  x(t)   = fault(t) + b(t) + eta(t), with eta scaled to the sampled SNR
"""

import numpy as np

GAMMA_RANGE = (0.5, 1.8)     # spectral tilt gamma
FQ_MIN      = 200.0          # noise-floor resonance f_Q in [200, 0.40 f_s] Hz
FQ_FS_RATIO = 0.40
Q_RANGE     = (10.0, 50.0)   # noise-floor resonance quality factor


def colored_noise(n: int, rng: np.random.RandomState, fs: int = 20480) -> np.ndarray:
    """Unit-variance colored noise eta(t)."""
    gamma = rng.uniform(*GAMMA_RANGE)
    w     = rng.normal(0, 1, n)
    f     = np.fft.rfftfreq(n, 1/fs); f[0] = 1e-6
    W_col = np.fft.rfft(w) / (f ** (gamma / 2))

    n_res = rng.choice([0, 1, 2, 3], p=[0.30, 0.40, 0.20, 0.10])
    H     = np.ones(len(W_col), dtype=complex)
    f_max = fs * FQ_FS_RATIO
    for _ in range(n_res):
        f_Q   = rng.uniform(FQ_MIN, f_max)
        z_res = 1.0 / (2.0 * rng.uniform(*Q_RANGE))
        amp   = rng.uniform(0.3, 2.0)
        f_r   = f / f_Q
        H    += amp / (np.sqrt((1 - f_r**2)**2 + (2*z_res*f_r)**2) + 1e-12)

    out = np.fft.irfft(W_col * H, n)
    out -= out.mean()
    std  = out.std()
    return out / (std + 1e-10) if std > 1e-10 else out


def measure(fault, geo, t, n, fs, rng, snr_db):
    """Add background b(t) and noise eta(t) at the given SNR, then standardize."""
    bg = np.zeros(n)
    for k in range(1, rng.randint(3,7)):
        bg += (rng.uniform(0.03,0.15)/k)*np.sin(2*np.pi*k*geo.fr*t+rng.uniform(0,2*np.pi))
    fault = fault - fault.mean()
    f_rms = fault.std() + 1e-10
    noise_coeff = 10**(-snr_db/20.0)
    out   = fault + bg*rng.uniform(0.15,0.50) + f_rms*noise_coeff*colored_noise(n,rng,fs)
    out  -= out.mean();  out /= out.std()+1e-10
    return out
