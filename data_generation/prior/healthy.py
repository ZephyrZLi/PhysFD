"""
Healthy condition: the fault terms vanish and x(t) reduces to background + noise
(bearing: x(t) = b(t) + eta(t); gear: unmodulated meshing harmonics, A_k = 1, phi_k = 0, p = 0).
"""

from typing import Dict, Tuple

import numpy as np

from .condition_space import DURATION, sample_fs_fr
from .gear import clean_mesh
from .measurement import colored_noise


def make_healthy(seed: int) -> Tuple[np.ndarray, Dict, int]:
    rng = np.random.RandomState(seed)
    fs, fr = sample_fs_fr(rng)
    n   = int(fs*DURATION); t = np.arange(n)/fs

    # shaft-synchronous harmonics
    harm_amp = rng.uniform(0.02, 0.40)
    sig = np.zeros(n)
    n_harm = rng.randint(2, 11)
    for k in range(1, n_harm):
        sig += (harm_amp/k)*np.sin(2*np.pi*k*fr*t+rng.uniform(0,2*np.pi))

    # broadband excitation of 0-3 structural modes
    freqs   = np.fft.rfftfreq(n,1/fs); freqs[0]=1e-6
    n_modes = rng.choice([0,1,2,3], p=[0.15,0.45,0.30,0.10])
    fn_modes = []
    for _ in range(n_modes):
        fn_s  = rng.uniform(200, min(fs*0.40, 12000))
        z_s   = rng.uniform(0.03, 0.55)
        amp_s = rng.uniform(0.05, 0.60)
        W     = np.fft.rfft(rng.normal(0,1,n))
        f_r   = freqs/fn_s
        H_mag = 1.0/np.sqrt((1-f_r**2)**2+(2*z_s*f_r)**2+1e-12)
        res   = np.fft.irfft(W*H_mag, n)
        sig  += amp_s*res/(res.std()+1e-10)
        fn_modes.append(round(fn_s, 1))

    # 40% of healthy signals come from a gearbox-type machine: clean mesh carrier
    if rng.rand() < 0.40:
        cm = clean_mesh(t, fr, fs, rng)
        if cm is not None:
            sig += rng.uniform(0.3, 1.5) * cm[0] / (cm[0].std() + 1e-10)

    sig += rng.uniform(0.1, 3.0)*colored_noise(n, rng, fs)
    sig -= sig.mean(); sig /= sig.std()+1e-10

    params = dict(fault_type='healthy', fr=fr, fs=fs,
                  harm_amp=harm_amp, n_harmonics=n_harm-1,
                  n_modes=n_modes, fn_modes=fn_modes)
    return sig, params, fs
