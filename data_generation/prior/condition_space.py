"""
Physical condition space Theta = Theta_kin x Theta_struct x Theta_dam x Theta_meas
(paper Sec. 3.3, Eq. (11); parameter ranges in Appendix B, Table "Parameter ranges").

Every generated signal draws one physical state theta ~ p(Theta). The samplers below
are grouped by axis; fault-type generators call them in a fixed order so that a given
seed always yields the same signal.
"""

from dataclasses import dataclass
from typing import Tuple

import numpy as np

# ─── Signal length ────────────────────────────────────────────────────────────

DURATION = 0.5          # seconds per generated signal

# ─── Theta_kin: kinematics ────────────────────────────────────────────────────

FR_RANGE       = (5.0, 500.0)    # shaft rotation frequency f_r [Hz]
N_BALLS_RANGE  = (7, 13)         # rolling element count n (randint, upper bound exclusive)
BALL_D_RANGE   = (6.0, 13.0)     # ball diameter d [mm]
PITCH_D_RANGE  = (35.0, 58.0)    # pitch diameter D [mm]
CONTACT_ANGLE_MAX_DEG = 25       # contact angle alpha in [0, 25] deg
TEETH_RANGE    = (20, 96)        # gear tooth count Z

# ─── Theta_struct: structural characteristics ─────────────────────────────────

FN_MIN, FN_MAX       = 2000.0, 10000.0   # primary resonance f_n [Hz]
FN_FS_RATIO          = 0.40              # f_n <= 0.40 f_s (Nyquist feasibility)
FN_FAULT_RATIO       = 88.0              # f_n <= 88 f_fault
ZETA_RANGE           = (0.010, 0.10)     # primary damping zeta
SECOND_FREQ_RATIO    = (1.2, 2.8)        # r_f
SECOND_DAMP_RATIO    = (0.7, 1.6)        # r_zeta
SECOND_REL_AMP       = (0.40, 0.97)      # rho

# ─── Theta_meas: measurement configuration ────────────────────────────────────

FS_RANGE          = (8000.0, 100000.0)   # sampling rate f_s [Hz]
FS_MAX            = FS_RANGE[1]
FS_SLOW_MACHINE   = 25600.0              # slow machines (f_r < 25 Hz) are paired with lower f_s
SLOW_FR           = 25.0
SNR_RANGE         = (-10, 10)            # [dB]
GEAR_FS_RATIO     = 0.40                 # 1x GMF <= 0.40 f_s


# ─── Bearing kinematics (Eqs. (3)-(5)) ────────────────────────────────────────

@dataclass
class BearingGeometry:
    n: int; d: float; D: float; phi: float; fr: float

    @property
    def bpfo(self):   # Eq. (3)
        return (self.n/2)*self.fr*(1-(self.d/self.D)*np.cos(self.phi))

    @property
    def bpfi(self):   # Eq. (4)
        return (self.n/2)*self.fr*(1+(self.d/self.D)*np.cos(self.phi))

    @property
    def bsf(self):    # Eq. (5)
        r = (self.d/self.D)*np.cos(self.phi)
        return (self.D/(2*self.d))*self.fr*(1-r**2)

    @property
    def ftf(self):    # cage frequency; ball-fault modulation phase (Eq. (8))
        return (self.fr/2)*(1-(self.d/self.D)*np.cos(self.phi))


# ─── Theta_kin / Theta_meas samplers ──────────────────────────────────────────

def sample_fr(rng: np.random.RandomState) -> float:
    return rng.uniform(*FR_RANGE)


def sample_fs_fr(rng: np.random.RandomState) -> Tuple[int, float]:
    """Draw f_r (Theta_kin) and f_s (Theta_meas); slow machines get a lower f_s ceiling
    so that each window still contains enough fault cycles."""
    fr    = sample_fr(rng)
    fs_hi = FS_SLOW_MACHINE if fr < SLOW_FR else FS_MAX
    return int(rng.uniform(FS_RANGE[0], fs_hi)), fr


def sample_bearing_geometry(rng: np.random.RandomState, fr: float) -> BearingGeometry:
    n   = int(rng.randint(*N_BALLS_RANGE))
    d   = rng.uniform(*BALL_D_RANGE)
    D   = rng.uniform(*PITCH_D_RANGE)
    phi = rng.uniform(0.0, np.radians(CONTACT_ANGLE_MAX_DEG))
    return BearingGeometry(n=n, d=min(d, D*0.34), D=D, phi=phi, fr=fr)


def sample_gear_kinematics(rng: np.random.RandomState) -> Tuple[int, float, int]:
    """Draw f_s, f_r and tooth count Z with 1x GMF <= 0.40 f_s; if no admissible Z >= 20
    exists, f_r is redrawn below 0.40 f_s / 20."""
    fs, fr = sample_fs_fr(rng)
    z_max  = min(TEETH_RANGE[1], int(fs * GEAR_FS_RATIO / max(fr, 1e-6)))
    if z_max < TEETH_RANGE[0]:
        fr    = rng.uniform(FR_RANGE[0], fs * GEAR_FS_RATIO / TEETH_RANGE[0])
        z_max = min(TEETH_RANGE[1], int(fs * GEAR_FS_RATIO / max(fr, 1e-6)))
    return fs, fr, int(rng.randint(TEETH_RANGE[0], max(TEETH_RANGE[0] + 1, z_max + 1)))


def sample_snr(rng: np.random.RandomState) -> float:
    return rng.uniform(*SNR_RANGE)


# ─── Theta_struct samplers ────────────────────────────────────────────────────

def max_zeta(fn: float, fault_freq: float, duty: float = 0.65) -> float:
    """Damping cap so that each impulse decays within one fault period."""
    return 5.0 * fault_freq / (2 * np.pi * fn * duty)


def sample_primary_resonance(rng: np.random.RandomState, fs: int, f_fault: float) -> Tuple[float, float]:
    """Primary resonance (f_n, zeta) with f_n <= min(10 kHz, 0.40 f_s, 88 f_fault);
    f_n is fixed at 2 kHz when this bound falls below 2 kHz."""
    fn_max = min(fs*FN_FS_RATIO, FN_MAX, FN_FAULT_RATIO*f_fault)
    fn     = rng.uniform(FN_MIN, max(FN_MIN, fn_max))
    zeta   = rng.uniform(ZETA_RANGE[0], max(ZETA_RANGE[0], min(ZETA_RANGE[1], max_zeta(fn, f_fault))))
    return fn, zeta


def sample_secondary_resonance(rng: np.random.RandomState) -> Tuple[float, float, float]:
    """Secondary mode as ratios of the primary mode: (r_f, r_zeta, rho)."""
    fn2_ratio = rng.uniform(*SECOND_FREQ_RATIO)
    z2_ratio  = rng.uniform(*SECOND_DAMP_RATIO)
    rho       = rng.uniform(*SECOND_REL_AMP)
    return fn2_ratio, z2_ratio, rho


# ─── Theta_dam samplers (bearing) ─────────────────────────────────────────────

def sample_inner_race_damage(rng: np.random.RandomState) -> Tuple[float, float, float]:
    """Inner-race modulation depth beta and relative harmonic weights a_2, a_3;
    beta is capped so that the modulated amplitude stays positive."""
    a2   = rng.uniform(0.15, 0.35)
    a3   = rng.uniform(0.05, 0.15)
    beta = min(rng.uniform(0.65, 0.95), 0.95/(1.0+a2+a3))
    return beta, a2, a3


def sample_ball_damage(rng: np.random.RandomState) -> Tuple[float, float]:
    a2   = rng.uniform(0.15, 0.35)
    beta = min(rng.uniform(0.55, 0.92), 0.95/(1.0+a2))
    return beta, a2
