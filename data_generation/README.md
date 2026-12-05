# Data Generation

This stage synthesizes the physics-driven signal–formula corpus used for pre-training. No real-world data is used.

## Pipeline

For each signal, `prior.SignalGenerator.generate(fault_type, seed)`:

1. samples a physical state θ from the condition space Θ (`condition_space.py`);
2. synthesizes the fault response with the bearing or gear model (`bearing.py`, `gear.py`, `response.py`);
3. applies the Residual, Cyclic, and Drift perturbations (`perturbation.py`);
4. adds background vibration and colored noise at the sampled SNR (`measurement.py`);
5. returns the signal, its sampling rate, and the parameters used to write its formula (`formula.py`).

`generate_corpus.py` then cuts each 0.5 s signal into non-overlapping 1024-point windows (32 patches × 32 points), tokenizes the paired formula with the DistilBERT tokenizer, and writes everything to memmap files.

## Fault Types

| Label | Type | Model |
|---|---|---|
| 0 | `healthy` | background + noise |
| 1 | `outer_race` | Eq. (1), f_fault = BPFO, A_k = A |
| 2 | `inner_race` | Eq. (1), f_fault = BPFI, rotational modulation |
| 3 | `ball_fault` | Eq. (1), f_fault = BSF or 2·BSF, cage-rate modulation |
| 4 | `compound` | outer-race + inner-race components |
| 5 | `gear_wear` | Eq. (9), amplitude modulation |
| 6 | `gear_crack` | Eq. (9), phase modulation + intermittent impulses p(t) |
| 7 | `gear_missing` | Eq. (9), strong amplitude modulation + persistent impulses |
| 8 | `gear_broken` | Eq. (9), strong amplitude/phase modulation + dominant impulses |

## Usage

```bash
python data_generation/generate_corpus.py --n_per_class 40000 --out_dir pretrain_data
```

| Argument | Default | Description |
|---|---|---|
| `--n_per_class` | 40000 | signals per fault type |
| `--out_dir` | `pretrain_data/` at the repository root | output directory |
| `--seed_offset` | 0 | shifts all seeds; signal `i` of label `c` uses seed `seed_offset + c·10^7 + i` |

Outputs in `out_dir/`:

| File | Shape | Content |
|---|---|---|
| `time.npy` | float32 [N, 32, 32] | signal patches |
| `time_mask.npy` | bool [N, 32] | patch mask |
| `formula_ids.npy` | int32 [N, 131] | formula token ids |
| `formula_mask.npy` | bool [N, 131] | formula attention mask |
| `meta.npz` | — | number of samples, labels, seeds, fault types |

Generation is deterministic: the same seed always yields the same signal and formula.

## Quick Look

```python
import sys; sys.path.insert(0, "data_generation")
from prior import SignalGenerator, make_formula_text

signal, params, fs = SignalGenerator().generate("inner_race", seed=0)
print(fs, signal.shape)
print(make_formula_text(params))
```
