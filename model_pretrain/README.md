# Model Pre-training and Evaluation

This stage pre-trains PhysFD on the synthetic corpus and evaluates it by few-shot fine-tuning on real-world datasets. Run all commands from this directory.

## Structure

```
model_pretrain/
├── pretrain.py                 # pre-training entry point
├── finetune.py                 # few-shot fine-tuning entry point
├── configs/
│   ├── pretrain.yaml           # architecture + pre-training hyperparameters (Appendix D)
│   └── finetune_cwru.yaml      # example downstream config
├── data_provider/
│   ├── pretrain_dataset.py     # loads the packed synthetic corpus
│   └── finetune_dataset.py     # loads real downstream datasets, few-shot splits
├── layers/
│   ├── ts_encoder.py           # signal encoder (patch Transformer)
│   ├── formula_encoder.py      # formula encoder (DistilBERT)
│   ├── function.py
│   └── pe.py
├── models/
│   ├── pretrain_model.py       # PhysFDPretrain: masked time-series modeling + momentum contrastive alignment
│   └── finetune_model.py       # PhysFDClassifier: downstream fault classifier
├── exp/
│   ├── exp_pretrain.py         # pre-training loop
│   └── exp_finetune.py         # fine-tuning loop
└── utils/
    ├── metrics.py
    └── optimizer.py
```

## Pre-training

```bash
python pretrain.py --data_dir ../pretrain_data --config configs/pretrain.yaml
```

The objective is L = L_ALIGN + λ·L_MTM (paper Eq. (14)), with λ = `mtm_weight` = 0.5, temperature τ = 0.07, and momentum m = 0.995. Use `--mtm_only` for the MTM-only variant (no formula encoder, no contrastive loss). `--d_model`, `--time_layers`, `--d_ff`, `--n_heads`, and `--embed_dim` override the architecture for scaling experiments.

Checkpoints are written to `checkpoints/pretrain/` (`pretrain_best.pt` and periodic `pretrain_epXXXX.pt`).

## Data Preparation

`finetune.py` expects processed `.npy` files under `processed/<dataset_name>/` at the repository root (one file per class); class names are inferred from the filenames.

```
processed/
└── CWRU/
    ├── healthy.npy
    ├── outer_race.npy
    ├── inner_race.npy
    ├── ball_fault.npy
    └── ...
data_generation/
model_pretrain/
```

As a concrete example, **CWRU** is available from the [Case Western Reserve University Bearing Data Center](https://engineering.case.edu/bearingdatacenter/welcome) ([data download page](https://engineering.case.edu/bearingdatacenter/download-data-file)). After preprocessing, place the resulting `.npy` files under `processed/CWRU/`; `configs/finetune_cwru.yaml` already points to this location.

The 20 real-world evaluation datasets, with their sampling rates, fault types, and operating conditions, are described in the paper's Appendix E.

## Few-shot Fine-tuning

```bash
python finetune.py --pretrain_ckpt checkpoints/pretrain/pretrain_best.pt \
                   --config configs/finetune_cwru.yaml --n_shot 5
```

`--n_shot K` draws K samples per class for training and uses all remaining samples for testing (the paper reports K ∈ {1, 3, 5}). `--all_datasets` runs every dataset under `processed/`. Use the same architecture overrides as in pre-training when loading a scaled checkpoint.
