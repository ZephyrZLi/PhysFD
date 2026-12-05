# [AAAI 2027] PhysFD

<p align="center">
  <img src="assets/logo.png" alt="PhysFD Logo" width="260"/>
</p>

<p align="center">
  <em>Synthesizing Signals from Physics for Fault Diagnosis Foundation Models</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-2.3.0-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch"/>
</p>

This is the official repository for the AAAI 2027 paper "PhysFD: Synthesizing Signals from Physics for Fault Diagnosis Foundation Models". It presents a physics-driven synthetic pre-training framework for rotating-machinery fault diagnosis foundation models.

Real-world fault data suffers from extreme dataset imbalance, incomplete coverage of the physical condition space, and low scalability due to destructive acquisition. PhysFD instead synthesizes fault signals directly from bearing and gear fault mechanisms, pairs each signal with its generating physics formula, and pre-trains via cross-modal alignment between signals and formulas, using no real-world data.

<p align="center">
  <img src="assets/PhysFD.png" alt="PhysFD Overview" width="820"/>
</p>

The repository is organized as a staged pipeline:

1. Generate the physics-driven signal–formula corpus.
2. Pre-train PhysFD via signal–formula alignment.
3. Evaluate the pre-trained model by few-shot fine-tuning on real-world datasets.

## Project Structure

`data_generation/`
Synthesizes the pre-training corpus (paper Sec. 3.1–3.4, Appendices A–C). The physics-driven prior in `data_generation/prior/` is split by component:

| Module | Paper |
|---|---|
| `condition_space.py` | Physical condition space Θ = Θ_kin × Θ_struct × Θ_dam × Θ_meas (Eq. (11), Appendix B) |
| `bearing.py` | Bearing signal model (Eqs. (1)–(8)) |
| `gear.py` | Gear signal model (Eqs. (9)–(10)) |
| `response.py` | Structural impulse response h(t) and impulse superposition (Appendix A) |
| `perturbation.py` | Residual, Cyclic, and Drift perturbations (Sec. 3.4, Appendix C) |
| `measurement.py` | Colored noise, background vibration, and SNR (Appendix A) |
| `healthy.py` | Healthy condition |
| `formula.py` | Formula string paired with each signal |
| `generator.py` | `SignalGenerator`: one call = one sampled physical state, one signal |

`model_pretrain/`
Contains the signal and formula encoders, signal–formula alignment pre-training (Sec. 3.5, Appendix D), and few-shot fine-tuning on downstream datasets (Sec. 4, Appendix E).

## Recommended Reading Order

1. This README for the overall pipeline.
2. [data_generation/README.md](data_generation/README.md) to generate the synthetic corpus.
3. [model_pretrain/README.md](model_pretrain/README.md) to pre-train and fine-tune.

## Setup

```bash
pip install -r requirements.txt
```

Tested with Python 3.12 and CUDA 12.1. If your CUDA version differs, install the matching PyTorch wheel first (see [pytorch.org](https://pytorch.org/get-started/locally/)) before installing the rest of `requirements.txt`.

## End-to-End Pipeline

### Stage 1: Data Generation

```bash
python data_generation/generate_corpus.py --n_per_class 40000 --out_dir pretrain_data
```

Outputs memmap files under `pretrain_data/` (signal patches, tokenized formulas, and metadata).

### Stage 2: Pre-training

```bash
cd model_pretrain
python pretrain.py --data_dir ../pretrain_data --config configs/pretrain.yaml
```

Outputs checkpoints under `model_pretrain/checkpoints/pretrain/`.

### Stage 3: Few-shot Evaluation

```bash
cd model_pretrain
python finetune.py --pretrain_ckpt checkpoints/pretrain/pretrain_best.pt \
                   --config configs/finetune_cwru.yaml --n_shot 5
```

Real-world datasets are expected under `processed/<dataset_name>/` at the repository root; see [model_pretrain/README.md](model_pretrain/README.md#data-preparation).

## Results

Across few-shot evaluations on 20 real-world datasets, PhysFD outperforms the strongest baseline by an average of 17.2% in accuracy and 19.0% in F1 score.

<p align="center">
  <img src="assets/main_results.png" alt="PhysFD main results across 20 real-world datasets" width="900"/>
</p>

## Acknowledgement

We appreciate the following works.

- Wang et al., "Mitigating Data Scarcity in Time Series Analysis: A Foundation Model with
  Series-Symbol Data Generation" (SymTime, [arXiv:2502.15466](https://arxiv.org/abs/2502.15466))
- Xie et al., "CauKer: Classification Time Series Foundation Models Can Be Pretrained on
  Synthetic Data" ([arXiv:2508.02879](https://arxiv.org/abs/2508.02879))

[Gemini](https://gemini.google.com/) and [Claude Code](https://claude.com/product/claude-code) were used to design and generate the PhysFD logo.

## Citation

If you find this work useful, please consider citing:
```
@inproceedings{li2027physfd,
  title={PhysFD: Synthesizing Signals from Physics for Fault Diagnosis Foundation Models},
  author={Li, Zeji and Hu, Minxuan and He, Linfeng and Fang, Lucas Qingyang and You, Shen and Li, Zhongshen and Cai, Luyang and Zhu, Pengxu and Xu, Liang and Zhang, Wenxin and Ji, Junkai and Wong, Ka-Chun},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

## License

This project is released under the [MIT License](LICENSE).
