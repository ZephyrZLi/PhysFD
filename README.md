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

This is the official repository for the AAAI 2027 paper "PhysFD: Synthesizing Signals from Physics for Fault Diagnosis Foundation Models." We present a physics-driven synthetic pre-training framework for rotating-machinery fault diagnosis foundation models.

Real-world fault data suffers from extreme dataset imbalance, incomplete coverage of the physical condition space, and low scalability due to destructive acquisition. Instead, PhysFD synthesizes fault signals directly from bearing and gear fault mechanisms, pairs each signal with its generating physics formula, and pre-trains via cross-modal alignment between signals and formulas, without using any real-world data.

<p align="center">
  <img src="assets/PhysFD.png" alt="PhysFD Overview" width="820"/>
</p>

The repository is organized as a staged pipeline:

1. Generate the physics-driven signal–formula corpus.
2. Pre-train PhysFD via signal–formula alignment.
3. Evaluate the pre-trained model by few-shot fine-tuning on real-world datasets.

## Project Structure

`data_generation/`
Generates the pre-training signal–formula corpus. It contains two parts:

- `data_generation/prior/`: the physics-driven prior, covering bearing and gear fault models, the physical condition space, stochastic perturbations, and the measurement process.
- `data_generation/generate_corpus.py`: samples signals with their paired formulas and writes the pre-training corpus.

`model_pretrain/`
Contains model configs, pre-training code, and few-shot evaluation code. It contains:

- `model_pretrain/layers/`, `model_pretrain/models/`: the signal encoder, formula encoder, and pre-training / fine-tuning models.
- `model_pretrain/pretrain.py`: signal–formula alignment pre-training.
- `model_pretrain/finetune.py`: few-shot fine-tuning on real-world datasets.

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
