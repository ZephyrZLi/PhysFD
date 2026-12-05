"""
PhysFD fine-tuning entry point.

Usage:
    cd model_pretrain
    python finetune.py --pretrain_ckpt checkpoints/pretrain/pretrain_best.pt \
                       --config configs/finetune_cwru.yaml
"""

import argparse
import random
import sys
import yaml
import torch
import numpy as np
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent          # processed/ lives here
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_provider.finetune_dataset import PhysFDFinetuneDataset
from models.finetune_model import PhysFDClassifier
from exp.exp_finetune import ExpFinetune
from utils.optimizer import build_optimizer, build_scheduler


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config',         type=str, default='configs/finetune_cwru.yaml')
    ap.add_argument('--pretrain_config',type=str, default='configs/pretrain.yaml')
    ap.add_argument('--pretrain_ckpt',  type=str, default='checkpoints/pretrain/pretrain_best.pt')
    ap.add_argument('--save_dir',       type=str, default='checkpoints/finetune')
    ap.add_argument('--exp_tag',        type=str, default=None,
                    help='suffix appended to model tag in results, e.g. "40k" → physfd_40k')
    ap.add_argument('--data_dir',        type=str,   default=None,
                    help='override dataset_dirs in yaml, e.g. ../processed/Centrifugal')
    ap.add_argument('--n_shot',         type=int,   default=None,
                    help='N-shot per class; None = use train_ratio or train_pct')
    ap.add_argument('--train_pct',      type=float, default=None,
                    help='Percentage of data for training, e.g. 5 or 0.05 both mean 5%%')
    ap.add_argument('--num_epochs',     type=int, default=None)
    ap.add_argument('--batch_size',     type=int, default=None)
    ap.add_argument('--num_workers',    type=int, default=2)
    ap.add_argument('--seed',           type=int, default=42)
    ap.add_argument('--all_datasets',   action='store_true',
                    help='Run all datasets under processed/ sequentially')
    # ── architecture overrides (must match the loaded checkpoint; used for model-scaling runs) ──
    ap.add_argument('--d_model',     type=int, default=None,
                    help='override encoder d_model; auto-links d_ff=4x, embed_dim=d_model, n_heads=d_model//32')
    ap.add_argument('--time_layers', type=int, default=None, help='override number of time encoder layers')
    ap.add_argument('--d_ff',        type=int, default=None, help='override FFN dimension (takes precedence)')
    ap.add_argument('--n_heads',     type=int, default=None, help='override number of attention heads')
    ap.add_argument('--embed_dim',   type=int, default=None, help='override contrastive projection dimension')
    return ap.parse_args()


def _run_experiment(args):
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ── configs ───────────────────────────────────────────────────────────────
    with open(args.pretrain_config) as f:
        pretrain_cfg = yaml.safe_load(f)
    with open(args.config) as f:
        ft_cfg = yaml.safe_load(f)

    # architecture overrides must match the loaded checkpoint's architecture,
    # otherwise load_state_dict will hit a shape mismatch
    if args.d_model is not None:
        pretrain_cfg['d_model']   = args.d_model
        pretrain_cfg['d_ff']      = 4 * args.d_model
        pretrain_cfg['embed_dim'] = args.d_model
        pretrain_cfg['n_heads']   = max(1, args.d_model // 32)
    if args.time_layers is not None: pretrain_cfg['time_layers'] = args.time_layers
    if args.d_ff is not None:        pretrain_cfg['d_ff']        = args.d_ff
    if args.n_heads is not None:     pretrain_cfg['n_heads']     = args.n_heads
    if args.embed_dim is not None:   pretrain_cfg['embed_dim']   = args.embed_dim

    if args.num_epochs: ft_cfg['num_epochs'] = args.num_epochs
    if args.batch_size: ft_cfg['batch_size'] = args.batch_size
    ft_cfg['num_workers'] = args.num_workers

    # ── data ──────────────────────────────────────────────────────────────────
    dataset_dirs = [args.data_dir] if args.data_dir else ft_cfg['dataset_dirs']
    dataset = PhysFDFinetuneDataset(
        dataset_dirs=dataset_dirs,
        max_segs_per_file=ft_cfg.get('max_segs_per_file', 500),
    )
    if args.n_shot:
        train_set, test_set = dataset.split_few_shot(args.n_shot, seed=args.seed)
    elif args.train_pct is not None:
        ratio = args.train_pct / 100.0 if args.train_pct >= 1 else args.train_pct
        print(f"[finetune] train_pct={ratio*100:.1f}%")
        train_set, test_set = dataset.split(train_ratio=ratio, seed=args.seed)
    else:
        train_set, test_set = dataset.split(
            train_ratio=ft_cfg.get('train_ratio', 0.8), seed=args.seed)

    # auto batch_size: avoid batch larger than training set (critical for few-shot)
    n_train = len(train_set)
    if n_train <= 20:   ft_cfg['batch_size'] = 4
    elif n_train <= 50: ft_cfg['batch_size'] = 8
    elif n_train <= 100:ft_cfg['batch_size'] = 16
    print(f"[finetune] train={n_train}  batch_size={ft_cfg['batch_size']}")

    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=ft_cfg['batch_size'], shuffle=True,
        num_workers=ft_cfg['num_workers'], pin_memory=True, drop_last=False)
    test_loader  = torch.utils.data.DataLoader(
        test_set,  batch_size=ft_cfg['batch_size'], shuffle=False,
        num_workers=ft_cfg['num_workers'], pin_memory=True)

    # ── model ─────────────────────────────────────────────────────────────────
    freeze = ft_cfg.get('freeze_encoder', True)
    n_classes = dataset.n_classes
    model = PhysFDClassifier.from_pretrained(
        args.pretrain_ckpt, pretrain_cfg,
        n_classes=n_classes, freeze_encoder=freeze)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[finetune] trainable: {n_params/1e6:.3f}M  device: {device}")

    # ── optimizer ─────────────────────────────────────────────────────────────
    optim = build_optimizer(model, argparse.Namespace(**{**pretrain_cfg, **ft_cfg}))
    sched = build_scheduler(optim, argparse.Namespace(**{**pretrain_cfg, **ft_cfg}),
                            len(train_loader))

    # ── train ─────────────────────────────────────────────────────────────────
    trainer = ExpFinetune(
        argparse.Namespace(**ft_cfg), model, optim, sched,
        device, train_loader, test_loader, save_dir=args.save_dir)
    trainer.fit()
    print(f"\n[finetune] Final-epoch test accuracy: {trainer.final_acc:.4f}  F1: {trainer.final_f1:.4f}")
    print(f"           Checkpoint → {args.save_dir}/finetune_final.pt")


def main():
    args = parse_args()
    if args.all_datasets:
        processed_root = _REPO_ROOT / 'processed'
        datasets = sorted(
            p for p in processed_root.iterdir()
            if p.is_dir()
        )
        print(f"\n[run_all] datasets={[d.name for d in datasets]}\n")
        for ds_path in datasets:
            args.data_dir = str(ds_path)
            _run_experiment(args)
    else:
        _run_experiment(args)


if __name__ == '__main__':
    main()
