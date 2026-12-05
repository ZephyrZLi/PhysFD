"""
PhysFD pretraining entry point.

Usage:
    cd model_pretrain
    python pretrain.py --data_dir ../pretrain_data --config configs/pretrain.yaml
"""

import argparse
import sys
import random
import torch
import numpy as np
import yaml
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_provider.pretrain_dataset import PhysFDPretrainDataset
from models.pretrain_model import PhysFDPretrain
from exp.exp_pretrain import ExpPretrain
from utils.optimizer import build_optimizer, build_scheduler


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir',     type=str, default='../pretrain_data')
    ap.add_argument('--config',       type=str, default='configs/pretrain.yaml')
    ap.add_argument('--save_dir',     type=str, default='checkpoints/pretrain')
    ap.add_argument('--num_epochs',   type=int, default=None)
    ap.add_argument('--batch_size',   type=int, default=None)
    ap.add_argument('--learning_rate',type=float, default=None)
    ap.add_argument('--num_workers',  type=int, default=4)
    ap.add_argument('--seed',         type=int, default=42)
    ap.add_argument('--resume',       type=str, default=None,
                    help='path to checkpoint to resume from')
    ap.add_argument('--mtm_only',     action='store_true',
                    help='disable contrastive learning, MTM reconstruction only')
    ap.add_argument('--compile',      action='store_true',
                    help='torch.compile the model (Linux + Triton only)')
    # ── model-scaling overrides (override yaml architecture hyperparams for scaling experiments) ──
    ap.add_argument('--d_model',     type=int, default=None,
                    help='override d_model; auto-links d_ff=4x, embed_dim=d_model, n_heads=d_model//32')
    ap.add_argument('--time_layers', type=int, default=None, help='override number of time encoder layers')
    ap.add_argument('--d_ff',        type=int, default=None, help='override FFN dimension (takes precedence over the d_model-linked value)')
    ap.add_argument('--n_heads',     type=int, default=None, help='override number of attention heads')
    ap.add_argument('--embed_dim',   type=int, default=None, help='override contrastive projection dimension')
    return ap.parse_args()


def main():
    args = parse_args()

    # ── seed ──────────────────────────────────────────────────────────────────
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    # ── CUDA perf flags ────────────────────────────────────────────────────────
    torch.backends.cuda.matmul.allow_tf32 = True   # Tensor Core TF32 for matmul
    torch.backends.cudnn.allow_tf32       = True

    # ── load config ───────────────────────────────────────────────────────────
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    # CLI overrides
    if args.num_epochs:    cfg['num_epochs']    = args.num_epochs
    if args.batch_size:    cfg['batch_size']    = args.batch_size
    if args.learning_rate: cfg['learning_rate'] = args.learning_rate
    cfg['num_workers'] = args.num_workers
    if args.mtm_only:      cfg['use_contrastive'] = False
    # model-scaling: --d_model links d_ff/embed_dim/n_heads, then explicit flags override
    if args.d_model is not None:
        cfg['d_model']   = args.d_model
        cfg['d_ff']      = 4 * args.d_model
        cfg['embed_dim'] = args.d_model
        cfg['n_heads']   = max(1, args.d_model // 32)   # head_dim=32, divides evenly at every scale
    if args.time_layers is not None: cfg['time_layers'] = args.time_layers
    if args.d_ff is not None:        cfg['d_ff']        = args.d_ff
    if args.n_heads is not None:     cfg['n_heads']     = args.n_heads
    if args.embed_dim is not None:   cfg['embed_dim']   = args.embed_dim

    # ── device ────────────────────────────────────────────────────────────────
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[pretrain] device: {device}")

    # ── data ──────────────────────────────────────────────────────────────────
    dataset = PhysFDPretrainDataset(args.data_dir)
    loader  = dataset.get_dataloader(
        batch_size=cfg['batch_size'],
        shuffle=cfg.get('shuffle', True),
        num_workers=cfg['num_workers'],
    )
    print(f"[pretrain] {len(dataset):,} samples, {len(loader)} batches/epoch")

    # ── model ─────────────────────────────────────────────────────────────────
    model = PhysFDPretrain(cfg, time_mask_ratio=cfg.get('time_mask_ratio', 0.40))
    model = model.to(device)
    n_total   = sum(p.numel() for p in model.parameters())
    n_train   = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_encoder = sum(p.numel() for p in model.time_encoder.parameters())  # signal encoder (model-scaling axis)
    print(f"[pretrain] params: total {n_total/1e6:.2f}M | trainable {n_train/1e6:.2f}M "
          f"| signal-encoder {n_encoder/1e6:.2f}M")

    if args.compile:
        # formula sequence length varies per batch (trimmed to multiple-of-8 buckets);
        # dynamic=True avoids repeated recompilation
        model = torch.compile(model, dynamic=True)
        print("[pretrain] torch.compile enabled (dynamic shapes)")

    # ── optimizer & scheduler ─────────────────────────────────────────────────
    optim   = build_optimizer(model, argparse.Namespace(**cfg))
    sched   = build_scheduler(optim, argparse.Namespace(**cfg), len(loader))

    # ── resume ────────────────────────────────────────────────────────────────
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model_state'])
        optim.load_state_dict(ckpt['optim_state'])
        print(f"[pretrain] resumed weights/optimizer from epoch {ckpt['epoch']}")

    # ── train ─────────────────────────────────────────────────────────────────
    trainer = ExpPretrain(
        argparse.Namespace(**cfg), model, optim, sched,
        device, loader, save_dir=args.save_dir
    )
    trainer.fit()
    print(f"\n[pretrain] Done. Best loss: {trainer.best_loss:.4f}")
    print(f"           Checkpoints → {args.save_dir}/pretrain_best.pt")


if __name__ == '__main__':
    main()
