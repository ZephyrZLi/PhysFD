"""
Fine-tuning experiment runner for downstream fault classification.
Supports full fine-tune or encoder-frozen (linear probe) mode.
"""

from pathlib import Path
from typing import Tuple, Optional

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from tqdm import tqdm

from utils.metrics import compute_metrics


class ExpFinetune:

    def __init__(self, args, model: nn.Module, optimizer: Optimizer,
                 scheduler: Optional[LRScheduler], device: torch.device,
                 train_loader: DataLoader, test_loader: DataLoader,
                 save_dir: str = "checkpoints"):
        self.args    = args
        self.model   = model
        self.optim   = optimizer
        self.sched   = scheduler
        self.device  = device
        self.train_l = train_loader
        self.test_l  = test_loader
        self.save_dir= Path(save_dir);  self.save_dir.mkdir(parents=True, exist_ok=True)
        self.final_acc = 0.0
        self.final_f1  = 0.0
        self._use_amp = (device.type == 'cuda')
        self.scaler   = GradScaler('cuda', enabled=self._use_amp)

    def fit(self) -> dict:
        """Trains for the configured number of epochs and reports the final-epoch
        test metrics — no checkpoint or epoch is selected based on test performance."""
        history = dict(train_loss=[], test_acc=[], test_f1=[])
        for epoch in range(1, self.args.num_epochs + 1):
            tl = self._train_epoch(epoch)
            acc, f1, cm = self._eval(self.test_l)
            for k, v in zip(['train_loss','test_acc','test_f1'], [tl, acc, f1]):
                history[k].append(v)
            print(f"[Ep {epoch:4d}] train_loss={tl:.4f}  test_acc={acc:.4f}  test_F1={f1:.4f}")
        self.final_acc, self.final_f1 = history['test_acc'][-1], history['test_f1'][-1]
        torch.save(dict(epoch=self.args.num_epochs, model_state=self.model.state_dict(),
                        test_acc=self.final_acc), self.save_dir / "finetune_final.pt")
        return history

    def _train_epoch(self, epoch: int) -> float:
        self.model.train()
        total = 0.0
        for x, y in tqdm(self.train_l, desc=f"Ep{epoch}", leave=False):
            x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
            self.optim.zero_grad(set_to_none=True)
            with autocast('cuda', enabled=self._use_amp):
                logits = self.model(x)
                loss   = F.cross_entropy(logits, y)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optim)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.scaler.step(self.optim)
            self.scaler.update()
            if self.sched: self.sched.step()
            total += loss.item() * x.size(0)
        return total / len(self.train_l.dataset)

    @torch.no_grad()
    def _eval(self, loader: DataLoader) -> Tuple[float, float, object]:
        self.model.eval()
        all_preds, all_labels = [], []
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            preds = self.model(x).argmax(dim=-1)
            all_preds.append(preds.cpu())
            all_labels.append(y.cpu())
        if not all_preds:
            print("[eval] WARNING: test set is empty, skipping metrics")
            return 0.0, 0.0, None
        return compute_metrics(
            torch.cat(all_preds).numpy(),
            torch.cat(all_labels).numpy()
        )
