"""
Pretraining experiment runner.
Total loss = mtm_weight * loss_mtm + loss_t2s + loss_s2t.
"""

from pathlib import Path
from typing import Tuple

import torch
from torch import nn
from torch.amp import autocast
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from tqdm import tqdm


class ExpPretrain:

    def __init__(self, args, model: nn.Module, optimizer: Optimizer,
                 scheduler: LRScheduler, device: torch.device,
                 train_loader: DataLoader, save_dir: str = "checkpoints"):
        self.args    = args
        self.model   = model
        self.optim   = optimizer
        self.sched   = scheduler
        self.device  = device
        self.loader  = train_loader
        self.save_dir= Path(save_dir);  self.save_dir.mkdir(parents=True, exist_ok=True)
        self.best_loss = float('inf')
        # bf16 has the same dynamic range as fp32, so no GradScaler is needed (only fp16 needs loss scaling)
        self._use_amp  = (device.type == 'cuda')

    def fit(self) -> dict:
        history = dict(loss=[], mtm=[], t2s=[], s2t=[])
        for epoch in range(1, self.args.num_epochs + 1):
            L, Lm, Lt, Ls = self._train_epoch(epoch)
            for k, v in zip(['loss','mtm','t2s','s2t'], [L,Lm,Lt,Ls]):
                history[k].append(v)
            # check best every epoch — not just at save points
            if L < self.best_loss:
                self.best_loss = L
                torch.save(self._make_state(epoch, L),
                           self.save_dir / "pretrain_best.pt")
            # write numbered checkpoint only at save intervals
            if epoch % self.args.save_epochs == 0:
                torch.save(self._make_state(epoch, L),
                           self.save_dir / f"pretrain_ep{epoch:04d}.pt")
                print(f"  → checkpoint ep{epoch:04d}  (best={self.best_loss:.4f})")
        return history

    def _make_state(self, epoch: int, loss: float) -> dict:
        # after torch.compile wrapping, state_dict keys carry an "_orig_mod." prefix — unwrap before saving
        raw = getattr(self.model, '_orig_mod', self.model)
        return dict(epoch=epoch, loss=loss,
                    model_state=raw.state_dict(),
                    optim_state=self.optim.state_dict())

    def _train_epoch(self, epoch: int) -> Tuple[float, float, float, float]:
        self.model.train()
        run_sum = None   # accumulate [loss, mtm, t2s, s2t] on-device to avoid a per-step .item() sync
        n_seen  = 0
        it = tqdm(self.loader, desc=f"Ep{epoch}", leave=False)
        for step, (time_x, time_mask, formula_ids, formula_mask) in enumerate(it):
            time_x      = time_x.to(self.device, non_blocking=True)
            time_mask   = time_mask.to(self.device, non_blocking=True)
            formula_ids = formula_ids.to(self.device, non_blocking=True)
            formula_mask= formula_mask.to(self.device, non_blocking=True)

            # Trim padding to the batch's actual max formula length (masked-out tokens don't
            # affect attention, so this is a numerically exact speedup). Round up to a multiple of 8.
            L_formula = int(formula_mask.sum(dim=1).max())
            L_formula = min((L_formula + 7) // 8 * 8, formula_ids.size(1))
            formula_ids, formula_mask = formula_ids[:, :L_formula], formula_mask[:, :L_formula]

            self.optim.zero_grad(set_to_none=True)
            with autocast(device_type='cuda', dtype=torch.bfloat16, enabled=self._use_amp):
                lm, lt, ls = self.model(time_x, time_mask, formula_ids, formula_mask)
                loss = getattr(self.args, 'mtm_weight', 1.0) * lm + lt + ls
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optim.step()
            if self.sched is not None:
                self.sched.step()

            B = time_x.size(0)
            with torch.no_grad():
                batch_stats = torch.stack([loss.detach(), lm.detach(),
                                           lt.detach(), ls.detach()]) * B
            run_sum = batch_stats if run_sum is None else run_sum + batch_stats
            n_seen += B
            if step % 50 == 0:
                it.set_postfix(loss=f"{(run_sum[0] / n_seen).item():.4f}")

        L, Lm, Lt, Ls = (run_sum / n_seen).tolist()
        print(f"[Ep {epoch:4d}] loss={L:.4f}  mtm={Lm:.4f}  t2s={Lt:.4f}  s2t={Ls:.4f}")
        return L, Lm, Lt, Ls
