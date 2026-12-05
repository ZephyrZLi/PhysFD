"""
PhysFDPretrain — cross-modal alignment architecture for physics-driven fault diagnosis pre-training.

Training objectives:
  loss_mtm  : masked time-series patch reconstruction
  loss_t2s  : contrastive time→formula (InfoNCE with momentum queue)
  loss_s2t  : contrastive formula→time
"""

import torch
import torch.nn.functional as F
from torch import nn
from typing import Tuple

from layers.ts_encoder import TSTEncoder
from layers.formula_encoder import FormulaEncoder


class PhysFDPretrain(nn.Module):

    def __init__(self, config: dict, time_mask_ratio: float = 0.40):
        super().__init__()

        # ── hyperparams ────────────────────────────────────────────────
        self.patch_len      = config['patch_len']
        self.d_model        = config['d_model']
        self.embed_dim      = config['embed_dim']
        self.momentum       = config['momentum']
        self.queue_size     = config['queue_size']
        self.alpha           = config['alpha']              # soft-label weight for momentum distillation
        self.time_mask_ratio = time_mask_ratio
        self.use_contrastive = config.get('use_contrastive', True)

        self.temp = nn.Parameter(torch.ones([]) * config.get('temp', 0.07))

        # ── time encoder (online + momentum) ──────────────────────────
        enc_kw = dict(
            patch_len    = self.patch_len,
            n_layers     = config['time_layers'],
            d_model      = self.d_model,
            n_heads      = config['n_heads'],
            d_ff         = config['d_ff'],
            norm         = config.get('norm', 'BatchNorm'),
            attn_dropout = config.get('attn_dropout', 0.0),
            dropout      = config.get('dropout', 0.0),
            act          = config.get('act', 'gelu'),
            pre_norm     = config.get('pre_norm', False),
        )
        self.time_encoder   = TSTEncoder(**enc_kw)
        self.time_encoder_m = TSTEncoder(**enc_kw)
        self.time_proj      = nn.Linear(self.d_model, self.embed_dim)
        self.time_proj_m    = nn.Linear(self.d_model, self.embed_dim)

        # MTM reconstruction head: 2-layer MLP for non-linear patch decoding
        self.reconstruct    = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.patch_len,
                      bias=config.get('time_project_bias', True))
        )

        # ── formula encoder (online + momentum) ────────────────────────
        hidden_sz = FormulaEncoder.HIDDEN_SIZE
        freeze_n  = config.get('freeze_layers', 4)
        self.formula_encoder    = FormulaEncoder(freeze_layers=freeze_n)
        self.formula_encoder_m  = FormulaEncoder(freeze_layers=freeze_n)
        self.formula_proj       = nn.Linear(hidden_sz, self.embed_dim)
        self.formula_proj_m     = nn.Linear(hidden_sz, self.embed_dim)

        # ── momentum init + queues ──────────────────────────────────────
        self._model_pairs = [
            [self.time_encoder,    self.time_encoder_m],
            [self.time_proj,       self.time_proj_m],
            [self.formula_encoder, self.formula_encoder_m],
            [self.formula_proj,    self.formula_proj_m],
        ]
        self._copy_params()

        # Cache of momentum-update parameter lists: trainable floating-point params only.
        # Frozen layers (DistilBERT embeddings + first freeze_n layers) never change on the
        # online side and start equal on the momentum side, so updating them is a no-op.
        # Using _foreach_ ops means 2 fused kernels per step instead of hundreds of small
        # per-parameter Python-loop kernels.
        self._mom_online = [p  for o, m_ in self._model_pairs
                            for p, pm in zip(o.parameters(), m_.parameters())
                            if p.requires_grad and pm.data.is_floating_point()]
        self._mom_target = [pm for o, m_ in self._model_pairs
                            for p, pm in zip(o.parameters(), m_.parameters())
                            if p.requires_grad and pm.data.is_floating_point()]

        self.register_buffer('time_queue', F.normalize(
            torch.randn(self.embed_dim, self.queue_size), dim=0))
        self.register_buffer('formula_queue',  F.normalize(
            torch.randn(self.embed_dim, self.queue_size), dim=0))
        self.register_buffer('queue_ptr',  torch.zeros(1, dtype=torch.long))

    # ── forward ────────────────────────────────────────────────────────────────

    def forward(
        self,
        time:       torch.Tensor,   # [B, num_patches, patch_len]
        time_mask:  torch.Tensor,   # [B, num_patches]  bool
        input_ids:  torch.Tensor,   # [B, seq_len]
        attn_mask:  torch.Tensor,   # [B, seq_len]  bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        with torch.no_grad():
            self.temp.clamp_(0.001, 0.5)

        # ── RevIN: per-sample instance normalization ───────────────────
        B, P, L = time.shape
        t_flat  = time.reshape(B, -1)                        # [B, P*patch_len]
        t_mean  = t_flat.mean(dim=1, keepdim=True)
        t_std   = t_flat.std(dim=1, keepdim=True).clamp(min=1e-5)
        time_norm = ((t_flat - t_mean) / t_std).reshape(B, P, L)

        # ── MTM: generate mask positions ──────────────────────────────
        should_mask = self._time_masking(time_norm, time_mask)

        # ── time encoder (online) ──────────────────────────────────────
        # pass should_mask so encoder replaces masked patches with mask_token
        time_embeds      = self.time_encoder(time_norm, attn_mask=time_mask,
                                             patch_mask=should_mask)
        time_reconstruct = self.reconstruct(time_embeds)     # [B, 1+P, patch_len]

        # MTM loss: only on masked patches, target = RevIN-normalized signal
        loss_mtm = ((time_reconstruct[:, 1:, :] - time_norm) ** 2).mean(dim=-1)
        denom = should_mask.sum().clamp(min=1)
        loss_mtm = (loss_mtm * should_mask.float()).sum() / denom

        if not self.use_contrastive:
            return loss_mtm, loss_mtm * 0, loss_mtm * 0

        # ── formula encoder (online) ───────────────────────────────────
        formula_hidden   = self.formula_encoder(input_ids, attn_mask)    # [B, seq, 768]
        formula_features = F.normalize(self.formula_proj(formula_hidden[:, 0, :]), dim=-1)

        time_features= F.normalize(self.time_proj(time_embeds[:, 0, :]), dim=-1)

        # ── momentum features + soft targets ──────────────────────────
        with torch.no_grad():
            self._momentum_update()

            te_m = self.time_encoder_m(time_norm, attn_mask=time_mask,
                                           patch_mask=should_mask)
            tf_m = F.normalize(self.time_proj_m(te_m[:, 0, :]), dim=-1)
            tf_all = torch.cat([tf_m.t(), self.time_queue.to(tf_m.dtype)], dim=1)

            fe_m = self.formula_encoder_m(input_ids, attn_mask)
            sf_m = F.normalize(self.formula_proj_m(fe_m[:, 0, :]), dim=-1)
            sf_all = torch.cat([sf_m.t(), self.formula_queue.to(sf_m.dtype)], dim=1)

            B = time.size(0)
            sim_targets = torch.zeros(B, tf_all.size(1), device=time.device, dtype=tf_m.dtype)
            sim_targets[:, :B] = torch.eye(B, device=time.device, dtype=tf_m.dtype)

            sim_t2s_m = tf_m @ sf_all / self.temp
            sim_s2t_m = sf_m @ tf_all / self.temp
            t2s_tgt = self.alpha*F.softmax(sim_t2s_m,dim=1) + (1-self.alpha)*sim_targets
            s2t_tgt = self.alpha*F.softmax(sim_s2t_m,dim=1) + (1-self.alpha)*sim_targets

        sim_t2s = time_features    @ sf_all / self.temp
        sim_s2t = formula_features @ tf_all / self.temp

        loss_t2s = -torch.sum(F.log_softmax(sim_t2s,dim=1) * t2s_tgt, dim=1).mean()
        loss_s2t = -torch.sum(F.log_softmax(sim_s2t,dim=1) * s2t_tgt, dim=1).mean()

        self._enqueue_dequeue(tf_m, sf_m)

        return loss_mtm, loss_t2s, loss_s2t

    # ── masking ────────────────────────────────────────────────────────────────

    def _time_masking(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, P, _ = x.shape
        n_mask = (attn_mask.sum(dim=1).float() * self.time_mask_ratio).int()  # [B]
        noise       = torch.rand(B, P, device=x.device)                       # [B, P]
        ranks       = noise.argsort(dim=1).argsort(dim=1)                     # [B, P]
        return ranks < n_mask.unsqueeze(1)                                     # [B, P] True=masked

    # ── momentum helpers ───────────────────────────────────────────────────────

    @torch.no_grad()
    def _copy_params(self):
        for (online, momentum) in self._model_pairs:
            for p, pm in zip(online.parameters(), momentum.parameters()):
                pm.data.copy_(p.data)
                pm.requires_grad = False

    @torch.no_grad()
    def _momentum_update(self):
        torch._foreach_mul_(self._mom_target, self.momentum)
        torch._foreach_add_(self._mom_target, self._mom_online, alpha=1.0 - self.momentum)

    @torch.no_grad()
    def _enqueue_dequeue(self, tf: torch.Tensor, sf: torch.Tensor):
        B   = tf.shape[0]
        ptr = int(self.queue_ptr)
        end = ptr + B
        if end <= self.queue_size:
            self.time_queue[:, ptr:end] = tf.t()
            self.formula_queue [:, ptr:end] = sf.t()
        else:
            n1 = self.queue_size - ptr
            self.time_queue[:, ptr:]  = tf[:n1].t()
            self.time_queue[:, :B-n1] = tf[n1:].t()
            self.formula_queue [:, ptr:]  = sf[:n1].t()
            self.formula_queue [:, :B-n1] = sf[n1:].t()
        self.queue_ptr[0] = end % self.queue_size
