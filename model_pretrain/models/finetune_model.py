"""
PhysFDClassifier — loads pretrained time encoder, adds classification head.
Used for downstream fault diagnosis with few-shot real data.
"""

import torch
from torch import nn

from layers.ts_encoder import TSTEncoder
from data_provider.finetune_dataset import N_CLASSES


class PhysFDClassifier(nn.Module):
    """
    Architecture:
        Time encoder (from pretrained checkpoint)
        → pool [CLS] token
        → LayerNorm → Linear(d_model, n_classes)

    Usage:
        model = PhysFDClassifier.from_pretrained('checkpoints/pretrain_best.pt')
        # or from scratch:
        model = PhysFDClassifier(config)
    """

    def __init__(self, config: dict, n_classes: int = N_CLASSES, freeze_encoder: bool = False):
        super().__init__()
        self.d_model  = config['d_model']
        self.n_layers = config['time_layers']

        self.time_encoder = TSTEncoder(
            patch_len    =config['patch_len'],
            n_layers     =self.n_layers,
            d_model      =self.d_model,
            n_heads      =config['n_heads'],
            d_ff         =config['d_ff'],
            norm         =config.get('norm', 'BatchNorm'),
            attn_dropout =config.get('attn_dropout', 0.0),
            dropout      =config.get('dropout', 0.0),
            act          =config.get('act', 'gelu'),
            pre_norm     =config.get('pre_norm', False),
        )

        self.norm      = nn.LayerNorm(self.d_model)
        self.head      = nn.Linear(self.d_model, n_classes)
        self.n_classes = n_classes

        if freeze_encoder:
            for p in self.time_encoder.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, num_patches, patch_len]  → logits [B, n_classes]"""
        # RevIN: per-sample instance norm (matches pretrain_model.forward exactly)
        B, P, L = x.shape
        t_flat = x.reshape(B, -1)
        t_mean = t_flat.mean(dim=1, keepdim=True)
        t_std  = t_flat.std(dim=1, keepdim=True).clamp(min=1e-5)
        x = ((t_flat - t_mean) / t_std).reshape(B, P, L)

        embeds = self.time_encoder(x)          # [B, 1+P, d_model]
        cls    = embeds[:, 0, :]               # [B, d_model]  (CLS token)
        return self.head(self.norm(cls))

    @classmethod
    def from_pretrained(cls, ckpt_path: str, config: dict,
                        n_classes: int = N_CLASSES,
                        freeze_encoder: bool = False) -> 'PhysFDClassifier':
        """Load pretrained time encoder weights from a pretrain checkpoint."""
        ckpt  = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        state = ckpt.get('model_state', ckpt)

        # infer actual architecture from checkpoint weights (overrides yaml if mismatched)
        enc_keys = {k: v for k, v in state.items() if k.startswith('time_encoder.')}
        if 'time_encoder.W_P.weight' in enc_keys:
            ckpt_d_model = enc_keys['time_encoder.W_P.weight'].shape[0]
            ckpt_d_ff    = enc_keys['time_encoder.layers.0.ff.0.weight'].shape[0]
            if config.get('d_model') != ckpt_d_model or config.get('d_ff') != ckpt_d_ff:
                print(f"[from_pretrained] config d_model={config.get('d_model')} d_ff={config.get('d_ff')} "
                      f"→ overriding with checkpoint values d_model={ckpt_d_model} d_ff={ckpt_d_ff}")
                config = {**config, 'd_model': ckpt_d_model, 'd_ff': ckpt_d_ff}

        model = cls(config, n_classes=n_classes, freeze_encoder=freeze_encoder)

        # extract only time_encoder keys, filter to shape-matched only
        enc_state   = {k.replace('time_encoder.', ''): v
                       for k, v in state.items() if k.startswith('time_encoder.')}
        model_state = model.time_encoder.state_dict()
        matched   = {k: v for k, v in enc_state.items()
                     if k in model_state and v.shape == model_state[k].shape}
        skipped   = [k for k in enc_state if k not in matched]
        if skipped: print(f"[finetune] skipped (shape mismatch / new keys): {skipped}")
        missing, unexpected = model.time_encoder.load_state_dict(matched, strict=False)
        if missing:    print(f"[finetune] missing keys: {missing[:5]}")
        print(f"[PhysFDClassifier] Loaded encoder from {ckpt_path}")
        return model
