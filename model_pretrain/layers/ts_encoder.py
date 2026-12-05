import numpy as np
import torch
from torch import nn, Tensor
import torch.nn.functional as F
from einops import rearrange
from layers.function import Transpose, get_activation_fn
from layers.pe import PositionalEmbedding
from typing import Optional


class TSTEncoder(nn.Module):
    def __init__(self, patch_len=32, n_layers=3, d_model=128, n_heads=8,
                 d_k=None, d_v=None, d_ff=256, norm="BatchNorm",
                 attn_dropout=0.0, dropout=0.0, act="gelu",
                 store_attn=False, pre_norm=False, forward_layers=None):
        super().__init__()
        self.forward_layers = forward_layers or n_layers
        self.W_P      = nn.Linear(patch_len, d_model)
        self.pe       = PositionalEmbedding(d_model=d_model)
        self.dropout  = nn.Dropout(dropout)
        self.cls_token  = nn.Parameter(torch.zeros(1, 1, d_model))
        self.cls_mask   = nn.Parameter(torch.ones(1, 1).bool(), requires_grad=False)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.layers = nn.ModuleList([
            TSTEncoderLayer(d_model, n_heads, d_k, d_v, d_ff, norm,
                            attn_dropout, dropout, act, pre_norm, store_attn)
            for _ in range(n_layers)
        ])
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None: nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0); nn.init.constant_(m.weight, 1.0)

    def forward(self, x: Tensor, attn_mask: Optional[Tensor] = None,
                patch_mask: Optional[Tensor] = None) -> Tensor:
        B = x.size(0)
        x = self.W_P(x)                                          # [B, P, d_model]
        if patch_mask is not None:
            mask_exp = patch_mask.unsqueeze(-1).expand_as(x)    # [B, P, d_model]
            x = torch.where(mask_exp, self.mask_token.expand_as(x), x)
        cls = self.cls_token.expand(B, -1, -1)
        x   = torch.cat([cls, x], dim=1)
        if attn_mask is not None:
            attn_mask = torch.cat([self.cls_mask.expand(B,-1), attn_mask], dim=1)
        x = self.dropout(self.pe(x))
        for mod in self.layers[:self.forward_layers]:
            x = mod(x, attn_mask=attn_mask)
        return x


class TSTEncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_k=None, d_v=None, d_ff=256,
                 norm="BatchNorm", attn_dropout=0.0, dropout=0.0,
                 activation="gelu", pre_norm=False, store_attn=False):
        super().__init__()
        d_k = d_model // n_heads if d_k is None else d_k
        d_v = d_model // n_heads if d_v is None else d_v
        self.self_attn    = MultiHeadAttention(d_model, n_heads, d_k, d_v, attn_dropout, dropout)
        self.dropout_attn = nn.Dropout(dropout)
        self.norm_attn    = (nn.Sequential(Transpose(1,2), nn.BatchNorm1d(d_model), Transpose(1,2))
                             if "batch" in norm.lower() else nn.LayerNorm(d_model))
        self.ff           = nn.Sequential(nn.Linear(d_model, d_ff), get_activation_fn(activation),
                                          nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        self.dropout_ffn  = nn.Dropout(dropout)
        self.norm_ffn     = (nn.Sequential(Transpose(1,2), nn.BatchNorm1d(d_model), Transpose(1,2))
                             if "batch" in norm.lower() else nn.LayerNorm(d_model))
        self.pre_norm, self.store_attn, self.attn = pre_norm, store_attn, None

    def forward(self, src: Tensor, attn_mask: Optional[Tensor] = None) -> Tensor:
        if self.pre_norm: src = self.norm_attn(src)
        src2, attn = self.self_attn(src, src, src, attn_mask=attn_mask)
        if self.store_attn: self.attn = attn
        src = src + self.dropout_attn(src2)
        if not self.pre_norm: src = self.norm_attn(src)
        if self.pre_norm: src = self.norm_ffn(src)
        src = src + self.dropout_ffn(self.ff(src))
        if not self.pre_norm: src = self.norm_ffn(src)
        return src


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, d_k=None, d_v=None,
                 attn_dropout=0.0, proj_dropout=0.0):
        super().__init__()
        d_k = d_model // n_heads if d_k is None else d_k
        d_v = d_model // n_heads if d_v is None else d_v
        self.n_heads, self.d_k, self.d_v = n_heads, d_k, d_v
        self.W_Q = nn.Linear(d_model, d_k*n_heads)
        self.W_K = nn.Linear(d_model, d_k*n_heads)
        self.W_V = nn.Linear(d_model, d_v*n_heads)
        self.sdp  = _ScaledDotProductAttention(d_model, n_heads, attn_dropout)
        self.out  = nn.Sequential(nn.Linear(n_heads*d_v, d_model), nn.Dropout(proj_dropout))

    def forward(self, q, k=None, v=None, attn_mask=None):
        bs = q.size(0)
        k  = q if k is None else k
        v  = q if v is None else v
        q_s = self.W_Q(q).view(bs,-1,self.n_heads,self.d_k).transpose(1,2)
        k_s = self.W_K(k).view(bs,-1,self.n_heads,self.d_k).permute(0,2,3,1)
        v_s = self.W_V(v).view(bs,-1,self.n_heads,self.d_v).transpose(1,2)
        out, w = self.sdp(q_s, k_s, v_s, attn_mask=attn_mask)
        return self.out(out.transpose(1,2).contiguous().view(bs,-1,self.n_heads*self.d_v)), w


class _ScaledDotProductAttention(nn.Module):
    def __init__(self, d_model, n_heads, attn_dropout=0.0):
        super().__init__()
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.scale = nn.Parameter(torch.tensor((d_model//n_heads)**-0.5), requires_grad=False)

    def forward(self, q, k, v, attn_mask=None):
        scores = torch.matmul(q, k) * self.scale
        if attn_mask is not None:
            mask = rearrange(attn_mask,"b i -> b 1 i 1") * rearrange(attn_mask,"b i -> b 1 1 i")
            if mask.dtype == torch.bool:
                scores.masked_fill_(~mask, -np.inf)  # ~mask: fill INVALID pairs with -inf
            else:
                scores += mask
        w   = self.attn_dropout(F.softmax(scores, dim=-1))
        return torch.matmul(w, v), w
