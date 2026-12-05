"""
Formula encoder — DistilBERT as a pure text encoder (no MLM head).
Uses DistilBertModel (not DistilBertForMaskedLM) since we removed MLM loss.
Freezes the first `freeze_layers` transformer blocks.
"""

import torch
from torch import nn


class FormulaEncoder(nn.Module):
    """
    Wraps DistilBERT as a frozen-partial text encoder.
    forward(input_ids, attention_mask) → last_hidden_state [B, seq_len, 768]
    """

    HIDDEN_SIZE = 768

    def __init__(self, freeze_layers: int = 4):
        super().__init__()
        self.bert = self._load_bert()
        self._freeze(freeze_layers)

    def _load_bert(self) -> nn.Module:
        from transformers import DistilBertModel
        return DistilBertModel.from_pretrained("distilbert-base-uncased")

    def _freeze(self, n: int):
        # freeze embeddings always
        for p in self.bert.embeddings.parameters():
            p.requires_grad = False
        # freeze first n transformer layers
        for i, layer in enumerate(self.bert.transformer.layer):
            if i < n:
                for p in layer.parameters():
                    p.requires_grad = False

    def forward(self, input_ids: torch.Tensor,
                attention_mask: torch.Tensor) -> torch.Tensor:
        """Returns last_hidden_state [B, seq_len, 768]"""
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state
