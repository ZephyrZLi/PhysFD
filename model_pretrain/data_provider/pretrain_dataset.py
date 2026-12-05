"""
Pretraining dataset — loads from numpy memmap files produced by pack_pretrain.py.
Zero-copy random access via np.memmap; safe with DataLoader num_workers > 0.

Note: pack_pretrain.py writes raw binary via np.memmap (no .npy header), so
np.load(mmap_mode='r') would fail. We must use np.memmap with explicit shapes.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Tuple

_NUM_PATCHES = 32
_PATCH_LEN   = 32
_MAX_FORMULA_LEN = 131


class PhysFDPretrainDataset(Dataset):
    """
    Reads 4 numpy memmap files:
        time.npy       [N, 32, 32]  float32
        time_mask.npy  [N, 32]      bool
        formula_ids.npy    [N, 131]     int32
        formula_mask.npy   [N, 131]     bool

    Returns (time, time_mask, formula_ids, formula_mask) as torch tensors.
    """

    def __init__(self, data_dir: str):
        data_dir = Path(data_dir)
        meta = np.load(data_dir / 'meta.npz', allow_pickle=True)
        n    = int(meta['n_samples'])

        # Infer pre-allocated row counts from each file's own size (raw binary, no .npy header)
        n_total_t = os.path.getsize(data_dir / 'time.npy') // (_NUM_PATCHES * _PATCH_LEN * 4)
        n_total_s = os.path.getsize(data_dir / 'formula_ids.npy') // (_MAX_FORMULA_LEN * 4)

        self.time  = np.memmap(str(data_dir/'time.npy'),      dtype='float32', mode='r', shape=(n_total_t, _NUM_PATCHES, _PATCH_LEN))[:n]
        self.tmask = np.memmap(str(data_dir/'time_mask.npy'), dtype='bool',    mode='r', shape=(n_total_t, _NUM_PATCHES))[:n]
        self.ids   = np.memmap(str(data_dir/'formula_ids.npy'),   dtype='int32',   mode='r', shape=(n_total_s, _MAX_FORMULA_LEN))[:n]
        self.smask = np.memmap(str(data_dir/'formula_mask.npy'),  dtype='bool',    mode='r', shape=(n_total_s, _MAX_FORMULA_LEN))[:n]

        self.n = n
        print(f"[PhysFDPretrainDataset] {n:,} segments from {data_dir}")

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        # .copy() avoids zero-copy issues with some DataLoader workers
        return (
            torch.from_numpy(self.time [idx].copy()),
            torch.from_numpy(self.tmask[idx].copy()),
            torch.from_numpy(self.ids  [idx].copy().astype(np.int64)),
            torch.from_numpy(self.smask[idx].copy()),
        )

    def get_dataloader(self, batch_size: int = 64, shuffle: bool = True,
                       num_workers: int = 4) -> DataLoader:
        return DataLoader(self, batch_size=batch_size, shuffle=shuffle,
                          num_workers=num_workers, pin_memory=True,
                          persistent_workers=(num_workers > 0),
                          drop_last=True)
