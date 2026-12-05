"""
Fine-tuning dataset — loads real-world vibration signals from processed/*.npy,
applies the same 100ms / resample-1024 / patch-[32,32] pipeline as pack_pretrain.py.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import List, Tuple, Dict, Optional

# ── constants (must match pack_pretrain.py) ────────────────────────────────────
WINDOW_MS   = 100
TARGET_LEN  = 1024
PATCH_LEN   = 32
NUM_PATCHES = TARGET_LEN // PATCH_LEN

N_CLASSES = 5  # fallback; overridden at runtime by actual data


class PhysFDFinetuneDataset(Dataset):
    """
    Loads one or more processed/ datasets, cuts into 100ms segments,
    resamples to 1024, patches to [32, 32].

    dataset_dirs: list of paths like ["processed/CWRU", "processed/KAIST"]
    label_map:    optional override for filename→class mapping
    max_segs_per_file: cap segments per file to balance classes (None = no cap)
    """

    def __init__(
        self,
        dataset_dirs: List[str],
        label_map: Optional[Dict[str, int]] = None,
        max_segs_per_file: Optional[int] = 500,
    ):
        # auto-build label map from all .npy filenames across all dirs (sorted)
        if label_map is None:
            all_names = sorted({
                f.stem
                for d in dataset_dirs
                for f in Path(d).glob('*.npy')
            })
            label_map = {name: i for i, name in enumerate(all_names)}
            print(f"[PhysFDFinetuneDataset] auto label map: {label_map}")
        self.label_map = label_map
        self.patches: List[np.ndarray] = []
        self.labels:  List[int]        = []

        for ddir in dataset_dirs:
            self._load_dir(Path(ddir), max_segs_per_file)

        self.n_classes = int(max(self.labels)) + 1 if self.labels else N_CLASSES
        print(f"[PhysFDFinetuneDataset] {len(self.patches):,} segments, {self.n_classes} classes, from {len(dataset_dirs)} dataset(s)")
        counts = np.bincount(self.labels, minlength=self.n_classes)
        for i, c in enumerate(counts):
            if c > 0:
                print(f"  class {i}: {c:,} segments")

    def _load_dir(self, ddir: Path, max_segs: Optional[int]):
        if not ddir.exists():
            print(f"  [skip] {ddir} not found")
            return
        for fpath in sorted(ddir.glob('*.npy')):
            label_name = fpath.stem
            if label_name not in self.label_map:
                print(f"  [skip] {fpath.name} not in label map")
                continue
            label = self.label_map[label_name]
            try:
                data = np.load(str(fpath))
                segs = self._process(data, max_segs)
                self.patches.extend(segs)
                self.labels.extend([label] * len(segs))
            except Exception as e:
                print(f"  [skip] {fpath}: {e}")

    @staticmethod
    def _process(data: np.ndarray, max_segs: Optional[int]) -> List[np.ndarray]:
        """
        Cut signal into non-overlapping TARGET_LEN=1024 point chunks.
        No resampling: the encoder handles different fs natively because
        pretraining covered a wide fs range and the formula text encodes
        'fs=XXX' as a scale anchor for contrastive learning.
        """
        if data.ndim == 1:
            sig = data.astype(np.float32)
        elif data.ndim == 2:
            sig = data.flatten().astype(np.float32)
        else:
            sig = data.reshape(-1).astype(np.float32)

        segs = []
        for start in range(0, len(sig) - TARGET_LEN + 1, TARGET_LEN):
            chunk = sig[start:start+TARGET_LEN]
            segs.append(chunk.reshape(NUM_PATCHES, PATCH_LEN))
            if max_segs and len(segs) >= max_segs:
                break
        return segs

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.from_numpy(self.patches[idx].copy())   # [32, 32]
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y

    def get_dataloader(self, batch_size: int = 64, shuffle: bool = True,
                       num_workers: int = 4) -> DataLoader:
        return DataLoader(self, batch_size=batch_size, shuffle=shuffle,
                          num_workers=num_workers, pin_memory=True,
                          persistent_workers=(num_workers > 0))

    def split(self, train_ratio: float = 0.8, seed: int = 42):
        """Random 80/20 (or custom ratio) stratified split. The non-train portion is the held-out test set."""
        rng    = np.random.RandomState(seed)
        labels = np.array(self.labels)
        train_idx, test_idx = [], []
        for c in range(self.n_classes):
            idx = np.where(labels == c)[0]
            if len(idx) == 0:
                continue
            rng.shuffle(idx)
            n_train = max(1, int(len(idx) * train_ratio))
            train_idx.extend(idx[:n_train].tolist())
            test_idx.extend(idx[n_train:].tolist())
        return torch.utils.data.Subset(self, train_idx), \
               torch.utils.data.Subset(self, test_idx)

    def split_few_shot(self, n_shot: int, seed: int = 42):
        """N-shot per class for train, all remaining samples reserved for testing."""
        rng    = np.random.RandomState(seed)
        labels = np.array(self.labels)
        train_idx, test_idx = [], []
        for c in range(self.n_classes):
            idx = np.where(labels == c)[0]
            if len(idx) == 0:
                continue
            rng.shuffle(idx)
            k = min(n_shot, len(idx))
            if k == len(idx):
                print(f"  [few-shot] WARNING class {c}: only {len(idx)} samples, all go to train, none for test")
            train_idx.extend(idx[:k].tolist())
            test_idx.extend(idx[k:].tolist())
        print(f"[few-shot] {n_shot}-shot: {len(train_idx)} train / {len(test_idx)} test")
        return torch.utils.data.Subset(self, train_idx), \
               torch.utils.data.Subset(self, test_idx)
