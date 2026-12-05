"""
Stage 1: generate the physics-driven signal-formula corpus and pack it into numpy memmap files.

Pipeline per signal:
  1. SignalGenerator.generate(fault_type, seed)  → (signal [N], params, fs)
  2. make_formula_text(params)                   → formula_str
  3. Cut 0.5s signal into non-overlapping TARGET_LEN=1024 point chunks
     (no resample: encoder handles multi-fs natively via formula text fs= field)
  4. reshape → [NUM_PATCHES, PATCH_LEN] = [32, 32]
  5. DistilBERT tokenize formula_str             → [MAX_FORMULA_LEN=131] token ids
  6. Accumulate → save 4 numpy memmap files

Output files in out_dir/:
    time.npy       float32 [N_total, 32, 32]
    time_mask.npy  bool    [N_total, 32]      (all True – no padding)
    formula_ids.npy    int32   [N_total, 131]
    formula_mask.npy   bool    [N_total, 131]
    meta.npz                → n_samples, fault_type_labels, seeds
"""

import argparse
import sys
import numpy as np
from pathlib import Path
from tqdm import tqdm
from transformers import DistilBertTokenizer

# make the prior package importable regardless of working directory
sys.path.insert(0, str(Path(__file__).parent))
from prior import SignalGenerator, FAULT_TYPES, LABEL_MAP, FS_MAX, DURATION
from prior import make_formula_text

# ── constants ──────────────────────────────────────────────────────────────────
TARGET_LEN  = 1024         # fixed chunk length (points) — no resample
PATCH_LEN   = 32
NUM_PATCHES = TARGET_LEN // PATCH_LEN   # = 32
MAX_FORMULA_LEN = 131          # DistilBERT token sequence length (observed max 130)


def _load_tokenizer() -> DistilBertTokenizer:
    tok = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
    print(f"[pack] Tokenizer loaded (vocab_size={tok.vocab_size})")
    return tok


def _tokenize(formula_str: str, tok: DistilBertTokenizer):
    enc = tok(
        formula_str,
        padding='max_length',
        truncation=True,
        max_length=MAX_FORMULA_LEN,
        return_tensors='np',
    )
    return enc['input_ids'][0].astype(np.int32), enc['attention_mask'][0].astype(bool)


def _cut_chunks(signal: np.ndarray) -> list:
    """Cut signal into non-overlapping TARGET_LEN=1024 point chunks."""
    segs = []
    for start in range(0, len(signal) - TARGET_LEN + 1, TARGET_LEN):
        seg = signal[start:start+TARGET_LEN].astype(np.float32)
        segs.append(seg.reshape(NUM_PATCHES, PATCH_LEN))
    return segs


def pack(
    n_per_class : int,
    out_dir     : str,
    seed_offset : int = 0,
    verbose     : bool = True,
):
    out = Path(out_dir);  out.mkdir(parents=True, exist_ok=True)

    gen = SignalGenerator()
    tok = _load_tokenizer()

    # pre-allocate using the MAXIMUM possible segments per signal (fs=FS_MAX gives the most
    # chunks); using max avoids silent data loss when ptr hits n_total prematurely. memmap
    # over-allocates disk space but meta.npz records the actual ptr so the dataset loader
    # only reads real samples.
    segs_per_signal_max = int(FS_MAX * DURATION) // TARGET_LEN
    n_total = len(FAULT_TYPES) * n_per_class * segs_per_signal_max

    print(f"[pack] {len(FAULT_TYPES)} classes × {n_per_class} signals"
          f" × up to {segs_per_signal_max} segs = {n_total} slots → {out}")

    # pre-allocate memmap files
    time_mm  = np.memmap(out/'time.npy',      dtype='float32', mode='w+', shape=(n_total, NUM_PATCHES, PATCH_LEN))
    tmask_mm = np.memmap(out/'time_mask.npy', dtype='bool',    mode='w+', shape=(n_total, NUM_PATCHES))
    ids_mm   = np.memmap(out/'formula_ids.npy',   dtype='int32',   mode='w+', shape=(n_total, MAX_FORMULA_LEN))
    smask_mm = np.memmap(out/'formula_mask.npy',  dtype='bool',    mode='w+', shape=(n_total, MAX_FORMULA_LEN))

    labels    = np.zeros(n_total, dtype=np.int8)
    seeds_out = np.zeros(n_total, dtype=np.int32)

    ptr = 0
    max_tok_seen = 0
    for ft in FAULT_TYPES:
        label = LABEL_MAP[ft]
        it    = tqdm(range(n_per_class), desc=ft, disable=not verbose)
        for i in it:
            seed = seed_offset + label * 10_000_000 + i
            try:
                sig, params, fs = gen.generate(ft, seed)
            except Exception as e:
                if verbose: print(f"  skip seed={seed}: {e}")
                continue

            formula_str       = make_formula_text(params)
            raw_len           = tok(formula_str, return_tensors='np')['input_ids'].shape[1]
            max_tok_seen      = max(max_tok_seen, raw_len)
            formula_ids, formula_mask = _tokenize(formula_str, tok)
            segments          = _cut_chunks(sig)

            for seg_patches in segments:
                if ptr >= n_total: break
                time_mm [ptr] = seg_patches
                tmask_mm[ptr] = True
                ids_mm  [ptr] = formula_ids
                smask_mm[ptr] = formula_mask
                labels  [ptr] = label
                seeds_out[ptr]= seed
                ptr += 1

    print(f"[pack] max token length seen: {max_tok_seen} (MAX_FORMULA_LEN={MAX_FORMULA_LEN})")
    if max_tok_seen > MAX_FORMULA_LEN:
        print(f"  WARNING: truncation occurred! Increase MAX_FORMULA_LEN to at least {max_tok_seen}")

    # flush memmaps
    del time_mm, tmask_mm, ids_mm, smask_mm

    # save metadata
    np.savez(out / 'meta.npz',
             n_samples=ptr,
             labels=labels[:ptr],
             seeds=seeds_out[:ptr],
             fault_types=np.array(FAULT_TYPES))
    print(f"[pack] Done. {ptr}/{n_total} segments written to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_per_class', type=int, default=40000,
                    help='signals per fault class')
    _here = Path(__file__).resolve().parent          # data_generation/
    ap.add_argument('--out_dir',    type=str, default=str(_here.parent / 'pretrain_data'))
    ap.add_argument('--seed_offset',type=int, default=0)
    args = ap.parse_args()

    pack(n_per_class=args.n_per_class,
         out_dir    =args.out_dir,
         seed_offset=args.seed_offset)
