"""
phase3_local_models/dataset.py
────────────────────────────────────────────────────────────────────────────
PyTorch Dataset and DataLoader helpers for AQI forecasting.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset


class AQIDataset(Dataset):
    """
    Simple tensor dataset for (X, y) pairs.

    X : (N, SEQ_LEN, N_FEATURES)  – MinMax-scaled input windows
    y : (N, FORECAST_HORIZON)      – scaled AQI forecast targets
    """
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


def build_loaders(
    node_data:  dict,
    aug_dir:    str,
    node_name:  str,
    batch_size: int  = 32,
    use_synth:  bool = True,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build train / val / test DataLoaders for one node.

    If use_synth=True and a synthetic .npz file exists in aug_dir,
    the synthetic (X_synth, y_synth) arrays are concatenated with
    the real training set.

    Returns
    -------
    train_loader, val_loader, test_loader
    """
    X_tr = node_data['X_train']
    y_tr = node_data['y_train']
    X_va = node_data['X_val']
    y_va = node_data['y_val']
    X_te = node_data['X_test']
    y_te = node_data['y_test']

    n_real = len(X_tr)

    if use_synth:
        synth_path = os.path.join(aug_dir, f'{node_name}_synthetic.npz')
        if os.path.exists(synth_path):
            synth    = np.load(synth_path)
            X_synth  = synth['X_synth']
            y_synth  = synth['y_synth']
            X_tr     = np.concatenate([X_tr, X_synth], axis=0)
            y_tr     = np.concatenate([y_tr, y_synth], axis=0)
            print(f"    GAN augmentation: {n_real} real + {len(X_synth)} "
                  f"synthetic = {len(X_tr)} training samples")
        else:
            print(f"    ⚠  No synthetic file found at {synth_path}. "
                  f"Run phase2_gan/gan_augment.py first.")

    train_loader = DataLoader(
        AQIDataset(X_tr, y_tr),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0,   # safe on Windows/CPU
    )
    val_loader = DataLoader(
        AQIDataset(X_va, y_va),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        AQIDataset(X_te, y_te),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    return train_loader, val_loader, test_loader
