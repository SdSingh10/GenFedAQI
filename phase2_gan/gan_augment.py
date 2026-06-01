"""
phase2_gan/gan_augment.py
────────────────────────────────────────────────────────────────────────────
Phase 2 – Recurrent GAN for Time-Series Augmentation

Architecture
────────────
  Generator   : noise z (LATENT_DIM) → fc_in → repeat T times → GRU × 2
                → fc_out → sigmoid  →  (B, WINDOW_LEN, N_FEATURES)

  Discriminator: (B, WINDOW_LEN, N_FEATURES) → GRU × 2 → last hidden
                → fc_out  →  scalar logit

The GAN is trained on full WINDOW_LEN windows (SEQ_LEN + FORECAST_HORIZON)
so that generated sequences carry realistic temporal structure for both
the input window and the forecast targets.

After training we generate N_SYNTH synthetic windows per node, split them
into (X_synth, y_synth) and save to data/augmented/<node>_synthetic.npz.

Run from project root:
    python phase2_gan/gan_augment.py

Outputs
────────
  data/augmented/<node>_synthetic.npz
  results/gan/<node>_loss.png
  results/gan/<node>_real_vs_synth.png
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..'))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from tqdm import tqdm

from utils.preprocessing import (
    prepare_node, NODE_FILES, NODE_LABELS,
    ALL_FEATURES, N_FEATURES, SEQ_LEN, FORECAST_HORIZON,
    WINDOW_LEN, TARGET_IDX,
)

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR    = os.path.join(_HERE, '..', 'data', 'raw')
AUG_DIR     = os.path.join(_HERE, '..', 'data', 'augmented')
SCALER_DIR  = os.path.join(_HERE, '..', 'data', 'scalers')
RESULTS_DIR = os.path.join(_HERE, '..', 'results', 'gan')

for d in (AUG_DIR, SCALER_DIR, RESULTS_DIR):
    os.makedirs(d, exist_ok=True)

# ── Hyper-parameters ──────────────────────────────────────────────────────────
LATENT_DIM  = 32
HIDDEN_DIM  = 64
N_LAYERS    = 2
N_EPOCHS    = 300
BATCH_SIZE  = 32
LR_G        = 1e-3
LR_D        = 5e-4
N_SYNTH     = 500          # synthetic windows to generate per node
DEVICE      = torch.device('cpu')


# ─────────────────────────────────────────────────────────────────────────────
# Model definitions
# ─────────────────────────────────────────────────────────────────────────────

class Generator(nn.Module):
    """
    Noise → latent projection → GRU repeated T times → per-step output.
    Sigmoid output maps values to [0, 1] matching the MinMax-scaled input.
    """
    def __init__(self):
        super().__init__()
        self.fc_in  = nn.Linear(LATENT_DIM, HIDDEN_DIM)
        self.gru    = nn.GRU(
            HIDDEN_DIM, HIDDEN_DIM,
            num_layers=N_LAYERS,
            batch_first=True,
            dropout=0.2,
        )
        self.fc_out = nn.Linear(HIDDEN_DIM, N_FEATURES)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z : (B, LATENT_DIM)
        h  = self.fc_in(z)                              # (B, HIDDEN_DIM)
        h  = h.unsqueeze(1).repeat(1, WINDOW_LEN, 1)   # (B, T, HIDDEN_DIM)
        out, _ = self.gru(h)                            # (B, T, HIDDEN_DIM)
        out = self.fc_out(out)                          # (B, T, N_FEATURES)
        return torch.sigmoid(out)                       # values in [0, 1]


class Discriminator(nn.Module):
    """
    Real/fake sequence classifier.
    Uses last-layer hidden state of a GRU.
    """
    def __init__(self):
        super().__init__()
        self.gru    = nn.GRU(
            N_FEATURES, HIDDEN_DIM,
            num_layers=N_LAYERS,
            batch_first=True,
            dropout=0.2,
        )
        self.fc_out = nn.Linear(HIDDEN_DIM, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x   : (B, T, N_FEATURES)
        _, h = self.gru(x)           # h : (N_LAYERS, B, HIDDEN_DIM)
        out  = self.fc_out(h[-1])    # last layer hidden : (B, HIDDEN_DIM)
        return out                   # raw logit (B, 1)


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train_gan(
    node_name: str,
    windows_train: np.ndarray,  # (N, WINDOW_LEN, N_FEATURES) – scaled
) -> Generator:
    """
    Train a GAN on the real full windows of one node.
    Returns the trained Generator.
    """
    print(f"\n  ┌─ Training GAN on {node_name}  "
          f"({windows_train.shape[0]} windows, {N_EPOCHS} epochs) ─┐")

    tensor_w = torch.tensor(windows_train, dtype=torch.float32)
    loader   = DataLoader(
        TensorDataset(tensor_w),
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=True,
    )

    G = Generator().to(DEVICE)
    D = Discriminator().to(DEVICE)

    opt_G = torch.optim.Adam(G.parameters(), lr=LR_G, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=LR_D, betas=(0.5, 0.999))
    criterion = nn.BCEWithLogitsLoss()

    g_losses, d_losses = [], []

    for epoch in tqdm(range(N_EPOCHS),
                      desc=f'  GAN {node_name}',
                      ncols=70, leave=False):
        g_epoch = d_epoch = steps = 0.0

        for (real,) in loader:
            B = real.size(0)
            real = real.to(DEVICE)
            real_lbl = torch.ones(B, 1).to(DEVICE)
            fake_lbl = torch.zeros(B, 1).to(DEVICE)

            # ── Discriminator step ──────────────────────────────────
            z    = torch.randn(B, LATENT_DIM).to(DEVICE)
            fake = G(z).detach()
            d_real = criterion(D(real), real_lbl)
            d_fake = criterion(D(fake), fake_lbl)
            d_loss = (d_real + d_fake) * 0.5
            opt_D.zero_grad()
            d_loss.backward()
            opt_D.step()

            # ── Generator step ──────────────────────────────────────
            z    = torch.randn(B, LATENT_DIM).to(DEVICE)
            fake = G(z)
            g_loss = criterion(D(fake), real_lbl)
            opt_G.zero_grad()
            g_loss.backward()
            opt_G.step()

            g_epoch += g_loss.item()
            d_epoch += d_loss.item()
            steps   += 1

        g_losses.append(g_epoch / steps)
        d_losses.append(d_epoch / steps)

    print(f"  └─ Final  G_loss={g_losses[-1]:.4f}  D_loss={d_losses[-1]:.4f}")

    # ── Loss curve ──────────────────────────────────────────────────────────
    plt.figure(figsize=(9, 4))
    plt.plot(g_losses, label='Generator',     color='#1565C0', linewidth=1.5)
    plt.plot(d_losses, label='Discriminator', color='#C62828', linewidth=1.5)
    plt.xlabel('Epoch'); plt.ylabel('BCE Loss')
    plt.title(f'GAN Training Loss – {NODE_LABELS[node_name]}', fontweight='bold')
    plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f'{node_name}_loss.png'), dpi=130)
    plt.close()

    return G


# ─────────────────────────────────────────────────────────────────────────────
# Generation & validation
# ─────────────────────────────────────────────────────────────────────────────

def generate_windows(G: Generator, n: int = N_SYNTH) -> np.ndarray:
    """Generate n synthetic full windows.  Returns (n, WINDOW_LEN, N_FEATURES)."""
    G.eval()
    with torch.no_grad():
        z     = torch.randn(n, LATENT_DIM).to(DEVICE)
        synth = G(z).cpu().numpy()   # (n, WINDOW_LEN, N_FEATURES) in [0,1]
    return synth


def plot_real_vs_synth(node_name: str, real_windows: np.ndarray,
                        synth_windows: np.ndarray) -> None:
    """Compare real vs synthetic windows for AQI and PM2.5."""
    real_aqi  = real_windows[:, :SEQ_LEN, 2].mean(axis=0)   # feature index 2 = AQI
    synth_aqi = synth_windows[:, :SEQ_LEN, 2].mean(axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    axes[0].plot(real_aqi,  label='Real (mean)',      color='#1565C0', lw=2)
    axes[0].plot(synth_aqi, label='Synthetic (mean)', color='#C62828', lw=2, ls='--')
    axes[0].set_title('Avg AQI window shape', fontweight='bold')
    axes[0].set_xlabel('Timestep (30-min intervals)')
    axes[0].set_ylabel('Scaled AQI')
    axes[0].legend(); axes[0].grid(alpha=0.3)

    # Distribution comparison
    axes[1].hist(real_windows[:, :, 2].flatten(),
                 bins=40, alpha=0.6, color='#1565C0', label='Real AQI',  density=True)
    axes[1].hist(synth_windows[:, :, 2].flatten(),
                 bins=40, alpha=0.6, color='#C62828', label='Synth AQI', density=True)
    axes[1].set_title('AQI value distribution', fontweight='bold')
    axes[1].set_xlabel('Scaled AQI')
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.suptitle(f'Real vs Synthetic – {NODE_LABELS[node_name]}',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f'{node_name}_real_vs_synth.png'), dpi=130)
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("=" * 65)
    print("  Phase 2 – GAN Time-Series Augmentation")
    print("=" * 65)

    for node in NODE_FILES:
        print(f"\n{'─'*60}")
        print(f"  Node: {NODE_LABELS[node]}")

        # Prepare data (also saves scalers for later phases)
        data   = prepare_node(DATA_DIR, node, scaler_dir=SCALER_DIR)
        w_train = data['windows_train']   # (N, WINDOW_LEN, N_FEATURES)

        # Train GAN
        G = train_gan(node, w_train)

        # Generate synthetic windows
        synth_windows = generate_windows(G, N_SYNTH)

        # Split into X and y
        X_synth = synth_windows[:, :SEQ_LEN, :]              # (N, SEQ_LEN, F)
        y_synth = synth_windows[:, SEQ_LEN:, TARGET_IDX]     # (N, HORIZON)

        # Save
        out_path = os.path.join(AUG_DIR, f'{node}_synthetic.npz')
        np.savez(out_path, X_synth=X_synth, y_synth=y_synth)
        print(f"  ✅  Saved {N_SYNTH} synthetic windows → {out_path}")

        # Quality plot
        plot_real_vs_synth(node, w_train, synth_windows)
        print(f"  ✅  Saved real-vs-synth plot → results/gan/{node}_real_vs_synth.png")

    print("\n" + "="*65)
    print("  ✅  Phase 2 complete!")
    print("  Next → python phase3_local_models/train_local.py")
    print("="*65)
