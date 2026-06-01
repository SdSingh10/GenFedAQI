"""
phase3_local_models/train_local.py
────────────────────────────────────────────────────────────────────────────
Phase 3 – Local Model Comparison

Trains 5 model architectures on each of the 4 federated nodes (with
GAN-augmented data) and evaluates them on the held-out test set.

Metrics (all in original AQI scale, not scaled):
  • RMSE  – Root Mean Squared Error  (↓ better)
  • MAE   – Mean Absolute Error       (↓ better)
  • R²    – Coefficient of Determination (↑ better)

Each metric is reported per horizon step (h+1 … h+4) AND averaged.

Run from project root:
    python phase3_local_models/train_local.py

Outputs → results/local_models/
  metrics_summary.csv               ← full table (report this to Claude!)
  best_models_per_node.csv          ← quick summary
  <node>_model_comparison.png       ← bar charts (RMSE, MAE, R²)
  <node>_predictions.png            ← actual vs predicted curves
  <node>_horizon_rmse.png           ← per-horizon RMSE per model
  checkpoints/<node>_<model>.pt     ← saved model weights
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..'))
sys.path.insert(0, _HERE)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import mean_absolute_error, r2_score
from tqdm import tqdm

from utils.preprocessing import (
    prepare_node, NODE_FILES, NODE_LABELS,
    N_FEATURES, SEQ_LEN, FORECAST_HORIZON, TARGET_IDX,
    inverse_aqi,
)
from models  import build_model, MODEL_REGISTRY, count_parameters
from dataset import build_loaders

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR    = os.path.join(_HERE, '..', 'data', 'raw')
AUG_DIR     = os.path.join(_HERE, '..', 'data', 'augmented')
SCALER_DIR  = os.path.join(_HERE, '..', 'data', 'scalers')
RESULTS_DIR = os.path.join(_HERE, '..', 'results', 'local_models')
CKPT_DIR    = os.path.join(RESULTS_DIR, 'checkpoints')

for d in (RESULTS_DIR, CKPT_DIR, SCALER_DIR):
    os.makedirs(d, exist_ok=True)

# ── Training hyper-parameters ─────────────────────────────────────────────────
DEVICE      = torch.device('cpu')
BATCH_SIZE  = 32
N_EPOCHS    = 80
LR          = 1e-3
PATIENCE    = 12      # early stopping patience (epochs without val improvement)
MIN_DELTA   = 1e-5    # minimum improvement to reset patience counter

plt.rcParams.update({
    'font.family'       : 'DejaVu Sans',
    'axes.spines.top'   : False,
    'axes.spines.right' : False,
})

MODEL_COLORS = {
    'LSTM'        : '#1565C0',
    'GRU'         : '#2E7D32',
    'BiLSTM'      : '#E65100',
    'CNN-LSTM'    : '#6A1B9A',
    'Transformer' : '#C62828',
}


# ─────────────────────────────────────────────────────────────────────────────
# Metrics helpers
# ─────────────────────────────────────────────────────────────────────────────

def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def compute_metrics(
    y_true:  np.ndarray,  # (N, FORECAST_HORIZON) – scaled
    y_pred:  np.ndarray,  # (N, FORECAST_HORIZON) – scaled
    scaler,
    model_name: str,
    node_name:  str,
) -> dict:
    """
    Inverse-transform predictions to original AQI scale and compute
    per-horizon and average metrics.
    """
    row = {'model': model_name, 'node': node_name}

    all_true, all_pred = [], []

    for h in range(FORECAST_HORIZON):
        t = inverse_aqi(y_true[:, h], scaler)
        p = inverse_aqi(y_pred[:, h], scaler)
        row[f'RMSE_h{h+1}'] = round(rmse(t, p),                   4)
        row[f'MAE_h{h+1}']  = round(float(mean_absolute_error(t, p)), 4)
        all_true.append(t)
        all_pred.append(p)

    t_all = np.concatenate(all_true)
    p_all = np.concatenate(all_pred)
    row['RMSE_avg'] = round(rmse(t_all, p_all),                   4)
    row['MAE_avg']  = round(float(mean_absolute_error(t_all, p_all)), 4)
    row['R2']       = round(float(r2_score(t_all, p_all)),         4)
    return row


# ─────────────────────────────────────────────────────────────────────────────
# Training & inference
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer) -> float:
    model.train()
    total = 0.0
    for X_b, y_b in loader:
        X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
        pred = model(X_b)
        loss = criterion(pred, y_b)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total += loss.item()
    return total / len(loader)


@torch.no_grad()
def evaluate(model, loader, criterion) -> float:
    model.eval()
    total = 0.0
    for X_b, y_b in loader:
        pred   = model(X_b.to(DEVICE))
        total += criterion(pred, y_b.to(DEVICE)).item()
    return total / len(loader)


@torch.no_grad()
def predict_all(model, loader) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds, trues = [], []
    for X_b, y_b in loader:
        preds.append(model(X_b.to(DEVICE)).cpu().numpy())
        trues.append(y_b.numpy())
    return np.concatenate(trues), np.concatenate(preds)


def train_model(
    model,
    train_loader: DataLoader,
    val_loader:   DataLoader,
    model_name:   str,
    node_name:    str,
) -> tuple[nn.Module, list, list]:
    """
    Full training loop with early stopping and LR scheduling.
    Returns (best_model, train_loss_history, val_loss_history).
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5, min_lr=1e-5
    )
    criterion = nn.MSELoss()

    best_val   = float('inf')
    wait       = 0
    best_state = None
    tr_hist, va_hist = [], []

    bar = tqdm(range(N_EPOCHS),
               desc=f'    {model_name:12s}',
               ncols=72, leave=False)

    for epoch in bar:
        tr_loss = train_one_epoch(model, train_loader, criterion, optimizer)
        va_loss = evaluate(model, val_loader, criterion)
        scheduler.step(va_loss)

        tr_hist.append(tr_loss)
        va_hist.append(va_loss)

        bar.set_postfix({'val': f'{va_loss:.5f}'})

        if va_loss < best_val - MIN_DELTA:
            best_val   = va_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            wait       = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    model.load_state_dict(best_state)
    return model, tr_hist, va_hist


# ─────────────────────────────────────────────────────────────────────────────
# Plotting helpers
# ─────────────────────────────────────────────────────────────────────────────

def plot_model_comparison(node_name: str, results: dict) -> None:
    """Bar chart comparing all models on RMSE, MAE, R² for one node."""
    model_names = list(results.keys())
    rmse_vals   = [results[m]['metrics']['RMSE_avg'] for m in model_names]
    mae_vals    = [results[m]['metrics']['MAE_avg']  for m in model_names]
    r2_vals     = [results[m]['metrics']['R2']       for m in model_names]
    colors      = [MODEL_COLORS[m] for m in model_names]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ax, vals, label, mark in zip(
        axes,
        [rmse_vals, mae_vals, r2_vals],
        ['RMSE (lower ↓)', 'MAE (lower ↓)', 'R² (higher ↑)'],
        ['min', 'min', 'max'],
    ):
        bars = ax.bar(model_names, vals, color=colors, alpha=0.82, width=0.55,
                      edgecolor='white', linewidth=0.8)
        best_idx = (np.argmin(vals) if mark == 'min' else np.argmax(vals))
        bars[best_idx].set_edgecolor('gold')
        bars[best_idx].set_linewidth(2.5)

        ax.set_title(label, fontsize=11, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        ax.tick_params(axis='x', rotation=20)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 1.01,
                f'{v:.3f}',
                ha='center', va='bottom', fontsize=8.5
            )

    plt.suptitle(f'Model Comparison – {NODE_LABELS[node_name]}',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, f'{node_name}_model_comparison.png')
    plt.savefig(path, dpi=145, bbox_inches='tight')
    plt.close()


def plot_predictions(node_name: str, results: dict, scaler) -> None:
    """Actual vs predicted AQI (horizon h+1) for each model."""
    n_models = len(results)
    fig, axes = plt.subplots(n_models, 1,
                              figsize=(13, 3.5 * n_models),
                              sharex=True)
    if n_models == 1:
        axes = [axes]

    n_show = min(200, len(next(iter(results.values()))['y_true']))

    for ax, model_name in zip(axes, results):
        r    = results[model_name]
        true = inverse_aqi(r['y_true'][:n_show, 0], scaler)
        pred = inverse_aqi(r['y_pred'][:n_show, 0], scaler)
        m    = r['metrics']
        ax.plot(true, color='#333333', linewidth=1.3, label='Actual')
        ax.plot(pred, color=MODEL_COLORS[model_name],
                linewidth=1.0, alpha=0.85, linestyle='--', label='Predicted')
        ax.set_title(
            f'{model_name}  |  RMSE={m["RMSE_avg"]:.2f}  '
            f'MAE={m["MAE_avg"]:.2f}  R²={m["R2"]:.3f}',
            fontsize=10, fontweight='bold',
        )
        ax.set_ylabel('AQI')
        ax.legend(fontsize=8, loc='upper right')
        ax.grid(alpha=0.25)

    axes[-1].set_xlabel('Test sample index')
    plt.suptitle(f'Predictions (H+1 = +30 min) – {NODE_LABELS[node_name]}',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, f'{node_name}_predictions.png')
    plt.savefig(path, dpi=145, bbox_inches='tight')
    plt.close()


def plot_horizon_rmse(node_name: str, results: dict, scaler) -> None:
    """RMSE per forecast horizon step for each model."""
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(1, FORECAST_HORIZON + 1)

    for model_name, r in results.items():
        h_rmse = []
        for h in range(FORECAST_HORIZON):
            t = inverse_aqi(r['y_true'][:, h], scaler)
            p = inverse_aqi(r['y_pred'][:, h], scaler)
            h_rmse.append(rmse(t, p))
        ax.plot(x, h_rmse,
                label=model_name,
                color=MODEL_COLORS[model_name],
                marker='o', ms=6, lw=2)

    ax.set_xticks(x)
    ax.set_xticklabels([f'h+{i} (+{i*30}min)' for i in x])
    ax.set_xlabel('Forecast Horizon')
    ax.set_ylabel('RMSE (AQI)')
    ax.set_title(f'RMSE per Horizon Step – {NODE_LABELS[node_name]}',
                 fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, f'{node_name}_horizon_rmse.png')
    plt.savefig(path, dpi=145, bbox_inches='tight')
    plt.close()


def plot_training_curves(node_name: str, model_name: str,
                          tr_hist: list, va_hist: list) -> None:
    """Loss curves for a single model (saved in checkpoints subdir)."""
    plt.figure(figsize=(8, 4))
    plt.plot(tr_hist, label='Train loss', color='#1565C0', lw=1.5)
    plt.plot(va_hist, label='Val loss',   color='#C62828', lw=1.5)
    plt.xlabel('Epoch'); plt.ylabel('MSE Loss')
    plt.title(f'Training Curves – {model_name} on {node_name}',
              fontweight='bold')
    plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(CKPT_DIR,
                        f'{node_name}_{model_name}_loss_curve.png')
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Per-node pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_node(node_name: str) -> tuple[dict, dict]:
    """
    Train and evaluate all models on one node.

    Returns
    -------
    node_results : dict  {model_name → {metrics, y_true, y_pred, ...}}
    metrics_rows : list  of flat metric dicts (for summary CSV)
    """
    print(f"\n{'═'*65}")
    print(f"  NODE: {NODE_LABELS[node_name]}")
    print(f"{'═'*65}")

    data   = prepare_node(DATA_DIR, node_name, scaler_dir=SCALER_DIR)
    scaler = data['scaler']

    train_loader, val_loader, test_loader = build_loaders(
        data, AUG_DIR, node_name, BATCH_SIZE, use_synth=True
    )

    print(f"  Train batches: {len(train_loader)}  |  "
          f"Val batches: {len(val_loader)}  |  "
          f"Test batches: {len(test_loader)}")

    node_results  = {}
    metrics_rows  = []

    for model_name in MODEL_REGISTRY:
        print(f"\n  ── {model_name} ──────────────────────────────────────")
        model = build_model(
            model_name, N_FEATURES, FORECAST_HORIZON, SEQ_LEN
        ).to(DEVICE)
        print(f"     Trainable parameters: {count_parameters(model):,}")

        model, tr_hist, va_hist = train_model(
            model, train_loader, val_loader, model_name, node_name
        )

        # Save checkpoint
        ckpt_path = os.path.join(CKPT_DIR, f'{node_name}_{model_name}.pt')
        torch.save(model.state_dict(), ckpt_path)

        # Evaluate
        y_true, y_pred = predict_all(model, test_loader)
        metrics = compute_metrics(y_true, y_pred, scaler, model_name, node_name)

        print(f"     RMSE_avg={metrics['RMSE_avg']:.3f}  "
              f"MAE_avg={metrics['MAE_avg']:.3f}  "
              f"R²={metrics['R2']:.4f}")

        node_results[model_name] = {
            'metrics' : metrics,
            'y_true'  : y_true,
            'y_pred'  : y_pred,
            'tr_hist' : tr_hist,
            'va_hist' : va_hist,
        }
        metrics_rows.append(metrics)

        plot_training_curves(node_name, model_name, tr_hist, va_hist)

    # ── Plots ───────────────────────────────────────────────────────────────
    plot_model_comparison(node_name, node_results)
    plot_predictions(node_name, node_results, scaler)
    plot_horizon_rmse(node_name, node_results, scaler)

    best = min(node_results, key=lambda m: node_results[m]['metrics']['RMSE_avg'])
    print(f"\n  🏆  Best for {node_name}: {best}  "
          f"(RMSE={node_results[best]['metrics']['RMSE_avg']:.3f})")

    return node_results, metrics_rows


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("=" * 65)
    print("  Phase 3 – Local Model Comparison")
    print(f"  Models  : {', '.join(MODEL_REGISTRY.keys())}")
    print(f"  Nodes   : {', '.join(NODE_FILES.keys())}")
    print(f"  Epochs  : {N_EPOCHS}  |  Patience: {PATIENCE}")
    print("=" * 65)

    all_metrics  = []
    all_node_res = {}

    for node in NODE_FILES:
        node_results, rows = run_node(node)
        all_node_res[node] = node_results
        all_metrics.extend(rows)

    # ── Full metrics CSV ──────────────────────────────────────────────────────
    df_full = pd.DataFrame(all_metrics)
    df_full.to_csv(
        os.path.join(RESULTS_DIR, 'metrics_summary.csv'), index=False
    )
    print(f"\n✅  Full metrics saved → results/local_models/metrics_summary.csv")

    # ── Best-model-per-node summary ───────────────────────────────────────────
    best_rows = []
    for node in NODE_FILES:
        node_df = df_full[df_full['node'] == node].sort_values('RMSE_avg')
        best_row = node_df.iloc[0].to_dict()
        best_rows.append(best_row)

    df_best = pd.DataFrame(best_rows)[['node','model','RMSE_avg','MAE_avg','R2']]
    df_best.to_csv(
        os.path.join(RESULTS_DIR, 'best_models_per_node.csv'), index=False
    )

    # ── Cross-node average ────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  AVERAGE METRICS ACROSS ALL 4 NODES")
    print("=" * 65)
    avg = (
        df_full.groupby('model')[['RMSE_avg', 'MAE_avg', 'R2']]
        .mean()
        .round(4)
        .sort_values('RMSE_avg')
    )
    print(avg.to_string())
    print("=" * 65)

    best_overall = avg.index[0]
    print(f"\n  🏆  Best overall model: {best_overall}")
    print(f"      RMSE={avg.loc[best_overall,'RMSE_avg']:.4f}  "
          f"MAE={avg.loc[best_overall,'MAE_avg']:.4f}  "
          f"R²={avg.loc[best_overall,'R2']:.4f}")

    print("\n" + "─" * 65)
    print("  📊  Full results table:")
    print(df_full[['node','model','RMSE_avg','MAE_avg','R2']].to_string(index=False))

    print("\n" + "=" * 65)
    print("  NEXT STEP")
    print("=" * 65)
    print("""
  1. Open results/local_models/metrics_summary.csv
  2. Note which model performed best on each node
  3. Report the table back to Claude
  4. Claude will give you Phase 4 (Federated Learning comparison)
  """)
