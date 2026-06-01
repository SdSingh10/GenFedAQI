import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..'))

import pickle
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import mean_absolute_error, r2_score

from utils.preprocessing import (
    prepare_node, NODE_FILES, NODE_LABELS,
    N_FEATURES, SEQ_LEN, FORECAST_HORIZON, inverse_aqi,
)
from phase3_local_models.models import build_model

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR     = os.path.join(_HERE, '..', 'data', 'raw')
SCALER_DIR   = os.path.join(_HERE, '..', 'data', 'scalers')
LOCAL_CKPT   = os.path.join(_HERE, '..', 'results', 'local_models', 'checkpoints')
FL_CKPT      = os.path.join(_HERE, '..', 'results', 'federated',    'checkpoints')
RESULTS_DIR  = os.path.join(_HERE, '..', 'results', 'final_eval')
os.makedirs(RESULTS_DIR, exist_ok=True)

DEVICE       = torch.device('cpu')
NODE_NAMES   = list(NODE_FILES.keys())
NODE_COLORS  = ['#1565C0', '#2E7D32', '#E65100', '#6A1B9A']

# Phase-3 winner per node (LSTM won everywhere at fl backbone selection time)
LOCAL_MODEL_MAP = {
    'node1_june' : 'LSTM',
    'node2_july' : 'LSTM',
    'node3_aug'  : 'LSTM',
    'node4_sept' : 'LSTM',
}

plt.rcParams.update({
    'font.family'     : 'DejaVu Sans',
    'axes.spines.top' : False,
    'axes.spines.right': False,
})


# ─────────────────────────────────────────────────────────────────────────────
# AQI category helpers
# ─────────────────────────────────────────────────────────────────────────────

AQI_CATS = [
    (0,   50,  'Good',           '#2E7D32'),
    (51,  100, 'Moderate',       '#F9A825'),
    (101, 150, 'Unhealthy (S)',  '#E65100'),
    (151, 300, 'Unhealthy',      '#C62828'),
]

def aqi_category(val: float) -> str:
    for lo, hi, name, _ in AQI_CATS:
        if lo <= val <= hi:
            return name
    return 'Hazardous'

def category_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of samples where predicted and actual AQI fall in the same category."""
    correct = sum(
        aqi_category(t) == aqi_category(p)
        for t, p in zip(y_true, y_pred)
    )
    return correct / len(y_true)


# ─────────────────────────────────────────────────────────────────────────────
# Metric helpers
# ─────────────────────────────────────────────────────────────────────────────

def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b))**2)))


@torch.no_grad()
def get_predictions(
    model: torch.nn.Module,
    X_test: np.ndarray,
) -> np.ndarray:
    model.eval()
    x    = torch.tensor(X_test, dtype=torch.float32)
    return model(x).numpy()


def full_metrics(y_true, y_pred, scaler, label) -> dict:
    """Compute RMSE, MAE, R², category accuracy — all in original AQI scale."""
    all_t, all_p = [], []
    row = {'label': label}
    for h in range(FORECAST_HORIZON):
        t = inverse_aqi(y_true[:, h], scaler)
        p = inverse_aqi(y_pred[:, h], scaler)
        row[f'RMSE_h{h+1}'] = round(rmse(t, p), 3)
        row[f'MAE_h{h+1}']  = round(float(mean_absolute_error(t, p)), 3)
        all_t.append(t); all_p.append(p)

    t_all = np.concatenate(all_t)
    p_all = np.concatenate(all_p)
    row['RMSE_avg']  = round(rmse(t_all, p_all), 3)
    row['MAE_avg']   = round(float(mean_absolute_error(t_all, p_all)), 3)
    row['R2']        = round(float(r2_score(t_all, p_all)), 4)
    row['cat_acc']   = round(category_accuracy(t_all, p_all) * 100, 2)
    return row


# ─────────────────────────────────────────────────────────────────────────────
# Load models
# ─────────────────────────────────────────────────────────────────────────────

def load_local_model(node_name: str) -> torch.nn.Module:
    model_name = LOCAL_MODEL_MAP[node_name]
    model = build_model(model_name, N_FEATURES, FORECAST_HORIZON, SEQ_LEN)
    ckpt  = os.path.join(LOCAL_CKPT, f'{node_name}_{model_name}.pt')
    if os.path.exists(ckpt):
        model.load_state_dict(
            torch.load(ckpt, map_location='cpu', weights_only=True)
        )
    else:
        print(f"    ⚠  Local checkpoint not found: {ckpt}  (using random init)")
    return model.to(DEVICE)


def load_federated_model() -> torch.nn.Module:
    model = build_model('LSTM', N_FEATURES, FORECAST_HORIZON, SEQ_LEN)
    ckpt  = os.path.join(FL_CKPT, 'global_FedProx.pt')
    if not os.path.exists(ckpt):
        raise FileNotFoundError(
            f"FedProx checkpoint not found at {ckpt}\n"
            "Run phase4_federated/train_federated.py first."
        )
    model.load_state_dict(
        torch.load(ckpt, map_location='cpu', weights_only=True)
    )
    return model.to(DEVICE)


# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────

def plot_local_vs_federated(rows: list[dict]) -> None:
    """Side-by-side RMSE and R² for local vs FedProx per node."""
    nodes  = NODE_NAMES
    local  = [r for r in rows if r['label'].endswith('local')]
    fl     = [r for r in rows if r['label'].endswith('FedProx')]

    l_rmse = [r['RMSE_avg'] for r in local]
    f_rmse = [r['RMSE_avg'] for r in fl]
    l_r2   = [r['R2']       for r in local]
    f_r2   = [r['R2']       for r in fl]

    x = np.arange(len(nodes))
    w = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, l_vals, f_vals, title, ylabel, lower in zip(
        axes,
        [l_rmse, l_r2], [f_rmse, f_r2],
        ['RMSE (lower is better)', 'R² (higher is better)'],
        ['RMSE (AQI)', 'R²'],
        [True, False],
    ):
        bars_l = ax.bar(x - w/2, l_vals, w, label='Local LSTM', color='#BBBBBB',
                        edgecolor='white', linewidth=0.5)
        bars_f = ax.bar(x + w/2, f_vals, w, label='FedProx global', color='#2E7D32',
                        alpha=0.85, edgecolor='white', linewidth=0.5)

        for bar, v in zip(bars_l, l_vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + (0.2 if lower else 0.01),
                    f'{v:.2f}', ha='center', va='bottom', fontsize=8)
        for bar, v in zip(bars_f, f_vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + (0.2 if lower else 0.01),
                    f'{v:.2f}', ha='center', va='bottom', fontsize=8,
                    color='#2E7D32', fontweight='bold')

        ax.set_xticks(x)
        ax.set_xticklabels([NODE_LABELS[n] for n in nodes], fontsize=8, rotation=12)
        ax.set_title(title, fontweight='bold', fontsize=11)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=9)
        ax.grid(axis='y', alpha=0.3)

    plt.suptitle('Local LSTM vs FedProx Global Model',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, 'local_vs_federated.png')
    plt.savefig(path, dpi=145, bbox_inches='tight'); plt.close()
    print(f"  ✅  local_vs_federated.png")


def plot_aqi_category_accuracy(rows: list[dict]) -> None:
    """Category accuracy comparison per node."""
    local = [r for r in rows if r['label'].endswith('local')]
    fl    = [r for r in rows if r['label'].endswith('FedProx')]
    x     = np.arange(len(NODE_NAMES)); w = 0.35

    fig, ax = plt.subplots(figsize=(11, 5))
    bars_l  = ax.bar(x - w/2, [r['cat_acc'] for r in local], w,
                     label='Local LSTM', color='#BBBBBB', edgecolor='white')
    bars_f  = ax.bar(x + w/2, [r['cat_acc'] for r in fl],    w,
                     label='FedProx', color='#2E7D32', alpha=0.85, edgecolor='white')

    for bars, rows_set in [(bars_l, local), (bars_f, fl)]:
        for bar, r in zip(bars, rows_set):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.5,
                    f'{r["cat_acc"]:.1f}%', ha='center', va='bottom', fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([NODE_LABELS[n] for n in NODE_NAMES], fontsize=9, rotation=12)
    ax.set_ylabel('AQI category accuracy (%)')
    ax.set_title('AQI Category Accuracy (Good / Moderate / Unhealthy / Very Unhealthy)',
                 fontweight='bold')
    ax.set_ylim(0, 105)
    ax.axhline(80, color='#888', lw=0.8, ls='--', label='80% reference')
    ax.legend(fontsize=9); ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, 'aqi_category_accuracy.png')
    plt.savefig(path, dpi=145, bbox_inches='tight'); plt.close()
    print(f"  ✅  aqi_category_accuracy.png")


def plot_horizon_degradation(node_rows: dict) -> None:
    """RMSE per horizon step for FedProx vs local, averaged across nodes."""
    fig, ax = plt.subplots(figsize=(9, 5))
    x = list(range(1, FORECAST_HORIZON + 1))

    for label, color, ls in [('local', '#AAAAAA', '--'), ('FedProx', '#2E7D32', '-')]:
        h_vals = []
        for h in range(1, FORECAST_HORIZON + 1):
            vals = [r[f'RMSE_h{h}'] for r in node_rows[label]]
            h_vals.append(np.mean(vals))
        ax.plot(x, h_vals, color=color, lw=2, ls=ls, marker='o', ms=6,
                label=f'{"Local LSTM" if label=="local" else "FedProx global"}')

    ax.set_xticks(x)
    ax.set_xticklabels([f'h+{h} (+{h*30}min)' for h in x])
    ax.set_ylabel('Avg RMSE (AQI, all nodes)')
    ax.set_title('Per-horizon RMSE: Local vs FedProx', fontweight='bold')
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, 'horizon_degradation.png')
    plt.savefig(path, dpi=145, bbox_inches='tight'); plt.close()
    print(f"  ✅  horizon_degradation.png")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("=" * 65)
    print("  Phase 5 – Final Evaluation")
    print("=" * 65)

    fed_model = load_federated_model()
    print(f"  FedProx global model loaded.")

    all_rows   = []
    node_rows  = {'local': [], 'FedProx': []}

    for node in NODE_NAMES:
        print(f"\n  ── {NODE_LABELS[node]}")
        data    = prepare_node(DATA_DIR, node, scaler_dir=SCALER_DIR)
        scaler  = data['scaler']
        X_te    = data['X_test']
        y_te    = data['y_test']

        # Local model
        local_model = load_local_model(node)
        y_pred_local = get_predictions(local_model, X_te)
        r_local = full_metrics(y_te, y_pred_local, scaler, f'{node}_local')
        all_rows.append(r_local)
        node_rows['local'].append(r_local)
        print(f"    Local LSTM  → RMSE={r_local['RMSE_avg']:.3f}  "
              f"R²={r_local['R2']:.4f}  CatAcc={r_local['cat_acc']}%")

        # FedProx model
        y_pred_fl = get_predictions(fed_model, X_te)
        r_fl = full_metrics(y_te, y_pred_fl, scaler, f'{node}_FedProx')
        all_rows.append(r_fl)
        node_rows['FedProx'].append(r_fl)
        pct = (r_local['RMSE_avg'] - r_fl['RMSE_avg']) / r_local['RMSE_avg'] * 100
        sign = '+' if pct >= 0 else ''
        print(f"    FedProx GL  → RMSE={r_fl['RMSE_avg']:.3f}  "
              f"R²={r_fl['R2']:.4f}  CatAcc={r_fl['cat_acc']}%  "
              f"({sign}{pct:.1f}% vs local)")

    # ── CSV ───────────────────────────────────────────────────────────────────
    df_out = pd.DataFrame(all_rows)
    csv_path = os.path.join(RESULTS_DIR, 'final_comparison_table.csv')
    df_out.to_csv(csv_path, index=False)
    print(f"\n  ✅  Saved CSV → {csv_path}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    print("\n  Generating plots …")
    plot_local_vs_federated(all_rows)
    plot_aqi_category_accuracy(all_rows)
    plot_horizon_degradation(node_rows)

    # ── Encryption stats ──────────────────────────────────────────────────────
    from phase5_final.encrypt_weights import WeightEncryptor
    enc   = WeightEncryptor()
    stats = enc.encryption_stats(fed_model.state_dict())

    enc_txt = "\n".join([f"  {k:25s}: {v}" for k, v in stats.items()])
    enc_path = os.path.join(RESULTS_DIR, 'encryption_report.txt')
    with open(enc_path, 'w') as f:
        f.write("AES-256 Weight Encryption Report\n")
        f.write("="*45 + "\n")
        f.write(enc_txt + "\n")
    print(f"  ✅  encryption_report.txt")

    # ── Grand summary ─────────────────────────────────────────────────────────
    avg_local_rmse = np.mean([r['RMSE_avg'] for r in node_rows['local']])
    avg_fl_rmse    = np.mean([r['RMSE_avg'] for r in node_rows['FedProx']])
    avg_local_r2   = np.mean([r['R2']       for r in node_rows['local']])
    avg_fl_r2      = np.mean([r['R2']       for r in node_rows['FedProx']])
    avg_local_cat  = np.mean([r['cat_acc']  for r in node_rows['local']])
    avg_fl_cat     = np.mean([r['cat_acc']  for r in node_rows['FedProx']])
    overall_imp    = (avg_local_rmse - avg_fl_rmse) / avg_local_rmse * 100

    summary = f"""
FEDERATED LEARNING AQI PREDICTION – FINAL RESULTS SUMMARY
============================================================
Project: Federated Learning Framework for Secure AQI Prediction
Model backbone: LSTM
FL Strategy: FedProx (μ=0.01)
Nodes: 4 (June / July / August / September 2025)
Forecast horizon: 4 steps = 2 hours ahead (30-min intervals)

OVERALL IMPROVEMENT (FedProx vs Local LSTM)
--------------------------------------------
  Avg RMSE    : {avg_local_rmse:.3f}  →  {avg_fl_rmse:.3f}  ({overall_imp:+.1f}%)
  Avg R²      : {avg_local_r2:.4f}  →  {avg_fl_r2:.4f}  ({(avg_fl_r2-avg_local_r2):+.4f})
  Avg CatAcc  : {avg_local_cat:.1f}%  →  {avg_fl_cat:.1f}%

PER-NODE BREAKDOWN
--------------------------------------------
"""
    for rl, rf in zip(node_rows['local'], node_rows['FedProx']):
        node  = rl['label'].replace('_local','')
        imp   = (rl['RMSE_avg'] - rf['RMSE_avg']) / rl['RMSE_avg'] * 100
        summary += (
            f"  {NODE_LABELS[node]:25s}\n"
            f"    Local  RMSE={rl['RMSE_avg']:.3f}  R²={rl['R2']:+.4f}  CatAcc={rl['cat_acc']}%\n"
            f"    FedProx RMSE={rf['RMSE_avg']:.3f}  R²={rf['R2']:+.4f}  CatAcc={rf['cat_acc']}%"
            f"  [{imp:+.1f}%]\n"
        )

    summary += f"""
ENCRYPTION (AES-256-CBC)
--------------------------------------------
  Algorithm     : {stats['algorithm']}
  Key derivation: {stats['key_derivation']}
  HMAC          : {stats['hmac']}
  Payload size  : {stats['plaintext_bytes']:,} bytes plain → {stats['encrypted_bytes']:,} bytes encrypted
  Overhead      : {stats['overhead_pct']}%

GAN AUGMENTATION
--------------------------------------------
  500 synthetic windows per node generated by recurrent GAN (GRU generator)
  Training data per node boosted from ~965 → ~1465 windows
"""
    summary_path = os.path.join(RESULTS_DIR, 'FULL_RESULTS_SUMMARY.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(summary)

    print("\n" + summary)
    print(f"  ✅  Full summary → {summary_path}")
    print(f"\n  ✅  Phase 5 evaluation complete!")
    print(f"  Next → python phase5_final/generate_report.py")
