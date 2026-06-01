"""
phase5_final/evaluate.py
────────────────────────────────────────────────────────────────────────────
Phase 5 – Final Model Evaluation

Loads the saved FedProx global model weights and runs a comprehensive
evaluation across all 4 nodes, producing:

  1. Per-node RMSE / MAE / R² (all horizons)
  2. Actual vs Predicted plots (all horizons overlaid)
  3. Residual distribution plots
  4. AQI category accuracy (Good / Moderate / Unhealthy)
  5. Cross-phase improvement summary (Local → Federated)
  6. Encryption overhead benchmark

Run from project root:
    python phase5_final/evaluate.py

Outputs → results/final_evaluation/
    final_metrics.csv
    01_actual_vs_predicted.png
    02_residuals.png
    03_aqi_category_accuracy.png
    04_cross_phase_summary.png
    05_encryption_benchmark.png
    encryption_stats.csv
"""

import os, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..'))
sys.path.insert(0, _HERE)

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import mean_absolute_error, r2_score

from utils.preprocessing import (
    prepare_node, NODE_FILES, NODE_LABELS,
    N_FEATURES, SEQ_LEN, FORECAST_HORIZON, inverse_aqi,
)
from phase3_local_models.models  import build_model
from phase3_local_models.dataset import AQIDataset
from torch.utils.data import DataLoader
from encryption import WeightEncryptor

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR    = os.path.join(_HERE, '..', 'data', 'raw')
SCALER_DIR  = os.path.join(_HERE, '..', 'data', 'scalers')
CKPT_DIR    = os.path.join(_HERE, '..', 'results', 'federated', 'checkpoints')
RESULTS_DIR = os.path.join(_HERE, '..', 'results', 'final_evaluation')
os.makedirs(RESULTS_DIR, exist_ok=True)

MODEL_NAME     = 'LSTM'
FL_STRATEGY    = 'FedProx'
NODE_NAMES     = list(NODE_FILES.keys())
NODE_COLORS    = ['#1565C0', '#2E7D32', '#E65100', '#6A1B9A']
HORIZON_LABELS = [f'h+{h} (+{h*30}min)' for h in range(1, FORECAST_HORIZON + 1)]
DEVICE         = torch.device('cpu')

# Phase-3 LSTM baseline for comparison
LOCAL_RMSE = {
    'node1_june' : 28.7954, 'node2_july' : 25.0171,
    'node3_aug'  : 18.506,  'node4_sept' : 62.4525,
}
LOCAL_R2 = {
    'node1_june' : -0.0156, 'node2_july' : 0.6208,
    'node3_aug'  :  0.7075, 'node4_sept' : -0.0599,
}

plt.rcParams.update({
    'font.family'     : 'DejaVu Sans',
    'axes.spines.top' : False,
    'axes.spines.right': False,
    'figure.dpi'      : 120,
})

# ── AQI category boundaries (India CPCB standard) ─────────────────────────────
AQI_CATEGORIES = [
    (0,   50,  'Good',          '#2E7D32'),
    (51,  100, 'Satisfactory',  '#8BC34A'),
    (101, 200, 'Moderate',      '#F9A825'),
    (201, 300, 'Poor',          '#E65100'),
    (301, 400, 'Very Poor',     '#C62828'),
    (401, 500, 'Severe',        '#6A1B9A'),
]

def aqi_category(val: float) -> str:
    for lo, hi, name, _ in AQI_CATEGORIES:
        if lo <= val <= hi:
            return name
    return 'Severe'


# ─────────────────────────────────────────────────────────────────────────────
# Load global model
# ─────────────────────────────────────────────────────────────────────────────

def load_global_model():
    ckpt_path = os.path.join(CKPT_DIR, f'global_{FL_STRATEGY}.pt')
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}\n"
            f"Run phase4_federated/train_federated.py first."
        )
    state_dict = torch.load(ckpt_path, map_location='cpu')
    model      = build_model(MODEL_NAME, N_FEATURES, FORECAST_HORIZON, SEQ_LEN)
    model.load_state_dict(state_dict)
    model.eval()
    return model, state_dict


# ─────────────────────────────────────────────────────────────────────────────
# Inference helpers
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict_node(model, node_data: dict) -> tuple[np.ndarray, np.ndarray]:
    """Run inference on a node's test set. Returns (y_true_scaled, y_pred_scaled)."""
    loader = DataLoader(
        AQIDataset(node_data['X_test'], node_data['y_test']),
        batch_size=64, shuffle=False, num_workers=0,
    )
    preds, trues = [], []
    for X_b, y_b in loader:
        preds.append(model(X_b).numpy())
        trues.append(y_b.numpy())
    return np.concatenate(trues), np.concatenate(preds)


def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))


def full_metrics(y_true_sc, y_pred_sc, scaler, node) -> dict:
    row = {'node': node}
    all_t, all_p = [], []
    for h in range(FORECAST_HORIZON):
        t = inverse_aqi(y_true_sc[:, h], scaler)
        p = inverse_aqi(y_pred_sc[:, h], scaler)
        row[f'RMSE_h{h+1}'] = round(rmse(t, p), 4)
        row[f'MAE_h{h+1}']  = round(float(mean_absolute_error(t, p)), 4)
        all_t.append(t); all_p.append(p)
    t_all, p_all = np.concatenate(all_t), np.concatenate(all_p)
    row['RMSE_avg'] = round(rmse(t_all, p_all), 4)
    row['MAE_avg']  = round(float(mean_absolute_error(t_all, p_all)), 4)
    row['R2']       = round(float(r2_score(t_all, p_all)), 4)
    return row


# ─────────────────────────────────────────────────────────────────────────────
# Plot 1 – Actual vs Predicted (all nodes, all horizons)
# ─────────────────────────────────────────────────────────────────────────────

def plot_actual_vs_predicted(all_data: dict):
    fig, axes = plt.subplots(4, FORECAST_HORIZON,
                              figsize=(16, 14), sharex=False)
    N_SHOW = 120

    for row_i, node in enumerate(NODE_NAMES):
        d = all_data[node]
        for col_i in range(FORECAST_HORIZON):
            ax    = axes[row_i, col_i]
            true  = inverse_aqi(d['y_true'][:N_SHOW, col_i], d['scaler'])
            pred  = inverse_aqi(d['y_pred'][:N_SHOW, col_i], d['scaler'])
            ax.plot(true, color='#333333', lw=1.2, label='Actual', alpha=0.85)
            ax.plot(pred, color=NODE_COLORS[row_i],
                    lw=1.0, ls='--', alpha=0.8, label='Predicted')
            ax.set_title(f'{HORIZON_LABELS[col_i]}', fontsize=8.5, fontweight='bold')
            if col_i == 0:
                ax.set_ylabel(NODE_LABELS[node].split('–')[1].strip(),
                              fontsize=8.5)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.2)
            if row_i == 0 and col_i == FORECAST_HORIZON - 1:
                ax.legend(fontsize=7, loc='upper right')

    plt.suptitle(
        f'Actual vs Predicted AQI – {FL_STRATEGY} Global Model\n'
        f'(first {N_SHOW} test samples per node)',
        fontsize=12, fontweight='bold'
    )
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, '01_actual_vs_predicted.png')
    plt.savefig(path, dpi=140, bbox_inches='tight')
    plt.close()
    print(f"  ✅  01_actual_vs_predicted.png")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 2 – Residuals
# ─────────────────────────────────────────────────────────────────────────────

def plot_residuals(all_data: dict):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, node, color in zip(axes.flatten(), NODE_NAMES, NODE_COLORS):
        d = all_data[node]
        residuals = []
        for h in range(FORECAST_HORIZON):
            t = inverse_aqi(d['y_true'][:, h], d['scaler'])
            p = inverse_aqi(d['y_pred'][:, h], d['scaler'])
            residuals.extend((t - p).tolist())
        residuals = np.array(residuals)
        ax.hist(residuals, bins=50, color=color, alpha=0.75, edgecolor='white', lw=0.3)
        ax.axvline(0,             color='#333', lw=1.4, ls='-')
        ax.axvline(np.mean(residuals), color='red', lw=1.2, ls='--',
                   label=f'Mean bias: {np.mean(residuals):.2f}')
        ax.set_title(NODE_LABELS[node], fontsize=11, fontweight='bold')
        ax.set_xlabel('Residual (Actual − Predicted AQI)')
        ax.set_ylabel('Count')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    plt.suptitle('Residual Distribution – All Nodes (All Horizons Combined)',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, '02_residuals.png')
    plt.savefig(path, dpi=140, bbox_inches='tight')
    plt.close()
    print(f"  ✅  02_residuals.png")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 3 – AQI Category Accuracy
# ─────────────────────────────────────────────────────────────────────────────

def plot_category_accuracy(all_data: dict):
    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    for ax, node, color in zip(axes, NODE_NAMES, NODE_COLORS):
        d = all_data[node]
        # Use h+1 horizon for category accuracy
        true = inverse_aqi(d['y_true'][:, 0], d['scaler'])
        pred = inverse_aqi(d['y_pred'][:, 0], d['scaler'])

        cats = sorted(set([aqi_category(v) for v in true] +
                          [aqi_category(v) for v in pred]))
        cat_order = ['Good','Satisfactory','Moderate','Poor','Very Poor','Severe']
        cats = [c for c in cat_order if c in cats]

        true_cats  = [aqi_category(v) for v in true]
        pred_cats  = [aqi_category(v) for v in pred]
        accuracies = []
        for cat in cats:
            mask = np.array([c == cat for c in true_cats])
            if mask.sum() == 0:
                accuracies.append(0.0)
                continue
            correct = sum(p == cat for t, p in zip(true_cats, pred_cats) if t == cat)
            accuracies.append(correct / mask.sum() * 100)

        bar_colors = [c for _, _, name, c in AQI_CATEGORIES if name in cats]
        bars = ax.bar(cats, accuracies, color=bar_colors, alpha=0.82,
                      edgecolor='white', linewidth=0.5)
        for bar, v in zip(bars, accuracies):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.5,
                    f'{v:.0f}%', ha='center', va='bottom', fontsize=8)

        ax.set_title(NODE_LABELS[node].split('–')[1].strip(),
                     fontsize=10, fontweight='bold')
        ax.set_ylabel('Category Accuracy (%)')
        ax.set_ylim(0, 110)
        ax.tick_params(axis='x', rotation=30, labelsize=7.5)
        ax.grid(axis='y', alpha=0.25)

    plt.suptitle('AQI Category Classification Accuracy (h+1, CPCB scale)',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, '03_aqi_category_accuracy.png')
    plt.savefig(path, dpi=140, bbox_inches='tight')
    plt.close()
    print(f"  ✅  03_aqi_category_accuracy.png")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 4 – Cross-phase summary (Local → Federated improvement)
# ─────────────────────────────────────────────────────────────────────────────

def plot_cross_phase_summary(metrics_rows: list):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(NODE_NAMES))
    w = 0.35
    labels_short = ['Jun','Jul','Aug','Sep']

    # RMSE comparison
    ax = axes[0]
    local_rmse = [LOCAL_RMSE[n] for n in NODE_NAMES]
    fl_rmse    = [next(r['RMSE_avg'] for r in metrics_rows if r['node'] == n)
                  for n in NODE_NAMES]
    ax.bar(x - w/2, local_rmse, w, label='Local LSTM',      color='#90A4AE', alpha=0.9)
    ax.bar(x + w/2, fl_rmse,    w, label=f'{FL_STRATEGY}',  color='#2E7D32', alpha=0.9)
    for i, (lo, fl) in enumerate(zip(local_rmse, fl_rmse)):
        imp = (lo - fl) / lo * 100
        ax.text(i + w/2, fl + 0.5, f'{imp:+.0f}%',
                ha='center', va='bottom', fontsize=8,
                color='#2E7D32' if imp >= 0 else '#C62828', fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels(labels_short)
    ax.set_ylabel('RMSE (AQI)'); ax.set_title('RMSE: Local vs Federated',
                                               fontweight='bold', fontsize=11)
    ax.legend(fontsize=9); ax.grid(axis='y', alpha=0.3)

    # R² comparison
    ax = axes[1]
    local_r2 = [LOCAL_R2[n] for n in NODE_NAMES]
    fl_r2    = [next(r['R2'] for r in metrics_rows if r['node'] == n)
                for n in NODE_NAMES]
    ax.bar(x - w/2, local_r2, w, label='Local LSTM',    color='#90A4AE', alpha=0.9)
    ax.bar(x + w/2, fl_r2,    w, label=f'{FL_STRATEGY}', color='#2E7D32', alpha=0.9)
    ax.axhline(0, color='#888', lw=0.8, ls='--')
    ax.set_xticks(x); ax.set_xticklabels(labels_short)
    ax.set_ylabel('R²'); ax.set_title('R²: Local vs Federated',
                                       fontweight='bold', fontsize=11)
    ax.legend(fontsize=9); ax.grid(axis='y', alpha=0.3)

    plt.suptitle(f'Cross-Phase Improvement Summary (LSTM → {FL_STRATEGY})',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, '04_cross_phase_summary.png')
    plt.savefig(path, dpi=140, bbox_inches='tight')
    plt.close()
    print(f"  ✅  04_cross_phase_summary.png")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 5 – Encryption benchmark bar chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_encryption_benchmark(stats: dict):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    labels = ['Encrypt', 'Decrypt']

    # Latency
    ax = axes[0]
    ax.bar(labels,
           [stats['avg_encrypt_ms'], stats['avg_decrypt_ms']],
           color=['#1565C0', '#2E7D32'], alpha=0.85, width=0.4)
    ax.set_ylabel('Time (ms)'); ax.set_title('Avg latency', fontweight='bold')
    ax.grid(axis='y', alpha=0.3)

    # Payload sizes
    ax = axes[1]
    ax.bar(['Plaintext', 'Ciphertext'],
           [stats['plaintext_kb'], stats['ciphertext_kb']],
           color=['#90A4AE', '#E65100'], alpha=0.85, width=0.4)
    ax.set_ylabel('Size (KB)'); ax.set_title('Payload size', fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    for bar, v in zip(ax.patches, [stats['plaintext_kb'], stats['ciphertext_kb']]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'{v:.1f} KB', ha='center', va='bottom', fontsize=9)

    # Overhead text card
    ax = axes[2]
    ax.axis('off')
    lines = [
        f"Algorithm: {stats['algorithm']}",
        f"Key size : {stats['key_bits']} bits",
        f"Overhead : {stats['overhead_pct']}%",
        f"Encrypt  : {stats['avg_encrypt_ms']} ms",
        f"Decrypt  : {stats['avg_decrypt_ms']} ms",
        f"Integrity: HMAC-SHA256",
    ]
    ax.text(0.1, 0.9, '\n'.join(lines),
            transform=ax.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='#F5F5F5', alpha=0.7))

    plt.suptitle('AES-256-CBC Weight Encryption Overhead',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, '05_encryption_benchmark.png')
    plt.savefig(path, dpi=140, bbox_inches='tight')
    plt.close()
    print(f"  ✅  05_encryption_benchmark.png")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("=" * 65)
    print(f"  Phase 5 – Final Evaluation ({FL_STRATEGY} + {MODEL_NAME})")
    print("=" * 65)

    # ── Load model ────────────────────────────────────────────────────────────
    print("\n  Loading global model …")
    model, state_dict = load_global_model()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model: {MODEL_NAME}  |  Parameters: {n_params:,}")

    # ── Encryption benchmark ──────────────────────────────────────────────────
    print("\n  Running encryption benchmark …")
    encryptor = WeightEncryptor()
    print(f"  {encryptor}")

    # Round-trip verification
    blob    = encryptor.encrypt_weights(state_dict)
    restored = encryptor.decrypt_weights(blob)
    match = all(torch.allclose(state_dict[k].float(), restored[k].float())
                for k in state_dict)
    print(f"  Round-trip integrity check: {'✅ PASSED' if match else '❌ FAILED'}")

    enc_stats = encryptor.benchmark(state_dict, n_trials=20)
    print(f"  Algorithm   : {enc_stats['algorithm']}")
    print(f"  Plaintext   : {enc_stats['plaintext_kb']} KB")
    print(f"  Ciphertext  : {enc_stats['ciphertext_kb']} KB  "
          f"(+{enc_stats['overhead_pct']}% overhead)")
    print(f"  Avg encrypt : {enc_stats['avg_encrypt_ms']} ms")
    print(f"  Avg decrypt : {enc_stats['avg_decrypt_ms']} ms")

    pd.DataFrame([enc_stats]).to_csv(
        os.path.join(RESULTS_DIR, 'encryption_stats.csv'), index=False
    )

    # ── Run inference on all nodes ────────────────────────────────────────────
    print("\n  Running inference on all nodes …")
    all_data    = {}
    metrics_rows = []

    for node in NODE_NAMES:
        nd     = prepare_node(DATA_DIR, node, scaler_dir=SCALER_DIR)
        y_true, y_pred = predict_node(model, nd)
        m      = full_metrics(y_true, y_pred, nd['scaler'], node)
        imp    = (LOCAL_RMSE[node] - m['RMSE_avg']) / LOCAL_RMSE[node] * 100
        m['improvement_pct'] = round(imp, 2)

        all_data[node] = {
            'y_true' : y_true,
            'y_pred' : y_pred,
            'scaler' : nd['scaler'],
        }
        metrics_rows.append(m)
        sign = '+' if imp >= 0 else ''
        print(f"  {NODE_LABELS[node]:25s}  "
              f"RMSE={m['RMSE_avg']:6.3f}  "
              f"R²={m['R2']:+.4f}  "
              f"vs local: {sign}{imp:.1f}%")

    # ── Save metrics CSV ──────────────────────────────────────────────────────
    df = pd.DataFrame(metrics_rows)
    df.to_csv(os.path.join(RESULTS_DIR, 'final_metrics.csv'), index=False)
    print(f"\n  ✅  final_metrics.csv saved")

    # ── Generate plots ────────────────────────────────────────────────────────
    print("\n  Generating plots …")
    plot_actual_vs_predicted(all_data)
    plot_residuals(all_data)
    plot_category_accuracy(all_data)
    plot_cross_phase_summary(metrics_rows)
    plot_encryption_benchmark(enc_stats)

    # ── Final summary ──────────────────────────────────────────────────────────
    avg_rmse = np.mean([r['RMSE_avg'] for r in metrics_rows])
    avg_r2   = np.mean([r['R2']       for r in metrics_rows])
    avg_imp  = np.mean([r['improvement_pct'] for r in metrics_rows])

    print("\n" + "=" * 65)
    print("  FINAL SYSTEM SUMMARY")
    print("=" * 65)
    print(f"  Model        : {MODEL_NAME} (federated via {FL_STRATEGY})")
    print(f"  Nodes        : 4 IoT sensors (June–Sept 2025)")
    print(f"  Avg RMSE     : {avg_rmse:.3f} AQI units")
    print(f"  Avg R²       : {avg_r2:.4f}")
    print(f"  Avg FL gain  : {avg_imp:+.1f}% vs local training")
    print(f"  Encryption   : {enc_stats['algorithm']}  "
          f"({enc_stats['avg_encrypt_ms']} ms / call)")
    print("=" * 65)
    print(f"\n  ✅  All outputs → results/final_evaluation/")
    print("  ▶   Next: python phase5_final/report_generator.py")
