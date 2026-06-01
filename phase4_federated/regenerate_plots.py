import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..'))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from utils.preprocessing import NODE_FILES, NODE_LABELS

# ── Paths ─────────────────────────────────────────────────────────────────────
RESULTS_DIR = os.path.join(_HERE, '..', 'results', 'federated')
CSV_PATH    = os.path.join(RESULTS_DIR, 'fl_metrics_summary.csv')

NODE_NAMES  = list(NODE_FILES.keys())
FORECAST_HORIZON = 4

COLORS = {
    'FedAvg'  : '#1565C0',
    'FedProx' : '#2E7D32',
    'FedAdam' : '#C62828',
}
NODE_COLORS = ['#1565C0', '#2E7D32', '#E65100', '#6A1B9A']

LSTM_BASELINE_RMSE = {
    'node1_june' : 28.7954,
    'node2_july' : 25.0171,
    'node3_aug'  : 18.506,
    'node4_sept' : 62.4525,
}

plt.rcParams.update({
    'font.family'       : 'DejaVu Sans',
    'axes.spines.top'   : False,
    'axes.spines.right' : False,
    'figure.dpi'        : 120,
})


# ─────────────────────────────────────────────────────────────────────────────
# Load data
# ─────────────────────────────────────────────────────────────────────────────
print(f"Reading → {CSV_PATH}")
df = pd.read_csv(CSV_PATH)
strategies = df['strategy'].unique().tolist()
print(f"  Strategies found : {strategies}")
print(f"  Nodes found      : {df['node'].unique().tolist()}")
print(f"  Rows             : {len(df)}")


def get_metric(strategy, node, col):
    row = df[(df['strategy'] == strategy) & (df['node'] == node)]
    return float(row[col].values[0])


# ─────────────────────────────────────────────────────────────────────────────
# Plot 1 – Final RMSE comparison (grouped bar chart, fixed borderRadius bug)
# ─────────────────────────────────────────────────────────────────────────────
def plot_final_rmse():
    x      = np.arange(len(NODE_NAMES))
    n_s    = len(strategies)
    width  = 0.22
    offsets = np.linspace(-(n_s - 1) * width / 2, (n_s - 1) * width / 2, n_s)

    fig, ax = plt.subplots(figsize=(13, 6))

    for offset, sname in zip(offsets, strategies):
        rmse_vals = [get_metric(sname, n, 'RMSE_avg') for n in NODE_NAMES]
        bars = ax.bar(
            x + offset, rmse_vals, width * 0.92,
            label=sname,
            color=COLORS.get(sname, '#888888'),
            alpha=0.82,
            edgecolor='white',
            linewidth=0.5,
            # ← borderRadius removed (not a valid matplotlib kwarg)
        )
        for bar, v in zip(bars, rmse_vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.4,
                f'{v:.1f}',
                ha='center', va='bottom', fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([NODE_LABELS[n] for n in NODE_NAMES], fontsize=9)
    ax.set_ylabel('Final RMSE (AQI)', fontsize=11)
    ax.set_title('Final RMSE per Strategy per Node', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, 'final_rmse_comparison.png')
    plt.savefig(path, dpi=145, bbox_inches='tight')
    plt.close()
    print(f"  ✅  final_rmse_comparison.png")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 2 – Node improvement vs LSTM local baseline
# ─────────────────────────────────────────────────────────────────────────────
def plot_node_improvement():
    best_strategy = min(
        strategies,
        key=lambda s: np.mean([get_metric(s, n, 'RMSE_avg') for n in NODE_NAMES])
    )

    improvements = []
    for n in NODE_NAMES:
        fl_rmse    = get_metric(best_strategy, n, 'RMSE_avg')
        local_rmse = LSTM_BASELINE_RMSE[n]
        improvements.append((local_rmse - fl_rmse) / local_rmse * 100)

    fig, ax = plt.subplots(figsize=(9, 5))
    bar_colors = ['#2E7D32' if v >= 0 else '#C62828' for v in improvements]
    bars = ax.bar(
        [NODE_LABELS[n] for n in NODE_NAMES],
        improvements,
        color=bar_colors, alpha=0.82, edgecolor='white', linewidth=0.5,
    )
    for bar, v in zip(bars, improvements):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (0.5 if v >= 0 else -1.8),
            f'{v:+.1f}%',
            ha='center', va='bottom', fontsize=9,
            color='#2E7D32' if v >= 0 else '#C62828', fontweight='bold',
        )

    ax.axhline(0, color='#888', linewidth=0.8, linestyle='--')
    ax.set_ylabel('RMSE improvement vs LSTM local (%)')
    ax.set_title(
        f'Federated vs Local Training ({best_strategy})',
        fontsize=12, fontweight='bold'
    )
    ax.grid(axis='y', alpha=0.25)
    plt.xticks(rotation=15, fontsize=9)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, 'node_improvement.png')
    plt.savefig(path, dpi=145, bbox_inches='tight')
    plt.close()
    print(f"  ✅  node_improvement.png  (best strategy: {best_strategy})")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 3 – Per-horizon RMSE (h+1 … h+4) for each strategy
# ─────────────────────────────────────────────────────────────────────────────
def plot_horizon_rmse():
    fig, ax = plt.subplots(figsize=(9, 5))

    for sname in strategies:
        h_rmse = []
        for h in range(1, FORECAST_HORIZON + 1):
            col = f'RMSE_h{h}'
            if col in df.columns:
                node_vals = [get_metric(sname, n, col) for n in NODE_NAMES]
                h_rmse.append(np.mean(node_vals))
        if h_rmse:
            x = list(range(1, len(h_rmse) + 1))
            ax.plot(x, h_rmse,
                    label=sname, color=COLORS.get(sname, '#888'),
                    marker='o', ms=6, lw=2)

    ax.set_xticks(range(1, FORECAST_HORIZON + 1))
    ax.set_xticklabels([f'h+{h} (+{h*30}min)' for h in range(1, FORECAST_HORIZON+1)])
    ax.set_ylabel('Avg RMSE (AQI, all nodes)')
    ax.set_title('Per-horizon RMSE – Federated Strategies', fontweight='bold', fontsize=12)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, 'horizon_rmse_fl.png')
    plt.savefig(path, dpi=145, bbox_inches='tight')
    plt.close()
    print(f"  ✅  horizon_rmse_fl.png")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 4 – R² comparison heatmap
# ─────────────────────────────────────────────────────────────────────────────
def plot_r2_heatmap():
    import matplotlib.colors as mcolors

    r2_matrix = np.array([
        [get_metric(s, n, 'R2') for n in NODE_NAMES]
        for s in strategies
    ])

    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(r2_matrix, cmap='RdYlGn', vmin=-0.5, vmax=1.0, aspect='auto')
    plt.colorbar(im, ax=ax, label='R²', fraction=0.03, pad=0.04)

    ax.set_xticks(range(len(NODE_NAMES)))
    ax.set_xticklabels([NODE_LABELS[n] for n in NODE_NAMES], fontsize=9, rotation=15)
    ax.set_yticks(range(len(strategies)))
    ax.set_yticklabels(strategies, fontsize=10)
    ax.set_title('R² Heatmap – Strategies × Nodes', fontsize=12, fontweight='bold')

    for i, s in enumerate(strategies):
        for j, n in enumerate(NODE_NAMES):
            val = get_metric(s, n, 'R2')
            color = 'white' if abs(val) > 0.4 else '#333'
            ax.text(j, i, f'{val:.3f}', ha='center', va='center',
                    fontsize=9, color=color, fontweight='bold')

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, 'r2_heatmap.png')
    plt.savefig(path, dpi=145, bbox_inches='tight')
    plt.close()
    print(f"  ✅  r2_heatmap.png")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 5 – Strategy ranking summary bar
# ─────────────────────────────────────────────────────────────────────────────
def plot_strategy_ranking():
    avg_rmse = {
        s: np.mean([get_metric(s, n, 'RMSE_avg') for n in NODE_NAMES])
        for s in strategies
    }
    avg_r2 = {
        s: np.mean([get_metric(s, n, 'R2') for n in NODE_NAMES])
        for s in strategies
    }
    avg_mae = {
        s: np.mean([get_metric(s, n, 'MAE_avg') for n in NODE_NAMES])
        for s in strategies
    }

    sorted_s = sorted(strategies, key=lambda s: avg_rmse[s])

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    metrics  = [avg_rmse, avg_mae, avg_r2]
    titles   = ['Avg RMSE (↓ better)', 'Avg MAE (↓ better)', 'Avg R² (↑ better)']
    is_lower = [True, True, False]

    for ax, metric, title, lower in zip(axes, metrics, titles, is_lower):
        vals   = [metric[s] for s in sorted_s]
        colors = [COLORS.get(s, '#888') for s in sorted_s]
        bars   = ax.bar(sorted_s, vals, color=colors, alpha=0.82,
                        edgecolor='white', linewidth=0.5)

        best_idx = np.argmin(vals) if lower else np.argmax(vals)
        bars[best_idx].set_edgecolor('gold')
        bars[best_idx].set_linewidth(2.5)

        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 1.01,
                f'{v:.3f}', ha='center', va='bottom', fontsize=9,
            )
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        ax.tick_params(axis='x', rotation=10)

    plt.suptitle('Strategy Ranking Summary', fontsize=13, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, 'strategy_ranking.png')
    plt.savefig(path, dpi=145, bbox_inches='tight')
    plt.close()
    print(f"  ✅  strategy_ranking.png")


# ─────────────────────────────────────────────────────────────────────────────
# Print ranking to console as well
# ─────────────────────────────────────────────────────────────────────────────
def print_ranking():
    print("\n" + "="*60)
    print("  STRATEGY RANKING")
    print("="*60)
    ranking = sorted(
        strategies,
        key=lambda s: np.mean([get_metric(s, n, 'RMSE_avg') for n in NODE_NAMES])
    )
    for rank, s in enumerate(ranking, 1):
        avg_r  = np.mean([get_metric(s, n, 'RMSE_avg') for n in NODE_NAMES])
        avg_r2 = np.mean([get_metric(s, n, 'R2')       for n in NODE_NAMES])
        avg_m  = np.mean([get_metric(s, n, 'MAE_avg')  for n in NODE_NAMES])
        print(f"  {rank}. {s:10s}  RMSE={avg_r:.3f}  MAE={avg_m:.3f}  R²={avg_r2:.4f}")

    best = ranking[0]
    print(f"\n  🏆  Best strategy: {best}")
    print("\n  Per-node breakdown for best strategy:")
    for n in NODE_NAMES:
        r  = get_metric(best, n, 'RMSE_avg')
        r2 = get_metric(best, n, 'R2')
        imp = get_metric(best, n, 'improvement_pct') if 'improvement_pct' in df.columns else 0
        print(f"    {NODE_LABELS[n]:25s}  RMSE={r:6.2f}  R²={r2:+.4f}  "
              f"vs local: {imp:+.1f}%")
    print("="*60)


# ─────────────────────────────────────────────────────────────────────────────
# Run all
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\nGenerating plots from saved CSV …\n")
    plot_final_rmse()
    plot_node_improvement()
    plot_horizon_rmse()
    plot_r2_heatmap()
    plot_strategy_ranking()
    print_ranking()
    print(f"\n✅  All plots saved → results/federated/")
    print("    Send the ranking table above to Claude to get Phase 5!")