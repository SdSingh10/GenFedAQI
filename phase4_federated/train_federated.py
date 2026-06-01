"""
phase4_federated/train_federated.py
────────────────────────────────────────────────────────────────────────────
Phase 4 – Federated Learning Strategy Comparison

Runs three FL strategies (FedAvg, FedProx, FedAdam) for N_ROUNDS rounds,
each round involving all 4 nodes.  Evaluates the global model on every
node's test set after each round.

Run from project root:
    python phase4_federated/train_federated.py

Outputs → results/federated/
    fl_metrics_summary.csv        ← report this to Claude for Phase 5!
    fl_best_strategy.txt          ← quick text summary
    convergence_curves.png        ← loss vs round per strategy
    final_rmse_comparison.png     ← bar chart: strategies × nodes
    node_improvement.png          ← how much federated helped vs local
    per_round_node_rmse.png       ← per-node RMSE every 5 rounds
    checkpoints/global_<strategy>.pt
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..'))
sys.path.insert(0, _HERE)

import copy
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import mean_absolute_error, r2_score
from tqdm import tqdm

from utils.preprocessing import (
    prepare_node, NODE_FILES, NODE_LABELS,
    N_FEATURES, SEQ_LEN, FORECAST_HORIZON,
    inverse_aqi,
)
from phase3_local_models.models import build_model, count_parameters
from strategies import build_strategies, FedProx
from client     import FederatedClient, MODEL_NAME

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR    = os.path.join(_HERE, '..', 'data', 'raw')
AUG_DIR     = os.path.join(_HERE, '..', 'data', 'augmented')
SCALER_DIR  = os.path.join(_HERE, '..', 'data', 'scalers')
RESULTS_DIR = os.path.join(_HERE, '..', 'results', 'federated')
CKPT_DIR    = os.path.join(RESULTS_DIR, 'checkpoints')

for d in (RESULTS_DIR, CKPT_DIR, SCALER_DIR):
    os.makedirs(d, exist_ok=True)

# ── FL hyper-parameters ────────────────────────────────────────────────────────
N_ROUNDS        = 50      # federated communication rounds
DEVICE          = torch.device('cpu')

# Phase-3 local baseline RMSE per node (for improvement comparison)
LOCAL_BEST_RMSE = {
    'node1_june' : 28.7954,   # LSTM won June
    'node2_july' : 24.0808,   # GRU won July — but we use LSTM in FL
    'node3_aug'  : 17.8395,   # BiLSTM won Aug
    'node4_sept' : 59.3764,   # Transformer won Sept
}
# LSTM baseline specifically (same model as FL backbone) for fair comparison
LSTM_BASELINE_RMSE = {
    'node1_june' : 28.7954,
    'node2_july' : 25.0171,
    'node3_aug'  : 18.506,
    'node4_sept' : 62.4525,
}

NODE_NAMES = list(NODE_FILES.keys())
COLORS     = {
    'FedAvg'  : '#1565C0',
    'FedProx' : '#2E7D32',
    'FedAdam' : '#C62828',
}
NODE_COLORS = ['#1565C0', '#2E7D32', '#E65100', '#6A1B9A']

plt.rcParams.update({
    'font.family'       : 'DejaVu Sans',
    'axes.spines.top'   : False,
    'axes.spines.right' : False,
})


# ─────────────────────────────────────────────────────────────────────────────
# Metrics helpers
# ─────────────────────────────────────────────────────────────────────────────

def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def compute_test_metrics(client: FederatedClient, weights: dict) -> dict:
    """Evaluate global model weights on one client's test set."""
    result = client.evaluate(weights)
    y_true = result['y_true']  # scaled (N, FORECAST_HORIZON)
    y_pred = result['y_pred']

    scaler  = client.scaler
    metrics = {}
    all_t, all_p = [], []

    for h in range(FORECAST_HORIZON):
        t = inverse_aqi(y_true[:, h], scaler)
        p = inverse_aqi(y_pred[:, h], scaler)
        metrics[f'RMSE_h{h+1}'] = round(rmse(t, p), 4)
        metrics[f'MAE_h{h+1}']  = round(float(mean_absolute_error(t, p)), 4)
        all_t.append(t); all_p.append(p)

    t_all = np.concatenate(all_t)
    p_all = np.concatenate(all_p)
    metrics['RMSE_avg'] = round(rmse(t_all, p_all), 4)
    metrics['MAE_avg']  = round(float(mean_absolute_error(t_all, p_all)), 4)
    metrics['R2']       = round(float(r2_score(t_all, p_all)), 4)
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Federated training loop
# ─────────────────────────────────────────────────────────────────────────────

def run_strategy(
    strategy,
    clients: list[FederatedClient],
    global_init: dict,
) -> dict:
    """
    Run N_ROUNDS of federated training with a given strategy.

    Returns a result dict containing:
        global_weights_final : final global state_dict
        round_losses         : list of (avg_local_loss) per round
        per_node_rmse        : {node_name → [rmse per round]}
        avg_rmse             : [avg RMSE across nodes per round]
        final_metrics        : {node_name → metrics_dict}
    """
    strategy_name = strategy.name

    # Reset FedAdam moments so runs are independent
    if hasattr(strategy, 'reset'):
        strategy.reset()

    global_weights = copy.deepcopy(global_init)

    round_losses   = []
    per_node_rmse  = {n: [] for n in NODE_NAMES}
    avg_rmse_hist  = []

    bar = tqdm(range(1, N_ROUNDS + 1),
               desc=f'  {strategy_name:8s}', ncols=72, leave=False)

    for rnd in bar:
        local_weights_list = []
        local_sizes        = []
        round_loss         = 0.0

        # ── Each client trains locally ─────────────────────────────────────
        for client in clients:
            w, loss = client.local_train(global_weights)
            local_weights_list.append(w)
            local_sizes.append(client.n_train)
            round_loss += loss

        round_losses.append(round_loss / len(clients))

        # ── Server aggregates ──────────────────────────────────────────────
        global_weights = strategy(
            global_weights, local_weights_list, local_sizes
        )

        # ── Track RMSE every round ─────────────────────────────────────────
        round_rmse = []
        for client in clients:
            m = compute_test_metrics(client, global_weights)
            per_node_rmse[client.node_name].append(m['RMSE_avg'])
            round_rmse.append(m['RMSE_avg'])

        avg_r = float(np.mean(round_rmse))
        avg_rmse_hist.append(avg_r)
        bar.set_postfix({'avg_RMSE': f'{avg_r:.2f}'})

    # ── Final per-node metrics ─────────────────────────────────────────────
    final_metrics = {}
    for client in clients:
        final_metrics[client.node_name] = compute_test_metrics(
            client, global_weights
        )

    return {
        'global_weights'  : global_weights,
        'round_losses'    : round_losses,
        'per_node_rmse'   : per_node_rmse,
        'avg_rmse_hist'   : avg_rmse_hist,
        'final_metrics'   : final_metrics,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_convergence(all_results: dict) -> None:
    """Loss curves and avg RMSE curves per strategy."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for strategy_name, res in all_results.items():
        c = COLORS[strategy_name]
        axes[0].plot(res['round_losses'], color=c, lw=1.8, label=strategy_name)
        axes[1].plot(res['avg_rmse_hist'], color=c, lw=1.8, label=strategy_name)

    axes[0].set_title('Avg local training loss per round',
                       fontweight='bold', fontsize=11)
    axes[0].set_xlabel('Round'); axes[0].set_ylabel('MSE Loss')
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].set_title('Avg RMSE (all nodes) per round',
                       fontweight='bold', fontsize=11)
    axes[1].set_xlabel('Round'); axes[1].set_ylabel('RMSE (AQI)')
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.suptitle('Federated Learning Convergence', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'convergence_curves.png'),
                dpi=145, bbox_inches='tight')
    plt.close()


def plot_final_rmse(all_results: dict) -> None:
    """Grouped bar chart: strategies × nodes, final RMSE."""
    strategy_names = list(all_results.keys())
    x = np.arange(len(NODE_NAMES))
    width = 0.25
    offsets = np.linspace(-width, width, len(strategy_names))

    fig, ax = plt.subplots(figsize=(13, 6))

    for offset, sname in zip(offsets, strategy_names):
        rmse_vals = [
            all_results[sname]['final_metrics'][n]['RMSE_avg']
            for n in NODE_NAMES
        ]
        bars = ax.bar(x + offset, rmse_vals, width * 0.9,
                      label=sname, color=COLORS[sname],
                      alpha=0.82, edgecolor='white', linewidth=0.5,
                      borderRadius=3 if hasattr(ax, 'borderRadius') else 0)
        for bar, v in zip(bars, rmse_vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3,
                f'{v:.1f}', ha='center', va='bottom', fontsize=7.5
            )

    ax.set_xticks(x)
    ax.set_xticklabels([NODE_LABELS[n] for n in NODE_NAMES], fontsize=9)
    ax.set_ylabel('Final RMSE (AQI)', fontsize=11)
    ax.set_title('Final RMSE per Strategy per Node',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=10); ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'final_rmse_comparison.png'),
                dpi=145, bbox_inches='tight')
    plt.close()


def plot_node_improvement(all_results: dict) -> None:
    """
    Show % RMSE reduction vs Phase-3 LSTM baseline for the best FL strategy.
    Negative improvement = FL hurt (still useful to know).
    """
    best_strategy = min(
        all_results,
        key=lambda s: np.mean([
            all_results[s]['final_metrics'][n]['RMSE_avg']
            for n in NODE_NAMES
        ])
    )
    res = all_results[best_strategy]

    improvements = []
    for n in NODE_NAMES:
        fl_rmse   = res['final_metrics'][n]['RMSE_avg']
        local_rmse = LSTM_BASELINE_RMSE[n]
        pct_imp    = (local_rmse - fl_rmse) / local_rmse * 100
        improvements.append(pct_imp)

    fig, ax = plt.subplots(figsize=(9, 5))
    bar_colors = [
        '#2E7D32' if v >= 0 else '#C62828'
        for v in improvements
    ]
    bars = ax.bar(
        [NODE_LABELS[n] for n in NODE_NAMES],
        improvements,
        color=bar_colors, alpha=0.82, edgecolor='white', linewidth=0.5,
    )
    for bar, v in zip(bars, improvements):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (0.5 if v >= 0 else -1.5),
            f'{v:+.1f}%', ha='center', va='bottom', fontsize=9,
            color='#2E7D32' if v >= 0 else '#C62828', fontweight='bold'
        )

    ax.axhline(0, color='#888', linewidth=0.8, linestyle='--')
    ax.set_ylabel('RMSE improvement vs LSTM local (%)')
    ax.set_title(
        f'Federated Learning vs Local Training ({best_strategy})',
        fontsize=12, fontweight='bold'
    )
    ax.grid(axis='y', alpha=0.25)
    plt.xticks(rotation=15, fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'node_improvement.png'),
                dpi=145, bbox_inches='tight')
    plt.close()


def plot_per_round_node_rmse(all_results: dict) -> None:
    """
    Line chart: per-node RMSE across rounds for the best strategy.
    Highlights which nodes improve most from federation.
    """
    best_strategy = min(
        all_results,
        key=lambda s: np.mean([
            all_results[s]['final_metrics'][n]['RMSE_avg']
            for n in NODE_NAMES
        ])
    )
    res = all_results[best_strategy]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    for ax, node, color in zip(axes.flatten(), NODE_NAMES, NODE_COLORS):
        rmse_hist = res['per_node_rmse'][node]
        rounds    = list(range(1, len(rmse_hist) + 1))
        ax.plot(rounds, rmse_hist,
                color=color, lw=1.8, label='FL RMSE')
        ax.axhline(LSTM_BASELINE_RMSE[node],
                   color='#888', lw=1.2, linestyle='--',
                   label=f'Local LSTM baseline ({LSTM_BASELINE_RMSE[node]:.1f})')
        ax.set_title(NODE_LABELS[node], fontsize=11, fontweight='bold')
        ax.set_ylabel('RMSE (AQI)')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    axes[1, 0].set_xlabel('Round')
    axes[1, 1].set_xlabel('Round')
    plt.suptitle(
        f'Per-node RMSE across {N_ROUNDS} rounds – {best_strategy}',
        fontsize=13, fontweight='bold'
    )
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'per_round_node_rmse.png'),
                dpi=145, bbox_inches='tight')
    plt.close()


def plot_horizon_rmse_fl(all_results: dict) -> None:
    """Compare per-horizon RMSE for all strategies (averaged across nodes)."""
    fig, ax = plt.subplots(figsize=(9, 5))

    for sname, res in all_results.items():
        h_rmse = []
        for h in range(1, FORECAST_HORIZON + 1):
            node_vals = [
                res['final_metrics'][n][f'RMSE_h{h}']
                for n in NODE_NAMES
            ]
            h_rmse.append(np.mean(node_vals))
        x = list(range(1, FORECAST_HORIZON + 1))
        ax.plot(x, h_rmse, label=sname, color=COLORS[sname],
                marker='o', ms=6, lw=2)

    ax.set_xticks(range(1, FORECAST_HORIZON + 1))
    ax.set_xticklabels([f'h+{h} (+{h*30}min)' for h in range(1, FORECAST_HORIZON+1)])
    ax.set_ylabel('Avg RMSE (AQI, all nodes)')
    ax.set_title('Per-horizon RMSE – Federated Strategies',
                 fontweight='bold', fontsize=12)
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'horizon_rmse_fl.png'),
                dpi=145, bbox_inches='tight')
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("=" * 68)
    print("  Phase 4 – Federated Learning Strategy Comparison")
    print(f"  Backbone model : {MODEL_NAME}")
    print(f"  Strategies     : FedAvg, FedProx (μ=0.01), FedAdam")
    print(f"  Rounds         : {N_ROUNDS}")
    print(f"  Nodes          : {', '.join(NODE_NAMES)}")
    print("=" * 68)

    # ── Prepare clients ───────────────────────────────────────────────────────
    print("\n  Loading node data …")
    node_data_map = {}
    for node in NODE_NAMES:
        node_data_map[node] = prepare_node(DATA_DIR, node, scaler_dir=SCALER_DIR)
        print(f"    {NODE_LABELS[node]:25s} → "
              f"train={node_data_map[node]['X_train'].shape[0]}  "
              f"val={node_data_map[node]['X_val'].shape[0]}  "
              f"test={node_data_map[node]['X_test'].shape[0]}")

    # ── Global model initialisation ───────────────────────────────────────────
    global_model = build_model(
        MODEL_NAME, N_FEATURES, FORECAST_HORIZON, SEQ_LEN
    ).to(torch.device('cpu'))
    print(f"\n  Global {MODEL_NAME} parameters: {count_parameters(global_model):,}")
    global_init = {k: v.cpu().clone() for k, v in global_model.state_dict().items()}

    # ── Run each strategy ─────────────────────────────────────────────────────
    strategies   = build_strategies()
    all_results  = {}
    metrics_rows = []

    for strategy in strategies:
        print(f"\n{'─'*68}")
        print(f"  Strategy: {strategy.name}")
        if hasattr(strategy, 'mu'):
            print(f"  μ (proximal coeff) = {strategy.mu}")
        print(f"{'─'*68}")

        # Build clients (with proximal_mu if FedProx)
        proximal_mu = getattr(strategy, 'mu', 0.0)
        clients = [
            FederatedClient(
                node_name   = node,
                node_data   = node_data_map[node],
                aug_dir     = AUG_DIR,
                proximal_mu = proximal_mu,
            )
            for node in NODE_NAMES
        ]

        # Run federated training
        result = run_strategy(strategy, clients, global_init)
        all_results[strategy.name] = result

        # Save global model checkpoint
        ckpt_path = os.path.join(CKPT_DIR, f'global_{strategy.name}.pt')
        torch.save(result['global_weights'], ckpt_path)

        # Print per-node final metrics
        print(f"\n  Final metrics after {N_ROUNDS} rounds:")
        for node in NODE_NAMES:
            m = result['final_metrics'][node]
            imp = (LSTM_BASELINE_RMSE[node] - m['RMSE_avg']) / LSTM_BASELINE_RMSE[node] * 100
            sign = '+' if imp >= 0 else ''
            print(f"    {NODE_LABELS[node]:25s}  "
                  f"RMSE={m['RMSE_avg']:6.2f}  "
                  f"MAE={m['MAE_avg']:6.2f}  "
                  f"R²={m['R2']:+.4f}  "
                  f"(vs LSTM local: {sign}{imp:.1f}%)")

            row = {
                'strategy'  : strategy.name,
                'node'      : node,
                **{k: v for k, v in m.items()},
                'local_LSTM_RMSE'   : LSTM_BASELINE_RMSE[node],
                'improvement_pct'   : round(imp, 2),
            }
            metrics_rows.append(row)

        avg_rmse_final = float(np.mean([
            result['final_metrics'][n]['RMSE_avg'] for n in NODE_NAMES
        ]))
        print(f"\n  Avg RMSE across all nodes: {avg_rmse_final:.3f}")

    # ── Save metrics CSV ───────────────────────────────────────────────────────
    df = pd.DataFrame(metrics_rows)
    df.to_csv(os.path.join(RESULTS_DIR, 'fl_metrics_summary.csv'), index=False)
    print(f"\n  ✅  Saved → results/federated/fl_metrics_summary.csv")

    # ── Generate all plots ────────────────────────────────────────────────────
    print("\n  Generating plots …")
    plot_convergence(all_results)
    plot_final_rmse(all_results)
    plot_node_improvement(all_results)
    plot_per_round_node_rmse(all_results)
    plot_horizon_rmse_fl(all_results)
    print("  ✅  All plots saved → results/federated/")

    # ── Final ranking ──────────────────────────────────────────────────────────
    print("\n" + "=" * 68)
    print("  STRATEGY RANKING (by avg RMSE across all nodes)")
    print("=" * 68)

    ranking = sorted(
        all_results.keys(),
        key=lambda s: np.mean([
            all_results[s]['final_metrics'][n]['RMSE_avg'] for n in NODE_NAMES
        ])
    )
    for rank, sname in enumerate(ranking, 1):
        avg_rmse = np.mean([
            all_results[sname]['final_metrics'][n]['RMSE_avg'] for n in NODE_NAMES
        ])
        avg_r2 = np.mean([
            all_results[sname]['final_metrics'][n]['R2'] for n in NODE_NAMES
        ])
        print(f"  {rank}. {sname:10s}  avg_RMSE={avg_rmse:.3f}  avg_R²={avg_r2:.4f}")

    best = ranking[0]
    print(f"\n  🏆  Best federated strategy: {best}")

    # Save summary text
    summary = f"Best FL strategy: {best}\n"
    for node in NODE_NAMES:
        m = all_results[best]['final_metrics'][node]
        summary += (f"  {node}: RMSE={m['RMSE_avg']:.3f}  "
                    f"MAE={m['MAE_avg']:.3f}  R²={m['R2']:.4f}\n")
    with open(os.path.join(RESULTS_DIR, 'fl_best_strategy.txt'), 'w') as f:
        f.write(summary)

    # ── Full comparison table ─────────────────────────────────────────────────
    print("\n" + "=" * 68)
    print("  FULL RESULTS TABLE")
    print("=" * 68)
    print(df[['strategy','node','RMSE_avg','MAE_avg','R2','improvement_pct']]
          .to_string(index=False))

    print("\n" + "=" * 68)
    print("  NEXT STEP")
    print("=" * 68)
    print("""
  1. Open results/federated/fl_metrics_summary.csv
  2. Note which strategy had the best avg RMSE and R²
  3. Look at node_improvement.png to see which nodes benefited most
  4. Report the full table back to Claude
  5. Claude will give you Phase 5:
       - Encryption simulation (AES weight encryption)
       - Final end-to-end pipeline
       - Evaluation report generation
  """)
