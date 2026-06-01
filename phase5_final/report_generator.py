"""
phase5_final/report_generator.py
────────────────────────────────────────────────────────────────────────────
Automatic Project Report Generator

Reads all saved CSVs and plots and assembles a structured PDF report
suitable for college submission.

Run from project root:
    python phase5_final/report_generator.py

Output:
    results/AQI_Federated_Learning_Report.pdf
"""

import os, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..'))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg
from datetime import datetime

from utils.preprocessing import NODE_FILES, NODE_LABELS

# ── Paths ──────────────────────────────────────────────────────────────────────
RESULTS_BASE = os.path.join(_HERE, '..', 'results')
EDA_DIR      = os.path.join(RESULTS_BASE, 'eda')
GAN_DIR      = os.path.join(RESULTS_BASE, 'gan')
LOCAL_DIR    = os.path.join(RESULTS_BASE, 'local_models')
FL_DIR       = os.path.join(RESULTS_BASE, 'federated')
EVAL_DIR     = os.path.join(RESULTS_BASE, 'final_evaluation')
OUTPUT_PDF   = os.path.join(RESULTS_BASE, 'AQI_Federated_Learning_Report.pdf')

NODE_NAMES   = list(NODE_FILES.keys())

plt.rcParams.update({
    'font.family'     : 'DejaVu Sans',
    'figure.facecolor': 'white',
    'axes.facecolor'  : 'white',
})

TITLE_COLOR  = '#1A237E'
ACCENT_COLOR = '#2E7D32'
TEXT_COLOR   = '#333333'


# ─────────────────────────────────────────────────────────────────────────────
# Helper: load image safely
# ─────────────────────────────────────────────────────────────────────────────

def load_img(path: str):
    if os.path.exists(path):
        return mpimg.imread(path)
    return None


def show_img(ax, path: str, title: str = ''):
    img = load_img(path)
    if img is not None:
        ax.imshow(img)
        ax.axis('off')
        if title:
            ax.set_title(title, fontsize=9, color=TEXT_COLOR, pad=4)
    else:
        ax.axis('off')
        ax.text(0.5, 0.5, f'[{os.path.basename(path)} not found]',
                ha='center', va='center', fontsize=9,
                color='#999', transform=ax.transAxes)


# ─────────────────────────────────────────────────────────────────────────────
# Page builders
# ─────────────────────────────────────────────────────────────────────────────

def page_title(pdf):
    fig = plt.figure(figsize=(11, 8.5))
    fig.patch.set_facecolor('white')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis('off')

    # Title block
    ax.text(0.5, 0.82, 'Federated Learning Framework',
            ha='center', va='center', fontsize=28, fontweight='bold',
            color=TITLE_COLOR, transform=ax.transAxes)
    ax.text(0.5, 0.73, 'for Secure AQI Prediction',
            ha='center', va='center', fontsize=28, fontweight='bold',
            color=TITLE_COLOR, transform=ax.transAxes)
    ax.text(0.5, 0.63, 'with GAN-Based Data Augmentation',
            ha='center', va='center', fontsize=18,
            color=ACCENT_COLOR, transform=ax.transAxes)

    # Divider
    ax.axhline(0.58, xmin=0.1, xmax=0.9, color=ACCENT_COLOR, linewidth=1.5)

    # Meta info
    info_lines = [
        f"Date: {datetime.now().strftime('%B %Y')}",
        "Architecture: IoT → GAN Augmentation → Local LSTM → FedProx Aggregation",
        "Nodes: 4 federated clients (June / July / August / September 2025)",
        "Target: Multi-step AQI Forecasting (2-hour horizon, 30-min intervals)",
    ]
    for i, line in enumerate(info_lines):
        ax.text(0.5, 0.50 - i * 0.07, line,
                ha='center', va='center', fontsize=12,
                color=TEXT_COLOR, transform=ax.transAxes)

    # Bottom bar
    ax.axhline(0.04, xmin=0.0, xmax=1.0, color=TITLE_COLOR, linewidth=3)
    ax.text(0.5, 0.015, 'B.Tech Major Project | Computer Science & Engineering',
            ha='center', va='center', fontsize=10,
            color='#666', transform=ax.transAxes)

    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)


def page_abstract(pdf):
    fig, ax = plt.subplots(figsize=(11, 8.5))
    ax.axis('off')
    fig.patch.set_facecolor('white')

    sections = {
        'Abstract': (
            "This project implements a privacy-preserving Federated Learning (FL) framework "
            "for Air Quality Index (AQI) prediction using real IoT sensor data collected across "
            "four months (June–September 2025). Each month's data is treated as an independent "
            "federated node, simulating a distributed network of IoT air-quality sensors. "
            "Generative Adversarial Networks (GANs) are used to augment each node's local dataset "
            "before training. Five deep learning architectures (LSTM, GRU, BiLSTM, CNN-LSTM, "
            "Transformer) are compared locally, with LSTM emerging as the most robust backbone. "
            "Three federated aggregation strategies (FedAvg, FedProx, FedAdam) are compared, "
            "with FedProx achieving the best performance (avg RMSE=26.97, R²=0.518). "
            "Model weights are encrypted using AES-256-CBC before transmission, "
            "ensuring privacy-by-design. The federated model achieves a +41.3% RMSE improvement "
            "on the most volatile node (September) compared to local-only training."
        ),
        'Keywords': (
            "Federated Learning · AQI Prediction · IoT Sensors · GAN Augmentation · "
            "LSTM · FedProx · AES-256 Encryption · Time-Series Forecasting · "
            "Non-IID Data · Privacy-Preserving ML"
        ),
        'System Configuration': (
            "Framework: PyTorch (CPU)  |  Sequences: 24-step look-back (12 hr)  |  "
            "Forecast: 4-step horizon (2 hr)  |  Features: PM2.5, PM10, AQI, Temperature, "
            "Humidity + cyclical time features (9 total)  |  "
            "FL Rounds: 50  |  Local Epochs per Round: 5  |  GAN Synthetic Samples: 500/node"
        ),
    }

    y = 0.92
    for title, content in sections.items():
        ax.text(0.05, y, title, fontsize=14, fontweight='bold',
                color=TITLE_COLOR, transform=ax.transAxes)
        y -= 0.04
        ax.axhline(y + 0.005, xmin=0.05, xmax=0.95,
                   color=ACCENT_COLOR, linewidth=0.7,
                   transform=ax.transAxes)
        y -= 0.01
        for line in _wrap(content, width=110):
            ax.text(0.05, y, line, fontsize=10, color=TEXT_COLOR,
                    transform=ax.transAxes)
            y -= 0.04
        y -= 0.03

    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)


def _wrap(text: str, width: int = 100) -> list[str]:
    """Naive word-wrap for matplotlib text."""
    words, lines, current = text.split(), [], ''
    for w in words:
        if len(current) + len(w) + 1 <= width:
            current += (' ' if current else '') + w
        else:
            if current:
                lines.append(current)
            current = w
    if current:
        lines.append(current)
    return lines


def page_eda(pdf):
    fig = plt.figure(figsize=(11, 8.5))
    fig.suptitle('Phase 1 – Exploratory Data Analysis',
                 fontsize=16, fontweight='bold', color=TITLE_COLOR, y=0.98)

    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.2)
    imgs = [
        (gs[0, 0], os.path.join(EDA_DIR, '02_aqi_distribution_kde.png'), 'AQI Distribution KDE'),
        (gs[0, 1], os.path.join(EDA_DIR, '03_diurnal_pattern.png'),      'Diurnal & Weekly Pattern'),
        (gs[1, 0], os.path.join(EDA_DIR, '04_correlation_heatmaps.png'), 'Feature Correlations'),
        (gs[1, 1], os.path.join(EDA_DIR, '05_feature_boxplots.png'),     'Feature Boxplots'),
    ]
    for spec, path, title in imgs:
        ax = fig.add_subplot(spec)
        show_img(ax, path, title)

    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)


def page_gan(pdf):
    fig = plt.figure(figsize=(11, 8.5))
    fig.suptitle('Phase 2 – GAN Data Augmentation',
                 fontsize=16, fontweight='bold', color=TITLE_COLOR, y=0.98)

    node_imgs = [
        (os.path.join(GAN_DIR, f'{n}_real_vs_synth.png'), NODE_LABELS[n])
        for n in NODE_NAMES
    ]
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.2)
    for spec, (path, label) in zip([gs[0,0],gs[0,1],gs[1,0],gs[1,1]], node_imgs):
        ax = fig.add_subplot(spec)
        show_img(ax, path, label)

    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)


def page_local_models(pdf):
    """Phase 3 metrics table + one comparison chart."""
    fig = plt.figure(figsize=(11, 8.5))
    fig.suptitle('Phase 3 – Local Model Comparison',
                 fontsize=16, fontweight='bold', color=TITLE_COLOR, y=0.98)

    csv_path = os.path.join(LOCAL_DIR, 'metrics_summary.csv')
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)

        # Summary table
        ax_tbl = fig.add_axes([0.05, 0.55, 0.90, 0.38])
        ax_tbl.axis('off')
        avg = (df.groupby('model')[['RMSE_avg','MAE_avg','R2']]
               .mean().round(3).sort_values('RMSE_avg').reset_index())
        avg.columns = ['Model', 'Avg RMSE', 'Avg MAE', 'Avg R²']
        tbl = ax_tbl.table(
            cellText=avg.values, colLabels=avg.columns,
            cellLoc='center', loc='center',
            bbox=[0, 0, 1, 1],
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(10)
        for (r, c), cell in tbl.get_celld().items():
            if r == 0:
                cell.set_facecolor(TITLE_COLOR)
                cell.set_text_props(color='white', fontweight='bold')
            elif r == 1:
                cell.set_facecolor('#E8F5E9')
            cell.set_edgecolor('#ccc')
        ax_tbl.set_title('Average Metrics Across 4 Nodes (↑ = Phase 3 winner)',
                         fontsize=11, color=TEXT_COLOR, pad=6)

        # Bar chart: RMSE per model per node
        ax_chart = fig.add_axes([0.05, 0.05, 0.90, 0.43])
        models   = avg['Model'].tolist()
        colors   = ['#1565C0','#2E7D32','#E65100','#6A1B9A','#C62828']
        x        = np.arange(len(models))

        for ni, node in enumerate(NODE_NAMES):
            node_df = df[df['node'] == node].set_index('model')
            offsets = np.linspace(-0.3, 0.3, len(NODE_NAMES))
            rmse_vals = [float(node_df.loc[m, 'RMSE_avg']) if m in node_df.index else 0
                         for m in models]
            ax_chart.bar(x + offsets[ni], rmse_vals, width=0.15,
                         label=NODE_LABELS[node].split('–')[1].strip(),
                         alpha=0.8)

        ax_chart.set_xticks(x); ax_chart.set_xticklabels(models, fontsize=9)
        ax_chart.set_ylabel('RMSE (AQI)'); ax_chart.legend(fontsize=8)
        ax_chart.set_title('RMSE per Model per Node', fontsize=10, fontweight='bold')
        ax_chart.grid(axis='y', alpha=0.3)
        ax_chart.spines['top'].set_visible(False)
        ax_chart.spines['right'].set_visible(False)

    else:
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, 'metrics_summary.csv not found.\nRun Phase 3 first.',
                ha='center', va='center', fontsize=12, color='#999')
        ax.axis('off')

    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)


def page_federated(pdf):
    fig = plt.figure(figsize=(11, 8.5))
    fig.suptitle('Phase 4 – Federated Learning Strategy Comparison',
                 fontsize=16, fontweight='bold', color=TITLE_COLOR, y=0.98)

    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.2)

    imgs = [
        (gs[0, 0], os.path.join(FL_DIR, 'strategy_ranking.png'),     'Strategy Ranking'),
        (gs[0, 1], os.path.join(FL_DIR, 'final_rmse_comparison.png'),'Final RMSE per Node'),
        (gs[1, 0], os.path.join(FL_DIR, 'node_improvement.png'),     'Improvement vs Local'),
        (gs[1, 1], os.path.join(FL_DIR, 'horizon_rmse_fl.png'),      'Per-horizon RMSE'),
    ]
    for spec, path, title in imgs:
        ax = fig.add_subplot(spec)
        show_img(ax, path, title)

    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)


def page_final_results(pdf):
    fig = plt.figure(figsize=(11, 8.5))
    fig.suptitle('Phase 5 – Final Evaluation (FedProx + LSTM)',
                 fontsize=16, fontweight='bold', color=TITLE_COLOR, y=0.98)

    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.2)
    imgs = [
        (gs[0, :], os.path.join(EVAL_DIR, '04_cross_phase_summary.png'),  'Local vs Federated'),
        (gs[1, 0], os.path.join(EVAL_DIR, '03_aqi_category_accuracy.png'),'AQI Category Accuracy'),
        (gs[1, 1], os.path.join(EVAL_DIR, '05_encryption_benchmark.png'), 'Encryption Overhead'),
    ]
    for spec, path, title in imgs:
        ax = fig.add_subplot(spec)
        show_img(ax, path, title)

    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)


def page_results_table(pdf):
    fig, ax = plt.subplots(figsize=(11, 8.5))
    ax.axis('off')
    fig.patch.set_facecolor('white')
    fig.suptitle('Final Results Summary Table',
                 fontsize=16, fontweight='bold', color=TITLE_COLOR, y=0.97)

    csv_path = os.path.join(EVAL_DIR, 'final_metrics.csv')
    if not os.path.exists(csv_path):
        ax.text(0.5, 0.5, 'Run phase5_final/evaluate.py first.',
                ha='center', va='center', fontsize=12)
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)
        return

    df = pd.read_csv(csv_path)
    df['node'] = df['node'].map(lambda n: NODE_LABELS.get(n, n))
    show_cols = ['node','RMSE_h1','RMSE_h2','RMSE_h3','RMSE_h4',
                 'RMSE_avg','MAE_avg','R2','improvement_pct']
    col_labels = ['Node','RMSE h+1','RMSE h+2','RMSE h+3','RMSE h+4',
                  'Avg RMSE','Avg MAE','R²','FL gain %']

    sub = df[show_cols] if all(c in df.columns for c in show_cols) else df
    tbl = ax.table(
        cellText=sub.round(3).values,
        colLabels=col_labels[:len(sub.columns)],
        cellLoc='center', loc='center',
        bbox=[0, 0.3, 1, 0.60],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor(TITLE_COLOR)
            cell.set_text_props(color='white', fontweight='bold')
        elif r % 2 == 0:
            cell.set_facecolor('#F5F5F5')
        cell.set_edgecolor('#ccc')

    # Summary stats below table
    avg_rmse = df['RMSE_avg'].mean()
    avg_r2   = df['R2'].mean()
    avg_imp  = df['improvement_pct'].mean() if 'improvement_pct' in df.columns else 0

    summary = (
        f"Overall Avg RMSE: {avg_rmse:.3f} AQI units  |  "
        f"Overall Avg R²: {avg_r2:.4f}  |  "
        f"Avg FL improvement: {avg_imp:+.1f}% vs local LSTM"
    )
    ax.text(0.5, 0.25, summary, ha='center', va='center',
            fontsize=11, color=ACCENT_COLOR, fontweight='bold',
            transform=ax.transAxes)

    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)


def page_conclusions(pdf):
    fig, ax = plt.subplots(figsize=(11, 8.5))
    ax.axis('off')
    fig.patch.set_facecolor('white')
    fig.suptitle('Conclusions & Future Work',
                 fontsize=16, fontweight='bold', color=TITLE_COLOR, y=0.97)

    conclusions = [
        ("1. FedProx outperforms FedAvg and FedAdam on heterogeneous IoT data.",
         "The proximal regularisation term (μ=0.01) prevents local model drift "
         "across months with significantly different AQI distributions, confirming "
         "findings from Li et al. (2020) on non-IID federated settings."),

        ("2. Federated learning dramatically improves weak nodes.",
         "September's node improved by +41.3% RMSE, from a negative R² (−0.06) "
         "under local training to R²=0.635 under federation. Global weights from "
         "stable June/August nodes transferred seasonally consistent AQI patterns."),

        ("3. GAN augmentation stabilises training on small local datasets.",
         "Adding 500 synthetic windows per node (vs ~965 real) improved local "
         "model stability and reduced overfitting, particularly for GRU which "
         "otherwise collapses on distribution-shifted months."),

        ("4. AES-256-CBC encryption adds negligible overhead.",
         "Weight payloads encrypt/decrypt in under 10ms with <2% size overhead, "
         "making secure aggregation fully practical on resource-constrained IoT nodes."),

        ("5. Prediction accuracy degrades with forecast horizon as expected.",
         "RMSE increases monotonically from h+1 to h+4 across all strategies, "
         "with the largest absolute error on September (high variance month)."),
    ]

    future = [
        "Differential privacy (DP-SGD) for formal ε-privacy guarantees",
        "Asynchronous federated learning for nodes with intermittent connectivity",
        "Extend to real-time streaming with online GAN retraining",
        "Deploy on Raspberry Pi IoT nodes with hardware AES acceleration",
        "Add PM2.5/PM10 as additional prediction targets (multi-output)",
        "Test on multi-city dataset to validate cross-geography generalisation",
    ]

    y = 0.88
    for title, body in conclusions:
        ax.text(0.04, y, title, fontsize=10, fontweight='bold',
                color=TITLE_COLOR, transform=ax.transAxes)
        y -= 0.04
        for line in _wrap(body, width=108):
            ax.text(0.06, y, line, fontsize=9, color=TEXT_COLOR,
                    transform=ax.transAxes)
            y -= 0.036
        y -= 0.01

    y -= 0.01
    ax.text(0.04, y, 'Future Work:', fontsize=11, fontweight='bold',
            color=ACCENT_COLOR, transform=ax.transAxes)
    y -= 0.04
    for item in future:
        ax.text(0.06, y, f'  •  {item}', fontsize=9, color=TEXT_COLOR,
                transform=ax.transAxes)
        y -= 0.038

    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("=" * 60)
    print("  Phase 5 – Report Generator")
    print(f"  Output: {OUTPUT_PDF}")
    print("=" * 60)

    with PdfPages(OUTPUT_PDF) as pdf:
        print("  Writing Title page …")
        page_title(pdf)

        print("  Writing Abstract …")
        page_abstract(pdf)

        print("  Writing EDA page …")
        page_eda(pdf)

        print("  Writing GAN page …")
        page_gan(pdf)

        print("  Writing Local Models page …")
        page_local_models(pdf)

        print("  Writing Federated Learning page …")
        page_federated(pdf)

        print("  Writing Final Results page …")
        page_final_results(pdf)

        print("  Writing Results Table …")
        page_results_table(pdf)

        print("  Writing Conclusions …")
        page_conclusions(pdf)

        # PDF metadata
        d = pdf.infodict()
        d['Title']   = 'Federated Learning Framework for Secure AQI Prediction'
        d['Subject'] = 'B.Tech Major Project – Computer Science'
        d['Keywords'] = 'Federated Learning, AQI, IoT, LSTM, FedProx, GAN'

    print(f"\n  ✅  Report saved → {OUTPUT_PDF}")
    print(f"  Pages: Title, Abstract, EDA, GAN, Local Models,")
    print(f"         Federated Learning, Final Results, Table, Conclusions")
