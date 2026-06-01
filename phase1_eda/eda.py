"""
phase1_eda/eda.py
────────────────────────────────────────────────────────────────────────────
Phase 1 – Exploratory Data Analysis

Generates 6 publication-quality plots and prints summary statistics.

Run from project root:
    python phase1_eda/eda.py

Outputs → results/eda/
    01_aqi_timeseries.png
    02_aqi_distribution_kde.png
    03_diurnal_pattern.png
    04_correlation_heatmaps.png
    05_feature_boxplots.png
    06_rolling_aqi.png
"""

import os
import sys

# ── Path setup (allows running from project root or phase1_eda/) ─────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..'))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

from utils.preprocessing import (
    load_node_df, add_time_features,
    NODE_FILES, NODE_LABELS, SENSOR_FEATURES
)

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_DIR    = os.path.join(_HERE, '..', 'data', 'raw')
RESULTS_DIR = os.path.join(_HERE, '..', 'results', 'eda')
os.makedirs(RESULTS_DIR, exist_ok=True)

NODE_NAMES = list(NODE_FILES.keys())
COLORS     = ['#1565C0', '#2E7D32', '#E65100', '#6A1B9A']

plt.rcParams.update({
    'font.family'  : 'DejaVu Sans',
    'figure.dpi'   : 120,
    'axes.spines.top'   : False,
    'axes.spines.right' : False,
})


# ── Load all nodes ───────────────────────────────────────────────────────────
print("Loading data …")
dfs = {}
for node in NODE_NAMES:
    df          = load_node_df(DATA_DIR, node)
    df          = add_time_features(df)
    dfs[node]   = df
    print(f"  {NODE_LABELS[node]:25s} → {len(df):>5d} rows  |  "
          f"AQI range: {df['AQI'].min():.0f} – {df['AQI'].max():.0f}  |  "
          f"mean AQI: {df['AQI'].mean():.1f}")


# ────────────────────────────────────────────────────────────────────────────
# Plot 1 – AQI Time Series
# ────────────────────────────────────────────────────────────────────────────
print("\nPlot 1: AQI time series …")
fig, axes = plt.subplots(4, 1, figsize=(15, 13), sharex=False)
for ax, node, color in zip(axes, NODE_NAMES, COLORS):
    df = dfs[node]
    ax.plot(df['timestamp'], df['AQI'],
            color=color, linewidth=0.75, alpha=0.9)
    ax.fill_between(df['timestamp'], df['AQI'],
                    alpha=0.12, color=color)
    ax.set_title(NODE_LABELS[node], fontsize=11, fontweight='bold', pad=4)
    ax.set_ylabel('AQI', fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
    ax.grid(True, alpha=0.25, linestyle='--')
    ax.tick_params(axis='x', rotation=25, labelsize=8)
    # Annotate AQI category bands
    ax.axhspan(0,  50, alpha=0.04, color='green')
    ax.axhspan(50, 100, alpha=0.04, color='yellow')
    ax.axhspan(100, 200, alpha=0.04, color='orange')

plt.suptitle('AQI Time Series – All Federated Nodes',
             fontsize=14, fontweight='bold', y=1.005)
plt.tight_layout()
path = os.path.join(RESULTS_DIR, '01_aqi_timeseries.png')
plt.savefig(path, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved → {path}")


# ────────────────────────────────────────────────────────────────────────────
# Plot 2 – AQI Distribution KDE
# ────────────────────────────────────────────────────────────────────────────
print("Plot 2: AQI distribution KDE …")
fig, ax = plt.subplots(figsize=(10, 5))
for node, color in zip(NODE_NAMES, COLORS):
    dfs[node]['AQI'].plot.kde(ax=ax, label=NODE_LABELS[node],
                               color=color, linewidth=2.2)
    ax.axvline(dfs[node]['AQI'].mean(),
               color=color, linestyle=':', linewidth=1.2, alpha=0.7)

ax.set_xlabel('AQI', fontsize=11)
ax.set_ylabel('Density', fontsize=11)
ax.set_title('AQI Value Distribution (KDE) per Node',
             fontsize=13, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.25)

# Add AQI category labels at top
for xpos, label, col in zip([25, 75, 150], ['Good', 'Moderate', 'Unhealthy'],
                              ['#2E7D32', '#F9A825', '#E65100']):
    ax.text(xpos, ax.get_ylim()[1]*0.95, label,
            ha='center', fontsize=8, color=col, fontweight='bold')

plt.tight_layout()
path = os.path.join(RESULTS_DIR, '02_aqi_distribution_kde.png')
plt.savefig(path, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved → {path}")


# ────────────────────────────────────────────────────────────────────────────
# Plot 3 – Diurnal (Hour-of-Day) Pattern
# ────────────────────────────────────────────────────────────────────────────
print("Plot 3: Diurnal AQI pattern …")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
for node, color in zip(NODE_NAMES, COLORS):
    df_h = dfs[node].copy()
    df_h['hour'] = df_h['timestamp'].dt.hour
    mean_h = df_h.groupby('hour')['AQI'].mean()
    std_h  = df_h.groupby('hour')['AQI'].std()
    ax.plot(mean_h.index, mean_h.values,
            label=NODE_LABELS[node], color=color, marker='o', ms=4, lw=1.8)
    ax.fill_between(mean_h.index,
                    mean_h.values - std_h.values,
                    mean_h.values + std_h.values,
                    alpha=0.10, color=color)

ax.set_xlabel('Hour of Day', fontsize=11)
ax.set_ylabel('Mean AQI ± 1 std', fontsize=11)
ax.set_title('Diurnal AQI Pattern', fontsize=12, fontweight='bold')
ax.set_xticks(range(0, 24, 2))
ax.legend(fontsize=8); ax.grid(True, alpha=0.25)

ax = axes[1]
for node, color in zip(NODE_NAMES, COLORS):
    df_d = dfs[node].copy()
    df_d['dow'] = df_d['timestamp'].dt.dayofweek
    mean_d = df_d.groupby('dow')['AQI'].mean()
    ax.plot(['Mon','Tue','Wed','Thu','Fri','Sat','Sun'],
            mean_d.values,
            label=NODE_LABELS[node], color=color, marker='s', ms=5, lw=1.8)

ax.set_xlabel('Day of Week', fontsize=11)
ax.set_ylabel('Mean AQI', fontsize=11)
ax.set_title('Weekly AQI Pattern', fontsize=12, fontweight='bold')
ax.legend(fontsize=8); ax.grid(True, alpha=0.25)

plt.suptitle('Temporal AQI Patterns', fontsize=14, fontweight='bold')
plt.tight_layout()
path = os.path.join(RESULTS_DIR, '03_diurnal_pattern.png')
plt.savefig(path, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved → {path}")


# ────────────────────────────────────────────────────────────────────────────
# Plot 4 – Feature Correlation Heatmaps
# ────────────────────────────────────────────────────────────────────────────
print("Plot 4: Correlation heatmaps …")
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
for ax, node in zip(axes.flatten(), NODE_NAMES):
    corr = dfs[node][SENSOR_FEATURES].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)  # upper triangle mask
    sns.heatmap(
        corr, annot=True, fmt='.2f', ax=ax,
        cmap='RdYlGn', vmin=-1, vmax=1,
        linewidths=0.6, annot_kws={'size': 9},
        square=True,
    )
    ax.set_title(NODE_LABELS[node], fontsize=11, fontweight='bold')
    ax.tick_params(axis='x', rotation=30, labelsize=8)
    ax.tick_params(axis='y', rotation=0,  labelsize=8)

plt.suptitle('Feature Correlation Heatmaps – All Nodes',
             fontsize=14, fontweight='bold')
plt.tight_layout()
path = os.path.join(RESULTS_DIR, '04_correlation_heatmaps.png')
plt.savefig(path, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved → {path}")


# ────────────────────────────────────────────────────────────────────────────
# Plot 5 – Feature Boxplots
# ────────────────────────────────────────────────────────────────────────────
print("Plot 5: Feature boxplots …")
fig, axes = plt.subplots(1, len(SENSOR_FEATURES), figsize=(17, 6))
for ax, feat in zip(axes, SENSOR_FEATURES):
    data = [dfs[n][feat].dropna().values for n in NODE_NAMES]
    bp   = ax.boxplot(data, patch_artist=True,
                      labels=[f'N{i+1}' for i in range(4)],
                      medianprops={'color': 'white', 'linewidth': 2})
    for patch, color in zip(bp['boxes'], COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    for whisker in bp['whiskers']:
        whisker.set_color('#555')
    ax.set_title(feat, fontsize=11, fontweight='bold')
    ax.set_xlabel('Node')
    ax.grid(True, alpha=0.25, axis='y')

plt.suptitle('Feature Distributions per Node (Box Plots)',
             fontsize=13, fontweight='bold')
plt.tight_layout()
path = os.path.join(RESULTS_DIR, '05_feature_boxplots.png')
plt.savefig(path, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved → {path}")


# ────────────────────────────────────────────────────────────────────────────
# Plot 6 – 24-hour Rolling Mean AQI
# ────────────────────────────────────────────────────────────────────────────
print("Plot 6: Rolling AQI …")
fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=False)
for ax, node, color in zip(axes.flatten(), NODE_NAMES, COLORS):
    df    = dfs[node].set_index('timestamp')['AQI']
    raw   = df
    roll  = df.rolling(window=48, center=True).mean()  # 24-hour rolling mean
    ax.plot(raw.index,  raw.values,  color=color, alpha=0.30, linewidth=0.6, label='Raw')
    ax.plot(roll.index, roll.values, color=color, alpha=1.00, linewidth=1.8, label='24-h rolling mean')
    ax.set_title(NODE_LABELS[node], fontsize=11, fontweight='bold')
    ax.set_ylabel('AQI'); ax.legend(fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
    ax.tick_params(axis='x', rotation=25, labelsize=8)
    ax.grid(True, alpha=0.25)

plt.suptitle('Raw vs 24-Hour Rolling Mean AQI',
             fontsize=14, fontweight='bold')
plt.tight_layout()
path = os.path.join(RESULTS_DIR, '06_rolling_aqi.png')
plt.savefig(path, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved → {path}")


# ────────────────────────────────────────────────────────────────────────────
# Summary Statistics
# ────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("SUMMARY STATISTICS PER NODE")
print("="*70)
for node in NODE_NAMES:
    print(f"\n{'─'*40}")
    print(f"  {NODE_LABELS[node]}")
    print(f"{'─'*40}")
    print(dfs[node][SENSOR_FEATURES].describe().round(2).to_string())

print("\n" + "="*70)
print("MISSING VALUES (raw, before interpolation)")
print("="*70)
for node in NODE_NAMES:
    raw = load_node_df(DATA_DIR, node)  # interpolation already applied
    mv  = raw[SENSOR_FEATURES].isnull().sum()
    if mv.sum() == 0:
        print(f"  {NODE_LABELS[node]} → No missing values ✅")
    else:
        print(f"\n  {NODE_LABELS[node]}:")
        print(mv[mv > 0].to_string())

print(f"\n✅  Phase 1 EDA complete!  All plots saved to → results/eda/")
