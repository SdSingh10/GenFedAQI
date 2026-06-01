
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..'))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.preprocessing import MinMaxScaler

from utils.preprocessing import (
    prepare_node, load_node_df, add_time_features,
    NODE_FILES, NODE_LABELS, ALL_FEATURES, N_FEATURES,
    SEQ_LEN, FORECAST_HORIZON, TARGET_IDX, inverse_aqi,
)

from phase3_local_models.models import build_model


DATA_DIR    = os.path.join(_HERE, '..', 'data', 'raw')
SCALER_PATH = os.path.join(_HERE, '..', 'data', 'scalers')
CKPT_DIR    = os.path.join(_HERE, '..', 'results', 'federated', 'checkpoints')
RESULTS_DIR = os.path.join(_HERE, '..', 'results', 'inference')
os.makedirs(RESULTS_DIR, exist_ok=True)

DEVICE      = torch.device('cpu')
MODEL_NAME  = 'LSTM'
STRATEGY    = 'FedProx'
MC_SAMPLES  = 30     # Monte Carlo dropout passes for uncertainty estimation

NODE_COLORS = {
    'node1_june' : '#1565C0',
    'node2_july' : '#2E7D32',
    'node3_aug'  : '#E65100',
    'node4_sept' : '#6A1B9A',
}



def load_global_model() -> nn.Module:
    """Load the final FedProx global model weights."""
    model      = build_model(MODEL_NAME, N_FEATURES, FORECAST_HORIZON, SEQ_LEN)
    ckpt_path  = os.path.join(CKPT_DIR, f'global_{STRATEGY}.pt')
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Global model checkpoint not found: {ckpt_path}\n"
            "Run phase4_federated/train_federated.py first."
        )
    state = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    model.load_state_dict(state)
    return model.to(DEVICE)



def mc_predict(
    model:   nn.Module,
    x:       torch.Tensor,
    n_draws: int = MC_SAMPLES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.train()   # keep dropout active
    preds = []
    with torch.no_grad():
        for _ in range(n_draws):
            preds.append(model(x).cpu().numpy())
    model.eval()

    arr   = np.array(preds).squeeze(1)   # (n_draws, FORECAST_HORIZON)
    return arr.mean(0), np.percentile(arr, 5, axis=0), np.percentile(arr, 95, axis=0)


@torch.no_grad()
def batch_predict(node_name: str, model: nn.Module) -> pd.DataFrame:
    data   = prepare_node(DATA_DIR, node_name, scaler_dir=SCALER_PATH)
    scaler = data['scaler']
    X_te   = torch.tensor(data['X_test'], dtype=torch.float32)
    y_te   = data['y_test']

    model.eval()
    preds = model(X_te).numpy()   # (N, HORIZON)

    rows = []
    for i in range(len(preds)):
        row = {}
        for h in range(FORECAST_HORIZON):
            row[f'AQI_actual_h{h+1}'] = float(inverse_aqi(y_te[i:i+1, h], scaler)[0])
            row[f'AQI_pred_h{h+1}']   = float(inverse_aqi(preds[i:i+1, h], scaler)[0])
        rows.append(row)

    df = pd.DataFrame(rows)
    df.insert(0, 'sample_idx', range(len(df)))
    out_path = os.path.join(RESULTS_DIR, f'{node_name}_predictions.csv')
    df.to_csv(out_path, index=False)
    return df

def live_predict(
    recent_df: pd.DataFrame,
    scaler:    MinMaxScaler,
    model:     nn.Module,
) -> dict:
    
    assert len(recent_df) >= SEQ_LEN, (
        f"Need at least {SEQ_LEN} rows (= 12 hours of 30-min data). "
        f"Got {len(recent_df)}."
    )

    df = recent_df.tail(SEQ_LEN).copy()
    if 'hour_sin' not in df.columns:
        df = add_time_features(df)

    arr    = df[ALL_FEATURES].values.astype(np.float32)
    scaled = scaler.transform(arr)
    x      = torch.tensor(scaled[None, ...], dtype=torch.float32)

    mean_s, lo_s, hi_s = mc_predict(model, x)

    return {
        'horizon_steps' : list(range(1, FORECAST_HORIZON + 1)),
        'minutes_ahead' : [h * 30 for h in range(1, FORECAST_HORIZON + 1)],
        'mean_aqi'      : [float(inverse_aqi(mean_s[h:h+1], scaler)[0]) for h in range(FORECAST_HORIZON)],
        'lower_aqi'     : [float(inverse_aqi(lo_s[h:h+1],   scaler)[0]) for h in range(FORECAST_HORIZON)],
        'upper_aqi'     : [float(inverse_aqi(hi_s[h:h+1],   scaler)[0]) for h in range(FORECAST_HORIZON)],
    }

def plot_batch_predictions(node_name: str, df: pd.DataFrame) -> None:
    """Actual vs predicted AQI for h+1 and h+4, first 200 samples."""
    n     = min(200, len(df))
    color = NODE_COLORS.get(node_name, '#1565C0')

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

    for ax, h, label in zip(axes, [1, 4], ['h+1 (+30 min)', 'h+4 (+2 hr)']):
        actual = df[f'AQI_actual_h{h}'].values[:n]
        pred   = df[f'AQI_pred_h{h}'].values[:n]
        rmse   = float(np.sqrt(np.mean((actual - pred)**2)))

        ax.plot(actual, color='#333333', lw=1.3, label='Actual AQI')
        ax.plot(pred,   color=color, lw=1.0, ls='--', alpha=0.85, label='Predicted')
        ax.fill_between(range(n),
                        actual - rmse, actual + rmse,
                        alpha=0.07, color='#888888', label='±RMSE band')
        ax.set_title(f'{label}  |  RMSE = {rmse:.2f}', fontweight='bold', fontsize=11)
        ax.set_ylabel('AQI')
        ax.legend(fontsize=8, loc='upper right')
        ax.grid(alpha=0.25)

    axes[-1].set_xlabel('Test sample index')
    plt.suptitle(f'Actual vs Predicted – {NODE_LABELS[node_name]} (FedProx global model)',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, f'{node_name}_actual_vs_pred.png')
    plt.savefig(path, dpi=145, bbox_inches='tight')
    plt.close()
    print(f"    ✅  Saved → {path}")


def plot_live_forecast(forecast: dict, node_name: str) -> None:
    """Plot a single live forecast with uncertainty band."""
    mins   = forecast['minutes_ahead']
    mean   = forecast['mean_aqi']
    lower  = forecast['lower_aqi']
    upper  = forecast['upper_aqi']
    color  = NODE_COLORS.get(node_name, '#1565C0')

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(mins, mean,  color=color, lw=2.2, marker='o', ms=7, label='Forecast')
    ax.fill_between(mins, lower, upper, alpha=0.18, color=color, label='90% CI')
    for m, v in zip(mins, mean):
        ax.annotate(f'{v:.1f}', (m, v), textcoords='offset points',
                    xytext=(0, 9), ha='center', fontsize=9)

    # AQI category reference lines
    for level, label, col in [(50,'Good','#2E7D32'), (100,'Moderate','#F9A825'), (200,'Unhealthy','#C62828')]:
        ax.axhline(level, color=col, lw=0.8, ls=':', alpha=0.6)
        ax.text(mins[-1] + 3, level, label, color=col, fontsize=8, va='center')

    ax.set_xticks(mins)
    ax.set_xticklabels([f'+{m}min' for m in mins])
    ax.set_xlabel('Forecast horizon')
    ax.set_ylabel('Predicted AQI')
    ax.set_title(f'Live AQI Forecast – {NODE_LABELS[node_name]}',
                 fontweight='bold', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, f'{node_name}_live_forecast.png')
    plt.savefig(path, dpi=145, bbox_inches='tight')
    plt.close()
    print(f"    ✅  Saved → {path}")


if __name__ == '__main__':
    print("=" * 65)
    print("  Phase 5 – End-to-End Inference Pipeline")
    print(f"  Model: {MODEL_NAME} (FedProx global)")
    print("=" * 65)

    model = load_global_model()
    model.eval()
    print(f"  Global model loaded from results/federated/checkpoints/global_FedProx.pt")

    for node in NODE_FILES:
        print(f"\n  ── {NODE_LABELS[node]} ──────────────────────────────")

        # ── Batch prediction ──────────────────────────────────────────────
        df = batch_predict(node, model)
        print(f"    Batch: {len(df)} test windows predicted → CSV saved")
        plot_batch_predictions(node, df)

        # ── Live prediction (last SEQ_LEN rows of that node's data) ──────
        raw_df = load_node_df(DATA_DIR, node)
        raw_df = add_time_features(raw_df)

        # Load node scaler
        import pickle
        sc_path = os.path.join(SCALER_PATH, f'{node}_scaler.pkl')
        with open(sc_path, 'rb') as f:
            scaler = pickle.load(f)

        forecast = live_predict(raw_df, scaler, model)
        print(f"    Live forecast (last 12h of data):")
        for h, mins, mean, lo, hi in zip(
            forecast['horizon_steps'],
            forecast['minutes_ahead'],
            forecast['mean_aqi'],
            forecast['lower_aqi'],
            forecast['upper_aqi'],
        ):
            print(f"      h+{h} (+{mins:3d}min): AQI = {mean:.1f}  "
                  f"[{lo:.1f} – {hi:.1f}]  (90% CI)")
        plot_live_forecast(forecast, node)

    print(f"\n  ✅  All inference results saved → results/inference/")