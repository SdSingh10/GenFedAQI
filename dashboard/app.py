"""
dashboard/app.py
────────────────────────────────────────────────────────────────
Flask backend for the AQI Dashboard.

Loads the trained FedProx global LSTM model and exposes two endpoints:

  POST /predict
      Body: { "readings": [ {pm25, pm10, aqi, temp, hum, timestamp}, ... ] }
      Needs at least 24 rows (12 hours of 30-min data).
      Returns 4-step AQI forecast with 90% confidence intervals
      via Monte Carlo Dropout (30 passes).

  GET /health
      Returns model status and server info.

Run from project root:
    python dashboard/app.py

Then open  http://localhost:5000  in your browser.
"""

import os, sys, pickle, json
import numpy as np

_HERE    = os.path.dirname(os.path.abspath(__file__))
_ROOT    = os.path.join(_HERE, '..')
sys.path.insert(0, _ROOT)

import torch
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

from utils.preprocessing import (
    ALL_FEATURES, N_FEATURES, SEQ_LEN, FORECAST_HORIZON,
    TARGET_IDX, inverse_aqi, NODE_FILES,
)
from phase3_local_models.models import build_model

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH  = os.path.join(_ROOT, 'results', 'federated', 'checkpoints', 'global_FedProx.pt')
SCALER_DIR  = os.path.join(_ROOT, 'data', 'scalers')
MC_SAMPLES  = 30
DEVICE      = torch.device('cpu')

app = Flask(__name__, static_folder='static')
CORS(app)   # allow the HTML page to call this server

# ── Load model once at startup ────────────────────────────────────────────────
print("Loading FedProx global model…")
model = build_model('LSTM', N_FEATURES, FORECAST_HORIZON, SEQ_LEN).to(DEVICE)

if not os.path.exists(MODEL_PATH):
    print(f"  WARNING: checkpoint not found at {MODEL_PATH}")
    print("  Run phase4_federated/train_federated.py first.")
    MODEL_LOADED = False
else:
    state = torch.load(MODEL_PATH, map_location='cpu', weights_only=True)
    model.load_state_dict(state)
    model.eval()
    MODEL_LOADED = True
    print("  Model loaded successfully.")

# Load any node scaler (all share same feature space — use node1 scaler)
scaler = None
for node in NODE_FILES:
    sp = os.path.join(SCALER_DIR, f'{node}_scaler.pkl')
    if os.path.exists(sp):
        with open(sp, 'rb') as f:
            scaler = pickle.load(f)
        print(f"  Scaler loaded from {node}.")
        break

if scaler is None:
    print("  WARNING: No scaler found. Run phase2_gan/gan_augment.py first.")


# ── Monte Carlo Dropout ───────────────────────────────────────────────────────
def mc_predict(x: torch.Tensor):
    """
    30 stochastic forward passes with dropout kept active.
    Returns mean, p5, p95 — each shape (FORECAST_HORIZON,) in scaled space.
    """
    model.train()          # keeps dropout ON
    preds = []
    with torch.no_grad():
        for _ in range(MC_SAMPLES):
            preds.append(model(x).cpu().numpy())
    model.eval()
    arr = np.array(preds).squeeze(1)   # (30, 4)
    return arr.mean(0), np.percentile(arr, 5, axis=0), np.percentile(arr, 95, axis=0)


# ── Helpers ───────────────────────────────────────────────────────────────────
def add_time_features(readings: list[dict]) -> np.ndarray:
    """
    Build (N, 9) feature array from a list of reading dicts.
    Each dict must have: pm25, pm10, aqi, temp, hum, timestamp (ISO string).
    """
    import re
    from datetime import datetime

    rows = []
    for r in readings:
        ts_raw = r.get('timestamp', '')
        # Try multiple timestamp formats
        ts = None
        for fmt in ('%Y-%m-%dT%H:%M:%S.%fZ', '%Y-%m-%dT%H:%M:%SZ',
                    '%Y-%m-%dT%H:%M:%S',      '%d-%m-%Y %H:%M',
                    '%Y-%m-%d %H:%M:%S',      '%Y-%m-%d %H:%M'):
            try:
                ts = datetime.strptime(str(ts_raw)[:19], fmt[:len(str(ts_raw)[:19])])
                break
            except Exception:
                continue
        if ts is None:
            ts = datetime.now()

        h   = ts.hour
        dow = ts.weekday()
        rows.append([
            float(r.get('pm25', 0)),
            float(r.get('pm10', 0)),
            float(r.get('aqi',  0)),
            float(r.get('temp', 30)),
            float(r.get('hum',  50)),
            np.sin(2 * np.pi * h   / 24),
            np.cos(2 * np.pi * h   / 24),
            np.sin(2 * np.pi * dow /  7),
            np.cos(2 * np.pi * dow /  7),
        ])
    return np.array(rows, dtype=np.float32)


def aqi_category(v: float) -> str:
    if v <= 50:  return 'Good'
    if v <= 100: return 'Moderate'
    if v <= 150: return 'Unhealthy for Sensitive Groups'
    if v <= 200: return 'Unhealthy'
    if v <= 300: return 'Very Unhealthy'
    return 'Hazardous'


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    """Serve the dashboard HTML."""
    return send_from_directory(os.path.dirname(__file__), 'index.html')


@app.route('/health')
def health():
    return jsonify({
        'status'       : 'ok',
        'model_loaded' : MODEL_LOADED,
        'scaler_loaded': scaler is not None,
        'model'        : 'LSTM (FedProx global)',
        'location'     : 'NIT Jalandhar',
        'seq_len'      : SEQ_LEN,
        'horizon'      : FORECAST_HORIZON,
    })


@app.route('/predict', methods=['POST'])
def predict():
    if not MODEL_LOADED:
        return jsonify({'error': 'Model not loaded. Run phase4_federated/train_federated.py first.'}), 503
    if scaler is None:
        return jsonify({'error': 'Scaler not found. Run phase2_gan/gan_augment.py first.'}), 503

    data     = request.get_json(force=True)
    readings = data.get('readings', [])

    if len(readings) < SEQ_LEN:
        return jsonify({
            'error': f'Need at least {SEQ_LEN} readings ({SEQ_LEN * 0.5:.0f} hours). Got {len(readings)}.'
        }), 400

    # Use the most recent SEQ_LEN readings
    recent   = readings[-SEQ_LEN:]
    arr      = add_time_features(recent)          # (24, 9)
    scaled   = scaler.transform(arr)              # MinMax scale
    x        = torch.tensor(scaled[None, ...], dtype=torch.float32)  # (1, 24, 9)

    mean_s, lo_s, hi_s = mc_predict(x)

    forecasts = []
    for h in range(FORECAST_HORIZON):
        aqi_mean = float(inverse_aqi(mean_s[h:h+1], scaler)[0])
        aqi_lo   = float(inverse_aqi(lo_s[h:h+1],   scaler)[0])
        aqi_hi   = float(inverse_aqi(hi_s[h:h+1],   scaler)[0])
        forecasts.append({
            'step'    : h + 1,
            'minutes' : (h + 1) * 30,
            'aqi'     : round(max(0, aqi_mean), 1),
            'ci_low'  : round(max(0, aqi_lo),   1),
            'ci_high' : round(max(0, aqi_hi),   1),
            'category': aqi_category(aqi_mean),
        })

    current_aqi = float(recent[-1].get('aqi', 0))
    return jsonify({
        'success'     : True,
        'model'       : 'FedProx LSTM (trained on NIT Jalandhar IoT data)',
        'current_aqi' : current_aqi,
        'forecasts'   : forecasts,
    })


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\n" + "="*55)
    print("  AQI Dashboard — NIT Jalandhar")
    print("  Open http://localhost:5000 in your browser")
    print("="*55 + "\n")
    app.run(debug=False, host='0.0.0.0', port=5000)
