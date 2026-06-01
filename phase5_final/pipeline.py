"""
phase5_final/pipeline.py
────────────────────────────────────────────────────────────────────────────
End-to-End AQI Forecasting Pipeline

Takes raw sensor readings (as a DataFrame or dict) and returns a 2-hour
AQI forecast (4 steps × 30-min intervals) using the best global model.

Usage
─────
    from phase5_final.pipeline import AQIForecastPipeline

    pipe = AQIForecastPipeline(
        model_weights_path = 'results/federated/checkpoints/global_FedProx.pt',
        scaler_path        = 'data/scalers/node1_june_scaler.pkl',
    )

    # Pass the last 12 hours of readings (24 rows × 30-min intervals)
    forecast = pipe.predict(recent_df)
    # Returns: {'h+30min': 45.2, 'h+60min': 47.8, 'h+90min': 49.1, 'h+120min': 51.3}

Design
──────
  Raw CSV row format (from Airveda sensor):
    CreatedDate, PM2.5_<ID>, PM10_<ID>, AQI_<ID>, Temperature_<ID>,
    Humidity_<ID>, Battery_<ID>

  Pipeline steps:
    1. Accept last SEQ_LEN=24 rows of sensor data
    2. Rename sensor columns (strip sensor ID suffix)
    3. Add cyclical time features (hour_sin/cos, dow_sin/cos)
    4. Scale with the node's fitted MinMaxScaler
    5. Build (1, SEQ_LEN, N_FEATURES) tensor
    6. Run global LSTM model → (1, FORECAST_HORIZON) output
    7. Inverse-transform AQI predictions to original scale
    8. Return labelled forecast dict + confidence note
"""

import os
import sys
import pickle
import warnings
import numpy as np
import pandas as pd
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..'))

from utils.preprocessing import (
    ALL_FEATURES, N_FEATURES, SEQ_LEN, FORECAST_HORIZON,
    TARGET_IDX, TARGET, inverse_aqi,
    add_time_features, SENSOR_FEATURES,
)
from phase3_local_models.models import build_model

DEVICE     = torch.device('cpu')
MODEL_NAME = 'LSTM'

AQI_CATEGORIES = [
    (0,   50,  'Good',              '#2E7D32'),
    (51,  100, 'Satisfactory',      '#8BC34A'),
    (101, 200, 'Moderate',          '#F9A825'),
    (201, 300, 'Poor',              '#E65100'),
    (301, 400, 'Very Poor',         '#C62828'),
    (401, 500, 'Severe',            '#880E4F'),
]

def aqi_category(aqi: float) -> str:
    for lo, hi, label, _ in AQI_CATEGORIES:
        if lo <= aqi <= hi:
            return label
    return 'Severe' if aqi > 400 else 'Good'


class AQIForecastPipeline:
    """
    Wraps the trained global FedProx model for real-time AQI forecasting.

    Parameters
    ----------
    model_weights_path : path to global_FedProx.pt (or any strategy checkpoint)
    scaler_path        : path to a node's scaler .pkl file
                         (use any node — scalers are similar across months;
                          for production, use the node whose sensor you're
                          reading from)
    """

    def __init__(self, model_weights_path: str, scaler_path: str):
        # Load scaler
        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)

        # Build and load model
        self.model = build_model(
            MODEL_NAME, N_FEATURES, FORECAST_HORIZON, SEQ_LEN
        ).to(DEVICE)
        weights = torch.load(model_weights_path,
                             map_location=DEVICE, weights_only=True)
        self.model.load_state_dict(weights)
        self.model.eval()
        print(f"  Pipeline ready: {MODEL_NAME} + FedProx global weights")

    def _prepare_input(self, df: pd.DataFrame) -> torch.Tensor:
        """
        Preprocess a DataFrame of raw sensor readings into a model-ready tensor.

        Accepts either:
          (a) Already-cleaned DataFrame with columns matching SENSOR_FEATURES
          (b) Raw Airveda CSV format with sensor-ID suffixes
        """
        df = df.copy()

        # Strip sensor-ID suffixes if present (e.g. PM2.5_1205250013 → PM2.5)
        rename = {}
        for col in df.columns:
            if col == 'CreatedDate':
                rename[col] = 'timestamp'
            elif any(col.startswith(f) for f in SENSOR_FEATURES):
                rename[col] = col.rsplit('_', 1)[0]
        if rename:
            df = df.rename(columns=rename)

        # Parse timestamp if present
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(
                df['timestamp'], format='%d-%m-%Y %H:%M', errors='coerce'
            )
            df = add_time_features(df)
        else:
            # Synthesize time features as zeros if no timestamp available
            warnings.warn("No timestamp column found. Time features set to 0.")
            for col in ['hour_sin', 'hour_cos', 'dow_sin', 'dow_cos']:
                df[col] = 0.0

        # Check we have all required features
        missing = [f for f in ALL_FEATURES if f not in df.columns]
        if missing:
            raise ValueError(
                f"Input DataFrame missing columns: {missing}\n"
                f"Required: {ALL_FEATURES}"
            )

        # Use the last SEQ_LEN rows
        arr = df[ALL_FEATURES].iloc[-SEQ_LEN:].values.astype(np.float32)
        if len(arr) < SEQ_LEN:
            raise ValueError(
                f"Need at least {SEQ_LEN} rows (= 12 hours at 30-min intervals), "
                f"got {len(arr)}."
            )

        scaled = self.scaler.transform(arr)   # (SEQ_LEN, N_FEATURES)
        return torch.tensor(scaled[np.newaxis], dtype=torch.float32)  # (1, T, F)

    @torch.no_grad()
    def predict(self, df: pd.DataFrame, verbose: bool = True) -> dict:
        """
        Run inference on the last 12 hours of sensor data.

        Parameters
        ----------
        df      : DataFrame with at least 24 rows of sensor readings
        verbose : print forecast table

        Returns
        -------
        dict with keys:
            forecasts   : list of (label, aqi_value, category) per horizon step
            input_aqi   : last known AQI value (from input)
            model       : model name
            strategy    : aggregation strategy used
        """
        x = self._prepare_input(df)

        # Raw model output: (1, FORECAST_HORIZON) scaled
        scaled_pred = self.model(x.to(DEVICE)).cpu().numpy()[0]

        # Inverse-transform to original AQI scale
        aqi_values = inverse_aqi(scaled_pred, self.scaler)

        # Last known AQI for context
        df_clean = df.copy()
        if 'AQI' not in df_clean.columns:
            for col in df_clean.columns:
                if col.startswith('AQI'):
                    df_clean = df_clean.rename(columns={col: 'AQI'})
                    break
        last_aqi = float(df_clean['AQI'].iloc[-1]) if 'AQI' in df_clean.columns else None

        labels    = [f'h+{(h+1)*30}min' for h in range(FORECAST_HORIZON)]
        forecasts = [
            {
                'horizon'  : labels[h],
                'aqi'      : round(float(aqi_values[h]), 1),
                'category' : aqi_category(aqi_values[h]),
            }
            for h in range(FORECAST_HORIZON)
        ]

        if verbose:
            print(f"\n  AQI Forecast (LSTM + FedProx global model)")
            print(f"  {'─'*44}")
            if last_aqi is not None:
                print(f"  Current AQI : {last_aqi:.0f}  ({aqi_category(last_aqi)})")
            print(f"  {'─'*44}")
            for f in forecasts:
                print(f"  {f['horizon']:12s}  AQI = {f['aqi']:6.1f}  [{f['category']}]")
            print(f"  {'─'*44}")

        return {
            'forecasts'  : forecasts,
            'input_aqi'  : last_aqi,
            'model'      : MODEL_NAME,
            'strategy'   : 'FedProx',
        }

    def batch_predict(
        self,
        df:         pd.DataFrame,
        step_size:  int = 1,
    ) -> pd.DataFrame:
        """
        Slide a window across df and predict at each step.
        Useful for backtesting over the full test set.

        Returns a DataFrame with columns:
            step, h1_pred, h2_pred, h3_pred, h4_pred,
            h1_true, h2_true, h3_true, h4_true  (if AQI column present)
        """
        rows    = []
        n       = len(df)
        has_aqi = 'AQI' in df.columns or any(
            c.startswith('AQI') for c in df.columns
        )

        for i in range(SEQ_LEN, n - FORECAST_HORIZON + 1, step_size):
            window = df.iloc[i - SEQ_LEN: i]
            result = self.predict(window, verbose=False)
            row    = {'step': i}
            for h, fc in enumerate(result['forecasts']):
                row[f'h{h+1}_pred'] = fc['aqi']
            if has_aqi:
                future_aqi = df['AQI'].iloc[i: i + FORECAST_HORIZON].values \
                             if 'AQI' in df.columns else None
                if future_aqi is not None and len(future_aqi) == FORECAST_HORIZON:
                    for h in range(FORECAST_HORIZON):
                        row[f'h{h+1}_true'] = float(future_aqi[h])
            rows.append(row)

        return pd.DataFrame(rows)
