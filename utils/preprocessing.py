import os
import pickle

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# ── Prediction configuration ─────────────────────────────────────────────────
SEQ_LEN          = 24   # 12 h look-back
FORECAST_HORIZON = 4    # 2 h look-ahead
WINDOW_LEN       = SEQ_LEN + FORECAST_HORIZON  # 28 steps  (used by GAN)

# ── Feature lists ─────────────────────────────────────────────────────────────
SENSOR_FEATURES = ['PM2.5', 'PM10', 'AQI', 'Temperature', 'Humidity']
TIME_FEATURES   = ['hour_sin', 'hour_cos', 'dow_sin', 'dow_cos']
ALL_FEATURES    = SENSOR_FEATURES + TIME_FEATURES   # length = 9
N_FEATURES      = len(ALL_FEATURES)

TARGET          = 'AQI'
TARGET_IDX      = ALL_FEATURES.index(TARGET)        # index 2

# ── Node → file mapping ───────────────────────────────────────────────────────
NODE_FILES = {
    'node1_june' : 'airveda_data_june_2025.csv',
    'node2_july' : 'airveda_data_july_2025.csv',
    'node3_aug'  : 'airveda_data_aug_2025.csv',
    'node4_sept' : 'airveda_data_sept_2025.csv',
}

NODE_LABELS = {
    'node1_june' : 'Node 1 – June 2025',
    'node2_july' : 'Node 2 – July 2025',
    'node3_aug'  : 'Node 3 – Aug  2025',
    'node4_sept' : 'Node 4 – Sept 2025',
}

# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _rename_sensor_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strip the sensor-ID suffix from column names.
    e.g. 'PM2.5_1205250013' → 'PM2.5', 'AQI_1205250013' → 'AQI'
    """
    mapping = {}
    for col in df.columns:
        if col == 'CreatedDate':
            mapping[col] = 'timestamp'
        else:
            # rsplit on '_' once from the right → drops sensor ID
            mapping[col] = col.rsplit('_', 1)[0]
    return df.rename(columns=mapping)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def load_node_df(data_dir: str, node_name: str) -> pd.DataFrame:
    """
    Load one node's CSV, clean column names, parse timestamps,
    sort chronologically, drop Battery column, interpolate gaps.

    Returns a tidy DataFrame with columns:
        timestamp, PM2.5, PM10, AQI, Temperature, Humidity
    """
    path = os.path.join(data_dir, NODE_FILES[node_name])
    df   = pd.read_csv(path)
    df   = _rename_sensor_columns(df)

    df['timestamp'] = pd.to_datetime(df['timestamp'], format='%d-%m-%Y %H:%M')
    df = df.sort_values('timestamp').reset_index(drop=True)
    df = df.drop(columns=['Battery'], errors='ignore')

    # Linear interpolation for missing values, then forward/back fill edges
    df[SENSOR_FEATURES] = (
        df[SENSOR_FEATURES]
        .interpolate(method='linear')
        .ffill()
        .bfill()
    )
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Append 4 cyclical time features so the model understands
    time-of-day and day-of-week patterns without ordinal bias.
    """
    df = df.copy()
    df['hour_sin'] = np.sin(2 * np.pi * df['timestamp'].dt.hour       / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['timestamp'].dt.hour       / 24)
    df['dow_sin']  = np.sin(2 * np.pi * df['timestamp'].dt.dayofweek  /  7)
    df['dow_cos']  = np.cos(2 * np.pi * df['timestamp'].dt.dayofweek  /  7)
    return df


def make_sequences(arr: np.ndarray):
    """
    Slide a window over the (T, N_FEATURES) scaled array and create:
        X : (N, SEQ_LEN, N_FEATURES)   – input features
        y : (N, FORECAST_HORIZON)       – AQI targets (scaled)

    The GAN also uses the raw full windows:
        windows : (N, WINDOW_LEN, N_FEATURES)
    """
    X, y, windows = [], [], []
    for i in range(len(arr) - WINDOW_LEN + 1):
        window = arr[i : i + WINDOW_LEN]
        X.append(window[:SEQ_LEN])
        y.append(window[SEQ_LEN:, TARGET_IDX])
        windows.append(window)
    return (
        np.array(X,       dtype=np.float32),
        np.array(y,       dtype=np.float32),
        np.array(windows, dtype=np.float32),
    )


def prepare_node(
    data_dir:   str,
    node_name:  str,
    scaler_dir: str | None = None,
) -> dict:
    df     = load_node_df(data_dir, node_name)
    df     = add_time_features(df)
    arr    = df[ALL_FEATURES].values.astype(np.float32)

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(arr)

    if scaler_dir:
        os.makedirs(scaler_dir, exist_ok=True)
        spath = os.path.join(scaler_dir, f'{node_name}_scaler.pkl')
        with open(spath, 'wb') as f:
            pickle.dump(scaler, f)

    X, y, windows = make_sequences(scaled)

    n   = len(X)
    t1  = int(n * 0.70)
    t2  = int(n * 0.85)

    return {
        'node'          : node_name,
        'X_train'       : X[:t1],
        'y_train'       : y[:t1],
        'X_val'         : X[t1:t2],
        'y_val'         : y[t1:t2],
        'X_test'        : X[t2:],
        'y_test'        : y[t2:],
        'windows_train' : windows[:t1],    # full WINDOW_LEN windows for GAN
        'scaler'        : scaler,
        'df'            : df,
        'scaled'        : scaled,
    }


def inverse_aqi(values: np.ndarray, scaler: MinMaxScaler) -> np.ndarray:
    """
    Inverse-transform a 1-D array of scaled AQI values back to
    the original AQI scale using the node's fitted scaler.
    """
    values  = np.asarray(values, dtype=np.float32).ravel()
    dummy   = np.zeros((len(values), N_FEATURES), dtype=np.float32)
    dummy[:, TARGET_IDX] = values
    return scaler.inverse_transform(dummy)[:, TARGET_IDX]


def load_scaler(scaler_dir: str, node_name: str) -> MinMaxScaler:
    path = os.path.join(scaler_dir, f'{node_name}_scaler.pkl')
    with open(path, 'rb') as f:
        return pickle.load(f)
