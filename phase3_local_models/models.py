"""
phase3_local_models/models.py
────────────────────────────────────────────────────────────────────────────
Five time-series forecasting architectures compared in Phase 3.

All models accept:
    x  : (B, SEQ_LEN, N_FEATURES)  – MinMax-scaled input window
Output:
    y  : (B, FORECAST_HORIZON)      – predicted scaled AQI for next 4 steps

Models
──────
  1. LSTM        – Vanilla stacked LSTM
  2. GRU         – Stacked GRU (faster, fewer parameters than LSTM)
  3. BiLSTM      – Bidirectional LSTM (reads sequence both ways)
  4. CNN-LSTM    – 1-D CNN feature extractor → LSTM temporal model
  5. Transformer – Multi-head self-attention encoder with positional encoding

Use build_model(name, n_features, forecast_horizon, seq_len) to
instantiate any architecture by name.
"""

import math
import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────────────────────
# 1. LSTM
# ─────────────────────────────────────────────────────────────────────────────

class LSTMModel(nn.Module):
    """
    Stacked LSTM followed by a two-layer MLP projection head.
    The last hidden state drives the multi-step forecast.
    """
    def __init__(
        self,
        n_features:       int,
        forecast_horizon: int,
        hidden:    int = 128,
        n_layers:  int = 2,
        dropout: float = 0.25,
        **kwargs,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            n_features, hidden, n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, forecast_horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])   # last timestep → forecast


# ─────────────────────────────────────────────────────────────────────────────
# 2. GRU
# ─────────────────────────────────────────────────────────────────────────────

class GRUModel(nn.Module):
    """
    Stacked GRU.  Fewer parameters than LSTM, often trains faster on CPU.
    """
    def __init__(
        self,
        n_features:       int,
        forecast_horizon: int,
        hidden:    int = 128,
        n_layers:  int = 2,
        dropout: float = 0.25,
        **kwargs,
    ):
        super().__init__()
        self.gru = nn.GRU(
            n_features, hidden, n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, forecast_horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])


# ─────────────────────────────────────────────────────────────────────────────
# 3. BiLSTM
# ─────────────────────────────────────────────────────────────────────────────

class BiLSTMModel(nn.Module):
    """
    Bidirectional LSTM: processes the sequence left→right AND right→left.
    Concatenates both directions → richer representation.
    """
    def __init__(
        self,
        n_features:       int,
        forecast_horizon: int,
        hidden:    int = 64,
        n_layers:  int = 2,
        dropout: float = 0.25,
        **kwargs,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            n_features, hidden, n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, 64),  # × 2 because bidirectional
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, forecast_horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


# ─────────────────────────────────────────────────────────────────────────────
# 4. CNN-LSTM
# ─────────────────────────────────────────────────────────────────────────────

class CNNLSTMModel(nn.Module):
    """
    Two 1-D convolutional layers extract local temporal patterns,
    then an LSTM captures long-range dependencies.

    Conv operates on (B, F, T) [channels-first], then we transpose
    back to (B, T, C) for the LSTM.
    """
    def __init__(
        self,
        n_features:       int,
        forecast_horizon: int,
        hidden:    int = 128,
        n_layers:  int = 1,
        dropout: float = 0.25,
        seq_len:   int = 24,
        **kwargs,
    ):
        super().__init__()
        cnn_out_ch = 64
        self.cnn = nn.Sequential(
            nn.Conv1d(n_features, 32,       kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(32,         cnn_out_ch, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(
            cnn_out_ch, hidden, n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Linear(64, forecast_horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)        # (B, T, F) → (B, F, T)
        x = self.cnn(x)               # (B, 64, T)
        x = x.permute(0, 2, 1)        # (B, T, 64)
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


# ─────────────────────────────────────────────────────────────────────────────
# 5. Transformer
# ─────────────────────────────────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding added to token embeddings."""
    def __init__(self, d_model: int, max_len: int = 200, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe  = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, :x.size(1)])


class TransformerModel(nn.Module):
    """
    Small Transformer encoder stack for time-series forecasting.
    d_model must be divisible by nhead (default: 64 / 4 = 16 each).
    """
    def __init__(
        self,
        n_features:        int,
        forecast_horizon:  int,
        d_model:    int = 64,
        nhead:      int = 4,
        num_layers: int = 2,
        ff_dim:     int = 128,
        dropout:  float = 0.1,
        seq_len:    int = 24,
        **kwargs,
    ):
        super().__init__()
        assert d_model % nhead == 0, \
            f"d_model ({d_model}) must be divisible by nhead ({nhead})"

        self.input_proj  = nn.Linear(n_features, d_model)
        self.pos_enc     = PositionalEncoding(d_model, max_len=seq_len + 10,
                                              dropout=dropout)
        enc_layer        = nn.TransformerEncoderLayer(
            d_model, nhead, ff_dim, dropout,
            batch_first=True, norm_first=True,   # pre-norm for stability
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers)
        self.head        = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Linear(64, forecast_horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)   # (B, T, d_model)
        x = self.pos_enc(x)
        x = self.transformer(x)
        return self.head(x[:, -1, :])


# ─────────────────────────────────────────────────────────────────────────────
# Registry & factory
# ─────────────────────────────────────────────────────────────────────────────

MODEL_REGISTRY: dict[str, type] = {
    'LSTM'        : LSTMModel,
    'GRU'         : GRUModel,
    'BiLSTM'      : BiLSTMModel,
    'CNN-LSTM'    : CNNLSTMModel,
    'Transformer' : TransformerModel,
}


def build_model(
    name:             str,
    n_features:       int,
    forecast_horizon: int,
    seq_len:          int,
) -> nn.Module:
    """
    Instantiate a model by name.

    Parameters
    ----------
    name             : one of MODEL_REGISTRY keys
    n_features       : number of input features (= len(ALL_FEATURES))
    forecast_horizon : number of future AQI steps to predict
    seq_len          : look-back window length

    Returns
    -------
    nn.Module  (not yet moved to device)
    """
    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. "
            f"Choose from: {list(MODEL_REGISTRY.keys())}"
        )
    cls = MODEL_REGISTRY[name]
    return cls(
        n_features=n_features,
        forecast_horizon=forecast_horizon,
        seq_len=seq_len,
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
