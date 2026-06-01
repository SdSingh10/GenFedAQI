# AQI Federated Learning Project
### Federated Learning Framework for Secure AQI Prediction with GAN Augmentation

---

## Project Overview

This project implements a **Federated Learning framework for Air Quality Index (AQI) prediction** using real IoT sensor data. The system:

- Treats each month of data as a **separate federated node** (simulating distributed IoT sensors)
- Uses **GAN-based augmentation** to generate synthetic time-series data per node
- Compares **5 deep learning models** locally before federation
- Compares **3 federated learning strategies** (Phase 4)
- Predicts **AQI for the next 2 hours** (4 × 30-min steps ahead)

### Federated Node Mapping
| Node | Data File | Period |
|------|-----------|--------|
| Node 1 | `airveda_data_june2025.csv` | June 2025 |
| Node 2 | `airveda_data_july2025.csv` | July 2025 |
| Node 3 | `airveda_data_aug_2025.csv` | August 2025 |
| Node 4 | `airveda_data_sept2025.csv` | September 2025 |

---

## Project Structure

```
aqi_federated/
│
├── data/
│   ├── raw/                  ← PUT YOUR 4 CSV FILES HERE
│   ├── augmented/            ← GAN-generated synthetic data (auto-created)
│   └── scalers/              ← Saved MinMaxScaler objects (auto-created)
│
├── utils/
│   └── preprocessing.py      ← Shared data loading & feature engineering
│
├── phase1_eda/
│   └── eda.py                ← Exploratory Data Analysis
│
├── phase2_gan/
│   └── gan_augment.py        ← GAN training & synthetic data generation
│
├── phase3_local_models/
│   ├── models.py             ← LSTM, GRU, BiLSTM, CNN-LSTM, Transformer
│   ├── dataset.py            ← PyTorch Dataset & DataLoader helpers
│   └── train_local.py        ← Train & compare all models per node
│
├── results/                  ← All plots and CSVs (auto-created)
│   ├── eda/
│   ├── gan/
│   └── local_models/
│
├── requirements.txt
└── README.md
```

---

## Setup Instructions (VS Code)

### Step 1 – Open the project
```bash
# Open VS Code terminal (Ctrl + `)
cd path/to/aqi_federated
```

### Step 2 – Create a virtual environment
```bash
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Mac/Linux)
source venv/bin/activate
```

### Step 3 – Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4 – Put your CSV files in place
Copy all 4 CSV files to `data/raw/`:
```
data/raw/airveda_data_june2025.csv
data/raw/airveda_data_july2025.csv
data/raw/airveda_data_aug_2025.csv
data/raw/airveda_data_sept2025.csv
```

---

## Running the Project

> **Important**: Always run scripts from the **project root** (`aqi_federated/`), not from inside a subfolder.

### Phase 1 – Exploratory Data Analysis
```bash
python phase1_eda/eda.py
```
**What it does:**
- Loads all 4 node CSVs
- Generates 6 plots (time series, distributions, diurnal patterns, correlations, boxplots, rolling averages)
- Prints summary statistics and missing value report

**Output:** `results/eda/01_*.png … 06_*.png`

---

### Phase 2 – GAN Data Augmentation
```bash
python phase2_gan/gan_augment.py
```
**What it does:**
- Trains a Recurrent GAN (GRU-based Generator + Discriminator) per node
- Generates 500 synthetic time-series windows per node
- Saves augmented data as `.npz` files

**Output:**
- `data/augmented/node1_june_synthetic.npz` (and 3 others)
- `results/gan/<node>_loss.png`
- `results/gan/<node>_real_vs_synth.png`

**Expected time:** ~10–20 minutes on CPU (300 epochs × 4 nodes)

---

### Phase 3 – Local Model Comparison
```bash
python phase3_local_models/train_local.py
```
**What it does:**
- Trains 5 models (LSTM, GRU, BiLSTM, CNN-LSTM, Transformer) on each of 4 nodes
- Uses GAN-augmented training data automatically
- Evaluates on held-out test set: RMSE, MAE, R²
- Generates comparison plots and summary CSV

**Output:**
- `results/local_models/metrics_summary.csv`  ← **Report this to Claude**
- `results/local_models/best_models_per_node.csv`
- `results/local_models/<node>_model_comparison.png`
- `results/local_models/<node>_predictions.png`
- `results/local_models/<node>_horizon_rmse.png`

**Expected time:** ~30–60 minutes on CPU (80 epochs × 5 models × 4 nodes)

---

## Model Architectures

| Model | Description | Parameters (approx) |
|-------|-------------|---------------------|
| **LSTM** | Stacked 2-layer LSTM + MLP head | ~100K |
| **GRU** | Stacked 2-layer GRU + MLP head | ~75K (faster) |
| **BiLSTM** | Bidirectional LSTM (reads both directions) | ~85K |
| **CNN-LSTM** | 1D CNN feature extractor → LSTM | ~95K |
| **Transformer** | Multi-head self-attention encoder | ~60K |

---

## Input/Output Configuration

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `SEQ_LEN` | 24 steps | 12 hours of look-back (30-min intervals) |
| `FORECAST_HORIZON` | 4 steps | 2 hours ahead prediction |
| `N_FEATURES` | 9 | PM2.5, PM10, AQI, Temp, Humidity + 4 time features |
| `TARGET` | AQI | What we're predicting |

---

## What to Report After Phase 3

After running Phase 3, open `results/local_models/metrics_summary.csv` and share:
1. Which model had the **lowest RMSE_avg** per node
2. The full table printed at the end of the run
3. Any interesting patterns (e.g., Transformer worse than GRU?)

Claude will then provide **Phase 4 – Federated Learning** code comparing:
- **FedAvg** – Federated Averaging (baseline)
- **FedProx** – FedAvg + proximal regularization term
- **FedAdam** – Server-side Adam optimizer for aggregation

---

## Architecture Reference

```
[IoT Node 1 (June)]  [IoT Node 2 (July)]  [IoT Node 3 (Aug)]  [IoT Node 4 (Sept)]
       ↓                     ↓                    ↓                     ↓
  Local GAN             Local GAN             Local GAN             Local GAN
  Augments data         Augments data         Augments data         Augments data
       ↓                     ↓                    ↓                    ↓
  Local LSTM/GRU...    Local LSTM/GRU...     Local LSTM/GRU...    Local LSTM/GRU...
  (Phase 3)             (Phase 3)             (Phase 3)             (Phase 3)
       ↓                     ↓                    ↓                    ↓
  Encrypted weights    Encrypted weights     Encrypted weights    Encrypted weights
       └──────────────────────┬────────────────────┘
                              ↓
                   Federated Aggregation Server
                   (FedAvg / FedProx / FedAdam)
                              ↓
                      Global Model → All Nodes
```

---

## Tips for VS Code

- Install the **Python** extension and select the `venv` interpreter (bottom-left)
- Use **Run and Debug** (F5) or the terminal to run scripts
- View plots by opening the `results/` folder in VS Code's Explorer
- If you see `ModuleNotFoundError`, make sure your venv is activated and you're running from the project root
