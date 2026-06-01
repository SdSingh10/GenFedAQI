"""
phase4_federated/client.py
────────────────────────────────────────────────────────────────────────────
Federated Learning Client

Each client (= IoT node = one month of data) holds:
  - Its local dataset (real + GAN-augmented)
  - A LOCAL copy of the current global model weights
  - A local optimizer

During each federated round the server sends global weights → the client
trains for LOCAL_EPOCHS → returns updated weight deltas to the server.

The client also supports FedProx by accepting a proximal_mu parameter
that adds a penalty term keeping local weights close to the global anchor.
"""

import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from phase3_local_models.models  import build_model, count_parameters
from phase3_local_models.dataset import AQIDataset
from utils.preprocessing import (
    N_FEATURES, SEQ_LEN, FORECAST_HORIZON,
    NODE_LABELS, inverse_aqi,
)

# ── Constants ─────────────────────────────────────────────────────────────────
LOCAL_EPOCHS = 5       # local update steps per round
BATCH_SIZE   = 32
LR           = 5e-4    # lower than phase-3 LR (global model already pre-adapted)
DEVICE       = torch.device('cpu')
MODEL_NAME   = 'LSTM'  # winner from Phase 3


class FederatedClient:
    """
    Represents one IoT sensor node in the federated network.

    Parameters
    ----------
    node_name   : identifier (e.g. 'node1_june')
    node_data   : dict returned by prepare_node() (contains X_train, y_train…)
    aug_dir     : path to GAN-augmented .npz files
    proximal_mu : FedProx coefficient (0.0 = vanilla FedAvg)
    """

    def __init__(
        self,
        node_name:    str,
        node_data:    dict,
        aug_dir:      str,
        proximal_mu:  float = 0.0,
    ):
        self.node_name   = node_name
        self.scaler      = node_data['scaler']
        self.proximal_mu = proximal_mu

        # ── Dataset (real + synthetic) ────────────────────────────────────────
        X_tr = node_data['X_train']
        y_tr = node_data['y_train']
        X_va = node_data['X_val']
        y_va = node_data['y_val']
        X_te = node_data['X_test']
        y_te = node_data['y_test']

        import os
        synth_path = os.path.join(aug_dir, f'{node_name}_synthetic.npz')
        if os.path.exists(synth_path):
            synth = np.load(synth_path)
            X_tr  = np.concatenate([X_tr, synth['X_synth']], axis=0)
            y_tr  = np.concatenate([y_tr, synth['y_synth']], axis=0)

        self.n_train = len(X_tr)   # used for weighted averaging

        self.train_loader = DataLoader(
            AQIDataset(X_tr, y_tr),
            batch_size=BATCH_SIZE, shuffle=True, drop_last=False, num_workers=0,
        )
        self.val_loader = DataLoader(
            AQIDataset(X_va, y_va),
            batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
        )
        self.test_loader = DataLoader(
            AQIDataset(X_te, y_te),
            batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
        )

        # ── Local model (initialised; weights will come from server) ──────────
        self.model = build_model(
            MODEL_NAME, N_FEATURES, FORECAST_HORIZON, SEQ_LEN
        ).to(DEVICE)

    # ─────────────────────────────────────────────────────────────────────────
    # Weight I/O
    # ─────────────────────────────────────────────────────────────────────────

    def set_weights(self, global_weights: dict) -> None:
        """
        Load a deep copy of the global model's state_dict into the local model.
        Deep copy is essential — otherwise modifications to local weights would
        silently mutate the server's copy (shared dict reference in CPython).
        """
        self.model.load_state_dict(copy.deepcopy(global_weights))

    def get_weights(self) -> dict:
        """Return the local model's current state_dict (CPU tensors)."""
        return {k: v.cpu().clone() for k, v in self.model.state_dict().items()}

    # ─────────────────────────────────────────────────────────────────────────
    # Local training
    # ─────────────────────────────────────────────────────────────────────────

    def local_train(self, global_weights: dict) -> tuple[dict, float]:
        """
        Run LOCAL_EPOCHS of local SGD, optionally with the FedProx
        proximal term.

        Returns
        -------
        updated_weights : state_dict after local training
        train_loss      : average MSE loss over the final local epoch
        """
        self.set_weights(global_weights)

        # Keep a frozen snapshot of the global anchor for FedProx
        global_anchor = (
            {k: v.clone() for k, v in self.model.state_dict().items()}
            if self.proximal_mu > 0
            else None
        )

        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=LR, weight_decay=1e-5
        )
        criterion = nn.MSELoss()
        self.model.train()
        epoch_loss = 0.0

        for epoch in range(LOCAL_EPOCHS):
            batch_loss = 0.0
            for X_b, y_b in self.train_loader:
                X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
                pred = self.model(X_b)
                loss = criterion(pred, y_b)

                # ── FedProx proximal term ─────────────────────────────────────
                if self.proximal_mu > 0 and global_anchor is not None:
                    prox = 0.0
                    for name, param in self.model.named_parameters():
                        if name in global_anchor:
                            prox += (param - global_anchor[name].to(DEVICE)).pow(2).sum()
                    loss = loss + (self.proximal_mu / 2.0) * prox

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                batch_loss += loss.item()

            epoch_loss = batch_loss / len(self.train_loader)

        return self.get_weights(), epoch_loss

    # ─────────────────────────────────────────────────────────────────────────
    # Evaluation
    # ─────────────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def evaluate(self, weights: dict | None = None) -> dict:
        """
        Evaluate on val and test sets.  If weights is provided, loads them first.

        Returns a dict with val_loss, test_loss, y_true (test), y_pred (test).
        """
        if weights is not None:
            self.set_weights(weights)

        criterion = nn.MSELoss()
        self.model.eval()

        val_loss = 0.0
        for X_b, y_b in self.val_loader:
            val_loss += criterion(
                self.model(X_b.to(DEVICE)), y_b.to(DEVICE)
            ).item()
        val_loss /= len(self.val_loader)

        preds, trues = [], []
        test_loss = 0.0
        for X_b, y_b in self.test_loader:
            pred = self.model(X_b.to(DEVICE))
            test_loss += criterion(pred, y_b.to(DEVICE)).item()
            preds.append(pred.cpu().numpy())
            trues.append(y_b.numpy())

        test_loss /= len(self.test_loader)
        return {
            'val_loss'  : val_loss,
            'test_loss' : test_loss,
            'y_true'    : np.concatenate(trues),
            'y_pred'    : np.concatenate(preds),
        }
