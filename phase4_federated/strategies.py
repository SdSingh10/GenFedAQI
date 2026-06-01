"""
phase4_federated/strategies.py
────────────────────────────────────────────────────────────────────────────
Three Federated Learning Aggregation Strategies

FedAvg   (McMahan et al., 2017)
    Standard weighted average of client weights.
    Weight of each client is proportional to its local training-set size.
    Simple, communication-efficient, baseline for all FL comparisons.

FedProx  (Li et al., 2020)
    Identical aggregation to FedAvg, but clients add a proximal term
    (μ/2 ‖w − w_global‖²) to their local loss. This restrains local
    updates from drifting too far from the global model — crucial for
    heterogeneous (non-IID) data, as seen in this project's nodes.
    The proximal_mu parameter is handled inside FederatedClient.

FedAdam  (Reddi et al., 2021 – "Adaptive Federated Optimization")
    Replaces the simple averaging step with a server-side Adam update.
    After aggregating pseudo-gradients Δw = w_avg − w_global, the server
    applies Adam's bias-corrected moment estimates to compute the new
    global weights.  Faster convergence and better handling of sparse
    gradients compared to FedAvg.

Each strategy is a callable class:
    strategy(global_weights, client_weight_list, client_sizes)
        → new_global_weights : dict[str, Tensor]
"""

import copy
import torch


# ─────────────────────────────────────────────────────────────────────────────
# FedAvg
# ─────────────────────────────────────────────────────────────────────────────

class FedAvg:
    """
    Federated Averaging aggregation.

    new_w[k] = Σ_i (n_i / N) * w_i[k]

    where n_i = size of client i's training set, N = total samples.
    """
    name = 'FedAvg'

    def __call__(
        self,
        global_weights:  dict,
        client_weights:  list[dict],
        client_sizes:    list[int],
        **kwargs,
    ) -> dict:
        total   = sum(client_sizes)
        agg     = copy.deepcopy(client_weights[0])

        for key in agg:
            agg[key] = torch.zeros_like(agg[key], dtype=torch.float32)

        for w, n in zip(client_weights, client_sizes):
            alpha = n / total
            for key in agg:
                agg[key] += alpha * w[key].float()

        return agg


# ─────────────────────────────────────────────────────────────────────────────
# FedProx
# ─────────────────────────────────────────────────────────────────────────────

class FedProx:
    """
    FedProx aggregation.

    Server-side aggregation is identical to FedAvg.
    The proximal term is applied client-side (see client.py).
    This class exists so it's named in the comparison and the
    proximal_mu is recorded alongside results.
    """
    name = 'FedProx'

    def __init__(self, mu: float = 0.01):
        self.mu = mu

    def __call__(
        self,
        global_weights:  dict,
        client_weights:  list[dict],
        client_sizes:    list[int],
        **kwargs,
    ) -> dict:
        # Server aggregation step is identical to FedAvg
        total = sum(client_sizes)
        agg   = copy.deepcopy(client_weights[0])

        for key in agg:
            agg[key] = torch.zeros_like(agg[key], dtype=torch.float32)

        for w, n in zip(client_weights, client_sizes):
            alpha = n / total
            for key in agg:
                agg[key] += alpha * w[key].float()

        return agg


# ─────────────────────────────────────────────────────────────────────────────
# FedAdam
# ─────────────────────────────────────────────────────────────────────────────

class FedAdam:
    """
    Federated Adam (server-side adaptive optimiser).

    Server maintains first- and second-moment estimates (m, v) of the
    pseudo-gradient Δw = w_avg − w_global, then applies Adam update:

        m_t   = β₁ m_{t-1} + (1 − β₁) Δw
        v_t   = β₂ v_{t-1} + (1 − β₂) Δw²
        m̂_t  = m_t  / (1 − β₁ᵗ)
        v̂_t  = v_t  / (1 − β₂ᵗ)
        w_new = w_global + η * m̂_t / (√v̂_t + ε)

    Parameters match Adam defaults but tuned for the federated setting:
        server_lr = 0.01  (higher than client LR to compensate for
                           the averaging that reduces effective step size)
        beta1     = 0.9
        beta2     = 0.99
        epsilon   = 1e-3  (larger than standard Adam to stabilise
                           initial rounds with noisy pseudo-gradients)
    """
    name = 'FedAdam'

    def __init__(
        self,
        server_lr: float = 0.01,
        beta1:     float = 0.9,
        beta2:     float = 0.99,
        epsilon:   float = 1e-3,
    ):
        self.server_lr = server_lr
        self.beta1     = beta1
        self.beta2     = beta2
        self.epsilon   = epsilon

        # Moment buffers (initialised on first call)
        self._m:  dict | None = None
        self._v:  dict | None = None
        self._t:  int         = 0      # step counter for bias correction

    def reset(self) -> None:
        """Reset moments between independent FL runs."""
        self._m = None
        self._v = None
        self._t = 0

    def __call__(
        self,
        global_weights:  dict,
        client_weights:  list[dict],
        client_sizes:    list[int],
        **kwargs,
    ) -> dict:
        # ── Step 1: Compute FedAvg mean ─────────────────────────────────────
        total = sum(client_sizes)
        w_avg = copy.deepcopy(client_weights[0])
        for key in w_avg:
            w_avg[key] = torch.zeros_like(w_avg[key], dtype=torch.float32)
        for w, n in zip(client_weights, client_sizes):
            alpha = n / total
            for key in w_avg:
                w_avg[key] += alpha * w[key].float()

        # ── Step 2: Pseudo-gradient ──────────────────────────────────────────
        # Δw = w_avg − w_global  (this is the direction Adam will move)
        delta = {
            key: w_avg[key] - global_weights[key].float()
            for key in w_avg
        }

        # ── Step 3: Initialise moments on first call ─────────────────────────
        if self._m is None:
            self._m = {k: torch.zeros_like(v) for k, v in delta.items()}
            self._v = {k: torch.zeros_like(v) for k, v in delta.items()}

        self._t += 1
        bc1 = 1 - self.beta1 ** self._t   # bias-correction factor 1
        bc2 = 1 - self.beta2 ** self._t   # bias-correction factor 2

        new_weights = {}
        for key in delta:
            # Update moments
            self._m[key] = self.beta1 * self._m[key] + (1 - self.beta1) * delta[key]
            self._v[key] = self.beta2 * self._v[key] + (1 - self.beta2) * delta[key].pow(2)

            # Bias-corrected estimates
            m_hat = self._m[key] / bc1
            v_hat = self._v[key] / bc2

            # Adam weight update
            new_weights[key] = (
                global_weights[key].float()
                + self.server_lr * m_hat / (v_hat.sqrt() + self.epsilon)
            )

        return new_weights


# ─────────────────────────────────────────────────────────────────────────────
# Registry
# ─────────────────────────────────────────────────────────────────────────────

def build_strategies() -> list:
    """Return one pre-configured instance of each strategy."""
    return [
        FedAvg(),
        FedProx(mu=0.01),
        FedAdam(server_lr=0.01, beta1=0.9, beta2=0.99, epsilon=1e-3),
    ]
