from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .base import BaseModel
from .coxkan import _breslow_estimator, _make_step_fn


def _cox_neg_log_partial_lik(log_risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(time, descending=True)
    log_risk = log_risk[order]
    event = event[order]
    log_cumsum = torch.logcumsumexp(log_risk, dim=0)
    diff = log_risk - log_cumsum
    denom = torch.clamp(event.sum(), min=1.0)
    return -(diff * event).sum() / denom


class _MLP(nn.Module):
    def __init__(self, input_dim: int, hidden: list[int], dropout: float):
        super().__init__()
        dims = [input_dim, *hidden, 1]
        layers = []
        for i in range(len(dims) - 2):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(dims[-2], dims[-1]))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).reshape(-1)


class MLPCoxModel(BaseModel):
    name = "MLP-Cox"

    def __init__(
        self,
        hidden: list[int] | None = None,
        dropout: float = 0.1,
        epochs: int = 100,
        lr: float = 1e-2,
        batch_size: int = 256,
        seed: int = 42,
    ):
        self.hidden = hidden or [64, 32]
        self.dropout = float(dropout)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.model: _MLP | None = None
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._event_times: np.ndarray | None = None
        self._cum_hazard: np.ndarray | None = None
        self.fit_metadata: dict[str, object] = {}

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        torch.manual_seed(self.seed)
        X = np.asarray(X_train, dtype=np.float32)
        self._mean = X.mean(axis=0, keepdims=True).astype(np.float32)
        self._std = (X.std(axis=0, keepdims=True) + 1e-6).astype(np.float32)
        Xn = ((X - self._mean) / self._std).astype(np.float32)
        x_t = torch.from_numpy(Xn)
        time_t = torch.from_numpy(y_train["time"].astype(np.float32))
        event_t = torch.from_numpy(y_train["event"].astype(np.float32))
        self.fit_metadata = {
            "training_mode": "full_batch",
            "configured_batch_size": self.batch_size,
            "effective_batch_size": int(len(Xn)),
        }

        self.model = _MLP(X.shape[1], self.hidden, self.dropout).float()
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.model.train()
        for epoch in range(self.epochs):
            opt.zero_grad()
            loss = _cox_neg_log_partial_lik(self.model(x_t), time_t, event_t)
            loss.backward()
            opt.step()
            from tracking.swanlab_tracker import current_tracker, log_metrics
            if current_tracker() is not None:
                log_metrics({"train/loss": float(loss.detach().cpu())}, step=epoch + 1)

        risk_train = self.predict_risk(X_train)
        self._event_times, self._cum_hazard = _breslow_estimator(
            risk_train, y_train["time"], y_train["event"]
        )

    def predict_risk(self, X: np.ndarray) -> np.ndarray:
        assert self.model is not None and self._mean is not None and self._std is not None
        Xn = ((np.asarray(X, dtype=np.float32) - self._mean) / self._std).astype(np.float32)
        self.model.eval()
        with torch.no_grad():
            return self.model(torch.from_numpy(Xn)).detach().cpu().numpy().astype(float)

    def predict_surv_fn(self, X: np.ndarray) -> list:
        assert self._event_times is not None and self._cum_hazard is not None
        log_risk = self.predict_risk(X)
        return [
            _make_step_fn(self._event_times, np.exp(-self._cum_hazard * np.exp(np.clip(lp, -50.0, 50.0))))
            for lp in log_risk
        ]
