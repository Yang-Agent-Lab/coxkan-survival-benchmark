from __future__ import annotations

import numpy as np
from sksurv.ensemble import RandomSurvivalForest

from .base import BaseModel


class RSFModel(BaseModel):
    name = "RSF"

    def __init__(self, n_estimators: int = 100, min_samples_leaf: int = 20, random_state: int = 42, n_jobs: int = -1):
        self.model = RandomSurvivalForest(
            n_estimators=int(n_estimators),
            min_samples_leaf=int(min_samples_leaf),
            random_state=int(random_state),
            n_jobs=int(n_jobs),
        )

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        self.model.fit(X_train, y_train)

    def predict_risk(self, X: np.ndarray) -> np.ndarray:
        surv = self.model.predict_survival_function(X, return_array=True)
        return -np.asarray(surv[:, -1], dtype=float)

    def predict_surv_fn(self, X: np.ndarray) -> list:
        return list(self.model.predict_survival_function(X))
