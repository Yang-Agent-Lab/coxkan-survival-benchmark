"""SplineCox baselines (additive GAM-style Cox).

Two interchangeable implementations share this module; both expand each
covariate to an independent B-spline basis and fit an additive Cox model
(no cross terms, so neither can represent interactions):

- ``SplineCoxModel`` (canonical) — lifelines CoxPHFitter backend, penalised by
  ``penalizer``. Used by the standalone SplineCox baseline and the real-data
  (clinical + omics) experiments. Low-dim default n_knots=4, penalizer=0.05;
  high-dim omics should pass fewer knots + higher penalizer via config.
- ``SplineCoxGAM`` — sksurv CoxPHSurvivalAnalysis backend, ridge ``alpha``,
  StandardScaler pre-scaling + Breslow baseline. This is the GAM baseline used
  by EXP-009 (mechanism-diversity, fig8/9); kept verbatim so those results
  reproduce. exp_mechdiv imports it as ``SplineCoxGAM as SplineCoxModel``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis

from .base import BaseModel
from .coxkan import _breslow_estimator, _make_step_fn


class SplineCoxModel(BaseModel):
    """Canonical SplineCox baseline (lifelines CoxPHFitter)."""

    name = "SplineCox"

    def __init__(self, n_knots: int = 4, degree: int = 3, penalizer: float = 0.05):
        self.n_knots = n_knots
        self.degree = degree
        self.penalizer = penalizer

    def _expand(self, X: np.ndarray) -> pd.DataFrame:
        B = self._st.transform(np.asarray(X, float))
        return pd.DataFrame(B, columns=[f"s{i}" for i in range(B.shape[1])])

    def fit(self, X_train, y_train, X_val=None, y_val=None, **kw):
        from lifelines import CoxPHFitter
        self._st = SplineTransformer(
            n_knots=self.n_knots, degree=self.degree, include_bias=False
        ).fit(np.asarray(X_train, float))
        df = self._expand(X_train)
        df["time"] = [t for _, t in y_train]
        df["event"] = [int(e) for e, _ in y_train]
        self._cph = CoxPHFitter(penalizer=self.penalizer).fit(df, "time", "event")
        return self

    def predict_risk(self, X: np.ndarray) -> np.ndarray:
        return self._cph.predict_log_partial_hazard(self._expand(X)).values.astype(float)

    def predict_surv_fn(self, X: np.ndarray) -> list:
        sf = self._cph.predict_survival_function(self._expand(X))
        times = sf.index.values.astype(float)
        return [_make_step_fn(times, sf[c].values.astype(float)) for c in sf.columns]


class SplineCoxGAM(BaseModel):
    """GAM baseline for EXP-009 (sksurv CoxPHSurvivalAnalysis + Breslow).

    Kept verbatim from the EXP-009 branch so fig8/9 reproduce. exp_mechdiv
    imports this as ``from models.splinecox import SplineCoxGAM as SplineCoxModel``.
    """

    name = "SplineCox"

    def __init__(self, n_knots: int = 5, degree: int = 3, alpha: float = 0.1):
        self.n_knots = int(n_knots)
        self.degree = int(degree)
        self.alpha = float(alpha)
        self._scaler: StandardScaler | None = None
        self._spline: SplineTransformer | None = None
        self._cox: CoxPHSurvivalAnalysis | None = None
        self._event_times: np.ndarray | None = None
        self._cum_hazard: np.ndarray | None = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        self._scaler = StandardScaler()
        Xn = self._scaler.fit_transform(X_train)

        self._spline = SplineTransformer(
            n_knots=self.n_knots,
            degree=self.degree,
            include_bias=False,
            extrapolation="constant",
        )
        Xs = self._spline.fit_transform(Xn)

        self._cox = CoxPHSurvivalAnalysis(alpha=self.alpha)
        self._cox.fit(Xs, y_train)

        risk_train = np.asarray(self._cox.predict(Xs), dtype=float)
        self._event_times, self._cum_hazard = _breslow_estimator(
            risk_train, y_train["time"], y_train["event"]
        )

    def _transform(self, X: np.ndarray) -> np.ndarray:
        assert self._scaler is not None and self._spline is not None
        return self._spline.transform(self._scaler.transform(X))

    def predict_risk(self, X: np.ndarray) -> np.ndarray:
        assert self._cox is not None
        return np.asarray(self._cox.predict(self._transform(X)), dtype=float)

    def predict_surv_fn(self, X: np.ndarray) -> list:
        assert self._event_times is not None and self._cum_hazard is not None
        log_risk = self.predict_risk(X)
        return [
            _make_step_fn(
                self._event_times,
                np.exp(-self._cum_hazard * np.exp(np.clip(lp, -50.0, 50.0))),
            )
            for lp in log_risk
        ]
