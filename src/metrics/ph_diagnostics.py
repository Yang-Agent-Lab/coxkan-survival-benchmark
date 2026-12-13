"""
PH diagnostics: Schoenfeld residual test via lifelines.
Returns per-covariate p-values and a global PH score.
"""
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test


def ph_test(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str] | None = None,
) -> dict:
    """
    Run Schoenfeld residual test for PH assumption.

    Returns:
        {
          "global_p": float,          # min p-value across covariates (conservative)
          "ph_score": float,          # fraction of covariates with p > 0.05
          "covariate_p": dict,        # {feature: p_value}
          "verdict": str,             # "PH" / "borderline" / "non-PH"
        }
    """
    n_features = X.shape[1]
    if feature_names is None:
        feature_names = [f"X{i+1}" for i in range(n_features)]

    df = pd.DataFrame(X, columns=feature_names)
    df["time"] = y["time"]
    df["event"] = y["event"].astype(int)

    cph = CoxPHFitter(penalizer=0.1)
    try:
        cph.fit(df, duration_col="time", event_col="event")
        result = proportional_hazard_test(cph, df, time_transform="rank")
        p_values = result.summary["p"].to_dict()
    except Exception:
        # fallback: all p-values = NaN
        p_values = {f: float("nan") for f in feature_names}

    valid_p = [v for v in p_values.values() if not np.isnan(v)]
    global_p = float(np.min(valid_p)) if valid_p else float("nan")
    ph_score = float(np.mean([p > 0.05 for p in valid_p])) if valid_p else float("nan")

    if ph_score >= 0.8:
        verdict = "PH"
    elif ph_score >= 0.5:
        verdict = "borderline"
    else:
        verdict = "non-PH"

    return {
        "global_p": global_p,
        "ph_score": ph_score,
        "covariate_p": p_values,
        "verdict": verdict,
    }
