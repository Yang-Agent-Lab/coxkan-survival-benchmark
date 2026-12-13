"""
Calibration module.

calibration_curve: observed vs predicted survival at fixed time points.
Returns data suitable for plotting (no matplotlib dependency here).
"""
import numpy as np
from lifelines import KaplanMeierFitter


def calibration_curve(
    y_test: np.ndarray,
    surv_fns: list,
    t0: float,
    n_groups: int = 5,
) -> dict:
    """
    Calibration at time t0: group subjects by predicted S(t0),
    compare mean predicted vs KM-estimated observed survival.

    Returns:
        {
          "t0": float,
          "pred_mean": np.ndarray  shape (n_groups,),
          "obs_mean":  np.ndarray  shape (n_groups,),
          "obs_lower": np.ndarray  (95% CI lower),
          "obs_upper": np.ndarray  (95% CI upper),
          "n_per_group": np.ndarray,
        }
    """
    pred_surv = np.array([fn(t0) for fn in surv_fns])
    # sort by predicted survival and split into groups
    order = np.argsort(pred_surv)
    groups = np.array_split(order, n_groups)

    pred_means, obs_means, obs_lowers, obs_uppers, ns = [], [], [], [], []
    for grp_idx in groups:
        pred_means.append(pred_surv[grp_idx].mean())
        ns.append(len(grp_idx))

        t_grp = y_test["time"][grp_idx]
        e_grp = y_test["event"][grp_idx].astype(int)

        kmf = KaplanMeierFitter()
        kmf.fit(t_grp, event_observed=e_grp)
        # get KM estimate at t0
        km_at_t0 = float(kmf.survival_function_at_times([t0]).iloc[0])
        # 95% CI
        ci = kmf.confidence_interval_survival_function_
        lower = float(ci["KM_estimate_lower_0.95"].iloc[
            np.searchsorted(ci.index, t0, side="right") - 1
        ]) if len(ci) > 0 else km_at_t0
        upper = float(ci["KM_estimate_upper_0.95"].iloc[
            np.searchsorted(ci.index, t0, side="right") - 1
        ]) if len(ci) > 0 else km_at_t0

        obs_means.append(km_at_t0)
        obs_lowers.append(lower)
        obs_uppers.append(upper)

    return {
        "t0": t0,
        "pred_mean": np.array(pred_means),
        "obs_mean": np.array(obs_means),
        "obs_lower": np.array(obs_lowers),
        "obs_upper": np.array(obs_uppers),
        "n_per_group": np.array(ns),
    }


def calibration_slope(pred_mean: np.ndarray, obs_mean: np.ndarray) -> float:
    """
    Linear regression slope of obs ~ pred.
    Perfect calibration = 1.0.
    """
    valid = ~(np.isnan(pred_mean) | np.isnan(obs_mean))
    if valid.sum() < 2:
        return float("nan")
    p, o = pred_mean[valid], obs_mean[valid]
    slope = float(np.polyfit(p, o, 1)[0])
    return slope
