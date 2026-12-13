from __future__ import annotations

import numpy as np
import pandas as pd


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _draw_event_times(rng: np.random.Generator, rate: np.ndarray) -> np.ndarray:
    rate = np.clip(np.asarray(rate, dtype=float), 1e-4, None)
    return rng.exponential(scale=1.0 / rate, size=rate.shape[0])


# EXP-DECOMP: scales the beta*X1*X2 interaction term of NonLinPH_decomp so
# eta-var stays in EXP-009's ~0.95-1.22 band across the whole beta grid.
# Derivation (X1,X2,X3 iid N(0,1), independent): additive part
# f1+f2+f3 = 1.2 sin(X1) + 0.8*1[X2^2>1] - 0.7|X3| has Var ~= 0.939 (closed
# form: 1.44*Var(sin X)=0.623, 0.64*p(1-p)|p=P(|X2|>1)=0.139, 0.49*Var(|X3|)=0.178).
# Var(X1*X2)=1 exactly (independent, zero-mean). So raw eta-var = 0.939 + beta^2.
# At beta=1.0 that would hit 1.94 (out of band); scaling the interaction by
# DECOMP_INTERACT_SCALE=0.5 gives eta-var = 0.939 + (0.5*beta)^2, i.e. 0.939 at
# beta=0 up to 1.189 at beta=1.0 -- inside [0.95, 1.22] across the grid
# {0, 0.25, 0.5, 1.0}. See experiments/paper_local10h/exp_decomp/validate_decomp_dgp.py
# for the empirical (finite-sample) confirmation.
DECOMP_INTERACT_SCALE = 0.5

# Var(f1+f2+f3) in closed form (see derivation above). Used by NonLinPH_wshare
# to hold total signal variance fixed while sweeping the interaction's share.
DECOMP_ADD_VAR = 0.939


def generate_synthetic(
    mechanism: str,
    n: int,
    censoring_rate: float,
    seed: int,
    n_features: int = 10,
    beta: float | None = None,
) -> pd.DataFrame:
    """
    Minimal local synthetic survival generator for EXP-005/007/008/009/DECOMP.

    Supported mechanisms:
    - LinPH                : linear proportional hazards
    - NonLinPH             : nonlinear additive PH (sin / step / abs)
    - NonPH_strong         : alias NonLinPH_mult; STILL proportional hazards —
                             multiplicative nonlinear PH. Legacy name kept for
                             backwards-compatibility with existing config files.
    - NonLinPH_mult        : same as NonPH_strong (preferred name for clarity)
    - NonPH_tv             : GENUINE non-PH — Gompertz with time-varying X3 effect
    - NonLinPH_smooth      : smooth additive PH (tanh / log1p); SplineCox ≈ CoxKAN
    - NonLinPH_sharp       : sharp/non-monotone additive PH (Gaussian peak + step);
                             tests KAN adaptive grid vs fixed-knot spline
    - NonLinPH_interact    : additive basis + X1·X2 interaction; additive GAM
                             cannot represent the cross term, KAN hidden layer can
    - NonPH_cross          : GENUINE non-PH — Weibull with X5-dependent shape;
                             second non-PH mechanism on a different covariate
    - NonLinPH_decomp      : EXP-DECOMP beta sweep. Same f1/f2/f3 basis as
                             NonLinPH (sin/step/abs) plus a variance-matched
                             beta*X1*X2 interaction (requires beta kwarg).
                             beta=0 reduces exactly to NonLinPH (no interaction);
                             increasing beta isolates the causal effect of
                             interaction strength on CoxKAN's advantage.
    """
    rng = np.random.default_rng(int(seed))
    X = rng.normal(size=(int(n), int(n_features)))
    x1 = X[:, 0]
    x2 = X[:, 1] if n_features > 1 else X[:, 0]
    x3 = X[:, 2] if n_features > 2 else X[:, 0]

    event_rate = None
    event_time = None
    if mechanism == "LinPH":
        eta = 0.8 * x1 - 0.6 * x2 + 0.4 * x3
        event_rate = 0.06 * np.exp(np.clip(eta, -2.0, 2.0))
    elif mechanism == "NonLinPH":
        eta = 1.2 * np.sin(x1) + 0.8 * (x2 ** 2 > 1.0) - 0.7 * np.abs(x3)
        event_rate = 0.06 * np.exp(np.clip(eta, -2.0, 2.0))
    elif mechanism in ("NonPH_strong", "NonLinPH_mult"):
        # NOTE: despite the legacy name "NonPH_strong", this IS a proportional-
        # hazards mechanism.  h(t|x) = h0(t) * base(x1,x2) * mod(x3) — the
        # covariate effect is purely multiplicative, no time dependence.
        # Preferred name: NonLinPH_mult (multiplicative nonlinear PH).
        base = 0.05 * np.exp(np.clip(0.8 * np.sin(x1) - 0.5 * x2, -2.0, 2.0))
        mod = 0.5 + _sigmoid(1.4 * x3)
        event_rate = base * mod
    elif mechanism == "NonPH_tv":
        # GENUINE non-proportional hazards via a Gompertz model with a
        # covariate-dependent shape: h(t|x) = lam(x) * exp(gamma(x) * t).
        # gamma (the time-trend) depends on X3, so the X3 hazard ratio changes
        # with time -> PH is violated. Sampled by inverse-CDF (gamma>0 => proper).
        lam = 0.05 * np.exp(np.clip(0.9 * np.sin(x1) - 0.6 * x2, -2.0, 2.0))
        gamma = 0.10 + 0.30 * _sigmoid(1.2 * x3)
        u = rng.uniform(size=int(n))
        event_time = (1.0 / gamma) * np.log(1.0 - (gamma / lam) * np.log(u))
    elif mechanism == "NonLinPH_smooth":
        # Smooth additive nonlinear PH: tanh(X1) + log1p|X2|·sign(X2) - linear X3.
        # All components are smooth and monotone/gentle; expected SplineCox ≈ CoxKAN.
        eta = 1.2 * np.tanh(1.5 * x1) + 0.7 * np.sign(x2) * np.log1p(np.abs(x2)) - 0.5 * x3
        event_rate = 0.06 * np.exp(np.clip(eta, -2.0, 2.0))
    elif mechanism == "NonLinPH_sharp":
        # Sharp / non-monotone additive PH: narrow Gaussian peak on X1 + hard
        # step threshold on X2.  Tests whether KAN adaptive grid refinement
        # outperforms fixed-quantile spline knots on localised features.
        eta = (2.0 * np.exp(-2.0 * x1 ** 2) - 1.0 * (np.abs(x2) > 0.8).astype(float)
               + 0.5 * x3)
        event_rate = 0.06 * np.exp(np.clip(eta, -2.0, 2.0))
    elif mechanism == "NonLinPH_interact":
        # Non-additive PH: smooth additive basis + X1·X2 cross term.
        # The interaction 0.7·X1·X2 cannot be captured by any additive model
        # (including SplineCox GAM), but a KAN hidden layer can approximate it.
        # Interaction SNR is matched to the additive components (see validate_dgp.py).
        eta = 0.7 * np.tanh(x1) + 0.4 * (x2 ** 2 - 1.0) + 0.7 * x1 * x2
        event_rate = 0.06 * np.exp(np.clip(eta, -2.0, 2.0))
    elif mechanism == "NonLinPH_decomp":
        # EXP-DECOMP: NonLinPH's additive basis (f1=1.2 sin x1, f2=0.8*1[x2^2>1],
        # f3=-0.7|x3|) plus a variance-matched interaction term. beta=0 is
        # IDENTICAL to NonLinPH; the causal claim is that CoxKAN's advantage
        # over SplineCox should track beta and vanish at beta=0. See
        # DECOMP_INTERACT_SCALE derivation above the function.
        if beta is None:
            raise ValueError("NonLinPH_decomp requires a beta kwarg (e.g. beta=0.5)")
        eta = (
            1.2 * np.sin(x1)
            + 0.8 * (x2 ** 2 > 1.0)
            - 0.7 * np.abs(x3)
            + DECOMP_INTERACT_SCALE * float(beta) * x1 * x2
        )
        event_rate = 0.06 * np.exp(np.clip(eta, -2.0, 2.0))
    elif mechanism == "NonLinPH_wshare":
        # EXP-DECOMP v2. Same f1/f2/f3 additive basis, but the additive and
        # interaction parts are re-weighted so that Var(eta) stays FIXED at
        # DECOMP_ADD_VAR while the interaction's *share* of that variance is
        # exactly w (passed via the `beta` kwarg). This removes the confound in
        # NonLinPH_decomp, where raising beta raised total signal strength too.
        #   eta = sqrt(1-w)*(f1+f2+f3) + sqrt(w*V)*X1*X2,  V = Var(f1+f2+f3)
        #   => Var(eta) = (1-w)*V + w*V*Var(X1 X2) = V   (Var(X1 X2)=1 exactly)
        # w=0 reduces EXACTLY to NonLinPH (and to NonLinPH_decomp at beta=0),
        # so the negative control is shared and its fits are reusable.
        # EXP-009's NonLinPH_interact mechanism sits at w=0.489 -- the grid is
        # chosen to bracket it, so the sweep must land on that independent point.
        if beta is None:
            raise ValueError("NonLinPH_wshare requires a beta kwarg (= interaction share w in [0,1))")
        w = float(beta)
        if not 0.0 <= w < 1.0:
            raise ValueError(f"NonLinPH_wshare needs 0 <= w < 1, got {w}")
        additive = 1.2 * np.sin(x1) + 0.8 * (x2 ** 2 > 1.0) - 0.7 * np.abs(x3)
        eta = np.sqrt(1.0 - w) * additive + np.sqrt(w * DECOMP_ADD_VAR) * x1 * x2
        event_rate = 0.06 * np.exp(np.clip(eta, -2.0, 2.0))
    elif mechanism == "NonPH_cross":
        # GENUINE non-PH: Weibull with X5-dependent shape parameter.
        # h(t|x) = (shape/scale)*(t/scale)^(shape-1); when shape depends on X5
        # the hazard ratio between subjects changes with t -> PH violated.
        # Uses a different covariate (X5) than NonPH_tv (X3) to diversify coverage.
        x5 = X[:, 4] if n_features > 4 else X[:, 0]
        shape = 1.0 + 0.8 * _sigmoid(1.2 * x5)
        lam_base = 0.05 * np.exp(np.clip(0.8 * x1 - 0.5 * x2, -2.0, 2.0))
        scale = 1.0 / lam_base
        u = rng.uniform(size=int(n))
        event_time = scale * (-np.log(np.clip(u, 1e-12, 1.0))) ** (1.0 / shape)
    else:
        raise ValueError(f"Unsupported mechanism: {mechanism}")

    if event_time is None:
        event_time = _draw_event_times(rng, event_rate)
    event_time = np.clip(np.asarray(event_time, dtype=float), 1e-4, None)

    target = float(np.clip(censoring_rate, 0.05, 0.9))
    censor_scale = np.quantile(event_time, max(0.1, min(0.9, 1.0 - target)))
    censor_scale = max(float(censor_scale), 1e-3)
    censor_time = rng.exponential(scale=censor_scale, size=int(n))

    observed_time = np.minimum(event_time, censor_time)
    event = event_time <= censor_time

    df = pd.DataFrame(X, columns=[f"X{i+1}" for i in range(int(n_features))])
    df["time"] = observed_time.astype(float)
    df["event"] = event.astype(int)
    return df
