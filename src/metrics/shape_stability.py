"""
Shape stability analysis for CoxKAN.

Runs CoxKAN with multiple seeds, extracts per-feature shape functions,
computes cross-seed correlation and std as stability metrics.
"""
from __future__ import annotations
import numpy as np
from models.coxkan import CoxKANModel


def extract_shape_fn(
    model: CoxKANModel,
    feat_idx: int,
    n_pts: int = 50,
    x_range: tuple[float, float] = (-2.5, 2.5),
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract shape function for feature feat_idx by probing the model
    with a 1-D grid (all other features set to 0).

    Returns (x_grid, y_values).
    """
    import torch
    kan = model._model
    assert kan is not None

    n_features = kan.width[0]
    x_lo, x_hi = x_range
    x_probe = torch.zeros(n_pts, n_features, dtype=torch.float64)
    x_probe[:, feat_idx] = torch.linspace(x_lo, x_hi, n_pts, dtype=torch.float64)

    with torch.no_grad():
        out = kan(x_probe).squeeze().cpu().numpy()

    x_grid = np.linspace(x_lo, x_hi, n_pts)
    return x_grid, out


def shape_stability(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feat_indices: list[int] | None = None,
    seeds: list[int] | None = None,
    steps: int = 50,
    n_pts: int = 50,
) -> dict:
    """
    Train CoxKAN with multiple seeds, measure shape function stability.

    Returns:
        {
          feat_idx: {
            "x_grid": np.ndarray,
            "curves": np.ndarray  shape (n_seeds, n_pts),
            "mean":   np.ndarray,
            "std":    np.ndarray,
            "cv":     float,       # mean(std) / (max(mean) - min(mean) + eps)
          }
        }
    """
    if seeds is None:
        seeds = [0, 1, 2, 3, 4]
    if feat_indices is None:
        feat_indices = list(range(min(5, X_train.shape[1])))

    results = {i: {"curves": []} for i in feat_indices}

    for seed in seeds:
        model = CoxKANModel(steps=steps, seed=seed)
        model.fit(X_train, y_train)

        for feat_idx in feat_indices:
            x_grid, y_vals = extract_shape_fn(model, feat_idx, n_pts)
            results[feat_idx]["curves"].append(y_vals)
            results[feat_idx]["x_grid"] = x_grid

    for feat_idx in feat_indices:
        curves = np.array(results[feat_idx]["curves"])  # (n_seeds, n_pts)
        mean = curves.mean(axis=0)
        std = curves.std(axis=0)
        span = mean.max() - mean.min() + 1e-8
        cv = float(std.mean() / span)
        results[feat_idx]["curves"] = curves
        results[feat_idx]["mean"] = mean
        results[feat_idx]["std"] = std
        results[feat_idx]["cv"] = cv

    return results
