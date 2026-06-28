"""Differential expression: each perturbation versus non-targeting control.

Welch's t-test per gene on log-normalized expression, with log fold-change and
Benjamini-Hochberg FDR. This is the per-perturbation signature the atlas exists
to reveal — for a knockout it should surface the target gene plus its program.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from .atlas import AtlasData


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """BH-adjusted p-values (q-values)."""
    p = np.asarray(pvals, dtype=float)
    n = p.size
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    # enforce monotonicity from the largest p downward
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.clip(ranked, 0, 1)
    return q


def _expr_matrix(ad: AtlasData) -> np.ndarray:
    return ad.layers.get("lognorm", ad.X)


def differential_expression(ad: AtlasData, perturbation: str,
                            min_cells: int = 5) -> pd.DataFrame:
    """DE table for one perturbation vs control, one row per gene."""
    ctrl = ad.control_mask()
    pert = ad.cells_for(perturbation)
    if pert.sum() < min_cells or ctrl.sum() < min_cells:
        raise ValueError(f"too few cells for DE: {perturbation}={int(pert.sum())}, ctrl={int(ctrl.sum())}")

    X = _expr_matrix(ad)
    A, B = X[pert], X[ctrl]
    mean_p, mean_c = A.mean(axis=0), B.mean(axis=0)
    lfc = mean_p - mean_c  # difference of log-normalized means ~ log fold-change
    with np.errstate(invalid="ignore"):
        tstat, pval = stats.ttest_ind(A, B, axis=0, equal_var=False)
    pval = np.nan_to_num(pval, nan=1.0)
    qval = benjamini_hochberg(pval)

    df = pd.DataFrame({
        "gene": ad.gene_names,
        "program": ad.var["program"].to_numpy() if "program" in ad.var else "none",
        "log_fold_change": lfc,
        "t_stat": np.nan_to_num(tstat),
        "p_value": pval,
        "q_value": qval,
        "mean_pert": mean_p,
        "mean_ctrl": mean_c,
    })
    df["abs_lfc"] = df["log_fold_change"].abs()
    df = df.sort_values(["q_value", "abs_lfc"], ascending=[True, False]).reset_index(drop=True)
    return df


def significant_genes(de: pd.DataFrame, q_cutoff: float = 0.05,
                      lfc_cutoff: float = 0.25) -> pd.DataFrame:
    return de[(de["q_value"] < q_cutoff) & (de["abs_lfc"] >= lfc_cutoff)].copy()


def top_markers(de: pd.DataFrame, n: int = 10, direction: Optional[str] = None) -> pd.DataFrame:
    sig = de.copy()
    if direction == "up":
        sig = sig[sig["log_fold_change"] > 0]
    elif direction == "down":
        sig = sig[sig["log_fold_change"] < 0]
    return sig.sort_values("abs_lfc", ascending=False).head(n)
