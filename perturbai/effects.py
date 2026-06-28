"""Perturbation effect scoring — how strongly does each knockout move the cells?

For every perturbation we compute, relative to non-targeting control:

  * ``distance``   L2 distance between pseudobulk PCA centroids (overall shift);
  * ``energy``     energy distance in PCA space (distribution-level shift);
  * ``n_de``       number of FDR-significant DE genes (with up/down split).

``effect_score`` is the rank-averaged blend of distance and n_de, giving a
single ranking that cleanly separates strong perturbations from inert ones —
the first triage step on a perturbation atlas.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .atlas import AtlasData
from .de import differential_expression, significant_genes


def _energy_distance(A: np.ndarray, B: np.ndarray, rng: np.random.RandomState,
                     max_n: int = 300) -> float:
    if len(A) > max_n:
        A = A[rng.choice(len(A), max_n, replace=False)]
    if len(B) > max_n:
        B = B[rng.choice(len(B), max_n, replace=False)]

    def mean_pairwise(P, Q):
        d = np.linalg.norm(P[:, None, :] - Q[None, :, :], axis=2)
        return d.mean()

    return float(2 * mean_pairwise(A, B) - mean_pairwise(A, A) - mean_pairwise(B, B))


def perturbation_effects(ad: AtlasData, q_cutoff: float = 0.05,
                         lfc_cutoff: float = 0.25, seed: int = 0,
                         compute_energy: bool = True) -> pd.DataFrame:
    """Score and rank every perturbation by transcriptional effect size."""
    if "X_pca" not in ad.obsm:
        raise ValueError("run perturbai.pp.pca first (need obsm['X_pca'])")
    rng = np.random.RandomState(seed)
    P = ad.obsm["X_pca"]
    ctrl = ad.control_mask()
    ctrl_centroid = P[ctrl].mean(axis=0)
    B = P[ctrl]

    rows = []
    for pert in ad.perturbations():
        mask = ad.cells_for(pert)
        if mask.sum() < 5:
            continue
        A = P[mask]
        dist = float(np.linalg.norm(A.mean(axis=0) - ctrl_centroid))
        energy = _energy_distance(A, B, rng) if compute_energy else np.nan
        de = differential_expression(ad, pert)
        sig = significant_genes(de, q_cutoff, lfc_cutoff)
        n_up = int((sig["log_fold_change"] > 0).sum())
        n_down = int((sig["log_fold_change"] < 0).sum())
        top = de.head(5)["gene"].tolist()
        rows.append({
            "perturbation": pert, "n_cells": int(mask.sum()),
            "distance": dist, "energy": energy,
            "n_de": len(sig), "n_up": n_up, "n_down": n_down,
            "top_genes": ", ".join(top),
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # effect_score = average of distance-rank and n_de-rank, normalized to [0,1].
    df["_rd"] = df["distance"].rank()
    df["_rn"] = df["n_de"].rank()
    df["effect_score"] = ((df["_rd"] + df["_rn"]) / 2 - 0.5) / max(1, len(df) - 1)
    df = df.drop(columns=["_rd", "_rn"]).sort_values("effect_score", ascending=False)
    return df.reset_index(drop=True)


def hits(effects: pd.DataFrame, top: Optional[int] = None,
         min_de: int = 5) -> pd.DataFrame:
    """The perturbations with a real effect (>= min_de significant genes)."""
    h = effects[effects["n_de"] >= min_de].copy()
    return h.head(top) if top else h
