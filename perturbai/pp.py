"""Preprocessing — the standard single-cell pipeline, NumPy/SciPy only.

    normalize_total -> log1p -> highly_variable_genes -> scale -> pca

All functions operate on an :class:`AtlasData` in place (and return it) so they
chain naturally. Raw counts are stashed in ``layers['counts']`` on first
normalize so downstream tools can still reach them.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.decomposition import PCA

from .atlas import AtlasData


def normalize_total(ad: AtlasData, target_sum: Optional[float] = 1e4) -> AtlasData:
    """Library-size normalize each cell to ``target_sum`` total counts."""
    if "counts" not in ad.layers:
        ad.layers["counts"] = ad.X.copy()
    counts = ad.X
    totals = counts.sum(axis=1, keepdims=True)
    totals[totals == 0] = 1.0
    ts = target_sum if target_sum is not None else float(np.median(totals))
    ad.X = counts / totals * ts
    return ad


def log1p(ad: AtlasData) -> AtlasData:
    ad.X = np.log1p(ad.X)
    return ad


def highly_variable_genes(ad: AtlasData, n_top: int = 80) -> AtlasData:
    """Flag the top-``n_top`` genes by normalized dispersion (mean-binned)."""
    X = ad.X
    mean = X.mean(axis=0)
    var = X.var(axis=0)
    disp = np.divide(var, mean, out=np.zeros_like(var), where=mean > 0)
    # Bin by mean and z-score dispersion within bins (Seurat-style).
    order = np.argsort(mean)
    n_bins = min(20, max(1, len(mean) // 10))
    bins = np.array_split(order, n_bins)
    norm_disp = np.zeros_like(disp)
    for b in bins:
        d = disp[b]
        mu, sd = d.mean(), d.std()
        norm_disp[b] = (d - mu) / (sd if sd > 0 else 1.0)
    n_top = min(n_top, X.shape[1])
    hv_idx = np.argsort(norm_disp)[::-1][:n_top]
    hv = np.zeros(X.shape[1], dtype=bool)
    hv[hv_idx] = True
    ad.var["highly_variable"] = hv
    ad.var["dispersion_norm"] = norm_disp
    return ad


def scale(ad: AtlasData, max_value: float = 10.0) -> AtlasData:
    """Z-score genes and clip; keeps the matrix dense and well-conditioned for PCA."""
    mu = ad.X.mean(axis=0)
    sd = ad.X.std(axis=0)
    sd[sd == 0] = 1.0
    ad.X = np.clip((ad.X - mu) / sd, -max_value, max_value)
    return ad


def pca(ad: AtlasData, n_comps: int = 30, use_hvg: bool = True, seed: int = 0) -> AtlasData:
    """PCA embedding stored in ``obsm['X_pca']``."""
    if use_hvg and "highly_variable" in ad.var:
        cols = ad.var["highly_variable"].to_numpy()
        M = ad.X[:, cols]
    else:
        M = ad.X
    n_comps = min(n_comps, M.shape[1], M.shape[0] - 1)
    p = PCA(n_components=n_comps, random_state=seed)
    ad.obsm["X_pca"] = p.fit_transform(M)
    ad.uns["pca_variance_ratio"] = p.explained_variance_ratio_
    return ad


def recipe(ad: AtlasData, n_top_genes: int = 80, n_comps: int = 30, seed: int = 0) -> AtlasData:
    """Run the full standard preprocessing recipe in place."""
    normalize_total(ad)
    log1p(ad)
    highly_variable_genes(ad, n_top=n_top_genes)
    # Keep a log-normalized copy for DE before scaling destroys the scale.
    ad.layers["lognorm"] = ad.X.copy()
    scale(ad)
    pca(ad, n_comps=n_comps, seed=seed)
    return ad
