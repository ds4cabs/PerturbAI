"""Cell clustering and marker-based cell-type annotation.

KMeans on the PCA embedding gives unsupervised clusters; each cluster is then
labeled by the canonical marker set it expresses most strongly. ``ari`` scores
clusters against known labels when available.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from .atlas import AtlasData
from .data.synthetic import CELL_TYPES


def cluster_cells(ad: AtlasData, n_clusters: int = 6, seed: int = 0) -> AtlasData:
    if "X_pca" not in ad.obsm:
        raise ValueError("run perturbai.pp.pca first (need obsm['X_pca'])")
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    ad.obs["cluster"] = km.fit_predict(ad.obsm["X_pca"]).astype(str)
    return ad


def annotate_cell_types(ad: AtlasData, markers: Optional[Dict[str, List[str]]] = None,
                        cluster_key: str = "cluster", out_key: str = "cell_type_pred") -> AtlasData:
    """Label each cluster by the marker panel with the highest mean expression."""
    if cluster_key not in ad.obs:
        raise ValueError(f"run cluster_cells first (no obs['{cluster_key}'])")
    markers = markers or CELL_TYPES
    expr = ad.layers.get("lognorm", ad.X)
    gidx = {g: i for i, g in enumerate(ad.gene_names)}

    labels = {}
    for cl in sorted(ad.obs[cluster_key].unique(), key=lambda x: int(x)):
        cells = (ad.obs[cluster_key] == cl).to_numpy()
        best_ct, best_score = "Unknown", -np.inf
        for ct, ms in markers.items():
            cols = [gidx[m] for m in ms if m in gidx]
            if not cols:
                continue
            score = float(expr[np.ix_(cells, cols)].mean())
            if score > best_score:
                best_ct, best_score = ct, score
        labels[cl] = best_ct
    ad.obs[out_key] = ad.obs[cluster_key].map(labels)
    ad.uns["cluster_celltype_map"] = labels
    return ad


def ari(ad: AtlasData, pred_key: str = "cluster", truth_key: str = "cell_type") -> float:
    """Adjusted Rand Index of clustering vs known labels."""
    if truth_key not in ad.obs:
        raise ValueError(f"no ground-truth obs['{truth_key}']")
    return float(adjusted_rand_score(ad.obs[truth_key], ad.obs[pred_key]))
