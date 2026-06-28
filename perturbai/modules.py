"""Functional perturbation modules.

Each perturbation is summarized by its differential-expression signature (the
per-gene log fold-change vs control). Perturbations acting through the same
biological program have correlated signatures, so clustering them recovers
functional modules — the "which knockouts do the same thing?" view that turns a
perturbation atlas into pathway-level insight.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering

from .atlas import AtlasData
from .de import differential_expression


def perturbation_signatures(ad: AtlasData, perts: List[str] = None) -> Tuple[np.ndarray, List[str]]:
    """Matrix of per-gene log fold-change signatures, one row per perturbation."""
    perts = perts or ad.perturbations()
    sigs, kept = [], []
    for p in perts:
        if ad.cells_for(p).sum() < 5:
            continue
        de = differential_expression(ad, p).set_index("gene")
        sigs.append(de.loc[ad.gene_names, "log_fold_change"].to_numpy())
        kept.append(p)
    return np.vstack(sigs), kept


def _cosine_sim(M: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(M, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    U = M / norm
    return U @ U.T


def perturbation_similarity(ad: AtlasData) -> pd.DataFrame:
    """Cosine similarity between perturbation DE signatures."""
    M, perts = perturbation_signatures(ad)
    return pd.DataFrame(_cosine_sim(M), index=perts, columns=perts)


def perturbation_modules(ad: AtlasData, n_modules: int = 5) -> pd.DataFrame:
    """Group perturbations into functional modules via signature clustering."""
    M, perts = perturbation_signatures(ad)
    sim = _cosine_sim(M)
    dist = 1.0 - sim
    np.fill_diagonal(dist, 0.0)
    dist[dist < 0] = 0.0
    n_modules = min(n_modules, len(perts))
    cl = AgglomerativeClustering(
        n_clusters=n_modules, metric="precomputed", linkage="average"
    )
    labels = cl.fit_predict(dist)

    df = pd.DataFrame({"perturbation": perts, "module": labels})
    if "ground_truth_perturbations" in ad.uns:
        gt = ad.uns["ground_truth_perturbations"]
        df["program"] = df["perturbation"].map(
            lambda p: gt.get(p, {}).get("program", "?"))
    ad.uns["perturbation_modules"] = {
        int(m): df.loc[df["module"] == m, "perturbation"].tolist()
        for m in sorted(df["module"].unique())
    }
    return df.sort_values(["module", "perturbation"]).reset_index(drop=True)


def module_purity(modules: pd.DataFrame) -> float:
    """Fraction of perturbations whose module's majority program matches theirs.

    A simple agreement score between discovered modules and ground-truth
    programs (only meaningful on the synthetic atlas).
    """
    if "program" not in modules.columns:
        return float("nan")
    correct = 0
    for _m, grp in modules.groupby("module"):
        majority = grp["program"].mode().iloc[0]
        correct += (grp["program"] == majority).sum()
    return correct / len(modules)
