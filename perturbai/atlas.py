"""AtlasData — a lightweight, dependency-free single-cell container.

Modeled on the parts of AnnData that Perturb-seq analysis actually needs, but
with no hard dependency on the scanpy/anndata stack so the toolkit runs anywhere:

  * ``X``      cells x genes matrix (counts, or processed in place)
  * ``obs``    per-cell metadata (DataFrame) — must carry ``perturbation`` and,
               for the atlas, ``cell_type``
  * ``var``    per-gene metadata (DataFrame), indexed by gene symbol
  * ``layers`` named alternative matrices (e.g. raw ``counts``)
  * ``obsm``   per-cell embeddings (e.g. ``X_pca``)
  * ``uns``    unstructured results (DE tables, modules, ...)

``to_anndata`` is offered for interop when anndata happens to be installed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

CONTROL_LABELS = ("NTC", "non-targeting", "control", "ctrl")


@dataclass
class AtlasData:
    X: np.ndarray
    obs: pd.DataFrame
    var: pd.DataFrame
    layers: Dict[str, np.ndarray] = field(default_factory=dict)
    obsm: Dict[str, np.ndarray] = field(default_factory=dict)
    uns: Dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.X.shape[0] != len(self.obs):
            raise ValueError(f"X has {self.X.shape[0]} rows but obs has {len(self.obs)}")
        if self.X.shape[1] != len(self.var):
            raise ValueError(f"X has {self.X.shape[1]} cols but var has {len(self.var)}")

    # -- shape ---------------------------------------------------------------
    @property
    def n_obs(self) -> int:
        return self.X.shape[0]

    @property
    def n_vars(self) -> int:
        return self.X.shape[1]

    @property
    def shape(self):
        return self.X.shape

    @property
    def gene_names(self) -> List[str]:
        return list(self.var.index)

    def __repr__(self) -> str:
        return (f"AtlasData({self.n_obs} cells x {self.n_vars} genes; "
                f"obs={list(self.obs.columns)}; layers={list(self.layers)}; "
                f"obsm={list(self.obsm)})")

    # -- perturbation helpers ------------------------------------------------
    @property
    def perturbation_key(self) -> str:
        return "perturbation"

    def control_mask(self) -> np.ndarray:
        labels = self.obs[self.perturbation_key].astype(str)
        low = labels.str.lower()
        mask = np.zeros(self.n_obs, dtype=bool)
        for c in CONTROL_LABELS:
            mask |= (low == c.lower()).to_numpy()
        return mask

    def perturbations(self, include_control: bool = False) -> List[str]:
        perts = sorted(self.obs[self.perturbation_key].astype(str).unique())
        if include_control:
            return perts
        ctrl = {c.lower() for c in CONTROL_LABELS}
        return [p for p in perts if p.lower() not in ctrl]

    def cells_for(self, perturbation: str) -> np.ndarray:
        return (self.obs[self.perturbation_key].astype(str) == perturbation).to_numpy()

    def gene_index(self, gene: str) -> int:
        return self.var.index.get_loc(gene)

    # -- transforms ----------------------------------------------------------
    def copy(self) -> "AtlasData":
        return AtlasData(
            X=self.X.copy(), obs=self.obs.copy(), var=self.var.copy(),
            layers={k: v.copy() for k, v in self.layers.items()},
            obsm={k: v.copy() for k, v in self.obsm.items()},
            uns=dict(self.uns),
        )

    def subset_genes(self, mask: np.ndarray) -> "AtlasData":
        return AtlasData(
            X=self.X[:, mask], obs=self.obs.copy(), var=self.var.loc[mask].copy(),
            layers={k: v[:, mask] for k, v in self.layers.items()},
            obsm=dict(self.obsm), uns=dict(self.uns),
        )

    # -- persistence ---------------------------------------------------------
    def save_npz(self, path: str) -> None:
        np.savez_compressed(
            path,
            X=self.X,
            var_names=np.array(self.var.index, dtype=object),
            obs_cols=np.array(list(self.obs.columns), dtype=object),
            obs_values=self.obs.to_numpy(dtype=object),
        )

    @classmethod
    def load_npz(cls, path: str) -> "AtlasData":
        d = np.load(path, allow_pickle=True)
        obs = pd.DataFrame(d["obs_values"], columns=list(d["obs_cols"]))
        var = pd.DataFrame(index=list(d["var_names"]))
        return cls(X=d["X"], obs=obs, var=var)

    def to_anndata(self):  # pragma: no cover - optional interop
        import anndata as ad

        adata = ad.AnnData(X=self.X, obs=self.obs.copy(), var=self.var.copy())
        for k, v in self.layers.items():
            adata.layers[k] = v
        for k, v in self.obsm.items():
            adata.obsm[k] = v
        adata.uns.update(self.uns)
        return adata
