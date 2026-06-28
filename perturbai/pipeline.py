"""End-to-end Perturb-seq atlas analysis pipeline.

Ties the modules together into one call: preprocess -> cluster & annotate ->
score perturbation effects -> discover functional modules -> reason. Returns a
:class:`AtlasResult` holding every intermediate table so callers can inspect or
export any stage.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from . import cluster, effects as effects_mod, modules as modules_mod, pp
from .agent import Interpretation, ReasoningAgent
from .atlas import AtlasData


@dataclass
class AtlasResult:
    adata: AtlasData
    effects: pd.DataFrame
    modules: pd.DataFrame
    interpretation: Interpretation
    ari: Optional[float] = None
    module_purity: Optional[float] = None
    meta: dict = field(default_factory=dict)


def run_pipeline(adata: AtlasData, n_clusters: int = 6, n_modules: int = 5,
                 n_top_genes: int = 80, n_comps: int = 30, top: int = 5,
                 backend: str = "auto", seed: int = 0,
                 compute_energy: bool = True) -> AtlasResult:
    pp.recipe(adata, n_top_genes=n_top_genes, n_comps=n_comps, seed=seed)

    cluster.cluster_cells(adata, n_clusters=n_clusters, seed=seed)
    cluster.annotate_cell_types(adata)
    ari = cluster.ari(adata) if "cell_type" in adata.obs else None

    eff = effects_mod.perturbation_effects(adata, seed=seed, compute_energy=compute_energy)
    mods = modules_mod.perturbation_modules(adata, n_modules=n_modules)
    purity = modules_mod.module_purity(mods) if "program" in mods else None

    from .llm import get_backend
    agent = ReasoningAgent(get_backend(backend))
    interp = agent.interpret(eff, mods, top=top)

    return AtlasResult(
        adata=adata, effects=eff, modules=mods, interpretation=interp,
        ari=ari, module_purity=purity,
        meta={"backend": agent.backend_name, "n_cells": adata.n_obs,
              "n_genes": adata.n_vars, "n_perturbations": len(adata.perturbations())},
    )
