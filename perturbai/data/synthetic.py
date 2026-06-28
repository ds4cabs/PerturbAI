"""Synthetic whole-brain in vivo Perturb-seq atlas.

The real PerturbAI atlas (millions of cells, hundreds of cell types) lives on
Hugging Face (``datasets/perturbai/wholebrain_crispr_atlas``) and needs network,
GPUs, and a lot of RAM. To make this toolkit runnable and testable offline, we
generate a *small but structurally faithful* atlas with the same analysis-
relevant properties:

  * brain cell types with distinct marker-gene profiles (so clustering works);
  * gene **programs** (co-regulated modules);
  * CRISPR knockout perturbations that (a) knock down their target gene and
    (b) shift a program up/down — some strong, some deliberately inert;
  * non-targeting controls (NTC).

This means differential expression recovers each knockout's target + program,
effect scoring separates strong from inert perturbations, and functionally
related perturbations cluster into modules — exactly the analyses the atlas is
meant to support.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from ..atlas import AtlasData

# Brain cell types with canonical marker genes.
CELL_TYPES: Dict[str, List[str]] = {
    "Excitatory_neuron": ["Slc17a7", "Satb2", "Neurod6"],
    "Inhibitory_neuron": ["Gad1", "Gad2", "Dlx1"],
    "Astrocyte": ["Aqp4", "Gfap", "Slc1a3"],
    "Oligodendrocyte": ["Mbp", "Plp1", "Mog"],
    "Microglia": ["Cx3cr1", "C1qa", "Csf1r"],
    "OPC": ["Pdgfra", "Cspg4", "Olig2"],
}
CELL_TYPE_WEIGHTS = [0.30, 0.18, 0.18, 0.16, 0.10, 0.08]

# Co-regulated gene programs (modules) the perturbations act through.
PROGRAMS: Dict[str, List[str]] = {
    "synaptic": [f"Syn{i}" for i in range(1, 13)],
    "myelination": [f"Myl{i}" for i in range(1, 13)],
    "immune": [f"Imm{i}" for i in range(1, 13)],
    "cellcycle": [f"Ccg{i}" for i in range(1, 13)],
    "stress": [f"Str{i}" for i in range(1, 13)],
}

# CRISPR targets -> (program modulated, direction, strength). strength 0 => inert.
PERTURBATIONS: Dict[str, Tuple[str, int, float]] = {
    "Syngap1": ("synaptic", -1, 1.0), "Shank3": ("synaptic", -1, 0.8),
    "Mecp2": ("synaptic", -1, 0.9), "Scn2a": ("synaptic", -1, 0.7),
    "Mbp_reg": ("myelination", -1, 1.0), "Sox10": ("myelination", +1, 0.9),
    "Myrf": ("myelination", -1, 0.8),
    "Trem2": ("immune", -1, 1.0), "Tyrobp": ("immune", -1, 0.8),
    "Nfkb1": ("immune", +1, 0.9), "Il6ra": ("immune", +1, 0.6),
    "Tp53": ("cellcycle", -1, 1.0), "Ccnd1": ("cellcycle", +1, 0.9),
    "Mki67_reg": ("cellcycle", +1, 0.7),
    "Hsf1": ("stress", +1, 0.9), "Atf4": ("stress", +1, 0.8),
    "Xbp1": ("stress", +1, 0.7),
    # deliberately (near-)inert perturbations
    "Inert1": ("synaptic", +1, 0.0), "Inert2": ("immune", -1, 0.0),
    "Inert3": ("stress", +1, 0.05), "Inert4": ("myelination", -1, 0.05),
}

N_FILLER_GENES = 120  # generic genes with no program membership


def _build_gene_table() -> List[str]:
    genes: List[str] = []
    for markers in CELL_TYPES.values():
        genes.extend(markers)
    for prog in PROGRAMS.values():
        genes.extend(prog)
    for target in PERTURBATIONS:
        genes.append(target)
    genes.extend(f"Gene{i:04d}" for i in range(N_FILLER_GENES))
    # de-duplicate preserving order
    seen, out = set(), []
    for g in genes:
        if g not in seen:
            seen.add(g)
            out.append(g)
    return out


def generate_atlas(n_cells: int = 4800, seed: int = 0) -> AtlasData:
    rng = np.random.RandomState(seed)
    genes = _build_gene_table()
    gidx = {g: i for i, g in enumerate(genes)}
    G = len(genes)
    ctypes = list(CELL_TYPES)

    # Baseline log-mean expression per cell type.
    base = rng.normal(0.6, 0.4, size=(len(ctypes), G))
    for ci, ct in enumerate(ctypes):
        for m in CELL_TYPES[ct]:
            base[ci, gidx[m]] += 2.6  # marker boost

    # Perturbation -> additive log-mean effect vector.
    pert_effects: Dict[str, np.ndarray] = {}
    for target, (prog, direction, strength) in PERTURBATIONS.items():
        eff = np.zeros(G)
        if target in gidx:
            eff[gidx[target]] -= 2.2 * (strength if strength > 0 else 0.0)  # knockdown
        for g in PROGRAMS[prog]:
            eff[gidx[g]] += direction * 1.3 * strength
        pert_effects[target] = eff

    pert_names = list(PERTURBATIONS) + ["NTC"]
    # ~16% controls, remainder split across targets.
    n_ctrl = int(round(n_cells * 0.16))
    per_target = (n_cells - n_ctrl) // len(PERTURBATIONS)
    assign: List[str] = ["NTC"] * n_ctrl
    for t in PERTURBATIONS:
        assign.extend([t] * per_target)
    while len(assign) < n_cells:
        assign.append("NTC")
    rng.shuffle(assign)

    cell_types = rng.choice(len(ctypes), size=n_cells, p=CELL_TYPE_WEIGHTS)

    X = np.empty((n_cells, G), dtype=np.int32)
    depth = rng.gamma(shape=8.0, scale=1.0, size=n_cells)  # per-cell capture variation
    for i in range(n_cells):
        logmean = base[cell_types[i]].copy()
        pert = assign[i]
        if pert != "NTC":
            logmean += pert_effects[pert]
        logmean += rng.normal(0, 0.15, size=G)  # biological noise
        mean = np.exp(logmean) * (depth[i] / depth.mean())
        X[i] = rng.poisson(mean).astype(np.int32)

    obs = pd.DataFrame({
        "cell_type": [ctypes[c] for c in cell_types],
        "perturbation": assign,
    })
    var = pd.DataFrame(index=genes)
    var["program"] = [_program_of(g) for g in genes]
    ad = AtlasData(X=X.astype(np.float64), obs=obs, var=var)
    ad.layers["counts"] = X.astype(np.float64)
    ad.uns["programs"] = {k: list(v) for k, v in PROGRAMS.items()}
    ad.uns["ground_truth_perturbations"] = {
        t: {"program": p, "direction": d, "strength": s}
        for t, (p, d, s) in PERTURBATIONS.items()
    }
    return ad


def _program_of(gene: str) -> str:
    for prog, members in PROGRAMS.items():
        if gene in members:
            return prog
    return "none"
