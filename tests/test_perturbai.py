"""Tests for PerturbAI (offline, synthetic atlas)."""
from __future__ import annotations

import numpy as np
import pytest

import perturbai as pa
from perturbai import cluster, de, effects, modules, pp
from perturbai.agent import ReasoningAgent
from perturbai.atlas import AtlasData
from perturbai.de import benjamini_hochberg
from perturbai.llm import MockBackend


@pytest.fixture(scope="module")
def atlas():
    return pa.load_atlas(n_cells=2400, seed=0)


@pytest.fixture(scope="module")
def processed(atlas):
    ad = atlas.copy()
    pp.recipe(ad, seed=0)
    return ad


# --- atlas container --------------------------------------------------------
def test_atlas_shapes_and_controls(atlas):
    assert atlas.n_obs == 2400
    assert atlas.n_vars > 100
    assert atlas.control_mask().sum() > 0
    assert "NTC" not in atlas.perturbations()
    assert "Syngap1" in atlas.perturbations()


def test_atlas_subset_and_copy(atlas):
    mask = np.zeros(atlas.n_vars, dtype=bool)
    mask[:20] = True
    sub = atlas.subset_genes(mask)
    assert sub.n_vars == 20 and sub.n_obs == atlas.n_obs


def test_atlas_npz_roundtrip(tmp_path, atlas):
    p = str(tmp_path / "atlas.npz")
    atlas.save_npz(p)
    back = AtlasData.load_npz(p)
    assert back.shape == atlas.shape
    assert list(back.var.index) == atlas.gene_names


# --- preprocessing ----------------------------------------------------------
def test_recipe_produces_pca_and_hvg(processed):
    assert "X_pca" in processed.obsm
    assert processed.var["highly_variable"].sum() > 0
    assert "lognorm" in processed.layers


def test_normalize_equalizes_library_size(atlas):
    ad = atlas.copy()
    pp.normalize_total(ad, target_sum=1e4)
    totals = ad.X.sum(axis=1)
    assert np.allclose(totals, 1e4, rtol=1e-3)


# --- differential expression ------------------------------------------------
def test_bh_monotone_and_bounded():
    p = np.array([0.001, 0.5, 0.02, 0.9, 0.0001])
    q = benjamini_hochberg(p)
    assert np.all((q >= 0) & (q <= 1))
    assert q[np.argmin(p)] <= q[np.argmax(p)]


def test_de_recovers_knockdown_target(processed):
    df = de.differential_expression(processed, "Syngap1")
    top = df.head(5)["gene"].tolist()
    assert "Syngap1" in top  # the knocked-down gene surfaces as a top hit
    # its synaptic program should be enriched among significant genes
    sig = de.significant_genes(df)
    assert (sig["program"] == "synaptic").sum() >= 3


# --- effect scoring ---------------------------------------------------------
def test_effects_rank_strong_above_inert(processed):
    eff = effects.perturbation_effects(processed, seed=0, compute_energy=False)
    score = dict(zip(eff["perturbation"], eff["effect_score"]))
    assert score["Syngap1"] > score["Inert1"]
    assert score["Tp53"] > score["Inert2"]


# --- clustering -------------------------------------------------------------
def test_clustering_recovers_cell_types(processed):
    cluster.cluster_cells(processed, n_clusters=6, seed=0)
    cluster.annotate_cell_types(processed)
    assert cluster.ari(processed) > 0.7  # strong recovery of the 6 cell types


# --- modules ----------------------------------------------------------------
def test_modules_group_same_program(processed):
    mods = modules.perturbation_modules(processed, n_modules=5)
    # the four synaptic knockouts should mostly share a module
    syn = mods[mods["perturbation"].isin(["Syngap1", "Shank3", "Mecp2", "Scn2a"])]
    assert syn["module"].value_counts().iloc[0] >= 3


def test_perturbation_similarity_square(processed):
    sim = modules.perturbation_similarity(processed)
    assert sim.shape[0] == sim.shape[1] == len(processed.perturbations())
    assert np.allclose(np.diag(sim.to_numpy()), 1.0, atol=1e-6)


# --- reasoning agent --------------------------------------------------------
def test_reasoning_agent_offline(processed):
    eff = effects.perturbation_effects(processed, seed=0, compute_energy=False)
    mods = modules.perturbation_modules(processed, n_modules=5)
    agent = ReasoningAgent(MockBackend())
    interp = agent.interpret(eff, mods, top=5)
    assert interp.summary and len(interp.hypotheses) >= 2
    assert len(interp.top_hits) == 5


# --- pipeline ---------------------------------------------------------------
def test_full_pipeline(atlas):
    res = pa.run_pipeline(atlas.copy(), seed=0, compute_energy=False)
    assert res.ari > 0.7
    assert not res.effects.empty
    assert res.meta["backend"] in ("mock", "anthropic")
