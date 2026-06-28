# PerturbAI Architecture

A tour of the toolkit and the design choices behind a CPU-only, offline-runnable
Perturb-seq analysis stack.

## Pipeline

```
load_atlas ─► pp.recipe ─► cluster.cluster_cells ─► cluster.annotate_cell_types
                 │                                          │
                 │                                          ├─ cluster.ari (vs known labels)
                 ▼                                          ▼
        effects.perturbation_effects ──► modules.perturbation_modules ──► agent.interpret
                 │                              │                              │
            effect ranking              functional modules            summary + hypotheses
```

`pipeline.run_pipeline` runs all of it and returns an `AtlasResult` with every
intermediate table.

## 1. AtlasData (`atlas.py`)

A deliberately small AnnData-like container — `X` (cells×genes), `obs`, `var`,
`layers`, `obsm`, `uns` — with **no hard dependency** on scanpy/anndata so the
package installs and runs anywhere. It knows about perturbations: `control_mask`
recognizes the usual control labels (`NTC`, `non-targeting`, ...), and
`perturbations()` lists the targeted ones. `to_anndata()` is offered for interop
when anndata is present; `save_npz`/`load_npz` give dependency-free persistence.

## 2. Synthetic atlas (`data/synthetic.py`)

Generates data with the structure the analyses are meant to find:

- **6 brain cell types** (excitatory/inhibitory neurons, astrocyte,
  oligodendrocyte, microglia, OPC), each with canonical marker genes boosted in
  its baseline profile → clustering can recover them.
- **Gene programs** (synaptic, myelination, immune, cell-cycle, stress) — sets of
  co-regulated genes.
- **Perturbations**: each CRISPR knockout (a) knocks down its target gene and
  (b) shifts a program up/down with a given strength; several are deliberately
  **inert** so effect scoring has true negatives.
- **NTC controls** (~16% of cells); counts sampled from a Poisson model with
  per-cell capture depth.

Ground truth (each perturbation's program/direction/strength) is stored in
`uns` so tests and `module_purity` can score the results.

## 3. Preprocessing (`pp.py`)

The standard recipe in NumPy/SciPy/scikit-learn only:
`normalize_total` (library-size) → `log1p` → `highly_variable_genes`
(mean-binned dispersion z-score, Seurat-style) → `scale` (z-score + clip) →
`pca`. A **log-normalized copy is stashed in `layers['lognorm']`** before scaling
so differential expression runs on interpretable values.

## 4. Differential expression (`de.py`)

Per perturbation vs control, on `lognorm`: Welch's t-test per gene, log
fold-change as the difference of log-normalized means, and **Benjamini-Hochberg**
FDR (`benjamini_hochberg`, implemented directly). `significant_genes` and
`top_markers` filter/rank. For a knockout this surfaces the target gene plus its
program — the validation signal used throughout the tests.

## 5. Effect scoring (`effects.py`)

Three complementary measures vs control, per perturbation:
- **distance** — L2 between pseudobulk PCA centroids (mean shift);
- **energy** — energy distance in PCA space (distribution shift, subsampled);
- **n_de** — number of FDR-significant DE genes (with up/down split).

`effect_score` is the rank-average of distance and n_de, normalized to `[0,1]`,
giving one ranking that separates strong perturbations from inert ones. `hits()`
keeps those with a real effect.

## 6. Clustering & annotation (`cluster.py`)

KMeans on `X_pca` → `obs['cluster']`; each cluster is labeled by the marker panel
it expresses most strongly → `obs['cell_type_pred']`. `ari()` reports the
Adjusted Rand Index against known labels (≈0.99 on the synthetic atlas).

## 7. Functional modules (`modules.py`)

Each perturbation is summarized by its **DE log-fold-change signature** across all
genes. `perturbation_similarity` is the cosine similarity of those signatures;
`perturbation_modules` clusters them (agglomerative, average linkage on
1−cosine) into functional modules — recovering that knockouts acting through the
same program group together. `module_purity` scores modules against ground-truth
programs.

## 8. Reasoning agent (`agent.py`, `llm.py`)

The "AI reasoning" layer. `ReasoningAgent.interpret` builds a **rule-based draft**
(top hits, module groupings, three hypothesis templates) and calls
`LLMBackend.propose(system, user, fallback)`:
- **`auto`** → Claude (`claude-sonnet-4-6`) when `anthropic` + `ANTHROPIC_API_KEY`
  are present, else the mock;
- **`anthropic`** → asks Claude to return one JSON object refining the draft,
  preserving its keys; degrades to the draft on any error;
- **`mock`** → returns the draft verbatim (deterministic, offline).

The contract guarantees identical structure with or without an LLM, so the
pipeline is reproducible offline and richer online.

## Design principles

- **No heavy/fragile deps in the core.** scanpy, anndata, datasets, anthropic,
  RAPIDS are all optional extras; the core is numpy/scipy/scikit-learn/pandas.
- **Validatable.** The synthetic atlas has known ground truth, so every analysis
  has a metric (target recovery, effect ranking, ARI, module purity).
- **Real-data ready.** A single `AtlasData(X, obs, var)` is the only contract; a
  Hugging Face loader stub marks where the published atlas plugs in.
