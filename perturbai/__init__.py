"""PerturbAI — an open analysis toolkit for whole-brain in vivo Perturb-seq atlases.

Inspired by PerturbAI's public whole-brain CRISPR atlas resource
(https://www.perturb.ai/news-0623-public-resources-whole-brain-crispr-atlas).
Provides the standard causal-biology analysis stack — preprocessing,
per-perturbation differential expression, effect scoring, cell-type clustering,
functional perturbation modules — plus an LLM-optional reasoning agent, all
runnable offline on a bundled synthetic atlas.
"""
from __future__ import annotations

__version__ = "0.1.0"

from . import cluster, de, effects, modules, pp
from .agent import Interpretation, ReasoningAgent
from .atlas import AtlasData
from .data import load_atlas
from .pipeline import AtlasResult, run_pipeline

__all__ = [
    "AtlasData",
    "load_atlas",
    "pp",
    "de",
    "effects",
    "cluster",
    "modules",
    "ReasoningAgent",
    "Interpretation",
    "run_pipeline",
    "AtlasResult",
    "__version__",
]
