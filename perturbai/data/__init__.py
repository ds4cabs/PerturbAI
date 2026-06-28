"""Atlas data access.

``load_atlas`` returns the offline synthetic atlas. ``load_hf_atlas`` is a thin
optional loader for the real Hugging Face dataset when ``datasets`` + ``anndata``
are installed and the network is available.
"""
from __future__ import annotations

from ..atlas import AtlasData
from .synthetic import CELL_TYPES, PERTURBATIONS, PROGRAMS, generate_atlas

__all__ = ["load_atlas", "load_hf_atlas", "generate_atlas",
           "CELL_TYPES", "PERTURBATIONS", "PROGRAMS"]


def load_atlas(n_cells: int = 4800, seed: int = 0) -> AtlasData:
    """Load the bundled offline synthetic whole-brain Perturb-seq atlas."""
    return generate_atlas(n_cells=n_cells, seed=seed)


def load_hf_atlas(split: str = "train", max_cells: int = 50000):  # pragma: no cover - optional/network
    """Load PerturbAI's public atlas from Hugging Face (requires extras + network).

    Mirrors the structure of :class:`AtlasData`; needs ``pip install
    perturbai[hf,scanpy]``.
    """
    from datasets import load_dataset  # type: ignore

    ds = load_dataset("perturbai/wholebrain_crispr_atlas", split=split, streaming=True)
    raise NotImplementedError(
        "Real-atlas loading depends on the dataset's published schema; wire the "
        "Hugging Face fields into AtlasData(X, obs, var) here. The offline "
        "synthetic atlas (load_atlas) supports the full analysis pipeline."
    )
