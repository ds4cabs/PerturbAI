"""Reasoning agent — turns analysis tables into interpretation + hypotheses.

This is the small "reasoning agent" layer of the stack: it reads the effect
ranking and the functional modules, drafts a rule-based interpretation and a set
of testable hypotheses, and (when Claude is configured) asks the model to sharpen
the narrative. Offline it returns the deterministic draft, so results are stable
and reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import pandas as pd

from .llm import LLMBackend, get_backend


@dataclass
class Interpretation:
    summary: str
    hypotheses: List[str] = field(default_factory=list)
    top_hits: List[str] = field(default_factory=list)
    modules: Dict[str, List[str]] = field(default_factory=dict)


class ReasoningAgent:
    def __init__(self, backend: LLMBackend = None) -> None:
        self.backend = backend or get_backend("auto")

    @property
    def backend_name(self) -> str:
        return self.backend.name

    def interpret(self, effects: pd.DataFrame, modules: pd.DataFrame,
                  top: int = 5) -> Interpretation:
        hits = effects.head(top)
        top_hits = hits["perturbation"].tolist()

        mod_map: Dict[str, List[str]] = {}
        for m, grp in modules.groupby("module"):
            mod_map[f"module_{int(m)}"] = grp["perturbation"].tolist()

        # Rule-based draft.
        lines = []
        for _, r in hits.iterrows():
            lines.append(f"{r['perturbation']} (effect={r['effect_score']:.2f}, "
                         f"{int(r['n_de'])} DE genes: up {int(r['n_up'])}/down {int(r['n_down'])}; "
                         f"top: {r['top_genes']})")
        summary = (
            f"{len(effects)} perturbations were scored against non-targeting control. "
            f"The strongest transcriptional effects came from: {', '.join(top_hits)}. "
            f"Perturbations grouped into {modules['module'].nunique()} functional modules, "
            f"suggesting shared downstream programs within each module."
        )
        hypotheses = [
            f"{top_hits[0]} is a master regulator of its module's program; its knockout "
            f"should phenocopy other module members." if top_hits else "",
            "Perturbations within the same module act on a common pathway and may be "
            "epistatic; test double knockouts for non-additive effects.",
            "Low-effect perturbations are candidate negative controls or act in cell types "
            "under-represented here; stratify the analysis by cell type to confirm.",
        ]
        hypotheses = [h for h in hypotheses if h]

        fallback = {"summary": summary, "hypotheses": hypotheses,
                    "detail": lines, "top_hits": top_hits}
        system = (
            "You are a computational biologist interpreting an in vivo whole-brain "
            "Perturb-seq CRISPR screen. Be precise and hypothesis-driven. Keep the "
            "same JSON keys; 'hypotheses' must be a list of testable statements."
        )
        user = (
            "Effect ranking (top rows):\n"
            + hits.to_string(index=False)
            + "\n\nFunctional modules:\n"
            + modules.to_string(index=False)
        )
        decision = self.backend.propose(system, user, fallback)

        return Interpretation(
            summary=decision.get("summary", summary),
            hypotheses=list(decision.get("hypotheses", hypotheses)),
            top_hits=top_hits,
            modules=mod_map,
        )
