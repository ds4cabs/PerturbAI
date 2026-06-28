"""PerturbAI quickstart.

Loads the offline synthetic whole-brain Perturb-seq atlas and runs the full
analysis: preprocess -> cluster & annotate cell types -> score perturbation
effects -> discover functional modules -> reason over the results.

Runs fully offline with a deterministic reasoning fallback. To use Claude for
the reasoning agent, install `perturbai[claude]`, set ANTHROPIC_API_KEY, and
pass backend="anthropic" to run_pipeline.

    python examples/quickstart.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import perturbai as pa  # noqa: E402


def main() -> None:
    ad = pa.load_atlas(n_cells=4800, seed=0)
    print(f"Loaded atlas: {ad}\n")

    res = pa.run_pipeline(ad, backend="auto", seed=0)
    m = res.meta
    print(f"Reasoning backend: {m['backend']}")
    print(f"Cell-type clustering ARI: {res.ari:.4f}  "
          f"(6 brain cell types recovered from {m['n_cells']} cells)")
    print(f"Module purity vs ground-truth programs: {res.module_purity:.3f}\n")

    print("Top perturbation hits (by transcriptional effect):")
    cols = ["perturbation", "n_de", "n_up", "n_down", "effect_score", "top_genes"]
    print(res.effects[cols].head(8).to_string(index=False))

    print("\nFunctional perturbation modules:")
    for mod, members in res.adata.uns["perturbation_modules"].items():
        print(f"  module {mod}: {', '.join(members)}")

    print("\nReasoning agent summary:")
    print(" ", res.interpretation.summary)
    print("\nHypotheses:")
    for i, h in enumerate(res.interpretation.hypotheses, 1):
        print(f"  {i}. {h}")

    # Spotlight one knockout's signature.
    print("\nExample DE — Syngap1 knockout vs control (top 6 genes):")
    df = pa.de.differential_expression(res.adata, "Syngap1")
    print(df.head(6)[["gene", "program", "log_fold_change", "q_value"]].to_string(index=False))


if __name__ == "__main__":
    main()
