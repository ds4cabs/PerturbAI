"""PerturbAI command-line interface.

    perturbai info                      atlas summary (cells, genes, perturbations)
    perturbai cluster                   cluster cells and report ARI vs cell types
    perturbai de <perturbation>         differential expression vs control
    perturbai effects                   rank perturbations by transcriptional effect
    perturbai modules                   discover functional perturbation modules
    perturbai run                       full pipeline + reasoning-agent interpretation
"""
from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from . import __version__, cluster, de as de_mod, effects as eff_mod, modules as mod_mod, pp
from .data import load_atlas
from .pipeline import run_pipeline


def _atlas(args):
    return load_atlas(n_cells=args.cells, seed=args.seed)


def cmd_info(args) -> int:
    ad = _atlas(args)
    print(f"PerturbAI v{__version__}  synthetic whole-brain Perturb-seq atlas")
    print(f"  cells={ad.n_obs}  genes={ad.n_vars}")
    print(f"  cell types: {', '.join(sorted(ad.obs['cell_type'].unique()))}")
    perts = ad.perturbations()
    print(f"  perturbations ({len(perts)}): {', '.join(perts)}")
    print(f"  controls (NTC): {int(ad.control_mask().sum())} cells")
    return 0


def cmd_cluster(args) -> int:
    ad = _atlas(args)
    pp.recipe(ad, seed=args.seed)
    cluster.cluster_cells(ad, n_clusters=args.clusters, seed=args.seed)
    cluster.annotate_cell_types(ad)
    print(f"clusters={args.clusters}  ARI vs true cell types = {cluster.ari(ad):.4f}")
    counts = ad.obs.groupby(["cluster", "cell_type_pred"]).size().reset_index(name="n")
    print(counts.to_string(index=False))
    return 0


def cmd_de(args) -> int:
    ad = _atlas(args)
    pp.recipe(ad, seed=args.seed)
    if args.perturbation not in ad.perturbations():
        print(f"unknown perturbation '{args.perturbation}'. Options: {', '.join(ad.perturbations())}")
        return 2
    df = de_mod.differential_expression(ad, args.perturbation)
    print(f"Differential expression: {args.perturbation} vs NTC (top {args.n})")
    cols = ["gene", "program", "log_fold_change", "q_value", "mean_pert", "mean_ctrl"]
    print(df.head(args.n)[cols].to_string(index=False))
    sig = de_mod.significant_genes(df)
    print(f"\nsignificant genes (q<0.05, |lfc|>=0.25): {len(sig)}")
    return 0


def cmd_effects(args) -> int:
    ad = _atlas(args)
    pp.recipe(ad, seed=args.seed)
    df = eff_mod.perturbation_effects(ad, seed=args.seed, compute_energy=not args.fast)
    cols = ["perturbation", "n_cells", "distance", "n_de", "n_up", "n_down", "effect_score", "top_genes"]
    if args.fast:
        cols.remove("distance")
    print(df[cols].to_string(index=False))
    return 0


def cmd_modules(args) -> int:
    ad = _atlas(args)
    pp.recipe(ad, seed=args.seed)
    df = mod_mod.perturbation_modules(ad, n_modules=args.modules)
    print(df.to_string(index=False))
    purity = mod_mod.module_purity(df)
    if purity == purity:  # not NaN
        print(f"\nmodule purity vs ground-truth programs: {purity:.3f}")
    return 0


def cmd_run(args) -> int:
    ad = _atlas(args)
    res = run_pipeline(ad, n_clusters=args.clusters, n_modules=args.modules,
                       backend=args.backend, seed=args.seed, compute_energy=not args.fast)
    m = res.meta
    print(f"PerturbAI v{__version__}  backend={m['backend']}  "
          f"cells={m['n_cells']} genes={m['n_genes']} perturbations={m['n_perturbations']}")
    print(f"cell-type clustering ARI = {res.ari:.4f}   module purity = {res.module_purity:.3f}")
    print("\n=== Top perturbation effects ===")
    cols = ["perturbation", "n_de", "effect_score", "top_genes"]
    print(res.effects[cols].head(args.top).to_string(index=False))
    print("\n=== Reasoning agent ===")
    print(res.interpretation.summary)
    print("\nHypotheses:")
    for i, h in enumerate(res.interpretation.hypotheses, 1):
        print(f"  {i}. {h}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="perturbai", description="Whole-brain Perturb-seq atlas analysis.")
    p.add_argument("--version", action="version", version=f"perturbai {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--cells", type=int, default=4800, help="synthetic atlas size")
        sp.add_argument("--seed", type=int, default=0)

    sp = sub.add_parser("info", help="atlas summary"); common(sp); sp.set_defaults(func=cmd_info)

    sp = sub.add_parser("cluster", help="cluster cells + ARI"); common(sp)
    sp.add_argument("--clusters", type=int, default=6); sp.set_defaults(func=cmd_cluster)

    sp = sub.add_parser("de", help="differential expression"); common(sp)
    sp.add_argument("perturbation"); sp.add_argument("-n", type=int, default=15); sp.set_defaults(func=cmd_de)

    sp = sub.add_parser("effects", help="rank perturbation effects"); common(sp)
    sp.add_argument("--fast", action="store_true", help="skip energy distance"); sp.set_defaults(func=cmd_effects)

    sp = sub.add_parser("modules", help="functional perturbation modules"); common(sp)
    sp.add_argument("--modules", type=int, default=5); sp.set_defaults(func=cmd_modules)

    sp = sub.add_parser("run", help="full pipeline + reasoning"); common(sp)
    sp.add_argument("--clusters", type=int, default=6); sp.add_argument("--modules", type=int, default=5)
    sp.add_argument("--top", type=int, default=6)
    sp.add_argument("--backend", choices=["auto", "mock", "anthropic"], default="auto")
    sp.add_argument("--fast", action="store_true"); sp.set_defaults(func=cmd_run)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv if argv is not None else sys.argv[1:])
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
