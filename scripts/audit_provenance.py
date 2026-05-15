"""Audit paper artifacts against local code and result files.

This script does not infer hidden provenance. It checks explicit LaTeX inputs,
known result directories, notebooks, and scripts, then writes a machine-readable
manifest that can be reviewed before updating paper claims.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from result_utils import PROJECT_ROOT, ensure_parent, parse_latex_inputs


KNOWN_CHAINS = {
    "tables/direct_evaluation.tex": {
        "status": "partially supported",
        "scripts": "experiments/runner.py; experiments/runner_reg.py; notebooks/compile.ipynb; scripts/compile_imputation_results.py",
        "intermediate": "results/imputation/classification/*.pkl; results/imputation/regression/*.pkl",
        "gap": "No result pickle directory or source CSV is checked in; table is a final LaTeX artifact only.",
    },
    "tables/post_pred_full_test.tex": {
        "status": "partially supported",
        "scripts": "experiments/post_prediction.py; notebooks/compile_post.ipynb; scripts/compile_post_prediction_results.py",
        "intermediate": "results/post_prediction/classification/*.pkl",
        "gap": "Generation path is notebook/script based, but source pickles are not checked in.",
    },
    "tables/post_pred_imp_test.tex": {
        "status": "partially supported",
        "scripts": "experiments/post_prediction.py; notebooks/compile_post.ipynb; scripts/compile_post_prediction_results.py",
        "intermediate": "results/post_prediction/classification/*.pkl",
        "gap": "Same source as full-test downstream table; source pickles are not checked in.",
    },
    "tables/post_pred_full_test_reg.tex": {
        "status": "partially supported",
        "scripts": "experiments/post_prediction.py; notebooks/compile_post.ipynb; scripts/compile_post_prediction_results.py",
        "intermediate": "results/post_prediction/regression/*.pkl",
        "gap": "No regression post-prediction result pickles are checked in.",
    },
    "tables/post_pred_imp_test_reg.tex": {
        "status": "partially supported",
        "scripts": "experiments/post_prediction.py; notebooks/compile_post.ipynb; scripts/compile_post_prediction_results.py",
        "intermediate": "results/post_prediction/regression/*.pkl",
        "gap": "No regression post-prediction result pickles are checked in.",
    },
    "tables/imp_feats.tex": {
        "status": "partially supported",
        "scripts": "experiments/permutation_importance.py; notebooks/compile_perm.ipynb; scripts/compile_permutation_results.py",
        "intermediate": "results/permutation_importance/classification/*.pkl",
        "gap": "Permutation result pickles are not checked in; current runner computes importance after imputation but table provenance remains notebook-mediated.",
    },
}


def build_manifest(paper_dir: Path, code_dir: Path) -> pd.DataFrame:
    explicit = parse_latex_inputs(paper_dir / "main.tex")
    rows = []
    for record in explicit.to_dict(orient="records"):
        chain = KNOWN_CHAINS.get(record["path"], {})
        if not chain and str(record["path"]).startswith("figures/internal_check/"):
            chain = {
                "status": "partially supported",
                "scripts": "experiments/internal_check.py; notebooks/rf_internal_check.ipynb; scripts/internal_check_quantification.py",
                "intermediate": "results/internal_checks/scores/*.csv; results/internal_checks/figures/*.pdf",
                "gap": "Figure filenames match the internal-check workflow convention, but source score CSVs are not checked in with the paper PDFs.",
            }
        rows.append(
            {
                "paper_artifact": record["path"],
                "kind": record["kind"],
                "main_tex_line": record["line"],
                "artifact_exists": record["exists"],
                "provenance_status": chain.get("status", "unclear"),
                "generating_scripts": chain.get("scripts", ""),
                "intermediate_artifacts": chain.get("intermediate", ""),
                "final_artifact": str(paper_dir / record["path"]),
                "gap_or_note": chain.get("gap", "No explicit generation chain found in code."),
            }
        )

    for path in sorted(code_dir.glob("results/**/*.pkl")):
        rows.append(
            {
                "paper_artifact": "",
                "kind": "result_pickle",
                "main_tex_line": "",
                "artifact_exists": True,
                "provenance_status": "raw result artifact present",
                "generating_scripts": "",
                "intermediate_artifacts": str(path.relative_to(code_dir)),
                "final_artifact": "",
                "gap_or_note": "Raw result file currently present under RF-Imputation-Code/results.",
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper-dir", type=Path, default=PROJECT_ROOT.parent / "RF-Imputation-ICMLA-2026")
    parser.add_argument("--code-dir", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results_manifest.csv")
    args = parser.parse_args()

    df = build_manifest(args.paper_dir, args.code_dir)
    ensure_parent(args.output)
    df.to_csv(args.output, index=False)
    print(f"Wrote {len(df)} manifest rows to {args.output}")
    missing = df[(df["kind"].isin(["table", "figure"])) & (~df["artifact_exists"].astype(bool))]
    if not missing.empty:
        print("Missing paper artifacts:")
        print(missing[["kind", "paper_artifact", "main_tex_line"]].to_string(index=False))


if __name__ == "__main__":
    main()
