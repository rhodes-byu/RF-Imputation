"""Check LaTeX table and figure references for existence and duplicate usage."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from result_utils import PROJECT_ROOT, ensure_parent, parse_latex_inputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper-dir", type=Path, default=PROJECT_ROOT.parent / "RF-Imputation-ICMLA-2026")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "paper_artifact_check.csv")
    args = parser.parse_args()

    df = parse_latex_inputs(args.paper_dir / "main.tex")
    counts = df.groupby(["kind", "path"]).size().rename("reference_count").reset_index()
    out = df.merge(counts, on=["kind", "path"], how="left")
    out["issue"] = ""
    out.loc[~out["exists"], "issue"] = "missing artifact"
    out.loc[(out["reference_count"] > 1) & (out["issue"] == ""), "issue"] = "duplicate reference"

    ensure_parent(args.output)
    out.to_csv(args.output, index=False)
    print(out.to_string(index=False))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
