#!/usr/bin/env python3
"""Whole-protein host-sex screening with heteroskedasticity-robust inference.

For every EBV protein and both reactivity metrics (mean D and fraction of windows
with D >= 2), the protein-level phenotype is regressed on participant sex adjusted
for age, BMI and experimental batch.  Standard errors use the HC3 sandwich
estimator with residual-degree-of-freedom t inference.  The script also reports:

* two-part hurdle decompositions (threshold-crossing probability change and
  conditional intensity among responders),
* a model additionally adjusted for the participant's mean reactivity across the
  other (non-target) EBV proteins,
* male and female baseline reactivity levels.

Outputs contain aggregate coefficients only; no participant identifiers are written.
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:  # keep --help available when the scientific stack is absent
    np = None
try:
    import pandas as pd
except ImportError:
    pd = None
try:
    import scipy.stats as st
except ImportError:
    st = None

LOGGER = logging.getLogger("whole_protein_sex_screen")


def resolve_input(project_root: str, patterns: Sequence[str], label: str,
                  required: bool = True) -> Optional[Path]:
    root = Path(project_root)
    for pattern in patterns:
        hits = sorted(p for p in root.rglob(pattern) if p.is_file())
        if hits:
            return hits[0]
    if required:
        raise FileNotFoundError(
            "Could not locate %s under %s; searched patterns: %s" % (label, root, list(patterns))
        )
    return None


def bh_fdr(pvalues: np.ndarray) -> np.ndarray:
    p = np.asarray(pvalues, dtype=np.float64)
    result = np.full_like(p, np.nan)
    valid = np.isfinite(p)
    values = p[valid]
    if values.size == 0:
        return result
    order = np.argsort(values)
    ranked = values[order]
    m = values.size
    adjusted = np.minimum.accumulate((ranked * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty_like(values)
    out[order] = np.clip(adjusted, 0.0, 1.0)
    result[valid] = out
    return result


def ols_hc3(y: np.ndarray, x: np.ndarray, target_index: int = 1) -> Optional[Dict[str, float]]:
    """Ordinary least squares with HC3 robust covariance and t inference."""
    ok = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
    n = int(ok.sum())
    if n < 50:
        return None
    yv = y[ok]
    xv = x[ok]
    if float(np.std(yv)) < 1e-12:
        return None
    target = xv[:, target_index]
    if np.unique(target).size < 2:
        return None

    scale = np.std(xv, axis=0)
    keep = np.ones(xv.shape[1], dtype=bool)
    keep[0] = True
    keep[1:] = scale[1:] > 0.0
    keep[target_index] = True
    dropped = int(np.sum(~keep))
    xc = xv[:, keep]
    rank = int(np.linalg.matrix_rank(xc))
    if rank < xc.shape[1]:
        return None

    xtx_inv = np.linalg.pinv(xc.T @ xc, rcond=1e-10)
    beta = xtx_inv @ (xc.T @ yv)
    residual = yv - xc @ beta
    leverage = np.einsum("ij,ji->i", xc, xtx_inv)
    weight = residual / np.maximum(1.0 - leverage, 1e-6)
    meat = xc.T @ (xc * (weight ** 2)[:, None])
    covariance = xtx_inv @ meat @ xtx_inv
    se = float(np.sqrt(max(covariance[target_index, target_index], 1e-30)))
    t_value = float(beta[target_index] / se)
    df = n - rank
    p_t = float(2.0 * st.t.sf(abs(t_value), df))
    p_z = float(2.0 * st.norm.sf(abs(t_value)))
    return {
        "beta": float(beta[target_index]),
        "se": se,
        "t": t_value,
        "p_t": p_t,
        "p_z": p_z,
        "n": float(n),
        "k": float(xc.shape[1]),
        "rank": float(rank),
        "df": float(df),
        "dropped_const": float(dropped),
    }


def logit_average_marginal_effect(y_binary: np.ndarray, x: np.ndarray, target_index: int = 1,
                                   max_iter: int = 100) -> Optional[Tuple[float, float]]:
    """Average marginal effect of the final design column in a binomial logit model."""
    ok = np.isfinite(y_binary) & np.all(np.isfinite(x), axis=1)
    if int(ok.sum()) < 50:
        return None
    y = y_binary[ok]
    design = x[ok]
    if np.unique(y).size < 2 or np.unique(design[:, target_index]).size < 2:
        return None
    beta = np.zeros(design.shape[1], dtype=np.float64)
    for _ in range(max_iter):
        linear = np.clip(design @ beta, -35.0, 35.0)
        probability = 1.0 / (1.0 + np.exp(-linear))
        gradient = design.T @ (probability - y)
        hessian = design.T @ (design * (probability * (1.0 - probability))[:, None])
        step = np.linalg.pinv(hessian, rcond=1e-10) @ gradient
        beta -= step
        if float(np.max(np.abs(step))) < 1e-8:
            break
    linear = np.clip(design @ beta, -35.0, 35.0)
    probability = 1.0 / (1.0 + np.exp(-linear))
    design_female = design.copy()
    design_male = design.copy()
    design_female[:, target_index] = 1.0
    design_male[:, target_index] = 0.0
    female = 1.0 / (1.0 + np.exp(-np.clip(design_female @ beta, -35.0, 35.0)))
    male = 1.0 / (1.0 + np.exp(-np.clip(design_male @ beta, -35.0, 35.0)))
    return 100.0 * float(np.mean(female - male)), float(probability.mean())


def pick_column(frame: pd.DataFrame, explicit: str, candidates: Sequence[str],
                label: str) -> str:
    if explicit and explicit in frame.columns:
        return explicit
    lowered = {str(c).lower(): str(c) for c in frame.columns}
    for candidate in candidates:
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]
    if explicit:
        raise KeyError("Column %s not found while resolving %s" % (explicit, label))
    raise KeyError("Could not infer %s column; pass it explicitly" % label)


def load_design(sample_map_path: Path, id_column: str, sex_column: str,
                age_column: str, bmi_column: str, batch_column: str,
                female_label: str) -> Tuple[pd.DataFrame, np.ndarray]:
    frame = pd.read_csv(sample_map_path, encoding="utf-8-sig", dtype=str)
    if id_column in frame.columns and frame[id_column].duplicated().any():
        duplicated = set(frame[id_column][frame[id_column].duplicated()])
        frame = frame[~frame[id_column].isin(duplicated)].reset_index(drop=True)
    sex_raw = frame[sex_column].astype(str).str.strip()
    female = (sex_raw == female_label).astype(float) if female_label else \
        (sex_raw.str.lower().str.contains("female")).astype(float)
    box = pd.get_dummies(frame[batch_column].astype(str), prefix="box", drop_first=True, dtype=float)
    design = pd.concat([
        pd.Series(1.0, index=frame.index, name="const"),
        pd.Series(female, index=frame.index, name="sex"),
        pd.Series(pd.to_numeric(frame[age_column], errors="coerce"), index=frame.index, name="age"),
        pd.Series(pd.to_numeric(frame[bmi_column], errors="coerce"), index=frame.index, name="bmi"),
        box,
    ], axis=1)
    return frame, design.to_numpy(dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=os.environ.get("PHIPSEQ_PROJECT_ROOT", str(Path.cwd())))
    parser.add_argument("--out-dir", default=str(Path.cwd() / "whole_protein_screen"))
    parser.add_argument("--matrix", default=None)
    parser.add_argument("--sample-map", default=None)
    parser.add_argument("--id-column", default="sample_id")
    parser.add_argument("--sex-column", default="sex")
    parser.add_argument("--age-column", default="age")
    parser.add_argument("--bmi-column", default="bmi")
    parser.add_argument("--batch-column", default="batch")
    parser.add_argument("--sequence-column", default="sample_index")
    parser.add_argument("--female-label", default="female")
    parser.add_argument("--min-n", type=int, default=50)
    parser.add_argument("--min-pos", type=int, default=10)
    parser.add_argument("--background", action="store_true", default=True,
                        help="Include the non-target EBV background-adjusted model")
    parser.add_argument("--no-background", dest="background", action="store_false")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    matrix_path = Path(args.matrix) if args.matrix else resolve_input(
        args.project_root, ["*D_matrix_4628*.tsv", "*D_matrix_4628*.txt"], "window matrix")
    sample_map_path = Path(args.sample_map) if args.sample_map else resolve_input(
        args.project_root, ["*participant*.csv", "*cohort*.csv", "*map*.csv"], "participant map")

    matrix = pd.read_csv(matrix_path, sep="\t", dtype=str)
    sample_cols = [c for c in matrix.columns if str(c).startswith("sample_")]
    values = matrix[sample_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    proteins = matrix["protein"].astype(str).str.strip().to_numpy()
    frame, design = load_design(sample_map_path, args.id_column, args.sex_column,
                                args.age_column, args.bmi_column, args.batch_column,
                                args.female_label)
    if values.shape[1] != len(frame):
        raise ValueError("Matrix participant count %d does not match annotation count %d" %
                         (values.shape[1], len(frame)))

    sample_number_to_column = {}
    for position, column in enumerate(sample_cols):
        sample_number_to_column[int(str(column).split("_")[1])] = position
    indices = [sample_number_to_column[int(value)] for value in frame[args.sequence_column].astype(int)]
    values = values[:, indices]
    n_subjects = values.shape[1]

    unique_proteins = sorted(set(proteins))
    protein_scores: Dict[str, Dict[str, np.ndarray]] = {}
    protein_background = {}
    for protein in unique_proteins:
        mask = proteins == protein
        block = values[mask, :]
        observed = np.sum(~np.isnan(block), axis=0)
        mean_d = np.where(observed > 0, np.nansum(block, axis=0) / np.maximum(observed, 1), np.nan)
        fraction = np.where(observed > 0,
                            np.sum(block >= 2.0, axis=0) / np.maximum(observed, 1), np.nan)
        protein_scores[protein] = {"meanD": mean_d, "fracD2": 100.0 * fraction}

    mean_matrix = np.column_stack([protein_scores[p]["meanD"] for p in unique_proteins])
    z = np.zeros_like(mean_matrix)
    for position in range(mean_matrix.shape[1]):
        column = mean_matrix[:, position]
        sd = np.nanstd(column, ddof=0)
        z[:, position] = 0.0 if sd <= 1e-12 else (column - np.nanmean(column)) / sd
    background = np.zeros_like(z)
    for position in range(z.shape[1]):
        mask = np.ones(z.shape[1], dtype=bool)
        mask[position] = False
        background[:, position] = np.nanmean(z[:, mask], axis=1)

    rows: List[Dict[str, object]] = []
    for protein in unique_proteins:
        background_column = background[unique_proteins.index(protein)]
        for metric in ("meanD", "fracD2"):
            y = protein_scores[protein][metric]
            fit = ols_hc3(y, design)
            if fit is None:
                continue
            row: Dict[str, object] = {
                "protein": protein,
                "metric": metric,
                "n": int(fit["n"]),
                "k": int(fit["k"]),
                "df": int(fit["df"]),
                "dropped_const": int(fit["dropped_const"]),
                "beta_sex": fit["beta"],
                "se_hc3": fit["se"],
                "t_hc3": fit["t"],
                "p_t": fit["p_t"],
                "p_z": fit["p_z"],
            }

            observed = np.isfinite(y)
            female_values = y[observed & (design[:, 1] == 1.0)]
            male_values = y[observed & (design[:, 1] == 0.0)]
            row["female_mean"] = float(np.mean(female_values)) if female_values.size else np.nan
            row["male_mean"] = float(np.mean(male_values)) if male_values.size else np.nan
            row["delta_mean"] = row["female_mean"] - row["male_mean"]

            if args.background:
                augmented = np.column_stack([design, background_column])
                adjusted = ols_hc3(y, augmented)
                if adjusted is not None:
                    row["beta_sex_bg_adjusted"] = adjusted["beta"]
                    row["se_bg_adjusted"] = adjusted["se"]
                    row["p_bg_adjusted"] = adjusted["p_t"]

            binary = (y >= 2.0).astype(float)
            binary[~np.isfinite(y)] = np.nan
            positive_count = int(np.nansum(binary == 1.0))
            binary_fit = ols_hc3(binary, design)
            if binary_fit is not None:
                row["hurdle_delta_prob_pp"] = 100.0 * binary_fit["beta"]
                row["hurdle_delta_prob_p"] = binary_fit["p_t"]
            if args.min_pos <= positive_count <= (int(observed.sum()) - args.min_pos):
                marginal = logit_average_marginal_effect(binary, design)
                if marginal is not None:
                    row["hurdle_logit_ame_pp"] = marginal[0]

            sex_positive = design[observed, 1]
            positive_mask = observed & (y >= 2.0)
            if np.sum((sex_positive == 1.0) & (y[observed] >= 2.0)) >= args.min_pos and \
               np.sum((sex_positive == 0.0) & (y[observed] >= 2.0)) >= args.min_pos:
                subset = design[positive_mask]
                column_sd = np.std(subset, axis=0)
                keep = column_sd > 1e-10
                keep[0] = True
                subset = subset[:, keep]
                sex_index = int(np.where(np.arange(design.shape[1])[keep] == 1)[0][0])
                intensity_fit = ols_hc3(y[positive_mask], subset, sex_index)
                if intensity_fit is not None:
                    row["hurdle_cond_intensity"] = intensity_fit["beta"]
                    row["hurdle_cond_p"] = intensity_fit["p_t"]
            rows.append(row)

    table = pd.DataFrame(rows)
    valid = table["p_t"].notna()
    table.loc[valid, "q_bh"] = bh_fdr(table.loc[valid, "p_t"].values)
    table.loc[valid, "bonferroni"] = np.minimum(1.0, table.loc[valid, "p_t"].values * len(table))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "whole_protein_sex_screen.csv", index=False)

    summary = table.groupby("metric").agg(
        n_tests=("protein", "count"),
        n_nominal_p_lt_005=("p_t", lambda values: int(np.sum(np.asarray(values) < 0.05))),
        min_p_t=("p_t", "min"),
        max_abs_beta=("beta_sex", lambda values: float(np.max(np.abs(np.asarray(values))))),
    )
    summary.to_csv(out_dir / "whole_protein_sex_screen_summary.csv")
    LOGGER.info("Wrote %d whole-protein sex tests", len(table))


if __name__ == "__main__":
    main()
