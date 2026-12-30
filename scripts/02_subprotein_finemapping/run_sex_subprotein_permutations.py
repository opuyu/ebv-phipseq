#!/usr/bin/env python3
"""Segment-level host-sex fine-mapping with synchronous permutation and wild bootstrap.

For each protein, the whole-protein phenotype is decomposed into additive segment
contributions.  Segment-level sex effects are estimated by OLS with HC3 standard
errors.  Family-wise inference uses 20,000 synchronous within-batch permutations
that preserve the observed non-missing pattern of every segment, and a 10,000-draw
Rademacher wild bootstrap on the aggregated influence functions.  Heterogeneity is
summarised by a precision-weighted Cochran-style Q statistic and a Gini concentration
index.  Two-part hurdle diagnostics separate threshold crossing from conditional
intensity among responders.

Outputs are aggregate statistics only.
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
    import scipy.linalg as la
except ImportError:
    la = None
try:
    import scipy.optimize as opt
except ImportError:
    opt = None
try:
    import scipy.stats as st
except ImportError:
    st = None

LOGGER = logging.getLogger("sex_subprotein_permutations")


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


def holm_bonferroni(pvalues: np.ndarray) -> np.ndarray:
    values = np.asarray(pvalues, dtype=np.float64)
    result = np.full_like(values, np.nan)
    valid = np.isfinite(values)
    if not np.any(valid):
        return result
    ordered = np.argsort(values[valid])
    ranked = values[valid][ordered]
    m = ranked.size
    adjusted = np.clip(np.maximum.accumulate(ranked * (m - np.arange(m))), 0.0, 1.0)
    out = np.empty_like(ranked)
    out[ordered] = adjusted
    result[valid] = out
    return result


def gini_concentration(values: np.ndarray) -> float:
    x = np.sort(np.abs(np.asarray(values, dtype=np.float64)))
    x = x[np.isfinite(x)]
    n = x.size
    total = float(np.sum(x))
    if n <= 1 or total <= 1e-15:
        return 0.0
    index = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(index * x) / (n * total)) - (n + 1.0) / n)


def generate_synchronous_permutations(strata: np.ndarray, n: int, n_perm: int,
                                      rng: np.random.Generator) -> np.ndarray:
    """Permute participants synchronously within batch strata."""
    labels = pd.Series(np.asarray(strata).astype(str))
    buckets = [np.asarray(indices, dtype=np.int32) for indices in labels.groupby(labels).groups.values()]
    permutations = np.tile(np.arange(n, dtype=np.int32), (n_perm, 1))
    for row in range(n_perm):
        for bucket in buckets:
            if bucket.size > 1:
                permutations[row, bucket] = rng.permutation(bucket)
    return permutations


def fit_sex_segment(y_vector: np.ndarray, design: np.ndarray, strata: np.ndarray,
                   metric: str, n_perm: int, n_wild_boot: int,
                    min_pos: int, seed: int,
                    background: Optional[np.ndarray] = None) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Estimate segment-level sex effects for one protein and one metric."""
    rng = np.random.default_rng(seed)
    raw = np.asarray(y_vector, dtype=np.float64)
    observed_all = ~np.isnan(raw)
    count_observed = np.sum(observed_all, axis=1)
    valid_subject = count_observed > 0
    data = raw[valid_subject]
    observed = observed_all[valid_subject]
    counts = count_observed[valid_subject].astype(np.float64)
    design_sub = design[valid_subject]
    strata_sub = strata[valid_subject]

    n, g = data.shape
    if metric == "meanD":
        outcome = data.copy()
    elif metric == "fracD2":
        outcome = np.where(observed, 100.0 * (data >= 2.0).astype(np.float64), np.nan)
    else:
        raise ValueError("metric must be meanD or fracD2")

    protein_score = np.nansum(outcome, axis=1) / counts
    additive = np.where(observed, outcome / counts[:, None], 0.0)

    sex_column = 1
    x_sex = design_sub[:, sex_column]
    covariate_design = np.delete(design_sub, sex_column, axis=1)
    protein_fit = st_ols_hc3(protein_score, design_sub, sex_column)
    beta_protein, se_protein, p_protein = protein_fit["beta"], protein_fit["se"], protein_fit["p"]

    pinv_full = la.pinv(design_sub)
    effective_betas = pinv_full[sex_column, :] @ additive

    betas = np.zeros(g, dtype=np.float64)
    ses = np.zeros(g, dtype=np.float64)
    tstats = np.zeros(g, dtype=np.float64)
    pvalues = np.ones(g, dtype=np.float64)
    ci_low = np.zeros(g, dtype=np.float64)
    ci_high = np.zeros(g, dtype=np.float64)
    is_constant = np.zeros(g, dtype=bool)
    influence = np.zeros((n, g), dtype=np.float64)
    positive_counts = np.zeros(g, dtype=int)
    background_beta = np.full(g, np.nan)
    background_p = np.full(g, np.nan)
    hurdle_prob = np.full(g, np.nan)
    hurdle_ame = np.full(g, np.nan)
    hurdle_intensity = np.full(g, np.nan)
    hurdle_intensity_p = np.full(g, np.nan)

    for column in range(g):
        mask = observed[:, column]
        y = outcome[mask, column]
        xg = design_sub[mask]
        rank = int(np.linalg.matrix_rank(xg))
        if y.size <= rank + 1 or float(np.std(y)) < 1e-12:
            is_constant[column] = True
            continue

        fit = st_ols_hc3(y, xg, sex_column)
        if fit is None:
            is_constant[column] = True
            continue
        betas[column] = fit["beta"]
        ses[column] = fit["se"]
        tstats[column] = fit["t"]
        pvalues[column] = fit["p"]
        ci_low[column], ci_high[column] = fit["ci_low"], fit["ci_high"]

        pinv_xg = la.pinv(xg)
        leverage = np.einsum("ij,ji->i", xg, pinv_xg)
        influence[mask, column] = pinv_xg[sex_column, :] * fit["resid"] / np.maximum(1.0 - leverage, 1e-6)

        positive = data[mask, column] >= 2.0
        positive_counts[column] = int(np.sum(positive))
        binary = 100.0 * positive.astype(np.float64)
        if float(np.std(binary)) >= 1e-12:
            binary_fit = st_ols_hc3(binary, xg, sex_column)
            if binary_fit is not None:
                hurdle_prob[column] = binary_fit["beta"]
        if min_pos <= positive_counts[column] <= (y.size - min_pos):
            ame = logit_ame(positive.astype(float), xg, sex_column)
            if ame is not None:
                hurdle_ame[column] = ame
        sex_positive = xg[positive, sex_column]
        if np.sum(sex_positive == 1.0) >= min_pos and np.sum(sex_positive == 0.0) >= min_pos:
            subset = xg[positive]
            standard = np.std(subset, axis=0)
            keep = standard > 1e-10
            keep[0] = True
            subset = subset[:, keep]
            sex_index = int(np.where(np.arange(xg.shape[1])[keep] == sex_column)[0][0])
            intensity_fit = st_ols_hc3(data[mask, column][positive], subset, sex_index)
            if intensity_fit is not None:
                hurdle_intensity[column] = intensity_fit["beta"]
                hurdle_intensity_p[column] = intensity_fit["p"]

    active = np.where(~is_constant)[0]
    n_active = active.size
    q_het = 0.0
    p_het = 1.0
    p_fwer_perm = np.ones(g, dtype=np.float64)
    p_fwer_wild = np.ones(g, dtype=np.float64)

    safe_se = np.where((~is_constant) & (ses > 1e-12), ses, np.inf)
    boot_signs = rng.choice([-1.0, 1.0], size=(n_wild_boot, n))
    boot_delta = boot_signs @ influence
    boot_max_t = np.max(np.abs(boot_delta) / safe_se[None, :], axis=1)
    p_fwer_wild = np.where(
        is_constant, 1.0,
        (np.sum(boot_max_t[:, None] >= np.abs(tstats)[None, :], axis=0) + 1.0) / (n_wild_boot + 1.0),
    )

    if n_active > 0:
        if n_active >= 2:
            precision = 1.0 / np.maximum(ses[active] ** 2, 1e-18)
            weighted = float(np.sum(betas[active] * precision) / np.sum(precision))
            q_het = float(np.sum(precision * (betas[active] - weighted) ** 2))

        permutations = generate_synchronous_permutations(strata_sub, n, n_perm, rng)
        patterns: Dict[bytes, List[int]] = {}
        for position, column in enumerate(active):
            patterns.setdefault(observed[:, column].tobytes(), []).append(position)

        precomputed = []
        for columns in patterns.values():
            columns = active[columns]
            mask = observed[:, columns[0]]
            indices = np.where(mask)[0]
            basis = la.orth(covariate_design[indices], rcond=1e-10)
            leverage_z = np.sum(basis ** 2, axis=1)
            y_matrix = outcome[indices][:, columns]
            residual = y_matrix - basis @ (basis.T @ y_matrix)
            homogeneous = y_matrix - np.outer(x_sex[indices], np.full(len(columns), beta_protein))
            residual_hom = homogeneous - basis @ (basis.T @ homogeneous)
            precomputed.append((columns, indices, basis, leverage_z, residual,
                                residual ** 2, residual_hom, residual_hom ** 2))

        max_t_null = np.zeros(n_perm, dtype=np.float64)
        q_het_null = np.zeros(n_perm, dtype=np.float64)
        chunk = 2000
        for start in range(0, n_perm, chunk):
            end = min(start + chunk, n_perm)
            length = end - start
            perm_x = x_sex[permutations[start:end]]
            chunk_max = np.zeros(length, dtype=np.float64)
            chunk_beta = np.zeros((length, n_active), dtype=np.float64)
            chunk_var = np.ones((length, n_active), dtype=np.float64)
            for position, indices, basis, leverage_z, residual, residual_sq, residual_hom, residual_hom_sq in precomputed:
                x_block = perm_x[:, indices]
                xt = x_block - (x_block @ basis) @ basis.T
                xt_sq = xt ** 2
                s_xx = np.maximum(np.sum(xt_sq, axis=1, keepdims=True), 1e-15)
                weight = xt / s_xx
                leverage_full = leverage_z[None, :] + xt_sq / s_xx
                hc3_weight = (weight / np.maximum(1.0 - leverage_full, 1e-6)) ** 2
                sum_c_x2 = np.sum(hc3_weight * xt_sq, axis=1, keepdims=True)
                c_xt = hc3_weight * xt
                b_p = weight @ residual
                v_p = (hc3_weight @ residual_sq) - 2.0 * b_p * (c_xt @ residual) + (b_p ** 2) * sum_c_x2
                t_p = np.abs(b_p) / np.sqrt(np.maximum(v_p, 1e-30))
                chunk_max = np.maximum(chunk_max, np.max(t_p, axis=1))
                if n_active >= 2:
                    b_h = weight @ residual_hom
                    v_h = np.maximum((hc3_weight @ residual_hom_sq) - 2.0 * b_h * (c_xt @ residual_hom) +
                                     (b_h ** 2) * sum_c_x2, 1e-18)
                    chunk_beta[:, position] = b_h
                    chunk_var[:, position] = v_h
            max_t_null[start:end] = chunk_max
            if n_active >= 2:
                prec = 1.0 / chunk_var
                weighted_h = np.sum(chunk_beta * prec, axis=1, keepdims=True) / np.sum(prec, axis=1, keepdims=True)
                q_het_null[start:end] = np.sum(prec * (chunk_beta - weighted_h) ** 2, axis=1)

        p_fwer_perm[active] = (np.sum(max_t_null[:, None] >= np.abs(tstats[active])[None, :], axis=0) + 1.0) / (n_perm + 1.0)
        if n_active >= 2:
            p_het = float((np.sum(q_het_null >= q_het) + 1.0) / (n_perm + 1.0))

    weights = effective_betas / beta_protein if abs(beta_protein) > 1e-12 else np.full(g, np.nan)
    p_within_holm = holm_bonferroni(np.where(is_constant, 1.0, pvalues))

    table = pd.DataFrame({
        "segment_index": np.arange(g),
        "n_observations": np.sum(observed, axis=0),
        "n_missing": n - np.sum(observed, axis=0),
        "n_positive_Dge2": positive_counts,
        "is_constant": is_constant,
        "beta_segment": betas,
        "se_hc3": ses,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "t_hc3": tstats,
        "p_raw": pvalues,
        "p_within_protein_holm": p_within_holm,
        "p_fwer_permutation": p_fwer_perm,
        "p_fwer_wild_bootstrap": p_fwer_wild,
        "effective_beta": effective_betas,
        "additive_weight": weights,
        "beta_background_adjusted": background_beta,
        "p_background_adjusted": background_p,
        "hurdle_delta_prob": hurdle_prob,
        "hurdle_logit_ame": hurdle_ame,
        "hurdle_conditional_intensity": hurdle_intensity,
        "hurdle_conditional_p": hurdle_intensity_p,
    })

    summary = {
        "n_subjects": n,
        "n_segments": g,
        "n_active_segments": int(n_active),
        "beta_protein": beta_protein,
        "se_protein": se_protein,
        "p_protein": p_protein,
        "sum_effective_betas": float(np.sum(effective_betas)),
        "additivity_error": float(abs(np.sum(effective_betas) - beta_protein)),
        "gini_concentration": gini_concentration(effective_betas),
        "Q_het": q_het,
        "p_het": p_het,
        "sum_weights": float(np.nansum(weights)),
        "max_weight": float(np.nanmax(weights)) if np.any(np.isfinite(weights)) else np.nan,
    }
    if background is not None:
        background_sub = np.asarray(background, dtype=np.float64)[valid_subject]
        for column in range(g):
            mask = observed[:, column] & np.isfinite(background_sub)
            if int(mask.sum()) <= design_sub.shape[1] + 2:
                continue
            augmented = np.column_stack([design_sub[mask], background_sub[mask]])
            adjusted = st_ols_hc3(outcome[mask, column], augmented, sex_column)
            if adjusted is not None:
                background_beta[column] = adjusted["beta"]
                background_p[column] = adjusted["p"]
        table["beta_background_adjusted"] = background_beta
        table["p_background_adjusted"] = background_p

    return table, summary


def st_ols_hc3(y: np.ndarray, x: np.ndarray, target_index: int) -> Optional[Dict[str, float]]:
    """OLS with HC3 robust covariance and residual-degree-of-freedom t inference."""
    ok = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
    if int(ok.sum()) <= x.shape[1] + 1:
        return None
    yv, xv = y[ok], x[ok]
    if float(np.std(yv)) < 1e-12:
        return None
    xtx_inv = la.pinv(xv.T @ xv, rcond=1e-10)
    beta = xtx_inv @ (xv.T @ yv)
    resid = yv - xv @ beta
    leverage = np.einsum("ij,ji->i", xv, xtx_inv)
    weight = resid / np.maximum(1.0 - leverage, 1e-6)
    meat = xv.T @ (xv * weight ** 2)
    covariance = xtx_inv @ meat @ xtx_inv
    index = int(target_index)
    se = float(np.sqrt(max(covariance[index, index], 1e-30)))
    t_value = float(beta[index] / se)
    df = int(ok.sum()) - int(np.linalg.matrix_rank(xv))
    return {
        "beta": float(beta[index]),
        "se": se,
        "t": t_value,
        "p": float(2.0 * st.t.sf(abs(t_value), df)),
        "ci_low": float(beta[index] - 1.959964 * se),
        "ci_high": float(beta[index] + 1.959964 * se),
        "resid": resid,
    }


def logit_ame(y: np.ndarray, x: np.ndarray, column: int) -> Optional[float]:
    """Average marginal effect in percentage points for a binary logit model."""
    ok = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
    if int(ok.sum()) < 50 or np.unique(y[ok]).size < 2:
        return None
    yv, xv = y[ok], x[ok]
    beta = np.zeros(xv.shape[1], dtype=np.float64)
    for _ in range(100):
        linear = np.clip(xv @ beta, -35.0, 35.0)
        probability = 1.0 / (1.0 + np.exp(-linear))
        gradient = xv.T @ (probability - yv)
        hessian = xv.T @ (xv * (probability * (1.0 - probability))[:, None])
        step = la.pinv(hessian, rcond=1e-10) @ gradient
        beta -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    x_female, x_male = xv.copy(), xv.copy()
    x_female[:, column] = 1.0
    x_male[:, column] = 0.0
    female = 1.0 / (1.0 + np.exp(-np.clip(x_female @ beta, -35.0, 35.0)))
    male = 1.0 / (1.0 + np.exp(-np.clip(x_male @ beta, -35.0, 35.0)))
    return 100.0 * float(np.mean(female - male))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=os.environ.get("PHIPSEQ_PROJECT_ROOT", str(Path.cwd())))
    parser.add_argument("--out-dir", default=str(Path.cwd() / "sex_subprotein_permutations"))
    parser.add_argument("--sex-design", default=None)
    parser.add_argument("--sex-vectors", default=None)
    parser.add_argument("--vector-index", default=None)
    parser.add_argument("--background", default=None)
    parser.add_argument("--n-batch-perm", type=int, default=20000)
    parser.add_argument("--n-wild-boot", type=int, default=10000)
    parser.add_argument("--min-pos", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--proteins", default=None, help="Optional comma-separated protein subset")
    parser.add_argument("--metrics", default="meanD,fracD2")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    design_path = Path(args.sex_design) if args.sex_design else resolve_input(
        args.project_root, ["*sex_design*.csv", "*sex_1136*design*.csv"], "sex design table")
    vectors_path = Path(args.sex_vectors) if args.sex_vectors else resolve_input(
        args.project_root, ["*sex_vectors*.npy", "*sex_*vectors*.npy"], "sex response vectors")
    index_path = Path(args.vector_index) if args.vector_index else resolve_input(
        args.project_root, ["*vector_index*.csv", "*segments_index*.csv"], "segment index")
    background_path = Path(args.background) if args.background else resolve_input(
        args.project_root, ["*background*.csv", "*bg_other*.csv"], "background score table",
        required=False)

    design_frame = pd.read_csv(design_path)
    vectors = np.load(vectors_path)
    index_frame = pd.read_csv(index_path)
    if vectors.shape != (len(design_frame), len(index_frame)):
        raise ValueError("Vector matrix shape %s does not match design/index dimensions" % (vectors.shape,))
    required = ["sex", "age", "bmi", "box_id"]
    for column in required:
        if column not in design_frame.columns:
            raise KeyError("Design table missing column %s" % column)
    box = pd.get_dummies(design_frame["box_id"].astype(str), prefix="box", drop_first=True, dtype=float)
    design = np.column_stack([
        np.ones(len(design_frame)),
        design_frame["sex"].astype(float).to_numpy(),
        design_frame["age"].astype(float).to_numpy(),
        design_frame["bmi"].astype(float).to_numpy(),
        box.to_numpy(dtype=float),
    ])
    strata = design_frame["box_id"].astype(str).to_numpy()
    background_frame = pd.read_csv(background_path) if background_path is not None else None

    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    if any(m not in ("meanD", "fracD2") for m in metrics):
        raise ValueError("Unsupported metrics: %s" % metrics)
    proteins = sorted(index_frame["protein"].astype(str).unique())
    if args.proteins:
        proteins = [p for p in proteins if p in set(args.proteins.split(","))]

    all_vectors = []
    summaries = []
    for protein in proteins:
        positions = np.where(index_frame["protein"].astype(str).to_numpy() == protein)[0]
        if positions.size == 0:
            continue
        for metric in metrics:
            background_vector = None
            if background_frame is not None and protein in background_frame.columns:
                background_vector = background_frame[protein].to_numpy(dtype=np.float64)
                if len(background_vector) != len(design_frame):
                    raise ValueError("Background score length does not match the design table")
            table, summary = fit_sex_segment(vectors[:, positions], design, strata, metric,
                                             args.n_batch_perm, args.n_wild_boot, args.min_pos, args.seed,
                                             background=background_vector)
            table.insert(0, "protein", protein)
            table.insert(1, "metric", metric)
            table.insert(2, "segment_id", index_frame["bin"].astype(int).to_numpy()[positions])
            table.insert(3, "aa_start", index_frame["aa_start"].astype(int).to_numpy()[positions])
            table.insert(4, "aa_end", index_frame["aa_end"].astype(int).to_numpy()[positions])
            all_vectors.append(table)
            summary.update({"protein": protein, "metric": metric})
            summaries.append(summary)
            if summary["additivity_error"] >= 1e-10:
                raise AssertionError("Additive decomposition failed for %s/%s" % (protein, metric))

    if not all_vectors:
        raise RuntimeError("No segment results produced")
    pd.concat(all_vectors, ignore_index=True).to_csv(out_dir / "sex_segment_statistics.csv", index=False)
    pd.DataFrame(summaries).to_csv(out_dir / "sex_protein_summaries.csv", index=False)
    LOGGER.info("Wrote segment statistics for %d protein/metric combinations", len(summaries))


if __name__ == "__main__":
    main()
