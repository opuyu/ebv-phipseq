#!/usr/bin/env python3
"""Haplotype-profile concordance, module decomposition, and out-of-fold signal shares.

Three linked analyses are implemented:

1. Equal-weight additive decomposition of the Latency III module
   (EBNA2 + EBNA3A + EBNA3B) into per-protein contributions whose shares sum to one.
2. Haplotype-profile concordance: for allele sets that tag the same physical
   haplotype, segment-level effect profiles are correlated across all segments and
   the peak segment is compared.
3. Family-blocked five-fold out-of-fold attribution: in each fold the coupled peak
   cluster is defined from training data only (segment correlation >= 0.80), and the
   held-out peak and leave-peak contributions are re-estimated under the fixed
   variance components, giving a centered signal-composition share.

Outputs are aggregate statistics only.
"""

from __future__ import annotations

import argparse
import logging
import math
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

LOGGER = logging.getLogger("haplotype_conditional_oof")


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


def load_gcta_grm(prefix: Path) -> Tuple[pd.DataFrame, np.ndarray]:
    id_frame = pd.read_csv(str(prefix) + ".grm.id", sep=r"\s+", header=None,
                           names=["FID", "IID"], dtype=str)
    n = len(id_frame)
    matrix = np.zeros((n, n), dtype=np.float64)
    binary_path = Path(str(prefix) + ".grm.bin")
    if binary_path.is_file():
        raw = np.fromfile(binary_path, dtype=np.float32)
        rows, columns = np.tril_indices(n)
        matrix[rows, columns] = raw.astype(np.float64)
        matrix[columns, rows] = matrix[rows, columns]
    else:
        import gzip
        with gzip.open(str(prefix) + ".grm.gz", "rt") as handle:
            for line in handle:
                fields = line.split()
                if len(fields) < 4:
                    continue
                i, j = int(fields[0]) - 1, int(fields[1]) - 1
                matrix[i, j] = matrix[j, i] = float(fields[3])
    return id_frame, matrix


def build_null_spectral_basis(z: np.ndarray, k: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    u_full, singular, _ = la.svd(z, full_matrices=True)
    tolerance = 1e-10 * float(singular[0]) if singular.size else 1e-12
    rank_z = int(np.sum(singular > tolerance))
    u_null = u_full[:, rank_z:]
    projected = u_null.T @ k @ u_null
    projected = 0.5 * (projected + projected.T)
    eigenvalues, eigenvectors = la.eigh(projected)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    return u_null @ eigenvectors, eigenvalues, rank_z


def fit_reml(y_w: np.ndarray, eigenvalues: np.ndarray) -> Tuple[float, float]:
    df = eigenvalues.size
    squared = y_w ** 2
    total = float(np.sum(squared))
    if df <= 0 or total <= 1e-20:
        return 0.0, 1e-12

    def objective(log_delta: float) -> float:
        delta = np.exp(log_delta)
        denominator = eigenvalues + delta
        sg2 = float(np.sum(squared / denominator)) / df
        if sg2 <= 1e-18:
            return 1e15
        return 0.5 * (df * np.log(sg2) + float(np.sum(np.log(denominator))))

    result = opt.minimize_scalar(objective, bounds=(-12.0, 12.0), method="bounded")
    best = float(np.exp(result.x))
    ll_reml = -float(result.fun)
    var_ols = total / df
    if -0.5 * df * math.log(max(var_ols, 1e-18)) >= ll_reml or best > 1e5:
        return 0.0, var_ols
    sg2 = float(np.sum(squared / (eigenvalues + best))) / df
    return sg2, sg2 * best


def eval_mlma(y: np.ndarray, allele: np.ndarray, w: np.ndarray,
              eigenvalues: np.ndarray, fixed: Optional[Tuple[float, float]]):
    yw = w.T @ y
    aw = w.T @ allele
    if fixed is None:
        sg2, se2 = fit_reml(yw, eigenvalues)
    else:
        sg2, se2 = fixed
    inverse = 1.0 / np.maximum(sg2 * eigenvalues + se2, 1e-12)
    denominator = float(np.sum((aw ** 2) * inverse))
    if denominator <= 1e-15:
        return 0.0, np.nan, 0.0, 1.0
    beta = float(np.sum(aw * yw * inverse)) / denominator
    se = 1.0 / math.sqrt(denominator)
    z = beta / se
    return beta, se, z, float(st.chi2.sf(z * z, 1))


def build_design(covar: pd.DataFrame) -> np.ndarray:
    components = ["PC%d" % i for i in range(1, 11) if "PC%d" % i in covar.columns]
    box = pd.get_dummies(covar["box_id"].astype(str), prefix="box", drop_first=True, dtype=float)
    return pd.concat([
        pd.Series(1.0, index=covar.index, name="const"),
        covar[["sex", "age", "bmi"] + components].astype(float),
        box,
    ], axis=1).to_numpy(dtype=np.float64)


def outcome(raw: np.ndarray, metric: str) -> np.ndarray:
    if metric == "meanD":
        return raw.astype(np.float64)
    observed = ~np.isnan(raw)
    return np.where(observed, 100.0 * (raw >= 2.0).astype(np.float64), np.nan)


def protein_score(vectors: np.ndarray, positions: np.ndarray, metric: str) -> np.ndarray:
    transformed = outcome(vectors[:, positions], metric)
    observed = ~np.isnan(transformed)
    counts = observed.sum(axis=1)
    result = np.full(transformed.shape[0], np.nan)
    ok = counts > 0
    result[ok] = np.nansum(transformed[ok], axis=1) / counts[ok]
    return result


def fixed_hsq(vc: pd.DataFrame, trait: str, metric: str) -> Tuple[float, float]:
    row = vc.loc[vc["trait"].astype(str) == trait]
    if len(row) != 1:
        raise ValueError("Null variance component trait not unique: %s" % trait)
    vg = max(float(row["VG"].iloc[0]), 0.0)
    ve = max(float(row["VE"].iloc[0]), 1e-8)
    return (vg * 1e4, ve * 1e4) if metric == "fracD2" else (vg, ve)


def load_cohort(project_root: str):
    matrix_path = resolve_input(project_root, ["*segment_matrix*.tsv", "*D_matrix_2341*.tsv", "*dedup*.tsv"],
                                "segment matrix")
    traits_path = resolve_input(project_root, ["*traits*dedup*.csv", "*traits*.csv"], "trait table")
    grm_prefix = resolve_input(project_root, ["*nochr6.grm.bin", "*nochr6.grm.gz"], "GRM prefix")
    if grm_prefix.suffix == ".gz":
        grm_prefix = grm_prefix.with_suffix("").with_suffix("")
    elif grm_prefix.suffix == ".bin":
        grm_prefix = grm_prefix.with_suffix("")
    id_frame, grm = load_gcta_grm(grm_prefix)

    matrix = pd.read_csv(matrix_path, sep="\t", dtype=str)
    sample_columns = [c for c in matrix.columns if str(c).startswith("sample_")]
    values = matrix[sample_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    traits = pd.read_csv(traits_path, encoding="utf-8-sig", dtype={"FID": str})
    sequence_column = None
    for column in traits.columns:
        candidate = pd.to_numeric(traits[column], errors="coerce")
        if candidate.notna().all() and candidate.between(1, len(sample_columns)).all():
            sequence_column = column
            break
    column_map = {int(str(c).split("_")[1]): position for position, c in enumerate(sample_columns)}
    indices = [column_map[int(value)] for value in traits[sequence_column].astype(int)]
    trait_matrix = values[:, indices].T
    fid_to_row = {fid: row for row, fid in enumerate(traits["FID"].astype(str))}
    order = [fid_to_row[fid] for fid in id_frame["FID"].astype(str)]
    return trait_matrix[order, :], id_frame


def module_decomposition(vectors: np.ndarray, index_frame: pd.DataFrame, dose: pd.DataFrame,
                         covar: pd.DataFrame, grm: np.ndarray, vc: pd.DataFrame,
                         allele: str) -> pd.DataFrame:
    """Equal-weight additive decomposition of the Latency III module."""
    components = ["EBNA2", "EBNA3A", "EBNA3B"]
    component_scores = []
    for protein in components:
        positions = np.where(index_frame["protein"].astype(str).to_numpy() == protein)[0]
        component_scores.append(protein_score(vectors, positions, "meanD"))
    module_score = np.nanmean(np.column_stack(component_scores), axis=1)
    design = build_design(covar)
    w, eigenvalues, _ = build_null_spectral_basis(design, grm)
    allele_dosage = dose[allele].to_numpy(dtype=np.float64)
    module_beta, _, _, _ = eval_mlma(module_score, allele_dosage, w, eigenvalues,
                                     fixed_hsq(vc, "module_EBNA2_EBNA3", "meanD"))
    rows: List[Dict[str, object]] = []
    component_betas = []
    for protein, score in zip(components, component_scores):
        beta, _, _, _ = eval_mlma(score, allele_dosage, w, eigenvalues,
                                  fixed_hsq(vc, "%s_meanD" % protein, "meanD"))
        component_betas.append(beta)
        rows.append({
            "allele": allele,
            "protein": protein,
            "module_beta": module_beta,
            "component_beta": beta,
            "one_third_contribution": beta / 3.0,
            "share_of_module_beta": (beta / 3.0) / module_beta if abs(module_beta) > 1e-12 else np.nan,
        })
    share_total = sum(row["share_of_module_beta"] for row in rows if np.isfinite(row["share_of_module_beta"]))
    check = sum(component_betas) / 3.0
    for row in rows:
        row["share_sum"] = share_total
        row["module_beta_check"] = check
        row["module_beta_error"] = abs(check - module_beta)
    return pd.DataFrame(rows)


def haplotype_profile_concordance(vectors: np.ndarray, index_frame: pd.DataFrame,
                                  dose: pd.DataFrame, covar: pd.DataFrame,
                                  grm: np.ndarray, vc: pd.DataFrame) -> pd.DataFrame:
    """Correlate segment-level allele effect profiles within haplotype-tagging sets."""
    groups = [
        ("BRRF2", "meanD", ["DRB1_0803", "DQB1_0601", "DQA1_0103"]),
        ("BKRF4", "meanD", ["DRB1_1501", "DQB1_0602", "DRB1_0406"]),
    ]
    if any(allele not in dose.columns for _, _, alleles in groups for allele in alleles):
        return pd.DataFrame()
    design = build_design(covar)
    w, eigenvalues, _ = build_null_spectral_basis(design, grm)
    rows: List[Dict[str, object]] = []
    for protein, metric, alleles in groups:
        positions = np.where(index_frame["protein"].astype(str).to_numpy() == protein)[0]
        profile: Dict[str, pd.DataFrame] = {}
        for allele in alleles:
            y = outcome(vectors[:, positions], metric)
            segment_rows = []
            for column, position in enumerate(positions):
                mask = np.isfinite(y[:, column])
                if mask.sum() <= design.shape[1] + 2 or np.std(y[mask, column]) < 1e-12:
                    continue
                beta, _, _, p = eval_mlma(y[mask, column], dose[allele].to_numpy(dtype=np.float64)[mask],
                                          *build_null_spectral_basis(design[mask], grm[np.ix_(mask, mask)])[:2],
                                          fixed=None)
                segment_rows.append({"segment_id": int(index_frame["bin"].iloc[position]),
                                     "beta": beta, "p": p})
            profile[allele] = pd.DataFrame(segment_rows).set_index("segment_id")
        for left in range(3):
            for right in range(left + 1, 3):
                joined = profile[alleles[left]].join(profile[alleles[right]], lsuffix="_a", rsuffix="_b", how="inner")
                if joined.empty:
                    continue
                x = joined["beta_a"].to_numpy(dtype=np.float64)
                y = joined["beta_b"].to_numpy(dtype=np.float64)
                pearson_r, pearson_p = st.pearsonr(x, y)
                spearman_rho, spearman_p = st.spearmanr(x, y)
                peak_a = int(joined["beta_a"].abs().idxmax())
                peak_b = int(joined["beta_b"].abs().idxmax())
                rows.append({
                    "protein": protein,
                    "metric": metric,
                    "n_segments": int(len(joined)),
                    "allele_a": alleles[left],
                    "allele_b": alleles[right],
                    "pearson_r": float(pearson_r),
                    "pearson_p": float(pearson_p),
                    "spearman_rho": float(spearman_rho),
                    "spearman_p": float(spearman_p),
                    "peak_segment_a": peak_a,
                    "peak_segment_b": peak_b,
                    "same_peak_segment": peak_a == peak_b,
                })
    return pd.DataFrame(rows)


def out_of_fold_shares(vectors: np.ndarray, index_frame: pd.DataFrame, dose: pd.DataFrame,
                       covar: pd.DataFrame, grm: np.ndarray, families: np.ndarray,
                       vc: pd.DataFrame, blocks: pd.DataFrame, n_folds: int,
                       coupling_threshold: float, seed: int) -> pd.DataFrame:
    """Centered out-of-fold peak versus leave-peak composition shares."""
    design = build_design(covar)
    rows: List[Dict[str, object]] = []
    for _, block in blocks.iterrows():
        protein = str(block["protein"])
        allele = str(block["allele"])
        metric = str(block["metric"])
        if allele not in dose.columns:
            continue
        positions = np.where(index_frame["protein"].astype(str).to_numpy() == protein)[0]
        if positions.size == 0:
            continue
        y_all = outcome(vectors[:, positions], metric)
        dosage = dose[allele].to_numpy(dtype=np.float64)
        valid = (np.sum(~np.isnan(y_all), axis=1) > 0) & np.isfinite(dosage)
        subject = np.where(valid)[0]
        y = y_all[subject]
        allele_sub = dosage[subject]
        design_sub = design[subject]
        grm_sub = grm[np.ix_(subject, subject)]
        family = np.asarray(families)[subject]
        n, g = y.shape
        w_full, eigenvalues, rank_z = build_null_spectral_basis(design_sub, grm_sub)
        stage1 = fixed_hsq(vc, block["vc_trait"], metric)
        beta_protein, _, _, _ = eval_mlma(protein_score(vectors, positions, metric)[subject],
                                          allele_sub, w_full, eigenvalues, stage1)
        if abs(beta_protein) <= 1e-12:
            continue
        direction = np.sign(beta_protein)

        unique_families = np.unique(family)
        rng = np.random.default_rng(seed)
        rng.shuffle(unique_families)
        folds = min(n_folds, len(unique_families))
        if folds < 2:
            continue
        lookup = {name: index % folds for index, name in enumerate(unique_families)}
        subject_fold = np.array([lookup[name] for name in family])
        peak_out = np.full(n, np.nan)
        leave_out = np.full(n, np.nan)
        peak_counts = []
        leave_counts = []
        for fold in range(folds):
            train = subject_fold != fold
            test = ~train
            q_train = la.orth(np.column_stack([design_sub[train], allele_sub[train]]), rcond=1e-10)
            qz_train = la.orth(design_sub[train], rcond=1e-10)
            allele_train = allele_sub[train] - qz_train @ (qz_train.T @ allele_sub[train])
            y_train_raw = y[train]
            means = np.nanmean(y_train_raw, axis=0)
            y_train = np.where(~np.isnan(y_train_raw), y_train_raw, means[None, :])
            projected = y_train - qz_train @ (qz_train.T @ y_train)
            numerator = allele_train.T @ projected
            scale = np.maximum(np.linalg.norm(projected, axis=0), 1e-12)
            proxy = np.where(np.array([np.std(y_train_raw[:, c][~np.isnan(y_train_raw[:, c])]) < 1e-12
                                       for c in range(g)]), -np.inf, direction * (numerator / scale))
            peak = int(np.argmax(proxy))
            residual = y_train - q_train @ (q_train.T @ y_train)
            with np.errstate(invalid="ignore", divide="ignore"):
                correlations = np.nan_to_num(np.corrcoef(residual, rowvar=False), nan=0.0)
            cluster = correlations[peak] >= coupling_threshold
            if np.sum(~cluster) == 0:
                cluster = np.zeros(g, dtype=bool)
                cluster[peak] = True
            peak_counts.append(int(cluster.sum()))
            leave_counts.append(int(g - cluster.sum()))
            peak_out[test] = np.nanmean(y[test][:, cluster], axis=1)
            leave_out[test] = np.nanmean(y[test][:, ~cluster], axis=1)

        valid_peak = ~np.isnan(peak_out)
        valid_leave = ~np.isnan(leave_out)
        if np.sum(valid_peak) <= rank_z + 5 or np.sum(valid_leave) <= rank_z + 5:
            continue
        if np.all(valid_peak):
            w_p, lambda_p = w_full, eigenvalues
        else:
            w_p, lambda_p, _ = build_null_spectral_basis(design_sub[valid_peak], grm_sub[np.ix_(valid_peak, valid_peak)])
        if np.all(valid_leave):
            w_l, lambda_l = w_full, eigenvalues
        else:
            w_l, lambda_l, _ = build_null_spectral_basis(design_sub[valid_leave], grm_sub[np.ix_(valid_leave, valid_leave)])
        beta_peak, _, _, p_peak = eval_mlma(peak_out[valid_peak], allele_sub[valid_peak], w_p, lambda_p, stage1)
        beta_leave, _, _, p_leave = eval_mlma(leave_out[valid_leave], allele_sub[valid_leave], w_l, lambda_l, stage1)
        total = beta_peak + beta_leave
        rows.append({
            "protein": protein,
            "allele": allele,
            "metric": metric,
            "n_subjects": int(n),
            "n_segments": int(g),
            "n_folds": int(folds),
            "fold_peak_min": int(min(peak_counts)),
            "fold_peak_max": int(max(peak_counts)),
            "fold_leave_min": int(min(leave_counts)),
            "fold_leave_max": int(max(leave_counts)),
            "beta_stage1": beta_protein,
            "beta_oof_peak": beta_peak,
            "p_oof_peak": p_peak,
            "beta_oof_leave": beta_leave,
            "p_oof_leave": p_leave,
            "centered_total": total,
            "peak_share": beta_peak / total if abs(total) > 1e-15 else np.nan,
            "leave_share": beta_leave / total if abs(total) > 1e-15 else np.nan,
            "share_sum": (beta_peak + beta_leave) / total if abs(total) > 1e-15 else np.nan,
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=os.environ.get("PHIPSEQ_PROJECT_ROOT", str(Path.cwd())))
    parser.add_argument("--out-dir", default=str(Path.cwd() / "haplotype_oof"))
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--coupling-threshold", type=float, default=0.80)
    parser.add_argument("--seed", type=int, default=20261300)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vectors, grm_ids = load_cohort(args.project_root)
    covar = pd.read_csv(resolve_input(args.project_root, ["*covar_hla*.csv", "*covar*689*.csv"],
                                      "HLA covariate table"))
    dose = pd.read_csv(resolve_input(args.project_root, ["*dose4*.csv", "*dose*.csv"], "HLA dosage table"))
    vc = pd.read_csv(resolve_input(args.project_root, ["*null_variance*.csv", "*vc*.csv"],
                                   "null variance components"))
    family_frame = pd.read_csv(resolve_input(args.project_root, ["*family*.csv", "*kinship*.csv"],
                                             "family cluster table"))
    families = family_frame["family_id"].astype(str).to_numpy()
    prefix = resolve_input(args.project_root, ["*nochr6.grm.bin", "*nochr6.grm.gz"], "GRM prefix")
    if prefix.suffix == ".gz":
        prefix = prefix.with_suffix("").with_suffix("")
    elif prefix.suffix == ".bin":
        prefix = prefix.with_suffix("")
    _, grm = load_gcta_grm(prefix)

    index_path = resolve_input(args.project_root, ["*vector_index*.csv", "*segments_index*.csv"], "segment index")
    index_frame = pd.read_csv(index_path)

    summary_path = resolve_input(args.project_root, ["*HLA_19UniqueBlocks_Summary*.csv",
                                                    "*HLA*Summary*.csv"], "HLA block summary")
    summary = pd.read_csv(summary_path)

    # Module decomposition for alleles present in module-split rows.
    module_alleles = sorted(set(summary.loc[summary["protein"].isin(["EBNA2", "EBNA3A", "EBNA3B"]),
                                           "allele"].astype(str)))
    module_tables = []
    for allele in module_alleles:
        module_tables.append(module_decomposition(vectors, index_frame, dose, covar, grm, vc, allele))
    if module_tables:
        pd.concat(module_tables, ignore_index=True).to_csv(out_dir / "module_decomposition.csv", index=False)

    concordance = haplotype_profile_concordance(vectors, index_frame, dose, covar, grm, vc)
    if not concordance.empty:
        concordance.to_csv(out_dir / "haplotype_profile_concordance.csv", index=False)

    blocks = summary[["protein", "allele", "metric", "vc_trait"]].drop_duplicates()
    shares = out_of_fold_shares(vectors, index_frame, dose, covar, grm, families, vc,
                                blocks, args.n_folds, args.coupling_threshold, args.seed)
    if not shares.empty:
        shares.to_csv(out_dir / "out_of_fold_shares.csv", index=False)
    LOGGER.info("Wrote module, haplotype, and out-of-fold tables")


if __name__ == "__main__":
    main()
