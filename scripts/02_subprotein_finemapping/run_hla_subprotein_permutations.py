#!/usr/bin/env python3
"""HLA allele-segment fine-mapping with family-cluster synchronous permutations.

For each of the 19 advancing HLA blocks (16 reference associations plus three
module components), every non-redundant peptide segment is tested with a
leave-chromosome-6 mixed linear model.  The null-model spectral basis makes the
mixed-model Wald statistic exact and avoids repeated matrix inversion.  Family-wise
error control uses 50,000 synchronous permutations that shuffle whole kinship
clusters, preserving the dependence structure.  Heterogeneity is quantified by a
precision-weighted Q statistic.  A family-blocked five-fold out-of-fold analysis
separates the coupled peak cluster from the remaining signal to remove winner's
curse.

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

LOGGER = logging.getLogger("hla_subprotein_permutations")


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
        expected = n * (n + 1) // 2
        if raw.size != expected:
            raise ValueError("GRM element count mismatch: expected %d, found %d" % (expected, raw.size))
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
    """Orthogonal basis of the covariate null space and its GRM spectrum."""
    u_full, singular, _ = la.svd(z, full_matrices=True)
    tolerance = 1e-10 * float(singular[0]) if singular.size else 1e-12
    rank_z = int(np.sum(singular > tolerance))
    u_null = u_full[:, rank_z:]
    projected = u_null.T @ k @ u_null
    projected = 0.5 * (projected + projected.T)
    eigenvalues, eigenvectors = la.eigh(projected)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    return u_null @ eigenvectors, eigenvalues, rank_z


def fit_reml_from_spectral(y_w: np.ndarray, eigenvalues: np.ndarray) -> Tuple[float, float]:
    """Restricted maximum likelihood variance components in the spectral basis."""
    df = eigenvalues.size
    squared = y_w ** 2
    total = float(np.sum(squared))
    if df <= 0 or total <= 1e-20:
        return 0.0, 1e-12

    def negative_log_likelihood(log_delta: float) -> float:
        delta = np.exp(log_delta)
        denominator = eigenvalues + delta
        sg2 = float(np.sum(squared / denominator)) / df
        if sg2 <= 1e-18:
            return 1e15
        return 0.5 * (df * np.log(sg2) + float(np.sum(np.log(denominator))))

    result = opt.minimize_scalar(negative_log_likelihood, bounds=(-12.0, 12.0), method="bounded")
    best_delta = float(np.exp(result.x))
    ll_reml = -float(result.fun)
    var_ols = total / df
    ll_ols = -0.5 * df * np.log(max(var_ols, 1e-18))
    if ll_ols >= ll_reml or best_delta > 1e5:
        return 0.0, var_ols
    sg2 = float(np.sum(squared / (eigenvalues + best_delta))) / df
    return sg2, sg2 * best_delta


def eval_mlma(y: np.ndarray, allele: np.ndarray, w: np.ndarray,
              eigenvalues: np.ndarray, fixed: Optional[Tuple[float, float]]):
    """Single-trait GCTA-style MLMA statistic in the spectral basis."""
    y_w = w.T @ y
    a_w = w.T @ allele
    if fixed is None:
        sg2, se2 = fit_reml_from_spectral(y_w, eigenvalues)
    else:
        sg2, se2 = fixed
    inverse_d = 1.0 / np.maximum(sg2 * eigenvalues + se2, 1e-12)
    denominator = float(np.sum((a_w ** 2) * inverse_d))
    if denominator <= 1e-15:
        return 0.0, np.nan, 0.0, 1.0, sg2, se2
    beta = float(np.sum(a_w * y_w * inverse_d)) / denominator
    se = 1.0 / np.sqrt(denominator)
    z = beta / se
    return beta, se, z, float(st.chi2.sf(z * z, 1)), sg2, se2


def family_permutations(families: np.ndarray, n: int, n_perm: int,
                        rng: np.random.Generator) -> np.ndarray:
    """Synchronously permute whole kinship clusters and members within clusters."""
    series = pd.Series(np.asarray(families).astype(str))
    groups = {key: np.asarray(values, dtype=np.int32)
              for key, values in series.groupby(series, sort=False).groups.items()}
    buckets: Dict[int, List[np.ndarray]] = {}
    singletons: List[int] = []
    for members in groups.values():
        if members.size == 1:
            singletons.append(int(members[0]))
        else:
            buckets.setdefault(int(members.size), []).append(members)
    singleton_array = np.asarray(singletons, dtype=np.int32)
    permutations = np.tile(np.arange(n, dtype=np.int32), (n_perm, 1))
    for row in range(n_perm):
        if singleton_array.size > 1:
            permutations[row, singleton_array] = rng.permutation(singleton_array)
        for members_list in buckets.values():
            count = len(members_list)
            original = np.vstack(members_list)
            shuffled = original[rng.permutation(count)].copy()
            for index in range(count):
                shuffled[index] = rng.permutation(shuffled[index])
            permutations[row, original.ravel()] = shuffled.ravel()
    return permutations


def build_blocks(project_root: str) -> List[Dict[str, str]]:
    reference = resolve_input(project_root, ["*table3*.csv", "*HLA_19UniqueBlocks_Summary*.csv"],
                              "HLA reference block table", required=False)
    if reference is None:
        raise FileNotFoundError("HLA block reference table not found under --project-root")
    table = pd.read_csv(reference)
    rows: List[Dict[str, str]] = []
    if {"protein", "allele", "metric"}.issubset(table.columns):
        for _, row in table.iterrows():
            rows.append({
                "protein": str(row["protein"]),
                "allele": str(row["allele"]),
                "metric": str(row["metric"]),
                "vc_trait": str(row.get("vc_trait", "%s_%s" % (row["protein"], row["metric"]))),
                "source": "single",
            })
        return rows
    for _, row in table.iterrows():
        trait = str(row.get("trait", ""))
        allele = str(row.get("allele", ""))
        if trait.startswith("module_EBNA2_EBNA3"):
            for component in ("EBNA2", "EBNA3A", "EBNA3B"):
                rows.append({"protein": component, "allele": allele, "metric": "meanD",
                             "vc_trait": trait, "source": "module_split"})
        elif trait.endswith("_meanD") or trait.endswith("_fracD2"):
            protein, metric = trait.rsplit("_", 1)
            rows.append({"protein": protein, "allele": allele, "metric": metric,
                         "vc_trait": trait, "source": "single"})
        else:
            raise ValueError("Unrecognized HLA reference trait: %s" % trait)
    blocks: List[Dict[str, str]] = []
    seen = set()
    singles = [row for row in rows if row["source"] == "single"]
    modules = [row for row in rows if row["source"] == "module_split"]
    for row in singles + modules:
        key = (row["allele"], row["protein"], row["metric"])
        if key in seen:
            continue
        seen.add(key)
        blocks.append(row)
    return blocks


def load_vectors(project_root: str) -> Tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Load the segment matrix, trait table and GRM-aligned identifiers."""
    matrix_path = resolve_input(project_root, ["*segment_matrix*.tsv", "*D_matrix_2341*.tsv",
                                               "*dedup*.tsv"], "segment matrix")
    traits_path = resolve_input(project_root, ["*traits*dedup*.csv", "*traits*.csv"], "trait table")
    grm_prefix = resolve_input(project_root, ["*nochr6.grm.bin", "*nochr6.grm.gz"],
                               "GRM prefix", required=False)
    if grm_prefix is None:
        raise FileNotFoundError("Leave-chromosome-6 GRM not found")
    prefix = grm_prefix
    if prefix.suffix == ".bin":
        prefix = prefix.with_suffix("")
    elif prefix.suffix == ".gz":
        prefix = prefix.with_suffix("").with_suffix("")
    id_frame, _ = load_gcta_grm(prefix)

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
    if sequence_column is None:
        raise ValueError("Could not identify the participant column index in the trait table")
    column_map = {int(str(c).split("_")[1]): position for position, c in enumerate(sample_columns)}
    indices = [column_map[int(value)] for value in traits[sequence_column].astype(int)]
    trait_matrix = values[:, indices].T
    fid_to_row = {fid: row for row, fid in enumerate(traits["FID"].astype(str))}
    rows = [fid_to_row[fid] for fid in id_frame["FID"].astype(str)]
    return trait_matrix[rows, :], id_frame, traits


def build_design(covar: pd.DataFrame) -> np.ndarray:
    components = ["PC%d" % i for i in range(1, 11) if "PC%d" % i in covar.columns]
    box = pd.get_dummies(covar["box_id"].astype(str), prefix="box", drop_first=True, dtype=float)
    return pd.concat([
        pd.Series(1.0, index=covar.index, name="const"),
        covar[["sex", "age", "bmi"] + components].astype(float),
        box,
    ], axis=1).to_numpy(dtype=np.float64)


def fixed_hsq(vc: pd.DataFrame, vc_trait: str, metric: str) -> Tuple[float, float]:
    row = vc.loc[vc["trait"].astype(str) == vc_trait]
    if len(row) != 1:
        raise ValueError("Null variance component trait not unique: %s" % vc_trait)
    vg = max(float(row["VG"].iloc[0]), 0.0)
    ve = max(float(row["VE"].iloc[0]), 1e-8)
    if metric == "fracD2":
        return vg * 1e4, ve * 1e4
    return vg, ve


def outcome_from_metric(raw: np.ndarray, metric: str) -> np.ndarray:
    if metric == "meanD":
        return raw.astype(np.float64)
    observed = ~np.isnan(raw)
    return np.where(observed, 100.0 * (raw >= 2.0).astype(np.float64), np.nan)


def fit_hla_segment(vectors: np.ndarray, allele_dosage: np.ndarray, covar: pd.DataFrame,
                    grm: np.ndarray, families: np.ndarray, metric: str,
                    stage1_vc: Tuple[float, float], n_perm: int, n_folds: int,
                    coupling_threshold: float, seed: int) -> Tuple[pd.DataFrame, Dict[str, float]]:
    raw = np.asarray(vectors, dtype=np.float64)
    observed_all = ~np.isnan(raw)
    counts = np.sum(observed_all, axis=1)
    valid = (counts > 0) & np.isfinite(allele_dosage)
    indices = np.where(valid)[0]
    data = raw[indices]
    observed = observed_all[indices]
    k = counts[indices].astype(np.float64)
    allele = np.asarray(allele_dosage, dtype=np.float64)[indices]
    grm_sub = grm[np.ix_(indices, indices)]
    cov_sub = covar.iloc[indices].reset_index(drop=True)
    family = np.asarray(families)[indices]

    n, g = data.shape
    outcome = outcome_from_metric(data, metric)
    protein_score = np.nansum(outcome, axis=1) / k
    additive = np.where(observed, outcome / k[:, None], 0.0)
    design = build_design(cov_sub)
    w_full, eigenvalues, rank_z = build_null_spectral_basis(design, grm_sub)

    beta_protein, se_protein, z_protein, p_protein, _, _ = eval_mlma(
        protein_score, allele, w_full, eigenvalues, stage1_vc)
    inverse_d = 1.0 / np.maximum(stage1_vc[0] * eigenvalues + stage1_vc[1], 1e-12)
    allele_w = w_full.T @ allele
    denominator = float(np.sum((allele_w ** 2) * inverse_d))
    tilde_betas = ((allele_w * inverse_d) @ (w_full.T @ additive)) / max(denominator, 1e-15)
    weights = tilde_betas / beta_protein if abs(beta_protein) > 1e-12 else np.full(g, np.nan)

    is_constant = np.zeros(g, dtype=bool)
    for column in range(g):
        values = outcome[observed[:, column], column]
        if values.size <= rank_z + 2 or float(np.std(values)) < 1e-12:
            is_constant[column] = True
    active = np.where(~is_constant)[0]

    betas = np.zeros(g, dtype=np.float64)
    ses = np.zeros(g, dtype=np.float64)
    zstats = np.zeros(g, dtype=np.float64)
    pvalues = np.ones(g, dtype=np.float64)
    var_adj = np.ones(g, dtype=np.float64)

    patterns: Dict[bytes, List[int]] = {}
    for position, column in enumerate(active):
        patterns.setdefault(observed[:, column].tobytes(), []).append(position)

    precomputed = []
    for columns in patterns.values():
        columns = active[columns]
        mask = observed[:, columns[0]]
        rows = np.where(mask)[0]
        if rows.size == n:
            w_m, eigenvalues_m = w_full, eigenvalues
        else:
            w_m, eigenvalues_m, _ = build_null_spectral_basis(design[rows], grm_sub[np.ix_(rows, rows)])
        a_m = allele[rows]
        a_w = w_m.T @ a_m
        y_w = w_m.T @ outcome[rows][:, columns]
        inv_d = np.zeros((eigenvalues_m.size, len(columns)), dtype=np.float64)
        for j, column in enumerate(columns):
            sg2, se2 = fit_reml_from_spectral(y_w[:, j], eigenvalues_m)
            inv_d[:, j] = 1.0 / np.maximum(sg2 * eigenvalues_m + se2, 1e-12)
            den = float(np.sum((a_w ** 2) * inv_d[:, j]))
            beta = float(np.sum(a_w * y_w[:, j] * inv_d[:, j])) / max(den, 1e-15)
            se = 1.0 / np.sqrt(max(den, 1e-15))
            z = beta / se
            betas[column] = beta
            ses[column] = se
            zstats[column] = z
            pvalues[column] = float(st.chi2.sf(z * z, 1))
            ypy = float(np.sum((y_w[:, j] ** 2) * inv_d[:, j]))
            s2 = max((ypy - z * z) / max(eigenvalues_m.size - 1, 1), 1e-6)
            var_adj[column] = s2 / max(den, 1e-15)
        homogeneous = y_w - np.outer(a_w, np.full(len(columns), beta_protein))
        yhy = np.sum((homogeneous ** 2) * inv_d, axis=0)
        precomputed.append((columns, rows, w_m, eigenvalues_m.size, inv_d,
                            y_w * inv_d, homogeneous * inv_d, yhy))

    q_het = 0.0
    p_het = 1.0
    p_fwer = np.ones(g, dtype=np.float64)
    if active.size:
        if active.size >= 2:
            precision = 1.0 / np.maximum(var_adj[active], 1e-18)
            weighted = float(np.sum(betas[active] * precision) / np.sum(precision))
            q_het = float(np.sum(precision * (betas[active] - weighted) ** 2))

        permutations = family_permutations(family, n, n_perm, np.random.default_rng(seed))
        max_z_null = np.zeros(n_perm, dtype=np.float64)
        q_het_null = np.zeros(n_perm, dtype=np.float64)
        chunk = 2500
        for start in range(0, n_perm, chunk):
            end = min(start + chunk, n_perm)
            length = end - start
            permuted_allele = allele[permutations[start:end]]
            chunk_max = np.zeros(length, dtype=np.float64)
            chunk_beta = np.zeros((length, active.size), dtype=np.float64)
            chunk_var = np.ones((length, active.size), dtype=np.float64)
            for position, rows, w_m, df_m, inv_d, y_inv, yh_inv, yhy in precomputed:
                a_p = permuted_allele[:, rows] @ w_m
                den_p = np.maximum((a_p ** 2) @ inv_d, 1e-15)
                num_p = a_p @ y_inv
                z_p = np.abs(num_p) / np.sqrt(den_p)
                chunk_max = np.maximum(chunk_max, np.max(z_p, axis=1))
                if active.size >= 2:
                    num_h = a_p @ yh_inv
                    beta_h = num_h / den_p
                    z_h_sq = (num_h ** 2) / den_p
                    s2_h = np.maximum((yhy[None, :] - z_h_sq) / max(df_m - 1, 1), 1e-6)
                    chunk_beta[:, position] = beta_h
                    chunk_var[:, position] = s2_h / den_p
            max_z_null[start:end] = chunk_max
            if active.size >= 2:
                prec = 1.0 / chunk_var
                weighted_h = np.sum(chunk_beta * prec, axis=1, keepdims=True) / np.sum(prec, axis=1, keepdims=True)
                q_het_null[start:end] = np.sum(prec * (chunk_beta - weighted_h) ** 2, axis=1)

        p_fwer[active] = (np.sum(max_z_null[:, None] >= np.abs(zstats[active])[None, :], axis=0) + 1.0) / (n_perm + 1.0)
        if active.size >= 2:
            p_het = float((np.sum(q_het_null >= q_het) + 1.0) / (n_perm + 1.0))

    in_peak_cluster = np.zeros(g, dtype=bool)
    peak_id = "NA"
    beta_leave_peak = np.nan
    p_leave_peak = np.nan
    share_full = np.nan
    beta_oof_peak = np.nan
    beta_oof_leave = np.nan
    p_oof_leave = np.nan
    share_oof = np.nan

    if active.size >= 2 and abs(beta_protein) > 1e-12:
        direction = np.sign(beta_protein)
        scored = np.where(is_constant, -np.inf, direction * zstats)
        peak = int(np.argmax(scored))
        peak_id = int(peak)
        design_allele = np.column_stack([design, allele])
        q_za = la.orth(design_allele, rcond=1e-10)
        filled = np.where(observed, outcome, np.nanmean(outcome, axis=0)[None, :])
        residual = filled - q_za @ (q_za.T @ filled)
        with np.errstate(invalid="ignore", divide="ignore"):
            correlations = np.nan_to_num(np.corrcoef(residual, rowvar=False), nan=0.0)
        in_peak_cluster = (correlations[peak] >= coupling_threshold) & (~is_constant)
        if np.sum((~in_peak_cluster) & (~is_constant)) == 0:
            in_peak_cluster[:] = False
            in_peak_cluster[peak] = True

        remaining = ~in_peak_cluster
        if np.any(remaining):
            y_remaining = np.nanmean(outcome[:, remaining], axis=1)
            mask = ~np.isnan(y_remaining)
            if np.all(mask):
                w_r, eigenvalues_r = w_full, eigenvalues
            else:
                w_r, eigenvalues_r, _ = build_null_spectral_basis(design[mask], grm_sub[np.ix_(mask, mask)])
            beta_leave_peak, _, _, p_leave_peak, _, _ = eval_mlma(
                y_remaining[mask], allele[mask], w_r, eigenvalues_r, stage1_vc)
            share_full = 1.0 - beta_leave_peak / beta_protein

        unique_families = np.unique(family)
        rng_cv = np.random.default_rng(seed + 77)
        rng_cv.shuffle(unique_families)
        folds = min(n_folds, len(unique_families))
        if folds >= 2:
            lookup = {name: index % folds for index, name in enumerate(unique_families)}
            subject_fold = np.array([lookup[name] for name in family])
            peak_out = np.full(n, np.nan)
            leave_out = np.full(n, np.nan)
            for fold in range(folds):
                train = subject_fold != fold
                test = ~train
                q_train = la.orth(np.column_stack([design[train], allele[train]]), rcond=1e-10)
                qz_train = la.orth(design[train], rcond=1e-10)
                a_train = allele[train] - qz_train @ (qz_train.T @ allele[train])
                y_train = outcome[train]
                filled_train = np.where(~np.isnan(y_train), y_train, np.nanmean(y_train, axis=0)[None, :])
                projected = filled_train - qz_train @ (qz_train.T @ filled_train)
                numerator = a_train.T @ projected
                scale = np.maximum(np.linalg.norm(projected, axis=0), 1e-12)
                proxy = np.where(is_constant, -np.inf, direction * (numerator / scale))
                peak_train = int(np.argmax(proxy))
                residual_train = filled_train - q_train @ (q_train.T @ filled_train)
                with np.errstate(invalid="ignore", divide="ignore"):
                    correlation_train = np.nan_to_num(np.corrcoef(residual_train, rowvar=False), nan=0.0)
                cluster = (correlation_train[peak_train] >= coupling_threshold) & (~is_constant)
                if np.sum((~cluster) & (~is_constant)) == 0:
                    cluster[:] = False
                    cluster[peak_train] = True
                peak_out[test] = np.nanmean(outcome[test][:, cluster], axis=1)
                leave_out[test] = np.nanmean(outcome[test][:, ~cluster], axis=1)

            valid_peak = ~np.isnan(peak_out)
            valid_leave = ~np.isnan(leave_out)
            if np.sum(valid_peak) > rank_z + 5 and np.sum(valid_leave) > rank_z + 5:
                if np.all(valid_peak):
                    w_p, lambda_p = w_full, eigenvalues
                else:
                    w_p, lambda_p, _ = build_null_spectral_basis(design[valid_peak], grm_sub[np.ix_(valid_peak, valid_peak)])
                if np.all(valid_leave):
                    w_l, lambda_l = w_full, eigenvalues
                else:
                    w_l, lambda_l, _ = build_null_spectral_basis(design[valid_leave], grm_sub[np.ix_(valid_leave, valid_leave)])
                beta_oof_peak, _, _, _, _, _ = eval_mlma(
                    peak_out[valid_peak], allele[valid_peak], w_p, lambda_p, stage1_vc)
                beta_oof_leave, _, _, p_oof_leave, _, _ = eval_mlma(
                    leave_out[valid_leave], allele[valid_leave], w_l, lambda_l, stage1_vc)
                share_oof = 1.0 - beta_oof_leave / beta_protein

    table = pd.DataFrame({
        "segment_index": np.arange(g),
        "n_observations": np.sum(observed, axis=0),
        "n_missing": n - np.sum(observed, axis=0),
        "is_constant": is_constant,
        "in_coupled_peak_cluster": in_peak_cluster,
        "beta_mlma": betas,
        "se_mlma": ses,
        "ci95_low": betas - 1.959964 * ses,
        "ci95_high": betas + 1.959964 * ses,
        "z_mlma": zstats,
        "p_raw_mlma": pvalues,
        "p_fwer_family_permutation": p_fwer,
        "effective_beta": tilde_betas,
        "additive_weight": weights,
        "variance_adjusted": var_adj,
    })
    summary = {
        "n_subjects": n,
        "n_segments": g,
        "n_active_segments": int(active.size),
        "beta_stage1_mlma": beta_protein,
        "se_stage1_mlma": se_protein,
        "p_stage1_mlma": p_protein,
        "additivity_error": float(abs(np.sum(tilde_betas) - beta_protein)),
        "gini_concentration": gini(tilde_betas),
        "Q_het": q_het,
        "p_het": p_het,
        "peak_segment_index": peak_id,
        "n_peak_cluster_segments": int(np.sum(in_peak_cluster)),
        "beta_full_leave_peak": beta_leave_peak,
        "p_full_leave_peak": p_leave_peak,
        "full_share": share_full,
        "beta_oof_peak": beta_oof_peak,
        "beta_oof_leave": beta_oof_leave,
        "p_oof_leave": p_oof_leave,
        "oof_share": share_oof,
    }
    return table, summary


def gini(values: np.ndarray) -> float:
    x = np.sort(np.abs(np.asarray(values, dtype=np.float64)))
    x = x[np.isfinite(x)]
    n = x.size
    total = float(np.sum(x))
    if n <= 1 or total <= 1e-15:
        return 0.0
    index = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(index * x) / (n * total)) - (n + 1.0) / n)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=os.environ.get("PHIPSEQ_PROJECT_ROOT", str(Path.cwd())))
    parser.add_argument("--out-dir", default=str(Path.cwd() / "hla_subprotein_permutations"))
    parser.add_argument("--n-family-perm", type=int, default=50000)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--coupling-threshold", type=float, default=0.80)
    parser.add_argument("--seed", type=int, default=20261300)
    parser.add_argument("--metrics", default="meanD,fracD2")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vectors, grm_ids, traits = load_vectors(args.project_root)
    covar_path = resolve_input(args.project_root, ["*covar_hla*.csv", "*covar*689*.csv"], "HLA covariate table")
    dose_path = resolve_input(args.project_root, ["*dose4*.csv", "*dose*.csv"], "HLA dosage table")
    family_path = resolve_input(args.project_root, ["*family*.csv", "*kinship*.csv"], "family cluster table")
    vc_path = resolve_input(args.project_root, ["*null_variance*.csv", "*vc*.csv"], "null variance components")

    covar = pd.read_csv(covar_path)
    dose = pd.read_csv(dose_path)
    family_frame = pd.read_csv(family_path)
    vc = pd.read_csv(vc_path)
    families = family_frame["family_id"].astype(str).to_numpy()

    blocks = build_blocks(args.project_root)
    LOGGER.info("Loaded %d HLA blocks", len(blocks))
    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    index_path = resolve_input(args.project_root, ["*vector_index*.csv", "*segments_index*.csv"], "segment index")
    index_frame = pd.read_csv(index_path)
    grm = load_grm_for_block(args.project_root)

    all_tables: List[pd.DataFrame] = []
    summaries: List[Dict[str, object]] = []
    for block_index, block in enumerate(blocks):
        protein = block["protein"]
        positions = np.where(index_frame["protein"].astype(str).to_numpy() == protein)[0]
        if positions.size == 0:
            LOGGER.warning("Protein %s has no segments", protein)
            continue
        if block["allele"] not in dose.columns:
            LOGGER.warning("Allele %s is missing from the dosage table", block["allele"])
            continue
        allele_dosage = dose[block["allele"]].to_numpy(dtype=np.float64)
        for metric in metrics:
            stage1 = fixed_hsq(vc, block["vc_trait"], metric)
            table, summary = fit_hla_segment(
                vectors[:, positions], allele_dosage, covar, grm,
                families, metric, stage1, args.n_family_perm, args.n_folds,
                args.coupling_threshold, args.seed + block_index)
            table.insert(0, "block_index", block_index)
            table.insert(1, "protein", protein)
            table.insert(2, "allele", block["allele"])
            table.insert(3, "metric", metric)
            table.insert(4, "segment_id", index_frame["bin"].astype(int).to_numpy()[positions])
            table.insert(5, "aa_start", index_frame["aa_start"].astype(int).to_numpy()[positions])
            table.insert(6, "aa_end", index_frame["aa_end"].astype(int).to_numpy()[positions])
            all_tables.append(table)
            summary.update({"block_index": block_index, "protein": protein,
                            "allele": block["allele"], "metric": metric})
            summaries.append(summary)

    if not all_tables:
        raise RuntimeError("No HLA segment results produced")
    pd.concat(all_tables, ignore_index=True).to_csv(out_dir / "hla_segment_statistics.csv", index=False)
    pd.DataFrame(summaries).to_csv(out_dir / "hla_block_summaries.csv", index=False)
    LOGGER.info("Wrote HLA segment statistics for %d block/metric combinations", len(summaries))


def load_grm_for_block(project_root: str) -> np.ndarray:
    prefix = resolve_input(project_root, ["*nochr6.grm.bin", "*nochr6.grm.gz"], "GRM prefix")
    if prefix.suffix == ".bin":
        prefix = prefix.with_suffix("")
    elif prefix.suffix == ".gz":
        prefix = prefix.with_suffix("").with_suffix("")
    _, matrix = load_gcta_grm(prefix)
    return matrix


if __name__ == "__main__":
    main()
