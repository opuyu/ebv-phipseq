#!/usr/bin/env python3
"""Peptide-binding groove omnibus testing and orthogonal nested-subspace attribution.

Three analyses are implemented over the 313 mature HLA amino-acid positions:

1. Position-level omnibus mixed-model tests across the advancing HLA blocks,
   with an effective-rank chi-square statistic and a 313-test Bonferroni threshold.
2. Forward stepwise conditional fine-mapping restricted to the 223 classical
   peptide-binding groove positions.
3. Orthogonal nested-subspace singular-value decomposition comparing a four-digit
   HLA allele subspace with a groove amino-acid subspace, including allele-conditional-
   on-groove and groove-conditional-on-allele statistics.  A posterior-probability
   stratified sensitivity ladder for DRB1:57 is included.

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

LOGGER = logging.getLogger("hla_groove_omnibus_svd")

LOCI = ["A", "B", "C", "DPA1", "DPB1", "DQA1", "DQB1", "DRB1"]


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
    projected = 0.5 * (u_null.T @ k @ u_null + (u_null.T @ k @ u_null).T)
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


def load_positions(project_root: str) -> Tuple[np.ndarray, List[str], List[Dict[str, object]]]:
    npz_path = resolve_input(project_root, ["*AA_dosage*.npz", "*aa_dosage*.npz"], "AA dosage matrix")
    columns_path = resolve_input(project_root, ["*AA_dosage_columns*.csv", "*aa_columns*.csv"], "AA column table")
    manifest_path = resolve_input(project_root, ["*AA_positions_manifest*.csv", "*manifest*AA*.csv"],
                                  "AA position manifest")
    archive = np.load(npz_path, allow_pickle=True)
    dosage = archive["dosage"].astype(np.float64)
    names = [str(value) for value in archive["column_names"].tolist()]
    columns = pd.read_csv(columns_path)
    manifest = pd.read_csv(manifest_path)
    if len(columns) != len(names):
        raise ValueError("AA column table and dosage matrix disagree")
    name_to_index = {name: index for index, name in enumerate(names)}
    manifest_index = manifest.set_index(["locus", "aa_pos"])
    positions: List[Dict[str, object]] = []
    for (locus, position), group in columns.groupby(["locus", "aa_pos"], sort=True):
        rare = group[group["is_rare_or_unmapped"].astype(bool)]
        major = group[~group["is_rare_or_unmapped"].astype(bool)]
        column_indices = [name_to_index[str(name)] for name in major["column_name"].tolist()]
        column_names = [str(name) for name in major["column_name"].tolist()]
        rare_index = name_to_index[str(rare["column_name"].iloc[0])] if len(rare) else None
        row = manifest_index.loc[(locus, int(position))]
        in_groove = bool(row["in_classical_peptide_binding_domain"])
        is_pocket = bool(row["is_classic_pocket_key_site"])
        annotation = str(row["groove_annotation"])
        if is_pocket:
            label = "classical_pocket_key"
        elif in_groove:
            label = "classical_domain_nonpocket"
        else:
            label = "outside_classical_domain"
        positions.append({
            "locus": str(locus), "aa_pos": int(position),
            "column_indices": column_indices, "column_names": column_names,
            "rare_index": rare_index,
            "aa_class": str(row["aa_class"]),
            "groove_annotation": annotation,
            "in_groove": in_groove,
            "is_pocket": is_pocket,
            "pocket_label": label,
        })
    return dosage, names, positions


def block_traits(vectors: np.ndarray, index_frame: pd.DataFrame, summary: pd.DataFrame,
                 vc: pd.DataFrame) -> List[Dict[str, object]]:
    traits: List[Dict[str, object]] = []
    for _, row in summary.iterrows():
        protein = str(row["protein"])
        metric = str(row["metric"])
        positions = np.where(index_frame["protein"].astype(str).to_numpy() == protein)[0]
        if positions.size == 0:
            continue
        whole = protein_score(vectors, positions, metric)
        traits.append({
            "name": "%s_%s_whole" % (protein, metric),
            "protein": protein, "metric": metric,
            "kind": "whole", "segment_id": None, "y": whole,
            "hsq": fixed_hsq(vc, "%s_%s" % (protein, metric), metric),
        })
        peak_bin = int(row["peak_vector_id"]) if "peak_vector_id" in row and pd.notna(row["peak_vector_id"]) else None
        if peak_bin is not None:
            matches = np.where(index_frame["bin"].astype(int).to_numpy() == peak_bin)[0]
            if matches.size:
                peak_y = outcome(vectors[:, [int(matches[0])]], metric).ravel()
                traits.append({
                    "name": "%s_%s_peak_%d" % (protein, metric, peak_bin),
                    "protein": protein, "metric": metric,
                    "kind": "peak", "segment_id": peak_bin, "y": peak_y,
                    "hsq": None,
                })
    return traits


def omnibus_scan(positions: List[Dict[str, object]], traits: List[Dict[str, object]],
                 covar: pd.DataFrame, grm: np.ndarray, dosage: np.ndarray) -> pd.DataFrame:
    design = build_design(covar)
    threshold = 0.05 / len(positions) if positions else 0.05
    rows: List[Dict[str, object]] = []
    for trait in traits:
        y = np.asarray(trait["y"], dtype=np.float64)
        valid = np.isfinite(y)
        if int(valid.sum()) == 0:
            continue
        design_valid = design[valid]
        grm_valid = grm[np.ix_(valid, valid)]
        dosage_valid = dosage[valid]
        w, eigenvalues, rank_z = build_null_spectral_basis(design_valid, grm_valid)
        if trait["hsq"] is not None:
            sg2, se2 = trait["hsq"]
        else:
            sg2, se2 = fit_reml(w.T @ y[valid], eigenvalues)
        inv_d = 1.0 / np.maximum(sg2 * eigenvalues + se2, 1e-12)
        yw = w.T @ y[valid]
        xw_all = w.T @ dosage_valid
        for position in positions:
            columns = position["column_indices"]
            if not columns:
                continue
            xw = xw_all[:, columns]
            gram = (xw.T * inv_d) @ xw
            rhs = (xw.T * inv_d) @ yw
            values, vectors = np.linalg.eigh(gram)
            largest = float(values.max()) if values.size else 0.0
            keep = values > 1e-7 * largest
            df = int(keep.sum())
            if df == 0:
                chi2 = 0.0
                p_value = 1.0
                top = ""
            else:
                gram_inv = (vectors[:, keep] / values[keep]) @ vectors[:, keep].T
                chi2 = float(max(rhs @ gram_inv @ rhs, 0.0))
                p_value = float(st.chi2.sf(chi2, df))
                beta = gram_inv @ rhs
                standard = np.sqrt(np.maximum(np.diag(gram_inv), 1e-30))
                z = beta / standard
                top = position["column_names"][int(np.nanargmax(np.abs(z)))] if np.any(np.isfinite(z)) else ""
            rows.append({
                "trait": trait["name"], "kind": trait["kind"],
                "protein": trait["protein"], "metric": trait["metric"],
                "locus": position["locus"], "aa_pos": position["aa_pos"],
                "aa_class": position["aa_class"], "groove_annotation": position["groove_annotation"],
                "pocket_label": position["pocket_label"], "in_groove": position["in_groove"],
                "n_columns": len(columns), "df": df, "chi2": chi2, "p": p_value,
                "top_residue": top, "n_subjects": int(valid.sum()),
                "significant": p_value <= threshold,
            })
    return pd.DataFrame(rows)


def stepwise_groove(positions: List[Dict[str, object]], traits: List[Dict[str, object]],
                    covar: pd.DataFrame, grm: np.ndarray, dosage: np.ndarray,
                    max_steps: int = 4) -> pd.DataFrame:
    design = build_design(covar)
    threshold = 0.05 / len(positions) if positions else 0.05
    rows: List[Dict[str, object]] = []
    for trait in traits:
        y = np.asarray(trait["y"], dtype=np.float64)
        valid = np.isfinite(y)
        if int(valid.sum()) == 0:
            continue
        design_v = design[valid]
        grm_v = grm[np.ix_(valid, valid)]
        dosage_v = dosage[valid]
        yv = y[valid]
        eigenvalues, vectors = np.linalg.eigh(grm_v)
        eigenvalues = np.maximum(eigenvalues, 0.0)
        if trait["hsq"] is not None:
            sg2, se2 = trait["hsq"]
        else:
            w, lambda_null, _ = build_null_spectral_basis(design_v, grm_v)
            sg2, se2 = fit_reml(w.T @ yv, lambda_null)
        inverse_v = (vectors * (1.0 / np.maximum(sg2 * eigenvalues + se2, 1e-12))) @ vectors.T

        current_design = design_v.copy()
        selected = set()
        included_columns = set()
        for step in range(1, max_steps + 1):
            candidates = [p for p in positions if (p["locus"], p["aa_pos"]) not in selected]
            if not candidates:
                break
            results = []
            for position in candidates:
                z_matrix = current_design
                if position["rare_index"] is not None and position["rare_index"] not in included_columns:
                    z_matrix = np.column_stack([current_design, dosage_v[:, position["rare_index"]]])
                k = len(position["column_indices"])
                if k == 0:
                    continue
                z_inv = z_matrix.T @ inverse_v
                gram_z = z_inv @ z_matrix
                gram_inv = np.linalg.pinv(gram_z, rcond=1e-10)
                coefficients = gram_inv @ (z_inv @ yv)
                residual = yv - z_matrix @ coefficients
                x_matrix = dosage_v[:, position["column_indices"]]
                x_residual = x_matrix - z_matrix @ (gram_inv @ (z_inv @ x_matrix))
                gram = x_residual.T @ (inverse_v @ x_residual)
                gram = 0.5 * (gram + gram.T)
                rhs = x_residual.T @ (inverse_v @ residual)
                values, eigenvectors = np.linalg.eigh(gram)
                largest = float(values.max()) if values.size else 0.0
                keep = values > 1e-7 * largest
                df = int(keep.sum())
                if df == 0:
                    p_value = 1.0
                    chi2 = 0.0
                    top = ""
                else:
                    gram_inv2 = (eigenvectors[:, keep] / values[keep]) @ eigenvectors[:, keep].T
                    chi2 = float(max(rhs @ gram_inv2 @ rhs, 0.0))
                    p_value = float(st.chi2.sf(chi2, df))
                    beta = gram_inv2 @ rhs
                    standard = np.sqrt(np.maximum(np.diag(gram_inv2), 1e-30))
                    z = beta / standard
                    top = position["column_names"][int(np.nanargmax(np.abs(z)))]
                results.append((p_value, -chi2, position, chi2, df, top))
            best = min(results, key=lambda item: (item[0], item[1]))
            p_value, _, position, chi2, df, top = best
            passed = p_value <= threshold
            rows.append({
                "trait": trait["name"], "step": step,
                "selected_locus": position["locus"], "selected_aa_pos": position["aa_pos"],
                "chi2": chi2, "df": df, "p": p_value, "threshold": threshold,
                "pass_threshold": passed, "pocket_label": position["pocket_label"],
                "groove_annotation": position["groove_annotation"],
                "top_residue": top, "n_subjects": int(valid.sum()),
            })
            if not passed:
                break
            new_columns = [c for c in position["column_indices"] if c not in included_columns]
            if position["rare_index"] is not None and position["rare_index"] not in included_columns:
                new_columns.append(position["rare_index"])
            if new_columns:
                current_design = np.column_stack([current_design, dosage_v[:, new_columns]])
                included_columns.update(new_columns)
            selected.add((position["locus"], position["aa_pos"]))
    return pd.DataFrame(rows)


def ssr_subspace(matrix: np.ndarray, y: np.ndarray) -> Tuple[float, int]:
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    if matrix.shape[1] == 0:
        return 0.0, 0
    u, singular, _ = la.svd(matrix, full_matrices=False)
    if singular.size == 0 or singular[0] <= 1e-12:
        return 0.0, 0
    keep = singular > 1e-7 * singular[0]
    rank = int(np.sum(keep))
    if rank == 0:
        return 0.0, 0
    projected = u[:, keep].T @ y
    return float(projected @ projected), rank


def nested_subspace(allele_matrix: np.ndarray, aa_matrix: np.ndarray, y: np.ndarray) -> Dict[str, object]:
    ssr_a, df_a = ssr_subspace(allele_matrix, y)
    ssr_aa, df_aa = ssr_subspace(aa_matrix, y)
    ssr_j, df_j = ssr_subspace(np.column_stack([allele_matrix, aa_matrix]), y)
    chi_a_given_aa = max(0.0, ssr_j - ssr_aa)
    df_a_given_aa = max(0, df_j - df_aa)
    p_a_given_aa = float(st.chi2.sf(chi_a_given_aa, df_a_given_aa)) if df_a_given_aa > 0 else 1.0
    chi_aa_given_a = max(0.0, ssr_j - ssr_a)
    df_aa_given_a = max(0, df_j - df_a)
    p_aa_given_a = float(st.chi2.sf(chi_aa_given_a, df_aa_given_a)) if df_aa_given_a > 0 else 1.0
    return {
        "df_allele": df_a, "ssr_allele": ssr_a,
        "df_aa": df_aa, "ssr_aa": ssr_aa,
        "df_joint": df_j, "ssr_joint": ssr_j,
        "chi2_allele_given_aa": chi_a_given_aa,
        "df_allele_given_aa": df_a_given_aa,
        "p_allele_given_aa": p_a_given_aa,
        "chi2_aa_given_allele": chi_aa_given_a,
        "df_aa_given_allele": df_aa_given_a,
        "p_aa_given_allele": p_aa_given_a,
        "allele_attenuation_pct": 100.0 * (1.0 - chi_a_given_aa / ssr_a) if ssr_a > 0 else np.nan,
        "aa_attenuation_pct": 100.0 * (1.0 - chi_aa_given_a / ssr_aa) if ssr_aa > 0 else np.nan,
        "closure_error": abs((ssr_aa + chi_a_given_aa) - (ssr_a + chi_aa_given_a)),
    }


def nested_attribution(vectors: np.ndarray, index_frame: pd.DataFrame, summary: pd.DataFrame,
                       covar: pd.DataFrame, grm: np.ndarray, dosage: np.ndarray,
                       positions: List[Dict[str, object]], dose: pd.DataFrame,
                       vc: pd.DataFrame) -> pd.DataFrame:
    design = build_design(covar)
    rows: List[Dict[str, object]] = []
    for _, block in summary.iterrows():
        protein = str(block["protein"])
        allele = str(block["allele"])
        metric = str(block["metric"])
        if allele not in dose.columns:
            continue
        positions_idx = np.where(index_frame["protein"].astype(str).to_numpy() == protein)[0]
        if positions_idx.size == 0:
            continue
        peak_bin = int(block["peak_vector_id"]) if pd.notna(block["peak_vector_id"]) else None
        if peak_bin is None:
            continue
        matches = np.where(index_frame["bin"].astype(int).to_numpy() == peak_bin)[0]
        if not matches.size:
            continue
        y = outcome(vectors[:, [int(matches[0])]], metric).ravel()
        valid = np.isfinite(y)
        design_v = design[valid]
        grm_v = grm[np.ix_(valid, valid)]
        w, eigenvalues, _ = build_null_spectral_basis(design_v, grm_v)
        sg2, se2 = fit_reml(w.T @ y[valid], eigenvalues)
        inverse = 1.0 / np.maximum(sg2 * eigenvalues + se2, 1e-12)
        yw = w.T @ y[valid]
        allele_w = w.T @ dose[allele].to_numpy(dtype=np.float64)[valid]
        allele_matrix = allele_w[:, None]
        locus = allele.split("_")[0]
        peak_row = index_frame.loc[matches[0]]
        start, end = int(peak_row["aa_start"]), int(peak_row["aa_end"])
        aa_columns = []
        for position in positions:
            if position["locus"] == locus and start <= position["aa_pos"] <= end:
                aa_columns.extend(position["column_indices"])
        if not aa_columns:
            continue
        aa_matrix = w.T @ dosage[valid][:, aa_columns]
        result = nested_subspace(allele_matrix, aa_matrix, yw)
        result.update({
            "protein": protein, "allele": allele, "metric": metric,
            "peak_segment": peak_bin, "peak_start": start, "peak_end": end,
            "n_aa_columns": len(aa_columns), "n_subjects": int(valid.sum()),
        })
        rows.append(result)
    return pd.DataFrame(rows)


def pp_stratified_drb1_57(project_root: str, vectors: np.ndarray, index_frame: pd.DataFrame,
                          summary: pd.DataFrame, covar: pd.DataFrame, grm: np.ndarray,
                          dosage: np.ndarray, positions: List[Dict[str, object]],
                          dose: pd.DataFrame, vc: pd.DataFrame,
                          alleles_path: Path) -> pd.DataFrame:
    """Five-tier posterior-probability stratified DRB1:57 attribution on BRRF2."""
    brrf2 = summary[(summary["protein"].astype(str) == "BRRF2")]
    if brrf2.empty:
        return pd.DataFrame()
    target_trait = brrf2.iloc[0]
    metric = str(target_trait["metric"])
    peak_bin = int(target_trait["peak_vector_id"])
    matches = np.where(index_frame["bin"].astype(int).to_numpy() == peak_bin)[0]
    if not matches.size:
        return pd.DataFrame()

    posterior: Dict[str, float] = {}
    for line in alleles_path.read_text(errors="ignore").splitlines():
        fields = line.split()
        if len(fields) >= 8 and fields[2].upper() == "DRB1":
            posterior[fields[1]] = float(fields[7])
    ids = pd.read_csv(resolve_input(project_root, ["*nochr6.grm.id", "*.grm.id"]),
                      sep=r"\s+", header=None, names=["FID", "IID"], dtype=str)
    probability = np.array([posterior.get(str(fid), np.nan) for fid in ids["FID"].astype(str)])
    design = build_design(covar)
    drb1_57 = [p for p in positions if p["locus"] == "DRB1" and int(p["aa_pos"]) == 57]
    if not drb1_57:
        return pd.DataFrame()
    aa_columns = drb1_57[0]["column_indices"]
    allele = "DRB1_0803"
    if allele not in dose.columns:
        return pd.DataFrame()
    allele_dosage = dose[allele].to_numpy(dtype=np.float64)

    traces = []
    for threshold in (0.0, 0.80, 0.85, 0.90, 0.95):
        mask = np.isfinite(probability) & (probability >= threshold)
        if int(mask.sum()) < 30:
            continue
        y_peak = outcome(vectors[mask, int(matches[0])], metric)
        valid = np.isfinite(y_peak)
        design_v = design[mask][valid]
        grm_v = grm[np.ix_(np.where(mask)[0][valid], np.where(mask)[0][valid])]
        w, eigenvalues, _ = build_null_spectral_basis(design_v, grm_v)
        sg2, se2 = fit_reml(w.T @ y_peak[valid], eigenvalues)
        inverse = 1.0 / np.maximum(sg2 * eigenvalues + se2, 1e-12)
        yw = w.T @ y_peak[valid]
        allele_w = w.T @ allele_dosage[mask][valid]
        aa_matrix = w.T @ dosage[mask][valid][:, aa_columns]
        result = nested_subspace(allele_w[:, None], aa_matrix, yw)
        result.update({"pp_threshold": threshold, "n_subjects": int(valid.sum()),
                       "target": "%s_%s_peak" % (target_trait["protein"], metric)})
        traces.append(result)
    return pd.DataFrame(traces)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=os.environ.get("PHIPSEQ_PROJECT_ROOT", str(Path.cwd())))
    parser.add_argument("--out-dir", default=str(Path.cwd() / "hla_groove"))
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--alleles-file", default=None)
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
    prefix = resolve_input(args.project_root, ["*nochr6.grm.bin", "*nochr6.grm.gz"], "GRM prefix")
    if prefix.suffix == ".gz":
        prefix = prefix.with_suffix("").with_suffix("")
    elif prefix.suffix == ".bin":
        prefix = prefix.with_suffix("")
    _, grm = load_gcta_grm(prefix)

    index_path = resolve_input(args.project_root, ["*vector_index*.csv", "*segments_index*.csv"], "segment index")
    index_frame = pd.read_csv(index_path)
    summary = pd.read_csv(resolve_input(args.project_root, ["*HLA_19UniqueBlocks_Summary*.csv",
                                                          "*HLA*Summary*.csv"], "HLA block summary"))

    dosage, names, positions = load_positions(args.project_root)
    if len(positions) != 313:
        raise ValueError("Expected 313 mature positions, found %d" % len(positions))
    groove_positions = [p for p in positions if p["in_groove"]]
    LOGGER.info("Loaded %d positions (%d peptide-binding groove positions)", len(positions), len(groove_positions))

    traits = block_traits(vectors, index_frame, summary, vc)
    scan = omnibus_scan(positions, traits, covar, grm, dosage)
    scan.to_csv(out_dir / "aa_omnibus_scan.csv", index=False)

    trajectory = stepwise_groove(groove_positions, traits, covar, grm, dosage, args.max_steps)
    trajectory.to_csv(out_dir / "groove_stepwise_trajectory.csv", index=False)

    nested = nested_attribution(vectors, index_frame, summary, covar, grm, dosage,
                                positions, dose, vc)
    if not nested.empty:
        nested.to_csv(out_dir / "aa_allele_nested_svd.csv", index=False)

    alleles_path = Path(args.alleles_file) if args.alleles_file else resolve_input(
        args.project_root, ["*.alleles", "*HLA_IMPUTATION*.alleles"], "HLA posterior table", required=False)
    if alleles_path is not None:
        traces = pp_stratified_drb1_57(args.project_root, vectors, index_frame, summary,
                                       covar, grm, dosage, positions, dose, vc, alleles_path)
        if not traces.empty:
            traces.to_csv(out_dir / "drb1_57_pp_stratified_svd.csv", index=False)

    LOGGER.info("Groove omnibus, stepwise, and nested SVD analyses complete")


if __name__ == "__main__":
    main()
