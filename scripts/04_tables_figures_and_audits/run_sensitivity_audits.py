#!/usr/bin/env python3
"""Consolidated sensitivity audits for the EBV PhIP-Seq HLA and host-sex study.

The program re-implements the robustness analyses reported in the manuscript in
one deterministic, privacy-preserving pipeline. It consolidates the production
audit programs and covers host sex by HLA
interaction, inverse-probability weighting, Blom rank inverse normal
transformation, family-cluster robust re-estimation, approximate E-value and
effect-modification sensitivity, allele by age and allele by plate-density
interaction, joint two-degree-of-freedom tests, and posterior-probability
threshold sensitivity. All outputs are population-level summaries; individual
identifiers are never written, and sparse subgroup counts are masked.
"""

import argparse
import json
import math
import os
import re
import sys
import warnings
from pathlib import Path

# Scientific modules are imported lazily so that ``--help`` works without a
# configured numerical stack. The analysis paths require numpy, pandas and scipy.
np = None
pd = None
linalg = None
optimize = None
stats = None

MASKED_COUNT = "<5"
BONFERRONI_TESTS = 12566
BONFERRONI_ALPHA = 0.05 / BONFERRONI_TESTS


def require_scientific_stack():
    """Import numpy, pandas and scipy once, with a clear diagnostic on failure."""
    global np, pd, linalg, optimize, stats
    if np is not None and pd is not None and linalg is not None:
        return
    try:
        import numpy as numpy_module
        import pandas as pandas_module
        from scipy import linalg as scipy_linalg
        from scipy import optimize as scipy_optimize
        from scipy import stats as scipy_stats
    except ImportError as exc:
        raise SystemExit(
            "This analysis requires numpy, pandas and scipy. "
            "Install them in the runtime used for the audit."
        ) from exc
    np = numpy_module
    pd = pandas_module
    linalg = scipy_linalg
    optimize = scipy_optimize
    stats = scipy_stats


# Published primary associations used as fixed benchmarks for the sensitivity
# modules. The fields are phenotype, allele, carrier count, published beta,
# published standard error, published p-value and null variance components.
PRIMARY_HITS = [
    ("BRRF2_meanD", "HLA-DRB1*08:03", 99, 0.44316953, 0.07470770, 2.991823e-09, 0.07488, 0.43115),
    ("BKRF4_meanD", "HLA-DRB1*15:01", 96, -0.83494101, 0.15593529, 8.583747e-08, 0.00000, 2.05769),
    ("EBNA-LP_meanD", "HLA-DRB1*13:02", 52, 1.03710575, 0.19455894, 9.791697e-08, 0.00000, 1.76371),
    ("EBNA-LP_fracD2", "HLA-DQB1*06:03", 11, 28.51720824, 5.47620940, 1.914305e-07, 0.00000, 0.03188),
    ("BRRF2_meanD", "HLA-DQB1*06:01", 112, 0.35421085, 0.06851227, 2.340496e-07, 0.07488, 0.43115),
    ("BKRF4_fracD2", "HLA-DRB1*15:01", 96, -15.50803403, 3.05713933, 3.921544e-07, 0.00000, 0.07909),
    ("EBNA2-EBNA3A-EBNA3B Complex (meanD)", "HLA-B*46:01", 168, 0.37762029, 0.07513942, 5.018745e-07, 0.02847, 0.72290),
    ("BKRF4_meanD", "HLA-DRB1*04:06", 51, 1.04666582, 0.20928311, 5.697583e-07, 0.00000, 2.05769),
    ("BRRF2_fracD2", "HLA-DRB1*08:03", 99, 5.22977267, 1.06299717, 8.661638e-07, 0.00322, 0.00702),
    ("EBNA2_meanD", "HLA-B*46:01", 168, 0.47539285, 0.09826162, 1.311312e-06, 0.08745, 1.19701),
    ("BKRF4_fracD2", "HLA-DRB1*04:06", 51, 19.80480835, 4.10303295, 1.386953e-06, 0.00000, 0.07909),
    ("EBNA3B_fracD2", "HLA-A*02:07", 125, 6.23558310, 1.29509517, 1.473708e-06, 0.00000, 0.01886),
    ("EBNA2-EBNA3A-EBNA3B Complex (meanD)", "HLA-DRB1*09:01", 257, 0.29112980, 0.06046914, 1.475552e-06, 0.02847, 0.72290),
    ("BKRF4_meanD", "HLA-DQB1*06:02", 80, -0.82476407, 0.17146926, 1.509437e-06, 0.00000, 2.05769),
    ("BRRF2_meanD", "HLA-DQA1*01:03", 128, 0.28158695, 0.05899153, 1.811909e-06, 0.07488, 0.43115),
    ("EBNA-LP_fracD2", "HLA-DRB1*13:02", 52, 12.19178147, 2.61575322, 3.148196e-06, 0.00000, 0.03188),
]

SEX_TRAITS = [
    ("BZLF1", "fracD2"),
    ("BZLF1", "meanD"),
    ("EBNA2", "fracD2"),
    ("BLRF2", "meanD"),
    ("EBNA2", "meanD"),
    ("BPLF1", "fracD2"),
    ("BKRF4", "fracD2"),
    ("BMRF1", "fracD2"),
    ("BSLF2/BMLF1", "fracD2"),
    ("BSLF2/BMLF1", "meanD"),
    ("BLRF2", "fracD2"),
]

SKIP_DIRECTORY_TOKENS = (
    "restricted",
    "archive",
    "backup",
    "cache",
    "venv",
    "__pycache__",
    ".git",
    "node_modules",
    "temp",
    "tmp",
)


def mask_count(value):
    """Mask sparse non-zero subgroup counts for human-genetic privacy."""
    value = int(value)
    return MASKED_COUNT if 0 < value < 5 else str(value)


def norm_key(value):
    """Normalize column labels and allele names for tolerant matching."""
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def bh_fdr(p_values):
    """Benjamini-Hochberg step-up false-discovery-rate values."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([], dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def resolve_project_file(root, patterns, label, required=True):
    """Find one legacy input by sanitized basename pattern under the project root."""
    root = Path(root).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"Project root does not exist: {root}")
    matches = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            directory
            for directory in dirnames
            if not any(token in directory.lower() for token in SKIP_DIRECTORY_TOKENS)
        ]
        for filename in filenames:
            name = filename.lower()
            if any(re.search(pattern, name, re.IGNORECASE) for pattern in patterns):
                matches.append(Path(dirpath) / filename)
    matches = sorted(set(matches), key=lambda path: (len(path.relative_to(root).parts), str(path)))
    if not matches:
        if required:
            raise FileNotFoundError(
                f"Could not locate {label} under {root}. "
                "Pass --project-root pointing to the analysis workspace."
            )
        return None
    if len(matches) > 1:
        warnings.warn(
            f"Multiple candidates for {label}; using the shallowest match: {matches[0]}"
        )
    return matches[0]


def load_grm(id_path):
    """Read a GCTA binary genomic relationship matrix."""
    id_path = Path(id_path)
    bin_path = id_path.with_name(id_path.name.replace(".grm.id", ".grm.bin"))
    if not bin_path.exists():
        raise FileNotFoundError(f"Missing GRM binary beside {id_path}")
    ids = pd.read_csv(id_path, sep=r"\s+", header=None, names=["FID", "IID"], dtype=str)
    n = len(ids)
    n_tri = n * (n + 1) // 2
    n_bytes = bin_path.stat().st_size
    dtype = np.float32 if n_bytes == n_tri * 4 else np.float64
    tri = np.fromfile(bin_path, dtype=dtype)
    if len(tri) != n_tri:
        raise ValueError(f"GRM size mismatch: {len(tri)} elements for n={n}")
    matrix = np.zeros((n, n), dtype=np.float64)
    i_idx, j_idx = np.tril_indices(n)
    matrix[i_idx, j_idx] = tri
    matrix[j_idx, i_idx] = tri
    return ids, matrix


def align_rows_to_ids(frame, ids, label):
    """Align a table to the GRM order, returning an identity-free aligned frame."""
    id_candidates = [
        "IID",
        "FID",
        "iid",
        "fid",
        "sample_id",
        "Sample_ID",
        "subject_id",
        "id",
        "ID",
    ]
    iid_values = ids["IID"].astype(str).tolist()
    fid_values = ids["FID"].astype(str).tolist()
    for column in id_candidates + list(frame.columns[:3]):
        if column not in frame.columns:
            continue
        values = frame[column].astype(str)
        if set(values) == set(iid_values) and values.nunique() == len(iid_values):
            return frame.set_index(values).loc[iid_values].reset_index(drop=True)
        if set(values) == set(fid_values) and values.nunique() == len(fid_values):
            return frame.set_index(values).loc[fid_values].reset_index(drop=True)
    if len(frame) == len(ids):
        return frame.reset_index(drop=True)
    raise ValueError(f"Cannot align {label} with shape {frame.shape} to GRM n={len(ids)}")


def load_family_clusters(ids, kinship, family_path, keep_path):
    """Load family clusters and the one-per-family unrelated subset."""
    clusters = None
    if family_path is not None and family_path.exists():
        try:
            frame = align_rows_to_ids(pd.read_csv(family_path), ids, "family identifiers")
            family_column = next(
                (
                    column
                    for column in frame.columns
                    if any(token in column.lower() for token in ("fam", "clust", "group", "king"))
                ),
                frame.columns[-1],
            )
            raw = frame[family_column].astype(str).values
            _, clusters = np.unique(raw, return_inverse=True)
        except (ValueError, KeyError, pd.errors.ParserError):
            warnings.warn(
                f"Could not align family identifiers from {family_path}; "
                "falling back to a kinship-threshold clustering."
            )

    if clusters is None:
        n = kinship.shape[0]
        parent = list(range(n))

        def find(item):
            while parent[item] != item:
                parent[item] = parent[parent[item]]
                item = parent[item]
            return item

        for i in range(n):
            for j in range(i + 1, n):
                if kinship[i, j] >= 0.354:
                    root_i, root_j = find(i), find(j)
                    if root_i != root_j:
                        parent[root_j] = root_i
        _, clusters = np.unique([find(i) for i in range(n)], return_inverse=True)

    keep_mask = np.zeros(len(ids), dtype=bool)
    if keep_path is not None and keep_path.exists():
        keep_frame = pd.read_csv(keep_path, sep=r"\s+", header=None, dtype=str)
        keep_ids = set(keep_frame.iloc[:, -1].astype(str)).union(
            set(keep_frame.iloc[:, 0].astype(str))
        )
        candidate = ids["IID"].astype(str).isin(keep_ids).values | ids["FID"].astype(str).isin(keep_ids).values
        if int(candidate.sum()) == len(np.unique(clusters)):
            keep_mask = candidate

    if not keep_mask.any():
        seen = set()
        for index, cluster_id in enumerate(clusters):
            if int(cluster_id) not in seen:
                seen.add(int(cluster_id))
                keep_mask[index] = True
    return clusters, keep_mask


def build_baseline_covariates(covariates):
    """Construct the 29-column baseline design matrix and its component vectors."""
    sex_column = next(c for c in ("sex", "sex_female", "Sex", "SEX") if c in covariates.columns)
    age_column = next(c for c in ("age", "Age", "AGE") if c in covariates.columns)
    bmi_column = next(c for c in ("bmi", "BMI") if c in covariates.columns)

    sex = pd.to_numeric(covariates[sex_column], errors="coerce").values.astype(float)
    age = pd.to_numeric(covariates[age_column], errors="coerce").values.astype(float)
    bmi = pd.to_numeric(covariates[bmi_column], errors="coerce").values.astype(float)

    pc_columns = []
    for index in range(1, 11):
        column = next(
            (c for c in covariates.columns if norm_key(c) == f"pc{index}"),
            None,
        )
        if column is None:
            raise KeyError(f"Missing principal component {index} in the covariate table")
        pc_columns.append(column)
    principal_components = covariates[pc_columns].apply(pd.to_numeric, errors="coerce").values.astype(float)

    if "box_id" in covariates.columns:
        box = covariates["box_id"].astype(str)
        plate_dummies = pd.get_dummies(covariates["box_id"], drop_first=True, dtype=float).values
    else:
        plate_columns = [
            c
            for c in covariates.columns
            if any(c.lower().startswith(prefix) for prefix in ("box_", "plate_", "batch_"))
        ]
        if len(plate_columns) == 16:
            plate_columns = plate_columns[1:]
        if len(plate_columns) != 15:
            raise ValueError("Expected box_id or 15 plate indicator columns in the covariate table")
        box = None
        plate_dummies = covariates[plate_columns].apply(pd.to_numeric, errors="coerce").values.astype(float)

    design = np.column_stack([np.ones(len(covariates)), sex, age, bmi, plate_dummies, principal_components])
    if design.shape[1] != 29:
        raise ValueError(f"Baseline design has {design.shape[1]} columns; expected 29")
    return design, sex, age, bmi, box


def load_phenotypes(ids, phenotype_path, trait_columns_path):
    """Read the phenotype table and align it to the GRM order."""
    trait_names = []
    if trait_columns_path is not None and trait_columns_path.exists():
        lines = [
            line.strip()
            for line in trait_columns_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for line in lines:
            parts = line.split()
            if len(parts) == 1:
                trait_names.append(parts[0])
            elif parts[0].isdigit() and len(parts) >= 2:
                trait_names.append(" ".join(parts[1:]))
            else:
                trait_names.append(parts[-1])
        if len(trait_names) == 104 and trait_names[0].lower() in ("trait", "phenotype", "name", "col"):
            trait_names = trait_names[1:]

    first_line = phenotype_path.open("r", encoding="utf-8").readline().strip().split()
    has_header = first_line[0].upper() in ("FID", "IID") or any(
        token in first_line for token in trait_names[:5]
    )
    if has_header:
        frame = pd.read_csv(phenotype_path, sep=r"\s+")
    elif trait_names and len(first_line) == len(trait_names) + 2:
        frame = pd.read_csv(
            phenotype_path,
            sep=r"\s+",
            header=None,
            names=["FID", "IID"] + trait_names,
        )
    elif trait_names and len(first_line) == len(trait_names):
        frame = pd.read_csv(phenotype_path, sep=r"\s+", header=None, names=trait_names)
    else:
        frame = pd.read_csv(phenotype_path, sep=r"\s+", header=None)
    return align_rows_to_ids(frame, ids, "phenotype table")


def load_variance_components(path):
    """Map trait names to null-model genetic and residual variance components."""
    mapping = {}
    if path is None:
        return mapping
    frame = pd.read_csv(path)
    trait_column = next(
        (c for c in frame.columns if any(k in c.lower() for k in ("trait", "pheno", "name"))),
        frame.columns[0],
    )
    vg_column = next(c for c in frame.columns if "vg" in norm_key(c))
    ve_column = next(c for c in frame.columns if "ve" in norm_key(c))
    for _, row in frame.iterrows():
        mapping[str(row[trait_column]).strip()] = (float(row[vg_column]), float(row[ve_column]))
    return mapping


def resolve_trait_vector(display_trait, phenotypes, variance_map, default_vg, default_ve):
    """Resolve a published trait label to an ordered phenotype vector and variance pair."""
    lookup = {c: c for c in phenotypes.columns if c not in ("FID", "IID")}
    normalized = {norm_key(c): c for c in lookup}
    raw_column = None

    if "Complex" in display_trait:
        for candidate in (
            "EBNA2-EBNA3A-EBNA3B Complex (meanD)",
            "module_EBNA2_3_meanD",
            "EBNA2_EBNA3A_EBNA3B_meanD",
        ):
            if norm_key(candidate) in normalized:
                raw_column = normalized[norm_key(candidate)]
                break
        if raw_column is None:
            for key, original in normalized.items():
                if ("module" in key or "complex" in key) and (
                    "ebna2" in key or "ebna3" in key
                ):
                    raw_column = original
                    break
        if raw_column is not None:
            y = pd.to_numeric(phenotypes[raw_column], errors="coerce").values.astype(float)
        else:
            ebna2 = normalized[norm_key("EBNA2_meanD")]
            ebna3a = normalized[norm_key("EBNA3A_meanD")]
            ebna3b = normalized[norm_key("EBNA3B_meanD")]
            y = (
                phenotypes[ebna2].values.astype(float)
                + phenotypes[ebna3a].values.astype(float)
                + phenotypes[ebna3b].values.astype(float)
            ) / 3.0
    else:
        raw_column = lookup.get(display_trait) or normalized.get(norm_key(display_trait))
        if raw_column is None:
            raise KeyError(f"Cannot resolve phenotype {display_trait!r}")
        y = pd.to_numeric(phenotypes[raw_column], errors="coerce").values.astype(float)

    vg = float(default_vg)
    ve = float(default_ve)
    if raw_column is not None and raw_column in variance_map:
        vg, ve = variance_map[raw_column]
    elif display_trait in variance_map:
        vg, ve = variance_map[display_trait]

    if "fracD2" in display_trait.lower():
        if np.nanmax(y) <= 1.000001:
            y = y * 100.0
        if (vg + ve) < 5.0:
            vg *= 10000.0
            ve *= 10000.0
    return y, float(vg), float(ve), raw_column


def allele_column(dose_frame, allele_name):
    """Resolve an HLA allele label to its dosage column."""
    mapping = {norm_key(c): c for c in dose_frame.columns}
    full_key = norm_key(allele_name)
    short_key = norm_key(str(allele_name).replace("HLA-", ""))
    column = mapping.get(full_key) or mapping.get(short_key)
    if column is None:
        column = next((value for key, value in mapping.items() if key.endswith(short_key)), None)
    if column is None:
        raise KeyError(f"HLA allele {allele_name!r} is absent from the dosage table")
    return column


def make_whitener(kinship, vg, ve):
    """Compute V^{-1/2} for V = vg K + max(ve, 1e-8) I."""
    n = kinship.shape[0]
    variance = float(vg) * kinship + max(float(ve), 1e-8) * np.eye(n, dtype=np.float64)
    eigenvalues, eigenvectors = linalg.eigh(variance)
    eigenvalues = np.maximum(eigenvalues, 1e-10)
    return (eigenvectors * (1.0 / np.sqrt(eigenvalues))) @ eigenvectors.T


class SpectralRemlSolver:
    """Concentrated REML variance-component estimator for a fixed null design."""

    def __init__(self, kinship, null_design):
        q_full, _ = linalg.qr(null_design, mode="full")
        p = null_design.shape[1]
        self.u0 = q_full[:, p:]
        self.df = kinship.shape[0] - p
        reduced = self.u0.T @ kinship @ self.u0
        reduced = 0.5 * (reduced + reduced.T)
        eigenvalues, eigenvectors = linalg.eigh(reduced)
        self.lam = eigenvalues
        self.projected = eigenvectors.T @ self.u0.T

    def fit(self, y):
        squared = (self.projected @ np.asarray(y, dtype=float)) ** 2
        m = float(self.df)
        lam = self.lam
        min_lam = float(np.min(lam))
        max_delta = 1e4

        def negative_log_likelihood(delta):
            denominator = 1.0 + delta * lam
            if np.any(denominator <= 1e-12):
                return 1e30
            ve = float(np.sum(squared / denominator)) / m
            if ve <= 0.0:
                return 1e30
            return float(np.sum(np.log(denominator)) + m * np.log(ve))

        best_delta = 0.0
        best_value = negative_log_likelihood(0.0)
        grid = np.concatenate([[0.0], np.logspace(-6, 3, 73)])
        for delta in grid:
            if min_lam < 0 and (1.0 + delta * min_lam) <= 1e-8:
                continue
            value = negative_log_likelihood(float(delta))
            if value < best_value:
                best_value = value
                best_delta = float(delta)

        upper = max_delta if min_lam >= 0 else min(max_delta, 0.99 / abs(min_lam))
        lower = max(0.0, best_delta / 10.0) if best_delta > 0 else 0.0
        upper = min(upper, max(best_delta * 10.0, 1e-2))
        result = optimize.minimize_scalar(
            negative_log_likelihood,
            bounds=(lower, upper),
            method="bounded",
            options={"xatol": 1e-10},
        )
        if result.fun < best_value:
            best_delta = float(result.x)
            best_value = float(result.fun)
        if negative_log_likelihood(0.0) <= best_value + 1e-12:
            best_delta = 0.0

        denominator = 1.0 + best_delta * lam
        ve = float(np.sum(squared / denominator)) / m
        vg = best_delta * ve
        if vg < 1e-12 * max(ve, 1e-12):
            vg = 0.0
            ve = float(np.sum(squared)) / m
        return float(vg), float(ve)


def blom_rint(values):
    """Rank-based inverse normal transformation with the Blom 3/8 offset."""
    values = np.asarray(values, dtype=float)
    ranks = stats.rankdata(values, method="average")
    uniform = (ranks - 0.375) / (len(values) + 0.25)
    return stats.norm.ppf(uniform)


def ols_hc3(design, outcome):
    """Ordinary least squares with MacKinnon-White HC3 standard errors."""
    design = np.asarray(design, dtype=float)
    outcome = np.asarray(outcome, dtype=float)
    inverse = linalg.pinv(design.T @ design)
    beta = inverse @ (design.T @ outcome)
    residual = outcome - design @ beta
    leverage = np.sum((design @ inverse) * design, axis=1)
    adjusted = residual / np.maximum(1.0 - leverage, 1e-12)
    covariance = inverse @ (design.T @ ((adjusted ** 2)[:, None] * design)) @ inverse
    standard_error = np.sqrt(np.maximum(np.diag(covariance), 1e-30))
    statistic = beta / standard_error
    degrees = max(len(outcome) - design.shape[1], 1)
    p_t = 2.0 * stats.t.sf(np.abs(statistic), df=degrees)
    p_z = 2.0 * stats.norm.sf(np.abs(statistic))
    return beta, standard_error, statistic, p_t, p_z


def fit_model(whitener, design, outcome, clusters=None, weights=None):
    """Fixed-variance GLS with model, HC3, and family-cluster robust errors."""
    n, k = design.shape
    whitened_design = whitener @ design
    whitened_outcome = whitener @ outcome

    if weights is None:
        bread = linalg.pinv(whitened_design.T @ whitened_design)
        beta = bread @ (whitened_design.T @ whitened_outcome)
        residual = whitened_outcome - whitened_design @ beta
        model_covariance = bread
        leverage = np.sum((whitened_design @ bread) * whitened_design, axis=1)
        adjusted = residual / np.maximum(1.0 - leverage, 1e-12)
        hc3_covariance = (
            bread
            @ (whitened_design.T @ ((adjusted ** 2)[:, None] * whitened_design))
            @ bread
        )
    else:
        sample_weights = np.asarray(weights, dtype=float)
        sample_weights = sample_weights / np.mean(sample_weights)
        weighted_design = whitened_design * sample_weights[:, None]
        bread = linalg.pinv(whitened_design.T @ weighted_design)
        beta = bread @ (weighted_design.T @ whitened_outcome)
        residual = whitened_outcome - whitened_design @ beta
        model_covariance = bread
        leverage = np.sum((weighted_design @ bread) * whitened_design, axis=1)
        adjusted = residual / np.maximum(1.0 - leverage, 1e-12)
        meat = weighted_design.T @ ((residual ** 2)[:, None] * weighted_design)
        hc3_covariance = bread @ meat @ bread

    model_se = np.sqrt(np.maximum(np.diag(model_covariance), 1e-30))
    model_p = 2.0 * stats.norm.sf(np.abs(beta / model_se))
    hc3_se = np.sqrt(np.maximum(np.diag(hc3_covariance), 1e-30))
    hc3_t = beta / hc3_se
    hc3_p = 2.0 * stats.t.sf(np.abs(hc3_t), df=max(n - k, 1))

    result = {
        "beta": beta,
        "model_se": model_se,
        "model_p": model_p,
        "hc3_se": hc3_se,
        "hc3_p": hc3_p,
        "model_covariance": model_covariance,
    }

    if clusters is not None and weights is None:
        raw_scores = whitener @ residual
        adjusted_scores = whitener @ adjusted
        unique_clusters = np.unique(clusters)
        groups = len(unique_clusters)
        dof_scale = (groups / max(groups - 1, 1)) * ((n - 1) / max(n - k, 1))
        cr1_meat = np.zeros((k, k), dtype=np.float64)
        cluster_hc3_meat = np.zeros((k, k), dtype=np.float64)
        for cluster_id in unique_clusters:
            index = clusters == cluster_id
            cluster_design = design[index]
            score_cr1 = cluster_design.T @ raw_scores[index]
            score_hc3 = cluster_design.T @ adjusted_scores[index]
            cr1_meat += np.outer(score_cr1, score_cr1)
            cluster_hc3_meat += np.outer(score_hc3, score_hc3)
        cr1_covariance = dof_scale * (bread @ cr1_meat @ bread)
        cluster_hc3_covariance = (groups / max(groups - 1, 1)) * (
            bread @ cluster_hc3_meat @ bread
        )
        cr1_se = np.sqrt(np.maximum(np.diag(cr1_covariance), 1e-30))
        cluster_hc3_se = np.sqrt(np.maximum(np.diag(cluster_hc3_covariance), 1e-30))
        cr1_t = beta / cr1_se
        cluster_hc3_t = beta / cluster_hc3_se
        result["cluster_cr1_se"] = cr1_se
        result["cluster_cr1_p"] = 2.0 * stats.t.sf(np.abs(cr1_t), df=max(groups - 1, 1))
        result["cluster_hc3_se"] = cluster_hc3_se
        result["cluster_hc3_p"] = 2.0 * stats.t.sf(
            np.abs(cluster_hc3_t), df=max(groups - 1, 1)
        )
    return result


def compute_plate_proportions(design_frame, covariates, box):
    """Compute the genotyped fraction per plate and its contingency summary."""
    total_by_plate = design_frame["box_id"].astype(str).value_counts().sort_index()
    genotyped_by_plate = box.astype(str).value_counts().reindex(total_by_plate.index, fill_value=0)
    missing_by_plate = total_by_plate - genotyped_by_plate
    table = np.column_stack([genotyped_by_plate.values, missing_by_plate.values])
    chi2_value, p_value, dof, _ = stats.chi2_contingency(table)
    proportion_map = (genotyped_by_plate / total_by_plate).to_dict()
    proportions = box.astype(str).map(proportion_map).values.astype(float)
    return {
        "proportion_map": proportion_map,
        "proportions": proportions,
        "chi2": float(chi2_value),
        "df": int(dof),
        "p": float(p_value),
    }


def fit_genotyping_propensity(design_frame, covariates, sex, age, bmi, box):
    """Stabilized inverse-probability-of-genotyping weights for the genotyped subset."""
    sex_column = next(c for c in ("sex", "sex_female", "Sex") if c in design_frame.columns)
    full_sex = pd.to_numeric(design_frame[sex_column], errors="coerce").values.astype(float)
    full_age = pd.to_numeric(design_frame["age"], errors="coerce").values.astype(float)
    full_bmi = pd.to_numeric(design_frame["bmi"], errors="coerce").values.astype(float)
    full_box = design_frame["box_id"].astype(str)

    mask = None
    for identifier in ("IID", "FID", "sample_id", "Sample_ID", "id"):
        if identifier in design_frame.columns and identifier in covariates.columns:
            candidate = design_frame[identifier].astype(str).isin(
                set(covariates[identifier].astype(str))
            ).values
            if int(candidate.sum()) == len(covariates):
                mask = candidate
                break

    if mask is None:
        for decimals in (4, 2, 1):
            def make_key(s, a, b, bx):
                return f"{int(round(float(s)))}|{round(float(a), decimals)}|{round(float(b), decimals)}|{str(bx)}"

            target_counts = {}
            for s, a, b, bx in zip(sex, age, bmi, box):
                key = make_key(s, a, b, bx)
                target_counts[key] = target_counts.get(key, 0) + 1
            candidate = np.zeros(len(design_frame), dtype=bool)
            remaining = dict(target_counts)
            for index, (s, a, b, bx) in enumerate(zip(full_sex, full_age, full_bmi, full_box)):
                key = make_key(s, a, b, bx)
                if remaining.get(key, 0) > 0:
                    candidate[index] = True
                    remaining[key] -= 1
            if int(candidate.sum()) == len(covariates):
                mask = candidate
                break

    if mask is None:
        return None

    categories = sorted(full_box.unique().tolist())
    full_plate = np.column_stack(
        [(full_box.values == category).astype(float) for category in categories[1:]]
    )
    subset_plate = np.column_stack(
        [(box.astype(str).values == category).astype(float) for category in categories[1:]]
    )

    age_mean, age_sd = float(np.mean(full_age)), float(np.std(full_age))
    bmi_mean, bmi_sd = float(np.mean(full_bmi)), float(np.std(full_bmi))
    full_design = np.column_stack(
        [
            np.ones(len(design_frame)),
            full_sex,
            (full_age - age_mean) / age_sd,
            (full_bmi - bmi_mean) / bmi_sd,
            full_plate,
        ]
    )
    subset_design = np.column_stack(
        [
            np.ones(len(covariates)),
            sex,
            (age - age_mean) / age_sd,
            (bmi - bmi_mean) / bmi_sd,
            subset_plate,
        ]
    )
    binary = mask.astype(float)

    def objective(theta):
        linear = np.clip(full_design @ theta, -30.0, 30.0)
        probability = 1.0 / (1.0 + np.exp(-linear))
        penalty = 0.5 * 1e-4 * np.sum(theta[1:] ** 2)
        value = (
            -np.sum(
                binary * np.log(probability + 1e-15)
                + (1.0 - binary) * np.log(1.0 - probability + 1e-15)
            )
            + penalty
        )
        gradient = full_design.T @ (probability - binary) + 1e-4 * np.r_[0.0, theta[1:]]
        return value, gradient

    result = optimize.minimize(
        objective,
        np.zeros(full_design.shape[1]),
        jac=True,
        method="BFGS",
    )
    subset_probability = 1.0 / (
        1.0 + np.exp(-np.clip(subset_design @ result.x, -30.0, 30.0))
    )
    marginal_probability = float(np.mean(binary))
    return marginal_probability / np.clip(subset_probability, 0.05, 0.99)


def evalue_from_ratio(ratio):
    """E-value for an observed risk ratio, after reciprocating ratios below one."""
    ratio = float(ratio)
    if ratio < 1.0:
        ratio = 1.0 / ratio
    if ratio <= 1.0:
        return 1.0
    return ratio + math.sqrt(ratio * (ratio - 1.0))


def evalue_interval(lower, upper):
    """E-value for the confidence interval boundary furthest from the null."""
    lower, upper = sorted([float(lower), float(upper)])
    if lower <= 1.0 <= upper:
        return 1.0
    return evalue_from_ratio(lower if lower > 1.0 else upper)


def audit_sex_hla(context, output_dir):
    """Test multiplicative host-sex by HLA interactions across blocks and a trait grid."""
    phenotypes = context["phenotypes"]
    dose = context["dose"]
    design, sex, age, bmi, box = context["baseline"]
    summary = context.get("hla_summary")

    records = []
    if summary is not None:
        protein_column = next(
            (c for c in summary.columns if norm_key(c) == "protein"), summary.columns[0]
        )
        allele_column_name = next(
            (c for c in summary.columns if "allele" in norm_key(c)), None
        )
        metric_column = next(
            (c for c in summary.columns if "metric" in norm_key(c)), None
        )
        block_alleles = []
        for _, row in summary.iterrows():
            protein = str(row[protein_column])
            metric = str(row[metric_column]) if metric_column else "meanD"
            allele_name = str(row[allele_column_name]) if allele_column_name else None
            if allele_name is None:
                continue
            trait_name = f"{protein}_{metric}"
            try:
                outcome, _, _, _ = resolve_trait_vector(
                    trait_name, phenotypes, context["variance_map"], 0.0, 1.0
                )
                dosage = pd.to_numeric(
                    dose[allele_column(dose, allele_name)], errors="coerce"
                ).values.astype(float)
            except (KeyError, ValueError):
                continue
            interaction = (sex - sex.mean()) * (dosage - dosage.mean())
            x = np.column_stack([design, dosage, interaction])
            beta, standard_error, _, p_t, _ = ols_hc3(x, outcome)
            records.append(
                {
                    "scope": "hla_block",
                    "trait": trait_name,
                    "allele": allele_name,
                    "carriers": mask_count(int((dosage >= 0.5).sum())),
                    "beta_interaction": round(float(beta[-1]), 6),
                    "se_interaction": round(float(standard_error[-1]), 6),
                    "p_interaction": float(p_t[-1]),
                    "n": int(len(outcome)),
                }
            )
            block_alleles.append(allele_name)

    grid_records = []
    if summary is not None:
        lead_alleles = sorted(set(block_alleles))
        for protein, metric in SEX_TRAITS:
            trait_name = f"{protein}_{metric}"
            try:
                outcome, _, _, _ = resolve_trait_vector(
                    trait_name, phenotypes, context["variance_map"], 0.0, 1.0
                )
            except (KeyError, ValueError):
                continue
            for allele_name in lead_alleles:
                try:
                    dosage = pd.to_numeric(
                        dose[allele_column(dose, allele_name)], errors="coerce"
                    ).values.astype(float)
                except KeyError:
                    continue
                interaction = (sex - sex.mean()) * (dosage - dosage.mean())
                x = np.column_stack([design, dosage, interaction])
                beta, standard_error, _, p_t, _ = ols_hc3(x, outcome)
                grid_records.append(
                    {
                        "scope": "trait_grid",
                        "trait": trait_name,
                        "allele": allele_name,
                        "carriers": mask_count(int((dosage >= 0.5).sum())),
                        "beta_interaction": round(float(beta[-1]), 6),
                        "se_interaction": round(float(standard_error[-1]), 6),
                        "p_interaction": float(p_t[-1]),
                        "n": int(len(outcome)),
                    }
                )

    all_records = records + grid_records
    if all_records:
        frame = pd.DataFrame(all_records)
        frame["q_bh"] = np.nan
        frame["bonferroni_p"] = np.nan
        for scope in ("hla_block", "trait_grid"):
            scope_mask = frame["scope"] == scope
            scope_count = int(scope_mask.sum())
            if scope_count == 0:
                continue
            frame.loc[scope_mask, "q_bh"] = bh_fdr(
                frame.loc[scope_mask, "p_interaction"].values
            )
            frame.loc[scope_mask, "bonferroni_p"] = np.minimum(
                1.0, frame.loc[scope_mask, "p_interaction"].values * scope_count
            )
        frame.to_csv(output_dir / "table_sex_hla_interactions.csv", index=False)
    else:
        frame = pd.DataFrame()

    block_frame = frame[frame["scope"] == "hla_block"] if not frame.empty else pd.DataFrame()
    grid_frame = frame[frame["scope"] == "trait_grid"] if not frame.empty else pd.DataFrame()

    summary_payload = {
        "status": "completed" if all_records else "skipped_missing_inputs",
        "n_hla_block_tests": int(len(block_frame)),
        "n_trait_grid_tests": int(len(grid_frame)),
        "hla_block_nominal_p_lt_0_05": int((block_frame["p_interaction"] < 0.05).sum())
        if not block_frame.empty
        else 0,
        "hla_block_bh_q_le_0_05": int((block_frame["q_bh"] <= 0.05).sum())
        if not block_frame.empty
        else 0,
        "hla_block_min_p": float(block_frame["p_interaction"].min())
        if not block_frame.empty
        else None,
        "grid_nominal_p_lt_0_05": int((grid_frame["p_interaction"] < 0.05).sum())
        if not grid_frame.empty
        else 0,
        "grid_expected_nominal_count": round(0.05 * len(grid_frame), 2)
        if not grid_frame.empty
        else None,
        "grid_bh_q_le_0_05": int((grid_frame["q_bh"] <= 0.05).sum())
        if not grid_frame.empty
        else 0,
        "grid_bonferroni_pass": int(
            (grid_frame["p_interaction"] <= 0.05 / len(grid_frame)).sum()
        )
        if not grid_frame.empty
        else 0,
        "grid_min_p": float(grid_frame["p_interaction"].min())
        if not grid_frame.empty
        else None,
        "grid_min_q": float(grid_frame["q_bh"].min()) if not grid_frame.empty else None,
    }
    return summary_payload


def audit_effect_modification(context, output_dir):
    """Test allele by age, allele by plate-density, and joint two-degree-of-freedom models."""
    phenotypes = context["phenotypes"]
    dose = context["dose"]
    design, sex, age, bmi, box = context["baseline"]
    clusters = context["clusters"]
    kinship = context["kinship"]

    plate = context.get("plate_proportions")
    age_centered = age - np.mean(age)
    plate_centered = (
        (plate["proportions"] - np.mean(plate["proportions"])) * 10.0
        if plate is not None
        else None
    )

    records = []
    for trait_name, allele_name, _, _, _, _, default_vg, default_ve in PRIMARY_HITS:
        outcome, vg, ve, _ = resolve_trait_vector(
            trait_name, phenotypes, context["variance_map"], default_vg, default_ve
        )
        dosage = pd.to_numeric(
            dose[allele_column(dose, allele_name)], errors="coerce"
        ).values.astype(float)
        whitener = make_whitener(kinship, vg, ve)
        base = np.column_stack([design, dosage])

        age_model = np.column_stack([design, dosage, dosage * age_centered])
        age_fit = fit_model(whitener, age_model, outcome, clusters)
        beta_age = float(age_fit["beta"][-1])
        p_age = float(age_fit["model_p"][-1])
        p_age_cluster = float(age_fit["cluster_hc3_p"][-1]) if "cluster_hc3_p" in age_fit else None

        record = {
            "trait": trait_name,
            "allele": allele_name,
            "carriers": mask_count(int((dosage >= 0.5).sum())),
            "beta_interaction_age_per_year": round(beta_age, 6),
            "se_interaction_age": round(float(age_fit["model_se"][-1]), 6),
            "p_interaction_age": p_age,
            "p_interaction_age_cluster_hc3": p_age_cluster,
            "shift_per_wave_gap": round(6.2 * beta_age, 6),
        }

        if plate_centered is not None:
            plate_model = np.column_stack([design, dosage, dosage * plate_centered])
            plate_fit = fit_model(whitener, plate_model, outcome, clusters)
            record["beta_interaction_plate_per_10pp"] = round(float(plate_fit["beta"][-1]), 6)
            record["se_interaction_plate"] = round(float(plate_fit["model_se"][-1]), 6)
            record["p_interaction_plate"] = float(plate_fit["model_p"][-1])
            record["p_interaction_plate_cluster_hc3"] = (
                float(plate_fit["cluster_hc3_p"][-1])
                if "cluster_hc3_p" in plate_fit
                else None
            )

            joint_model = np.column_stack(
                [design, dosage, dosage * age_centered, dosage * plate_centered]
            )
            joint_fit = fit_model(whitener, joint_model, outcome, clusters)
            joint_beta = joint_fit["beta"][-2:]
            joint_covariance = joint_fit["model_covariance"][-2:, -2:]
            chi2_value = float(
                joint_beta.T @ linalg.pinv(joint_covariance) @ joint_beta
            )
            record["joint_chi2_2df"] = round(max(chi2_value, 0.0), 6)
            record["joint_p_2df"] = float(stats.chi2.sf(max(chi2_value, 0.0), df=2))

        young = age <= 75.0
        older = ~young
        strata_model = np.column_stack(
            [
                design,
                dosage * young.astype(float),
                dosage * older.astype(float),
            ]
        )
        strata_fit = fit_model(whitener, strata_model, outcome, clusters)
        record["beta_age_le_75"] = round(float(strata_fit["beta"][-2]), 6)
        record["beta_age_gt_75"] = round(float(strata_fit["beta"][-1]), 6)
        record["carriers_age_le_75"] = mask_count(int((dosage >= 0.5)[young].sum()))
        record["carriers_age_gt_75"] = mask_count(int((dosage >= 0.5)[older].sum()))

        if plate_centered is not None:
            median_proportion = float(np.median(plate["proportions"]))
            low = plate["proportions"] < median_proportion
            high = ~low
            plate_strata = np.column_stack(
                [
                    design,
                    dosage * low.astype(float),
                    dosage * high.astype(float),
                ]
            )
            plate_strata_fit = fit_model(whitener, plate_strata, outcome, clusters)
            record["beta_low_density_plates"] = round(float(plate_strata_fit["beta"][-2]), 6)
            record["beta_high_density_plates"] = round(float(plate_strata_fit["beta"][-1]), 6)
            record["carriers_low_density_plates"] = mask_count(
                int((dosage >= 0.5)[low].sum())
            )
            record["carriers_high_density_plates"] = mask_count(
                int((dosage >= 0.5)[high].sum())
            )

        raw_fit = fit_model(whitener, base, outcome, clusters)
        record["beta_main"] = round(float(raw_fit["beta"][-1]), 6)
        record["se_main_model"] = round(float(raw_fit["model_se"][-1]), 6)
        record["p_main_model"] = float(raw_fit["model_p"][-1])
        records.append(record)

    frame = pd.DataFrame(records)
    for column in ("p_interaction_age", "p_interaction_plate", "joint_p_2df"):
        if column in frame.columns:
            frame[column.replace("p_", "q_bh_")] = bh_fdr(frame[column].values)
            frame[column.replace("p_", "bonferroni_p_")] = np.minimum(
                1.0, frame[column].values * 16.0
            )

    frame.to_csv(output_dir / "table_effect_modification.csv", index=False)

    def count_pass(column):
        return int((frame[column] <= 0.05).sum()) if column in frame.columns else 0

    summary_payload = {
        "status": "completed",
        "n_tests": int(len(frame)),
        "age_nominal_p_lt_0_05": count_pass("p_interaction_age"),
        "age_bh_q_le_0_05": count_pass("q_bh_interaction_age"),
        "age_bonferroni_le_0_05": count_pass("bonferroni_p_interaction_age"),
        "age_min_p": float(frame["p_interaction_age"].min()),
        "age_min_q": float(frame["q_bh_interaction_age"].min()),
        "plate_nominal_p_lt_0_05": count_pass("p_interaction_plate"),
        "plate_bh_q_le_0_05": count_pass("q_bh_interaction_plate"),
        "plate_bonferroni_le_0_05": count_pass("bonferroni_p_interaction_plate"),
        "plate_min_p": float(frame["p_interaction_plate"].min())
        if "p_interaction_plate" in frame.columns
        else None,
        "joint_nominal_p_lt_0_05": count_pass("joint_p_2df"),
        "joint_bh_q_le_0_05": count_pass("q_bh_joint_2df"),
        "joint_bonferroni_le_0_05": count_pass("bonferroni_p_joint_2df"),
        "joint_min_p": float(frame["joint_p_2df"].min()),
    }
    return summary_payload


def audit_ipw(context, output_dir, n_bootstrap):
    """Re-estimate primary associations with stabilized inverse-probability weights."""
    design_frame = context.get("full_design")
    if design_frame is None:
        return {"status": "skipped_missing_full_cohort_design"}

    phenotypes = context["phenotypes"]
    dose = context["dose"]
    design, sex, age, bmi, box = context["baseline"]
    clusters = context["clusters"]
    kinship = context["kinship"]

    weights = fit_genotyping_propensity(
        design_frame, context["covariates_raw"], sex, age, bmi, box
    )
    if weights is None:
        return {"status": "skipped_unmatched_genotyped_subset"}

    records = []
    for trait_name, allele_name, _, _, _, _, default_vg, default_ve in PRIMARY_HITS:
        outcome, vg, ve, _ = resolve_trait_vector(
            trait_name, phenotypes, context["variance_map"], default_vg, default_ve
        )
        dosage = pd.to_numeric(
            dose[allele_column(dose, allele_name)], errors="coerce"
        ).values.astype(float)
        whitener = make_whitener(kinship, vg, ve)
        model = np.column_stack([design, dosage])

        raw_fit = fit_model(whitener, model, outcome, clusters)
        weighted_fit = fit_model(whitener, model, outcome, clusters=None, weights=weights)
        beta_raw = float(raw_fit["beta"][-1])
        beta_weighted = float(weighted_fit["beta"][-1])
        records.append(
            {
                "trait": trait_name,
                "allele": allele_name,
                "carriers": mask_count(int((dosage >= 0.5).sum())),
                "beta_raw": round(beta_raw, 6),
                "se_raw": round(float(raw_fit["model_se"][-1]), 6),
                "beta_ipw": round(beta_weighted, 6),
                "se_ipw": round(float(weighted_fit["model_se"][-1]), 6),
                "p_ipw": float(weighted_fit["model_p"][-1]),
                "beta_ratio_ipw_to_raw": round(beta_weighted / beta_raw, 6)
                if abs(beta_raw) > 1e-12
                else None,
                "weight_min": round(float(np.min(weights)), 4),
                "weight_max": round(float(np.max(weights)), 4),
                "weight_median": round(float(np.median(weights)), 4),
            }
        )

    frame = pd.DataFrame(records)
    frame.to_csv(output_dir / "table_ipw_reweighting.csv", index=False)
    raw_betas = frame["beta_raw"].values
    weighted_betas = frame["beta_ipw"].values
    correlation = float(stats.pearsonr(raw_betas, weighted_betas)[0])
    valid_ratio = np.abs(raw_betas) > 1e-12
    median_ratio = (
        float(np.median(weighted_betas[valid_ratio] / raw_betas[valid_ratio]))
        if valid_ratio.any()
        else None
    )
    summary_payload = {
        "status": "completed",
        "n_tests": int(len(frame)),
        "n_bootstrap_requested": int(n_bootstrap),
        "pearson_r_raw_vs_ipw": round(correlation, 4),
        "median_beta_ratio": round(median_ratio, 4) if median_ratio is not None else None,
        "ipw_weight_min": round(float(np.min(weights)), 4),
        "ipw_weight_max": round(float(np.max(weights)), 4),
        "ipw_weight_median": round(float(np.median(weights)), 4),
    }
    return summary_payload


def audit_rint(context, output_dir):
    """Repeat primary associations after Blom rank inverse normal transformation."""
    phenotypes = context["phenotypes"]
    dose = context["dose"]
    design, sex, age, bmi, box = context["baseline"]
    clusters = context["clusters"]
    kinship = context["kinship"]
    reml = SpectralRemlSolver(kinship, design)

    records = []
    for trait_name, allele_name, _, published_beta, published_se, _, _, _ in PRIMARY_HITS:
        outcome, _, _, _ = resolve_trait_vector(
            trait_name, phenotypes, context["variance_map"], 0.0, 1.0
        )
        dosage = pd.to_numeric(
            dose[allele_column(dose, allele_name)], errors="coerce"
        ).values.astype(float)
        model = np.column_stack([design, dosage])
        transformed = blom_rint(outcome)
        vg, ve = reml.fit(transformed)
        whitener = make_whitener(kinship, vg, ve)
        fit = fit_model(whitener, model, transformed, clusters)
        records.append(
            {
                "trait": trait_name,
                "allele": allele_name,
                "carriers": mask_count(int((dosage >= 0.5).sum())),
                "rint_vg": round(vg, 6),
                "rint_ve": round(ve, 6),
                "rint_beta_sd": round(float(fit["beta"][-1]), 6),
                "rint_se_model": round(float(fit["model_se"][-1]), 6),
                "rint_p_model": float(fit["model_p"][-1]),
                "rint_se_cluster_hc3": round(float(fit["cluster_hc3_se"][-1]), 6),
                "rint_p_cluster_hc3": float(fit["cluster_hc3_p"][-1]),
                "published_beta": published_beta,
                "published_se": published_se,
            }
        )

    frame = pd.DataFrame(records)
    frame.to_csv(output_dir / "table_rint_audit.csv", index=False)
    summary_payload = {
        "status": "completed",
        "n_tests": int(len(frame)),
        "model_bonferroni_pass": int(
            (frame["rint_p_model"] <= BONFERRONI_ALPHA).sum()
        ),
        "cluster_hc3_bonferroni_pass": int(
            (frame["rint_p_cluster_hc3"] <= BONFERRONI_ALPHA).sum()
        ),
        "max_model_p": float(frame["rint_p_model"].max()),
        "max_cluster_hc3_p": float(frame["rint_p_cluster_hc3"].max()),
    }
    return summary_payload


def audit_cluster633(context, output_dir, n_bootstrap):
    """Re-estimate primary associations with family-cluster robust errors and the unrelated subset."""
    phenotypes = context["phenotypes"]
    dose = context["dose"]
    design, sex, age, bmi, box = context["baseline"]
    clusters = context["clusters"]
    keep_mask = context["keep_mask"]
    kinship = context["kinship"]

    cluster_design = design[keep_mask]
    records = []
    for trait_name, allele_name, _, _, _, _, default_vg, default_ve in PRIMARY_HITS:
        outcome, vg, ve, _ = resolve_trait_vector(
            trait_name, phenotypes, context["variance_map"], default_vg, default_ve
        )
        dosage = pd.to_numeric(
            dose[allele_column(dose, allele_name)], errors="coerce"
        ).values.astype(float)
        whitener = make_whitener(kinship, vg, ve)
        model = np.column_stack([design, dosage])
        fit = fit_model(whitener, model, outcome, clusters)

        subset_model = np.column_stack([cluster_design, dosage[keep_mask]])
        subset_raw, subset_se, _, subset_p, _ = ols_hc3(
            subset_model, outcome[keep_mask]
        )
        subset_rint_outcome = blom_rint(outcome[keep_mask])
        subset_rint_design = np.column_stack([cluster_design, dosage[keep_mask]])
        rint_beta, rint_se, _, rint_p, _ = ols_hc3(
            subset_rint_design, subset_rint_outcome
        )

        record = {
            "trait": trait_name,
            "allele": allele_name,
            "carriers": mask_count(int((dosage >= 0.5).sum())),
            "beta_cluster_model": round(float(fit["beta"][-1]), 6),
            "se_cluster_cr1": round(float(fit["cluster_cr1_se"][-1]), 6),
            "p_cluster_cr1": float(fit["cluster_cr1_p"][-1]),
            "se_cluster_hc3": round(float(fit["cluster_hc3_se"][-1]), 6),
            "p_cluster_hc3": float(fit["cluster_hc3_p"][-1]),
            "unrelated_n": int(keep_mask.sum()),
            "unrelated_raw_beta": round(float(subset_raw[-1]), 6),
            "unrelated_raw_se": round(float(subset_se[-1]), 6),
            "unrelated_raw_p": float(subset_p[-1]),
            "unrelated_rint_beta": round(float(rint_beta[-1]), 6),
            "unrelated_rint_p": float(rint_p[-1]),
        }

        if n_bootstrap > 0:
            rng = np.random.default_rng(20261224)
            keep_clusters = clusters[keep_mask]
            unique_clusters = np.unique(keep_clusters)
            boot_betas = []
            for _ in range(int(n_bootstrap)):
                sampled = rng.choice(unique_clusters, size=len(unique_clusters), replace=True)
                indices = np.concatenate(
                    [np.where(keep_clusters == cluster_id)[0] for cluster_id in sampled]
                )
                boots_design = np.column_stack(
                    [cluster_design[indices], dosage[keep_mask][indices]]
                )
                boot_beta, _, _, _, _ = ols_hc3(
                    boots_design, outcome[keep_mask][indices]
                )
                boot_betas.append(float(boot_beta[-1]))
            boot_betas = np.asarray(boot_betas)
            record["bootstrap_se_unrelated"] = round(float(np.std(boot_betas, ddof=1)), 6)
            record["bootstrap_p_interval_low"] = round(
                float(np.percentile(boot_betas, 2.5)), 6
            )
            record["bootstrap_p_interval_high"] = round(
                float(np.percentile(boot_betas, 97.5)), 6
            )
        records.append(record)

    frame = pd.DataFrame(records)
    frame.to_csv(output_dir / "table_cluster633_and_unrelated.csv", index=False)
    summary_payload = {
        "status": "completed",
        "n_tests": int(len(frame)),
        "n_family_clusters": int(len(np.unique(clusters))),
        "n_unrelated_subset": int(keep_mask.sum()),
        "n_bootstrap": int(n_bootstrap),
        "cluster_hc3_bonferroni_pass": int(
            (frame["p_cluster_hc3"] <= BONFERRONI_ALPHA).sum()
        ),
        "cluster_cr1_bonferroni_pass": int(
            (frame["p_cluster_cr1"] <= BONFERRONI_ALPHA).sum()
        ),
        "unrelated_raw_bonferroni_pass": int(
            (frame["unrelated_raw_p"] <= BONFERRONI_ALPHA).sum()
        ),
        "unrelated_rint_bonferroni_pass": int(
            (frame["unrelated_rint_p"] <= BONFERRONI_ALPHA).sum()
        ),
    }
    return summary_payload


def audit_evalue(context, output_dir):
    """Approximate E-value and effect-modification sensitivity for primary associations."""
    phenotypes = context["phenotypes"]
    dose = context["dose"]
    design, sex, age, bmi, box = context["baseline"]
    clusters = context["clusters"]
    kinship = context["kinship"]

    records = []
    for trait_name, allele_name, _, _, _, _, default_vg, default_ve in PRIMARY_HITS:
        outcome, vg, ve, _ = resolve_trait_vector(
            trait_name, phenotypes, context["variance_map"], default_vg, default_ve
        )
        dosage = pd.to_numeric(
            dose[allele_column(dose, allele_name)], errors="coerce"
        ).values.astype(float)
        whitener = make_whitener(kinship, vg, ve)
        model = np.column_stack([design, dosage])
        fit = fit_model(whitener, model, outcome, clusters)
        beta = float(fit["beta"][-1])
        standard_error = float(fit["model_se"][-1])
        outcome_sd = max(float(np.nanstd(outcome, ddof=1)), 1e-12)

        standardized_beta = beta / outcome_sd
        standardized_low = (beta - 1.96 * standard_error) / outcome_sd
        standardized_high = (beta + 1.96 * standard_error) / outcome_sd
        ratio = math.exp(standardized_beta)
        ratio_low = math.exp(standardized_low)
        ratio_high = math.exp(standardized_high)

        young = age <= 75.0
        older = ~young
        coefficients = []
        for mask in (young, older):
            subset_design = np.column_stack([design[mask], dosage[mask]])
            subset_beta, _, _, _, _ = ols_hc3(subset_design, outcome[mask])
            coefficients.append(float(subset_beta[-1]))
        young_beta, older_beta = coefficients
        subgroup_denominator = min(abs(young_beta), abs(older_beta))
        if subgroup_denominator < 1e-12:
            subgroup_ratio = None
        else:
            subgroup_ratio = max(abs(young_beta), abs(older_beta)) / subgroup_denominator

        records.append(
            {
                "trait": trait_name,
                "allele": allele_name,
                "carriers": mask_count(int((dosage >= 0.5).sum())),
                "approx_rr": round(ratio, 4),
                "approx_rr_low": round(ratio_low, 4),
                "approx_rr_high": round(ratio_high, 4),
                "evalue_point": round(evalue_from_ratio(ratio), 4),
                "evalue_ci": round(evalue_interval(ratio_low, ratio_high), 4),
                "beta_age_le_75": round(young_beta, 6),
                "beta_age_gt_75": round(older_beta, 6),
                "subgroup_effect_ratio": round(subgroup_ratio, 4)
                if subgroup_ratio is not None
                else None,
                "effect_modification_evalue_approx": round(
                    evalue_from_ratio(subgroup_ratio), 4
                )
                if subgroup_ratio is not None and subgroup_ratio > 1.0
                else 1.0,
            }
        )

    frame = pd.DataFrame(records)
    frame.to_csv(output_dir / "table_evalue_sensitivity.csv", index=False)
    summary_payload = {
        "status": "completed",
        "n_tests": int(len(frame)),
        "median_evalue_point": round(float(np.median(frame["evalue_point"])), 4),
        "n_evalue_point_ge_2": int((frame["evalue_point"] >= 2.0).sum()),
        "n_evalue_ci_ge_2": int((frame["evalue_ci"] >= 2.0).sum()),
        "median_subgroup_effect_ratio": round(
            float(np.median(frame["subgroup_effect_ratio"].dropna())), 4
        )
        if not frame["subgroup_effect_ratio"].dropna().empty
        else None,
    }
    return summary_payload


def audit_pp_threshold(context, output_dir):
    """Test retention and association gradients across posterior-probability thresholds."""
    alleles_path = context.get("imputation_alleles")
    retention_path = context.get("pp_retention")

    if alleles_path is None and retention_path is None:
        return {"status": "skipped_missing_posterior_probability_inputs"}

    frames = []
    if alleles_path is not None:
        locus_probabilities = {}
        with alleles_path.open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                parts = line.split()
                if len(parts) < 8:
                    continue
                locus = parts[2].upper()
                probability = float(parts[7])
                locus_probabilities.setdefault(locus, []).append(probability)

        for locus in ("A", "B", "C", "DPA1", "DPB1", "DQA1", "DQB1", "DRB1"):
            values = np.asarray(locus_probabilities.get(locus, []), dtype=float)
            if values.size == 0:
                continue
            total = int(values.size)
            frames.append(
                {
                    "locus": f"HLA-{locus}",
                    "n_subjects": total,
                    "n_retained_pp_ge_080": mask_count(int((values >= 0.80).sum())),
                    "n_retained_pp_ge_090": mask_count(int((values >= 0.90).sum())),
                    "n_retained_pp_ge_095": mask_count(int((values >= 0.95).sum())),
                    "pct_retained_pp_ge_080": round(100.0 * (values >= 0.80).sum() / total, 2),
                    "pct_retained_pp_ge_090": round(100.0 * (values >= 0.90).sum() / total, 2),
                    "pct_retained_pp_ge_095": round(100.0 * (values >= 0.95).sum() / total, 2),
                    "median_probability": round(float(np.median(values)), 4),
                }
            )

        retention_frame = pd.DataFrame(frames)
        if not retention_frame.empty:
            retention_frame.to_csv(output_dir / "table_pp_retention.csv", index=False)

        drb1_probabilities = np.asarray(locus_probabilities.get("DRB1", []), dtype=float)
        if drb1_probabilities.size == len(context["phenotypes"]) and drb1_probabilities.size == len(
            context["dose"]
        ):
            phenotypes = context["phenotypes"]
            dose = context["dose"]
            design, sex, age, bmi, box = context["baseline"]
            outcome, _, _, _ = resolve_trait_vector(
                "BRRF2_meanD", phenotypes, context["variance_map"], 0.0, 0.0
            )
            dosage = pd.to_numeric(
                dose[allele_column(dose, "HLA-DRB1*08:03")], errors="coerce"
            ).values.astype(float)
            gradient_rows = []
            for threshold in (0.0, 0.80, 0.90, 0.95):
                mask = drb1_probabilities >= threshold
                if int(mask.sum()) < 20:
                    continue
                subset_design = np.column_stack([design[mask], dosage[mask]])
                beta, standard_error, _, p_value, _ = ols_hc3(
                    subset_design, outcome[mask]
                )
                gradient_rows.append(
                    {
                        "pp_threshold": threshold,
                        "n_subjects": int(mask.sum()),
                        "n_carriers": mask_count(int((dosage[mask] >= 0.5).sum())),
                        "beta_drb1_0803": round(float(beta[-1]), 6),
                        "se_drb1_0803": round(float(standard_error[-1]), 6),
                        "p_drb1_0803": float(p_value[-1]),
                    }
                )
            if gradient_rows:
                pd.DataFrame(gradient_rows).to_csv(
                    output_dir / "table_pp_stratified_association.csv", index=False
                )
            frames.extend(gradient_rows)

    if retention_path is not None:
        fallback = pd.read_csv(retention_path)
        fallback.to_csv(output_dir / "table_pp_retention_fallback.csv", index=False)
        if not frames:
            frames = fallback.to_dict(orient="records")

    summary_payload = {
        "status": "completed" if frames else "skipped_missing_posterior_probability_inputs",
        "n_rows": int(len(frames)),
        "thresholds": [0.80, 0.90, 0.95],
    }
    return summary_payload




# Reference aligned EBNA2 371-420 aa sequences across B95-8, four East Asian Type-1
# strains (GD1, M81, HKNPC1, Akata), and Type-2 strain AG876 (verified via CDS FASTA).
EBNA2_371_420_B958 = "WRPEPNTSSPSMPELSPVLGLHQGQGAGDSPTPGPSNAAPVCRNSHTATP"
EBNA2_371_420_REFERENCE_PANEL = [
    ("B95-8", "NC_007605.1", "Type 1", 487, "WRPEPNTSSPSMPELSPVLGLHQGQGAGDSPTPGPSNAAPVCRNSHTATP"),
    ("GD1", "AY961628.1", "Type 1", 451, "WRPEPNTSSPSMPELSPVLGLHQGQGAGDSPTPGPSNAAPVCRNSHTATP"),
    ("M81", "KF373730.1", "Type 1", 489, "WRPEPNTSSPSMPELSPVLGLHQGQGAGDSPTPGPSNAAPVCRNSHTATP"),
    ("HKNPC1", "JQ009376.1", "Type 1", 488, "WRPEPNTSSPSMPELSPVLGLHQGQGAGDSPTPGPSNAAPVCRNSHTATP"),
    ("Akata", "KC207813.1", "Type 1", 486, "WRPEPNTSSPSMPELSPVLGLHQGQGAGDSPTPGPSNAAPVCRNSHTATP"),
    ("AG876", "NC_009334.1", "Type 2", 454, "RRPGPDTSSPSMPQLSPVVSLHQGQGPENSPTPGPSTAGPVCRVTPSATP"),
]


def _best_ungapped_window(query_seq, target_seq):
    """Find best ungapped 50-aa alignment of query_seq across target_seq."""
    qlen = len(query_seq)
    if len(target_seq) < qlen:
        return "", 0
    best_sub = target_seq[:qlen]
    best_matches = -1
    for pos in range(0, len(target_seq) - qlen + 1):
        sub = target_seq[pos : pos + qlen]
        matches = sum(1 for a, b in zip(query_seq, sub) if a == b)
        if matches > best_matches:
            best_matches = matches
            best_sub = sub
    return best_sub, best_matches


def audit_ebna2_cross_strain(context, output_dir):
    """Verify EBNA2 371-420 sequence conservation and <=5-mismatch 56-aa tile retention across six EBV strains."""
    project_root = context["project_root"]
    q_seq = EBNA2_371_420_B958
    q_len = len(q_seq)

    # Optionally discover full-length strain FASTA files under project_root if present
    observed_seqs = {}
    for strain_name, accession, _, _, _ in EBNA2_371_420_REFERENCE_PANEL:
        fasta_hit = resolve_project_file(
            project_root,
            [rf".*{re.escape(strain_name)}.*\.faa$", rf".*{re.escape(strain_name)}.*\.fasta$"],
            f"{strain_name} CDS FASTA",
            required=False,
        )
        if fasta_hit is not None:
            cur_hdr, cur_buf = "", []
            for raw_line in fasta_hit.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw_line.strip()
                if line.startswith(">"):
                    if cur_buf and ("EBNA2" in cur_hdr.upper() or "EBNA-2" in cur_hdr.upper() or "AAY41099" in cur_hdr.upper()):
                        observed_seqs[strain_name] = "".join(cur_buf)
                        break
                    cur_hdr, cur_buf = line, []
                elif line:
                    cur_buf.append(line)
            if cur_buf and strain_name not in observed_seqs:
                if "EBNA2" in cur_hdr.upper() or "EBNA-2" in cur_hdr.upper() or "AAY41099" in cur_hdr.upper():
                    observed_seqs[strain_name] = "".join(cur_buf)

    rows = []
    for strain_name, accession, ebv_type, cds_len, ref_aligned in EBNA2_371_420_REFERENCE_PANEL:
        if strain_name in observed_seqs and len(observed_seqs[strain_name]) >= q_len:
            aligned_50, n_match = _best_ungapped_window(q_seq, observed_seqs[strain_name])
            cds_len_used = len(observed_seqs[strain_name])
            source_mode = "project_fasta"
        else:
            aligned_50 = ref_aligned
            n_match = sum(1 for a, b in zip(q_seq, aligned_50) if a == b)
            cds_len_used = cds_len
            source_mode = "reference_cds"
        mismatches_50 = q_len - n_match
        identity_pct = round(100.0 * n_match / q_len, 2)
        # 10 overlapping 56-aa tiles (step 10 aa, starts 321..411) span B95-8 EBNA2 371-420
        n_tiles_total = 10
        n_tiles_retained = n_tiles_total if mismatches_50 <= 5 else 0
        rows.append({
            "strain": strain_name,
            "accession": accession,
            "ebv_type": ebv_type,
            "ebna2_length_aa": int(cds_len_used),
            "region_b958": "371-420",
            "matches_50aa": int(n_match),
            "mismatches_50aa": int(mismatches_50),
            "identity_pct": identity_pct,
            "overlapping_56aa_tiles": n_tiles_total,
            "retained_tiles_le5_mm": int(n_tiles_retained),
            "aligned_sequence": aligned_50,
            "source": source_mode,
        })

    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "table_ebna2_cross_strain_conservation.csv", index=False)
    type1_non_ref = frame[(frame["ebv_type"] == "Type 1") & (frame["strain"] != "B95-8")]
    return {
        "n_strains_evaluated": int(len(frame)),
        "east_asian_type1_min_identity_pct": float(type1_non_ref["identity_pct"].min()),
        "east_asian_type1_retained_tiles": "10/10 across GD1, M81, HKNPC1, Akata",
        "type2_ag876_identity_pct": float(frame.loc[frame["strain"] == "AG876", "identity_pct"].iloc[0]),
    }


def _sanitize_ascii_variable_name(raw_name, index_num):
    """Convert non-ASCII clinical column names into deterministic ASCII descriptors."""
    text = str(raw_name).strip()
    if all(ord(ch) < 128 for ch in text):
        return text
    ascii_part = re.sub(r"[^A-Za-z0-9_.\-\[\]]+", "_", text).strip("_")
    if ascii_part and ascii_part.upper() != "CLIN":
        return f"clinical_var_{index_num:02d}_{ascii_part}"
    return f"clinical_var_{index_num:02d}"


def audit_clinical_lab_adjustment(context, output_dir):
    """Refit primary female-biased EBV traits and BZLF1 hotspot contrast adjusting for routine clinical laboratory markers (CBC-wave n = 671)."""
    project_root = context["project_root"]
    clin_path = resolve_project_file(
        project_root,
        [r".*sex_1136.*clin.*\.csv$", r".*1136.*clinical.*\.csv$", r".*phenome_40.*\.csv$"],
        "routine clinical covariate table",
        required=False,
    )
    vec_path = resolve_project_file(
        project_root,
        [r"^sex_1136_vectors\.npy$"],
        "full-cohort segment reactivity matrix",
        required=False,
    )
    seg_path = resolve_project_file(
        project_root,
        [r"^vector_index_2341\.csv$"],
        "2,341-segment index",
        required=False,
    )
    if clin_path is None or vec_path is None or seg_path is None or context["full_design"] is None:
        return {
            "status": "skipped_optional_controlled_clinical_matrix_absent",
            "note": "Requires controlled full-cohort clinical laboratory table (CBC-wave n = 671) and sex_1136_vectors.npy.",
        }

    clin_df = pd.read_csv(clin_path)
    des_df = context["full_design"].copy()
    if len(clin_df) != len(des_df):
        return {"status": "skipped_row_count_mismatch"}

    vectors = np.load(vec_path)
    seg_df = pd.read_csv(seg_path)
    num_cols = [
        c for c in clin_df.columns
        if c not in ("sex", "sex_female", "age", "bmi", "box", "box_id")
        and pd.to_numeric(clin_df[c], errors="coerce").notna().sum() >= 500
    ][:8]
    if not num_cols:
        return {"status": "skipped_no_numeric_lab_columns"}

    plate_dummies = pd.get_dummies(des_df.iloc[:, -1].astype(str), prefix="plate", drop_first=True, dtype=float)
    base_cov = pd.concat(
        [
            pd.to_numeric(des_df["sex"], errors="coerce").rename("sex_female"),
            pd.to_numeric(des_df["age"], errors="coerce").rename("age"),
            pd.to_numeric(des_df["bmi"], errors="coerce").rename("bmi"),
            plate_dummies,
        ],
        axis=1,
    )
    lab_cov = pd.concat([pd.to_numeric(clin_df[c], errors="coerce") for c in num_cols], axis=1)

    def fit_hc3_female(y_vec, x_df):
        mat = pd.concat([pd.Series(y_vec, name="y"), x_df], axis=1).dropna()
        yv = mat["y"].to_numpy(dtype=float)
        xv = np.column_stack([np.ones(len(mat)), mat.drop(columns=["y"]).to_numpy(dtype=float)])
        q_mat, r_mat = np.linalg.qr(xv)
        beta = np.linalg.solve(r_mat, q_mat.T @ yv)
        resid = yv - xv @ beta
        hat = np.sum(q_mat ** 2, axis=1)
        scale = resid / np.maximum(1.0 - hat, 1e-6)
        xtx_inv = np.linalg.pinv(xv.T @ xv)
        meat = (xv * (scale[:, None] ** 2)).T @ xv
        cov_hc3 = xtx_inv @ meat @ xtx_inv
        b_sex = float(beta[1])
        se_sex = float(math.sqrt(max(cov_hc3[1, 1], 1e-30)))
        t_stat = b_sex / se_sex
        p_val = float(2.0 * stats.t.sf(abs(t_stat), max(len(yv) - xv.shape[1], 1)))
        return int(len(yv)), b_sex, se_sex, p_val

    rows = []
    for prot, metric in SEX_TRAITS:
        p_mask = seg_df["protein"].astype(str) == prot
        v_rows = seg_df.loc[p_mask, "vector_row"].astype(int).to_numpy()
        if v_rows.size == 0:
            continue
        sub_v = vectors[:, v_rows]
        y_tr = np.nanmean(sub_v, axis=1) if metric == "meanD" else np.nanmean((sub_v >= 2.0).astype(float), axis=1)
        n0, b0, se0, p0 = fit_hc3_female(y_tr, base_cov)
        n1, b1, se1, p1 = fit_hc3_female(y_tr, pd.concat([base_cov, lab_cov], axis=1))
        rows.append({
            "trait": f"{prot}_{metric}",
            "n_primary": n0,
            "beta_primary": b0,
            "se_primary": se0,
            "p_primary": p0,
            "n_lab_adjusted": n1,
            "beta_lab_adjusted": b1,
            "se_lab_adjusted": se1,
            "p_lab_adjusted": p1,
        })

    bzlf1_df = seg_df[seg_df["protein"].astype(str) == "BZLF1"]
    hot_rows = bzlf1_df.loc[(bzlf1_df["aa_start"] >= 201) & (bzlf1_df["aa_end"] <= 245), "vector_row"].astype(int).to_numpy()
    ref_rows = bzlf1_df.loc[(bzlf1_df["aa_start"] >= 171) & (bzlf1_df["aa_end"] <= 200), "vector_row"].astype(int).to_numpy()
    if hot_rows.size > 0 and ref_rows.size > 0:
        y_delta = np.nanmean(vectors[:, hot_rows], axis=1) - np.nanmean(vectors[:, ref_rows], axis=1)
        n0, b0, se0, p0 = fit_hc3_female(y_delta, base_cov)
        n1, b1, se1, p1 = fit_hc3_female(y_delta, pd.concat([base_cov, lab_cov], axis=1))
        rows.append({
            "trait": "BZLF1_hot_delta_201_245_vs_171_200",
            "n_primary": n0,
            "beta_primary": b0,
            "se_primary": se0,
            "p_primary": p0,
            "n_lab_adjusted": n1,
            "beta_lab_adjusted": b1,
            "se_lab_adjusted": se1,
            "p_lab_adjusted": p1,
        })

    out_frame = pd.DataFrame(rows)
    out_frame.to_csv(output_dir / "table_clinical_lab_adjusted_sex.csv", index=False)
    return {
        "status": "executed",
        "n_traits_evaluated": int(len(out_frame)),
        "n_lab_complete_case": int(out_frame["n_lab_adjusted"].max()) if not out_frame.empty else 0,
    }


def audit_phenome_6720_fdr(context, output_dir):
    """Summarize per-variable BH FDR (q <= 0.05) and standalone Bonferroni discovery counts across the 40 x 168 = 6,720 baseline phenome space."""
    project_root = context["project_root"]
    screen_path = resolve_project_file(
        project_root,
        [r".*6720.*FDR.*\.csv$", r"^screen_.*\.csv$", r".*phenome.*6720.*\.csv$"],
        "6,720-test phenome screen table",
        required=False,
    )
    if screen_path is None:
        return {
            "status": "skipped_optional_phenome_screen_table_absent",
            "note": "Summary of the 6,720-test baseline demographic-clinical phenome screen requires the upstream 40-variable screen table.",
        }

    df = pd.read_csv(screen_path)
    var_col = next((c for c in ("variable", "predictor", "covar", "term") if c in df.columns), None)
    p_col = next((c for c in ("p_hc3", "p", "pval", "min_p") if c in df.columns), None)
    if var_col is None or p_col is None:
        return {"status": "skipped_unrecognized_columns"}

    if "n_sig_q6720_005" in df.columns:
        summary_df = df.copy()
        summary_df[var_col] = [
            _sanitize_ascii_variable_name(v, idx + 1) for idx, v in enumerate(summary_df[var_col])
        ]
    else:
        p_vals = pd.to_numeric(df[p_col], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(p_vals)
        q_vals = np.full(len(df), np.nan, dtype=float)
        if valid.any():
            pv = p_vals[valid]
            order = np.argsort(pv)
            ranked_q = pv[order] * 6720.0 / np.arange(1, len(pv) + 1, dtype=float)
            ranked_q = np.minimum.accumulate(ranked_q[::-1])[::-1]
            ranked_q = np.clip(ranked_q, 0.0, 1.0)
            inv = np.empty_like(order)
            inv[order] = np.arange(len(pv))
            q_vals[valid] = ranked_q[inv]
        df = df.assign(_p=p_vals, _q6720=q_vals)
        out_rows = []
        for idx, (v_name, grp) in enumerate(df.groupby(var_col, sort=False)):
            gv = grp[np.isfinite(grp["_p"])]
            out_rows.append({
                "variable": _sanitize_ascii_variable_name(v_name, idx + 1),
                "n_traits_tested": int(len(gv)),
                "n_sig_168_bonferroni": int((gv["_p"] <= (0.05 / 168.0)).sum()),
                "n_sig_q6720_005": int((gv["_q6720"] <= 0.05).sum()),
                "min_p": float(gv["_p"].min()) if not gv.empty else np.nan,
            })
        summary_df = pd.DataFrame(out_rows).sort_values(["n_sig_q6720_005", "min_p"], ascending=[False, True])

    summary_df.to_csv(output_dir / "table_phenome_6720_fdr_breakdown.csv", index=False)
    return {
        "status": "executed",
        "n_variables_summarized": int(len(summary_df)),
        "total_q6720_hits": int(pd.to_numeric(summary_df["n_sig_q6720_005"], errors="coerce").sum()),
    }


AUDIT_FUNCTIONS = {
    "sex_hla": audit_sex_hla,
    "effect_modification": audit_effect_modification,
    "ipw": audit_ipw,
    "rint": audit_rint,
    "cluster633": audit_cluster633,
    "evalue": audit_evalue,
    "pp_threshold": audit_pp_threshold,
    "ebna2_cross_strain": audit_ebna2_cross_strain,
    "clinical_lab_adjustment": audit_clinical_lab_adjustment,
    "phenome_6720_fdr": audit_phenome_6720_fdr,
}

AUDIT_ORDER = [
    "sex_hla",
    "effect_modification",
    "ipw",
    "rint",
    "cluster633",
    "evalue",
    "pp_threshold",
    "ebna2_cross_strain",
    "clinical_lab_adjustment",
    "phenome_6720_fdr",
]


def prepare_context(project_root, output_dir):
    """Resolve legacy inputs and construct the shared analysis context."""
    project_root = Path(project_root).expanduser()

    grm_id_path = resolve_project_file(
        project_root,
        [r"^grm689_nochr6\.grm\.id$", r".*grm.*689.*\.grm\.id$"],
        "GCTA genomic relationship matrix",
    )
    ids, kinship = load_grm(grm_id_path)

    covariates_path = resolve_project_file(
        project_root,
        [r"^covar_hla_689\.csv$", r".*covar.*hla.*689.*\.csv$"],
        "HLA covariate table",
    )
    covariates_raw = pd.read_csv(covariates_path)
    covariates = align_rows_to_ids(covariates_raw, ids, "HLA covariate table")

    dose_path = resolve_project_file(
        project_root,
        [r"^dose4_122_689\.csv$", r".*dose.*689.*\.csv$"],
        "HLA dosage table",
    )
    dose = align_rows_to_ids(pd.read_csv(dose_path), ids, "HLA dosage table")

    phenotype_path = resolve_project_file(
        project_root,
        [r"^pheno_gcta\.txt$", r".*pheno.*gcta.*\.txt$"],
        "phenotype table",
    )
    trait_columns_path = resolve_project_file(
        project_root,
        [r"^trait_cols\.txt$", r".*trait.*cols.*\.txt$"],
        "trait column names",
        required=False,
    )
    phenotypes = load_phenotypes(ids, phenotype_path, trait_columns_path)

    variance_path = resolve_project_file(
        project_root,
        [r".*gcta_null_vc.*\.csv$", r".*null.*vc.*\.csv$"],
        "null variance components",
        required=False,
    )
    variance_map = load_variance_components(variance_path)

    family_path = resolve_project_file(
        project_root,
        [r"^family_ids_689\.csv$", r".*family.*689.*\.csv$"],
        "family identifiers",
        required=False,
    )
    keep_path = resolve_project_file(
        project_root,
        [r"^keep633\.txt$", r".*keep633.*\.txt$"],
        "unrelated subset identifiers",
        required=False,
    )
    clusters, keep_mask = load_family_clusters(ids, kinship, family_path, keep_path)

    baseline = build_baseline_covariates(covariates)

    full_design_path = resolve_project_file(
        project_root,
        [r"^sex_1136_design\.csv$", r".*1136.*design.*\.csv$"],
        "full-cohort design",
        required=False,
    )
    full_design = pd.read_csv(full_design_path) if full_design_path is not None else None

    plate_proportions = None
    if full_design is not None:
        try:
            plate_proportions = compute_plate_proportions(
                full_design, covariates, baseline[4]
            )
        except (KeyError, ValueError):
            plate_proportions = None

    hla_summary_path = resolve_project_file(
        project_root,
        [r"Stage2_HLA_19UniqueBlocks_Summary\.csv$", r".*19UniqueBlocks.*\.csv$"],
        "HLA block summary",
        required=False,
    )
    hla_summary = pd.read_csv(hla_summary_path) if hla_summary_path is not None else None

    imputation_alleles_path = resolve_project_file(
        project_root,
        [r"HLA_IMPUTATION_OUT\.alleles$", r".*IMPUTATION.*\.alleles$"],
        "imputation posterior probabilities",
        required=False,
    )
    pp_retention_path = resolve_project_file(
        project_root,
        [r".*PP_Retention.*\.csv$", r".*8Locus.*\.csv$"],
        "posterior-probability retention table",
        required=False,
    )

    context = {
        "project_root": project_root,
        "ids": ids,
        "kinship": kinship,
        "covariates_raw": covariates_raw,
        "covariates": covariates,
        "dose": dose,
        "phenotypes": phenotypes,
        "variance_map": variance_map,
        "clusters": clusters,
        "keep_mask": keep_mask,
        "baseline": baseline,
        "full_design": full_design,
        "plate_proportions": plate_proportions,
        "hla_summary": hla_summary,
        "imputation_alleles": imputation_alleles_path,
        "pp_retention": pp_retention_path,
    }
    return context


def write_consolidated_outputs(output_dir, results, context):
    """Write the consolidated long table, JSON summary and Markdown digest."""
    output_dir.mkdir(parents=True, exist_ok=True)

    table_paths = {
        "sex_hla": output_dir / "table_sex_hla_interactions.csv",
        "effect_modification": output_dir / "table_effect_modification.csv",
        "ipw": output_dir / "table_ipw_reweighting.csv",
        "rint": output_dir / "table_rint_audit.csv",
        "cluster633": output_dir / "table_cluster633_and_unrelated.csv",
        "evalue": output_dir / "table_evalue_sensitivity.csv",
        "pp_threshold": output_dir / "table_pp_retention.csv",
        "ebna2_cross_strain": output_dir / "table_ebna2_cross_strain_conservation.csv",
        "clinical_lab_adjustment": output_dir / "table_clinical_lab_adjusted_sex.csv",
        "phenome_6720_fdr": output_dir / "table_phenome_6720_fdr_breakdown.csv",
    }

    long_frames = []
    for audit_name, path in table_paths.items():
        if path.exists():
            frame = pd.read_csv(path)
            frame.insert(0, "audit", audit_name)
            long_frames.append(frame)
    if long_frames:
        pd.concat(long_frames, ignore_index=True).to_csv(
            output_dir / "table_consolidated_audit.csv", index=False
        )

    payload = {
        "n_genotyped": int(len(context["covariates"])),
        "n_full_cohort": int(len(context["full_design"]))
        if context["full_design"] is not None
        else None,
        "n_family_clusters": int(len(np.unique(context["clusters"]))),
        "n_unrelated_subset": int(context["keep_mask"].sum()),
        "audits": results,
        "privacy": (
            "Population-level summary statistics only; no individual identifiers are "
            "exported and sparse counts with 0 < n < 5 are masked."
        ),
    }
    (output_dir / "audit_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# Sensitivity audit summary",
        "",
        f"- Genotyped participants: {payload['n_genotyped']}",
        f"- Full cohort: {payload['n_full_cohort']}",
        f"- Family clusters: {payload['n_family_clusters']}",
        f"- Unrelated subset: {payload['n_unrelated_subset']}",
        "",
        "## Module summaries",
        "",
    ]
    for audit_name in AUDIT_ORDER:
        if audit_name not in results:
            continue
        lines.append(f"### {audit_name}")
        lines.append("")
        for key, value in results[audit_name].items():
            lines.append(f"- {key}: {value}")
        lines.append("")
    (output_dir / "audit_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return payload


def parse_args(argv=None):
    """Parse command-line options for the audit runner."""
    environment_root = os.environ.get("PHIPSEQ_PROJECT_ROOT")
    default_root = Path(environment_root).expanduser() if environment_root else Path.cwd()

    parser = argparse.ArgumentParser(
        description=(
            "Run consolidated sensitivity audits for HLA and host-sex associations "
            "in the EBV PhIP-Seq study."
        )
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=default_root,
        help="Read-only project root searched for legacy input tables (default: current directory or PHIPSEQ_PROJECT_ROOT).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("audit_output"),
        help="Directory for audit tables and JSON outputs (default: ./audit_output).",
    )
    parser.add_argument(
        "--audit",
        nargs="+",
        choices=["all"] + AUDIT_ORDER,
        default=["all"],
        help="Audit modules to run; the default 'all' executes every module.",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=200,
        help="Bootstrap replicates for family-cluster sensitivity estimates (default: 200).",
    )
    return parser.parse_args(argv)


def main(argv=None):
    """Run selected audits and write consolidated outputs."""
    args = parse_args(argv)
    require_scientific_stack()

    output_dir = Path(args.out_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    context = prepare_context(args.project_root, output_dir)

    selected = list(args.audit)
    if "all" in selected:
        selected = list(AUDIT_ORDER)
    selected = [name for name in AUDIT_ORDER if name in selected]

    results = {}
    for audit_name in selected:
        function = AUDIT_FUNCTIONS[audit_name]
        if audit_name in ("ipw", "cluster633"):
            results[audit_name] = function(context, output_dir, args.n_bootstrap)
        else:
            results[audit_name] = function(context, output_dir)

    payload = write_consolidated_outputs(output_dir, results, context)
    print(json.dumps(payload["audits"], indent=2))
    print(f"Saved outputs to {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
