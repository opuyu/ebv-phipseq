#!/usr/bin/env python3
"""Host-sex by HLA interaction testing, minimum detectable effects, and sensitivity.

The script has three parts:

1. BKRF4 biallelic joint conditional mixed model for HLA-DRB1*04:06 and
   HLA-DRB1*15:01, with paired-diplotype family-synchronized permutations for the
   anti-correlated segment profile and a delete-one-family jackknife interval.
2. A full cross-grid of sex-associated whole-protein phenotypes against advancing
   four-digit HLA alleles, using a whitened mixed-model interaction test and
   80%-power minimum detectable effects (nominal and Bonferroni thresholds).
3. Optional sensitivity reruns on the KING-unrelated subset and on participants
   passing a HLA imputation posterior-probability threshold.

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

LOGGER = logging.getLogger("sex_hla_interaction")

DEFAULT_SEX_TRAITS = [
    ("BZLF1", "fracD2"), ("BZLF1", "meanD"), ("EBNA2", "fracD2"),
    ("BLRF2", "meanD"), ("EBNA2", "meanD"), ("BPLF1", "fracD2"),
    ("BKRF4", "fracD2"), ("BMRF1", "fracD2"), ("BSLF2/BMLF1", "fracD2"),
    ("BSLF2/BMLF1", "meanD"), ("BLRF2", "fracD2"),
]
DEFAULT_CONTRAST = (("DRB1_0406", "DRB1_1501"),)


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


def family_permutations(families: np.ndarray, n: int, n_perm: int,
                        rng: np.random.Generator) -> np.ndarray:
    series = pd.Series(np.asarray(families).astype(str))
    groups = {key: np.asarray(values, dtype=np.int32)
              for key, values in series.groupby(series, sort=False).groups.items()}
    buckets: Dict[int, List[np.ndarray]] = {}
    singletons = []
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


def protein_score(vectors: np.ndarray, indices: np.ndarray, metric: str) -> np.ndarray:
    transformed = outcome(vectors[:, indices], metric)
    observed = ~np.isnan(transformed)
    counts = observed.sum(axis=1)
    result = np.full(transformed.shape[0], np.nan)
    ok = counts > 0
    result[ok] = np.nansum(transformed[ok], axis=1) / counts[ok]
    return result


def load_cohort(project_root: str):
    matrix_path = resolve_input(project_root, ["*segment_matrix*.tsv", "*D_matrix_2341*.tsv", "*dedup*.tsv"],
                                "segment matrix")
    traits_path = resolve_input(project_root, ["*traits*dedup*.csv", "*traits*.csv"], "trait table")
    grm_prefix = resolve_input(project_root, ["*nochr6.grm.bin", "*nochr6.grm.gz"], "GRM prefix")
    if grm_prefix.suffix in (".bin", ".gz"):
        grm_prefix = grm_prefix.with_suffix("").with_suffix("") if grm_prefix.suffix == ".gz" else grm_prefix.with_suffix("")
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
    return trait_matrix[order, :], id_frame, traits


def sex_by_allele_interaction(y: np.ndarray, xa: np.ndarray, sex: np.ndarray,
                              design: np.ndarray, grm: np.ndarray,
                              fixed: Optional[Tuple[float, float]],
                              alpha_for_mde: float) -> Optional[Dict[str, float]]:
    """Whitened mixed-model interaction test with residualized product term."""
    valid = np.isfinite(y) & np.isfinite(xa) & np.all(np.isfinite(design), axis=1)
    if int(valid.sum()) < 20:
        return None
    yv = y[valid]
    xv = xa[valid]
    sexv = sex[valid]
    design_v = design[valid]
    grm_v = grm[np.ix_(valid, valid)]
    w, eigenvalues, rank_z = build_null_spectral_basis(design_v, grm_v)
    if fixed is None:
        sg2, se2 = fit_reml(w.T @ yv, eigenvalues)
    else:
        sg2, se2 = fixed
    scale = np.sqrt(1.0 / np.maximum(sg2 * eigenvalues + se2, 1e-12))
    yw = scale * (w.T @ yv)
    x_main = scale * (w.T @ xv)
    x_int = scale * (w.T @ ((sexv - sexv.mean()) * (xv - xv.mean())))
    xw = np.column_stack([x_main, x_int])
    covariance = la.pinv(xw.T @ xw, rcond=1e-10)
    beta = covariance @ (xw.T @ yw)
    se_int = math.sqrt(max(float(covariance[1, 1]), 1e-24))
    t_value = float(beta[1] / se_int)
    p_value = float(2.0 * st.norm.sf(abs(t_value)))
    mde_80 = 2.8016 * se_int
    mde_adjusted = (st.norm.isf(alpha_for_mde / 2.0) + 0.8416) * se_int
    return {"beta_int": float(beta[1]), "se_int": se_int, "p_int": p_value,
            "mde80": mde_80, "mde80_adjusted": mde_adjusted, "n": int(valid.sum())}


def fit_bkrf4_pair(vectors: np.ndarray, indices: np.ndarray, allele_pos: np.ndarray,
                   allele_neg: np.ndarray, covar: pd.DataFrame, grm: np.ndarray,
                   families: np.ndarray, metric: str, n_pair_perm: int, seed: int):
    raw = np.asarray(vectors[:, indices], dtype=np.float64)
    observed_all = ~np.isnan(raw)
    valid = (np.sum(observed_all, axis=1) > 0) & np.isfinite(allele_pos) & np.isfinite(allele_neg)
    subject = np.where(valid)[0]
    data = outcome(raw[subject], metric)
    observed = ~np.isnan(data)
    a_pos = np.asarray(allele_pos, dtype=np.float64)[subject]
    a_neg = np.asarray(allele_neg, dtype=np.float64)[subject]
    pair = np.column_stack([a_pos, a_neg])
    grm_sub = grm[np.ix_(subject, subject)]
    cov_sub = covar.iloc[subject].reset_index(drop=True)
    family = np.asarray(families)[subject]
    n, g = data.shape
    design = build_design(cov_sub)
    sex = cov_sub["sex"].to_numpy(dtype=np.float64)
    w_full, eigenvalues, rank_z = build_null_spectral_basis(design, grm_sub)
    design_no_sex = np.delete(design, 1, axis=1)
    w_nosex, lambda_nosex, _ = build_null_spectral_basis(design_no_sex, grm_sub)
    w_cond, lambda_cond, _ = build_null_spectral_basis(np.column_stack([design_no_sex, pair]), grm_sub)
    w_int, lambda_int, _ = build_null_spectral_basis(np.column_stack([design, pair]), grm_sub)

    beta_pos = np.zeros(g)
    beta_neg = np.zeros(g)
    se_pos = np.zeros(g)
    se_neg = np.zeros(g)
    p_pos = np.ones(g)
    p_neg = np.ones(g)
    is_constant = np.zeros(g, dtype=bool)
    inv_store = np.zeros((eigenvalues.size, g))
    yw_store = np.zeros((eigenvalues.size, g))
    filled = np.where(observed, data, np.nanmean(data, axis=0)[None, :])
    sex_unadjusted = np.zeros(g)
    sex_adjusted = np.zeros(g)
    interaction_pos = np.ones(g)
    interaction_neg = np.ones(g)

    for column in range(g):
        mask = observed[:, column]
        y = data[mask, column]
        if y.size <= design.shape[1] + 4 or float(np.std(y)) < 1e-12:
            is_constant[column] = True
            continue
        wg, lamp = (w_full, eigenvalues) if np.all(mask) else build_null_spectral_basis(
            design[mask], grm_sub[np.ix_(mask, mask)])[:2]
        yw = wg.T @ y
        aw = wg.T @ pair[mask]
        sg2, se2 = fit_reml(yw, lamp)
        inv_d = 1.0 / np.maximum(sg2 * lamp + se2, 1e-12)
        gram = (aw.T * inv_d) @ aw
        gram_inv = la.pinv(gram, rcond=1e-10)
        coefficients = gram_inv @ ((aw.T * inv_d) @ yw)
        beta_pos[column], beta_neg[column] = float(coefficients[0]), float(coefficients[1])
        se_pos[column] = float(np.sqrt(max(gram_inv[0, 0], 1e-18)))
        se_neg[column] = float(np.sqrt(max(gram_inv[1, 1], 1e-18)))
        p_pos[column] = float(st.chi2.sf((beta_pos[column] / se_pos[column]) ** 2, 1))
        p_neg[column] = float(st.chi2.sf((beta_neg[column] / se_neg[column]) ** 2, 1))

        yw_full = w_full.T @ filled[:, column]
        sg2_full, se2_full = (sg2, se2) if np.all(mask) else fit_reml(yw_full, eigenvalues)
        inv_full = 1.0 / np.maximum(sg2_full * eigenvalues + se2_full, 1e-12)
        inv_store[:, column] = inv_full
        yw_store[:, column] = yw_full * inv_full

        if np.all(mask):
            sex_unadjusted[column] = mlma_single(y, sex, w_nosex, lambda_nosex)[0]
            sex_adjusted[column] = mlma_single(y, sex, w_cond, lambda_cond)[0]
            interaction_pos[column] = mlma_single(y, sex * a_pos, w_int, lambda_int)[3]
            interaction_neg[column] = mlma_single(y, sex * a_neg, w_int, lambda_int)[3]

    active = ~is_constant
    n_active = int(active.sum())
    r_observed = r_low = r_high = p_perm = np.nan
    if n_active >= 3:
        r_observed = float(np.corrcoef(beta_pos[active], beta_neg[active])[0, 1])
        permutations = family_permutations(family, n, n_pair_perm, np.random.default_rng(seed))
        inv_active = inv_store[:, active]
        yw_active = yw_store[:, active]
        null_r = np.zeros(n_pair_perm)
        for row in range(n_pair_perm):
            permuted = permutations[row]
            a1_w = w_full.T @ a_pos[permuted]
            a2_w = w_full.T @ a_neg[permuted]
            g11 = (a1_w ** 2) @ inv_active
            g12 = (a1_w * a2_w) @ inv_active
            g22 = (a2_w ** 2) @ inv_active
            rhs1 = a1_w @ yw_active
            rhs2 = a2_w @ yw_active
            determinant = np.maximum(g11 * g22 - g12 ** 2, 1e-18)
            b1 = (g22 * rhs1 - g12 * rhs2) / determinant
            b2 = (-g12 * rhs1 + g11 * rhs2) / determinant
            if np.std(b1) > 1e-12 and np.std(b2) > 1e-12:
                null_r[row] = float(np.corrcoef(b1, b2)[0, 1])
        p_perm = float((np.sum(null_r <= r_observed) + 1.0) / (n_pair_perm + 1.0))

        q_z = la.orth(design, rcond=1e-10)
        pair_perp = pair - q_z @ (q_z.T @ pair)
        y_perp = filled[:, active] - q_z @ (q_z.T @ filled[:, active])
        total_aa = pair_perp.T @ pair_perp
        total_ay = pair_perp.T @ y_perp
        jackknife = []
        for family_name in np.unique(family):
            member = family == family_name
            sub_aa = total_aa - pair_perp[member].T @ pair_perp[member]
            sub_ay = total_ay - pair_perp[member].T @ y_perp[member]
            coefficients = la.pinv(sub_aa, rcond=1e-10) @ sub_ay
            if np.std(coefficients[0]) > 1e-12 and np.std(coefficients[1]) > 1e-12:
                jackknife.append(float(np.corrcoef(coefficients[0], coefficients[1])[0, 1]))
        if len(jackknife) >= 5:
            z_observed = np.arctanh(np.clip(r_observed, -0.9999, 0.9999))
            z_jack = np.arctanh(np.clip(np.asarray(jackknife), -0.9999, 0.9999))
            m = z_jack.size
            se_z = math.sqrt(((m - 1.0) / m) * np.sum((z_jack - np.mean(z_jack)) ** 2))
            r_low = float(np.tanh(z_observed - 1.959964 * se_z))
            r_high = float(np.tanh(z_observed + 1.959964 * se_z))

    table = pd.DataFrame({
        "segment_index": np.arange(g),
        "beta_positive_allele": beta_pos,
        "se_positive_allele": se_pos,
        "p_positive_allele": p_pos,
        "beta_negative_allele": beta_neg,
        "se_negative_allele": se_neg,
        "p_negative_allele": p_neg,
        "beta_sex_unadjusted": sex_unadjusted,
        "beta_sex_hla_adjusted": sex_adjusted,
        "exploratory_p_sex_x_positive": interaction_pos,
        "exploratory_p_sex_x_negative": interaction_neg,
    })
    summary = {
        "metric": metric,
        "n_subjects": n,
        "n_segments": g,
        "n_active_segments": n_active,
        "r_profile": r_observed,
        "r_profile_jackknife_low": r_low,
        "r_profile_jackknife_high": r_high,
        "p_perm_profile_opposition": p_perm,
    }
    return table, summary


def mlma_single(y: np.ndarray, a: np.ndarray, w: np.ndarray,
                eigenvalues: np.ndarray, fixed: Optional[Tuple[float, float]] = None):
    yw = w.T @ y
    aw = w.T @ a
    if fixed is None:
        sg2, se2 = fit_reml(yw, eigenvalues)
    else:
        sg2, se2 = fixed
    inv_d = 1.0 / np.maximum(sg2 * eigenvalues + se2, 1e-12)
    denominator = float(np.sum((aw ** 2) * inv_d))
    if denominator <= 1e-15:
        return 0.0, np.nan, 0.0, 1.0
    beta = float(np.sum(aw * yw * inv_d)) / denominator
    se = 1.0 / math.sqrt(denominator)
    z = beta / se
    return beta, se, z, float(st.chi2.sf(z * z, 1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=os.environ.get("PHIPSEQ_PROJECT_ROOT", str(Path.cwd())))
    parser.add_argument("--out-dir", default=str(Path.cwd() / "sex_hla_interaction"))
    parser.add_argument("--n-pair-perm", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--sensitivity", choices=("none", "unrelated", "pp080"), default="none")
    parser.add_argument("--keep-file", default=None)
    parser.add_argument("--alleles-file", default=None)
    parser.add_argument("--pp-threshold", type=float, default=0.80)
    parser.add_argument("--cross-grid", action="store_true", default=True)
    parser.add_argument("--no-cross-grid", dest="cross_grid", action="store_false")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vectors, grm_ids, traits_frame = load_cohort(args.project_root)
    covar_path = resolve_input(args.project_root, ["*covar_hla*.csv", "*covar*689*.csv"], "HLA covariate table")
    dose_path = resolve_input(args.project_root, ["*dose4*.csv", "*dose*.csv"], "HLA dosage table")
    family_path = resolve_input(args.project_root, ["*family*.csv", "*kinship*.csv"], "family cluster table")
    covar = pd.read_csv(covar_path)
    dose = pd.read_csv(dose_path)
    families = pd.read_csv(family_path)["family_id"].astype(str).to_numpy()
    prefix = resolve_input(args.project_root, ["*nochr6.grm.bin", "*nochr6.grm.gz"], "GRM prefix")
    if prefix.suffix == ".gz":
        prefix = prefix.with_suffix("").with_suffix("")
    elif prefix.suffix == ".bin":
        prefix = prefix.with_suffix("")
    _, grm = load_gcta_grm(prefix)

    index_path = resolve_input(args.project_root, ["*vector_index*.csv", "*segments_index*.csv"], "segment index")
    index_frame = pd.read_csv(index_path)

    if args.sensitivity != "none":
        if args.sensitivity == "unrelated":
            keep_path = Path(args.keep_file) if args.keep_file else resolve_input(
                args.project_root, ["*keep*.txt", "*unrelated*.txt"], "unrelated subject list")
            keep = set(keep_path.read_text().split())
            mask = grm_ids["FID"].astype(str).isin(keep).to_numpy()
        else:
            alleles_path = Path(args.alleles_file) if args.alleles_file else resolve_input(
                args.project_root, ["*.alleles", "*HLA_IMPUTATION*.alleles"], "HLA posterior table")
            posterior = {}
            for line in alleles_path.read_text(errors="ignore").splitlines():
                fields = line.split()
                if len(fields) >= 8:
                    posterior[fields[1]] = float(fields[7])
            probability = np.array([posterior.get(fid, posterior.get(str(fid).replace(".CEL", ""), np.nan))
                                   for fid in grm_ids["FID"].astype(str)],
                                   dtype=np.float64)
            mask = np.isfinite(probability) & (probability >= args.pp_threshold)
        subject = np.where(mask)[0]
        vectors = vectors[subject, :]
        covar = covar.iloc[subject].reset_index(drop=True)
        dose = dose.iloc[subject].reset_index(drop=True)
        families = families[subject]
        grm = grm[np.ix_(subject, subject)]
        LOGGER.info("Sensitivity subset retained %d participants", len(subject))

    sex = covar["sex"].to_numpy(dtype=np.float64)
    design = build_design(covar)

    # Part 1: BKRF4 biallelic joint model
    bkrf4_positions = np.where(index_frame["protein"].astype(str).to_numpy() == "BKRF4")[0]
    if bkrf4_positions.size and all(a in dose.columns for a in ("DRB1_0406", "DRB1_1501")):
        pos_dosage = dose["DRB1_0406"].to_numpy(dtype=np.float64)
        neg_dosage = dose["DRB1_1501"].to_numpy(dtype=np.float64)
        for metric in ("fracD2", "meanD"):
            table, summary = fit_bkrf4_pair(vectors, bkrf4_positions, pos_dosage, neg_dosage,
                                            covar, grm, families, metric, args.n_pair_perm, args.seed)
            table.insert(0, "metric", metric)
            table.to_csv(out_dir / ("bkrf4_joint_%s_vectors.csv" % metric), index=False)
            summary.update({"positive_allele": "DRB1_0406", "negative_allele": "DRB1_1501"})
            pd.DataFrame([summary]).to_csv(out_dir / ("bkrf4_joint_%s_summary.csv" % metric), index=False)

    if not args.cross_grid:
        return

    summary_path = resolve_input(args.project_root, ["*HLA_19UniqueBlocks_Summary*.csv",
                                                    "*HLA*Summary*.csv"], "HLA block summary")
    hla_summary = pd.read_csv(summary_path)
    lead_alleles = sorted(set(hla_summary["allele"].astype(str)))
    sex_traits = DEFAULT_SEX_TRAITS

    rows: List[Dict[str, object]] = []
    alpha_grid = 0.05 / max(len(sex_traits) * len(lead_alleles), 1)
    for protein, metric in sex_traits:
        positions = np.where(index_frame["protein"].astype(str).to_numpy() == protein)[0]
        if positions.size == 0:
            continue
        y = protein_score(vectors, positions, metric)
        for allele in lead_alleles:
            if allele not in dose.columns:
                continue
            result = sex_by_allele_interaction(y, dose[allele].to_numpy(dtype=np.float64),
                                               sex, design, grm, None, alpha_grid)
            if result is None:
                continue
            rows.append({
                "protein": protein,
                "metric": metric,
                "allele": allele,
                "n": result["n"],
                "beta_interaction": result["beta_int"],
                "se_interaction": result["se_int"],
                "p_interaction": result["p_int"],
                "mde80_nominal": result["mde80"],
                "mde80_bonferroni": result["mde80_adjusted"],
            })

    grid = pd.DataFrame(rows)
    if not grid.empty:
        pvalues = grid["p_interaction"].to_numpy()
        order = np.argsort(pvalues)
        ranked = pvalues[order]
        adjusted = np.empty_like(pvalues)
        adjusted[order] = np.clip(np.minimum.accumulate((ranked * len(pvalues) / np.arange(1, len(pvalues) + 1))[::-1])[::-1], 0, 1)
        grid["q_bh"] = adjusted
        grid["bonferroni"] = np.minimum(1.0, pvalues * len(pvalues))
        grid.to_csv(out_dir / "sex_hla_cross_grid.csv", index=False)
        LOGGER.info("Wrote cross-grid with %d interaction tests", len(grid))

    summary = {
        "n_tests": int(len(grid)) if not grid.empty else 0,
        "n_nominal_p_lt_005": int(np.sum(grid["p_interaction"] < 0.05)) if not grid.empty else 0,
        "n_bh_significant": int(np.sum(grid["q_bh"] <= 0.05)) if not grid.empty else 0,
        "min_p": float(grid["p_interaction"].min()) if not grid.empty else None,
    }
    pd.DataFrame([summary]).to_csv(out_dir / "sex_hla_cross_grid_summary.csv", index=False)


if __name__ == "__main__":
    main()
