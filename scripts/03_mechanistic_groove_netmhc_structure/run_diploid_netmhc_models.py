#!/usr/bin/env python3
"""Full-diploid NetMHC presentation models, meta-regression, and spatial concordance.

The script models in silico HLA presentation of EBV peptides at three scales:
whole protein, the strict peak segment, and a local domain window of +/-25 aa.
Subject-level presentation scores are built from both diploid HLA copies and are
tested against reactivity in a mixed linear model, unconditionally and after
controlling for the lead allele.  A precision-weighted meta-regression relates
allele-level effects to predicted presentation rank, and a circular-shift
permutation test evaluates along-protein spatial concordance while preserving the
serial autocorrelation of the prediction profile.

External NetMHC binaries are parameterised.  Existing prediction tables are used
when present; otherwise the tools are invoked from --netmhciipan-bin and
--netmhcpan-bin.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import re
import subprocess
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

LOGGER = logging.getLogger("diploid_netmhc_models")

CLASS_II_CELLS = [
    ("BRRF2", "DRB1", "netMHCIIpan"),
    ("BKRF4", "DRB1", "netMHCIIpan"),
    ("EBNA-LP", "DRB1", "netMHCIIpan"),
    ("EBNA2", "DRB1", "netMHCIIpan"),
    ("EBNA3B", "DRB1", "netMHCIIpan"),
]
CLASS_I_CELLS = [
    ("EBNA2", "B", "netMHCpan"),
    ("EBNA3B", "A", "netMHCpan"),
    ("EBNA2", "A", "netMHCpan"),
    ("EBNA3B", "B", "netMHCpan"),
]
HPED_COLUMNS = ["FID", "IID", "PID", "MID", "Sex", "Phe"] + [
    "%s_%d" % (locus, copy) for locus in ("A", "B", "C", "DPA1", "DPB1", "DQA1", "DQB1", "DRB1")
    for copy in (1, 2)
]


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


def fit_presentation_lmm(y: np.ndarray, score: np.ndarray, covar: pd.DataFrame,
                         grm: np.ndarray, fixed: Optional[Tuple[float, float]]) -> Dict[str, float]:
    valid = np.isfinite(y) & np.isfinite(score)
    if int(valid.sum()) < 10:
        return {"n": 0, "beta": np.nan, "se": np.nan, "z": np.nan, "p": np.nan}
    yv, sv = y[valid], score[valid]
    design = build_design(covar.iloc[valid].reset_index(drop=True))
    grm_v = grm[np.ix_(valid, valid)]
    w, eigenvalues, _ = build_null_spectral_basis(design, grm_v)
    sg2, se2 = fixed if fixed is not None else fit_reml(w.T @ yv, eigenvalues)
    inverse = 1.0 / np.maximum(sg2 * eigenvalues + se2, 1e-12)
    aw = w.T @ sv
    yw = w.T @ yv
    denominator = float(np.sum(aw * aw * inverse))
    if denominator <= 0:
        return {"n": int(valid.sum()), "beta": np.nan, "se": np.nan, "z": np.nan, "p": np.nan}
    beta = float(np.sum(aw * yw * inverse) / denominator)
    se = float(1.0 / np.sqrt(denominator))
    z = beta / se
    return {"n": int(valid.sum()), "beta": beta, "se": se, "z": z,
            "p": float(st.chi2.sf(z * z, 1)), "score_mean": float(np.mean(sv)),
            "score_sd": float(np.std(sv))}


def parse_prediction_line(line: str, tool: str, allele_code: str) -> Optional[Dict[str, object]]:
    fields = line.split()
    if len(fields) < 8 or not fields[0].isdigit():
        return None
    try:
        position = int(fields[0])
        rank_el = float(fields[-1])
        peptide = fields[2] if len(fields) > 2 else ""
    except ValueError:
        return None
    return {
        "tool": tool, "allele_code": allele_code, "protein": fields[1],
        "pos_start": position, "pos_end": position + max(0, len(peptide) - 1),
        "peptide": peptide, "rank_el": rank_el, "rank_ba": rank_el,
    }


def run_netmhc_tools(predictions_path: Optional[Path], project_root: str,
                     netmhciipan_bin: Optional[str], netmhcpan_bin: Optional[str],
                     out_dir: Path) -> pd.DataFrame:
    if predictions_path is not None:
        if predictions_path.suffix == ".gz":
            return pd.read_csv(predictions_path, compression="gzip")
        return pd.read_csv(predictions_path)

    map_path = resolve_input(project_root, ["*netmhc_allele_name_map*.csv", "*allele*map*.csv"],
                             "NetMHC allele map")
    fasta_path = resolve_input(project_root, ["*target_proteins_contigs*.fasta", "*contigs*.fasta"],
                               "contig FASTA")
    mapping = pd.read_csv(map_path)
    sequence: Dict[str, str] = {}
    current = None
    for line in Path(fasta_path).read_text(errors="ignore").splitlines():
        if not line.strip():
            continue
        if line.startswith(">"):
            header = line[1:].split("|")
            current = header[1] if len(header) > 1 else header[0]
            sequence.setdefault(current, [])
        elif current is not None:
            sequence[current].append(line.strip())
    sequence = {key: "".join(value) for key, value in sequence.items()}

    records = []
    for _, row in mapping.iterrows():
        tool = str(row.get("row_type", ""))
        allele_code = str(row.get("allele_code", ""))
        allele_name = row.get("netmhcIIpan_name") if "netmhcIIpan_name" in row else row.get("netmhcpan_name")
        if pd.isna(allele_name):
            continue
        if tool.startswith("classII"):
            binary = netmhciipan_bin
            if binary is None:
                continue
            fasta = out_dir / "classII_targets.fasta"
            with open(fasta, "w") as handle:
                for protein in ("BRRF2", "BKRF4", "EBNA-LP", "EBNA2", "EBNA3A", "EBNA3B"):
                    if protein in sequence:
                        handle.write(">%s\n%s\n" % (protein, sequence[protein]))
            command = [binary, "-f", str(fasta), "-a", str(allele_name), "-BA"]
        else:
            binary = netmhcpan_bin
            if binary is None:
                continue
            fasta = out_dir / "classI_targets.fasta"
            with open(fasta, "w") as handle:
                for protein in ("EBNA2", "EBNA3A", "EBNA3B"):
                    if protein in sequence:
                        handle.write(">%s\n%s\n" % (protein, sequence[protein]))
            command = [binary, "-f", str(fasta), "-a", str(allele_name), "-BA", "-l", "9,10"]
        result = subprocess.run(command, capture_output=True, text=True, timeout=600)
        for line in result.stdout.splitlines():
            parsed = parse_prediction_line(line, tool, allele_code)
            if parsed is not None:
                records.append(parsed)
    return pd.DataFrame(records)


def region_min_rank(predictions: pd.DataFrame, tool: str, protein: str,
                    allele_code: str, start: int, end: int) -> float:
    subset = predictions[(predictions["tool"] == tool) & (predictions["protein"] == protein) &
                         (predictions["allele_code"].astype(str) == allele_code)]
    subset = subset[(subset["pos_end"] >= start) & (subset["pos_start"] <= end)]
    if subset.empty:
        return np.nan
    return float(subset["rank_el"].min())


LEAD_ALLELE_CONTROLS: Dict[Tuple[str, str], List[str]] = {
    ("BRRF2", "DRB1"): ["DRB1_0803"],
    ("EBNA-LP", "DRB1"): ["DRB1_1302"],
    ("BKRF4", "DRB1"): ["DRB1_0406", "DRB1_1501"],
    ("EBNA2", "B"): ["B_4601"],
    ("EBNA3B", "A"): ["A_0207"],
    ("EBNA3B", "DRB1"): ["DRB1_0901"],
    ("EBNA2", "DRB1"): ["DRB1_0901"],
}


def region_length_calibrated_metrics(
    predictions: pd.DataFrame,
    tool: str,
    protein: str,
    allele_code: str,
    start: int,
    end: int,
) -> Dict[str, float]:
    """Compute length-invariant Sidak min-rank, top-3 mean, and strong-binder density."""
    subset = predictions[
        (predictions["tool"] == tool)
        & (predictions["protein"] == protein)
        & (predictions["allele_code"].astype(str) == allele_code)
    ]
    subset = subset[(subset["pos_end"] >= start) & (subset["pos_start"] <= end)]
    if subset.empty:
        return {
            "sidak_minrank": np.nan,
            "top3_neglog10": np.nan,
            "strongbinder_density": np.nan,
            "k_peptides": 0.0,
        }
    ranks_pct = pd.to_numeric(subset["rank_el"], errors="coerce").dropna().to_numpy(dtype=np.float64)
    if ranks_pct.size == 0:
        return {
            "sidak_minrank": np.nan,
            "top3_neglog10": np.nan,
            "strongbinder_density": np.nan,
            "k_peptides": 0.0,
        }
    k_pep = float(ranks_pct.size)
    r_frac = np.clip(ranks_pct / 100.0, 1e-10, 1.0 - 1e-12)
    r_min = float(np.min(r_frac))
    p_sidak = max(-math.expm1(k_pep * math.log1p(-r_min)), 1e-300)
    sidak_score = -math.log10(p_sidak)
    top_k = np.sort(r_frac)[: min(3, r_frac.size)]
    top3_score = float(np.mean(-np.log10(top_k)))
    density_score = float(np.mean(ranks_pct <= 2.0))
    return {
        "sidak_minrank": sidak_score,
        "top3_neglog10": top3_score,
        "strongbinder_density": density_score,
        "k_peptides": k_pep,
    }


def diploid_length_calibrated_scores(
    hped: pd.DataFrame,
    predictions: pd.DataFrame,
    locus: str,
    protein: str,
    tool: str,
    spaces: List[Tuple[str, int, int]],
) -> Tuple[Dict[Tuple[str, str], np.ndarray], Dict[str, int]]:
    """Aggregate allele-level length-invariant metrics across both diploid copies."""
    alleles = sorted(set(hped["%s_a1" % locus].astype(str)) | set(hped["%s_a2" % locus].astype(str)))
    codes = {"DRB1_%s" % a if locus == "DRB1" else "%s_%s" % (locus, a) for a in alleles}
    score_types = ("sidak_minrank", "top3_neglog10", "strongbinder_density")

    per_allele: Dict[str, Dict[str, Dict[str, float]]] = {}
    k_by_space: Dict[str, int] = {}
    for space_name, start, end in spaces:
        per_allele[space_name] = {
            code: region_length_calibrated_metrics(predictions, tool, protein, code, start, end)
            for code in codes
        }
        k_vals = [int(v["k_peptides"]) for v in per_allele[space_name].values() if v["k_peptides"] > 0]
        k_by_space[space_name] = max(k_vals) if k_vals else 0

    out_scores: Dict[Tuple[str, str], np.ndarray] = {}
    for space_name, _, _ in spaces:
        for stype in score_types:
            arr = np.full(len(hped), np.nan, dtype=np.float64)
            for idx in range(len(hped)):
                left = hped["%s_a1" % locus].iloc[idx]
                right = hped["%s_a2" % locus].iloc[idx]
                if pd.isna(left) or pd.isna(right):
                    continue
                c_left = "DRB1_%s" % left if locus == "DRB1" else "%s_%s" % (locus, left)
                c_right = "DRB1_%s" % right if locus == "DRB1" else "%s_%s" % (locus, right)
                v_left = per_allele[space_name].get(c_left, {}).get(stype, np.nan)
                v_right = per_allele[space_name].get(c_right, {}).get(stype, np.nan)
                if np.isfinite(v_left) and np.isfinite(v_right):
                    arr[idx] = max(v_left, v_right) if stype == "sidak_minrank" else 0.5 * (v_left + v_right)
            out_scores[(space_name, stype)] = arr
    return out_scores, k_by_space


def diploid_scores(hped: pd.DataFrame, predictions: pd.DataFrame, locus: str,
                   protein: str, tool: str, spaces: List[Tuple[str, int, int]],
                   ref_len: int) -> Dict[str, np.ndarray]:
    alleles = sorted(set(hped["%s_a1" % locus].astype(str)) | set(hped["%s_a2" % locus].astype(str)))
    codes = {"DRB1_%s" % allele if locus == "DRB1" else "%s_%s" % (locus, allele) for allele in alleles}
    minima = {}
    for space_name, start, end in spaces:
        minima[space_name] = {
            code: region_min_rank(predictions, tool, protein, code, start, end)
            for code in codes
        }
    scores: Dict[str, np.ndarray] = {}
    for space_name, _, _ in spaces:
        values = np.full(len(hped), np.nan)
        for index in range(len(hped)):
            left = hped["%s_a1" % locus].iloc[index]
            right = hped["%s_a2" % locus].iloc[index]
            if pd.isna(left) or pd.isna(right):
                continue
            code_left = "DRB1_%s" % left if locus == "DRB1" else "%s_%s" % (locus, left)
            code_right = "DRB1_%s" % right if locus == "DRB1" else "%s_%s" % (locus, right)
            rank_left = minima[space_name].get(code_left, np.nan)
            rank_right = minima[space_name].get(code_right, np.nan)
            if np.isfinite(rank_left) and np.isfinite(rank_right):
                values[index] = -math.log10(max(min(rank_left, rank_right), 1e-6))
        scores[space_name] = values
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=os.environ.get("PHIPSEQ_PROJECT_ROOT", str(Path.cwd())))
    parser.add_argument("--out-dir", default=str(Path.cwd() / "diploid_netmhc"))
    parser.add_argument("--netmhciipan-bin", default=os.environ.get("NETMHCIIPAN_BIN"))
    parser.add_argument("--netmhcpan-bin", default=os.environ.get("NETMHCPAN_BIN"))
    parser.add_argument("--predictions", default=None, help="Combined NetMHC prediction table")
    parser.add_argument("--hped", default=None, help="HLA diplotype table with a1/a2 columns")
    parser.add_argument("--gcta-bin", default=os.environ.get("GCTA_BIN", "gcta64"))
    parser.add_argument("--n-perm", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    predictions_path = Path(args.predictions) if args.predictions else resolve_input(
        args.project_root, ["*NetMHC*Predictions*.csv.gz", "*NetMHC*.csv.gz", "*NetMHC*.csv"],
        "NetMHC predictions", required=False)
    predictions = run_netmhc_tools(predictions_path, args.project_root,
                                   args.netmhciipan_bin, args.netmhcpan_bin, out_dir)
    if predictions.empty:
        LOGGER.warning("No NetMHC predictions available; model tables will be empty")

    # Load cohort matrices.
    matrix_path = resolve_input(args.project_root, ["*segment_matrix*.tsv", "*D_matrix_2341*.tsv", "*dedup*.tsv"],
                                "segment matrix")
    traits_path = resolve_input(args.project_root, ["*traits*dedup*.csv", "*traits*.csv"], "trait table")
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
    grm_prefix = resolve_input(args.project_root, ["*nochr6.grm.bin", "*nochr6.grm.gz"], "GRM prefix")
    if grm_prefix.suffix == ".gz":
        grm_prefix = grm_prefix.with_suffix("").with_suffix("")
    elif grm_prefix.suffix == ".bin":
        grm_prefix = grm_prefix.with_suffix("")
    id_frame, grm = load_gcta_grm(grm_prefix)
    order = [fid_to_row[fid] for fid in id_frame["FID"].astype(str)]
    vectors = trait_matrix[order, :]

    covar = pd.read_csv(resolve_input(args.project_root, ["*covar_hla*.csv", "*covar*689*.csv"],
                                      "HLA covariate table"))
    index_frame = pd.read_csv(resolve_input(args.project_root, ["*vector_index*.csv", "*segments_index*.csv"],
                                            "segment index"))
    summary = pd.read_csv(resolve_input(args.project_root, ["*HLA_19UniqueBlocks_Summary*.csv",
                                                          "*HLA*Summary*.csv"], "HLA block summary"))
    dose = pd.read_csv(resolve_input(args.project_root, ["*dose4*.csv", "*dose*.csv"], "HLA dosage table"))
    vc = pd.read_csv(resolve_input(args.project_root, ["*null_variance*.csv", "*vc*.csv"],
                                   "null variance components"))

    hped_path = Path(args.hped) if args.hped else resolve_input(args.project_root, ["*.hped"], "HLA diplotype table")
    hped = pd.read_csv(hped_path, sep=r"\s+", header=None, dtype=str)
    if hped.shape[1] == len(HPED_COLUMNS):
        hped.columns = HPED_COLUMNS
    if str(hped.iloc[0, 0]).strip() == "FID":
        hped = hped.iloc[1:].reset_index(drop=True)
    rename = {}
    for locus in ("A", "B", "C", "DPA1", "DPB1", "DQA1", "DQB1", "DRB1"):
        rename["%s_1" % locus] = "%s_a1" % locus
        rename["%s_2" % locus] = "%s_a2" % locus
    hped = hped.rename(columns=rename)
    hped = hped.set_index("FID").reindex(id_frame["FID"].astype(str)).reset_index()

    rows = []
    for protein, locus, tool in CLASS_II_CELLS + CLASS_I_CELLS:
        positions = np.where(index_frame["protein"].astype(str).to_numpy() == protein)[0]
        if positions.size == 0:
            continue
        peak_row = summary[(summary["protein"].astype(str) == protein)]
        peak_bin = int(peak_row.iloc[0]["peak_vector_id"]) if not peak_row.empty and pd.notna(peak_row.iloc[0]["peak_vector_id"]) else None
        if peak_bin is None:
            continue
        segment = index_frame[index_frame["bin"].astype(int) == peak_bin]
        if segment.empty:
            continue
        start = int(segment.iloc[0]["aa_start"])
        end = int(segment.iloc[0]["aa_end"])
        ref_len = int(index_frame.loc[positions, "aa_end"].max())
        spaces = [
            ("whole_protein", 1, ref_len),
            ("strict_peak", start, end),
            ("local_domain", max(1, start - 25), min(ref_len, end + 25)),
        ]
        scores = diploid_scores(hped, predictions, locus, protein, tool, spaces, ref_len)
        y_protein = protein_score(vectors, positions, "meanD")
        peak_column = int(np.where(index_frame["bin"].astype(int).to_numpy() == peak_bin)[0][0])
        for metric in ("meanD", "fracD2"):
            y_peak = outcome(vectors[:, [peak_column]], metric).ravel()
            for outcome_name, y in (("protein_meanD", y_protein), ("peak_" + metric, y_peak)):
                for space_name, _, _ in spaces:
                    score = scores[space_name]
                    result = fit_presentation_lmm(y, score, covar, grm, None)
                    rows.append({
                        "protein": protein, "locus": locus, "tool": tool,
                        "outcome": outcome_name, "metric": metric,
                        "space": space_name, "n": result["n"],
                        "beta": result["beta"], "se": result["se"],
                        "z": result["z"], "p": result["p"],
                    })
    pd.DataFrame(rows).to_csv(out_dir / "diploid_presentation_lmm.csv", index=False)

    # Length-invariant sensitivity LMMs (Sidak min-rank, top-3 mean, strong-binder density).
    calibrated_rows = []
    for protein, locus, tool in CLASS_II_CELLS + CLASS_I_CELLS:
        positions = np.where(index_frame["protein"].astype(str).to_numpy() == protein)[0]
        if positions.size == 0:
            continue
        peak_row = summary[(summary["protein"].astype(str) == protein)]
        peak_bin = int(peak_row.iloc[0]["peak_vector_id"]) if not peak_row.empty and pd.notna(peak_row.iloc[0]["peak_vector_id"]) else None
        if peak_bin is None:
            continue
        segment = index_frame[index_frame["bin"].astype(int) == peak_bin]
        if segment.empty:
            continue
        start = int(segment.iloc[0]["aa_start"])
        end = int(segment.iloc[0]["aa_end"])
        ref_len = int(index_frame.loc[positions, "aa_end"].max())
        spaces = [
            ("whole_protein", 1, ref_len),
            ("strict_peak", start, end),
            ("local_domain_pm25", max(1, start - 25), min(ref_len, end + 25)),
        ]
        cal_scores, k_map = diploid_length_calibrated_scores(hped, predictions, locus, protein, tool, spaces)
        y_protein = protein_score(vectors, positions, "meanD")
        ctrl_codes = LEAD_ALLELE_CONTROLS.get((protein, locus), [])
        covar_ctrl = covar.copy()
        added_ctrl = []
        for c_code in ctrl_codes:
            allele_suffix = c_code.split("_", 1)[1]
            dosage = (
                (hped["%s_a1" % locus].astype(str) == allele_suffix).astype(float)
                + (hped["%s_a2" % locus].astype(str) == allele_suffix).astype(float)
            ).to_numpy(dtype=np.float64)
            col_name = "ctrl_%s" % c_code
            covar_ctrl[col_name] = dosage
            added_ctrl.append(col_name)

        for space_name, _, _ in spaces:
            for stype in ("sidak_minrank", "top3_neglog10", "strongbinder_density"):
                sc_vec = cal_scores[(space_name, stype)]
                if np.nanstd(sc_vec) <= 1e-12:
                    continue
                res_un = fit_presentation_lmm(y_protein, sc_vec, covar, grm, None)
                calibrated_rows.append({
                    "protein": protein, "locus": locus, "tool": tool,
                    "space": space_name, "score_type": stype,
                    "model": "unconditional", "control_allele": "",
                    "n": res_un["n"], "beta": res_un["beta"], "se": res_un["se"],
                    "p": res_un["p"], "k_region": k_map.get(space_name, 0),
                })
                if added_ctrl:
                    # Residualize score and outcome against lead allele copy dosage inside design
                    cov_aug = covar.copy()
                    for c_col in added_ctrl:
                        cov_aug["PC10_" + c_col] = covar_ctrl[c_col]
                    valid_c = np.isfinite(y_protein) & np.isfinite(sc_vec)
                    if int(valid_c.sum()) >= 10:
                        base_d = build_design(covar.iloc[valid_c].reset_index(drop=True))
                        ctrl_d = covar_ctrl.loc[valid_c, added_ctrl].to_numpy(dtype=np.float64)
                        full_d = np.column_stack([base_d, ctrl_d])
                        w_c, eig_c, _ = build_null_spectral_basis(full_d, grm[np.ix_(valid_c, valid_c)])
                        yv_c, sv_c = y_protein[valid_c], sc_vec[valid_c]
                        sg2_c, se2_c = fit_reml(w_c.T @ yv_c, eig_c)
                        inv_c = 1.0 / np.maximum(sg2_c * eig_c + se2_c, 1e-12)
                        aw_c, yw_c = w_c.T @ sv_c, w_c.T @ yv_c
                        den_c = float(np.sum(aw_c * aw_c * inv_c))
                        if den_c > 0:
                            b_c = float(np.sum(aw_c * yw_c * inv_c) / den_c)
                            se_c = float(1.0 / math.sqrt(den_c))
                            z_c = b_c / se_c
                            calibrated_rows.append({
                                "protein": protein, "locus": locus, "tool": tool,
                                "space": space_name, "score_type": stype,
                                "model": "controlled", "control_allele": "+".join(ctrl_codes),
                                "n": int(valid_c.sum()), "beta": b_c, "se": se_c,
                                "p": float(st.chi2.sf(z_c * z_c, 1)), "k_region": k_map.get(space_name, 0),
                            })
    if calibrated_rows:
        pd.DataFrame(calibrated_rows).to_csv(
            out_dir / "diploid_presentation_length_calibrated_lmm.csv", index=False
        )

    # Precision-weighted meta-regression across alleles.
    scan_path = resolve_input(args.project_root, ["*scan_new_689_4d*.csv", "*allele*scan*.csv"],
                              "allele scan table", required=False)
    meta_rows = []
    if scan_path is not None:
        scan = pd.read_csv(scan_path)
        for protein, locus, tool in CLASS_II_CELLS + CLASS_I_CELLS:
            subset = scan[(scan["trait"] == "%s_meanD" % protein) &
                          (scan["allele"].astype(str).str.startswith(locus + "_")) &
                          (scan["carriers"] >= 10)]
            if len(subset) < 4:
                continue
            predictions_subset = predictions[(predictions["tool"] == tool) & (predictions["protein"] == protein)]
            ref_len = int(index_frame.loc[index_frame["protein"] == protein, "aa_end"].max())
            peak_row = summary[(summary["protein"].astype(str) == protein)]
            peak_bin = int(peak_row.iloc[0]["peak_vector_id"]) if not peak_row.empty else None
            segment = index_frame[index_frame["bin"].astype(int) == peak_bin] if peak_bin is not None else pd.DataFrame()
            peak_start = int(segment.iloc[0]["aa_start"]) if not segment.empty else 1
            peak_end = int(segment.iloc[0]["aa_end"]) if not segment.empty else ref_len
            spaces = [
                ("whole_protein", 1, ref_len),
                ("strict_peak", peak_start, peak_end),
                ("local_domain", max(1, peak_start - 25), min(ref_len, peak_end + 25)),
            ]
            for space_name, start, end in spaces:
                features, betas, standard_errors = [], [], []
                for _, row in subset.iterrows():
                    rank = region_min_rank(predictions_subset, tool, protein, row["allele"], start, end)
                    if not np.isfinite(rank):
                        continue
                    features.append(-math.log10(max(rank, 1e-6)))
                    betas.append(float(row["beta"]))
                    standard_errors.append(float(row["se"]))
                if len(features) < 4:
                    continue
                x = np.asarray(features)
                y = np.asarray(betas)
                weights = 1.0 / np.maximum(np.asarray(standard_errors) ** 2, 1e-12)
                design = np.column_stack([np.ones(len(x)), x])
                weighted_gram = (design.T * weights) @ design
                coefficients = np.linalg.pinv(weighted_gram, rcond=1e-12) @ ((design.T * weights) @ y)
                fitted = design @ coefficients
                residual = y - fitted
                variance = float(np.sum(weights * residual ** 2) / max(len(x) - 2, 1))
                covariance = variance * np.linalg.pinv(weighted_gram, rcond=1e-12)
                se_slope = math.sqrt(max(float(covariance[1, 1]), 1e-30))
                slope = float(coefficients[1])
                meta_rows.append({
                    "protein": protein, "locus": locus, "tool": tool,
                    "space": space_name, "n_alleles": len(x),
                    "wls_slope": slope, "wls_se": se_slope,
                    "wls_t": slope / se_slope, "wls_p": float(2.0 * st.t.sf(abs(slope / se_slope), len(x) - 2)),
                })
    if meta_rows:
        pd.DataFrame(meta_rows).to_csv(out_dir / "cross_allele_meta_regression.csv", index=False)

    # Circular-shift spatial concordance along protein.
    hla_vectors = resolve_input(args.project_root, ["*HLA_19UniqueBlocks_Vectors*.csv"], "HLA vector table", required=False)
    spatial_rows = []
    if hla_vectors is not None:
        hla = pd.read_csv(hla_vectors)
        for protein, allele in [("BRRF2", "DRB1_0803"), ("EBNA2", "B_4601"), ("EBNA3B", "A_0207")]:
            subset = hla[(hla["protein"] == protein) & (hla["allele"] == allele) & (hla["metric"] == "meanD")]
            if len(subset) <= 5:
                continue
            subset = subset.sort_values(["start_aa", "end_aa"])
            features = []
            for _, row in subset.iterrows():
                start = max(1, int(row["start_aa"]) - 25)
                end = min(int(index_frame.loc[index_frame["protein"] == protein, "aa_end"].max()), int(row["end_aa"]) + 25)
                rank = region_min_rank(predictions, "netMHCIIpan" if protein != "EBNA3B" else "netMHCpan",
                                       protein, allele, start, end)
                features.append(-math.log10(max(rank, 1e-6)) if np.isfinite(rank) else np.nan)
            x = np.asarray(features)
            y = subset["beta_mlma"].to_numpy(dtype=np.float64)
            ok = np.isfinite(x) & np.isfinite(y)
            x, y = x[ok], y[ok]
            n = len(x)
            if n < 5:
                continue
            rank_x = st.rankdata(x)
            rank_y = st.rankdata(y)
            centered_x = rank_x - rank_x.mean()
            centered_y = rank_y - rank_y.mean()
            denominator = math.sqrt(float(np.sum(centered_x ** 2) * np.sum(centered_y ** 2)))
            if denominator <= 1e-15:
                continue
            observed = float(np.sum(centered_x * centered_y) / denominator)
            rng = np.random.default_rng(args.seed + n)
            shifts = rng.integers(1, n, size=args.n_perm)
            null = np.array([float(np.sum(np.roll(centered_x, int(shift)) * centered_y) / denominator)
                             for shift in shifts])
            spatial_rows.append({
                "protein": protein, "allele": allele, "n_vectors": n,
                "rho_observed": observed,
                "p_circular_shift": float((np.sum(np.abs(null) >= abs(observed) - 1e-15) + 1.0) / (args.n_perm + 1.0)),
                "p_exact": float((np.sum(np.abs(np.array([np.sum(np.roll(centered_x, shift) * centered_y) / denominator
                                                       for shift in range(1, n)])) >= abs(observed) - 1e-15) + 1.0) / n),
            })
    if spatial_rows:
        pd.DataFrame(spatial_rows).to_csv(out_dir / "spatial_concordance.csv", index=False)

    LOGGER.info("Diploid presentation models, meta-regression, and spatial tests complete")


if __name__ == "__main__":
    main()
