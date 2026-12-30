#!/usr/bin/env python3
"""Lossless folding of overlapping 10-residue windows into non-redundant segments.

The peptide library was tiled as overlapping 10-amino-acid windows.  Because many
windows share an identical reactivity fingerprint across all participants, the raw
4,628-window matrix can be folded losslessly into 2,341 non-redundant response
vectors.  This script builds that folding map, the participant design matrix for the
host-sex cohort, the per-protein background reactivity score, the leave-chromosome-6
genetic relationship matrix, the HLA covariate table, the kinship cluster labels, and
the GCTA null-model variance components.

All paths are supplied through argparse.  Legacy server outputs are located by
searching for sanitized basenames under --project-root.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import logging
import os
from collections import defaultdict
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

LOGGER = logging.getLogger("fold_subprotein_segments")


def resolve_input(project_root: str, patterns: Sequence[str], label: str,
                  required: bool = True) -> Optional[Path]:
    """Find the first file under project_root whose basename matches a pattern."""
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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(values: np.ndarray) -> bytes:
    """Stable fingerprint of a numeric row; missing cells map to -9.0 and values round to 1e-6."""
    rounded = np.round(np.asarray(values, dtype=np.float64), 6)
    rounded = np.where(np.isnan(rounded), -9.0, rounded)
    return rounded.tobytes()


def read_window_matrix(path: Path) -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
    """Read a tab-separated window matrix with metadata columns and sample_* columns."""
    frame = pd.read_csv(path, sep="\t", dtype=str)
    sample_cols = [c for c in frame.columns if str(c).startswith("sample_")]
    if not sample_cols:
        raise ValueError("No sample_* columns found in %s" % path)
    values = frame[sample_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    return frame, values, sample_cols


def fold_windows(frame: pd.DataFrame, values: np.ndarray,
                 expected_raw: int, expected_dedup: int,
                 strict: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fold identical response fingerprints into representative segments.

    Returns the representative matrix and the raw-to-representative map.
    """
    keys = [fingerprint(row) for row in values]
    first_seen: Dict[bytes, int] = {}
    representative_rows: List[int] = []
    for index, key in enumerate(keys):
        if key not in first_seen:
            first_seen[key] = index
            representative_rows.append(index)

    key_to_rep = {key: position for position, key in enumerate(first_seen.keys())}

    dedup_values = values[representative_rows].copy()
    dedup_frame = frame.iloc[representative_rows].copy()
    dedup_frame.insert(0, "vector_row", np.arange(len(representative_rows), dtype=int))

    raw_to_dedup = np.array([key_to_rep[key] for key in keys], dtype=int)
    group_sizes = np.bincount(raw_to_dedup, minlength=len(representative_rows))
    all_missing = np.all(np.isnan(dedup_values), axis=1)
    is_representative = np.zeros(len(values), dtype=bool)
    is_representative[representative_rows] = True

    map_frame = frame.copy()
    map_frame.insert(0, "raw_row", np.arange(len(frame), dtype=int))
    map_frame.insert(1, "dedup_row", raw_to_dedup)
    map_frame["is_representative"] = is_representative
    map_frame["group_size"] = group_sizes[raw_to_dedup]
    map_frame["is_all_missing_group"] = all_missing[raw_to_dedup]
    for column in ("bin", "protein", "aa_start", "aa_end"):
        map_frame["dedup_%s" % column] = dedup_frame[column].to_numpy()[raw_to_dedup]

    if strict:
        if len(map_frame) != expected_raw:
            raise ValueError("Raw window count %d does not match expected %d" % (len(map_frame), expected_raw))
        if len(dedup_frame) != expected_dedup:
            raise ValueError("Folded segment count %d does not match expected %d" % (len(dedup_frame), expected_dedup))
        if len(set(raw_to_dedup)) != expected_dedup:
            raise ValueError("Folded segment coverage mismatch")

    return dedup_frame, map_frame


def build_vector_footprints(map_frame: pd.DataFrame) -> pd.DataFrame:
    """Merge contiguous raw windows that share one representative protein and segment."""
    rows: List[Dict[str, object]] = []
    for dedup_row, group in map_frame.groupby("dedup_row", sort=True):
        representatives = group[group["is_representative"].astype(bool)]
        if len(representatives) != 1:
            raise ValueError("Folded group %s does not have exactly one representative" % dedup_row)
        rep = representatives.iloc[0]
        protein = str(rep["dedup_protein"]).strip()
        same = group[group["protein"].astype(str).str.strip() == protein].copy()
        same["aa_start_i"] = same["aa_start"].astype(int)
        same["aa_end_i"] = same["aa_end"].astype(int)
        same = same.sort_values(["aa_start_i", "aa_end_i", "raw_row"])
        starts = same["aa_start_i"].to_numpy()
        ends = same["aa_end_i"].to_numpy()
        segments: List[Tuple[int, int]] = []
        current_start, current_end = int(starts[0]), int(ends[0])
        for start, end in zip(starts[1:], ends[1:]):
            if int(start) <= current_end + 1:
                current_end = max(current_end, int(end))
            else:
                segments.append((current_start, current_end))
                current_start, current_end = int(start), int(end)
        segments.append((current_start, current_end))
        rows.append({
            "vector_id": int(rep["dedup_bin"]),
            "vector_row": int(dedup_row),
            "protein": protein,
            "start_aa": segments[0][0],
            "end_aa": segments[0][1],
            "n_disjoint_footprints": len(segments),
            "all_footprints": "; ".join("%d-%d" % segment for segment in segments),
            "n_raw_windows_merged": int(len(group)),
            "n_same_protein_windows": int(len(same)),
            "n_cross_protein_windows": int(len(group) - len(same)),
        })
    return pd.DataFrame(rows).sort_values("vector_row").reset_index(drop=True)


def pick_column(frame: pd.DataFrame, explicit: str, candidates: Sequence[str],
                label: str) -> str:
    if explicit and explicit in frame.columns:
        return explicit
    lowered = {str(c).lower(): str(c) for c in frame.columns}
    for candidate in candidates:
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]
    if explicit:
        raise KeyError("Column %s not found while building %s" % (explicit, label))
    raise KeyError("Could not infer %s column; pass it explicitly" % label)


def build_sex_line(sample_map_path: Path, dedup_values: np.ndarray, sample_cols: List[str],
                   id_column: str, sex_column: str, age_column: str, bmi_column: str,
                   batch_column: str, sequence_column: str,
                   female_label: str,
                   expected_n: int, expected_female: int, expected_male: int,
                   strict: bool) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Build the participant design, the sex-cohort response vectors, and background scores."""
    sample_map = pd.read_csv(sample_map_path, encoding="utf-8-sig", dtype=str)
    if sample_map[id_column].duplicated().any():
        duplicated = set(sample_map[id_column][sample_map[id_column].duplicated()])
        sample_map = sample_map[~sample_map[id_column].isin(duplicated)].reset_index(drop=True)

    sex_raw = sample_map[sex_column].astype(str).str.strip()
    unique_sex = sorted(set(sex_raw))
    if len(unique_sex) != 2:
        raise ValueError("Sex column must contain exactly two levels, found %s" % unique_sex)
    if female_label:
        if female_label not in unique_sex:
            raise ValueError("Female label %s not found among sex levels %s" % (female_label, unique_sex))
    else:
        detected = [level for level in unique_sex if "female" in level.lower()]
        if len(detected) != 1:
            raise ValueError("Could not infer the female level; pass --female-label")
        female_label = detected[0]
    sex = (sex_raw == female_label).astype(int)

    design = pd.DataFrame({
        "row_idx": np.arange(len(sample_map)),
        "sex": sex,
        "age": pd.to_numeric(sample_map[age_column], errors="coerce"),
        "bmi": pd.to_numeric(sample_map[bmi_column], errors="coerce"),
        "box_id": sample_map[batch_column].astype(str).str.strip(),
    })
    n_female = int(design["sex"].sum())
    n_male = int(len(design) - n_female)
    if strict:
        if len(design) != expected_n or n_female != expected_female or n_male != expected_male:
            raise ValueError(
                "Sex cohort mismatch: n=%d female=%d male=%d" % (len(design), n_female, n_male)
            )
        for column in ("sex", "age", "bmi", "box_id"):
            if design[column].isna().any():
                raise ValueError("Missing values in %s" % column)
        if design["box_id"].nunique() != 16:
            raise ValueError("Expected 16 batch levels, found %d" % design["box_id"].nunique())

    sample_number_to_column = {}
    for position, column in enumerate(sample_cols):
        sample_number_to_column[int(str(column).split("_")[1])] = position
    indices = [sample_number_to_column[int(value)] for value in sample_map[sequence_column].astype(int)]
    vectors = dedup_values[:, indices].T

    proteins = dedup_values.shape[0]
    protein_names = []  # filled by caller; placeholder avoids shape coupling
    if vectors.shape[0] != len(design):
        raise ValueError("Vector row count does not match design row count")
    return design, vectors, pd.DataFrame()


def build_background_scores(vectors: np.ndarray, protein_labels: np.ndarray) -> pd.DataFrame:
    """Per-protein mean reactivity, z-scored per subject, then averaged over the other proteins."""
    unique_proteins = sorted(set(protein_labels))
    z_scores = np.zeros((vectors.shape[0], len(unique_proteins)), dtype=np.float64)
    for position, protein in enumerate(unique_proteins):
        mask = protein_labels == protein
        mean_d = np.nanmean(vectors[:, mask], axis=1)
        sd = np.nanstd(mean_d, ddof=0)
        if sd == 0 or not np.isfinite(sd):
            z_scores[:, position] = 0.0
        else:
            z_scores[:, position] = (mean_d - np.nanmean(mean_d)) / sd
    background = np.zeros_like(z_scores)
    for position in range(len(unique_proteins)):
        mask = np.ones(len(unique_proteins), dtype=bool)
        mask[position] = False
        background[:, position] = np.nanmean(z_scores[:, mask], axis=1)
    return pd.DataFrame(background, columns=unique_proteins)


def read_gcta_grm_gz(prefix: Path) -> Tuple[pd.DataFrame, np.ndarray]:
    """Read a GCTA text GRM (.grm.gz) and return its id table and dense matrix."""
    id_frame = pd.read_csv(str(prefix) + ".grm.id", sep=r"\s+", header=None,
                           names=["FID", "IID"], dtype=str)
    n = len(id_frame)
    matrix = np.zeros((n, n), dtype=np.float64)
    with gzip.open(str(prefix) + ".grm.gz", "rt") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 4:
                continue
            i, j = int(parts[0]) - 1, int(parts[1]) - 1
            value = float(parts[3])
            matrix[i, j] = value
            matrix[j, i] = value
    return id_frame, matrix


def write_gcta_grm_bin(prefix: Path, matrix: np.ndarray) -> None:
    """Write a GCTA lower-triangular float32 .grm.bin file."""
    n = matrix.shape[0]
    rows, columns = np.tril_indices(n)
    np.asarray(matrix[rows, columns], dtype=np.float32).tofile(str(prefix) + ".grm.bin")


def build_hla_covariates(covar_path: Path, eigenvec_path: Path,
                         expected_n: int, strict: bool) -> pd.DataFrame:
    """Align the HLA covariate table with the first ten genetic principal components."""
    covar = pd.read_pickle(covar_path)
    components = pd.read_csv(eigenvec_path, sep=r"\s+", header=None,
                             names=["FID", "IID"] + ["PC%d" % i for i in range(1, 21)])
    covar = covar.set_index("FID")
    components = components.set_index("FID")
    if strict and list(covar.index) != list(components.index):
        raise ValueError("Covariate and principal-component identifier order mismatch")
    for i in range(1, 11):
        column = "PC%d" % i
        if strict and np.max(np.abs(covar[column].to_numpy() - components[column].to_numpy())) != 0.0:
            raise ValueError("Principal component %s does not match the eigenvector table" % column)

    box_columns = [c for c in covar.columns if str(c).startswith("box_")]
    box_ids = []
    for row_index in range(len(covar)):
        active = [c for c in box_columns if covar.loc[covar.index[row_index], c] == 1]
        if not active:
            box_ids.append("reference")
        elif len(active) == 1:
            box_ids.append(str(active[0]).replace("box_", ""))
        else:
            raise ValueError("Ambiguous batch dummy encoding at row %d" % row_index)

    table = pd.DataFrame({
        "row_idx": np.arange(len(covar)),
        "sex": 1 - covar["sex_bin"].astype(int),
        "age": covar["age"].to_numpy(),
        "bmi": covar["bmi"].to_numpy(),
        "box_id": box_ids,
    })
    for i in range(1, 11):
        table["PC%d" % i] = covar["PC%d" % i].to_numpy()
    if strict and len(table) != expected_n:
        raise ValueError("HLA covariate row count mismatch: %d" % len(table))
    return table


def build_family_clusters(fam_ids: Sequence[str], kin_path: Path,
                          kinship_threshold: float) -> pd.DataFrame:
    """Union kinship edges into anonymous family clusters."""
    parent = {fid: fid for fid in fam_ids}

    def find(node: str) -> str:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: str, right: str) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_left] = root_right

    kin = pd.read_csv(kin_path, sep=r"\s+").rename(columns={"#FID1": "FID1"})
    edges = kin[kin["KINSHIP"] >= kinship_threshold]
    for _, row in edges.iterrows():
        if row["FID1"] in parent and row["FID2"] in parent:
            union(str(row["FID1"]), str(row["FID2"]))

    clusters: Dict[str, List[str]] = defaultdict(list)
    for fid in fam_ids:
        clusters[find(fid)].append(fid)
    ordered = sorted(clusters.values(), key=lambda members: min(members))
    label_of: Dict[str, str] = {}
    for position, members in enumerate(ordered):
        label = "FAM_%04d" % (position + 1)
        for fid in members:
            label_of[fid] = label
    return pd.DataFrame({
        "row_idx": np.arange(len(fam_ids)),
        "family_id": [label_of[fid] for fid in fam_ids],
    })


def parse_null_variance_components(log_dir: Path, trait_names: Sequence[str]) -> pd.DataFrame:
    """Parse the final AI-REML variance component line from each per-trait log."""
    rows: List[Dict[str, object]] = []
    pattern = logging.getLogger(__name__)
    for position, trait in enumerate(trait_names, start=1):
        candidates = sorted(log_dir.glob("t%03d.log" % position))
        if not candidates:
            candidates = sorted(log_dir.glob("*.log"))
        content = candidates[0].read_text(errors="ignore") if candidates else ""
        matches = [line for line in content.splitlines()
                   if line.strip() and line.split()[0].isdigit() and len(line.split()) >= 3]
        if not matches:
            raise ValueError("No variance-component line found in %s" % candidates[:1])
        fields = matches[-1].split()
        rows.append({
            "trait_index": position,
            "trait": trait,
            "VG": float(fields[1]),
            "VE": float(fields[2]),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=os.environ.get("PHIPSEQ_PROJECT_ROOT", str(Path.cwd())))
    parser.add_argument("--out-dir", default=str(Path.cwd() / "derived_inputs"))
    parser.add_argument("--matrix", default=None, help="Raw 4,628-window matrix (tab separated)")
    parser.add_argument("--sample-map", default=None, help="Participant annotation table")
    parser.add_argument("--dose-csv", default=None, help="Optional HLA dosage table for validation")
    parser.add_argument("--covar-pkl", default=None, help="Legacy HLA covariate table (pickle)")
    parser.add_argument("--eigenvec", default=None, help="Principal component eigenvector table")
    parser.add_argument("--grm-gz-prefix", default=None, help="GCTA text GRM prefix (without .grm.gz)")
    parser.add_argument("--kin0", default=None, help="KING kinship table")
    parser.add_argument("--vc-log-dir", default=None, help="Directory of per-trait GCTA logs")
    parser.add_argument("--trait-cols", default=None, help="Trait name list used for variance components")
    parser.add_argument("--id-column", default="sample_id")
    parser.add_argument("--sex-column", default="sex")
    parser.add_argument("--age-column", default="age")
    parser.add_argument("--bmi-column", default="bmi")
    parser.add_argument("--batch-column", default="batch")
    parser.add_argument("--sequence-column", default="sample_index")
    parser.add_argument("--female-label", default="female")
    parser.add_argument("--expected-raw", type=int, default=4628)
    parser.add_argument("--expected-dedup", type=int, default=2341)
    parser.add_argument("--expected-sex-n", type=int, default=1136)
    parser.add_argument("--expected-female", type=int, default=610)
    parser.add_argument("--expected-male", type=int, default=526)
    parser.add_argument("--expected-hla-n", type=int, default=689)
    parser.add_argument("--kinship-threshold", type=float, default=0.177)
    parser.add_argument("--strict", action="store_true", default=True)
    parser.add_argument("--no-strict", dest="strict", action="store_false")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    matrix_path = Path(args.matrix) if args.matrix else resolve_input(
        args.project_root, ["*D_matrix_4628*.tsv", "*D_matrix_4628*.txt", "*4628*.tsv"], "window matrix")
    sample_map_path = Path(args.sample_map) if args.sample_map else resolve_input(
        args.project_root, ["*participant*.csv", "*cohort*.csv", "*map*.csv", "*1138*.csv"], "participant map")

    LOGGER.info("Reading window matrix: %s", matrix_path)
    raw_frame, raw_values, sample_cols = read_window_matrix(matrix_path)
    dedup_frame, map_frame = fold_windows(raw_frame, raw_values, args.expected_raw,
                                          args.expected_dedup, args.strict)
    footprints = build_vector_footprints(map_frame)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dedup_frame.to_csv(out_dir / "segment_matrix.tsv", sep="\t", index=False)
    map_frame.to_csv(out_dir / "window_to_segment_map.csv", index=False)
    footprints.to_csv(out_dir / "segment_footprints.csv", index=False)

    protein_labels = dedup_frame["protein"].astype(str).to_numpy()
    vector_index = pd.DataFrame({
        "vector_row": np.arange(len(dedup_frame)),
        "bin": dedup_frame["bin"].astype(int),
        "protein": protein_labels,
        "aa_start": dedup_frame["aa_start"].astype(int),
        "aa_end": dedup_frame["aa_end"].astype(int),
    })
    vector_index.to_csv(out_dir / "vector_index.csv", index=False)

    design, vectors, _ = build_sex_line(
        sample_map_path, dedup_values=dedup_frame[ [c for c in dedup_frame.columns if str(c).startswith("sample_")] ]
        .apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64),
        sample_cols=sample_cols,
        id_column=args.id_column, sex_column=args.sex_column,
        age_column=args.age_column, bmi_column=args.bmi_column,
        batch_column=args.batch_column, sequence_column=args.sequence_column,
        female_label=args.female_label,
        expected_n=args.expected_sex_n, expected_female=args.expected_female,
        expected_male=args.expected_male, strict=args.strict,
    )
    design.to_csv(out_dir / "sex_design.csv", index=False)
    np.save(out_dir / "sex_vectors.npy", vectors.astype(np.float32))
    background = build_background_scores(vectors, protein_labels)
    background.to_csv(out_dir / "sex_background_other_proteins.csv", index=False)

    if args.grm_gz_prefix:
        grm_prefix = Path(args.grm_gz_prefix)
    else:
        grm_prefix = resolve_input(args.project_root, ["*nochr6.grm.gz"], "leave-chromosome-6 GRM", required=False)
        if grm_prefix is not None:
            grm_prefix = grm_prefix.with_suffix("").with_suffix("")
    if grm_prefix is not None and Path(str(grm_prefix) + ".grm.gz").is_file():
        id_frame, matrix = read_gcta_grm_gz(grm_prefix)
        if args.strict and len(id_frame) != args.expected_hla_n:
            raise ValueError("GRM subject count mismatch: %d" % len(id_frame))
        write_gcta_grm_bin(out_dir / "grm_nochr6", matrix)
        id_frame.to_csv(out_dir / "grm_nochr6.grm.id", sep="\t", header=False, index=False)
        LOGGER.info("Wrote GCTA binary GRM with %d subjects", len(id_frame))

    covar_path = Path(args.covar_pkl) if args.covar_pkl else resolve_input(
        args.project_root, ["*covar*.pkl"], "HLA covariate table", required=False)
    eigenvec_path = Path(args.eigenvec) if args.eigenvec else resolve_input(
        args.project_root, ["*pca*.eigenvec", "*eigenvec*"], "principal components", required=False)
    if covar_path is not None and eigenvec_path is not None:
        hla_covar = build_hla_covariates(covar_path, eigenvec_path, args.expected_hla_n, args.strict)
        hla_covar.to_csv(out_dir / "hla_covariates.csv", index=False)
        LOGGER.info("Wrote HLA covariate table with %d subjects", len(hla_covar))

    kin_path = Path(args.kin0) if args.kin0 else resolve_input(
        args.project_root, ["*.kin0"], "kinship table", required=False)
    if kin_path is not None and grm_prefix is not None and Path(str(grm_prefix) + ".grm.id").is_file():
        id_frame, _ = read_gcta_grm_gz(grm_prefix)
        family = build_family_clusters(id_frame["FID"].astype(str).tolist(), kin_path,
                                       args.kinship_threshold)
        family.to_csv(out_dir / "family_clusters.csv", index=False)
        LOGGER.info("Wrote %d kinship clusters", family["family_id"].nunique())

    if args.trait_cols and args.vc_log_dir:
        trait_names = Path(args.trait_cols).read_text().split()
        vc = parse_null_variance_components(Path(args.vc_log_dir), trait_names)
        vc.to_csv(out_dir / "null_variance_components.csv", index=False)
        LOGGER.info("Wrote null variance components for %d traits", len(vc))

    if args.dose_csv:
        dose = pd.read_csv(args.dose_csv)
        if args.strict and len(dose) != args.expected_hla_n:
            raise ValueError("HLA dosage row count mismatch")
        dose.to_csv(out_dir / "hla_dosage.csv", index=False)

    manifest = []
    for path in sorted(out_dir.iterdir()):
        if path.is_file():
            manifest.append({
                "file": path.name,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            })
    pd.DataFrame(manifest).to_csv(out_dir / "derived_manifest.csv", index=False)
    LOGGER.info("Derived inputs written to %s", out_dir)


if __name__ == "__main__":
    main()
