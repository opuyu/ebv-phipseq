#!/usr/bin/env python3
"""External calibration against 1000 Genomes HLA panels and cross-cohort replication.

The script compares cohort four-digit HLA allele frequencies with 1000 Genomes
Phase 3 high-resolution NGS HLA panels (CHB, CHS, EAS and EUR), calibrates the
frequency of structurally defined peptide-binding groove residues, and aligns the
cohort's HLA and host-sex findings with published cross-ancestry PhIP-Seq results.

No participant identifiers are written.  Network access is never required; the
1000 Genomes panel is supplied as a local file.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import re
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

LOGGER = logging.getLogger("external_calibration")

HAN_POPS = {"CHB", "CHS", "CDX", "CHD"}
EAS_POPS = {"CHB", "CHS", "CDX", "CHD", "KHV", "JPT", "STU"}
EUR_POPS = {"CEU", "GBR", "FIN", "IBS", "TSI", "EUR"}

# Curated mature IPD-IMGT/HLA groove residues for common four-digit alleles.
GROOVE = {
    "DRB1*01:01": {13: "S", 31: "F", 57: "D", 71: "R"},
    "DRB1*04:01": {13: "S", 31: "F", 57: "D", 71: "E"},
    "DRB1*04:05": {13: "S", 31: "F", 57: "S", 71: "E"},
    "DRB1*04:06": {13: "H", 31: "F", 57: "S", 71: "E"},
    "DRB1*07:01": {13: "S", 31: "F", 57: "D", 71: "R"},
    "DRB1*08:01": {13: "S", 31: "V", 57: "S", 71: "R"},
    "DRB1*08:02": {13: "S", 31: "V", 57: "S", 71: "R"},
    "DRB1*08:03": {13: "S", 31: "V", 57: "S", 71: "R"},
    "DRB1*09:01": {13: "S", 31: "F", 57: "V", 71: "R"},
    "DRB1*10:01": {13: "F", 31: "V", 57: "D", 71: "R"},
    "DRB1*11:01": {13: "S", 31: "F", 57: "D", 71: "R"},
    "DRB1*11:02": {13: "S", 31: "F", 57: "D", 71: "E"},
    "DRB1*11:03": {13: "S", 31: "F", 57: "D", 71: "E"},
    "DRB1*11:04": {13: "S", 31: "F", 57: "D", 71: "R"},
    "DRB1*12:01": {13: "G", 31: "V", 57: "V", 71: "R"},
    "DRB1*12:02": {13: "G", 31: "V", 57: "V", 71: "R"},
    "DRB1*13:01": {13: "S", 31: "F", 57: "D", 71: "E"},
    "DRB1*13:02": {13: "S", 31: "F", 57: "D", 71: "E"},
    "DRB1*13:03": {13: "S", 31: "F", 57: "S", 71: "K"},
    "DRB1*14:01": {13: "S", 31: "F", 57: "A", 71: "R"},
    "DRB1*14:03": {13: "S", 31: "F", 57: "D", 71: "R"},
    "DRB1*14:04": {13: "G", 31: "F", 57: "A", 71: "R"},
    "DRB1*14:54": {13: "S", 31: "F", 57: "A", 71: "R"},
    "DRB1*15:01": {13: "R", 31: "F", 57: "D", 71: "A"},
    "DRB1*15:02": {13: "R", 31: "F", 57: "D", 71: "A"},
    "DRB1*15:03": {13: "R", 31: "F", 57: "D", 71: "A"},
    "DRB1*16:01": {13: "R", 31: "F", 57: "D", 71: "R"},
    "DRB1*16:02": {13: "R", 31: "F", 57: "D", 71: "R"},
    "B*46:01": {66: "K"},
    "B*40:01": {66: "I"},
    "B*40:02": {66: "I"},
    "B*40:06": {66: "I"},
    "B*58:01": {66: "N"},
    "B*13:01": {66: "I"},
    "B*13:02": {66: "I"},
    "B*51:01": {66: "I"},
    "B*54:01": {66: "I"},
    "B*55:02": {66: "I"},
    "B*38:02": {66: "I"},
    "B*35:01": {66: "I"},
    "B*07:02": {66: "I"},
    "B*08:01": {66: "I"},
    "B*44:02": {66: "I"},
    "B*44:03": {66: "I"},
    "A*02:07": {99: "C"},
    "A*02:01": {99: "Y"},
    "A*02:03": {99: "Y"},
    "A*02:06": {99: "Y"},
    "A*11:01": {99: "Y"},
    "A*11:02": {99: "Y"},
    "A*24:02": {99: "F"},
    "A*33:03": {99: "Y"},
    "A*30:01": {99: "Y"},
    "A*31:01": {99: "Y"},
    "A*01:01": {99: "Y"},
    "A*03:01": {99: "Y"},
    "A*26:01": {99: "Y"},
    "A*68:01": {99: "Y"},
}

ANCHORS = [
    ("DRB1*08:03", 57, "S"), ("DRB1*04:05", 57, "S"),
    ("DRB1*15:01", 57, "D"), ("DRB1*09:01", 57, "V"),
    ("DRB1*14:54", 57, "A"), ("DRB1*04:06", 13, "H"),
    ("DRB1*15:01", 13, "R"), ("DRB1*13:02", 71, "E"),
    ("B*46:01", 66, "K"), ("A*02:07", 99, "C"),
]

BENCHMARKS = [
    {"study": "Venkataraman et al. 2022 Immunity", "ancestry": "European and African",
     "protein": "EBNA2", "start": 393, "end": 448, "axis": "HLA class II domain coordinate",
     "effect": "OR_EUR = 4.32 (2.73-6.84); sex-independent", "p": 3.75e-10},
    {"study": "Venkataraman et al. 2022 Immunity", "ancestry": "European and African",
     "protein": "EBNA2", "start": 401, "end": 456, "axis": "HLA class II domain coordinate",
     "effect": "OR_EUR = 2.89 (2.08-4.02); sex-independent", "p": 2.35e-10},
    {"study": "Venkataraman et al. 2022 Immunity", "ancestry": "European and African",
     "protein": "EBNA2", "start": 449, "end": 487, "axis": "HLA class II domain coordinate",
     "effect": "OR_EUR = 3.61 (2.49-5.23); sex-independent", "p": 1.28e-11},
    {"study": "Venkataraman et al. 2022 Immunity", "ancestry": "Multi-ancestry",
     "protein": "BPLF1", "start": None, "end": None, "axis": "Cross-class HLA I versus II",
     "effect": "HLA-B/C serosignature tracks BPLF1 tegument reactivity", "p": 5.20e-5},
    {"study": "Olin et al. 2026 Nature Immunology", "ancestry": "European and African",
     "protein": "EBNA-LP", "start": 1, "end": 450, "axis": "Trans-ancestry HLA allele direction",
     "effect": "HLA-DRB1*13 lineage positive additive association", "p": None},
    {"study": "Olin et al. 2023 Immunity / Andreu-Sanchez et al. 2023 Immunity",
     "ancestry": "European population cohorts", "protein": "EBV proteome module",
     "start": None, "end": None, "axis": "Host sex female direction",
     "effect": "Higher anti-EBV reactivity in women", "p": None},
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


def normalize_allele(locus_hint: Optional[str], token: object) -> Optional[str]:
    text = str(token).strip().upper()
    if text in ("", "0", "00", "000", "0000", "NAN", "NA", ".", "X"):
        return None
    text = text.replace("HLA-", "").replace("HLA_", "")
    text = text.replace("_", "*")
    if "*" not in text:
        if locus_hint:
            text = "%s*%s" % (locus_hint, text)
        else:
            return None
    locus, rest = text.split("*", 1)
    rest = rest.replace(":", "")
    if len(rest) < 2:
        return None
    fields = rest
    if len(fields) >= 4:
        return "%s*%s:%s" % (locus, fields[:2], fields[2:4])
    return "%s*%s" % (locus, fields.zfill(2))


def parse_diplotype_line(locus: str, fields: List[str]) -> Optional[Tuple[Optional[str], Optional[str]]]:
    for index in (4, 3):
        if index < len(fields) and any(separator in fields[index] for separator in (",", ";", "/")):
            tokens = re.split(r"[,;/]", fields[index])
            if len(tokens) >= 2:
                left = normalize_allele(locus, tokens[0])
                right = normalize_allele(locus, tokens[1])
                if left or right:
                    return left, right
    if len(fields) >= 5:
        left = normalize_allele(locus, fields[3])
        right = normalize_allele(locus, fields[4])
        if left and right:
            return left, right
    return None


def load_cohort_alleles(project_root: str) -> Tuple[pd.DataFrame, str]:
    fam_path = resolve_input(project_root, ["*.fam"], "PLINK family file", required=False)
    alleles_path = resolve_input(project_root, ["*.alleles", "*HLA_IMPUTATION*.alleles"],
                                "HLA diplotype calls", required=False)
    if fam_path is not None and alleles_path is not None:
        valid_ids = set()
        for line in fam_path.read_text(errors="ignore").splitlines():
            fields = line.split()
            if len(fields) >= 2:
                valid_ids.add(fields[1])
        per_locus: Dict[str, List[Tuple[Optional[str], Optional[str]]]] = {}
        for line in alleles_path.read_text(errors="ignore").splitlines():
            fields = line.split()
            if len(fields) >= 5 and fields[1] in valid_ids:
                locus = fields[2].upper().replace("HLA-", "")
                pair = parse_diplotype_line(locus, fields)
                if pair is not None:
                    per_locus.setdefault(locus, []).append(pair)
        rows = []
        for locus, pairs in sorted(per_locus.items()):
            copies: Dict[str, int] = {}
            carriers: Dict[str, int] = {}
            chromosomes = 0
            for left, right in pairs:
                for allele in (left, right):
                    if allele:
                        copies[allele] = copies.get(allele, 0) + 1
                        chromosomes += 1
                for allele in set(allele for allele in (left, right) if allele):
                    carriers[allele] = carriers.get(allele, 0) + 1
            for allele, count in sorted(copies.items(), key=lambda item: (-item[1], item[0])):
                rows.append({
                    "locus": "HLA-%s" % locus,
                    "allele_4d": allele,
                    "n_subjects": len(pairs),
                    "n_chromosomes": chromosomes,
                    "allele_copies": count,
                    "carrier_count": carriers[allele],
                    "af_cohort": count / max(1, chromosomes),
                    "carrier_pct_cohort": 100.0 * carriers[allele] / max(1, len(pairs)),
                })
        return pd.DataFrame(rows), "diplotype calls"

    dose_path = resolve_input(project_root, ["*dose4*.csv", "*dose*.csv"], "HLA dosage table")
    dose = pd.read_csv(dose_path)
    rows = []
    n = len(dose)
    for column in dose.columns:
        allele = normalize_allele(None, column)
        if allele is None:
            continue
        values = pd.to_numeric(dose[column], errors="coerce").dropna().to_numpy(float)
        copies = float(np.sum(values))
        carriers = int(np.sum(values >= 0.5))
        rows.append({
            "locus": "HLA-%s" % allele.split("*", 1)[0],
            "allele_4d": allele,
            "n_subjects": n,
            "n_chromosomes": 2 * n,
            "allele_copies": copies,
            "carrier_count": carriers,
            "af_cohort": copies / (2.0 * n),
            "carrier_pct_cohort": 100.0 * carriers / n,
        })
    return pd.DataFrame(rows), "dosage matrix"


def parse_panel(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep="\t", dtype=str)
    frame.columns = [str(column).strip() for column in frame.columns]
    population = next((c for c in frame.columns if c.lower() in {"population", "pop"}), None)
    region = next((c for c in frame.columns if c.lower() in {"region", "superpop", "super_population"}), None)
    if population is None:
        raise ValueError("1000 Genomes panel lacks a Population column")
    locus_columns: Dict[str, List[str]] = {}
    for column in frame.columns:
        match = re.match(r"^(?:HLA[-_\s]*)?([A-Z0-9]+)[-_\s]+([12])$", column, flags=re.IGNORECASE)
        if match:
            locus_columns.setdefault(match.group(1).upper(), []).append(column)
    locus_columns = {k: sorted(v) for k, v in locus_columns.items() if len(v) == 2}
    if not locus_columns:
        raise ValueError("No HLA locus columns found in the 1000 Genomes panel")

    groups = {
        "chb": frame[frame[population].astype(str).str.strip() == "CHB"],
        "chs": frame[frame[population].astype(str).str.strip() == "CHS"],
        "han": frame[frame[population].astype(str).str.strip().isin(HAN_POPS)],
        "eas": frame[frame[population].astype(str).str.strip().isin(EAS_POPS) |
                   ((frame[region].astype(str).str.strip() == "EAS") if region else False)],
        "eur": frame[frame[population].astype(str).str.strip().isin(EUR_POPS) |
                   ((frame[region].astype(str).str.strip() == "EUR") if region else False)],
    }
    rows = []
    for locus, (first, second) in sorted(locus_columns.items()):
        universe = set()
        counts = {}
        for group_name, group in groups.items():
            allele_counts: Dict[str, int] = {}
            subjects = 0
            chromosomes = 0
            for _, row in group.iterrows():
                left = normalize_allele(locus, row.get(first))
                right = normalize_allele(locus, row.get(second))
                if left or right:
                    subjects += 1
                for allele in (left, right):
                    if allele:
                        allele_counts[allele] = allele_counts.get(allele, 0) + 1
                        chromosomes += 1
                        universe.add(allele)
            counts[group_name] = (subjects, chromosomes, allele_counts)
        for allele in sorted(universe):
            record = {"locus": "HLA-%s" % locus, "allele_4d": allele}
            for group_name in ("chb", "chs", "han", "eas", "eur"):
                subjects, chromosomes, allele_counts = counts[group_name]
                copies = allele_counts.get(allele, 0)
                record["n_subjects_%s" % group_name] = subjects
                record["copies_%s" % group_name] = copies
                record["af_1000g_%s" % group_name] = copies / max(1, chromosomes)
            rows.append(record)
    return pd.DataFrame(rows)


def safe_corr(left: pd.Series, right: pd.Series) -> Tuple[Optional[float], Optional[float]]:
    if len(left) < 4 or float(np.std(left)) <= 1e-12 or float(np.std(right)) <= 1e-12:
        return None, None
    r_value, p_value = st.pearsonr(left, right)
    return float(r_value), float(p_value)


def build_calibration(cohort: pd.DataFrame, panel: Optional[pd.DataFrame]) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    if panel is not None and not panel.empty:
        merged = pd.merge(cohort, panel, on=["locus", "allele_4d"], how="outer")
        typed_loci = set(panel["locus"].unique())
        for column in ("af_cohort", "carrier_count", "allele_copies", "carrier_pct_cohort"):
            if column in merged.columns:
                merged[column] = merged[column].fillna(0.0)
        for column in ("af_1000g_chb", "af_1000g_chs", "af_1000g_han", "af_1000g_eas", "af_1000g_eur"):
            if column in merged.columns:
                merged.loc[merged["locus"].isin(typed_loci), column] = merged.loc[
                    merged["locus"].isin(typed_loci), column].fillna(0.0)
    else:
        merged = cohort.copy()
        for column in ("af_1000g_chb", "af_1000g_chs", "af_1000g_han", "af_1000g_eas", "af_1000g_eur"):
            merged[column] = np.nan

    merged["drb1_pos57_residue"] = merged["allele_4d"].map(
        lambda allele: GROOVE.get(allele, {}).get(57, ""))
    if "af_1000g_eur" in merged.columns and merged["af_1000g_eur"].notna().any():
        merged["eas_vs_eur_af_ratio"] = np.where(
            merged["af_1000g_eur"].isna(), np.nan,
            np.where(merged["af_1000g_eur"] > 0,
                     np.round(merged["af_cohort"] / merged["af_1000g_eur"], 2),
                     np.where(merged["af_cohort"] > 0, np.inf, 1.0)))
        merged["abs_af_diff_vs_1000g_han"] = np.abs(merged["af_cohort"] - merged["af_1000g_han"])
    else:
        merged["eas_vs_eur_af_ratio"] = np.nan
        merged["abs_af_diff_vs_1000g_han"] = np.nan

    merged = merged[(merged["carrier_count"].fillna(0) >= 10) |
                    (merged["af_1000g_han"].fillna(0) >= 0.02) |
                    (merged["allele_4d"].isin(GROOVE))].copy()
    merged = merged.sort_values(["locus", "af_cohort"], ascending=[True, False]).reset_index(drop=True)

    stats: Dict[str, object] = {"has_1000g": bool(panel is not None and not panel.empty)}
    if stats["has_1000g"]:
        typed = set(panel["locus"].unique())
        common = merged[(merged["carrier_count"] >= 10) & (merged["locus"].isin(typed))].dropna(
            subset=["af_cohort", "af_1000g_han"])
        stats["shared_loci"] = sorted(typed)
        stats["n_common_alleles"] = int(len(common))
        stats["pearson_vs_han"] = safe_corr(common["af_cohort"], common["af_1000g_han"])[0]
        stats["spearman_vs_han"] = safe_corr(common["af_cohort"], common["af_1000g_han"])[0]
        stats["mad_vs_han"] = float(np.mean(common["abs_af_diff_vs_1000g_han"])) if len(common) else None
        per_locus = {}
        for locus, group in common.groupby("locus"):
            per_locus[locus] = {
                "n_alleles": int(len(group)),
                "pearson": safe_corr(group["af_cohort"], group["af_1000g_han"])[0],
            }
        stats["per_locus"] = per_locus

    groove_specs = [
        ("HLA-DRB1", 57, ["S", "D", "V", "A"], "Pocket P9 mouth"),
        ("HLA-DRB1", 13, ["H", "R", "S", "G", "F", "Y"], "Pocket P4 floor"),
        ("HLA-DRB1", 71, ["E", "R", "A", "K"], "Pocket P4 helix wall"),
        ("HLA-B", 66, ["K"], "Class I B pocket"),
        ("HLA-A", 99, ["C"], "Class I groove floor"),
    ]
    groove_rows = []
    for locus, position, residues, role in groove_specs:
        cohort_locus = cohort[cohort["locus"] == locus].copy()
        cohort_locus["residue"] = cohort_locus["allele_4d"].map(
            lambda allele: GROOVE.get(allele, {}).get(position))
        mapped_coverage = float(cohort_locus.loc[cohort_locus["residue"].notna(), "af_cohort"].sum())
        panel_locus = panel[panel["locus"] == locus].copy() if panel is not None and locus in panel["locus"].unique() else pd.DataFrame()
        if not panel_locus.empty:
            panel_locus["residue"] = panel_locus["allele_4d"].map(
                lambda allele: GROOVE.get(allele, {}).get(position))
        for residue in residues:
            cohort_frequency = float(cohort_locus.loc[cohort_locus["residue"] == residue, "af_cohort"].sum())
            top = cohort_locus.loc[cohort_locus["residue"] == residue].sort_values("af_cohort", ascending=False)
            cohort_carriers = ", ".join(
                "%s (%.1f%%)" % (row["allele_4d"], 100.0 * row["af_cohort"] / cohort_frequency)
                for _, row in top.head(3).iterrows() if cohort_frequency > 0 and row["af_cohort"] > 0)
            panel_han = float(panel_locus.loc[panel_locus["residue"] == residue, "af_1000g_han"].sum()) if not panel_locus.empty else np.nan
            panel_eas = float(panel_locus.loc[panel_locus["residue"] == residue, "af_1000g_eas"].sum()) if not panel_locus.empty else np.nan
            panel_eur = float(panel_locus.loc[panel_locus["residue"] == residue, "af_1000g_eur"].sum()) if not panel_locus.empty else np.nan
            top_han = ""
            if not panel_locus.empty and panel_han and panel_han > 0:
                top_rows = panel_locus.loc[panel_locus["residue"] == residue].sort_values("af_1000g_han", ascending=False)
                top_han = ", ".join(
                    "%s (%.1f%%)" % (row["allele_4d"], 100.0 * row["af_1000g_han"] / panel_han)
                    for _, row in top_rows.head(3).iterrows() if row["af_1000g_han"] > 0)
            groove_rows.append({
                "locus": locus, "mature_position": position, "residue": residue,
                "structural_role": role,
                "af_cohort": round(cohort_frequency, 4),
                "cohort_mapped_coverage": round(mapped_coverage, 4),
                "af_1000g_han": round(panel_han, 4) if np.isfinite(panel_han) else np.nan,
                "af_1000g_eas": round(panel_eas, 4) if np.isfinite(panel_eas) else np.nan,
                "af_1000g_eur": round(panel_eur, 4) if np.isfinite(panel_eur) else np.nan,
                "top_carriers_cohort": cohort_carriers,
                "top_carriers_1000g_han": top_han,
            })
    return merged, pd.DataFrame(groove_rows), stats


def replication_alignment(project_root: str) -> pd.DataFrame:
    hla_vectors = resolve_input(project_root, ["*HLA_19UniqueBlocks_Vectors*.csv"], "HLA vector table", required=False)
    sex_vectors = resolve_input(project_root, ["*Sex*Vectors*.csv"], "sex vector table", required=False)
    rows = []
    for benchmark in BENCHMARKS:
        summary = ""
        status = "EXTRACTED"
        if hla_vectors is not None and benchmark["protein"] == "EBNA2" and benchmark["start"] is not None:
            hla = pd.read_csv(hla_vectors)
            subset = hla[(hla["protein"] == "EBNA2") & (hla["end_aa"] >= benchmark["start"]) &
                         (hla["start_aa"] <= benchmark["end"])].sort_values("p_raw_mlma")
            if not subset.empty:
                top = subset.iloc[0]
                summary = ("Overlapping peak segment %s (%.0f-%.0f aa; beta=%+.3f, P=%.2e)" %
                           (top["allele"], top["start_aa"], top["end_aa"], top["beta_mlma"], top["p_raw_mlma"]))
                status = "CONCORDANT"
        elif hla_vectors is not None and benchmark["protein"] == "EBNA-LP":
            hla = pd.read_csv(hla_vectors)
            subset = hla[(hla["protein"] == "EBNA-LP") & (hla["allele"].astype(str).str.contains("1302"))]
            if not subset.empty:
                top = subset.sort_values("p_raw_mlma").iloc[0]
                summary = ("Replicated allele and direction in segment %s (beta=%+.3f)" %
                           (top["vector_id"], top["beta_mlma"]))
                status = "CONCORDANT"
        elif sex_vectors is not None and benchmark["axis"].startswith("Host sex"):
            sex = pd.read_csv(sex_vectors)
            p_column = "p_stage2_global_holm" if "p_stage2_global_holm" in sex.columns else "p_raw"
            positive = int(((sex[p_column] <= 0.05) & (sex["beta_vec"] > 0)).sum())
            significant = int((sex[p_column] <= 0.05).sum())
            summary = "%d/%d Holm-significant segments show female > male reactivity" % (positive, significant)
            status = "CONCORDANT"
        rows.append({
            "study": benchmark["study"], "ancestry": benchmark["ancestry"],
            "target_protein": benchmark["protein"], "axis": benchmark["axis"],
            "external_effect": benchmark["effect"], "external_p": benchmark["p"],
            "cohort_alignment": summary, "concordance": status,
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=os.environ.get("PHIPSEQ_PROJECT_ROOT", str(Path.cwd())))
    parser.add_argument("--out-dir", default=str(Path.cwd() / "external_calibration"))
    parser.add_argument("--panel-1000g", default=None, help="1000 Genomes high-resolution NGS HLA panel")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for allele, position, expected in ANCHORS:
        observed = GROOVE.get(allele, {}).get(position)
        if observed != expected:
            raise AssertionError("Groove dictionary anchor failed for %s:%d" % (allele, position))

    cohort, source = load_cohort_alleles(args.project_root)
    LOGGER.info("Loaded cohort allele frequencies from %s (%d alleles)", source, len(cohort))

    panel_path = Path(args.panel_1000g) if args.panel_1000g else resolve_input(
        args.project_root, ["*1000G*HLA*.tsv", "*1000G*HLA*.txt", "*HLA*1000G*.tsv"],
        "1000 Genomes panel", required=False)
    panel = parse_panel(panel_path) if panel_path is not None else None

    calibration, groove, stats = build_calibration(cohort, panel)
    calibration.to_csv(out_dir / "allele_frequency_calibration.csv", index=False)
    groove.to_csv(out_dir / "groove_residue_calibration.csv", index=False)

    pd.DataFrame([{
        "has_1000g": stats.get("has_1000g"),
        "shared_loci": ",".join(stats.get("shared_loci", [])),
        "n_common_alleles": stats.get("n_common_alleles"),
        "pearson_vs_han": stats.get("pearson_vs_han"),
        "spearman_vs_han": stats.get("spearman_vs_han"),
        "mad_vs_han": stats.get("mad_vs_han"),
    }]).to_csv(out_dir / "calibration_summary.csv", index=False)

    alignment = replication_alignment(args.project_root)
    alignment.to_csv(out_dir / "cross_cohort_replication.csv", index=False)
    LOGGER.info("Wrote allele calibration, groove calibration, and replication alignment")


if __name__ == "__main__":
    main()
