#!/usr/bin/env python3
"""Whole-protein HLA allele association with a leave-chromosome-6 mixed linear model.

The analysis builds a pseudo-genotype file from HLA diplotypes (four-digit and
two-digit resolution), runs GCTA mixed linear model association (MLMA) for every
trait-allele pair using a genetic relationship matrix that excludes chromosome 6,
and aggregates robust p-values with Bonferroni and Benjamini-Hochberg correction.

External binaries are parameterised (--gcta-bin and --plink2-bin).  If PLINK2 is
available and a genome-wide genotype file plus a chromosome-6 variant list are
provided, the leave-chromosome-6 genotype set is built first; otherwise an existing
leave-chromosome-6 GRM is used.

Only summary statistics are written; participant identifiers never appear in output.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import struct
import subprocess
import tempfile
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

LOGGER = logging.getLogger("whole_protein_hla_mlma")

LOCI = ["A", "B", "C", "DPA1", "DPB1", "DQA1", "DQB1", "DRB1"]
HPED_COLUMNS = ["FID", "IID", "PID", "MID", "Sex", "Phe"] + [
    "%s_%d" % (locus, copy) for locus in LOCI for copy in (1, 2)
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


def normalize_allele(token: object) -> str:
    text = str(token).strip().replace(":", "")
    if text in ("", "0", "00", "000", "0000", "NA", "nan"):
        return ""
    if len(text) < 4:
        text = text.zfill(4)
    return text


def read_hped(path: Path) -> pd.DataFrame:
    rows = [line.split() for line in path.read_text(encoding="utf-8", errors="ignore").splitlines()
            if line.strip()]
    if rows and rows[0][0] == "FID":
        rows = rows[1:]
    if not rows:
        raise ValueError("Empty HLA diplotype table: %s" % path)
    if len(rows[0]) != len(HPED_COLUMNS):
        raise ValueError("Unexpected HLA diplotype column count %d (expected %d)" %
                         (len(rows[0]), len(HPED_COLUMNS)))
    frame = pd.DataFrame(rows, columns=HPED_COLUMNS)
    for column in HPED_COLUMNS[6:]:
        frame[column] = frame[column].map(normalize_allele)
    frame["FID"] = frame["FID"].astype(str)
    return frame


def build_dosage(frame: pd.DataFrame, level: str) -> pd.DataFrame:
    records = []
    for locus in LOCI:
        for _, row in frame.iterrows():
            copies = [normalize_allele(row["%s_1" % locus]), normalize_allele(row["%s_2" % locus])]
            for allele in copies:
                if allele:
                    records.append((row["FID"], locus, allele))
    long = pd.DataFrame(records, columns=["FID", "locus", "allele"])
    long["key"] = long["allele"].str[:2] if level == "2digit" else long["allele"]
    wide = (long.groupby(["FID", "locus", "key"]).size()
            .unstack(["locus", "key"], fill_value=0))
    wide.columns = ["%s_%s" % (locus, key) for locus, key in wide.columns]
    return wide.reset_index()


def write_pseudo_bfile(prefix: Path, identifiers: List[str], allele_names: List[str],
                       dosage: np.ndarray) -> None:
    """Write a PLINK bed/bim/fam triplet encoding additive HLA dosage."""
    n, m = dosage.shape
    with open(str(prefix) + ".fam", "w") as handle:
        for identifier in identifiers:
            handle.write("%s\t%s\t0\t0\t0\t-9\n" % (identifier, identifier))
    with open(str(prefix) + ".bim", "w") as handle:
        for name in allele_names:
            handle.write("6\t%s\t0\t0\tG\tA\n" % name)
    codes = np.full((n, m), 1, dtype=np.uint8)
    codes[dosage == 2] = 0
    codes[dosage == 1] = 2
    codes[dosage == 0] = 3
    with open(str(prefix) + ".bed", "wb") as handle:
        handle.write(struct.pack("BBB", 0x6C, 0x1B, 0x01))
        for column in range(m):
            values = codes[:, column]
            padding = (-n) % 4
            values = np.concatenate([values, np.ones(padding, dtype=np.uint8)])
            packed = (values[0::4] | (values[1::4] << 2) |
                      (values[2::4] << 4) | (values[3::4] << 6)).astype(np.uint8)
            handle.write(packed.tobytes())


def get_binary(path: Optional[str], name: str) -> Optional[str]:
    if path:
        return path
    return shutil.which(name)


def run_command(command: List[str], label: str) -> subprocess.CompletedProcess:
    LOGGER.info("Running %s: %s", label, " ".join(command))
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError("%s failed with exit code %d\nstdout: %s\nstderr: %s" %
                           (label, result.returncode, result.stdout[-2000:], result.stderr[-2000:]))
    return result


def parse_variance_components(log_path: Path) -> Tuple[float, float]:
    text = log_path.read_text(errors="ignore") if log_path.is_file() else ""
    matches = re.findall(r"^\s*\d+\s+(-?[\d.]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)",
                         text, re.MULTILINE)
    if not matches:
        return float("nan"), float("nan")
    return float(matches[-1][1]), float(matches[-1][2])


def build_leave_chromosome_six_grm(plink2: Optional[str], gcta: str,
                                   bfile: Path, chromosome_six_variants: Path,
                                   work_dir: Path) -> Path:
    """Create a chromosome-6-free genotype set, then a GCTA GRM prefix."""
    filtered_prefix = work_dir / "genotypes_nochr6"
    if plink2:
        run_command([
            plink2, "--bfile", str(bfile), "--exclude", str(chromosome_six_variants),
            "--make-bed", "--out", str(filtered_prefix),
        ], "PLINK2 chromosome-6 exclusion")
    run_command([
        gcta, "--bfile", str(filtered_prefix), "--autosome",
        "--make-grm-gz", "--out", str(work_dir / "grm_nochr6"),
    ], "GCTA GRM construction")
    return work_dir / "grm_nochr6"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=os.environ.get("PHIPSEQ_PROJECT_ROOT", str(Path.cwd())))
    parser.add_argument("--out-dir", default=str(Path.cwd() / "hla_mlma"))
    parser.add_argument("--gcta-bin", default=os.environ.get("GCTA_BIN", "gcta64"))
    parser.add_argument("--plink2-bin", default=os.environ.get("PLINK2_BIN", "plink2"))
    parser.add_argument("--hped", default=None, help="HLA diplotype table")
    parser.add_argument("--traits", default=None, help="Trait table with one row per participant")
    parser.add_argument("--qcovar", default=None, help="Quantitative covariate table")
    parser.add_argument("--grm-prefix", default=None, help="Existing leave-chromosome-6 GRM")
    parser.add_argument("--genome-bfile", default=None, help="Genome-wide PLINK genotype file")
    parser.add_argument("--chr6-variants", default=None, help="Variant list to exclude chromosome 6")
    parser.add_argument("--level", default="4digit", choices=("4digit", "2digit"))
    parser.add_argument("--min-carriers", type=int, default=10)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--expected-traits", type=int, default=103)
    parser.add_argument("--expected-alleles-4digit", type=int, default=122)
    parser.add_argument("--expected-alleles-2digit", type=int, default=75)
    parser.add_argument("--skip-run", action="store_true", help="Prepare inputs without running GCTA")
    parser.add_argument("--keep-work-dir", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    hped_path = Path(args.hped) if args.hped else resolve_input(
        args.project_root, ["*.hped", "*HLA_IMPUTATION*.hped"], "HLA diplotype table")
    traits_path = Path(args.traits) if args.traits else resolve_input(
        args.project_root, ["*traits*dedup*.csv", "*traits*.csv"], "trait table")
    qcovar_path = Path(args.qcovar) if args.qcovar else resolve_input(
        args.project_root, ["*qcovar*.txt", "*covar*.txt"], "covariate table")

    hped = read_hped(hped_path)
    dosage = build_dosage(hped, args.level)

    traits = pd.read_csv(traits_path, encoding="utf-8-sig", dtype={"FID": str})
    trait_columns = [c for c in traits.columns if c not in ("FID", "IID")]
    merged = traits.merge(dosage, on="FID", how="inner").set_index("FID")
    covar = pd.read_csv(qcovar_path, sep="\t", dtype={"FID": str})
    covar_columns = [c for c in covar.columns if c not in ("FID", "IID")]

    allele_columns = [c for c in merged.columns if c.startswith(tuple("%s_" % locus for locus in LOCI))]
    carriers = np.sum(merged[allele_columns].to_numpy(dtype=float) > 0, axis=0)
    kept = [name for name, count in zip(allele_columns, carriers) if count >= args.min_carriers]
    LOGGER.info("%s dosage: %d alleles retained from %d", args.level, len(kept), len(allele_columns))
    if args.level == "4digit":
        expected = args.expected_alleles_4digit
    else:
        expected = args.expected_alleles_2digit
    if expected and len(kept) != expected:
        LOGGER.warning("Retained allele count %d differs from the reference count %d",
                       len(kept), expected)

    identifiers = merged.index.astype(str).tolist()
    trait_table = merged[trait_columns].apply(pd.to_numeric, errors="coerce").reset_index()

    pheno_path = out_dir / "phenotypes.tsv"
    pheno = trait_table[["FID"] + trait_columns].copy()
    pheno.insert(1, "IID", pheno["FID"])
    pheno.to_csv(pheno_path, sep="\t", index=False, na_rep="NA")

    covar_path_out = out_dir / "covariates.tsv"
    cov = covar.set_index("FID").reindex(identifiers).reset_index()
    missing = [name for name in identifiers if name not in set(covar["FID"].astype(str))]
    if missing:
        raise ValueError("%d genotyped participants are missing covariates" % len(missing))
    cov = cov[["FID"] + covar_columns].copy()
    cov.insert(1, "IID", cov["FID"])
    cov.to_csv(covar_path_out, sep="\t", index=False, na_rep="NA")

    if args.grm_prefix:
        grm_prefix = Path(args.grm_prefix)
    else:
        found = resolve_input(args.project_root, ["*nochr6.grm.gz"], "leave-chromosome-6 GRM", required=False)
        grm_prefix = found.with_suffix("").with_suffix("") if found else None
    if grm_prefix is None:
        if not args.genome_bfile or not args.chr6_variants:
            raise FileNotFoundError(
                "No leave-chromosome-6 GRM found. Provide --grm-prefix or "
                "--genome-bfile together with --chr6-variants."
            )
        if args.skip_run:
            raise FileNotFoundError("GRM construction requires GCTA; run without --skip-run")
        work_dir = Path(tempfile.mkdtemp(prefix="mlma_work_"))
        grm_prefix = build_leave_chromosome_six_grm(
            get_binary(args.plink2_bin, "plink2"), args.gcta_bin,
            Path(args.genome_bfile), Path(args.chr6_variants), work_dir)
    if not Path(str(grm_prefix) + ".grm.gz").is_file():
        raise FileNotFoundError("GCTA GRM prefix not found: %s" % grm_prefix)

    grm_id_path = Path(str(grm_prefix) + ".grm.id")
    grm_ids = pd.read_csv(grm_id_path, sep=r"\s+", header=None, names=["FID", "IID"], dtype=str)
    order = grm_ids["FID"].astype(str).tolist()
    if not set(order).issubset(set(identifiers)):
        raise ValueError("GRM identifiers are not a subset of the phenotype table")
    reordered = pheno.set_index("FID").reindex(order).reset_index()
    if "IID" in reordered.columns:
        reordered = reordered.drop(columns=["IID"])
    reordered.insert(1, "IID", reordered["FID"])
    reordered_path = out_dir / "phenotypes_aligned.tsv"
    reordered.to_csv(reordered_path, sep="\t", index=False, na_rep="NA")
    cov_aligned = cov.set_index("FID").reindex(order).reset_index()
    if "IID" in cov_aligned.columns:
        cov_aligned = cov_aligned.drop(columns=["IID"])
    cov_aligned.insert(1, "IID", cov_aligned["FID"])
    cov_aligned_path = out_dir / "covariates_aligned.tsv"
    cov_aligned.to_csv(cov_aligned_path, sep="\t", index=False, na_rep="NA")

    allele_table = merged.loc[order, kept].to_numpy(dtype=np.float64)
    pseudo_prefix = out_dir / ("hla_%s" % args.level)
    write_pseudo_bfile(pseudo_prefix, order, kept, allele_table)

    if args.skip_run:
        LOGGER.info("Inputs prepared; GCTA run skipped")
        return

    gcta = get_binary(args.gcta_bin, "gcta64")
    if gcta is None:
        raise FileNotFoundError("GCTA binary not found; pass --gcta-bin")
    results_dir = out_dir / ("gcta_%s" % args.level)
    results_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []
    null_components: Dict[str, Tuple[float, float]] = {}
    for trait_index, trait in enumerate(trait_columns, start=1):
        safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", trait)
        output = results_dir / safe_name
        command = [
            gcta, "--bfile", str(pseudo_prefix), "--grm-gz", str(grm_prefix),
            "--pheno", str(reordered_path), "--mpheno", str(trait_index),
            "--qcovar", str(cov_aligned_path), "--mlma",
            "--threads", str(args.threads), "--out", str(output),
        ]
        run_command(command, "GCTA MLMA for %s" % trait)
        mlma_path = Path(str(output) + ".mlma")
        if not mlma_path.is_file():
            LOGGER.warning("Missing MLMA output for %s", trait)
            continue
        table = pd.read_csv(mlma_path, sep=r"\s+")
        table = table.rename(columns={"SNP": "allele", "b": "beta", "se": "se", "p": "p"})
        table["trait"] = trait
        rows.append(table)
        null_components[trait] = parse_variance_components(Path(str(output) + ".log"))

    if not rows:
        raise RuntimeError("No MLMA results were produced")
    combined = pd.concat(rows, ignore_index=True)
    fam = len(trait_columns) * len(kept)
    if fam != len(combined):
        LOGGER.warning("Test count %d differs from trait x allele product %d", len(combined), fam)
    pvalues = combined["p"].astype(float).to_numpy()
    combined["bonferroni"] = np.minimum(1.0, pvalues * fam)
    order = np.argsort(pvalues)
    ranked = pvalues[order]
    adjusted = np.empty_like(pvalues)
    adjusted[order] = np.clip(np.minimum.accumulate((ranked * len(pvalues) / np.arange(1, len(pvalues) + 1))[::-1])[::-1], 0.0, 1.0)
    combined["q_bh"] = adjusted
    combined.to_csv(out_dir / ("lmm_%s_all.csv" % args.level), index=False)

    summary = {
        "level": args.level,
        "traits": len(trait_columns),
        "alleles": len(kept),
        "tests": int(len(combined)),
        "bonferroni_threshold": 0.05 / fam if fam else None,
        "n_bonferroni_significant": int(np.sum(combined["bonferroni"] < 0.05)),
        "n_bh_significant": int(np.sum(combined["q_bh"] < 0.05)),
        "min_p": float(np.min(pvalues)),
        "null_variance_components": {trait: {"VG": vg, "VE": ve} for trait, (vg, ve) in null_components.items()},
    }
    with open(out_dir / ("lmm_%s_summary.json" % args.level), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    LOGGER.info("Wrote %d MLMA tests; Bonferroni=%d, BH=%d", int(len(combined)),
                summary["n_bonferroni_significant"], summary["n_bh_significant"])


if __name__ == "__main__":
    main()
