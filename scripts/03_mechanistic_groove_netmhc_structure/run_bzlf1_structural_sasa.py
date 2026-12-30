#!/usr/bin/env python3
"""BZLF1 structural solvent accessibility and dimer-interface burial analysis.

The lytic switch protein BZLF1 is partitioned into twelve contiguous segments.
For each segment the script reports pLDDT and per-residue solvent-accessible
surface area from full-length Boltz-1 monomer and homodimer models, together with
the corrected dimer-interface buried fraction:

    (SASA of subunit A in isolation - SASA of subunit A in the complex)
    / SASA of subunit A in isolation

The historical ratio based on the complex SASA only is deliberately not used.
Experimental coordinates from PDB 2C9N provide a crystallographic reference for
residues 178-236.  Structural features are aligned with the host-sex segment
effects.

Biopython is imported lazily and is required only when CIF/PDB coordinates are
recomputed.  Outputs contain aggregate structural and effect statistics only.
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
    import scipy.stats as st
except ImportError:
    st = None

LOGGER = logging.getLogger("bzlf1_structural_sasa")

FEATURES = [
    "plddt_monomer", "sasa_monomer", "plddt_dimer_complex", "sasa_dimer_complex",
    "plddt_dimer_a_alone", "sasa_dimer_a_alone", "sasa_buried",
    "true_dimer_interface_buried_frac", "dimer_plddt_gain", "block_mid",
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


def load_structure(path: Path):
    from Bio.PDB import MMCIFParser, PDBParser  # lazy import
    if path.suffix.lower() == ".cif":
        parser = MMCIFParser(QUIET=True)
    else:
        parser = PDBParser(QUIET=True)
    return parser.get_structure(path.stem[:8], str(path))


def per_residue_sasa(structure, chain_ids: Sequence[str]) -> Dict[int, Tuple[float, float]]:
    """Return residue -> (pLDDT from CA B-factor, SASA) for selected chains."""
    from Bio.PDB.SASA import ShrakeRupley
    calculator = ShrakeRupley()
    calculator.compute(structure, level="R")
    output: Dict[int, List[Tuple[float, float]]] = {}
    for chain in structure[0]:
        if chain.id not in set(chain_ids):
            continue
        for residue in chain:
            if residue.id[0] != " ":
                continue
            calcium = residue["CA"] if "CA" in residue else None
            plddt = float(calcium.bfactor) if calcium is not None else np.nan
            output.setdefault(int(residue.id[1]), []).append((plddt, float(residue.sasa)))
    return {key: (float(np.nanmean([item[0] for item in values])),
                  float(np.nanmean([item[1] for item in values])))
            for key, values in output.items()}


def detach_other_chains(structure, keep: str):
    import copy
    subset = copy.deepcopy(structure)
    for chain in list(subset[0]):
        if chain.id != keep:
            subset[0].detach_child(chain.id)
    return subset


def block_statistics(residues: Dict[int, Tuple[float, float]], start: int, end: int) -> Tuple[float, float]:
    values = [residues[position] for position in range(start, end + 1) if position in residues]
    if not values:
        return np.nan, np.nan
    return float(np.mean([value[0] for value in values])), float(np.mean([value[1] for value in values]))


def recompute_boltz(monomer_cif: Path, dimer_cif: Path, blocks: pd.DataFrame) -> pd.DataFrame:
    monomer = load_structure(monomer_cif)
    dimer = load_structure(dimer_cif)
    monomer_residues = per_residue_sasa(monomer, ["A"])
    complex_residues = per_residue_sasa(dimer, ["A"])
    alone_residues = per_residue_sasa(detach_other_chains(dimer, "A"), ["A"])

    rows = []
    for _, row in blocks.iterrows():
        start, end = int(row["block_start"]), int(row["block_end"])
        plddt_monomer, sasa_monomer = block_statistics(monomer_residues, start, end)
        plddt_complex, sasa_complex = block_statistics(complex_residues, start, end)
        plddt_alone, sasa_alone = block_statistics(alone_residues, start, end)
        buried = sasa_alone - sasa_complex
        fraction = buried / sasa_alone if np.isfinite(sasa_alone) and sasa_alone > 1e-12 else np.nan
        rows.append({
            "block_start": start, "block_end": end,
            "block_mid": (start + end) / 2.0,
            "plddt_monomer": plddt_monomer, "sasa_monomer": sasa_monomer,
            "plddt_dimer_complex": plddt_complex, "sasa_dimer_complex": sasa_complex,
            "plddt_dimer_a_alone": plddt_alone, "sasa_dimer_a_alone": sasa_alone,
            "sasa_buried": buried,
            "true_dimer_interface_buried_frac": fraction,
            "dimer_plddt_gain": plddt_complex - plddt_monomer,
        })
    return pd.DataFrame(rows)


def recompute_crystal(pdb_path: Path, blocks: pd.DataFrame) -> pd.DataFrame:
    structure = load_structure(pdb_path)
    chains = [chain.id for chain in structure[0]]
    if not chains:
        return pd.DataFrame()
    reference = chains[0]
    complex_residues = per_residue_sasa(structure, chains)
    alone_residues = per_residue_sasa(detach_other_chains(structure, reference), [reference])
    rows = []
    for _, row in blocks.iterrows():
        start, end = int(row["block_start"]), int(row["block_end"])
        overlap_start, overlap_end = max(start, 178), min(end, 236)
        if overlap_start > overlap_end:
            continue
        _, sasa_complex = block_statistics(complex_residues, overlap_start, overlap_end)
        _, sasa_alone = block_statistics(alone_residues, overlap_start, overlap_end)
        fraction = (sasa_alone - sasa_complex) / sasa_alone if sasa_alone > 1e-12 else np.nan
        rows.append({
            "block_start": start, "block_end": end,
            "resolved_start": overlap_start, "resolved_end": overlap_end,
            "crystal_sasa_per_res": sasa_complex,
            "crystal_subunit_sasa_per_res": sasa_alone,
            "crystal_interface_buried_frac": fraction,
        })
    return pd.DataFrame(rows)


def correlate_features(structure: pd.DataFrame, sex_effects: pd.DataFrame,
                       n_perm: int, seed: int) -> pd.DataFrame:
    merged = structure.copy()
    for metric in ("meanD", "fracD2"):
        subset = sex_effects[(sex_effects["protein"].astype(str) == "BZLF1") &
                             (sex_effects["metric"].astype(str) == metric)]
        lookup = {int(row["start_aa"]): (float(row["beta_vec"]), float(row["p_raw"]))
                  for _, row in subset.iterrows()}
        merged["beta_%s" % metric] = [lookup.get(int(start), (np.nan, np.nan))[0]
                                      for start in merged["block_start"]]
        merged["p_%s" % metric] = [lookup.get(int(start), (np.nan, np.nan))[1]
                                   for start in merged["block_start"]]

    rows = []
    peak_mask = (merged["block_start"] >= 201) & (merged["block_end"] <= 240)
    rng = np.random.default_rng(seed)
    for metric in ("meanD", "fracD2"):
        effect = merged["beta_%s" % metric].to_numpy(dtype=np.float64)
        for feature in FEATURES:
            values = merged[feature].to_numpy(dtype=np.float64)
            ok = np.isfinite(effect) & np.isfinite(values)
            if ok.sum() < 4:
                continue
            x, y = effect[ok], values[ok]
            n = len(x)
            rho, p_asym = st.spearmanr(x, y)
            r, p_pearson = st.pearsonr(x, y)
            null_rho = np.array([st.spearmanr(rng.permutation(x), y).correlation for _ in range(n_perm)])
            p_perm = float((np.sum(np.abs(null_rho) >= abs(rho) - 1e-15) + 1.0) / (n_perm + 1.0))
            peak_subset = peak_mask.to_numpy() & ok
            other_subset = (~peak_mask.to_numpy()) & ok
            rows.append({
                "metric": metric, "feature": feature, "n": n,
                "spearman_rho": float(rho), "p_spearman": float(p_asym),
                "pearson_r": float(r), "p_pearson": float(p_pearson),
                "p_permutation": p_perm,
                "peak_mean_feature": float(np.mean(y[peak_subset])) if peak_subset.any() else np.nan,
                "rest_mean_feature": float(np.mean(y[other_subset])) if other_subset.any() else np.nan,
                "peak_mean_effect": float(np.mean(x[peak_subset])) if peak_subset.any() else np.nan,
                "rest_mean_effect": float(np.mean(x[other_subset])) if other_subset.any() else np.nan,
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=os.environ.get("PHIPSEQ_PROJECT_ROOT", str(Path.cwd())))
    parser.add_argument("--out-dir", default=str(Path.cwd() / "bzlf1_structure"))
    parser.add_argument("--block-properties", default=None)
    parser.add_argument("--boltz-monomer-cif", default=None)
    parser.add_argument("--boltz-dimer-cif", default=None)
    parser.add_argument("--pdb-2c9n", default=None)
    parser.add_argument("--sex-vectors", default=None)
    parser.add_argument("--n-perm", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    block_path = Path(args.block_properties) if args.block_properties else resolve_input(
        args.project_root, ["*block_properties*.tsv", "*bzlf1*epitope*.tsv"], "BZLF1 block table", required=False)

    if block_path is not None:
        blocks = pd.read_csv(block_path, sep="\t")
    else:
        blocks = pd.DataFrame({"block_start": [1, 31, 61, 81, 111, 141, 171, 181, 191, 201, 221, 241],
                               "block_end": [30, 60, 80, 110, 140, 170, 180, 190, 200, 220, 240, 245]})

    monomer_cif = Path(args.boltz_monomer_cif) if args.boltz_monomer_cif else resolve_input(
        args.project_root, ["*boltz*zta_monomer*.cif", "*zta_monomer*.cif"], "Boltz monomer", required=False)
    dimer_cif = Path(args.boltz_dimer_cif) if args.boltz_dimer_cif else resolve_input(
        args.project_root, ["*boltz*zta_dimer*.cif", "*zta_dimer*.cif"], "Boltz dimer", required=False)

    if block_path is not None and ("sasa_dimer_a_alone" in blocks.columns or
                                   "sasa_dimer_A_alone" in blocks.columns):
        structure = blocks.copy()
        structure = structure.rename(columns={
            "plddt_dimer_A_alone": "plddt_dimer_a_alone",
            "sasa_dimer_A_alone": "sasa_dimer_a_alone",
        })
        structure["true_dimer_interface_buried_frac"] = (
            structure["sasa_dimer_a_alone"].astype(float) - structure["sasa_dimer_complex"].astype(float)
        ) / structure["sasa_dimer_a_alone"].astype(float)
        structure["dimer_plddt_gain"] = (structure["plddt_dimer_complex"].astype(float) -
                                         structure["plddt_monomer"].astype(float))
        structure["domain_state"] = np.where(structure["block_start"].astype(int) <= 170,
                                             "disordered_transactivation_domain", "ordered_bzip_ctail")
        structure["plddt_both_lt50"] = (structure["plddt_monomer"] < 50.0) & (structure["plddt_dimer_complex"] < 50.0)
        structure["is_peak_201_240"] = (structure["block_start"] >= 201) & (structure["block_end"] <= 240)
        for column in ("sasa_buried_frac", "delta_sasa", "delta_plddt", "region_label"):
            if column in structure.columns:
                structure = structure.drop(columns=[column])
    elif monomer_cif is not None and dimer_cif is not None:
        structure = recompute_boltz(monomer_cif, dimer_cif, blocks)
        structure["domain_state"] = np.where(structure["block_start"] <= 170,
                                             "disordered_transactivation_domain", "ordered_bzip_ctail")
        structure["plddt_both_lt50"] = (structure["plddt_monomer"] < 50.0) & (structure["plddt_dimer_complex"] < 50.0)
        structure["is_peak_201_240"] = (structure["block_start"] >= 201) & (structure["block_end"] <= 240)
    else:
        raise RuntimeError("Provide --block-properties or Boltz monomer and dimer coordinate files")

    structure.to_csv(out_dir / "bzlf1_structure_corrected.csv", index=False)

    pdb_path = Path(args.pdb_2c9n) if args.pdb_2c9n else resolve_input(
        args.project_root, ["*2C9N*.pdb", "*2c9n*.pdb"], "PDB 2C9N", required=False)
    if pdb_path is not None:
        try:
            crystal = recompute_crystal(pdb_path, structure)
        except ImportError:
            LOGGER.warning("Biopython is not available; crystal reference recomputation skipped")
            crystal = pd.DataFrame()
        if not crystal.empty:
            crystal.to_csv(out_dir / "pdb_2c9n_crystal_reference.csv", index=False)

    sex_path = Path(args.sex_vectors) if args.sex_vectors else resolve_input(
        args.project_root, ["*Sex*Vectors*.csv"], "sex segment effects", required=False)
    if sex_path is not None:
        sex_effects = pd.read_csv(sex_path)
        correlations = correlate_features(structure, sex_effects, args.n_perm, args.seed)
        correlations.to_csv(out_dir / "bzlf1_structure_effect_correlations.csv", index=False)

    LOGGER.info("BZLF1 structural SASA analysis complete")


if __name__ == "__main__":
    main()
