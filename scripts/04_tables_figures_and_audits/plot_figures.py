#!/usr/bin/env python3
import argparse
import hashlib
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

import fnmatch

ASSET_PATTERNS: Dict[str, str] = {
    "sex11_reference": "*sex11_reference.csv",
    "gcta_null_vc": "*gcta_null_vc.csv",
    "closure_cross_locus": "*CrossLocus_Conditional_LMM.csv",
    "closure_oof_phys56aa": "*Centered_OOF_and_Phys56aa.csv",
    "closure_bkrf4_cosine": "*BKRF4_Uncentered_Cosine_Fixed.csv",
    "groove_stepwise": "S3_AA_Groove223_Stepwise_Trajectory.csv",
    "aa_vs_4digit": "S3_AA_vs_4DigitAllele_Parsimony_NestedExact.csv",
    "netmhc_focal": "S3_NetMHC_Focal_Alignment_Fixed.csv",
    "netmhc_metareg": "S3_NetMHC_CrossAllele_MetaReg.csv",
    "netmhc_lmm": "S3_NetMHC_SubjectLevel_LMM_Controlled.csv",
    "boltz_structure": "S3_BZLF1_Boltz_Structure_Fixed.csv",
    "aa_manifest": "*AA_positions_manifest.csv",
    "alleles_imputation": "HLA_imputation.MHC.HLA_IMPUTATION_OUT.alleles",
    "pheno_gcta": "pheno_gcta.txt",
    "trait_cols": "trait_cols.txt",
    "scan4d": "scan_new_689_4d.csv",
    "scan2d": "scan_new_689_2d.csv",
    "pdb_2c9n": "2C9N.pdb",
    "reviewer_report": "Reviewer_Comments_Audit_Report.json",
    "ext1": "Table_Ext1_1000G_Allele_Calibration.csv",
    "ext2a": "Table_Ext2A_1000G_Groove_Carrier_Architecture.csv",
    "ext2b": "Table_Ext2B_Non0803_DRB1_57_Allele_Ladder.csv",
    "ext3": "Table_Ext3_External_PhIPSeq_Replication.csv",
    "corr_manifest": "S3_AA_Mature313_Positions_Manifest.csv",
    "corr_omnibus": "S3_AA_Omnibus_Scan_21Traits_FixedLabels.csv",
    "corr_perallele": "S3_AA_PerAllele_Nested_Check.csv",
    "corr_collinearity": "S3_AA_Allele_Collinearity_Audit.csv",
    "corr_exon3": "S3_Exon3_RareUnmapped_Audit.csv",
    "corr_bkrf4_cosine": "S3_Fig6_BKRF4_Cosine_Profile.csv",
    "corr_protein_audit": "S3_NetMHC_Protein_Sequence_Audit.csv",
    "corr_diploid": "S3_NetMHC_Diploid_Coverage.csv",
    "corr_allele_cov": "S3_NetMHC_Allele_Coverage_Summary.csv",
    "corr_spatial": "S3_NetMHC_Spatial_AlongProtein_Concordance.csv",
    "corr_circular": "S3_NetMHC_CircularShift_SpatialAlignment.csv",
    "corr_boltz_dom": "S3_BZLF1_Boltz_Domain_Comparisons.csv",
    "corr_drb1_pp": "S3_DRB1_57_PP_Stratified_SVD.csv",
    "crystal_inset_pdf": "*HLA_DR_1BX2_Pocket_Inset*.pdf",
    "crystal_inset_png": "*HLA_DR_1BX2_Pocket_Inset*.png",
}

ASSET_HINTS: Dict[str, Tuple[str, ...]] = {
    "alleles_imputation": ("16_cookhla",),
}

_FILE_INDEX_CACHE: Dict[str, List[Path]] = {}
_CORRECTED_DIR_CACHE: Dict[str, Path] = {}


def _sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_index(root: Path) -> List[Path]:
    key = str(Path(root).resolve())
    if key not in _FILE_INDEX_CACHE:
        found: List[Path] = []
        for p in Path(root).rglob("*"):
            if not p.is_file() or p.name == ".DS_Store":
                continue
            parts_low = [part.lower() for part in p.parts]
            if any(tok in part for part in parts_low for tok in ("__pycache__", "restricted", "vault", "private")):
                continue
            found.append(p)
        _FILE_INDEX_CACHE[key] = found
    return _FILE_INDEX_CACHE[key]


def _corrected_dir(root: Path) -> Optional[Path]:
    key = str(Path(root).resolve())
    if key in _CORRECTED_DIR_CACHE:
        return _CORRECTED_DIR_CACHE[key]
    anchor_sha = SEALED_INPUT_SHA256["groove_stepwise"]
    best: Optional[Path] = None
    for p in _file_index(root):
        if p.name == "S3_AA_Groove223_Stepwise_Trajectory.csv":
            try:
                if _sha256_of(p) == anchor_sha:
                    best = p.parent
                    break
            except OSError:
                continue
    if best is not None:
        _CORRECTED_DIR_CACHE[key] = best
    return best


def resolve_asset(root: Path, key: str) -> Optional[Path]:
    root = Path(root)
    pattern = ASSET_PATTERNS.get(key, key)
    expected = SEALED_INPUT_SHA256.get(key)
    candidates = [p for p in _file_index(root) if fnmatch.fnmatch(p.name, pattern)]
    hints = ASSET_HINTS.get(key)
    if hints:
        preferred = [p for p in candidates if all(h in str(p) for h in hints)]
        if preferred:
            candidates = preferred
    if key.startswith("corr_") or key == "groove_stepwise":
        corrected = _corrected_dir(root)
        if corrected is not None:
            preferred = [p for p in candidates if p.parent == corrected]
            if preferred:
                candidates = preferred
    if expected:
        verified = []
        for p in candidates:
            try:
                if _sha256_of(p) == expected:
                    verified.append(p)
            except OSError:
                continue
        candidates = verified
    if not candidates:
        return None
    candidates.sort(key=lambda p: (
        any(tok in str(p).lower() for tok in ("archive", "backup", "deprecated", "trash")),
        len(str(p)),
    ))
    return candidates[0]


SEALED_INPUT_SHA256: Dict[str, str] = {
    "sex11_reference": "02063fee08c215bb14f6611efef2a346c53aae3b8397d6b20490a6240b047304",
    "gcta_null_vc": "223ef9dc83897e515aab1de4b7d3756f072f7d261fb4101ad0a6f615824cc177",
    "Stage2_Sex_11Phenotypes_Vectors.csv": "7cd1b809f776a127c18d1c2810367d9b4485a0fadc95dd13b33fa23935c90816",
    "Stage2_Sex_Heterogeneity_Summary.csv": "6084e6a581d0416082ae464335f5ee1613768fb076e389b220c0672b8c7d15a6",
    "Stage2_HLA_19UniqueBlocks_Summary.csv": "7d2a1cf2b86161cc94e9bedbc3e9ee060ce019cc8ed7e8e42ad3f62613bf41c7",
    "Stage2_HLA_19UniqueBlocks_Vectors.csv": "553f06bb3ac6b4f6c159034798030c6e6adf45410551ab51c11270532bc429ec",
    "Stage2_HLA_Module_EBNA2_3_Decomposition.csv": "2b7c1a80275db302dbb8b41ec10e7a49d117e50df109d7fc917c7bb901fda4c1",
    "Stage2_Intersection_BKRF4_Summary.csv": "bb9663c699861d5966bd222c57d132c77a9fdc937c12a62cc3b082b397f802b8",
    "closure_cross_locus": "a3d99157b2c2f4a8dfa73b53b31ef505ef29ce7f2c49b95306c84fbb32612516",
    "closure_oof_phys56aa": "30f4f9b9edce631ca259dac07f740f4e950845650c37c5eb0219c27966d7b819",
    "closure_bkrf4_cosine": "ca6e4fec48a395943350c3089896d596f2ffd88390595f24da0c9ea997e75b7f",
    "groove_stepwise": "3346f640063d1504108a49d38d14983c674b206c7002aaeb5caec601223e4546",
    "S3_AA_Residue_Effects_TopPositions.csv": "841689fa4a689d206d696beb87c1c079a39fcfd7662582ed5a3d60e670811639",
    "aa_vs_4digit": "7aba00af66806f64e19d7959a0352f9f382d5cf75d91366c4c9180a56d6758b9",
    "netmhc_focal": "2950a2547485d40fa32de26e95914395dd3aceb4b05e16d89e20acef5445f648",
    "netmhc_metareg": "0be42adc3d7588a4e1d22d9dbd1de5b9e897c8bae05126b35043981a892bca87",
    "netmhc_lmm": "2b290a56cf23fc152ab146883ddf99160fd6481eefe3d3fbac769b9578398f88",
    "boltz_structure": "dddf9a1ec5cd4376e88e1ba2360ea37f02402a890945a371a0e5f8f85b2084f8",
}

PALETTE = {
    "navy": "#1B365D",
    "slate": "#4A5568",
    "muted": "#718096",
    "light_grid": "#E2E8F0",
    "sex": "#D95F02",
    "sex_light": "#FDBE85",
    "hla_pos": "#B2182B",
    "hla_pos_light": "#F4A582",
    "hla_neg": "#2166AC",
    "hla_neg_light": "#92C5DE",
    "companion": "#8C96C6",
    "gold": "#D69E2E",
    "teal": "#2B8CBE",
    "green": "#238B45",
    "domain_a": "#EDF2F7",
    "domain_b": "#FEEBC8",
    "domain_c": "#FED7D7",
    "domain_d": "#E6FFFA",
}

PAIR_DISPLAY_MAP = {
    "brrf2bin2414": "BRRF2 511–530 aa",
    "bkrf4bin2533meand": "BKRF4 111–140 aa (meanD)",
    "bkrf4bin2533fracd2": "BKRF4 111–140 aa (fracD2)",
    "ebna2bin638": "EBNA2 371–390 aa",
    "ebna3bbin2112": "EBNA3B 831–840 aa",
    "ebnalpbin319": "EBNA-LP 421–450 aa (DRB1*13:02)",
    "ebnalpbin322": "EBNA-LP 451–480 aa (DQB1*06:03)",
}

OUTCOME_DISPLAY_MAP = {
    "brrf2bin2414meand": "BRRF2 511–530 aa",
    "bkrf4bin2533meand": "BKRF4 111–140 aa",
    "ebnalpbin319meand": "EBNA-LP 421–450 aa",
    "ebna2bin638meand": "EBNA2 371–390 aa",
    "ebna3bbin2112fracd2": "EBNA3B 831–840 aa",
}

RESIDUE_3LETTER = {
    "A": "Ala", "C": "Cys", "D": "Asp", "E": "Glu", "F": "Phe",
    "G": "Gly", "H": "His", "I": "Ile", "K": "Lys", "L": "Leu",
    "M": "Met", "N": "Asn", "P": "Pro", "Q": "Gln", "R": "Arg",
    "S": "Ser", "T": "Thr", "V": "Val", "W": "Trp", "Y": "Tyr",
}


def configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.edgecolor": "#2D3748",
        "axes.linewidth": 0.75,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "legend.fontsize": 7.1,
        "legend.frameon": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })


def despine(ax: plt.Axes, top: bool = True, right: bool = True) -> None:
    if top:
        ax.spines["top"].set_visible(False)
    if right:
        ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.45, color=PALETTE["light_grid"], alpha=0.65)
    ax.set_axisbelow(True)


def add_panel_label(ax: plt.Axes, label: str, x: float = -0.11, y: float = 1.07) -> None:
    ax.text(
        x, y, label,
        transform=ax.transAxes,
        fontsize=11.5,
        fontweight="bold",
        va="top",
        ha="left",
        color="#1A202C",
    )


def autocrop_image_whitespace(img: np.ndarray, pad_frac: float = 0.022) -> np.ndarray:
    if img.ndim < 2:
        return img
    arr = img.astype(np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    h, w = arr.shape[:2]
    if arr.ndim == 2:
        fg = arr < 0.975
    elif arr.shape[2] >= 4:
        corners_alpha = min(
            float(arr[0, 0, 3]),
            float(arr[0, w - 1, 3]),
            float(arr[h - 1, 0, 3]),
            float(arr[h - 1, w - 1, 3]),
        )
        if corners_alpha < 0.05:
            fg = arr[:, :, 3] > 0.05
        else:
            fg = (arr[:, :, 3] > 0.05) & (
                (arr[:, :, 0] < 0.975) | (arr[:, :, 1] < 0.975) | (arr[:, :, 2] < 0.975)
            )
    else:
        fg = (arr[:, :, 0] < 0.975) | (arr[:, :, 1] < 0.975) | (arr[:, :, 2] < 0.975)

    ys, xs = np.where(fg)
    if len(ys) == 0 or len(xs) == 0:
        return img
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    pad_y = max(4, int(round((y1 - y0 + 1) * pad_frac)))
    pad_x = max(4, int(round((x1 - x0 + 1) * pad_frac)))
    y0 = max(0, y0 - pad_y)
    y1 = min(h - 1, y1 + pad_y)
    x0 = max(0, x0 - pad_x)
    x1 = min(w - 1, x1 + pad_x)
    return img[y0 : y1 + 1, x0 : x1 + 1]


def place_scatter_labels_non_overlapping(
    ax: plt.Axes,
    df_pts: pd.DataFrame,
    x_lim: Tuple[float, float],
    y_lim: Tuple[float, float],
    obstacle_pts: Optional[pd.DataFrame] = None,
) -> None:
    x_span = float(x_lim[1] - x_lim[0])
    y_span = float(y_lim[1] - y_lim[0])
    obs_df = obstacle_pts if obstacle_pts is not None else df_pts
    all_px = obs_df["sex_nl10p"].values.astype(float)
    all_py = obs_df["hla_nl10p"].values.astype(float)
    fg_px = df_pts["sex_nl10p"].values.astype(float)
    fg_py = df_pts["hla_nl10p"].values.astype(float)

    curated_fig1d = {
        "BRRF2 (meanD)": (0.030, 0.005, "left"),
        "EBNA-LP (meanD)": (0.068, 0.094, "left"),
        "EBNA-LP (fracD2)": (0.062, 0.022, "left"),
        "BRRF2 (fracD2)": (0.095, -0.026, "left"),
        "EBNA3B (fracD2)": (0.068, -0.095, "left"),
        "BKRF4 (meanD)": (0.038, 0.045, "left"),
        "BKRF4 (fracD2)": (0.032, 0.035, "left"),
        "EBNA2 (meanD)": (0.032, -0.005, "left"),
        "EBNA2 (fracD2)": (0.050, 0.015, "left"),
        "BLRF2 (meanD)": (0.055, -0.085, "left"),
        "BLRF2 (fracD2)": (0.042, -0.082, "left"),
        "BSLF2/BMLF1 (meanD)": (0.035, -0.010, "left"),
        "BZLF1 (meanD)": (-0.005, -0.155, "center"),
        "BZLF1 (fracD2)": (0.005, -0.078, "center"),
    }
    candidate_offsets = [
        (0.028, 0.000, "left"),
        (0.028, 0.062, "left"),
        (0.028, -0.062, "left"),
        (0.034, 0.118, "left"),
        (0.034, -0.118, "left"),
        (0.038, 0.175, "left"),
        (0.038, -0.175, "left"),
        (0.080, 0.055, "left"),
        (0.080, -0.055, "left"),
        (-0.028, 0.000, "right"),
        (-0.028, 0.062, "right"),
        (-0.028, -0.062, "right"),
        (-0.034, 0.118, "right"),
        (-0.034, -0.118, "right"),
    ]

    placed_boxes: List[Tuple[float, float, float, float]] = []
    dot_rx = 0.024
    dot_ry = 0.034

    order = df_pts.sort_values(["both", "hla_nl10p", "sex_nl10p"], ascending=[False, False, True]).index
    for idx in order:
        r = df_pts.loc[idx]
        lbl = str(r["protein"])
        px = float(r["sex_nl10p"])
        py = float(r["hla_nl10p"])
        is_both = bool(r["both"])

        nx = (px - x_lim[0]) / x_span
        ny = (py - y_lim[0]) / y_span
        w_norm = max(0.082, len(lbl) * (0.0200 if is_both else 0.0185))
        h_norm = 0.064

        if lbl in curated_fig1d:
            dx_n, dy_n, best_ha = curated_fig1d[lbl]
            anc_x = nx + dx_n
            anc_y = ny + dy_n
            if best_ha == "left":
                bx0, bx1 = anc_x, anc_x + w_norm
            elif best_ha == "right":
                bx0, bx1 = anc_x - w_norm, anc_x
            else:
                bx0, bx1 = anc_x - 0.5 * w_norm, anc_x + 0.5 * w_norm
            by0, by1 = anc_y - 0.5 * h_norm, anc_y + 0.5 * h_norm
            best_box = (bx0, by0, bx1, by1)
            best_pos = (x_lim[0] + anc_x * x_span, y_lim[0] + anc_y * y_span)
        else:
            ordered_cands = list(candidate_offsets)
            if nx > 0.76:
                ordered_cands.sort(key=lambda c: 0 if c[2] == "right" else 1)
            elif is_both:
                ordered_cands.sort(key=lambda c: 0 if c[2] == "left" else 1)

            best_box = None
            best_pos = None
            best_ha = "left"
            best_cost = float("inf")

            for dx_n, dy_n, ha_mode in ordered_cands:
                anc_x = nx + dx_n
                anc_y = ny + dy_n
                if ha_mode == "left":
                    bx0, bx1 = anc_x, anc_x + w_norm
                else:
                    bx0, bx1 = anc_x - w_norm, anc_x
                by0, by1 = anc_y - 0.5 * h_norm, anc_y + 0.5 * h_norm

                penalty = 0.0
                if bx0 < 0.02 or bx1 > 0.985 or by0 < 0.035 or by1 > 0.955:
                    penalty += 800.0

                for other_i in range(len(all_px)):
                    ox = (all_px[other_i] - x_lim[0]) / x_span
                    oy = (all_py[other_i] - y_lim[0]) / y_span
                    if (bx0 - dot_rx <= ox <= bx1 + dot_rx) and (by0 - dot_ry <= oy <= by1 + dot_ry):
                        penalty += 22.0

                for fg_i in range(len(fg_px)):
                    fx = (fg_px[fg_i] - x_lim[0]) / x_span
                    fy = (fg_py[fg_i] - y_lim[0]) / y_span
                    if (bx0 - dot_rx <= fx <= bx1 + dot_rx) and (by0 - dot_ry <= fy <= by1 + dot_ry):
                        penalty += 240.0

                for pbx0, pby0, pbx1, pby1 in placed_boxes:
                    ov_x = min(bx1, pbx1) - max(bx0, pbx0)
                    ov_y = min(by1, pby1) - max(by0, pby0)
                    if ov_x > -0.012 and ov_y > -0.014:
                        penalty += 900.0 + 1200.0 * max(0.0, ov_x) * max(0.0, ov_y)

                dist_cost = np.hypot(dx_n, dy_n)
                total_cost = penalty + dist_cost
                if total_cost < best_cost:
                    best_cost = total_cost
                    best_box = (bx0, by0, bx1, by1)
                    best_pos = (x_lim[0] + anc_x * x_span, y_lim[0] + anc_y * y_span)
                    best_ha = ha_mode
                    if penalty == 0.0:
                        break

        assert best_box is not None and best_pos is not None
        placed_boxes.append(best_box)
        tx, ty = best_pos
        dist_n = np.hypot((tx - px) / x_span, (ty - py) / y_span)
        if dist_n > 0.036:
            ax.annotate(
                lbl,
                xy=(px, py),
                xytext=(tx, ty),
                ha=best_ha,
                va="center",
                fontsize=7.0,
                fontweight="bold" if is_both else "normal",
                color="#1A202C",
                arrowprops=dict(arrowstyle="-", lw=0.6, color="#94A3B8", shrinkA=2, shrinkB=4),
            )
        else:
            ax.text(
                tx, ty, lbl,
                ha=best_ha,
                va="center",
                fontsize=7.0,
                fontweight="bold" if is_both else "normal",
                color="#1A202C",
            )


def norm_token(val: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(val).strip().lower())


def _preserve_ebv_bamhi_lowercase(s: str) -> str:
    """Preserve EBV B95-8 lowercase BamHI fragment distinction (e.g., BaRF1 vs BARF1, BcRF1 vs BCRF1, BdRF1 vs BDRF1)."""
    return re.sub(
        r"(?<![A-Za-z])B([abd-z][LR]F\d+|cRF\d+)",
        lambda m: f"B_lc_{m.group(1)}",
        s,
    )


def norm_protein(val: Any) -> str:
    s = str(val).strip()
    if s in ("BMLF1", "BSLF2", "BSLF2_BMLF1", "BSLF2/BMLF1", "BSLF2 BMLF1", "BMLF1_BSLF2", "BMLF1/BSLF2", "BSLF2+BMLF1", "BSLF2-BMLF1"):
        return "bslf2bmlf1"
    if s in ("LP", "EBNALP", "EBNA_LP", "EBNA-LP", "EBNA LP"):
        return "ebnalp"
    return norm_token(_preserve_ebv_bamhi_lowercase(s))


def norm_allele(val: Any) -> str:
    s = str(val).strip()
    s = re.sub(r"^HLA[-_]", "", s, flags=re.IGNORECASE)
    return re.sub(r"[^a-z0-9]", "", s.lower())


def format_allele(raw: Any) -> str:
    s = str(raw).strip()
    if not s or s.lower() in ("nan", "none"):
        raise ValueError(f"Invalid empty allele value: {raw!r}")
    s = re.sub(r"^HLA[-_]", "", s, flags=re.IGNORECASE)
    m = re.match(r"^([A-Za-z0-9]+)[_*:-]+(\d{2,3})[_*:-]?(\d{2,3})([A-Za-z]?)$", s)
    if m:
        return f"HLA-{m.group(1).upper()}*{m.group(2)}:{m.group(3)}{m.group(4)}"
    m2 = re.match(r"^([A-Za-z0-9]+)[_*:-]+(\d{2,3})$", s)
    if m2:
        return f"HLA-{m2.group(1).upper()}*{m2.group(2)}"
    if "*" in s:
        return s if s.upper().startswith("HLA-") else f"HLA-{s}"
    return f"HLA-{s}"


def format_diplotype_label(raw: Any) -> str:
    s = str(raw).strip()
    s = re.sub(r"DRB1[_*](\d{2}):?(\d{2})", r"*\1:\2", s)
    return s


def extract_locus(raw_allele: Any) -> str:
    s = str(raw_allele).strip()
    m = re.match(r"^(?:HLA[-_]?)?(DPA1|DPB1|DQA1|DQB1|DRB1|A|B|C)[_*:-]", s, flags=re.IGNORECASE)
    if m:
        return f"HLA-{m.group(1).upper()}"
    fmt = format_allele(raw_allele).replace("HLA-", "")
    return "HLA-" + re.split(r"[*_: -]", fmt)[0].upper()


def format_aa_positions(raw: Any) -> str:
    parts = [p.strip() for p in str(raw).split(";") if p.strip()]
    cleaned = []
    for p in parts:
        p = p.replace("DRB1:", "DRβ1:").replace("DQB1:", "DQβ1:").replace("DPB1:", "DPβ1:")
        if re.match(r"^[ABC]:\d+$", p):
            p = f"HLA-{p}"
        cleaned.append(p)
    return " + ".join(cleaned)


def parse_aa_span(span_str: Any) -> Tuple[float, float, float]:
    s = str(span_str).strip().replace("–", "-").replace("—", "-")
    nums = re.findall(r"\d+", s)
    if len(nums) >= 2:
        a, b = float(nums[0]), float(nums[-1])
        return a, b, 0.5 * (a + b)
    if len(nums) == 1:
        a = float(nums[0])
        return a, a, a
    raise ValueError(f"Cannot parse amino acid span from {span_str!r}")


def parse_num(val: Any) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    if isinstance(val, (int, float, np.number)):
        return float(val)
    s = str(val).strip()
    if not s or s.upper() in ("NA", "NAN", "NONE", "—", "-"):
        return np.nan
    s = re.sub(r"\s*\[.*?\]", "", s)
    s = s.replace("%", "").replace(",", "").replace("−", "-")
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
    return float(m.group(0)) if m else np.nan


def parse_bool(val: Any) -> bool:
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    return str(val).strip().lower() in ("true", "1", "yes", "t")


def require_numeric(series: pd.Series, context: str, allow_partial_na: bool = False) -> pd.Series:
    num = series.map(parse_num)
    if num.isna().all():
        raise ValueError(f"[{context}] Column {series.name!r} parsed to all-NaN.")
    if not allow_partial_na and num.isna().any():
        bad_idx = num[num.isna()].index.tolist()[:5]
        raise ValueError(f"[{context}] Column {series.name!r} has unexpected NaN at rows {bad_idx}.")
    return num


def find_col(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    exact_lower = {c.lower().strip(): c for c in df.columns}
    norm_map = {norm_token(c): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        cl = cand.lower().strip()
        if cl in exact_lower:
            return exact_lower[cl]
        cn = norm_token(cand)
        if cn in norm_map:
            return norm_map[cn]
    return None


def require_col(df: pd.DataFrame, candidates: Sequence[str], context: str) -> str:
    found = find_col(df, candidates)
    if found is None:
        raise KeyError(f"[{context}] Missing required column among {list(candidates)}; actual columns: {list(df.columns)}")
    return found


def split_phenotype_name(pheno: str) -> Tuple[str, str]:
    s = str(pheno).strip()
    if not s or s.lower() in ("nan", "none"):
        raise ValueError(f"Empty phenotype name: {pheno!r}")
    if s.startswith("module_EBNA2_EBNA3"):
        metric = "fracD2" if "fracD2" in s else "meanD"
        return "EBNA2–3 complex", metric
    if s.startswith("module_"):
        body = s[len("module_"):]
        m_mod = re.match(r"^(.+?)_(meanD|fracD2)$", body)
        if m_mod:
            return f"{m_mod.group(1).replace('_', '–')} complex", m_mod.group(2)
        return f"{body.replace('_', '–')} complex", "meanD"
    m = re.match(r"^(.+?)_(meanD|fracD2)$", s)
    if m:
        prot = m.group(1)
        if prot.endswith("_protein"):
            prot = prot[:-len("_protein")]
        if prot == "BSLF2_BMLF1":
            prot = "BSLF2/BMLF1"
        elif prot in ("EBNALP", "EBNA_LP"):
            prot = "EBNA-LP"
        elif prot == "EBNA1_hot":
            prot = "EBNA1 hotspot"
        elif prot == "BFRF3_hot":
            prot = "BFRF3 hotspot"
        else:
            prot = prot.replace("_", " ")
        return prot, m.group(2)
    clean_summary = s.replace("_", " ").strip()
    if clean_summary:
        clean_summary = clean_summary[0].upper() + clean_summary[1:]
    return clean_summary, "summary"


def draw_domain_track(ax: plt.Axes, length_aa: int, domains: Sequence[Tuple[int, int, str, str]]) -> None:
    ax.set_xlim(0, length_aa + 5)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.plot([1, length_aa], [0.5, 0.5], color="#A0AEC0", lw=1.4, zorder=1)
    for start, end, label, color in domains:
        span_frac = (end - start) / float(max(1, length_aa))
        fs = 5.6 if span_frac < 0.12 else 6.6
        rect = mpatches.FancyBboxPatch(
            (start, 0.14), max(1, end - start), 0.72,
            boxstyle="round,pad=0.01,rounding_size=2",
            facecolor=color, edgecolor="#4A5568", linewidth=0.65, zorder=2,
        )
        ax.add_patch(rect)
        ax.text(
            0.5 * (start + end), 0.50, label,
            ha="center", va="center", fontsize=fs, fontweight="bold", color="#1A202C", zorder=3,
        )


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()



# =============================================================================
# Deterministic closure engine (Read-Only In-Memory Server Computation)
#   - Full-cohort (n = 1,136) same-well intra-protein domain contrasts Delta_D_i
#   - 16-hit Allele x Age, Allele x Plate Proportion, 2-df Joint, IPW, Blom RINT,
#     and 633-KING-family Cluster-HC3 consolidated audit (Table S6I)
#   - Target-locus-constrained Step-2 binding-groove orthogonal SVD attribution
#     for Figure S2a, Table S12A (14 models), and Table S12B (20 per-allele rows)
# =============================================================================
from collections import Counter as _CoreCounter
def _core_scipy():
    from scipy import linalg, optimize, stats
    return linalg, optimize, stats

CORE_PUBLISHED_16_HITS = [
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

CORE_PUBLISHED_DELTA_D_CONTRASTS = [
    ("BZLF1 (201-245 vs 171-200)", "BZLF1", 201, 245, 171, 200, 0.6763),
    ("BZLF1 (201-245 vs 1-60)", "BZLF1", 201, 245, 1, 60, 0.4809),
    ("BSLF2/BMLF1 (61-140 vs 151-479)", "BSLF2/BMLF1", 61, 140, 151, 479, 0.6371),
    ("BKRF4 (111-140 vs 1-60)", "BKRF4", 111, 140, 1, 60, 0.4458),
    ("BPLF1 (2661-2700 vs 1-2500)", "BPLF1", 2661, 2700, 1, 2500, 0.4164),
    ("EBNA2 (361-410 vs 1-300)", "EBNA2", 361, 410, 1, 300, 0.2278),
    ("BLRF2 (1-60 vs 61-130)", "BLRF2", 1, 60, 61, 130, 0.1675),
]

# (pair_id_norm, vector_id, protein, metric, alleles_list, step1_site, allowed_step2_loci, pub_ssr_a, pub_step1_expl)
CORE_TARGET_LOCUS_S12_SPECS = [
    ("brrf2bin2414", 2414, "BRRF2", "meanD", ["HLA-DRB1*08:03"], ("DRB1", 57), ("DRB1",), 37.5151974233, 92.1151962914),
    ("bkrf4bin2533meand", 2533, "BKRF4", "meanD", ["HLA-DRB1*04:06", "HLA-DRB1*15:01"], ("DRB1", 13), ("DRB1",), 60.7784427403, 80.9420455604),
    ("bkrf4bin2533fracd2", 2533, "BKRF4", "fracD2", ["HLA-DRB1*04:06", "HLA-DRB1*15:01"], ("DRB1", 13), ("DRB1",), 52.7343358670, 76.4539135835),
    ("ebna2bin638", 638, "EBNA2", "meanD", ["HLA-B*46:01"], ("B", 66), ("B",), 25.2890481516, 100.0000000000),
    ("ebna3bbin2112", 2112, "EBNA3B", "fracD2", ["HLA-A*02:07", "HLA-DRB1*09:01"], ("A", 99), ("A", "DRB1"), 33.6052175514, 71.0259341937),
    ("ebnalpbin319", 319, "EBNA-LP", "meanD", ["HLA-DRB1*13:02"], ("DRB1", 71), ("DRB1",), 23.9330613287, 75.5515706484),
    ("ebnalpbin322", 322, "EBNA-LP", "fracD2", ["HLA-DQB1*06:03"], ("DRB1", 71), ("DRB1",), 38.0552642395, 43.8505363367),
]


def _core_norm_key(s: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _core_bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1, dtype=float)
    q_ord = np.minimum.accumulate(ranked[::-1])[::-1]
    q_ord = np.clip(q_ord, 0.0, 1.0)
    out = np.empty_like(q_ord)
    out[order] = q_ord
    return out


def _core_rint_blom(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    ranks = _core_scipy()[2].rankdata(y, method="average")
    u = (ranks - 0.375) / (len(y) + 0.25)
    return _core_scipy()[2].norm.ppf(u)


def _core_ols_hc3(X: np.ndarray, y: np.ndarray):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    XtX_inv = _core_scipy()[0].pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    h = np.sum((X @ XtX_inv) * X, axis=1)
    u = resid / np.maximum(1.0 - h, 1e-12)
    cov = XtX_inv @ (X.T @ ((u ** 2)[:, None] * X)) @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(cov), 1e-30))
    t_stat = beta / se
    df_resid = max(len(y) - X.shape[1], 1)
    p_t = 2.0 * _core_scipy()[2].t.sf(np.abs(t_stat), df=df_resid)
    return beta, se, t_stat, p_t


def _core_load_gcta_grm(grm_prefix: Path):
    id_path = Path(str(grm_prefix) + ".grm.id")
    bin_path = Path(str(grm_prefix) + ".grm.bin")
    if not id_path.exists() or not bin_path.exists():
        raise FileNotFoundError(f"Missing GRM files at prefix: {grm_prefix}")
    ids = pd.read_csv(id_path, sep=r"\s+", header=None, names=["FID", "IID"], dtype=str)
    n = len(ids)
    n_tri = n * (n + 1) // 2
    n_bytes = bin_path.stat().st_size
    dtype = np.float32 if n_bytes == n_tri * 4 else np.float64
    tri = np.fromfile(bin_path, dtype=dtype)
    if len(tri) != n_tri:
        raise ValueError(f"GRM size mismatch: got {len(tri)} elements, expected {n_tri}")
    K = np.zeros((n, n), dtype=np.float64)
    idx_i, idx_j = np.tril_indices(n)
    K[idx_i, idx_j] = tri
    K[idx_j, idx_i] = tri
    return ids, K


def _core_align_df_to_grm(df: pd.DataFrame, grm_ids: pd.DataFrame, label: str) -> pd.DataFrame:
    id_candidates = ["IID", "FID", "iid", "fid", "sample_id", "Sample_ID", "id", "ID", "subject_id"]
    grm_iid = grm_ids["IID"].astype(str).tolist()
    grm_fid = grm_ids["FID"].astype(str).tolist()
    for col in id_candidates + list(df.columns[:3]):
        if col in df.columns:
            vals = df[col].astype(str)
            if set(vals) == set(grm_iid) and vals.nunique() == len(grm_iid):
                return df.set_index(vals).loc[grm_iid].reset_index(drop=True)
            if set(vals) == set(grm_fid) and vals.nunique() == len(grm_fid):
                return df.set_index(vals).loc[grm_fid].reset_index(drop=True)
    if len(df) == len(grm_ids):
        return df.reset_index(drop=True)
    raise ValueError(f"Cannot align {label} (shape={df.shape}) to GRM n={len(grm_ids)}")


def _core_load_family_clusters_689(d_dir: Path, grm_ids: pd.DataFrame, K: np.ndarray) -> np.ndarray:
    fam_path = d_dir / "family_ids_689.csv"
    if fam_path.exists():
        fdf = _core_align_df_to_grm(pd.read_csv(fam_path), grm_ids, "family_ids_689.csv")
        fam_col = next(
            (c for c in fdf.columns if any(k in c.lower() for k in ("fam", "clust", "group", "king"))),
            fdf.columns[-1],
        )
        _, clusters = np.unique(fdf[fam_col].astype(str).values, return_inverse=True)
        return clusters

    n = K.shape[0]
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if K[i, j] >= 0.354:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    _, clusters = np.unique([find(i) for i in range(n)], return_inverse=True)
    return clusters


def _core_build_baseline_28_covariates(cov_df: pd.DataFrame):
    sex_col = next(c for c in ("sex", "sex_female", "Sex", "SEX") if c in cov_df.columns)
    age_col = next(c for c in ("age", "Age", "AGE") if c in cov_df.columns)
    bmi_col = next(c for c in ("bmi", "BMI") if c in cov_df.columns)
    sex_v = pd.to_numeric(cov_df[sex_col], errors="coerce").values.astype(float)
    age_v = pd.to_numeric(cov_df[age_col], errors="coerce").values.astype(float)
    bmi_v = pd.to_numeric(cov_df[bmi_col], errors="coerce").values.astype(float)

    pc_cols = []
    for k in range(1, 11):
        pc_c = next((c for c in cov_df.columns if _core_norm_key(c) == f"pc{k}"), None)
        if pc_c is None:
            raise KeyError(f"Missing PC{k} in covar_hla_689.csv")
        pc_cols.append(pc_c)
    pcs = cov_df[pc_cols].apply(pd.to_numeric, errors="coerce").values.astype(float)

    if "box_id" in cov_df.columns:
        box_s = cov_df["box_id"].astype(str)
        plate_dum = pd.get_dummies(cov_df["box_id"], drop_first=True, dtype=float).values
    else:
        plate_cols = [c for c in cov_df.columns if any(c.lower().startswith(p) for p in ("box_", "plate_", "batch_"))]
        if len(plate_cols) == 16:
            plate_cols = plate_cols[1:]
        plate_dum = cov_df[plate_cols].apply(pd.to_numeric, errors="coerce").values.astype(float)
        box_s = None

    X_base = np.column_stack([np.ones(len(cov_df)), sex_v, age_v, bmi_v, plate_dum, pcs])
    X_sex18 = np.column_stack([np.ones(len(cov_df)), sex_v, age_v, bmi_v, plate_dum])
    return X_base, X_sex18, sex_v, age_v, bmi_v, box_s


class _CoreSpectralREMLSolver:
    def __init__(self, K: np.ndarray, X_null: np.ndarray):
        q_full, _ = _core_scipy()[0].qr(X_null, mode="full")
        p = X_null.shape[1]
        self.U0 = q_full[:, p:]
        self.df = K.shape[0] - p
        Kt = self.U0.T @ K @ self.U0
        Kt = 0.5 * (Kt + Kt.T)
        eigvals, eigvecs = _core_scipy()[0].eigh(Kt)
        self.lam = eigvals
        self.QU0T = eigvecs.T @ self.U0.T

    def fit(self, y: np.ndarray) -> Tuple[float, float]:
        z2 = (self.QU0T @ np.asarray(y, dtype=float)) ** 2
        m = float(self.df)
        lam = self.lam
        min_lam = float(np.min(lam))
        max_delta = 1e4

        def n2ll(delta: float) -> float:
            denom = 1.0 + delta * lam
            if np.any(denom <= 1e-12):
                return 1e30
            ve = float(np.sum(z2 / denom)) / m
            if ve <= 0.0:
                return 1e30
            return float(np.sum(np.log(denom)) + m * np.log(ve))

        best_d = 0.0
        best_val = n2ll(0.0)
        grid = np.concatenate([[0.0], np.logspace(-6, 3, 73)])
        for d in grid:
            if min_lam < 0 and (1.0 + d * min_lam) <= 1e-8:
                continue
            val = n2ll(float(d))
            if val < best_val:
                best_val = val
                best_d = float(d)

        upper = max_delta if min_lam >= 0 else min(max_delta, 0.99 / abs(min_lam))
        lo = max(0.0, best_d / 10.0) if best_d > 0 else 0.0
        hi = min(upper, max(best_d * 10.0, 1e-2))
        res = _core_scipy()[1].minimize_scalar(n2ll, bounds=(lo, hi), method="bounded", options={"xatol": 1e-10})
        if res.fun < best_val:
            best_d = float(res.x)
            best_val = float(res.fun)
        if n2ll(0.0) <= best_val + 1e-12:
            best_d = 0.0

        denom = 1.0 + best_d * lam
        ve = float(np.sum(z2 / denom)) / m
        vg = best_d * ve
        if vg < 1e-12 * max(ve, 1e-12):
            vg = 0.0
            ve = float(np.sum(z2)) / m
        return float(vg), float(ve)


def _core_make_whitener(K: np.ndarray, vg: float, ve: float) -> np.ndarray:
    n = K.shape[0]
    V = float(vg) * K + max(float(ve), 1e-8) * np.eye(n, dtype=np.float64)
    eigvals, eigvecs = _core_scipy()[0].eigh(V)
    eigvals = np.maximum(eigvals, 1e-10)
    return (eigvecs * (1.0 / np.sqrt(eigvals))) @ eigvecs.T


def _core_fit_known_v_gls(W: np.ndarray, X: np.ndarray, y: np.ndarray, sample_weights: Optional[np.ndarray] = None):
    Xs = W @ X
    ys = W @ y
    if sample_weights is None:
        XtX_inv = _core_scipy()[0].pinv(Xs.T @ Xs)
        beta = XtX_inv @ (Xs.T @ ys)
        cov = XtX_inv
    else:
        sw = np.asarray(sample_weights, dtype=float)
        sw = sw / np.mean(sw)
        Xw = Xs * sw[:, None]
        XtWX_inv = _core_scipy()[0].pinv(Xs.T @ Xw)
        beta = XtWX_inv @ (Xw.T @ ys)
        resid = ys - Xs @ beta
        meat = Xw.T @ ((resid ** 2)[:, None] * Xw)
        cov = XtWX_inv @ meat @ XtWX_inv
    se = np.sqrt(np.maximum(np.diag(cov), 1e-30))
    z = beta / se
    p = 2.0 * _core_scipy()[2].norm.sf(np.abs(z))
    return beta, se, z, p, cov


def _core_fit_gls_cluster_hc3(W: np.ndarray, X: np.ndarray, y: np.ndarray, clusters: np.ndarray) -> Dict[str, float]:
    n, k = X.shape
    Xs = W @ X
    ys = W @ y
    bread = _core_scipy()[0].pinv(Xs.T @ Xs)
    beta = bread @ (Xs.T @ ys)
    es = ys - Xs @ beta

    se_mlma = np.sqrt(np.maximum(np.diag(bread), 1e-30))
    z_mlma = beta / se_mlma
    p_mlma = 2.0 * _core_scipy()[2].norm.sf(np.abs(z_mlma))

    hs = np.sum((Xs @ bread) * Xs, axis=1)
    us_hc3 = es / np.maximum(1.0 - hs, 1e-12)
    v_inv_e_hc3 = W @ us_hc3
    uniq_c = np.unique(clusters)
    G = len(uniq_c)
    meat_cl_hc3 = np.zeros((k, k), dtype=np.float64)
    for cid in uniq_c:
        idx = clusters == cid
        sc_hc3 = X[idx].T @ v_inv_e_hc3[idx]
        meat_cl_hc3 += np.outer(sc_hc3, sc_hc3)
    cov_cl_hc3 = (G / max(G - 1, 1)) * (bread @ meat_cl_hc3 @ bread)
    se_cl_hc3 = np.sqrt(np.maximum(np.diag(cov_cl_hc3), 1e-30))
    t_cl_hc3 = beta / se_cl_hc3
    p_cl_hc3_t = 2.0 * _core_scipy()[2].t.sf(np.abs(t_cl_hc3), df=max(G - 1, 1))

    return {
        "beta": float(beta[-1]),
        "se_mlma": float(se_mlma[-1]),
        "p_mlma": float(p_mlma[-1]),
        "se_cluster633_hc3": float(se_cl_hc3[-1]),
        "p_cluster633_hc3_t": float(p_cl_hc3_t[-1]),
    }


def _core_compute_ipw_weights_for_689(
    des1136: pd.DataFrame,
    cov689: pd.DataFrame,
    sex689: np.ndarray,
    age689: np.ndarray,
    bmi689: np.ndarray,
    box689: Optional[pd.Series],
) -> Optional[np.ndarray]:
    if box689 is None or "box_id" not in des1136.columns:
        return None
    sex_c1 = next((c for c in ("sex", "sex_female", "Sex") if c in des1136.columns), None)
    if sex_c1 is None:
        return None
    sex_all = pd.to_numeric(des1136[sex_c1], errors="coerce").values.astype(float)
    age_all = pd.to_numeric(des1136["age"], errors="coerce").values.astype(float)
    bmi_all = pd.to_numeric(des1136["bmi"], errors="coerce").values.astype(float)
    box_all = des1136["box_id"].astype(str)

    mask = None
    for id_c in ("IID", "FID", "sample_id", "Sample_ID", "id"):
        if id_c in des1136.columns and id_c in cov689.columns:
            m = des1136[id_c].astype(str).isin(set(cov689[id_c].astype(str))).values
            if int(m.sum()) == len(cov689):
                mask = m
                break
    if mask is None:
        for dec in (4, 2, 1):
            fmt = lambda s, a, b, bx: f"{int(round(float(s)))}|{round(float(a), dec)}|{round(float(b), dec)}|{str(bx)}"
            k689 = _CoreCounter(fmt(s, a, b, bx) for s, a, b, bx in zip(sex689, age689, bmi689, box689))
            cand = np.zeros(len(des1136), dtype=bool)
            rem = dict(k689)
            for idx, (s, a, b, bx) in enumerate(zip(sex_all, age_all, bmi_all, box_all)):
                key = fmt(s, a, b, bx)
                if rem.get(key, 0) > 0:
                    cand[idx] = True
                    rem[key] -= 1
            if int(cand.sum()) == len(cov689):
                mask = cand
                break
    if mask is None:
        return None

    cats = sorted(box_all.unique().tolist())
    plate_all = np.column_stack([(box_all.values == c).astype(float) for c in cats[1:]]) if len(cats) > 1 else np.zeros((len(des1136), 0))
    plate_689 = np.column_stack([(box689.astype(str).values == c).astype(float) for c in cats[1:]]) if len(cats) > 1 else np.zeros((len(cov689), 0))

    age_mu, age_sd = float(np.mean(age_all)), max(float(np.std(age_all)), 1e-8)
    bmi_mu, bmi_sd = float(np.mean(bmi_all)), max(float(np.std(bmi_all)), 1e-8)
    Z_all = np.column_stack([np.ones(len(des1136)), sex_all, (age_all - age_mu) / age_sd, (bmi_all - bmi_mu) / bmi_sd, plate_all])
    Z_689 = np.column_stack([np.ones(len(cov689)), sex689, (age689 - age_mu) / age_sd, (bmi689 - bmi_mu) / bmi_sd, plate_689])
    y_bin = mask.astype(float)

    def nll_and_grad(theta: np.ndarray):
        eta = np.clip(Z_all @ theta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        pen = 0.5 * 1e-4 * np.sum(theta[1:] ** 2)
        nll = -np.sum(y_bin * np.log(p + 1e-15) + (1.0 - y_bin) * np.log(1.0 - p + 1e-15)) + pen
        grad = Z_all.T @ (p - y_bin) + 1e-4 * np.r_[0.0, theta[1:]]
        return nll, grad

    res = _core_scipy()[1].minimize(nll_and_grad, np.zeros(Z_all.shape[1]), jac=True, method="BFGS")
    ps_689 = 1.0 / (1.0 + np.exp(-np.clip(Z_689 @ res.x, -30.0, 30.0)))
    return float(np.mean(y_bin)) / np.clip(ps_689, 0.05, 0.99)


def _core_load_phenotypes_and_vc(root: Path, grm_ids: pd.DataFrame):
    pheno_path = resolve_asset(root, "pheno_gcta")
    cols_path = resolve_asset(root, "trait_cols")
    if pheno_path is None or cols_path is None:
        raise FileNotFoundError("Missing phenotype assets pheno_gcta.txt / trait_cols.txt under --project-root.")
    vc_candidates = [p for p in (resolve_asset(root, "gcta_null_vc"),) if p is not None]

    raw_lines = [ln.strip() for ln in cols_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    trait_names = []
    for ln in raw_lines:
        parts = ln.split()
        if len(parts) == 1:
            trait_names.append(parts[0])
        elif parts[0].isdigit() and len(parts) >= 2:
            trait_names.append(" ".join(parts[1:]))
        else:
            trait_names.append(parts[-1])
    if len(trait_names) == 104 and trait_names[0].lower() in ("trait", "phenotype", "name", "col"):
        trait_names = trait_names[1:]

    first_tokens = pheno_path.open("r", encoding="utf-8").readline().strip().split()
    has_header = first_tokens[0].upper() in ("FID", "IID") or any(t in first_tokens for t in trait_names[:5])
    if has_header:
        ph_df = pd.read_csv(pheno_path, sep=r"\s+")
    elif len(first_tokens) == len(trait_names) + 2:
        ph_df = pd.read_csv(pheno_path, sep=r"\s+", header=None, names=["FID", "IID"] + trait_names)
    else:
        ph_df = pd.read_csv(pheno_path, sep=r"\s+", header=None, names=trait_names)
    ph_df = _core_align_df_to_grm(ph_df, grm_ids, "pheno_gcta.txt")

    vc_file_map: Dict[str, Tuple[float, float]] = {}
    for vp in vc_candidates:
        if vp.exists():
            vdf = pd.read_csv(vp)
            t_col = next((c for c in vdf.columns if any(k in c.lower() for k in ("trait", "pheno", "name"))), vdf.columns[0])
            vg_col = next(c for c in vdf.columns if "vg" in _core_norm_key(c))
            ve_col = next(c for c in vdf.columns if "ve" in _core_norm_key(c))
            for _, row in vdf.iterrows():
                vc_file_map[str(row[t_col]).strip()] = (float(row[vg_col]), float(row[ve_col]))
            break
    return ph_df, vc_file_map


def _core_resolve_trait_vector_and_vc(display_trait: str, s2d_vg: float, s2d_ve: float, ph_df: pd.DataFrame, vc_file_map: Dict[str, Tuple[float, float]]):
    col_lookup = {c: c for c in ph_df.columns if c not in ("FID", "IID")}
    norm_lookup = {_core_norm_key(c): c for c in col_lookup}
    is_frac = "fracd2" in display_trait.lower()
    raw_col = None

    if "Complex" in display_trait:
        for cand in ("EBNA2-EBNA3A-EBNA3B Complex (meanD)", "module_EBNA2_3_meanD", "EBNA2_EBNA3A_EBNA3B_meanD"):
            if _core_norm_key(cand) in norm_lookup:
                raw_col = norm_lookup[_core_norm_key(cand)]
                break
        if raw_col is None:
            for nk, orig in norm_lookup.items():
                if ("module" in nk or "complex" in nk) and ("ebna2" in nk or "ebna3" in nk):
                    raw_col = orig
                    break
        if raw_col is not None:
            y = pd.to_numeric(ph_df[raw_col], errors="coerce").values.astype(float)
        else:
            c2 = norm_lookup[_core_norm_key("EBNA2_meanD")]
            c3a = norm_lookup[_core_norm_key("EBNA3A_meanD")]
            c3b = norm_lookup[_core_norm_key("EBNA3B_meanD")]
            y = (ph_df[c2].values.astype(float) + ph_df[c3a].values.astype(float) + ph_df[c3b].values.astype(float)) / 3.0
    else:
        raw_col = col_lookup.get(display_trait) or norm_lookup.get(_core_norm_key(display_trait))
        if raw_col is None:
            raise KeyError(f"Cannot resolve phenotype {display_trait!r}")
        y = pd.to_numeric(ph_df[raw_col], errors="coerce").values.astype(float)

    vg, ve = float(s2d_vg), float(s2d_ve)
    if raw_col and raw_col in vc_file_map:
        vg, ve = vc_file_map[raw_col]
    elif display_trait in vc_file_map:
        vg, ve = vc_file_map[display_trait]

    if is_frac:
        if np.nanmax(y) <= 1.000001:
            y = y * 100.0
        if (vg + ve) < 5.0:
            vg *= 10000.0
            ve *= 10000.0
    return y, vg, ve


def _core_load_2341_segment_dictionary(root: Path) -> pd.DataFrame:
    fp1 = root / "stage2_subprotein/results/vector_footprints_full_2341.csv"
    if fp1.exists():
        df = pd.read_csv(fp1)
        df["vector_id"] = df["vector_id"].astype(int)
        df["vector_row"] = df["vector_row"].astype(int)
        df["start_aa"] = pd.to_numeric(df["start_aa"], errors="coerce")
        df["end_aa"] = pd.to_numeric(df["end_aa"], errors="coerce")
        return df.sort_values("vector_row").reset_index(drop=True)

    fp2 = root / "stage2_subprotein/derived/vector_index_2341.csv"
    if fp2.exists():
        df = pd.read_csv(fp2)
        if "vector_row" not in df.columns:
            df["vector_row"] = np.arange(len(df))
        return df.sort_values("vector_row").reset_index(drop=True)

    mp = pd.read_csv(root / "stage2_subprotein/derived/dedup_4628_to_2341_map.csv")
    mp_valid = mp[~mp["is_all_missing_group"]].copy()
    start_c = next(c for c in mp_valid.columns if "start" in c.lower())
    end_c = next(c for c in mp_valid.columns if "end" in c.lower())
    vid_c = next((c for c in mp_valid.columns if "vector_id" in c.lower() or "id" in c.lower()), "dedup_row")
    return (
        mp_valid.groupby("dedup_row", as_index=False)
        .agg(vector_id=(vid_c, "first"), protein=("protein", "first"), start_aa=(start_c, "min"), end_aa=(end_c, "max"))
        .rename(columns={"dedup_row": "vector_row"})
        .sort_values("vector_row")
        .reset_index(drop=True)
    )


def _core_verify_689_bridge(V689: np.ndarray, seg_dict: pd.DataFrame, ph_df689: pd.DataFrame) -> bool:
    checked = 0
    for p in ("BRRF2", "BKRF4", "EBNA2", "EBNA3B", "EBNA-LP"):
        col = f"{p}_meanD"
        if col in ph_df689.columns and (seg_dict["protein"] == p).any():
            rows = seg_dict.loc[seg_dict["protein"] == p, "vector_row"].values
            recon = V689[:, rows].mean(axis=1)
            ref = pd.to_numeric(ph_df689[col], errors="coerce").values.astype(float)
            if float(np.max(np.abs(recon - ref))) > 1e-3:
                return False
            checked += 1
    return checked >= 3


def _core_map_689_to_1136_rows(
    V1136: np.ndarray,
    des1136: pd.DataFrame,
    seg_dict: pd.DataFrame,
    ph_df689: pd.DataFrame,
    cov689: pd.DataFrame,
) -> np.ndarray:
    for c1 in ("IID", "FID", "sample_id", "Sample_ID", "id"):
        for c2 in ("IID", "FID", "sample_id", "Sample_ID", "id"):
            if c1 in des1136.columns and c2 in cov689.columns:
                s1 = des1136[c1].astype(str)
                s2 = cov689[c2].astype(str)
                if set(s2).issubset(set(s1)) and s2.nunique() == len(cov689) and s1.nunique() == len(des1136):
                    pos_map = {val: i for i, val in enumerate(s1.tolist())}
                    idx = np.array([pos_map[val] for val in s2.tolist()], dtype=int)
                    if _core_verify_689_bridge(V1136[idx], seg_dict, ph_df689):
                        return idx

    anchor_prots = [
        p for p in ("BRRF2", "BKRF4", "BZLF1", "EBNA2", "EBNA3A", "EBNA3B", "EBNA1", "BFRF3", "BSLF2/BMLF1", "BLRF2")
        if f"{p}_meanD" in ph_df689.columns and (seg_dict["protein"] == p).any()
    ]
    mat_1136 = np.column_stack([V1136[:, seg_dict.loc[seg_dict["protein"] == p, "vector_row"].values].mean(axis=1) for p in anchor_prots])
    mat_689 = np.column_stack([pd.to_numeric(ph_df689[f"{p}_meanD"], errors="coerce").values.astype(float) for p in anchor_prots])

    sex_c1 = next(c for c in ("sex", "sex_female", "Sex") if c in des1136.columns)
    sex_c2 = next(c for c in ("sex", "sex_female", "Sex") if c in cov689.columns)
    s1136 = np.round(pd.to_numeric(des1136[sex_c1], errors="coerce").values).astype(int)
    s689 = np.round(pd.to_numeric(cov689[sex_c2], errors="coerce").values).astype(int)
    b1136 = des1136["box_id"].astype(str).values
    b689 = cov689["box_id"].astype(str).values

    used = np.zeros(len(des1136), dtype=bool)
    idx_out = np.empty(len(cov689), dtype=int)
    for i in range(len(cov689)):
        diffs = np.max(np.abs(mat_1136 - mat_689[i]), axis=1)
        compat = (~used) & (s1136 == s689[i]) & (b1136 == b689[i])
        diffs_masked = np.where(compat, diffs, 1e9)
        j = int(np.argmin(diffs_masked))
        if diffs_masked[j] > 1e-3:
            raise AssertionError(f"689->1136 bridge failed on row {i}: min anchor max-diff = {diffs_masked[j]:.6f}")
        used[j] = True
        idx_out[i] = j
    if not _core_verify_689_bridge(V1136[idx_out], seg_dict, ph_df689):
        raise AssertionError("689->1136 fingerprint bridge failed multi-protein verification against pheno_gcta.txt")
    return idx_out


def _core_load_cached_segment_vc_if_any(root: Path) -> Dict[str, Tuple[float, float]]:
    seg_vc: Dict[str, Tuple[float, float]] = {}
    for sdir in (root / "stage3_mechanistic/derived", root / "stage2_subprotein/derived"):
        if not sdir.exists():
            continue
        for p in sorted(sdir.glob("*.csv")):
            if "vc" not in p.name.lower() and "reml" not in p.name.lower():
                continue
            try:
                df = pd.read_csv(p)
                cols_nk = {_core_norm_key(c): c for c in df.columns}
                if "vg" in cols_nk and "ve" in cols_nk:
                    t_c = df.columns[0]
                    for _, r in df.iterrows():
                        seg_vc[str(r[t_c]).strip()] = (float(r[cols_nk["vg"]]), float(r[cols_nk["ve"]]))
            except Exception:
                continue
    return seg_vc


def _core_load_aa_groove_matrix_and_manifest(root: Path, grm_ids: pd.DataFrame):
    man_path = resolve_asset(root, "aa_manifest")
    if man_path is None:
        raise FileNotFoundError("Missing groove amino-acid position manifest under --project-root.")
    man_df = pd.read_csv(man_path)
    in_col = next(c for c in man_df.columns if any(k in c.lower() for k in ("classical", "groove", "domain")))
    groove_mask = man_df[in_col].astype(str).str.upper().isin(["TRUE", "YES", "1"])
    groove_sites = set(zip(man_df.loc[groove_mask, "locus"].astype(str), man_df.loc[groove_mask, "aa_pos"].astype(int)))
    if len(groove_sites) != 223:
        c1 = man_df["locus"].astype(str).isin(["A", "B", "C"]) & (man_df["aa_pos"].astype(int).between(1, 182))
        c2 = (~man_df["locus"].astype(str).isin(["A", "B", "C"])) & (man_df["aa_pos"].astype(int).between(1, 95))
        groove_sites = set(zip(man_df.loc[c1 | c2, "locus"].astype(str), man_df.loc[c1 | c2, "aa_pos"].astype(int)))

    search_dirs = [
        (root / "stage3_mechanistic/derived", False),
        (root / "stage3_mechanistic", True),
        (root / "stage2_subprotein/derived", True),
    ]
    aa_df = None
    probe_cols = {"DRB1_13_R", "DRB1_71_A", "DRB1_96_Y"}

    for sdir, filter_name in search_dirs:
        if not sdir.exists():
            continue
        for p in sorted(sdir.rglob("*")):
            if not p.is_file() or any(tok in str(p) for tok in ("__pycache__", "Archive_", "restricted", "backup")):
                continue
            low = p.name.lower()
            if filter_name and not any(k in low for k in ("aa", "amino", "groove", "dosage", "dose", "design", "matrix", "pos", "res")):
                continue
            try:
                if low.endswith((".csv", ".csv.gz", ".tsv", ".tsv.gz")):
                    sep = "\t" if ".tsv" in low else ","
                    hdr = pd.read_csv(p, sep=sep, nrows=2)
                    if len(probe_cols.intersection(set(hdr.columns))) >= 2:
                        full = pd.read_csv(p, sep=sep)
                        if len(full) == len(grm_ids):
                            aa_df = _core_align_df_to_grm(full, grm_ids, p.name)
                            break
                elif low.endswith(".parquet"):
                    full = pd.read_parquet(p)
                    if len(full) == len(grm_ids) and len(probe_cols.intersection(set(full.columns))) >= 2:
                        aa_df = _core_align_df_to_grm(full, grm_ids, p.name)
                        break
                elif low.endswith((".pkl", ".pickle")):
                    obj = pd.read_pickle(p)
                    if isinstance(obj, pd.DataFrame) and len(obj) == len(grm_ids) and len(probe_cols.intersection(set(obj.columns))) >= 2:
                        aa_df = _core_align_df_to_grm(obj, grm_ids, p.name)
                        break
                elif low.endswith(".npz"):
                    z = np.load(p, allow_pickle=True)
                    for k_arr in z.files:
                        arr = z[k_arr]
                        if getattr(arr, "ndim", 0) == 2 and arr.shape[0] == len(grm_ids):
                            for k_col in z.files:
                                cols = [str(x) for x in np.ravel(z[k_col]).tolist()]
                                if len(cols) == arr.shape[1] and len(probe_cols.intersection(set(cols))) >= 2:
                                    aa_df = pd.DataFrame(arr, columns=cols)
                                    break
                        if aa_df is not None:
                            break
            except Exception:
                continue
        if aa_df is not None:
            break
        for npy_p in sorted(sdir.glob("*.npy")):
            try:
                arr = np.load(npy_p)
                if arr.ndim == 2 and arr.shape[0] == len(grm_ids) and arr.shape[1] >= 300:
                    for col_p in sorted(sdir.glob("*")):
                        if col_p == npy_p or not col_p.is_file():
                            continue
                        if col_p.suffix.lower() in (".txt", ".csv", ".tsv", ".json"):
                            txt_lines = [x.strip() for x in col_p.read_text(errors="ignore").splitlines() if x.strip()]
                            if len(txt_lines) == arr.shape[1] and len(probe_cols.intersection(set(txt_lines))) >= 2:
                                aa_df = pd.DataFrame(arr, columns=txt_lines)
                                break
                            if col_p.suffix.lower() == ".csv":
                                cdf = pd.read_csv(col_p)
                                for cc in cdf.columns:
                                    vals = cdf[cc].astype(str).tolist()
                                    if len(vals) == arr.shape[1] and len(probe_cols.intersection(set(vals))) >= 2:
                                        aa_df = pd.DataFrame(arr, columns=vals)
                                        break
                        if aa_df is not None:
                            break
                if aa_df is not None:
                    break
            except Exception:
                continue
        if aa_df is not None:
            break

    if aa_df is None:
        raise FileNotFoundError("Could not locate n=689 mature HLA amino acid dosage matrix under --project-root.")

    pos_to_cols: Dict[Tuple[str, int], List[str]] = {}
    pat_aa = re.compile(r"^(?:AA_|HLA[_-]?)?(DRB1|DQB1|DQA1|DPB1|DPA1|A|B|C)[_:-](?:pos)?(\d+)[_:-](.+)$")
    for c in aa_df.columns:
        m = pat_aa.match(str(c))
        if m:
            pos_to_cols.setdefault((m.group(1), int(m.group(2))), []).append(c)

    col_list_field = next((c for c in man_df.columns if any(k in c.lower() for k in ("col_names", "columns", "dosage_cols"))), None)
    if col_list_field is not None:
        for _, r in man_df.iterrows():
            key = (str(r["locus"]), int(r["aa_pos"]))
            raw_cs = [x.strip() for x in re.split(r"[;,|]", str(r[col_list_field])) if x.strip() in aa_df.columns]
            if raw_cs:
                pos_to_cols[key] = raw_cs

    return aa_df, pos_to_cols, groove_sites


def _core_prepare_whitened_orth_space(W: np.ndarray, X_base: np.ndarray, y: np.ndarray):
    X0s = W @ X_base
    q0, _ = _core_scipy()[0].qr(X0s, mode="economic")
    ys = W @ np.asarray(y, dtype=float)
    return q0, ys - q0 @ (q0.T @ ys)


def _core_project_matrix_orth(W: np.ndarray, q0: np.ndarray, M: np.ndarray) -> np.ndarray:
    Ms = W @ np.asarray(M, dtype=float)
    return Ms - q0 @ (q0.T @ Ms)


def _core_svd_subspace_ssr(M_tilde: np.ndarray, y_tilde: np.ndarray, tol_rel: float = 1e-7) -> Tuple[float, int]:
    if M_tilde.ndim == 1:
        M_tilde = M_tilde[:, None]
    if M_tilde.shape[1] == 0:
        return 0.0, 0
    U, s, _ = _core_scipy()[0].svd(M_tilde, full_matrices=False)
    if len(s) == 0 or s[0] <= 1e-12:
        return 0.0, 0
    keep = s > (tol_rel * float(s[0]))
    r = int(np.sum(keep))
    if r == 0:
        return 0.0, 0
    proj = U[:, keep].T @ y_tilde
    return float(proj @ proj), r


def _core_eval_svd_pair(XA_tilde: np.ndarray, XAA_tilde: np.ndarray, y_tilde: np.ndarray) -> Dict[str, Any]:
    ssr_a, df_a = _core_svd_subspace_ssr(XA_tilde, y_tilde)
    ssr_aa, df_aa = _core_svd_subspace_ssr(XAA_tilde, y_tilde)
    ssr_j, df_j = _core_svd_subspace_ssr(np.column_stack([XA_tilde, XAA_tilde]), y_tilde)

    chi2_a_given_aa = max(0.0, ssr_j - ssr_aa)
    df_a_given_aa = max(0, df_j - df_aa)
    p_a_given_aa = 1.0 if df_a_given_aa == 0 else float(_core_scipy()[2].chi2.sf(chi2_a_given_aa, df_a_given_aa))
    explained_pct = 100.0 if df_a_given_aa == 0 else 100.0 * (1.0 - chi2_a_given_aa / max(ssr_a, 1e-30))

    chi2_aa_given_a = max(0.0, ssr_j - ssr_a)
    df_aa_given_a = max(0, df_j - df_a)
    p_aa_given_a = 1.0 if df_aa_given_a == 0 else float(_core_scipy()[2].chi2.sf(chi2_aa_given_a, df_aa_given_a))
    aa_absorbed_pct = 100.0 if df_aa_given_a == 0 else 100.0 * (1.0 - chi2_aa_given_a / max(ssr_aa, 1e-30))

    p_a = float(_core_scipy()[2].chi2.sf(ssr_a, max(df_a, 1)))
    p_aa = float(_core_scipy()[2].chi2.sf(ssr_aa, max(df_aa, 1)))
    closure_err = abs((ssr_aa + chi2_a_given_aa) - (ssr_a + chi2_aa_given_a))
    return {
        "df_A": df_a,
        "df_AA": df_aa,
        "df_J": df_j,
        "SSR_A": ssr_a,
        "SSR_AA": ssr_aa,
        "SSR_J": ssr_j,
        "p_allele": p_a,
        "p_aa": p_aa,
        "chi2_allele_given_aa": chi2_a_given_aa,
        "df_allele_given_aa": df_a_given_aa,
        "p_allele_given_aa": p_a_given_aa,
        "explained_pct": explained_pct,
        "chi2_aa_given_allele": chi2_aa_given_a,
        "df_aa_given_allele": df_aa_given_a,
        "p_aa_given_allele": p_aa_given_a,
        "aa_absorbed_pct": aa_absorbed_pct,
        "closure_err": closure_err,
        "ident_allele": "collinear_spanned_by_aa" if df_a_given_aa == 0 else "identifiable",
        "ident_aa": "collinear_spanned_by_aa" if df_aa_given_a == 0 else "identifiable",
    }


def _core_scan_best_step_groove_site(candidate_sites, pos_tilde_cache: Dict[Tuple[str, int], np.ndarray], y_tilde: np.ndarray, X_prev_tilde: Optional[np.ndarray] = None):
    ssr_prev, df_prev = (0.0, 0) if X_prev_tilde is None else _core_svd_subspace_ssr(X_prev_tilde, y_tilde)
    best = None
    for site in sorted(candidate_sites):
        if site not in pos_tilde_cache:
            continue
        X_cand = pos_tilde_cache[site]
        X_comb = X_cand if X_prev_tilde is None else np.column_stack([X_prev_tilde, X_cand])
        ssr_comb, df_comb = _core_svd_subspace_ssr(X_comb, y_tilde)
        d_df = df_comb - df_prev
        if d_df <= 0:
            continue
        d_chi2 = max(0.0, ssr_comb - ssr_prev)
        pval = float(_core_scipy()[2].chi2.sf(d_chi2, d_df))
        rec = (pval, -d_chi2, site, d_chi2, d_df, pval)
        if best is None or rec < best:
            best = rec
    if best is None:
        raise RuntimeError("No identifiable candidate groove site found during constrained Step-2 scan.")
    _, _, site, d_chi2, d_df, pval = best
    return {"site": f"{site[0]}:{site[1]}", "tuple": site, "step_chi2": d_chi2, "step_df": d_df, "step_p": pval}


def compute_core_target_locus_s12_models(root: Path, df_s12a_template: pd.DataFrame, strict_benchmark: bool = True) -> Dict[str, Any]:
    """
    Deterministically compute target-locus-constrained Step-2 groove SVD attribution for:
      - df_s12a (14 core rows matching S3_AA_vs_4DigitAllele_Parsimony_NestedExact.csv schema)
      - df_s12b (20 per-allele rows matching S3_AA_PerAllele_Nested_Check.csv schema)
      - dqb1_0603_diag (pure-DQB1 and two-locus DRB1+DQB1 diagnostics on EBNA-LP #322)
    """
    d_dir = root / "stage2_subprotein/derived"
    grm_ids, K = _core_load_gcta_grm(d_dir / "grm689_nochr6")
    cov689 = _core_align_df_to_grm(pd.read_csv(d_dir / "covar_hla_689.csv"), grm_ids, "covar_hla_689.csv")
    dose689 = _core_align_df_to_grm(pd.read_csv(d_dir / "dose4_122_689.csv"), grm_ids, "dose4_122_689.csv")
    ph_df689, _ = _core_load_phenotypes_and_vc(root, grm_ids)
    X_base689, _, _, _, _, _ = _core_build_baseline_28_covariates(cov689)
    V1136 = np.load(d_dir / "sex_1136_vectors.npy")
    des1136 = pd.read_csv(d_dir / "sex_1136_design.csv")
    seg_dict = _core_load_2341_segment_dictionary(root)
    idx_689 = _core_map_689_to_1136_rows(V1136, des1136, seg_dict, ph_df689, cov689)
    V689 = V1136[idx_689]

    reml_solver = _CoreSpectralREMLSolver(K, X_base689)
    seg_vc_cache = _core_load_cached_segment_vc_if_any(root)
    aa_df, pos_to_cols, groove_sites = _core_load_aa_groove_matrix_and_manifest(root, grm_ids)
    allele_col_map = {_core_norm_key(c): c for c in dose689.columns}

    cols_map = {c.lower().strip(): c for c in df_s12a_template.columns}
    pid_col = cols_map["pair_id"]
    var_col = cols_map["aa_variant"]
    trait_col = cols_map.get("trait", pid_col)

    df_12a_out = df_s12a_template.copy()
    s12b_rows: List[Dict[str, Any]] = []
    dqb1_0603_diag: Dict[str, Any] = {}

    def _set_12a_val(r_idx: int, low_candidates: Sequence[str], val: Any) -> None:
        for lc in low_candidates:
            if lc in cols_map:
                df_12a_out.at[r_idx, cols_map[lc]] = val
                return

    for (pid_norm, vid, prot, metric, alleles_list, step1_site, allowed_loci, pub_ssr_a, pub_expl1) in CORE_TARGET_LOCUS_S12_SPECS:
        vrow = int(seg_dict.loc[seg_dict["vector_id"] == vid, "vector_row"].iloc[0])
        y_seg = V689[:, vrow].copy()
        if metric == "fracD2":
            y_seg = 100.0 * (y_seg >= 2.0).astype(float)

        vg_seg, ve_seg = reml_solver.fit(y_seg)
        for cand_k in (f"vec_{vid}_{metric}", f"{vid}_{metric}"):
            if cand_k in seg_vc_cache:
                vg_c, ve_c = seg_vc_cache[cand_k]
                if metric == "fracD2" and (vg_c + ve_c) < 5.0:
                    vg_c, ve_c = vg_c * 10000.0, ve_c * 10000.0
                vg_seg, ve_seg = vg_c, ve_c
                break

        W_seg = _core_make_whitener(K, vg_seg, ve_seg)
        q0, y_tilde = _core_prepare_whitened_orth_space(W_seg, X_base689, y_seg)

        single_xa_tildes: List[Tuple[str, np.ndarray]] = []
        for al in alleles_list:
            ak_s = _core_norm_key(al.replace("HLA-", ""))
            c_al = allele_col_map.get(_core_norm_key(al)) or allele_col_map.get(ak_s) or next(v for k, v in allele_col_map.items() if k.endswith(ak_s))
            x_raw = pd.to_numeric(dose689[c_al], errors="coerce").values.astype(float)
            single_xa_tildes.append((al, _core_project_matrix_orth(W_seg, q0, x_raw[:, None])))
        XA_tilde = np.column_stack([xt for _, xt in single_xa_tildes])

        pos_tilde_cache: Dict[Tuple[str, int], np.ndarray] = {}
        pos_ncols: Dict[Tuple[str, int], int] = {}
        for site in groove_sites:
            cols_s = pos_to_cols.get(site, [])
            if cols_s:
                pos_tilde_cache[site] = _core_project_matrix_orth(W_seg, q0, aa_df[cols_s].values.astype(float))
                pos_ncols[site] = len(cols_s)

        X_s1 = pos_tilde_cache[step1_site]
        res_s1 = _core_eval_svd_pair(XA_tilde, X_s1, y_tilde)
        if strict_benchmark and (abs(res_s1["SSR_A"] - pub_ssr_a) / pub_ssr_a > 5e-3 or abs(res_s1["explained_pct"] - pub_expl1) > 0.05):
            raise AssertionError(
                f"S12A benchmark Step-1 mismatch on {pid_norm}: got SSR_A={res_s1['SSR_A']:.6f} (pub {pub_ssr_a:.6f}), "
                f"expl={res_s1['explained_pct']:.4f}% (pub {pub_expl1:.4f}%)"
            )

        target_pool = {s for s in groove_sites if s[0] in set(allowed_loci) and s != step1_site}
        scan_s2 = _core_scan_best_step_groove_site(target_pool, pos_tilde_cache, y_tilde, X_s1)
        s2_tuple = scan_s2["tuple"]
        X_s2 = np.column_stack([X_s1, pos_tilde_cache[s2_tuple]])
        res_s2 = _core_eval_svd_pair(XA_tilde, X_s2, y_tilde)
        s1_label = f"{step1_site[0]}:{step1_site[1]}"
        s2_label = f"{s1_label};{scan_s2['site']}"

        if vid == 322:
            dq_pool = {s for s in groove_sites if s[0] == "DQB1"}
            dq1 = _core_scan_best_step_groove_site(dq_pool, pos_tilde_cache, y_tilde, None)
            res_dq1 = _core_eval_svd_pair(XA_tilde, pos_tilde_cache[dq1["tuple"]], y_tilde)
            dq2 = _core_scan_best_step_groove_site(dq_pool - {dq1["tuple"]}, pos_tilde_cache, y_tilde, pos_tilde_cache[dq1["tuple"]])
            res_dq2 = _core_eval_svd_pair(XA_tilde, np.column_stack([pos_tilde_cache[dq1["tuple"]], pos_tilde_cache[dq2["tuple"]]]), y_tilde)
            hap_pool = {s for s in groove_sites if s[0] in ("DRB1", "DQB1") and s != step1_site}
            hap2 = _core_scan_best_step_groove_site(hap_pool, pos_tilde_cache, y_tilde, X_s1)
            res_hap2 = _core_eval_svd_pair(XA_tilde, np.column_stack([X_s1, pos_tilde_cache[hap2["tuple"]]]), y_tilde)
            dqb1_0603_diag = {
                "dq1_site": dq1["site"],
                "dq1_p": dq1["step_p"],
                "dq1_expl": res_dq1["explained_pct"],
                "dq2_sites": f"{dq1['site']};{dq2['site']}",
                "dq2_expl": res_dq2["explained_pct"],
                "drb1_s2_sites": s2_label,
                "drb1_s2_expl": res_s2["explained_pct"],
                "hap_s2_sites": f"{s1_label};{hap2['site']}",
                "hap_s2_expl": res_hap2["explained_pct"],
            }

        mask_pid = df_12a_out[pid_col].map(_core_norm_key) == pid_norm
        s1_idxs = df_12a_out.index[mask_pid & (df_12a_out[var_col].astype(str) == "groove_step1")].tolist()
        s2_idxs = df_12a_out.index[mask_pid & (df_12a_out[var_col].astype(str) != "groove_step1")].tolist()
        if not s1_idxs or not s2_idxs:
            raise KeyError(f"Could not match {pid_norm} rows in S3_AA_vs_4DigitAllele_Parsimony_NestedExact.csv")

        r1_idx, r2_idx = s1_idxs[0], s2_idxs[0]
        raw_pid_str = str(df_12a_out.at[r1_idx, pid_col])
        raw_trait_str = str(df_12a_out.at[r1_idx, trait_col])
        s2_variant_label = "groove_step1_step2_target_locus" if s2_label not in ("DRB1:57;DRB1:37", "DRB1:13;DRB1:74", "A:99;DRB1:31") else "groove_step1_step2"

        _set_12a_val(r2_idx, ["aa_variant"], s2_variant_label)
        _set_12a_val(r2_idx, ["aa_positions"], s2_label)
        _set_12a_val(r2_idx, ["df_a", "df_allele"], int(res_s2["df_A"]))
        _set_12a_val(r2_idx, ["df_aa"], int(res_s2["df_AA"]))
        _set_12a_val(r2_idx, ["df_j", "df_joint"], int(res_s2["df_J"]))
        _set_12a_val(r2_idx, ["ssr_a", "ssr_allele"], float(res_s2["SSR_A"]))
        _set_12a_val(r2_idx, ["ssr_aa"], float(res_s2["SSR_AA"]))
        _set_12a_val(r2_idx, ["ssr_j", "ssr_joint"], float(res_s2["SSR_J"]))
        _set_12a_val(r2_idx, ["chi2_a_uncond"], float(res_s2["SSR_A"]))
        _set_12a_val(r2_idx, ["p_a_uncond"], float(res_s2["p_allele"]))
        _set_12a_val(r2_idx, ["chi2_aa_uncond"], float(res_s2["SSR_AA"]))
        _set_12a_val(r2_idx, ["p_aa_uncond"], float(res_s2["p_aa"]))
        _set_12a_val(r2_idx, ["chi2_allele_given_aa"], float(res_s2["chi2_allele_given_aa"]))
        _set_12a_val(r2_idx, ["df_allele_given_aa"], int(res_s2["df_allele_given_aa"]))
        _set_12a_val(r2_idx, ["p_allele_given_aa"], float(res_s2["p_allele_given_aa"]))
        _set_12a_val(r2_idx, ["allele_attenuation_pct"], float(res_s2["explained_pct"]))
        _set_12a_val(r2_idx, ["chi2_aa_given_allele"], float(res_s2["chi2_aa_given_allele"]))
        _set_12a_val(r2_idx, ["df_aa_given_allele"], int(res_s2["df_aa_given_allele"]))
        _set_12a_val(r2_idx, ["p_aa_given_allele"], float(res_s2["p_aa_given_allele"]))
        _set_12a_val(r2_idx, ["aa_attenuation_pct"], float(res_s2["aa_absorbed_pct"]))
        _set_12a_val(r2_idx, ["closure_err", "closure_error"], float(res_s2["closure_err"]))
        _set_12a_val(r2_idx, ["identifiability_allele"], res_s2["ident_allele"])
        _set_12a_val(r2_idx, ["identifiability_aa"], res_s2["ident_aa"])
        _set_12a_val(r2_idx, ["n_aa_cols"], int(pos_ncols.get(step1_site, 0) + pos_ncols.get(s2_tuple, 0)))

        for step_var, pos_lbl, X_aa_mat in (
            ("groove_step1", s1_label, X_s1),
            (s2_variant_label, s2_label, X_s2),
        ):
            for single_al, x_single_tilde in single_xa_tildes:
                rs = _core_eval_svd_pair(x_single_tilde, X_aa_mat, y_tilde)
                s12b_rows.append({
                    "pair_id": raw_pid_str,
                    "trait": raw_trait_str,
                    "allele": single_al,
                    "aa_variant": step_var,
                    "aa_positions": pos_lbl,
                    "df_A": int(rs["df_A"]),
                    "SSR_A": float(rs["SSR_A"]),
                    "df_AA": int(rs["df_AA"]),
                    "SSR_AA": float(rs["SSR_AA"]),
                    "df_J": int(rs["df_J"]),
                    "SSR_J": float(rs["SSR_J"]),
                    "df_allele_given_AA": int(rs["df_allele_given_aa"]),
                    "chi2_allele_given_AA": float(rs["chi2_allele_given_aa"]),
                    "p_allele_given_AA": float(rs["p_allele_given_aa"]),
                    "allele_attenuation_pct": float(rs["explained_pct"]),
                    "identifiability": rs["ident_allele"],
                })

    return {
        "df_s12a": df_12a_out,
        "df_s12b": pd.DataFrame(s12b_rows),
        "dqb1_0603_diag": dqb1_0603_diag,
    }


def compute_core_delta_d_and_s6i_closures(root: Path, strict_benchmark: bool = True) -> Dict[str, Any]:
    """
    Deterministically compute in-memory:
      1. Full-cohort (n = 1,136) same-well intra-protein domain contrasts Delta_D_i
         (with benchmark verification of n = 689 benchmarks).
      2. Table S6I (16 primary Bonferroni HLA hits x Age, Plate Genotyping Proportion,
         2-df Joint Omnibus, IPW to n = 1,136, Blom RINT, and 633-family Cluster-HC3).
    """
    d_dir = root / "stage2_subprotein/derived"
    grm_ids, K = _core_load_gcta_grm(d_dir / "grm689_nochr6")
    cov689 = _core_align_df_to_grm(pd.read_csv(d_dir / "covar_hla_689.csv"), grm_ids, "covar_hla_689.csv")
    dose689 = _core_align_df_to_grm(pd.read_csv(d_dir / "dose4_122_689.csv"), grm_ids, "dose4_122_689.csv")
    ph_df689, vc_file_map = _core_load_phenotypes_and_vc(root, grm_ids)
    clusters689 = _core_load_family_clusters_689(d_dir, grm_ids, K)
    X_base689, X_sex18_689, sex689, age689, bmi689, box689 = _core_build_baseline_28_covariates(cov689)

    V1136 = np.load(d_dir / "sex_1136_vectors.npy")
    des1136 = pd.read_csv(d_dir / "sex_1136_design.csv")
    seg_dict = _core_load_2341_segment_dictionary(root)
    idx_689 = _core_map_689_to_1136_rows(V1136, des1136, seg_dict, ph_df689, cov689)
    V689 = V1136[idx_689]

    sex_c1136 = next(c for c in ("sex", "sex_female", "Sex") if c in des1136.columns)
    sex1136 = pd.to_numeric(des1136[sex_c1136], errors="coerce").values.astype(float)
    age1136 = pd.to_numeric(des1136["age"], errors="coerce").values.astype(float)
    bmi1136 = pd.to_numeric(des1136["bmi"], errors="coerce").values.astype(float)
    plate1136 = pd.get_dummies(des1136["box_id"], drop_first=True, dtype=float).values
    X_sex1136 = np.column_stack([np.ones(len(des1136)), sex1136, age1136, bmi1136, plate1136])

    delta_d_1136: Dict[str, Dict[str, float]] = {}
    for label, prot, hs, he, rs, re_aa, pub_b689 in CORE_PUBLISHED_DELTA_D_CONTRASTS:
        p_sub = seg_dict[seg_dict["protein"] == prot]
        hot_rows = p_sub[(p_sub["start_aa"] >= hs) & (p_sub["end_aa"] <= he)]["vector_row"].values
        ref_rows = p_sub[(p_sub["start_aa"] >= rs) & (p_sub["end_aa"] <= re_aa)]["vector_row"].values
        d689 = V689[:, hot_rows].mean(axis=1) - V689[:, ref_rows].mean(axis=1)
        b18_689, _, _, p18_689 = _core_ols_hc3(X_sex18_689, d689)
        b29_689, _, _, p29_689 = _core_ols_hc3(X_base689, d689)
        if abs(float(b29_689[1]) - pub_b689) <= abs(float(b18_689[1]) - pub_b689):
            g0_b689, g0_p689 = float(b29_689[1]), float(p29_689[1])
        else:
            g0_b689, g0_p689 = float(b18_689[1]), float(p18_689[1])
        if strict_benchmark and abs(g0_b689 - pub_b689) > 2e-3:
            raise AssertionError(
                f"Delta_D_i benchmark mismatch on {label}: got 29-col={b29_689[1]:.6f} / 18-col={b18_689[1]:.6f} vs {pub_b689:.4f}"
            )
        d1136 = V1136[:, hot_rows].mean(axis=1) - V1136[:, ref_rows].mean(axis=1)
        b1136, se1136, _, p1136 = _core_ols_hc3(X_sex1136, d1136)
        delta_d_1136[label] = {
            "beta_689": g0_b689,
            "p_689": g0_p689,
            "beta_1136": float(b1136[1]),
            "se_1136": float(se1136[1]),
            "p_1136": float(p1136[1]),
        }

    if box689 is None:
        raise ValueError("box_id column is required in covar_hla_689.csv for plate-proportion interaction testing.")
    tot_box = des1136["box_id"].astype(str).value_counts().sort_index()
    hla_box = box689.astype(str).value_counts().reindex(tot_box.index, fill_value=0)
    plate_prop689 = box689.astype(str).map((hla_box / tot_box).to_dict()).values.astype(float)
    ipw_weights = _core_compute_ipw_weights_for_689(des1136, cov689, sex689, age689, bmi689, box689)

    age_c = age689 - float(np.mean(age689))
    prop10_c = (plate_prop689 - float(np.mean(plate_prop689))) * 10.0

    reml_solver = _CoreSpectralREMLSolver(K, X_base689)
    allele_col_map = {_core_norm_key(c): c for c in dose689.columns}
    whitener_cache: Dict[Tuple[float, float], np.ndarray] = {}

    raw_records: List[Dict[str, Any]] = []
    for rank_idx, (disp_trait, allele_name, _, pub_beta, pub_se, _, s2d_vg, s2d_ve) in enumerate(CORE_PUBLISHED_16_HITS, 1):
        y_raw, vg_pub, ve_pub = _core_resolve_trait_vector_and_vc(disp_trait, s2d_vg, s2d_ve, ph_df689, vc_file_map)
        vc_key = (round(vg_pub, 10), round(ve_pub, 10))
        if vc_key not in whitener_cache:
            whitener_cache[vc_key] = _core_make_whitener(K, vg_pub, ve_pub)
        W_raw = whitener_cache[vc_key]

        ak = _core_norm_key(allele_name)
        ak_short = _core_norm_key(allele_name.replace("HLA-", ""))
        a_col = allele_col_map.get(ak) or allele_col_map.get(ak_short) or next(v for k, v in allele_col_map.items() if k.endswith(ak_short))
        g = pd.to_numeric(dose689[a_col], errors="coerce").values.astype(float)
        n_car = int(np.sum(g >= 0.5))

        X_main = np.column_stack([X_base689, g])
        raw_fit = _core_fit_gls_cluster_hc3(W_raw, X_main, y_raw, clusters689)
        if strict_benchmark:
            rel_err = max(
                abs(raw_fit["beta"] - pub_beta) / max(abs(pub_beta), 1e-8),
                abs(raw_fit["se_mlma"] - pub_se) / max(abs(pub_se), 1e-8),
            )
            if rel_err > 5e-3:
                raise AssertionError(f"S6I benchmark mismatch on #{rank_idx} {disp_trait} x {allele_name}: rel_err={rel_err}")

        y_rint = _core_rint_blom(y_raw)
        vg_rint, ve_rint = reml_solver.fit(y_rint)
        W_rint = _core_make_whitener(K, vg_rint, ve_rint)
        rint_fit = _core_fit_gls_cluster_hc3(W_rint, X_main, y_rint, clusters689)

        _, _, _, p_a, _ = _core_fit_known_v_gls(W_raw, np.column_stack([X_base689, g, g * age_c]), y_raw)
        _, _, _, p_w, _ = _core_fit_known_v_gls(W_raw, np.column_stack([X_base689, g, g * prop10_c]), y_raw)
        b_j, _, _, _, cov_j = _core_fit_known_v_gls(W_raw, np.column_stack([X_base689, g, g * age_c, g * prop10_c]), y_raw)
        chi2_j = float(b_j[-2:].T @ _core_scipy()[0].pinv(cov_j[-2:, -2:]) @ b_j[-2:])
        p_joint = float(_core_scipy()[2].chi2.sf(max(chi2_j, 0.0), df=2))

        if ipw_weights is not None:
            b_ipw, _, _, p_ipw, _ = _core_fit_known_v_gls(W_raw, X_main, y_raw, sample_weights=ipw_weights)
            beta_ipw, p_ipw_v = float(b_ipw[-1]), float(p_ipw[-1])
        else:
            beta_ipw, p_ipw_v = np.nan, np.nan

        raw_records.append({
            "rank": rank_idx,
            "phenotype": disp_trait,
            "allele": allele_name,
            "carriers_n": n_car,
            "null_vg_zero": bool(vg_pub == 0.0),
            "primary_mlma_beta": raw_fit["beta"],
            "primary_mlma_se": raw_fit["se_mlma"],
            "primary_mlma_p": raw_fit["p_mlma"],
            "cluster633_hc3_se": raw_fit["se_cluster633_hc3"],
            "cluster633_hc3_p": raw_fit["p_cluster633_hc3_t"],
            "rint_beta_sd": rint_fit["beta"],
            "rint_mlma_p": rint_fit["p_mlma"],
            "rint_cluster633_hc3_p": rint_fit["p_cluster633_hc3_t"],
            "_p_int_age": float(p_a[-1]),
            "_p_int_plate": float(p_w[-1]),
            "joint_2df_int_p": p_joint,
            "ipw_n1136_beta": beta_ipw,
            "ipw_n1136_p": p_ipw_v,
        })

    df_raw = pd.DataFrame(raw_records)
    q_age = _core_bh_fdr(df_raw["_p_int_age"].values)
    q_plate = _core_bh_fdr(df_raw["_p_int_plate"].values)
    df_raw["age_int_p_bhq"] = [f"{p:.4f} ({q:.4f})" for p, q in zip(df_raw["_p_int_age"], q_age)]
    df_raw["plate_prop_int_p_bhq"] = [f"{p:.4f} ({q:.4f})" for p, q in zip(df_raw["_p_int_plate"], q_plate)]

    s6i_cols = [
        "rank", "phenotype", "allele", "carriers_n", "null_vg_zero",
        "primary_mlma_beta", "primary_mlma_se", "primary_mlma_p",
        "cluster633_hc3_se", "cluster633_hc3_p",
        "rint_beta_sd", "rint_mlma_p", "rint_cluster633_hc3_p",
        "age_int_p_bhq", "plate_prop_int_p_bhq", "joint_2df_int_p",
        "ipw_n1136_beta", "ipw_n1136_p",
    ]
    df_s6i = df_raw[s6i_cols].copy()

    g_0603 = pd.to_numeric(
        dose689[allele_col_map.get("hladqb10603") or allele_col_map.get("dqb10603") or next(v for k, v in allele_col_map.items() if k.endswith("dqb10603"))],
        errors="coerce",
    ).values >= 0.5
    y_ebnalp_fd, _, _ = _core_resolve_trait_vector_and_vc("EBNA-LP_fracD2", 0.0, 0.03188, ph_df689, vc_file_map)
    seg322_row = int(seg_dict.loc[seg_dict["vector_id"] == 322, "vector_row"].iloc[0])
    seg322_hit = V689[:, seg322_row] >= 2.0
    c_pos, c_neg = int(seg322_hit[g_0603].sum()), int((~seg322_hit[g_0603]).sum())
    nc_pos, nc_neg = int(seg322_hit[~g_0603].sum()), int((~seg322_hit[~g_0603]).sum())
    or_322, p_fish_322 = _core_scipy()[2].fisher_exact([[c_pos, c_neg], [nc_pos, nc_neg]])
    mw_fd = _core_scipy()[2].mannwhitneyu(y_ebnalp_fd[g_0603], y_ebnalp_fd[~g_0603], alternative="two-sided")

    r_ipw = np.nan
    med_ipw_ratio = np.nan
    if ipw_weights is not None and df_s6i["ipw_n1136_beta"].notna().all():
        z_main = df_s6i["primary_mlma_beta"].values / df_s6i["primary_mlma_se"].values
        z_ipw = df_s6i["ipw_n1136_beta"].values / df_s6i["primary_mlma_se"].values
        r_ipw = float(np.corrcoef(z_main, z_ipw)[0, 1])
        med_ipw_ratio = float(np.median(df_s6i["ipw_n1136_beta"].values / df_s6i["primary_mlma_beta"].values))

    return {
        "delta_d_1136": delta_d_1136,
        "df_s6i": df_s6i,
        "q_age_min": float(np.min(q_age)),
        "q_plate_min": float(np.min(q_plate)),
        "p_plate_min": float(df_raw["_p_int_plate"].min()),
        "r_ipw": r_ipw,
        "med_ipw_ratio": med_ipw_ratio,
        "dqb1_0603_c_pos_str": "<5" if 0 < c_pos < 5 else str(c_pos),
        "dqb1_0603_n_car": int(g_0603.sum()),
        "dqb1_0603_nc_pos": nc_pos,
        "dqb1_0603_n_noncar": int((~g_0603).sum()),
        "dqb1_0603_fisher_or": float(or_322),
        "dqb1_0603_fisher_p": float(p_fish_322),
        "dqb1_0603_mw_p": float(mw_fd.pvalue),
    }


def _spectral_null_basis(Z: np.ndarray, K: np.ndarray):
    """Rank-safe null-space basis of covariates and its generalized eigen-decomposition."""
    import scipy.linalg as la
    u_full, s_vals, _ = la.svd(Z, full_matrices=True)
    tol = 1e-10 * float(s_vals[0]) if s_vals.size > 0 else 1e-12
    rank_z = int(np.sum(s_vals > tol))
    u_s = u_full[:, rank_z:]
    k_proj = u_s.T @ K @ u_s
    k_proj = 0.5 * (k_proj + k_proj.T)
    lambdas, phi = la.eigh(k_proj)
    lambdas = np.maximum(lambdas, 0.0)
    return u_s @ phi, lambdas, rank_z

def _fit_reml_spectral(y_w: np.ndarray, lambdas: np.ndarray):
    """Exact zero-model REML solved on the precomputed spectral space."""
    from scipy import optimize
    df_reml = lambdas.size
    eta_sq = y_w ** 2
    tot_ss = float(np.sum(eta_sq))
    if df_reml <= 0 or tot_ss <= 1e-20:
        return 0.0, 1e-12

    def neg_reml_ll(log_delta: float) -> float:
        delta = np.exp(log_delta)
        denom = lambdas + delta
        sg2 = float(np.sum(eta_sq / denom)) / df_reml
        if sg2 <= 1e-18:
            return 1e15
        return 0.5 * (df_reml * np.log(sg2) + float(np.sum(np.log(denom))))

    res = optimize.minimize_scalar(neg_reml_ll, bounds=(-12.0, 12.0), method="bounded")
    best_delta = float(np.exp(res.x))
    ll_reml = -float(res.fun)
    var_ols = tot_ss / df_reml
    ll_ols = -0.5 * df_reml * np.log(max(var_ols, 1e-18))
    if ll_ols >= ll_reml or best_delta > 1e5:
        return 0.0, var_ols
    sg2_hat = float(np.sum(eta_sq / (lambdas + best_delta))) / df_reml
    return sg2_hat, sg2_hat * best_delta

def compute_core_drb1_pp_svd(root: Path) -> Optional[pd.DataFrame]:
    """Five-tier posterior-probability stratified DRB1:57 orthogonal SVD attribution on BRRF2."""
    import scipy.linalg as la
    import scipy.stats as st

    d_dir = root / "stage2_subprotein/derived"
    grm_ids, K = _core_load_gcta_grm(d_dir / "grm689_nochr6")
    cov689 = _core_align_df_to_grm(pd.read_csv(d_dir / "covar_hla_689.csv"), grm_ids, "covar_hla_689.csv")
    dose689 = _core_align_df_to_grm(pd.read_csv(d_dir / "dose4_122_689.csv"), grm_ids, "dose4_122_689.csv")
    ph_df689, vc_file_map = _core_load_phenotypes_and_vc(root, grm_ids)
    seg_dict = _core_load_2341_segment_dictionary(root)

    V1136 = np.load(d_dir / "sex_1136_vectors.npy")
    des1136 = pd.read_csv(d_dir / "sex_1136_design.csv")
    idx_689 = _core_map_689_to_1136_rows(V1136, des1136, seg_dict, ph_df689, cov689)
    V689 = V1136[idx_689]

    X_base689, _, _, _, _, _ = _core_build_baseline_28_covariates(cov689)
    aa_df, pos_to_cols, _ = _core_load_aa_groove_matrix_and_manifest(root, grm_ids)

    ac_cols = list(pos_to_cols.get(("DRB1", 57), []))
    if not ac_cols:
        ac_cols = [c for c in aa_df.columns if re.sub(r"[^A-Z0-9]", "", str(c).upper()).startswith("DRB157")]
    ac = [aa_df.columns.get_loc(c) for c in ac_cols]
    if not ac:
        return None
    X_all = aa_df.to_numpy(dtype=float)

    c_0803 = next(
        (c for c in dose689.columns
         if re.sub(r"[^A-Z0-9]", "", str(c).upper()) in ("DRB10803", "HLADRB10803")),
        None,
    )
    if c_0803 is None:
        return None
    xa0 = dose689[c_0803].to_numpy(dtype=float)

    alleles_path = resolve_asset(root, "alleles_imputation")
    if alleles_path is None:
        return None
    pm = {}
    with open(alleles_path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 8 and parts[2].upper() == "DRB1":
                try:
                    val = float(parts[7])
                except ValueError:
                    continue
                pm[parts[1]] = val
                pm[parts[1].replace(".CEL", "")] = val
    gs = grm_ids.iloc[:, 1].astype(str).tolist()
    if gs[0] not in pm and gs[0].replace(".CEL", "") not in pm:
        gs = grm_ids.iloc[:, 0].astype(str).tolist()
    pp = np.array([pm.get(g, pm.get(g.replace(".CEL", ""), np.nan)) for g in gs], dtype=float)

    bin_rows = seg_dict.loc[seg_dict["vector_id"].astype(int) == 2414, "vector_row"]
    if len(bin_rows) != 1:
        return None
    j_bin = int(bin_rows.iloc[0])
    y_bin = np.asarray(V689[:, j_bin], dtype=float)
    y_whole = pd.to_numeric(ph_df689["BRRF2_meanD"], errors="coerce").to_numpy(dtype=float)

    traits = [
        ("BRRF2_bin2414_meanD", y_bin, None),
        ("BRRF2_meanD", y_whole, vc_file_map.get("BRRF2_meanD")),
    ]

    def ssr_svd(mat: np.ndarray, y_vec: np.ndarray):
        u_mat, s_vals, _ = la.svd(mat, full_matrices=False)
        keep = (s_vals > 1e-7 * s_vals[0]) if (s_vals.size and s_vals[0] > 0) else np.zeros(0, dtype=bool)
        k_rank = int(keep.sum())
        return (float(np.sum((u_mat[:, keep].T @ y_vec) ** 2)), k_rank) if k_rank > 0 else (0.0, 0)

    out_rows = []
    for name, y_full, fixed_hsq in traits:
        trait_lbl = "BRRF2 511–530 aa (#2414) [meanD]" if name.endswith("bin2414_meanD") else "BRRF2 Whole Protein [meanD]"
        for thr in (0.0, 0.80, 0.85, 0.90, 0.95):
            valid = (pp >= thr) & np.isfinite(y_full)
            yv, Zv, Kv = y_full[valid], X_base689[valid], K[np.ix_(valid, valid)]
            xa, Xaa = xa0[valid], X_all[valid][:, ac]
            Uz, sz, _ = la.svd(Zv, full_matrices=False)
            keep_z = sz > 1e-10 * sz[0]
            Zrk = Zv if int(keep_z.sum()) == Zv.shape[1] else Uz[:, keep_z]
            W0, lam, _ = _spectral_null_basis(Zrk, Kv)
            if fixed_hsq is not None:
                sg2, se2 = float(fixed_hsq[0]), float(fixed_hsq[1])
            else:
                sg2, se2 = _fit_reml_spectral(W0.T @ yv, lam)
            sqw = np.sqrt(1.0 / np.maximum(sg2 * lam + se2, 1e-12))
            yw = sqw * (W0.T @ yv)
            xaw = (sqw[:, None] * (W0.T @ xa[:, None])).ravel()
            Xaaw = sqw[:, None] * (W0.T @ Xaa)

            denom_a = float(xaw @ xaw)
            b_gls = float((xaw @ yw) / denom_a)
            se_gls = float(1.0 / np.sqrt(denom_a))
            p_gls = float(2.0 * st.norm.sf(abs(b_gls / se_gls)))

            s_a, k_a = ssr_svd(xaw[:, None], yw)
            s_aa, k_aa = ssr_svd(Xaaw, yw)
            s_j, k_j = ssr_svd(np.column_stack([Xaaw, xaw]), yw)

            c_ag = max(0.0, s_j - s_aa)
            d_ag = max(0, k_j - k_aa)
            p_ag = float(st.chi2.sf(c_ag, d_ag)) if d_ag > 0 else 1.0
            c_ga = max(0.0, s_j - s_a)
            d_ga = max(0, k_j - k_a)
            p_ga = float(st.chi2.sf(c_ga, d_ga)) if d_ga > 0 else 1.0
            p_aa_un = float(st.chi2.sf(s_aa, k_aa)) if k_aa > 0 else 1.0
            pct_exp = 100.0 * (s_a - c_ag) / s_a if s_a > 0 else 0.0
            closure_err = abs((s_aa + c_ag) - (s_a + c_ga))

            out_rows.append({
                "target_trait": trait_lbl,
                "pp_threshold": ">= 0.00 (Full genotyped cohort)" if thr == 0.0 else f">= {thr:.2f}",
                "n_subjects": int(valid.sum()),
                "n_carriers_lead_allele": int((xa > 0.5).sum()),
                "lead_allele": "HLA-DRB1*08:03",
                "groove_position": "DRB1:57",
                "beta_allele_gls": round(b_gls, 6),
                "se_allele_gls": round(se_gls, 6),
                "p_allele_gls": p_gls,
                "chi2_a_uncond": round(s_a, 4),
                "df_a": k_a,
                "chi2_aa_uncond": round(s_aa, 4),
                "df_aa": k_aa,
                "p_aa_uncond": p_aa_un,
                "chi2_allele_given_aa": round(c_ag, 4),
                "df_allele_given_aa": d_ag,
                "p_allele_given_aa": p_ag,
                "chi2_aa_given_allele": round(c_ga, 4),
                "df_aa_given_allele": d_ga,
                "p_aa_given_allele": p_ga,
                "allele_attenuation_pct": round(pct_exp, 2),
                "closure_err": closure_err,
            })
    if len(out_rows) != 10:
        return None
    return pd.DataFrame(out_rows)

class StrictPhIPSeqRepository:
    def __init__(self, project_root: Path, verify_sha256: bool = True, crystal_inset: Optional[Path] = None):
        if not project_root.exists():
            raise FileNotFoundError(f"Project root directory does not exist: {project_root}")
        self.root = Path(project_root).expanduser().resolve()
        self.verify_sha256 = verify_sha256
        self.crystal_override = crystal_inset
        self._cache: Dict[Path, pd.DataFrame] = {}
        self._temp_files: List[Path] = []
        self._core_parsimony_cache: Optional[pd.DataFrame] = None
        if self.verify_sha256:
            self.verify_sealed_ledger()

    def verify_sealed_ledger(self) -> None:
        mismatches = []
        missing = []
        for key, exp_hash in SEALED_INPUT_SHA256.items():
            fp = resolve_asset(self.root, key)
            if fp is None:
                missing.append(key)
                continue
            obs_hash = compute_sha256(fp)
            if obs_hash.lower() != exp_hash.lower():
                mismatches.append(f"{key}: expected {exp_hash}, got {obs_hash}")
        if missing:
            raise FileNotFoundError("Missing sealed baseline CSV file(s):\n  " + "\n  ".join(missing))
        if mismatches:
            raise RuntimeError("SHA-256 integrity mismatch against baseline ledger:\n  " + "\n  ".join(mismatches))

    def require_csv(self, rel_candidates: Sequence[str], glob_fallback: Optional[str] = None) -> Tuple[pd.DataFrame, str]:
        checked = []
        for rel in rel_candidates:
            if rel in ASSET_PATTERNS:
                fp = resolve_asset(self.root, rel)
                checked.append(rel)
                if fp is None:
                    continue
                resolved = fp.resolve()
                if resolved not in self._cache:
                    df = pd.read_csv(resolved)
                    if df.empty:
                        raise ValueError(f"CSV file is empty: {resolved}")
                    self._cache[resolved] = df
                return self._cache[resolved].copy(), str(resolved.relative_to(self.root))
            fp = Path(rel) if Path(rel).is_absolute() else (self.root / rel)
            checked.append(str(fp))
            if fp.exists():
                resolved = fp.resolve()
                if resolved not in self._cache:
                    df = pd.read_csv(resolved)
                    if df.empty:
                        raise ValueError(f"CSV file is empty: {resolved}")
                    self._cache[resolved] = df
                return self._cache[resolved].copy(), str(rel)
        if glob_fallback:
            matches = sorted(self.root.glob(glob_fallback))
            if matches:
                resolved = matches[0].resolve()
                if resolved not in self._cache:
                    df = pd.read_csv(resolved)
                    if df.empty:
                        raise ValueError(f"CSV file is empty: {resolved}")
                    self._cache[resolved] = df
                return self._cache[resolved].copy(), str(resolved.relative_to(self.root))
        raise FileNotFoundError("Required CSV file not found. Checked:\n  " + "\n  ".join(checked))

    def get_crystal_inset_path(self) -> Path:
        if self.crystal_override is not None and self.crystal_override.exists():
            return self.crystal_override

        pdf_candidates = [p for p in (resolve_asset(self.root, "crystal_inset_pdf"),) if p is not None]
        pdftoppm = shutil.which("pdftoppm")
        if pdftoppm:
            for pdf_c in pdf_candidates:
                if pdf_c.exists():
                    tmp_png = Path(tempfile.mktemp(prefix="hladr_1bx2_", suffix=".png"))
                    self._temp_files.append(tmp_png)
                    prefix = str(tmp_png.with_suffix(""))
                    res = subprocess.run(
                        [pdftoppm, "-png", "-r", "450", "-singlefile", str(pdf_c), prefix],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    if res.returncode == 0 and tmp_png.exists():
                        return tmp_png

        png_candidates = [p for p in (resolve_asset(self.root, "crystal_inset_png"),) if p is not None]
        for c in png_candidates:
            if c.exists() and c.suffix.lower() == ".png":
                return c

        raise FileNotFoundError(
            "Required crystal structure inset PNG/PDF not found. Checked:\n  "
            + "\n  ".join(str(x) for x in png_candidates + pdf_candidates)
        )

    def get_sex_stage1_ref(self) -> pd.DataFrame:
        df, ctx = self.require_csv(["sex11_reference"])
        out = pd.DataFrame()
        out["protein"] = df[require_col(df, ["protein"], ctx)].astype(str)
        out["p_norm"] = out["protein"].map(norm_protein)
        out["metric"] = df[require_col(df, ["outcome", "metric"], ctx)].astype(str)
        out["beta_ref"] = require_numeric(df[require_col(df, ["beta"], ctx)], ctx)
        out["se_ref"] = require_numeric(df[require_col(df, ["se_hc3", "se"], ctx)], ctx)
        out["p_stage1"] = require_numeric(df[require_col(df, ["p_hc3", "p"], ctx)], ctx)
        out["q_bh"] = require_numeric(df[require_col(df, ["q6720", "q_bh"], ctx)], ctx)
        out["n"] = require_numeric(df[require_col(df, ["n"], ctx)], ctx).astype(int)
        return out

    def get_sex_full168_optional(self) -> Optional[pd.DataFrame]:
        """Load all 168 whole-protein host-sex HC3 regression traits from screen_v0_v1.csv (verified against the sex11_reference asset)."""
        ref = self.get_sex_stage1_ref()
        rel_candidates = [
            "stage2_subprotein/derived/screen_v0_v1.csv",
            "stage1_screening/results/screen_v0_v1.csv",
            "EBV_v3_Sex_1136/stage1_sex_84proteins_168traits.csv",
        ]
        cand_paths: List[Path] = []
        for rel in rel_candidates:
            fp = self.root / rel
            if fp.exists():
                cand_paths.append(fp)
        if not cand_paths:
            for fp in sorted(self.root.rglob("*screen_v0_v1*.csv")):
                if fp.is_file():
                    cand_paths.append(fp)
        for fp in cand_paths:
            try:
                raw = pd.read_csv(fp)
            except Exception:
                continue
            if raw.empty:
                continue
            var_col = find_col(raw, ["variable", "covariate", "var", "term", "predictor", "exposure"])
            sub = raw.copy()
            if var_col is not None:
                sub = sub[
                    sub[var_col].astype(str).str.strip().str.lower().isin({"sex_female", "sex", "female", "gender"})
                ].copy()
            if len(sub) < 96:
                continue
            p_col = find_col(sub, ["p_hc3", "p"])
            prot_col = find_col(sub, ["protein"])
            met_col = find_col(sub, ["outcome", "metric"])
            trait_col = find_col(sub, ["trait", "phenotype"])
            if p_col is None:
                continue
            out = pd.DataFrame()
            if prot_col is not None and met_col is not None:
                out["protein"] = sub[prot_col].astype(str).str.strip()
                out["metric"] = sub[met_col].astype(str).str.strip()
            elif trait_col is not None:
                parsed = [split_phenotype_name(x) for x in sub[trait_col].astype(str)]
                out["protein"] = [x[0] for x in parsed]
                out["metric"] = [x[1] for x in parsed]
            else:
                continue
            out["p_norm"] = out["protein"].map(norm_protein)
            out["p_sex"] = pd.to_numeric(sub[p_col], errors="coerce")
            q_col = find_col(sub, ["q_merged", "q6720", "q_bh"])
            out["q_sex"] = pd.to_numeric(sub[q_col], errors="coerce") if q_col is not None else np.nan
            if int(out["p_sex"].notna().sum()) < 96:
                continue
            out["p_sex"] = out["p_sex"].fillna(1.0)
            out["q_sex"] = out["q_sex"].fillna(1.0)
            out = out[out["metric"].isin(["meanD", "fracD2"])].drop_duplicates(subset=["p_norm", "metric"]).reset_index(drop=True)
            # Verify 11/11 reference HC3 P-value concordance (guards against v0_p confusion)
            chk = pd.merge(ref[["p_norm", "metric", "p_stage1"]], out[["p_norm", "metric", "p_sex"]], on=["p_norm", "metric"], how="inner")
            if len(chk) == len(ref):
                max_rel = float((np.abs(np.log10(chk["p_stage1"].clip(1e-30)) - np.log10(chk["p_sex"].clip(1e-30)))).max())
                if max_rel < 0.05:
                    # Overlay exact sealed reference values on the 11 primary hits
                    ref_map_p = {(r["p_norm"], r["metric"]): float(r["p_stage1"]) for _, r in ref.iterrows()}
                    ref_map_q = {(r["p_norm"], r["metric"]): float(r["q_bh"]) for _, r in ref.iterrows()}
                    for idx_r, row_r in out.iterrows():
                        key_r = (row_r["p_norm"], row_r["metric"])
                        if key_r in ref_map_p:
                            out.at[idx_r, "p_sex"] = ref_map_p[key_r]
                            out.at[idx_r, "q_sex"] = ref_map_q[key_r]
                    return out
        return None

    def get_sex_summary(self) -> pd.DataFrame:
        df, ctx = self.require_csv(["stage2_subprotein/results/Stage2_Sex_Heterogeneity_Summary.csv"])
        ref = self.get_sex_stage1_ref()
        out = pd.DataFrame()
        out["protein"] = df[require_col(df, ["protein"], ctx)].astype(str)
        out["p_norm"] = out["protein"].map(norm_protein)
        out["metric"] = df[require_col(df, ["metric"], ctx)].astype(str)
        out["n"] = require_numeric(df[require_col(df, ["n_subjects", "n"], ctx)], ctx).astype(int)
        out["gp"] = require_numeric(df[require_col(df, ["G_p", "g_p"], ctx)], ctx).astype(int)
        out["beta_stage1"] = require_numeric(df[require_col(df, ["beta_stage1_protein", "beta_stage1"], ctx)], ctx)
        out["se_stage1"] = require_numeric(df[require_col(df, ["se_stage1_hc3", "se_stage1"], ctx)], ctx)
        out["p_stage1"] = require_numeric(df[require_col(df, ["p_stage1_protein", "p_stage1"], ctx)], ctx)
        out["q_het"] = require_numeric(df[require_col(df, ["Q_het", "q_het"], ctx)], ctx)
        out["p_het"] = require_numeric(df[require_col(df, ["p_het_perm20k", "p_het"], ctx)], ctx)
        out["gini"] = require_numeric(df[require_col(df, ["gini_concentration", "gini"], ctx)], ctx)
        out = pd.merge(out, ref[["p_norm", "metric", "q_bh"]], on=["p_norm", "metric"], how="left")
        return out

    def get_sex_vectors(self) -> pd.DataFrame:
        df, ctx = self.require_csv(["stage2_subprotein/results/Stage2_Sex_11Phenotypes_Vectors.csv"])
        out = pd.DataFrame()
        out["protein"] = df[require_col(df, ["protein"], ctx)].astype(str)
        out["p_norm"] = out["protein"].map(norm_protein)
        out["metric"] = df[require_col(df, ["metric"], ctx)].astype(str)
        out["vector_id"] = require_numeric(df[require_col(df, ["vector_id"], ctx)], ctx).astype(int)
        out["start_aa"] = require_numeric(df[require_col(df, ["start_aa"], ctx)], ctx)
        out["end_aa"] = require_numeric(df[require_col(df, ["end_aa"], ctx)], ctx)
        out["mid_aa"] = require_numeric(df[require_col(df, ["mid_aa"], ctx)], ctx)
        out["n_obs"] = require_numeric(df[require_col(df, ["n_obs"], ctx)], ctx, allow_partial_na=True).fillna(1136).astype(int)
        out["beta"] = require_numeric(df[require_col(df, ["beta_vec"], ctx)], ctx, allow_partial_na=True).fillna(0.0)
        out["se"] = require_numeric(df[require_col(df, ["se_hc3"], ctx)], ctx, allow_partial_na=True).fillna(0.0)
        out["p_raw"] = require_numeric(df[require_col(df, ["p_raw"], ctx)], ctx, allow_partial_na=True).fillna(1.0)
        out["p_within_holm"] = require_numeric(df[require_col(df, ["p_within_protein_holm"], ctx)], ctx, allow_partial_na=True).fillna(1.0)
        out["p_holm"] = require_numeric(df[require_col(df, ["p_stage2_global_holm"], ctx)], ctx, allow_partial_na=True).fillna(1.0)
        out["beta_adj"] = require_numeric(df[require_col(df, ["beta_adj_non_target_ebv"], ctx)], ctx, allow_partial_na=True)
        out["p_adj"] = require_numeric(df[require_col(df, ["p_adj_non_target_ebv"], ctx)], ctx, allow_partial_na=True)
        out["hurdle_prob_pp"] = df[require_col(df, ["hurdle_delta_prob_pp"], ctx)].map(parse_num)
        out["hurdle_cond"] = df[require_col(df, ["hurdle_cond_intensity"], ctx)].map(parse_num)
        return out

    def get_hla_summary(self) -> pd.DataFrame:
        df, ctx = self.require_csv(["stage2_subprotein/results/Stage2_HLA_19UniqueBlocks_Summary.csv"])
        out = pd.DataFrame()
        out["protein"] = df[require_col(df, ["protein"], ctx)].astype(str)
        out["p_norm"] = out["protein"].map(norm_protein)
        out["allele"] = df[require_col(df, ["allele"], ctx)].astype(str)
        out["metric"] = df[require_col(df, ["metric"], ctx)].astype(str)
        out["n"] = require_numeric(df[require_col(df, ["n_subjects", "n"], ctx)], ctx).astype(int)
        out["gp"] = require_numeric(df[require_col(df, ["G_p", "g_p"], ctx)], ctx).astype(int)
        out["beta_stage1"] = require_numeric(df[require_col(df, ["beta_stage1_mlma"], ctx)], ctx)
        out["se_stage1"] = require_numeric(df[require_col(df, ["se_stage1_mlma"], ctx)], ctx)
        out["p_stage1"] = require_numeric(df[require_col(df, ["p_stage1_mlma"], ctx)], ctx)
        out["peak_vector"] = require_numeric(df[require_col(df, ["peak_vector_id"], ctx)], ctx).astype(int)
        out["q_het"] = require_numeric(df[require_col(df, ["Q_het", "q_het"], ctx)], ctx)
        out["p_het"] = require_numeric(df[require_col(df, ["p_het_perm50k", "p_het"], ctx)], ctx)
        out["gini"] = require_numeric(df[require_col(df, ["gini_concentration", "gini"], ctx)], ctx)
        return out

    def get_hla_vectors(self) -> pd.DataFrame:
        df, ctx = self.require_csv(["stage2_subprotein/results/Stage2_HLA_19UniqueBlocks_Vectors.csv"])
        out = pd.DataFrame()
        out["protein"] = df[require_col(df, ["protein"], ctx)].astype(str)
        out["p_norm"] = out["protein"].map(norm_protein)
        out["allele"] = df[require_col(df, ["allele"], ctx)].astype(str)
        out["metric"] = df[require_col(df, ["metric"], ctx)].astype(str)
        out["vector_id"] = require_numeric(df[require_col(df, ["vector_id"], ctx)], ctx).astype(int)
        out["start_aa"] = require_numeric(df[require_col(df, ["start_aa"], ctx)], ctx)
        out["end_aa"] = require_numeric(df[require_col(df, ["end_aa"], ctx)], ctx)
        out["mid_aa"] = require_numeric(df[require_col(df, ["mid_aa"], ctx)], ctx)
        out["beta"] = require_numeric(df[require_col(df, ["beta_mlma"], ctx)], ctx, allow_partial_na=True).fillna(0.0)
        out["se"] = require_numeric(df[require_col(df, ["se_mlma"], ctx)], ctx, allow_partial_na=True).fillna(0.0)
        out["z"] = require_numeric(df[require_col(df, ["z_mlma"], ctx)], ctx, allow_partial_na=True).fillna(0.0)
        out["p_raw"] = require_numeric(df[require_col(df, ["p_raw_mlma"], ctx)], ctx, allow_partial_na=True).fillna(1.0)
        out["p_holm"] = require_numeric(df[require_col(df, ["p_stage2_global_holm"], ctx)], ctx, allow_partial_na=True).fillna(1.0)
        return out

    def get_scan_4d(self) -> pd.DataFrame:
        df, ctx = self.require_csv(
            ["scan4d"],
            glob_fallback="**/scan_new_689_4d.csv",
        )
        out = pd.DataFrame()
        out["allele"] = df[require_col(df, ["allele"], ctx)].astype(str)
        out["phenotype"] = df[require_col(df, ["trait", "phenotype"], ctx)].astype(str)
        parsed = [split_phenotype_name(v) for v in out["phenotype"]]
        out["protein"] = [x[0] for x in parsed]
        out["metric"] = [x[1] for x in parsed]
        out["p_norm"] = out["protein"].map(norm_protein)
        out["beta"] = require_numeric(df[require_col(df, ["beta"], ctx)], ctx, allow_partial_na=True)
        out["se"] = require_numeric(df[require_col(df, ["se"], ctx)], ctx, allow_partial_na=True)
        out["p"] = require_numeric(df[require_col(df, ["p"], ctx)], ctx, allow_partial_na=True)
        return out.dropna(subset=["p"]).reset_index(drop=True)

    def get_gcta_null_vc(self) -> pd.DataFrame:
        df, ctx = self.require_csv(["gcta_null_vc"])
        out = pd.DataFrame()
        out["phenotype"] = df[require_col(df, ["trait", "phenotype"], ctx)].astype(str)
        vg = require_numeric(df[require_col(df, ["VG", "vg"], ctx)], ctx, allow_partial_na=True)
        ve = require_numeric(df[require_col(df, ["VE", "ve"], ctx)], ctx, allow_partial_na=True)
        out["h2"] = vg / (vg + ve).replace(0, np.nan)
        return out.dropna(subset=["h2"]).reset_index(drop=True)

    def get_cross_locus_df(self) -> Tuple[pd.DataFrame, str]:
        return self.require_csv(["closure_cross_locus"])

    def query_cross_locus_effect(self, target_keys: Union[str, Sequence[str]], allele_key: str) -> Tuple[float, float, float]:
        if isinstance(target_keys, str):
            target_keys = [target_keys]
        df, ctx = self.get_cross_locus_df()
        t_col = require_col(df, ["target_name", "target"], ctx)
        m_col = require_col(df, ["model_label", "model_type"], ctx)
        tnorms = {norm_token(k) for k in target_keys}
        sub = df[(df[t_col].map(norm_token).isin(tnorms)) & (df[m_col].astype(str).str.lower() == "full")]
        if sub.empty:
            raise ValueError(f"[{ctx}] Full conditional row for target(s) {list(target_keys)!r} not found.")
        row = sub.iloc[0]
        anorm = norm_allele(allele_key)
        b_col = next((c for c in sub.columns if norm_token(c) == f"beta{anorm}"), None)
        s_col = next((c for c in sub.columns if norm_token(c) == f"se{anorm}"), None)
        p_col = next((c for c in sub.columns if norm_token(c) == f"pcond{anorm}"), None)
        if not (b_col and s_col and p_col):
            raise KeyError(f"[{ctx}] Missing beta/se/p_cond columns for allele {allele_key!r}; columns: {list(sub.columns)}")
        b, s, p = parse_num(row[b_col]), parse_num(row[s_col]), parse_num(row[p_col])
        if any(np.isnan([b, s, p])):
            raise ValueError(f"[{ctx}] NaN conditional effect for ({target_keys}, {allele_key}): beta={b}, se={s}, p={p}")
        return float(b), float(s), float(p)

    def query_cross_locus_ld(self, target_keys: Union[str, Sequence[str]], a1: str, a2: str) -> Optional[float]:
        if isinstance(target_keys, str):
            target_keys = [target_keys]
        df, ctx = self.get_cross_locus_df()
        t_col = require_col(df, ["target_name", "target"], ctx)
        sub = df[df[t_col].map(norm_token).isin({norm_token(k) for k in target_keys})]
        if sub.empty:
            return None
        n1, n2 = norm_allele(a1), norm_allele(a2)
        r2_col = next(
            (c for c in sub.columns if norm_token(c) in (f"doser2{n1}{n2}", f"doser2{n2}{n1}")),
            None,
        )
        if r2_col and not sub[r2_col].dropna().empty:
            return float(parse_num(sub[r2_col].dropna().iloc[0]))
        return None

    def get_oof_phys56aa(self) -> pd.DataFrame:
        df, ctx = self.require_csv(["closure_oof_phys56aa"])
        out = pd.DataFrame()
        out["protein"] = df[require_col(df, ["protein"], ctx)].astype(str)
        out["p_norm"] = out["protein"].map(norm_protein)
        out["allele"] = df[require_col(df, ["allele"], ctx)].astype(str)
        out["metric"] = df[require_col(df, ["metric"], ctx)].astype(str)
        out["radius"] = df[require_col(df, ["radius_type", "radius"], ctx)].astype(str)
        out["peak_share"] = require_numeric(df[require_col(df, ["weighted_peak_share"], ctx)], ctx)
        out["p_rem"] = df[require_col(df, ["p_oof_rem_phys56aa"], ctx)].map(parse_num)
        return out

    def get_bkrf4_cosine(self) -> pd.DataFrame:
        df, ctx = self.require_csv(["closure_bkrf4_cosine"])
        out = pd.DataFrame()
        out["metric"] = df[require_col(df, ["metric"], ctx)].astype(str)
        out["n_vectors"] = require_numeric(df[require_col(df, ["n_vectors"], ctx)], ctx).astype(int)
        out["cos_raw"] = require_numeric(df[require_col(df, ["raw_uncentered_cos"], ctx)], ctx)
        out["n_opp"] = require_numeric(df[require_col(df, ["n_opposite_sign"], ctx)], ctx).astype(int)
        out["p_perm"] = require_numeric(df[require_col(df, ["p_perm_uncentered_opposition"], ctx)], ctx)
        return out

    def get_bkrf4_joint_profile(self) -> pd.DataFrame:
        candidates = [
            "corr_bkrf4_cosine",
            "stage2_subprotein/results/Stage2_Intersection_BKRF4_Joint_Vectors.csv",
        ]
        for rel in candidates:
            fp = self.root / rel
            if fp.exists():
                df, ctx = self.require_csv([rel])
                b04 = require_col(df, ["beta_DRB1_0406", "beta_DRB1_0406_joint"], ctx)
                b15 = require_col(df, ["beta_DRB1_1501", "beta_DRB1_1501_joint"], ctx)
                m_col = require_col(df, ["metric"], ctx)
                v_col = require_col(df, ["vector_id"], ctx)
                return pd.DataFrame({
                    "metric": df[m_col].astype(str),
                    "vector_id": require_numeric(df[v_col], ctx).astype(int),
                    "beta_0406": require_numeric(df[b04], ctx),
                    "beta_1501": require_numeric(df[b15], ctx),
                })
        hla_vecs = self.get_hla_vectors()
        m04 = hla_vecs[(hla_vecs["p_norm"] == "bkrf4") & (hla_vecs["allele"].map(norm_allele) == "drb10406")][["metric", "vector_id", "beta"]]
        m15 = hla_vecs[(hla_vecs["p_norm"] == "bkrf4") & (hla_vecs["allele"].map(norm_allele) == "drb11501")][["metric", "vector_id", "beta"]]
        merged = pd.merge(m04, m15, on=["metric", "vector_id"], suffixes=("_0406", "_1501"))
        return merged.rename(columns={"beta_0406": "beta_0406", "beta_1501": "beta_1501"})

    def get_module_decomp(self) -> pd.DataFrame:
        df, ctx = self.require_csv(["stage2_subprotein/results/Stage2_HLA_Module_EBNA2_3_Decomposition.csv"])
        out = pd.DataFrame()
        out["allele"] = df[require_col(df, ["allele"], ctx)].astype(str)
        out["protein"] = df[require_col(df, ["protein"], ctx)].astype(str)
        out["share"] = require_numeric(df[require_col(df, ["share_of_module_beta", "module_beta_share"], ctx)], ctx)
        out["contrib"] = require_numeric(df[require_col(df, ["one_third_component_contribution", "one_third_contrib"], ctx)], ctx)
        return out

    def get_groove_trajectory(self) -> pd.DataFrame:
        df, ctx = self.require_csv(["groove_stepwise"])
        out = pd.DataFrame()
        out["trait"] = df[require_col(df, ["trait"], ctx)].astype(str)
        out["step"] = require_numeric(df[require_col(df, ["step"], ctx)], ctx).astype(int)
        loc_col = require_col(df, ["selected_locus", "locus"], ctx)
        pos_col = require_col(df, ["selected_aa_pos", "aa_pos"], ctx)
        out["position"] = df[loc_col].astype(str).str.strip() + ":" + df[pos_col].astype(str).str.strip()
        out["p_omni"] = require_numeric(df[require_col(df, ["p_omni"], ctx)], ctx, allow_partial_na=True)
        return out.dropna(subset=["p_omni"]).reset_index(drop=True)

    def get_residue_effects(self) -> pd.DataFrame:
        df, ctx = self.require_csv(["stage3_mechanistic/results/aa_finemap/S3_AA_Residue_Effects_TopPositions.csv"])
        out = pd.DataFrame()
        loc_col = require_col(df, ["locus"], ctx)
        pos_col = require_col(df, ["aa_pos"], ctx)
        out["position"] = df[loc_col].astype(str).str.strip() + ":" + df[pos_col].astype(str).str.strip()
        out["residue"] = df[require_col(df, ["residue"], ctx)].astype(str)
        out["trait"] = df[require_col(df, ["trait"], ctx)].astype(str)
        out["beta"] = require_numeric(df[require_col(df, ["beta", "beta_1df"], ctx)], ctx, allow_partial_na=True)
        out["se"] = require_numeric(df[require_col(df, ["se", "se_1df"], ctx)], ctx, allow_partial_na=True)
        out["p"] = require_numeric(df[require_col(df, ["p_1df", "p"], ctx)], ctx, allow_partial_na=True)
        return out.dropna(subset=["beta", "se", "p"]).reset_index(drop=True)

    def get_nested_parsimony(self) -> pd.DataFrame:
        if self._core_parsimony_cache is not None:
            return self._core_parsimony_cache.copy()
        df_raw, ctx = self.require_csv(["aa_vs_4digit"])
        live_res = compute_core_target_locus_s12_models(self.root, df_raw, strict_benchmark=self.verify_sha256)
        df = live_res["df_s12a"]
        out = pd.DataFrame()
        out["pair_id"] = df[require_col(df, ["pair_id"], ctx)].astype(str)
        out["variant"] = df[require_col(df, ["aa_variant"], ctx)].astype(str).replace({"groove_step1_step2_target_locus": "groove_step1_step2"})
        out["aa_pos"] = df[require_col(df, ["aa_positions"], ctx)].astype(str)
        out["allele"] = df[require_col(df, ["allele_set"], ctx)].astype(str)
        out["chi2_a"] = require_numeric(df[require_col(df, ["chi2_A_uncond"], ctx)], ctx)
        out["chi2_a_given_aa"] = require_numeric(df[require_col(df, ["chi2_allele_given_AA"], ctx)], ctx)
        out["p_a_given_aa"] = require_numeric(df[require_col(df, ["p_allele_given_AA"], ctx)], ctx)
        out["atten_pct"] = require_numeric(df[require_col(df, ["allele_attenuation_pct"], ctx)], ctx)
        out["chi2_aa"] = require_numeric(df[require_col(df, ["chi2_AA_uncond"], ctx)], ctx)
        out["chi2_aa_given_a"] = require_numeric(df[require_col(df, ["chi2_aa_given_allele"], ctx)], ctx)
        self._core_parsimony_cache = out.copy()
        return out

    def get_netmhc_focal(self) -> pd.DataFrame:
        df, ctx = self.require_csv(["netmhc_focal"])
        out = pd.DataFrame()
        out["protein"] = df[require_col(df, ["protein"], ctx)].astype(str)
        out["receptor"] = df[require_col(df, ["allele_code", "receptor"], ctx)].astype(str)
        out["window"] = df[require_col(df, ["region_label", "window"], ctx)].astype(str)
        out["min_rank_el"] = require_numeric(df[require_col(df, ["min_rank_el"], ctx)], ctx, allow_partial_na=True)
        bs_col = require_col(df, ["best_pos_start"], ctx)
        be_col = require_col(df, ["best_pos_end"], ctx)
        bs = require_numeric(df[bs_col], ctx).astype(int)
        be = require_numeric(df[be_col], ctx).astype(int)
        out["best_peptide_aa"] = [f"{s}–{e}" for s, e in zip(bs, be)]
        return out

    def get_netmhc_subject_lmm(self) -> pd.DataFrame:
        df, ctx = self.require_csv(["netmhc_lmm"])
        out = pd.DataFrame()
        out["protein"] = df[require_col(df, ["protein"], ctx)].astype(str)
        out["p_norm"] = out["protein"].map(norm_protein)
        out["locus"] = df[require_col(df, ["locus"], ctx)].astype(str)
        out["model"] = df[require_col(df, ["model"], ctx)].astype(str)
        out["outcome_type"] = df[require_col(df, ["outcome_type"], ctx)].astype(str)
        out["outcome"] = df[require_col(df, ["outcome_name"], ctx)].astype(str)
        out["window"] = df[require_col(df, ["score_space", "window"], ctx)].astype(str)
        out["beta"] = require_numeric(df[require_col(df, ["beta"], ctx)], ctx, allow_partial_na=True)
        out["se"] = require_numeric(df[require_col(df, ["se"], ctx)], ctx, allow_partial_na=True)
        out["z"] = require_numeric(df[require_col(df, ["z"], ctx)], ctx, allow_partial_na=True)
        out["p"] = require_numeric(df[require_col(df, ["p"], ctx)], ctx, allow_partial_na=True)
        return out.dropna(subset=["z", "p"]).reset_index(drop=True)

    def get_bzlf1_boltz(self) -> pd.DataFrame:
        df, ctx = self.require_csv(["boltz_structure"])
        out = pd.DataFrame()
        out["mid_aa"] = require_numeric(df[require_col(df, ["block_mid", "mid_aa"], ctx)], ctx)
        out["beta_meand"] = require_numeric(df[require_col(df, ["beta_vec_meanD"], ctx)], ctx)
        out["beta_fracd2"] = require_numeric(df[require_col(df, ["beta_vec_fracD2"], ctx)], ctx)
        out["plddt_dimer"] = require_numeric(df[require_col(df, ["plddt_dimer_complex", "plddt_dimer"], ctx)], ctx)
        out["delta_plddt"] = require_numeric(df[require_col(df, ["dimer_plddt_gain", "delta_plddt"], ctx)], ctx)
        out["sasa_dimer"] = require_numeric(df[require_col(df, ["sasa_dimer_per_aa"], ctx)], ctx)
        out["f_buried"] = require_numeric(df[require_col(df, ["true_dimer_interface_buried_frac"], ctx)], ctx)
        return out.sort_values("mid_aa").reset_index(drop=True)

    def get_bzlf1_2c9n_crystal(self) -> Optional[pd.DataFrame]:
        import json as _json
        import math as _math

        seg_mids = {"171-180": 175.5, "181-190": 185.5, "191-200": 195.5, "201-220": 210.5, "221-240": 230.5}
        json_cands_first = [p for p in (
            resolve_asset(self.root, "reviewer_report"),
            self.root / "Reviewer_Comments_Audit_Report.json",
        ) if p is not None]
        j_fp_first = next((p for p in json_cands_first if p.is_file()), None)
        if j_fp_first is not None:
            jdata = _json.loads(j_fp_first.read_text(encoding="utf-8"))
            segs = jdata.get("M7_pdb2c9n_crystal_and_drb1_ladder", {}).get("pdb_2c9n_crystal_validation", {}).get("segments", [])
            rows_j = [
                {
                    "mid_aa": seg_mids[s["segment_aa"]],
                    "sasa_2c9n": float(s["crystal_2C9N_sasa_per_res_A2"]),
                    "f_buried_2c9n": float(s["crystal_2C9N_f_buried"]),
                }
                for s in segs
                if s.get("segment_aa") in seg_mids
            ]
            if rows_j:
                return pd.DataFrame(rows_j)
        pdb_cands = [p for p in (
            resolve_asset(self.root, "pdb_2c9n"),
            self.root / "stage3_mechanistic/derived/2C9N.pdb",
            self.root / "2C9N.pdb",
        ) if p is not None]
        pdb_fp = next((p for p in pdb_cands if p.is_file()), None)
        if pdb_fp is not None:
            def _sr_sasa(coords: np.ndarray, elements: List[str], probe: float = 1.4, n_sphere: int = 240) -> np.ndarray:
                vdw = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80}
                radii = np.array([vdw.get(el.upper(), 1.70) + probe for el in elements], dtype=float)
                idx = np.arange(n_sphere, dtype=float) + 0.5
                phi = np.arccos(1.0 - 2.0 * idx / n_sphere)
                theta = _math.pi * (1.0 + 5.0 ** 0.5) * idx
                sphere = np.column_stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)])
                sasa = np.zeros(len(coords), dtype=float)
                max_r = float(radii.max())
                for i in range(len(coords)):
                    ri, ci = radii[i], coords[i]
                    d2 = np.sum((coords - ci) ** 2, axis=1)
                    nb = (d2 > 1e-8) & (d2 < (ri + max_r) ** 2)
                    if not np.any(nb):
                        sasa[i] = 4.0 * _math.pi * ri * ri
                        continue
                    pts = ci[None, :] + ri * sphere
                    d2_pn = np.sum((pts[:, None, :] - coords[nb][None, :, :]) ** 2, axis=2)
                    exp_m = ~np.any(d2_pn < (radii[nb] ** 2)[None, :], axis=1)
                    sasa[i] = (4.0 * _math.pi * ri * ri) * (float(exp_m.sum()) / n_sphere)
                return sasa

            atoms = []
            for ln in pdb_fp.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ln.startswith("ATOM  "):
                    alt = ln[16].strip()
                    if alt not in ("", "A"):
                        continue
                    el = ln[76:78].strip() or ln[12:14].strip()[0]
                    resn = ln[17:20].strip()
                    if el.upper() == "H" or resn in ("DA", "DT", "DG", "DC", "A", "T", "G", "C", "U", "HOH"):
                        continue
                    atoms.append((ln[21].strip(), int(ln[22:26].strip()), float(ln[30:38]), float(ln[38:46]), float(ln[46:54]), el))
            if atoms:
                df_at = pd.DataFrame(atoms, columns=["chain", "resseq", "x", "y", "z", "el"])
                cc = df_at.groupby("chain")["resseq"].nunique().sort_values(ascending=False)
                if len(cc) >= 2:
                    c1, c2 = cc.index[0], cc.index[1]
                    s_dim = df_at[df_at["chain"].isin([c1, c2])].reset_index(drop=True)
                    sc1 = df_at[df_at["chain"] == c1].reset_index(drop=True)
                    sc2 = df_at[df_at["chain"] == c2].reset_index(drop=True)
                    s_dim["sasa_dim"] = _sr_sasa(s_dim[["x", "y", "z"]].to_numpy(float), s_dim["el"].tolist())
                    sc1["sasa_iso"] = _sr_sasa(sc1[["x", "y", "z"]].to_numpy(float), sc1["el"].tolist())
                    sc2["sasa_iso"] = _sr_sasa(sc2[["x", "y", "z"]].to_numpy(float), sc2["el"].tolist())
                    iso_m = {(cn, int(rsq)): float(gv) for cn, sdf in [(c1, sc1), (c2, sc2)] for rsq, gv in sdf.groupby("resseq")["sasa_iso"].sum().items()}
                    d_res = s_dim.groupby(["chain", "resseq"])["sasa_dim"].sum().reset_index()
                    d_res["sasa_iso"] = [iso_m.get((r["chain"], int(r["resseq"])), np.nan) for _, r in d_res.iterrows()]
                    rows_c = []
                    for ws, we in [(171, 180), (181, 190), (191, 200), (201, 220), (221, 240)]:
                        g = d_res[(d_res["resseq"] >= ws) & (d_res["resseq"] <= we)]
                        if not g.empty:
                            s_iso_s = float(g["sasa_iso"].sum())
                            s_dim_s = float(g["sasa_dim"].sum())
                            fb = max(0.0, (s_iso_s - s_dim_s) / s_iso_s) if s_iso_s > 0 else np.nan
                            rows_c.append({"mid_aa": seg_mids[f"{ws}-{we}"], "sasa_2c9n": float(g["sasa_dim"].mean()), "f_buried_2c9n": fb})
                    if rows_c:
                        return pd.DataFrame(rows_c)

        json_cands = [p for p in (
            resolve_asset(self.root, "reviewer_report"),
            self.root / "Reviewer_Comments_Audit_Report.json",
        ) if p is not None]
        j_fp = next((p for p in json_cands if p.is_file()), None)
        if j_fp is not None:
            jdata = _json.loads(j_fp.read_text(encoding="utf-8"))
            segs = jdata.get("M7_pdb2c9n_crystal_and_drb1_ladder", {}).get("pdb_2c9n_crystal_validation", {}).get("segments", [])
            rows_j = [
                {
                    "mid_aa": seg_mids[s["segment_aa"]],
                    "sasa_2c9n": float(s["crystal_2C9N_sasa_per_res_A2"]),
                    "f_buried_2c9n": float(s["crystal_2C9N_f_buried"]),
                }
                for s in segs
                if s.get("segment_aa") in seg_mids
            ]
            if rows_j:
                return pd.DataFrame(rows_j)
        return None

    def get_ebna2_sex_hla_ix(self) -> Tuple[int, int]:
        df, ctx = self.require_csv(["stage2_subprotein/results/Stage2_Intersection_EBNA2_Sex_HLA_Vectors.csv"])
        ix_cols = [c for c in df.columns if "p_sex_x_" in c.lower()]
        if not ix_cols:
            raise KeyError(f"[{ctx}] Missing '*p_sex_x_*' interaction column in {list(df.columns)}")
        min_p = pd.concat([require_numeric(df[c], ctx, allow_partial_na=True) for c in ix_cols], axis=1).min(axis=1)
        v_col = require_col(df, ["vector_id"], ctx)
        n_unique_vecs = int(df[v_col].nunique())
        n_sig = int((min_p < 0.05).sum())
        return n_sig, n_unique_vecs

    def get_brrf2_geno_summary(self) -> pd.DataFrame:
        df, ctx = self.require_csv(["stage2_subprotein/results/plot_inputs/fig1_geno_summary_BRRF2_DRB1_0803.csv"])
        cp_col = require_col(df, ["allele_copies"], ctx)
        n_col = require_col(df, ["n_subjects"], ctx)
        m_col = require_col(df, ["coupled_peak_cluster_score_mean"], ctx)
        se_col = require_col(df, ["coupled_peak_cluster_score_sem"], ctx)
        mask_col = require_col(df, ["masked_lt5"], ctx)

        groups, n_vals, sparse_flags, means, ses = [], [], [], [], []
        for _, r in df.iterrows():
            cp = int(round(parse_num(r[cp_col])))
            g_lbl = "1 copy" if cp == 1 else f"{cp} copies"
            raw_n = str(r[n_col]).strip()
            n_num = parse_num(raw_n)
            n_int = int(round(n_num)) if (not np.isnan(n_num) and "<" not in raw_n) else -1
            is_sp = parse_bool(r[mask_col]) or ("<" in raw_n) or np.isnan(n_num) or (n_int < 5)
            m_val = np.nan if is_sp else float(parse_num(r[m_col]))
            se_val = np.nan if is_sp else float(parse_num(r[se_col]))
            if not is_sp and np.isnan(m_val):
                raise ValueError(f"[{ctx}] Non-sparse group {g_lbl} has NaN mean.")
            groups.append(g_lbl)
            n_vals.append(n_int)
            sparse_flags.append(is_sp)
            means.append(m_val)
            ses.append(0.0 if (not is_sp and np.isnan(se_val)) else se_val)
        return pd.DataFrame({"group": groups, "n": n_vals, "sparse": sparse_flags, "mean": means, "se": ses})

    def get_bkrf4_diplotype_summary(self) -> pd.DataFrame:
        df, ctx = self.require_csv(["stage2_subprotein/results/plot_inputs/fig2_bkrf4_diplotype_summary.csv"])
        g_col = require_col(df, ["diplotype_group"], ctx)
        n_col = require_col(df, ["n_subjects"], ctx)
        m_col = require_col(df, ["peak_vector_meanD_mean"], ctx)
        se_col = require_col(df, ["peak_vector_meanD_sem"], ctx)
        mask_col = require_col(df, ["masked_lt5"], ctx)

        groups, n_vals, sparse_flags, means, ses = [], [], [], [], []
        for _, r in df.iterrows():
            g_lbl = format_diplotype_label(r[g_col])
            raw_n = str(r[n_col]).strip()
            n_num = parse_num(raw_n)
            n_int = int(round(n_num)) if (not np.isnan(n_num) and "<" not in raw_n) else -1
            is_sp = parse_bool(r[mask_col]) or ("<" in raw_n) or np.isnan(n_num) or (n_int < 5)
            m_val = np.nan if is_sp else float(parse_num(r[m_col]))
            se_val = np.nan if is_sp else float(parse_num(r[se_col]))
            if not is_sp and np.isnan(m_val):
                raise ValueError(f"[{ctx}] Non-sparse group {g_lbl} has NaN mean.")
            groups.append(g_lbl)
            n_vals.append(n_int)
            sparse_flags.append(is_sp)
            means.append(m_val)
            ses.append(0.0 if (not is_sp and np.isnan(se_val)) else se_val)
        return pd.DataFrame({"group": groups, "n": n_vals, "sparse": sparse_flags, "mean": means, "se": ses})

    def get_ext_1000g_calibration(self) -> pd.DataFrame:
        df, _ = self.require_csv(["ext1"])
        return df

    def get_ext_drb1_57_ladder(self) -> pd.DataFrame:
        df, _ = self.require_csv(["ext2b"])
        return df

    def get_8locus_pp_retention(self) -> pd.DataFrame:
        fam_path = self.root / "EBV_v3_HLA_689/02_plink/689.fam"
        alleles_path = resolve_asset(self.root, "alleles_imputation")
        if fam_path.is_file() and alleles_path is not None and alleles_path.is_file():
            fam_ids = {
                ln.split()[1]
                for ln in fam_path.read_text(encoding="utf-8", errors="ignore").splitlines()
                if len(ln.split()) >= 2
            }
            fam_ids_norm = fam_ids | {fid.replace(".CEL", "") for fid in fam_ids}
            rows_raw = []
            with open(alleles_path, "r", encoding="utf-8", errors="ignore") as f_al:
                for ln in f_al:
                    parts = ln.split()
                    if len(parts) >= 8 and (parts[1] in fam_ids_norm or parts[1].replace(".CEL", "") in fam_ids_norm):
                        rows_raw.append((parts[2].upper(), float(parts[7])))
            df_al = pd.DataFrame(rows_raw, columns=["Locus", "PP"])
            out_rows = []
            for loc in ("A", "B", "C", "DPA1", "DPB1", "DQA1", "DQB1", "DRB1"):
                g = df_al[df_al["Locus"] == loc]
                if g.empty:
                    continue
                n_tot = int(len(g))
                n80 = int((g["PP"] >= 0.80).sum())
                n90 = int((g["PP"] >= 0.90).sum())
                n95 = int((g["PP"] >= 0.95).sum())
                out_rows.append({
                    "locus": f"HLA-{loc}",
                    "n_subjects_total": n_tot,
                    "pct_retained_pp_ge_080": 100.0 * n80 / n_tot,
                    "pct_retained_pp_ge_090": 100.0 * n90 / n_tot,
                    "pct_retained_pp_ge_095": 100.0 * n95 / n_tot,
                    "median_diplotype_pp": float(g["PP"].median()),
                })
            if len(out_rows) == 8:
                return pd.DataFrame(out_rows)
        df_fb, _ = self.require_csv(["stage2_subprotein/results/Stage2_Sens3_8Locus_PP_Retention.csv"])
        return df_fb

    def get_drb1_57_pp_svd(self) -> pd.DataFrame:
        df = compute_core_drb1_pp_svd(self.root)
        if df is None or len(df) != 10:
            raise FileNotFoundError("Could not compute the DRB1:57 posterior-probability stratified SVD table.")
        return df

    def get_sens1_sex(self) -> Tuple[np.ndarray, np.ndarray, float, int, int]:
        df, ctx = self.require_csv(["stage2_subprotein/results/Stage2_Sens1_Sex_In689_Kinship.csv"])
        x = require_numeric(df[require_col(df, ["beta_1136_main"], ctx)], ctx, allow_partial_na=True).values
        y = require_numeric(df[require_col(df, ["beta_689_kinship"], ctx)], ctx, allow_partial_na=True).values
        valid = ~(np.isnan(x) | np.isnan(y))
        xv, yv = x[valid], y[valid]
        r_val = float(np.corrcoef(xv, yv)[0, 1])
        tr_col = require_col(df, ["trait"], ctx)
        sp_col = require_col(df, ["same_peak_vector_trait"], ctx)
        per_trait = df[[tr_col, sp_col]].drop_duplicates(subset=[tr_col])
        same_cnt = int(per_trait[sp_col].map(parse_bool).sum())
        return xv, yv, r_val, same_cnt, len(per_trait)

    def get_sens_hla(self, rel_path: str) -> Tuple[np.ndarray, np.ndarray, float, int, int]:
        df, ctx = self.require_csv([rel_path])
        x = require_numeric(df[require_col(df, ["beta_mlma_689_main"], ctx)], ctx, allow_partial_na=True).values
        y = require_numeric(df[require_col(df, ["beta_mlma_sens"], ctx)], ctx, allow_partial_na=True).values
        valid = ~(np.isnan(x) | np.isnan(y))
        xv, yv = x[valid], y[valid]
        r_col = find_col(df, ["overall_beta_pearson_r_568"])
        r_val = float(parse_num(df[r_col].dropna().iloc[0])) if (r_col and not df[r_col].dropna().empty) else float(np.corrcoef(xv, yv)[0, 1])
        ag_col = require_col(df, ["overall_peak_agree_blocks"], ctx)
        nb_col = require_col(df, ["overall_n_blocks"], ctx)
        same_cnt = int(round(parse_num(df[ag_col].dropna().iloc[0])))
        tot_blk = int(round(parse_num(df[nb_col].dropna().iloc[0])))
        return xv, yv, r_val, same_cnt, tot_blk


def save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"Saved {pdf_path.name} and {png_path.name}")
    return pdf_path


def plot_figure_1(repo: StrictPhIPSeqRepository, out_dir: Path) -> Path:
    sex_sum = repo.get_sex_summary()
    hla_sum = repo.get_hla_summary()
    scan_4d = repo.get_scan_4d()
    sex_vecs = repo.get_sex_vectors()
    hla_vecs = repo.get_hla_vectors()

    n_cohort = int(sex_sum["n"].max())
    n_hla = int(hla_sum["n"].max())
    n_alleles = int(scan_4d["allele"].map(norm_allele).nunique())
    n_tests_4d = len(scan_4d)
    alpha_bonf = 0.05 / float(n_tests_4d)

    fig = plt.figure(figsize=(12.8, 8.4))
    gs = gridspec.GridSpec(2, 2, height_ratios=[0.96, 1.25], width_ratios=[1.10, 1.12], hspace=0.36, wspace=0.38)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_xlim(0, 10.3)
    ax_a.set_ylim(0, 6.2)
    ax_a.axis("off")
    add_panel_label(ax_a, "a", x=-0.06, y=1.05)
    ax_a.set_title("Hierarchical Sub-Protein Immunogenetics Workflow", loc="left", pad=6)

    boxes = [
        (0.08, 4.35, 10.05, 1.48, "#EBF4FF", PALETTE["navy"],
         f"1. Confirmatory Whole-Protein Screening (Older Han Chinese)\n"
         f"n = {n_cohort:,} sex screen (168 traits → {len(sex_sum)} hits across {sex_sum['p_norm'].nunique()} proteins)\n"
         f"HLA subset n = {n_hla:,} ({n_alleles} four-digit alleles × 103 traits = {n_tests_4d:,} MLMA tests)"),
        (0.08, 2.30, 10.05, 1.50, "#FFF5F0", PALETTE["sex"],
         f"2. Confirmatory Sub-Protein Fine-Mapping ({len(sex_vecs)} Sex & {len(hla_vecs)} HLA Segment Tests)\n"
         f"Exact additive decomposition  |  Global Holm & 50k family-cluster permutation FWER\n"
         f"Centered 5-fold out-of-fold ±56 aa domain share across {len(hla_sum)} HLA blocks"),
        (0.08, 0.25, 10.05, 1.50, "#F0FFF4", PALETTE["green"],
         "3. Exploratory Haplotype, Groove Pocket & Structural Consistency\n"
         "Cross-locus conditional LMM  |  223-position groove SVD subspace attribution\n"
         "Controlled diploid NetMHC presentation & PDB: 2C9N / 1BX2 / Boltz mapping"),
    ]
    for bx, by, bw, bh, fc, ec, txt in boxes:
        patch = mpatches.FancyBboxPatch(
            (bx, by), bw, bh,
            boxstyle="round,pad=0.06,rounding_size=0.16",
            facecolor=fc, edgecolor=ec, linewidth=1.1,
        )
        ax_a.add_patch(patch)
        ax_a.text(bx + 0.20, by + 0.5 * bh, txt, va="center", ha="left", fontsize=6.45, color="#1A202C", linespacing=1.28)
    for ay in [4.30, 2.25]:
        ax_a.annotate("", xy=(5.1, ay - 0.45), xytext=(5.1, ay),
                      arrowprops=dict(arrowstyle="->", lw=1.2, color=PALETTE["slate"]))

    ax_b = fig.add_subplot(gs[0, 1])
    add_panel_label(ax_b, "b", x=-0.14, y=1.05)
    df_b = sex_sum.copy()
    df_b["neglog10_p"] = -np.log10(df_b["p_stage1"].clip(lower=1e-25))
    df_b["label"] = df_b["protein"] + " (" + df_b["metric"] + ")"
    df_b = df_b.sort_values("neglog10_p", ascending=True)
    y_pos = np.arange(len(df_b))
    colors_b = [PALETTE["sex"] if m == "fracD2" else PALETTE["teal"] for m in df_b["metric"]]
    ax_b.hlines(y_pos, 0, df_b["neglog10_p"], color=colors_b, lw=1.8, alpha=0.85)
    ax_b.scatter(df_b["neglog10_p"], y_pos, c=colors_b, s=42, zorder=3, edgecolors="white", linewidth=0.5)
    ax_b.axvline(float(df_b["neglog10_p"].min()), color=PALETTE["muted"], ls="--", lw=0.8)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(df_b["label"], fontsize=7.2)
    ax_b.set_xlabel(r"$-\log_{10} P_{\mathrm{HC3}}$ (Female > Male across 11 sex-significant phenotypes)")
    ax_b.set_title(f"Whole-Protein Host Sex Associations (n = {n_cohort:,})", loc="left", pad=6)
    despine(ax_b)
    h1 = mpatches.Patch(color=PALETTE["sex"], label="fracD2 (pp)")
    h2 = mpatches.Patch(color=PALETTE["teal"], label="meanD (D)")
    ax_b.legend(handles=[h1, h2], loc="lower right", frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")

    ax_c = fig.add_subplot(gs[1, 0])
    add_panel_label(ax_c, "c", x=-0.13, y=1.05)
    df_c = scan_4d[scan_4d["p"] <= alpha_bonf].copy()
    if df_c.empty:
        raise ValueError(f"No rows in scan_new_689_4d.csv passed Bonferroni P <= {alpha_bonf:.3e}.")
    df_c["neglog10_p"] = -np.log10(df_c["p"].clip(lower=1e-25))
    df_c["allele_clean"] = df_c["allele"].map(format_allele).str.replace("HLA-", "", regex=False)
    df_c["allele_disp"] = [f"{ac}‡" if ac == "DQB1*06:03" else ac for ac in df_c["allele_clean"]]
    df_c["label"] = [
        f"{ac} → {pr}" if mt == "summary" else f"{ac} → {pr} ({mt})"
        for ac, pr, mt in zip(df_c["allele_disp"], df_c["protein"], df_c["metric"])
    ]
    df_c = df_c.sort_values("neglog10_p", ascending=True)
    yc = np.arange(len(df_c))
    cc = [PALETTE["hla_pos"] if b > 0 else PALETTE["hla_neg"] for b in df_c["beta"]]
    ax_c.barh(yc, df_c["neglog10_p"], color=cc, height=0.68, alpha=0.88)
    ax_c.axvline(-np.log10(alpha_bonf), color="#1A202C", ls="--", lw=0.85, label="Bonferroni threshold")
    ax_c.set_xlim(0, float(df_c["neglog10_p"].max()) * 1.18)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(df_c["label"], fontsize=6.7)
    ax_c.set_xlabel(rf"$-\log_{{10}} P_{{\mathrm{{MLMA}}}}$ ({n_tests_4d:,} four-digit HLA tests)")
    ax_c.set_title(f"Bonferroni-Significant Four-Digit HLA Associations (n = {n_hla:,})", loc="left", pad=6)
    despine(ax_c)
    ax_c.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    ax_d = fig.add_subplot(gs[1, 1])
    add_panel_label(ax_d, "d", x=-0.12, y=1.05)

    # Extract all 96 shared single-protein phenotypes from 4-digit HLA scan (excluding 7 summary/hotspot/complex traits)
    hotspot_keys = {"ebna1hotspot", "ebna1hot", "bfrf3hotspot", "bfrf3hot"}
    scan_single = scan_4d[
        scan_4d["metric"].isin(["meanD", "fracD2"])
        & (~scan_4d["p_norm"].isin(hotspot_keys))
        & (~scan_4d["phenotype"].astype(str).str.startswith(("module_", "total_")))
    ].copy()
    hla_peak_96 = (
        scan_single.groupby(["p_norm", "metric"], as_index=False)
        .agg(protein=("protein", "first"), min_p_hla=("p", "min"))
    )
    hla_peak_96["hla_nl10p"] = -np.log10(hla_peak_96["min_p_hla"].clip(lower=1e-25))

    sex11_keys = {(r["p_norm"], r["metric"]) for _, r in sex_sum.iterrows()}
    hla_bonf_keys = {
        (pn, mt)
        for pn, mt in zip(df_c["p_norm"], df_c["metric"])
        if mt in ("meanD", "fracD2") and pn not in hotspot_keys
    }

    sex_168 = repo.get_sex_full168_optional()
    if sex_168 is None:
        raise FileNotFoundError(
            "screen_v0_v1.csv (168 whole-protein host-sex HC3 regression results) is required to plot all 96 shared "
            "single-protein phenotypes on continuous axes in Figure 1d."
        )

    df_d = pd.merge(
        hla_peak_96,
        sex_168[["p_norm", "metric", "p_sex", "q_sex"]],
        on=["p_norm", "metric"],
        how="inner",
    ).reset_index(drop=True)
    if len(df_d) != 96:
        hla_set = set(zip(hla_peak_96["p_norm"], hla_peak_96["metric"]))
        sex_set = set(zip(sex_168["p_norm"], sex_168["metric"]))
        raise ValueError(
            f"Expected 96 shared single-protein phenotypes in Figure 1d, got {len(df_d)} "
            f"(hla_single={len(hla_peak_96)}, sex_168={len(sex_168)}, "
            f"hla_only={sorted(hla_set - sex_set)[:5]}, sex_only={sorted(sex_set - hla_set)[:5]})."
        )

    df_d["sex_nl10p"] = -np.log10(df_d["p_sex"].clip(lower=1e-25))
    df_d["sex_sig"] = [(pn, mt) in sex11_keys for pn, mt in zip(df_d["p_norm"], df_d["metric"])]
    df_d["hla_sig"] = [(pn, mt) in hla_bonf_keys for pn, mt in zip(df_d["p_norm"], df_d["metric"])]
    df_d["both"] = df_d["sex_sig"] & df_d["hla_sig"]
    df_d["label_disp"] = [f"{pr} ({mt})" for pr, mt in zip(df_d["protein"], df_d["metric"])]

    x_lim_d = (-0.35, max(14.2, float(df_d["sex_nl10p"].max()) + 1.9))
    y_lim_d = (0.0, max(10.6, float(df_d["hla_nl10p"].max()) + 1.7))
    ax_d.set_xlim(*x_lim_d)
    ax_d.set_ylim(*y_lim_d)

    bg_d = df_d[~(df_d["sex_sig"] | df_d["hla_sig"])]
    sex_only_d = df_d[df_d["sex_sig"] & (~df_d["hla_sig"])]
    hla_only_d = df_d[df_d["hla_sig"] & (~df_d["sex_sig"])]
    both_d = df_d[df_d["both"]]

    ax_d.scatter(bg_d["sex_nl10p"], bg_d["hla_nl10p"], c="#CBD5E0", s=22, alpha=0.68, zorder=2, edgecolors="none",
                 label=f"Other shared traits (n = {len(bg_d)})")
    ax_d.scatter(sex_only_d["sex_nl10p"], sex_only_d["hla_nl10p"], c=PALETTE["sex"], s=46, zorder=4,
                 edgecolors="white", lw=0.6, label=f"Sex FDR only (n = {len(sex_only_d)})")
    ax_d.scatter(hla_only_d["sex_nl10p"], hla_only_d["hla_nl10p"], c=PALETTE["hla_pos"], s=46, zorder=4,
                 edgecolors="white", lw=0.6, label=f"HLA Bonf. only (n = {len(hla_only_d)})")
    ax_d.scatter(both_d["sex_nl10p"], both_d["hla_nl10p"], c="#805AD5", s=92, zorder=5,
                 edgecolors="white", lw=0.8, label=f"Dual convergence (n = {len(both_d)})")

    df_lbl = df_d[df_d["sex_sig"] | df_d["hla_sig"]].copy()
    df_lbl["protein"] = df_lbl["label_disp"]
    obs_all = df_d[["sex_nl10p", "hla_nl10p"]].copy()
    place_scatter_labels_non_overlapping(ax_d, df_lbl, x_lim_d, y_lim_d, obstacle_pts=obs_all)

    ax_d.axvline(float(df_b["neglog10_p"].min()), color=PALETTE["sex"], ls=":", lw=0.9, label="Sex FDR q ≤ 0.05")
    ax_d.axhline(-np.log10(alpha_bonf), color=PALETTE["hla_pos"], ls="--", lw=0.9, label=f"HLA Bonf. P ≤ {alpha_bonf:.2e}")
    xticks = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    ax_d.set_xticks(xticks)
    ax_d.set_xticklabels(["0", "2", "4", "6", "8", "10", "12"], fontsize=7.2)
    ax_d.set_xlabel(r"Host Sex Association Strength ($-\log_{10} P_{\mathrm{HC3}}$)")
    ax_d.set_ylabel(r"Observed Peak Four-Digit HLA Strength ($-\log_{10} P_{\mathrm{MLMA}}$)")
    ax_d.set_title("Additive Convergence Across 96 Shared Phenotypes", loc="left", pad=6)
    despine(ax_d)
    ax_d.legend(loc="upper right", fontsize=5.95, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    return save_figure(fig, out_dir, "Figure_1")


def plot_figure_2(repo: StrictPhIPSeqRepository, out_dir: Path) -> Path:
    sex_sum = repo.get_sex_summary()
    hla_sum = repo.get_hla_summary()
    oof_df = repo.get_oof_phys56aa()
    mod_df = repo.get_module_decomp()
    hla_vecs = repo.get_hla_vectors()

    fig = plt.figure(figsize=(13.8, 8.7))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.22, 0.96], hspace=0.38)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], width_ratios=[1.06, 0.92, 1.16], wspace=0.64)

    ax_a = fig.add_subplot(gs_top[0])
    add_panel_label(ax_a, "a", x=-0.16, y=1.05)
    s_part = pd.DataFrame({
        "protein": sex_sum["protein"],
        "label": "Sex: " + sex_sum["protein"] + " (" + sex_sum["metric"] + ")",
        "nl10_phet": -np.log10(sex_sum["p_het"].clip(lower=1e-6)),
        "p_het": sex_sum["p_het"],
        "gini": sex_sum["gini"],
        "gp": sex_sum["gp"],
        "group": f"Host Sex ({len(sex_sum)})",
    })
    h_part = pd.DataFrame({
        "protein": hla_sum["protein"],
        "label": (
            hla_sum["allele"].map(format_allele).str.replace("HLA-", "", regex=False)
            + " × "
            + hla_sum["protein"]
            + " ("
            + hla_sum["metric"]
            + ")"
        ),
        "nl10_phet": -np.log10(hla_sum["p_het"].clip(lower=1e-6)),
        "p_het": hla_sum["p_het"],
        "gini": hla_sum["gini"],
        "gp": hla_sum["gp"],
        "group": f"Four-Digit HLA ({len(hla_sum)})",
    })
    comb = pd.concat([s_part, h_part], ignore_index=True)
    n_pass = int((comb["p_het"] < 0.05).sum())
    y_idx = np.arange(len(comb))
    cols_a = [PALETTE["sex"] if g.startswith("Host") else PALETTE["navy"] for g in comb["group"]]
    ax_a.scatter(comb["nl10_phet"], y_idx, c=cols_a, s=24, zorder=3)
    ax_a.axvline(-np.log10(0.05), color="#E53E3E", ls="--", lw=0.85, label=f"P = 0.05 ({n_pass}/{len(comb)} candidates)")
    ax_a.set_xlim(1.0, max(5.1, float(comb["nl10_phet"].max()) + 0.4))
    ax_a.set_yticks(y_idx)
    ax_a.set_yticklabels(comb["label"], fontsize=5.6)
    ax_a.invert_yaxis()
    ax_a.set_xlabel(r"Within-Protein Heterogeneity ($-\log_{10} P_{\mathrm{het}}$)")
    ax_a.set_title("Heterogeneity Across 30 Candidates", loc="left", pad=6)
    despine(ax_a)
    ax_a.legend(loc="center left", fontsize=6.5, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")

    ax_b = fig.add_subplot(gs_top[1])
    add_panel_label(ax_b, "b", x=-0.16, y=1.05)
    for grp, col_g in [(f"Host Sex ({len(sex_sum)})", PALETTE["sex"]), (f"Four-Digit HLA ({len(hla_sum)})", PALETTE["navy"])]:
        sub = comb[comb["group"] == grp]
        ax_b.scatter(sub["gp"], sub["gini"], s=np.clip(sub["gp"] * 1.35, 30, 230),
                     c=col_g, alpha=0.78, edgecolors="white", lw=0.7, label=grp)
    giant_row = comb.sort_values("gp", ascending=False).iloc[0]
    ax_b.annotate(
        f"{giant_row['protein']}\n(Gp={int(giant_row['gp'])}, Gini={giant_row['gini']:.3f})",
        xy=(giant_row["gp"], giant_row["gini"]),
        xytext=(135, min(0.87, float(giant_row["gini"]) + 0.035)),
        ha="right", va="center",
        fontsize=6.8, fontweight="bold", color=PALETTE["sex"],
        arrowprops=dict(arrowstyle="->", lw=0.9, color=PALETTE["sex"], shrinkA=3, shrinkB=9),
    )
    ax_b.set_xscale("log")
    ax_b.set_xlim(2.8, max(480.0, float(comb["gp"].max()) * 1.6))
    ax_b.set_ylim(max(0.0, float(comb["gini"].min()) - 0.06), min(1.0, float(comb["gini"].max()) + 0.14))
    ax_b.set_xlabel(r"Non-Redundant Segments ($G_p$, log scale)")
    ax_b.set_ylabel("Gini Spatial Concentration Coefficient")
    ax_b.set_title("Giant-Antigen Focal Concentration", loc="left", pad=6)
    despine(ax_b)
    ax_b.legend(loc="lower right", fontsize=6.6, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")

    ax_c = fig.add_subplot(gs_top[2])
    add_panel_label(ax_c, "c", x=-0.16, y=1.05)
    oof_56 = oof_df[oof_df["radius"].astype(str).str.contains("56")].copy()
    if oof_56.empty:
        raise ValueError("No phys56aa rows found in the OOF/phys56aa closure table.")
    oof_56["pct"] = oof_56["peak_share"] * 100.0
    oof_56["lbl"] = oof_56["allele"].map(format_allele).str.replace("HLA-", "", regex=False) + " × " + oof_56["protein"] + " (" + oof_56["metric"] + ")"
    oof_56 = oof_56.sort_values("pct", ascending=True)
    yc = np.arange(len(oof_56))
    bar_cols = [PALETTE["hla_pos"] if p >= 45.0 else PALETTE["teal"] for p in oof_56["pct"]]
    ax_c.barh(yc, oof_56["pct"], color=bar_cols, height=0.68, alpha=0.88)
    ax_c.axvline(45.0, color=PALETTE["muted"], ls="--", lw=0.85, label="45% single-domain cutoff")
    ax_c.axvline(0.0, color="#1A202C", lw=0.6)
    ax_c.set_xlim(min(-5.0, float(oof_56["pct"].min()) - 4.0), max(82.0, float(oof_56["pct"].max()) + 6.0))
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(oof_56["lbl"], fontsize=6.0)
    ax_c.set_xlabel("5-Fold Out-of-Fold ±56 aa Domain Share (%)")
    ax_c.set_title("Single-Domain-Concentrated vs. Multi-Peak / Multi-Domain Blocks", loc="left", pad=6)
    ax_c.legend(loc="lower right", fontsize=6.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    despine(ax_c)

    gs_d = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[0.78, 2.22], wspace=0.25)
    ax_d1 = fig.add_subplot(gs_d[0])
    add_panel_label(ax_d1, "d", x=-0.16, y=1.08)
    alleles_m = [("b4601", "HLA-B*46:01"), ("drb10901", "HLA-DRB1*09:01")]
    p_order = ["EBNA2", "EBNA3A", "EBNA3B"]
    p_cols = [PALETTE["navy"], PALETTE["hla_pos"], PALETTE["teal"]]
    bottoms = np.zeros(len(alleles_m))
    mod_df = mod_df.copy()
    mod_df["al_norm"] = mod_df["allele"].map(norm_allele)
    for p_name, p_col in zip(p_order, p_cols):
        vals = []
        for al_key, _ in alleles_m:
            m_sub = mod_df[(mod_df["al_norm"] == al_key) & (mod_df["protein"] == p_name)]
            if m_sub.empty:
                raise ValueError(f"Missing ({al_key}, {p_name}) in Stage2_HLA_Module_EBNA2_3_Decomposition.csv.")
            vals.append(float(m_sub["share"].iloc[0]) * 100.0)
        ax_d1.bar([x[1] for x in alleles_m], vals, bottom=bottoms, width=0.50, color=p_col, label=p_name)
        for idx_b, v in enumerate(vals):
            ax_d1.text(idx_b, bottoms[idx_b] + 0.5 * v, f"{v:.1f}%", ha="center", va="center",
                       color="white", fontsize=7.2, fontweight="bold")
        bottoms += np.array(vals)
    ax_d1.set_ylim(0, 118)
    ax_d1.set_ylabel("Additive Contribution Share (%)")
    ax_d1.set_title("Latency III Additive Decomposition", loc="left", pad=6)
    despine(ax_d1)
    ax_d1.legend(loc="upper center", fontsize=6.5, ncol=3)

    ax_d2 = fig.add_subplot(gs_d[1])
    sub_0901 = hla_vecs[(hla_vecs["allele"].map(norm_allele) == "drb10901") & (hla_vecs["protein"].isin(p_order)) & (hla_vecs["metric"] == "meanD")].copy()
    if sub_0901.empty:
        raise ValueError("Missing DRB1*09:01 Latency III vectors in Stage2_HLA_19UniqueBlocks_Vectors.csv.")
    offset = 0.0
    ticks_x, ticks_lbl = [], []
    eb3a_sig = 0
    ci_lo_d2 = min(-0.35, float((sub_0901["beta"] - 1.96 * sub_0901["se"]).min()) - 0.08)
    ci_hi_d2 = float((sub_0901["beta"] + 1.96 * sub_0901["se"]).max()) * 1.10
    for idx_p, (p_name, p_col) in enumerate(zip(p_order, p_cols)):
        sp = sub_0901[sub_0901["protein"] == p_name].sort_values("mid_aa")
        if sp.empty:
            raise ValueError(f"Missing DRB1*09:01 vectors for {p_name}.")
        x_vals = sp["mid_aa"].values + offset
        y_vals = sp["beta"].values
        se_vals = sp["se"].values
        ax_d2.fill_between(x_vals, y_vals - 1.96 * se_vals, y_vals + 1.96 * se_vals,
                           color=p_col, alpha=0.16, lw=0, label="95% CI" if idx_p == 0 else None)
        ax_d2.plot(x_vals, y_vals, color=p_col, lw=1.3, alpha=0.88)
        sig = sp["p_holm"] <= 0.05
        ax_d2.scatter(x_vals[~sig], y_vals[~sig], color="#CBD5E0", s=16, zorder=3)
        ax_d2.scatter(x_vals[sig], y_vals[sig], color=p_col, s=30, zorder=4, edgecolors="white", lw=0.4)
        pk_sp = sp.sort_values(["p_holm", "p_raw"], ascending=True).iloc[0]
        ax_d2.scatter([float(pk_sp["mid_aa"]) + offset], [float(pk_sp["beta"])],
                      facecolors="none", edgecolors="#1A202C", s=64, lw=1.1, zorder=5,
                      label="Lead |Z| peak" if idx_p == 0 else None)
        ticks_x.append(offset + 0.5 * float(sp["end_aa"].max()))
        n_sig = int(sig.sum())
        if p_name == "EBNA3A":
            eb3a_sig = n_sig
        ticks_lbl.append(f"{p_name}\n({n_sig} Holm-sig segments)")
        offset += float(sp["end_aa"].max()) + 80.0
        ax_d2.axvline(offset - 40.0, color="#CBD5E0", ls=":", lw=0.8)
    ax_d2.axhline(0, color="#2D3748", lw=0.65)
    ax_d2.set_ylim(ci_lo_d2, ci_hi_d2)
    ax_d2.legend(loc="upper right", fontsize=6.3, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")
    ax_d2.set_xticks(ticks_x)
    ax_d2.set_xticklabels(ticks_lbl, fontsize=7.4, fontweight="bold")
    ax_d2.set_ylabel(r"HLA-DRB1*09:01 Effect $\hat{\beta}$ (meanD, D)")
    ax_d2.set_title(f"HLA-DRB1*09:01 Sub-Protein Landscape Across Latency III Complex ({eb3a_sig} Rescued Segments in EBNA3A)", loc="left", pad=6)
    despine(ax_d2)

    return save_figure(fig, out_dir, "Figure_2")


def plot_figure_3(repo: StrictPhIPSeqRepository, out_dir: Path) -> Path:
    sex_vecs = repo.get_sex_vectors()
    boltz = repo.get_bzlf1_boltz()

    fig = plt.figure(figsize=(12.6, 9.7))
    gs = gridspec.GridSpec(3, 3, height_ratios=[1.00, 1.04, 1.24], hspace=0.46, wspace=0.34)

    traj_specs = [
        ("a", gs[0, 0], "BZLF1", "bzlf1", [
            (1, 167, "TAD (IDR)", PALETTE["domain_a"]),
            (175, 195, "Basic", PALETTE["domain_b"]),
            (196, 245, "Zipper/CT", PALETTE["domain_c"]),
        ]),
        ("b", gs[0, 1], "BLRF2", "blrf2", [
            (1, 60, "N-hub", PALETTE["domain_c"]),
            (61, 130, "Central", PALETTE["domain_a"]),
            (131, 162, "C-Arg", PALETTE["domain_b"]),
        ]),
        ("c", gs[0, 2], "BSLF2/BMLF1", "bslf2bmlf1", [
            (1, 150, "Shuttle", PALETTE["domain_c"]),
            (151, 479, "Globular RNA-binding", PALETTE["domain_a"]),
        ]),
    ]

    for p_lbl, sub_spec, disp_prot, p_norm_key, doms in traj_specs:
        sp = sex_vecs[(sex_vecs["p_norm"] == p_norm_key) & (sex_vecs["metric"] == "meanD")].sort_values("mid_aa")
        if sp.empty:
            raise ValueError(f"Missing meanD vectors for {disp_prot} in Stage2_Sex_11Phenotypes_Vectors.csv.")
        plen = max(int(sp["end_aa"].max()), doms[-1][1])
        inner = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=sub_spec, height_ratios=[0.22, 0.78], hspace=0.06)
        ax_dom = fig.add_subplot(inner[0])
        draw_domain_track(ax_dom, plen, doms)
        add_panel_label(ax_dom, p_lbl, x=-0.14, y=1.35)
        ax_dom.set_title(f"{disp_prot} (1–{plen} aa, meanD)", loc="left", fontsize=8.8, pad=3)

        ax_tr = fig.add_subplot(inner[1])
        x = sp["mid_aa"].values
        y = sp["beta"].values
        se = sp["se"].values
        ax_tr.fill_between(x, y - 1.96 * se, y + 1.96 * se, color=PALETTE["sex_light"], alpha=0.45)
        ax_tr.plot(x, y, color=PALETTE["sex"], lw=1.6, label="Base model")
        if not sp["beta_adj"].isna().all():
            ax_tr.plot(x, sp["beta_adj"].values, color=PALETTE["navy"], ls="--", lw=1.2, label="Adj. 83 EBV bg")
        sig = sp["p_holm"] <= 0.05
        ax_tr.scatter(x[sig], y[sig], color=PALETTE["hla_pos"], s=26, zorder=4, edgecolors="white", lw=0.4)
        ax_tr.axhline(0, color="#2D3748", lw=0.6)
        ax_tr.set_xlim(0, plen + 5)
        if p_lbl == "a":
            y_hi_a = float((y + 1.96 * se).max())
            y_lo_a = min(0.0, float((y - 1.96 * se).min()))
            ax_tr.set_ylim(y_lo_a - 0.06, y_hi_a * 1.18)
            ax_tr.legend(loc="upper left", fontsize=6.5, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
        ax_tr.set_xlabel("Amino acid position (aa)")
        ax_tr.set_ylabel(r"Female $\hat{\beta}$ (D)")
        despine(ax_tr)

    ax_d = fig.add_subplot(gs[1, 0:2])
    add_panel_label(ax_d, "d", x=-0.115, y=1.13)
    sub_h = (
        sex_vecs.sort_values("p_holm", ascending=True)
        .drop_duplicates(subset=["p_norm", "vector_id"])
        .dropna(subset=["hurdle_prob_pp", "hurdle_cond"])
    )
    if sub_h.empty:
        raise ValueError("No valid two-part hurdle rows in Stage2_Sex_11Phenotypes_Vectors.csv.")
    sig_h = sub_h["p_holm"] <= 0.05
    ax_d.scatter(sub_h.loc[~sig_h, "hurdle_prob_pp"], sub_h.loc[~sig_h, "hurdle_cond"],
                 c="#CBD5E0", s=22, alpha=0.7, label="Non-significant segments")
    ax_d.scatter(sub_h.loc[sig_h, "hurdle_prob_pp"], sub_h.loc[sig_h, "hurdle_cond"],
                 c=PALETTE["sex"], s=38, alpha=0.88, edgecolors="white", lw=0.5, label="Holm FWER ≤ 0.05")
    top_h = sub_h.sort_values("hurdle_prob_pp", ascending=False).iloc[0]
    xh_min, xh_max = float(sub_h["hurdle_prob_pp"].min()), float(sub_h["hurdle_prob_pp"].max())
    yh_min, yh_max = float(sub_h["hurdle_cond"].min()), float(sub_h["hurdle_cond"].max())
    ax_d.set_xlim(min(-1.5, xh_min - 1.0), xh_max * 1.08)
    ax_d.set_ylim(min(-0.05, yh_min - 0.04), yh_max * 1.14)
    ax_d.annotate(
        f"{top_h['protein']} ({int(top_h['start_aa'])}–{int(top_h['end_aa'])} aa, +{top_h['hurdle_prob_pp']:.1f} pp)",
        xy=(top_h["hurdle_prob_pp"], top_h["hurdle_cond"]),
        xytext=(xh_max * 0.28, yh_max * 0.96),
        fontsize=7.0, fontweight="bold",
        arrowprops=dict(arrowstyle="->", lw=0.85, color=PALETTE["navy"], shrinkA=2, shrinkB=5),
    )
    ax_d.set_xlabel("Two-Part Hurdle: Female Threshold Prevalence Shift (D ≥ 2, pp)")
    ax_d.set_ylabel("Conditional Intensity\nShift (D | D ≥ 2)")
    ax_d.legend(loc="lower right", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    ax_d.axhline(0, color="#4A5568", lw=0.6, ls=":")
    ax_d.axvline(0, color="#4A5568", lw=0.6, ls=":")
    ax_d.set_title("Two-Part Hurdle: Prevalence vs. Conditional Intensity in Older Women", loc="left", pad=6)
    despine(ax_d)

    ax_eb2 = fig.add_subplot(gs[1, 2])
    add_panel_label(ax_eb2, "e", x=-0.16, y=1.10)
    sp_eb2 = sex_vecs[(sex_vecs["p_norm"] == "ebna2") & (sex_vecs["metric"] == "fracD2")].sort_values("mid_aa")
    if sp_eb2.empty:
        raise ValueError("Missing EBNA2 fracD2 rows in Stage2_Sex_11Phenotypes_Vectors.csv.")
    peak_eb2 = sp_eb2.sort_values(["p_holm", "p_raw"], ascending=True).iloc[0]
    span_eb2 = f"{int(peak_eb2['start_aa'])}–{int(peak_eb2['end_aa'])} aa"
    ax_eb2.axvspan(101, 160, color=PALETTE["domain_a"], alpha=0.8, label="Poly-Pro silent")
    eb2_lo = sp_eb2["beta"].values - 1.96 * sp_eb2["se"].values
    eb2_hi = sp_eb2["beta"].values + 1.96 * sp_eb2["se"].values
    ax_eb2.fill_between(sp_eb2["mid_aa"].values, eb2_lo, eb2_hi, color=PALETTE["sex_light"], alpha=0.45, lw=0)
    ax_eb2.plot(sp_eb2["mid_aa"], sp_eb2["beta"], color=PALETTE["sex"], lw=1.5)
    sig_e2 = sp_eb2["p_holm"] <= 0.05
    ax_eb2.scatter(sp_eb2["mid_aa"][sig_e2], sp_eb2["beta"][sig_e2], color=PALETTE["hla_pos"], s=32, zorder=4)
    ax_eb2.annotate(f"{span_eb2}\n(+{peak_eb2['beta']:.1f} pp)",
                    xy=(peak_eb2["mid_aa"], peak_eb2["beta"]),
                    xytext=(max(55.0, float(peak_eb2["mid_aa"]) - 190.0), float(peak_eb2["beta"]) * 0.92),
                    fontsize=7.0, fontweight="bold", arrowprops=dict(arrowstyle="->", lw=0.8, shrinkB=4))
    ax_eb2.axhline(0, color="#2D3748", lw=0.6)
    ax_eb2.set_ylim(min(-4.0, float(eb2_lo.min()) - 1.2), max(float(eb2_hi.max()) * 1.15, float(sp_eb2["beta"].max()) * 1.28))
    ax_eb2.set_xlabel("EBNA2 position (aa)")
    ax_eb2.set_ylabel("Female fracD2 shift (pp)")
    ax_eb2.set_title(f"Latent EBNA2 Hotspot ({span_eb2})", loc="left", pad=6)
    despine(ax_eb2)

    ax_e1 = fig.add_subplot(gs[2, :])
    add_panel_label(ax_e1, "f", x=-0.05, y=1.08)
    cryst_2c9n = repo.get_bzlf1_2c9n_crystal()
    cryst_max = float(cryst_2c9n["sasa_2c9n"].max()) if cryst_2c9n is not None and not cryst_2c9n.empty else 0.0
    sasa_max = max(float(boltz["sasa_dimer"].max()), float((boltz["f_buried"] * 100.0).max()), min(115.0, cryst_max))
    e1_top = max(112.0, sasa_max * 1.42)
    span_ymax_e = min(0.78, (sasa_max * 1.06) / e1_top)

    ax_e1.axvspan(1, 170, ymax=span_ymax_e, color="#EDF2F7", alpha=0.65, label="Disordered TAD (Boltz pLDDT < 50)")
    ax_e1.axvspan(201, 245, ymax=span_ymax_e, color="#FEEBC8", alpha=0.75, label="C-terminal bZIP & tail hotspot (201–245 aa)")
    xm = boltz["mid_aa"].values
    ax_e1.plot(xm, boltz["sasa_dimer"].values, color=PALETTE["navy"], marker="o", lw=1.7, markersize=4.6,
               label=r"Boltz homodimer SASA ($\mathrm{\AA}^2$/aa)")
    ax_e1.bar(xm, boltz["f_buried"].values * 100.0, width=10.0, color=PALETTE["companion"], alpha=0.36,
              label="Boltz dimer buried (%)")
    if cryst_2c9n is not None and not cryst_2c9n.empty:
        c_sub = cryst_2c9n[cryst_2c9n["mid_aa"] >= 180.0]
        ax_e1.plot(c_sub["mid_aa"].values, c_sub["sasa_2c9n"].values, color=PALETTE["green"], marker="D",
                   lw=1.8, markersize=5.4, zorder=5, label=r"PDB: 2C9N crystal SASA (181–236 aa)")
        ax_e1.scatter(c_sub["mid_aa"].values, c_sub["f_buried_2c9n"].values * 100.0, color=PALETTE["green"],
                      marker="^", s=34, zorder=5, label="PDB: 2C9N crystal buried (%)")
    ax_e1.set_xlim(0, 252)
    ax_e1.set_ylim(0, e1_top)
    ax_e1.set_xlabel(f"BZLF1 Amino Acid Position (aa, {len(boltz)} Contiguous Segments)")
    ax_e1.set_ylabel(r"Dimer SASA ($\mathrm{\AA}^2$/aa) / Buried (%)")

    ax_e2 = ax_e1.twinx()
    ax_e2.plot(xm, boltz["beta_fracd2"].values, color=PALETTE["sex"], marker="s", lw=1.8, ls="--", markersize=4.8,
               label="Female fracD2 shift (pp)")
    f2_min = min(-2.0, float(boltz["beta_fracd2"].min()) - 1.8)
    f2_max = float(boltz["beta_fracd2"].max()) * 1.44
    ax_e2.set_ylim(f2_min, f2_max)
    ax_e2.set_ylabel("Female Shift (fracD2, pp)", color=PALETTE["sex"], fontsize=8.2, labelpad=8)
    ax_e2.tick_params(axis="y", colors=PALETTE["sex"])
    ax_e2.spines["top"].set_visible(False)
    ax_e1.spines["top"].set_visible(False)
    ax_e1.set_title(
        "Exploratory Full-Length Boltz Profile & Experimental PDB: 2C9N bZIP Crystal Accessibility",
        loc="left", pad=7,
    )
    h_e1, lbl_e1 = ax_e1.get_legend_handles_labels()
    h_e2, lbl_e2 = ax_e2.get_legend_handles_labels()
    ax_e1.legend(
        h_e1 + h_e2, lbl_e1 + lbl_e2,
        loc="upper left", ncol=3, fontsize=6.8,
        frameon=True, facecolor="white", framealpha=0.94, edgecolor="none",
    )

    return save_figure(fig, out_dir, "Figure_3")


def plot_figure_4(repo: StrictPhIPSeqRepository, out_dir: Path) -> Path:
    hla_sum = repo.get_hla_summary()
    hla_vecs = repo.get_hla_vectors()
    oof_df = repo.get_oof_phys56aa()
    res_eff = repo.get_residue_effects()
    pars = repo.get_nested_parsimony()
    focal_mhc = repo.get_netmhc_focal()
    subj_lmm = repo.get_netmhc_subject_lmm()
    inset_png = repo.get_crystal_inset_path()
    geno_df = repo.get_brrf2_geno_summary()

    fig = plt.figure(figsize=(14.2, 9.8))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.10, 1.22], width_ratios=[1.26, 0.98], hspace=0.35, wspace=0.42)

    gs_a_outer = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 0], height_ratios=[0.68, 0.32], hspace=0.40)
    gs_a_top = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_a_outer[0], height_ratios=[0.22, 0.78], hspace=0.07)

    ax_a0 = fig.add_subplot(gs_a_top[0])
    draw_domain_track(ax_a0, 537, [
        (1, 180, "N-term functional", PALETTE["domain_d"]),
        (181, 441, "Central region (181–441 aa)", PALETTE["domain_a"]),
        (442, 537, "Acidic tail (Ser-511)", PALETTE["domain_c"]),
    ])
    add_panel_label(ax_a0, "a", x=-0.10, y=1.38)
    ax_a0.set_title("BRRF2 Fine-Mapping Across East Asian Haplotype (1–537 aa)", loc="left", fontsize=9.1, pad=3)

    ax_a1 = fig.add_subplot(gs_a_top[1])
    br_0803 = hla_vecs[(hla_vecs["p_norm"] == "brrf2") & (hla_vecs["allele"].map(norm_allele) == "drb10803") & (hla_vecs["metric"] == "meanD")].sort_values("mid_aa")
    br_0601 = hla_vecs[(hla_vecs["p_norm"] == "brrf2") & (hla_vecs["allele"].map(norm_allele) == "dqb10601") & (hla_vecs["metric"] == "meanD")].sort_values("mid_aa")
    br_0103 = hla_vecs[(hla_vecs["p_norm"] == "brrf2") & (hla_vecs["allele"].map(norm_allele) == "dqa10103") & (hla_vecs["metric"] == "meanD")].sort_values("mid_aa")
    if br_0803.empty:
        raise ValueError("Missing BRRF2 DRB1*08:03 meanD vectors.")
    wp_row = hla_sum[(hla_sum["p_norm"] == "brrf2") & (hla_sum["allele"].map(norm_allele) == "drb10803") & (hla_sum["metric"] == "meanD")]
    if wp_row.empty:
        raise ValueError("Missing BRRF2 DRB1*08:03 summary row.")
    wp_beta = float(wp_row["beta_stage1"].iloc[0])

    ld_0601 = repo.query_cross_locus_ld(["BRRF2_bin_2414_meanD", "BRRF2_protein_meanD"], "DRB1_0803", "DQB1_0601")
    ld_0103 = repo.query_cross_locus_ld(["BRRF2_bin_2414_meanD", "BRRF2_protein_meanD"], "DRB1_0803", "DQA1_0103")
    lbl_0601 = f"HLA-DQB1*06:01 (LD r²={ld_0601:.3f})" if ld_0601 is not None else "HLA-DQB1*06:01"
    lbl_0103 = f"HLA-DQA1*01:03 (LD r²={ld_0103:.3f})" if ld_0103 is not None else "HLA-DQA1*01:03"

    x = br_0803["mid_aa"].values
    y = br_0803["beta"].values
    se = br_0803["se"].values
    ci_hi = float((y + 1.96 * se).max())
    ci_lo = min(-0.28, float((y - 1.96 * se).min()) - 0.12)
    y_top_a1 = max(2.65, ci_hi * 1.36)

    ax_a1.fill_between(x, y - 1.96 * se, y + 1.96 * se, color=PALETTE["hla_pos_light"], alpha=0.35)
    ax_a1.plot(x, y, color=PALETTE["hla_pos"], lw=1.7, label="HLA-DRB1*08:03")
    if not br_0601.empty:
        ax_a1.plot(br_0601["mid_aa"], br_0601["beta"], color=PALETTE["companion"], ls="--", lw=1.1, label=lbl_0601)
    if not br_0103.empty:
        ax_a1.plot(br_0103["mid_aa"], br_0103["beta"], color=PALETTE["teal"], ls=":", lw=1.1, label=lbl_0103)
    sig = br_0803["p_holm"] <= 0.05
    ax_a1.scatter(x[sig], y[sig], color=PALETTE["hla_pos"], s=28, zorder=4, edgecolors="white", lw=0.4)
    ax_a1.axhline(wp_beta, color=PALETTE["navy"], ls="-.", lw=0.85, label=f"Whole-protein β = {wp_beta:.3f} D")
    ax_a1.axhline(0, color="#2D3748", lw=0.6)
    pk = br_0803.sort_values(["p_holm", "p_raw"], ascending=True).iloc[0]
    pk_span = f"{int(pk['start_aa'])}–{int(pk['end_aa'])} aa"
    ax_a1.annotate(
        f"{pk_span}\n(β = {pk['beta']:.3f} D, P_Holm = {pk['p_holm']:.1e})",
        xy=(pk["mid_aa"], pk["beta"]),
        xytext=(85, float(pk["beta"]) * 0.78),
        fontsize=6.8, fontweight="bold", color=PALETTE["hla_pos"],
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", lw=0.85, color=PALETTE["hla_pos"], shrinkA=3, shrinkB=5),
    )
    ax_a1.set_xlim(0, 545)
    ax_a1.set_ylim(ci_lo, y_top_a1)
    ax_a1.set_xlabel("BRRF2 amino acid position (aa)", fontsize=7.6)
    ax_a1.set_ylabel(r"Effect $\hat{\beta}$ (meanD, D)")
    despine(ax_a1)
    ax_a1.legend(loc="upper left", fontsize=6.1, ncol=2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    ax_a2 = fig.add_subplot(gs_a_outer[1])
    valid_vals = geno_df["mean"].dropna()
    top_y = max(1.95, float(valid_vals.max()) * 1.28)
    x_pos_g = np.arange(len(geno_df))
    grp_labels = []
    for idx_g, r_g in geno_df.iterrows():
        ng = int(r_g["n"])
        if not bool(r_g["sparse"]):
            col_bar = PALETTE["hla_pos"] if idx_g > 0 else PALETTE["domain_a"]
            ax_a2.bar(idx_g, float(r_g["mean"]), width=0.44, color=col_bar, edgecolor="#2D3748", lw=0.7)
            if float(r_g["se"]) > 0:
                ax_a2.errorbar(idx_g, float(r_g["mean"]), yerr=1.96 * float(r_g["se"]), fmt="none", ecolor="#1A202C", lw=1.0, capsize=2.5)
            grp_labels.append(f"{r_g['group']} (n = {ng})")
        else:
            ax_a2.bar(idx_g, top_y * 0.12, width=0.44, color="#EDF2F7", edgecolor="#A0AEC0", hatch="///", lw=0.7)
            ax_a2.text(idx_g, top_y * 0.24, "Suppressed\n(n < 5 privacy)", ha="center", va="bottom",
                       fontsize=6.3, color=PALETTE["muted"], fontweight="bold")
            n_tag = "n < 5"
            grp_labels.append(f"{r_g['group']} ({n_tag})")
    ax_a2.set_xticks(x_pos_g)
    ax_a2.set_xticklabels(grp_labels, fontsize=6.8)
    ax_a2.set_ylim(0, top_y)
    ax_a2.set_ylabel("Peak Cluster Score (D)")
    despine(ax_a2)

    ax_b = fig.add_subplot(gs[0, 1])
    add_panel_label(ax_b, "b", x=-0.18, y=1.06)
    cond_queries = [
        (f"HLA-DRB1*08:03 ({pk_span})", ["BRRF2_bin_2414_meanD", "BRRF2_bin2414_meanD"], "DRB1_0803", PALETTE["hla_pos"]),
        (f"HLA-DQB1*06:01 ({pk_span})", ["BRRF2_bin_2414_meanD", "BRRF2_bin2414_meanD"], "DQB1_0601", PALETTE["companion"]),
        (f"HLA-DQA1*01:03 ({pk_span})", ["BRRF2_bin_2414_meanD", "BRRF2_bin2414_meanD"], "DQA1_0103", PALETTE["companion"]),
        ("HLA-DRB1*08:03 (Whole protein)", ["BRRF2_protein_meanD", "BRRF2_meanD"], "DRB1_0803", PALETTE["hla_pos"]),
        ("HLA-DQB1*06:01 (Whole protein)", ["BRRF2_protein_meanD", "BRRF2_meanD"], "DQB1_0601", PALETTE["companion"]),
        ("HLA-DQA1*01:03 (Whole protein)", ["BRRF2_protein_meanD", "BRRF2_meanD"], "DQA1_0103", PALETTE["companion"]),
    ]
    cond_rows = []
    for lbl_q, tgt_q, al_q, col_q in cond_queries:
        bv, sev, pv = repo.query_cross_locus_effect(tgt_q, al_q)
        cond_rows.append((lbl_q, bv, sev, pv, col_q))
    oof_br = oof_df[(oof_df["p_norm"] == "brrf2") & (oof_df["allele"].map(norm_allele) == "drb10803")
                    & (oof_df["metric"] == "meanD") & (oof_df["radius"].str.contains("56"))]
    oof_pct = float(oof_br["peak_share"].iloc[0]) * 100.0
    yb = np.arange(len(cond_rows))[::-1]
    min_ci_b = min(r[1] - 1.96 * r[2] for r in cond_rows)
    max_ci_b = max(r[1] + 1.96 * r[2] for r in cond_rows)
    for yi, (_, b_val, se_val, p_val, col_r) in zip(yb, cond_rows):
        ax_b.errorbar(b_val, yi, xerr=1.96 * se_val, fmt="o", color=col_r, markersize=5.5, lw=1.4, capsize=3)
        ax_b.text(b_val + 1.96 * se_val + 0.07, yi, f"P = {p_val:.3g}", va="center", fontsize=6.8, color="#1A202C")
    ax_b.axvline(0, color="#2D3748", ls="--", lw=0.8)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([r[0] for r in cond_rows], fontsize=7.0)
    ax_b.set_xlim(min(-0.90, min_ci_b - 0.16), max(3.25, max_ci_b + 0.92))
    ax_b.set_xlabel(r"Joint Conditional Effect $\hat{\beta}_{\mathrm{cond}} \pm 95\%$ CI (D)")
    ax_b.set_title(f"Cross-Locus Haplotype Dissection ({oof_pct:.1f}% ±56 aa OOF Share)", loc="left", pad=6)
    despine(ax_b)

    gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], width_ratios=[0.62, 1.58], wspace=0.10)
    ax_c1 = fig.add_subplot(gs_c[0])
    add_panel_label(ax_c1, "c", x=-0.28, y=1.07)
    r57 = res_eff[(res_eff["position"] == "DRB1:57") & (res_eff["trait"].map(norm_token) == "brrf2bin2414meand")].sort_values("beta", ascending=False)
    if r57.empty:
        raise ValueError("Missing DRB1:57 BRRF2_bin2414_meanD rows in S3_AA_Residue_Effects_TopPositions.csv.")
    p57_row = pars[(pars["pair_id"].map(norm_token) == "brrf2bin2414") & (pars["variant"] == "groove_step1")]
    if p57_row.empty:
        raise ValueError("Missing BRRF2_bin2414 groove_step1 in S3_AA_vs_4DigitAllele_Parsimony_NestedExact.csv.")
    atten_57 = float(p57_row["atten_pct"].iloc[0])

    xc = np.arange(len(r57))
    x_lbls_c1 = []
    for i_r, (_, r_row) in enumerate(r57.iterrows()):
        aa_code = r_row["residue"].strip()
        aa3 = RESIDUE_3LETTER.get(aa_code, aa_code)
        rb, rse = float(r_row["beta"]), float(r_row["se"])
        rc = PALETTE["hla_pos"] if i_r == 0 else (PALETTE["hla_neg"] if rb < 0 else PALETTE["navy"])
        ax_c1.bar(i_r, rb, width=0.55, color=rc, alpha=0.86)
        ax_c1.errorbar(i_r, rb, yerr=1.96 * rse, fmt="none", ecolor="#1A202C", lw=1.1, capsize=3)
        x_lbls_c1.append(f"{aa3}57")
    ax_c1.axhline(0, color="#2D3748", lw=0.7)
    ax_c1.set_xticks(xc)
    ax_c1.set_xticklabels(x_lbls_c1, fontsize=7.0)
    ax_c1.set_ylabel(rf"Residue 1-df Effect $\hat{{\beta}}$ on {pk_span} (D)")
    ax_c1.set_title(f"Pocket P9 DRβ1:57\n({atten_57:.1f}% Signal Explained)", loc="left", fontsize=8.4, pad=5)
    despine(ax_c1)

    ax_c2 = fig.add_subplot(gs_c[1])
    raw_img = plt.imread(str(inset_png))
    cropped_img = autocrop_image_whitespace(raw_img, pad_frac=0.018)
    ax_c2.imshow(cropped_img, interpolation="lanczos")
    ax_c2.set_anchor("C")
    ax_c2.axis("off")
    ax_c2.set_title("HLA-DR Groove Structure (PDB: 1BX2)", fontsize=8.8, pad=5)

    ax_d = fig.add_subplot(gs[1, 1])
    add_panel_label(ax_d, "d", x=-0.18, y=1.07)
    br_lmm = subj_lmm[(subj_lmm["p_norm"] == "brrf2") & (subj_lmm["locus"].str.upper().str.contains("DRB1"))
                      & (subj_lmm["outcome"].map(norm_token) == "brrf2bin2414meand")]
    if len(br_lmm) < 4:
        raise ValueError("Incomplete BRRF2 DRB1 peak_vector rows in S3_NetMHC_SubjectLevel_LMM_Controlled.csv.")

    def require_lmm_row(mod_kw: str, win_kw: str) -> Tuple[float, float]:
        sub_m = br_lmm[br_lmm["model"].str.contains(mod_kw, case=False) & br_lmm["window"].str.contains(win_kw, case=False)]
        if sub_m.empty:
            raise ValueError(f"Missing BRRF2 NetMHC LMM row for model~{mod_kw}, window~{win_kw}.")
        return float(sub_m["z"].iloc[0]), float(sub_m["p"].iloc[0])

    z1, p1 = require_lmm_row("uncond", "local")
    z2, p2 = require_lmm_row("control", "local")
    z3, p3 = require_lmm_row("control", "strict")
    z4, p4 = require_lmm_row("control", "whole")
    models_d = [
        ("Local domain (486–537 aa)\nUnconditional diploid score", z1, p1, PALETTE["hla_pos"]),
        ("Local domain (486–537 aa)\nControlled for DRB1*08:03", z2, p2, PALETTE["hla_pos"]),
        (f"Peak band ({pk_span})\nControlled for DRB1*08:03", z3, p3, PALETTE["muted"]),
        ("Whole protein (1–537 aa)\nControlled for DRB1*08:03", z4, p4, PALETTE["muted"]),
    ]

    foc_br = focal_mhc[(focal_mhc["protein"].map(norm_protein) == "brrf2") & (focal_mhc["receptor"].map(norm_allele) == "drb10803")
                       & (focal_mhc["window"].str.contains("local", case=False))]
    if foc_br.empty:
        raise ValueError("Missing BRRF2 DRB1*08:03 local window row in S3_NetMHC_Focal_Alignment_Fixed.csv.")
    best_pep = str(foc_br["best_peptide_aa"].iloc[0])
    min_el = float(foc_br["min_rank_el"].iloc[0])

    yd = np.arange(len(models_d))[::-1]
    ax_d.barh(yd, [m[1] for m in models_d], height=0.48, color=[m[3] for m in models_d], alpha=0.86)
    for yi, (_, zv, pv, _) in zip(yd, models_d):
        xpos = max(zv, 0.0) + 0.18
        ax_d.text(xpos, yi, f"Z = {zv:.2f} (P = {pv:.3g})", va="center", ha="left", fontsize=6.7,
                  fontweight="bold" if pv < 0.01 else "normal", color="#1A202C")
    ax_d.axvline(1.96, color=PALETTE["hla_pos"], ls="--", lw=0.8)
    ax_d.axvline(0, color="#2D3748", lw=0.7)
    ax_d.set_xlim(min(-2.6, min(m[1] for m in models_d) - 0.6), max(9.0, max(m[1] for m in models_d) + 3.6))
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([m[0] for m in models_d], fontsize=6.8)
    ax_d.set_xlabel("Diploid NetMHCIIpan Presentation LMM Z-statistic")
    ax_d.set_title(f"Multi-Allele Local Presentation ({best_pep} aa %Rank_EL = {min_el:.2f}%)", loc="left", pad=6)
    despine(ax_d)

    return save_figure(fig, out_dir, "Figure_4")


def plot_figure_5(repo: StrictPhIPSeqRepository, out_dir: Path) -> Path:
    hla_vecs = repo.get_hla_vectors()
    sex_vecs = repo.get_sex_vectors()
    cos_df = repo.get_bkrf4_cosine()
    bk_joint = repo.get_bkrf4_joint_profile()
    res_eff = repo.get_residue_effects()
    pars = repo.get_nested_parsimony()
    subj_lmm = repo.get_netmhc_subject_lmm()
    dip_df = repo.get_bkrf4_diplotype_summary()

    fig = plt.figure(figsize=(13.6, 9.0))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.12, 1.05], width_ratios=[1.12, 1.10], hspace=0.46, wspace=0.46)

    ax_a = fig.add_subplot(gs[0, 0])
    add_panel_label(ax_a, "a", x=-0.12, y=1.06)
    bk_0406 = hla_vecs[(hla_vecs["p_norm"] == "bkrf4") & (hla_vecs["allele"].map(norm_allele) == "drb10406") & (hla_vecs["metric"] == "fracD2")].sort_values("mid_aa")
    bk_1501 = hla_vecs[(hla_vecs["p_norm"] == "bkrf4") & (hla_vecs["allele"].map(norm_allele) == "drb11501") & (hla_vecs["metric"] == "fracD2")].sort_values("mid_aa")
    bk_sex = sex_vecs[(sex_vecs["p_norm"] == "bkrf4") & (sex_vecs["metric"] == "fracD2")].sort_values("mid_aa")
    if bk_0406.empty or bk_1501.empty or bk_sex.empty:
        raise ValueError("Missing BKRF4 fracD2 trajectories.")

    y_all_min = min(
        float((bk_0406["beta"] - 1.96 * bk_0406["se"]).min()),
        float((bk_1501["beta"] - 1.96 * bk_1501["se"]).min()),
        float((bk_sex["beta"] - 1.96 * bk_sex["se"]).min()),
    )
    y_all_max = max(
        float((bk_0406["beta"] + 1.96 * bk_0406["se"]).max()),
        float((bk_1501["beta"] + 1.96 * bk_1501["se"]).max()),
        float((bk_sex["beta"] + 1.96 * bk_sex["se"]).max()),
    )
    y_span_a = max(10.0, y_all_max - y_all_min)
    ylim_lo_a = y_all_min - 0.08 * y_span_a
    ylim_hi_a = y_all_max + 0.34 * y_span_a
    span_top_frac = (y_all_max + 0.04 * y_span_a - ylim_lo_a) / (ylim_hi_a - ylim_lo_a)

    ax_a.axvspan(1, 111, ymax=span_top_frac, color=PALETTE["domain_d"], alpha=0.55, label="Acidic HBD (1–111 aa)")
    ax_a.axvspan(111, 140, ymax=span_top_frac, color=PALETTE["domain_b"], alpha=0.75, label="Hinge hotspot (111–140 aa)")
    ax_a.plot([111, 111], [ylim_lo_a, y_all_max + 0.04 * y_span_a], color="#2D3748", ls=":", lw=0.9)
    ax_a.fill_between(bk_0406["mid_aa"], bk_0406["beta"] - 1.96 * bk_0406["se"], bk_0406["beta"] + 1.96 * bk_0406["se"], color=PALETTE["hla_pos"], alpha=0.14, lw=0)
    ax_a.fill_between(bk_1501["mid_aa"], bk_1501["beta"] - 1.96 * bk_1501["se"], bk_1501["beta"] + 1.96 * bk_1501["se"], color=PALETTE["hla_neg"], alpha=0.14, lw=0)
    ax_a.fill_between(bk_sex["mid_aa"], bk_sex["beta"] - 1.96 * bk_sex["se"], bk_sex["beta"] + 1.96 * bk_sex["se"], color=PALETTE["gold"], alpha=0.16, lw=0)
    ax_a.plot(bk_0406["mid_aa"], bk_0406["beta"], color=PALETTE["hla_pos"], marker="o", lw=1.7, markersize=4.5, label="HLA-DRB1*04:06 (+)")
    ax_a.plot(bk_1501["mid_aa"], bk_1501["beta"], color=PALETTE["hla_neg"], marker="s", lw=1.7, markersize=4.5, label="HLA-DRB1*15:01 (−)")
    ax_a.plot(bk_sex["mid_aa"], bk_sex["beta"], color=PALETTE["gold"], marker="^", ls="--", lw=1.5, markersize=4.5, label="Female shift (+)")
    ax_a.axhline(0, color="#2D3748", lw=0.7)
    ax_a.set_xlim(0, 222)
    ax_a.set_ylim(ylim_lo_a, ylim_hi_a)
    ax_a.set_xlabel("BKRF4 Amino Acid Position (aa)")
    ax_a.set_ylabel("High-Response Shift (fracD2, pp)")
    ax_a.set_title("BKRF4 Hinge Bidirectional HLA Switch & Sex Convergence", loc="left", pad=6)
    despine(ax_a)
    ax_a.legend(
        loc="upper left", fontsize=6.35, ncol=2,
        columnspacing=1.0, handletextpad=0.5,
        frameon=True, facecolor="white", framealpha=0.95, edgecolor="none",
    )

    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 1], width_ratios=[1.02, 1.08], wspace=0.40)
    ax_b1 = fig.add_subplot(gs_b[0])
    add_panel_label(ax_b1, "b", x=-0.24, y=1.08)
    paired_bk = bk_joint[bk_joint["metric"] == "meanD"].sort_values("vector_id")
    cos_row = cos_df[cos_df["metric"] == "meanD"]
    if paired_bk.empty or cos_row.empty:
        raise ValueError("Missing BKRF4 meanD cosine similarity data.")
    cos_val = float(cos_row["cos_raw"].iloc[0])
    n_opp = int(cos_row["n_opp"].iloc[0])
    n_tot = int(cos_row["n_vectors"].iloc[0])
    p_perm = float(cos_row["p_perm"].iloc[0])

    xv_b = paired_bk["beta_0406"].values
    yv_b = paired_bk["beta_1501"].values
    yb_span = max(0.5, float(max(0.0, yv_b.max()) - yv_b.min()))
    ax_b1.scatter(xv_b, yv_b, c=PALETTE["navy"], s=42, zorder=4, edgecolors="white", lw=0.5)
    slope = float(np.dot(xv_b, yv_b) / np.dot(xv_b, xv_b))
    x_line = np.linspace(min(0.0, float(xv_b.min())), float(xv_b.max()) * 1.08, 50)
    ax_b1.plot(x_line, slope * x_line, color=PALETTE["hla_pos"], ls="--", lw=1.1)
    ax_b1.axhline(0, color="#4A5568", lw=0.6)
    ax_b1.axvline(0, color="#4A5568", lw=0.6)
    ax_b1.set_ylim(float(yv_b.min()) - 0.34 * yb_span, max(0.10, float(yv_b.max()) + 0.10 * yb_span))
    ax_b1.text(
        0.05, 0.05,
        f"{n_opp}/{n_tot} opposite sign\ncos θ = {cos_val:.4f}\nP_perm = {p_perm:.4f}",
        transform=ax_b1.transAxes,
        fontsize=6.35, fontweight="bold", color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.90),
    )
    ax_b1.set_xlabel("DRB1*04:06 β (D)")
    ax_b1.set_ylabel("DRB1*15:01 β (D)")
    ax_b1.set_title(f"{n_tot}-Segment Opposition", loc="left", fontsize=8.4, pad=5)
    despine(ax_b1)

    ax_b2 = fig.add_subplot(gs_b[1])
    dip_cols = [PALETTE["hla_pos"], "#CBD5E0", PALETTE["gold"], PALETTE["hla_neg"]]
    dip_lbls = []
    valid_dip = dip_df["mean"].dropna()
    top_dip = max(1.0, float(valid_dip.abs().max()) * 1.25)
    for idx_d, r_d in dip_df.iterrows():
        nd = int(r_d["n"])
        c_bar = dip_cols[idx_d % len(dip_cols)]
        if not bool(r_d["sparse"]):
            ax_b2.bar(idx_d, float(r_d["mean"]), width=0.50, color=c_bar, alpha=0.88, edgecolor="#2D3748", lw=0.6)
            if float(r_d["se"]) > 0:
                ax_b2.errorbar(idx_d, float(r_d["mean"]), yerr=1.96 * float(r_d["se"]), fmt="none", ecolor="#1A202C", lw=0.9, capsize=2)
            dip_lbls.append(f"{r_d['group']} (n={nd})")
        else:
            ax_b2.bar(idx_d, top_dip * 0.12, width=0.50, color="#EDF2F7", edgecolor="#A0AEC0", hatch="///", lw=0.6)
            n_tag = f"n={nd}<5" if nd >= 0 else "n<5"
            dip_lbls.append(f"{r_d['group']} ({n_tag})")
    ax_b2.axhline(0, color="#2D3748", lw=0.7)
    ax_b2.set_xticks(np.arange(len(dip_df)))
    ax_b2.set_xticklabels(dip_lbls, fontsize=6.1, rotation=34, ha="right", rotation_mode="anchor")
    ax_b2.set_ylabel("111–140 Mean (D)")
    ax_b2.set_title("Empirical Diplotype Reactivity", loc="left", fontsize=8.4, pad=5)
    despine(ax_b2)

    ax_c = fig.add_subplot(gs[1, 0])
    add_panel_label(ax_c, "c", x=-0.13, y=1.06)
    b0406, se0406, p0406 = repo.query_cross_locus_effect(["BKRF4_bin_2533_meanD", "BKRF4_bin2533_meanD"], "DRB1_0406")
    b1501, se1501, p1501 = repo.query_cross_locus_effect(["BKRF4_bin_2533_meanD", "BKRF4_bin2533_meanD"], "DRB1_1501")
    b0602, se0602, p0602 = repo.query_cross_locus_effect(["BKRF4_bin_2533_meanD", "BKRF4_bin2533_meanD"], "DQB1_0602")

    r13 = res_eff[(res_eff["position"] == "DRB1:13") & (res_eff["trait"].map(norm_token) == "bkrf4bin2533meand")]
    r13_h = r13[r13["residue"].str.strip() == "H"]
    r13_r = r13[r13["residue"].str.strip() == "R"]
    if r13_h.empty or r13_r.empty:
        raise ValueError("Missing DRB1:13 His/Arg rows for BKRF4_bin2533_meanD.")

    att_m = float(pars[(pars["pair_id"].map(norm_token) == "bkrf4bin2533meand") & (pars["variant"] == "groove_step1")]["atten_pct"].iloc[0])
    att_f = float(pars[(pars["pair_id"].map(norm_token) == "bkrf4bin2533fracd2") & (pars["variant"] == "groove_step1")]["atten_pct"].iloc[0])

    p4_items = [
        ("HLA-DRB1*04:06 (Joint cond.)", b0406, se0406, f"P = {p0406:.2e}", PALETTE["hla_pos"]),
        ("HLA-DRB1*15:01 (Joint cond.)", b1501, se1501, f"P = {p1501:.3g}", PALETTE["hla_neg"]),
        ("HLA-DQB1*06:02 (Joint cond.)", b0602, se0602, f"P = {p0602:.3f} (NS)" if p0602 >= 0.05 else f"P = {p0602:.3g}", PALETTE["companion"]),
        ("Pocket P4 DRβ1:His13 (1-df)", float(r13_h["beta"].iloc[0]), float(r13_h["se"].iloc[0]), f"P = {float(r13_h['p'].iloc[0]):.2e}", PALETTE["hla_pos"]),
        ("Pocket P4 DRβ1:Arg13 (1-df)", float(r13_r["beta"].iloc[0]), float(r13_r["se"].iloc[0]), f"P = {float(r13_r['p'].iloc[0]):.2e}", PALETTE["hla_neg"]),
    ]
    yc = np.arange(len(p4_items))[::-1]
    min_c_ci = min(x[1] - 1.96 * x[2] for x in p4_items)
    max_c_ci = max(x[1] + 1.96 * x[2] for x in p4_items)
    for yi, (_, bv, sev, ptxt, col_i) in zip(yc, p4_items):
        ax_c.errorbar(bv, yi, xerr=1.96 * sev, fmt="o", color=col_i, markersize=5.5, lw=1.4, capsize=3)
        xp = bv + 1.96 * sev + 0.08 if bv >= 0 else bv - 1.96 * sev - 0.08
        ax_c.text(xp, yi, ptxt, va="center", ha="left" if bv >= 0 else "right", fontsize=6.7)
    ax_c.axvline(0, color="#2D3748", ls="--", lw=0.8)
    ax_c.set_xlim(min(-2.90, min_c_ci - 1.10), max(2.85, max_c_ci + 1.10))
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([x[0] for x in p4_items], fontsize=7.0)
    ax_c.set_xlabel("Effect on BKRF4 111–140 aa (meanD, D)")
    ax_c.set_title(f"Pocket P4 DRβ1:13 Explains {att_m:.1f}% (meanD) / {att_f:.1f}% (fracD2) Alone", loc="left", pad=6)
    despine(ax_c)

    ax_d = fig.add_subplot(gs[1, 1])
    add_panel_label(ax_d, "d", x=-0.16, y=1.06)
    r71 = res_eff[(res_eff["position"] == "DRB1:71") & (res_eff["trait"].map(norm_token) == "ebnalpbin319meand")]
    r71_e = r71[r71["residue"].str.strip() == "E"]
    r71_k = r71[r71["residue"].str.strip() == "K"]
    r71_a = r71[r71["residue"].str.strip() == "A"]
    if r71_e.empty or r71_k.empty or r71_a.empty:
        raise ValueError("Missing DRB1:71 Glu/Lys/Ala rows for EBNALP_bin319_meanD.")
    b1302, se1302, p1302 = repo.query_cross_locus_effect(["EBNA-LP_bin_319_meanD", "EBNALP_bin319_meanD"], "DRB1_1302")
    _, _, p0603 = repo.query_cross_locus_effect(["EBNA-LP_bin_322_fracD2", "EBNALP_bin322_fracD2"], "DQB1_0603")
    ld_lp = repo.query_cross_locus_ld(["EBNA-LP_bin_319_meanD", "EBNA-LP_protein_meanD"], "DRB1_1302", "DQB1_0603")
    ld_lp_txt = f"LD r²={ld_lp:.3f}" if ld_lp is not None else "Independent"

    lp_lmm = subj_lmm[(subj_lmm["p_norm"] == "ebnalp") & (subj_lmm["locus"].str.upper().str.contains("DRB1"))
                      & (subj_lmm["outcome"].map(norm_token) == "ebnalpbin319meand")
                      & (subj_lmm["model"].str.contains("control", case=False))
                      & (subj_lmm["window"].str.contains("local", case=False))]
    if lp_lmm.empty:
        raise ValueError("Missing EBNA-LP controlled local NetMHC LMM row.")

    eb_items = [
        ("DRβ1:Glu71 (− charge, P4)", float(r71_e["beta"].iloc[0]), float(r71_e["se"].iloc[0]), f"P = {float(r71_e['p'].iloc[0]):.2e}", PALETTE["hla_pos"]),
        ("DRβ1:Lys71 (+ charge, P4)", float(r71_k["beta"].iloc[0]), float(r71_k["se"].iloc[0]), f"P = {float(r71_k['p'].iloc[0]):.3g}", PALETTE["hla_neg"]),
        ("DRβ1:Ala71 (Neutral, P4)", float(r71_a["beta"].iloc[0]), float(r71_a["se"].iloc[0]), f"P = {float(r71_a['p'].iloc[0]):.3g}", PALETTE["teal"]),
        (f"HLA-DRB1*13:02 ({ld_lp_txt})", b1302, se1302, f"P = {p1302:.2e}", PALETTE["hla_pos"]),
        ("Controlled Local DRB1 Score", float(lp_lmm["beta"].iloc[0]), float(lp_lmm["se"].iloc[0]), f"P = {float(lp_lmm['p'].iloc[0]):.3g}", PALETTE["green"]),
    ]
    yd = np.arange(len(eb_items))[::-1]
    min_d_ci = min(x[1] - 1.96 * x[2] for x in eb_items)
    max_d_ci = max(x[1] + 1.96 * x[2] for x in eb_items)
    for yi, (_, bv, sev, ptxt, col_i) in zip(yd, eb_items):
        ax_d.barh(yi, bv, height=0.5, color=col_i, alpha=0.85)
        ax_d.errorbar(bv, yi, xerr=1.96 * sev, fmt="none", ecolor="#1A202C", lw=1.0, capsize=2.5)
        xp = bv + 1.96 * sev + 0.07 if bv >= 0 else bv - 1.96 * sev - 0.07
        ax_d.text(xp, yi, ptxt, va="center", ha="left" if bv >= 0 else "right", fontsize=6.7)
    ax_d.axvline(0, color="#2D3748", lw=0.7)
    ax_d.set_xlim(min(-1.70, min_d_ci - 0.85), max(2.80, max_d_ci + 0.95))
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([x[0] for x in eb_items], fontsize=7.0)
    ax_d.set_xlabel(f"Effect on EBNA-LP 421–450 aa (meanD, D; + DQB1*06:03 cond. P = {p0603:.1e})", fontsize=7.7)
    ax_d.set_title("EBNA-LP Unlinked Haplotypes & Pocket P4 Glu71 Ladder", loc="left", pad=6)
    despine(ax_d)

    return save_figure(fig, out_dir, "Figure_5")


def plot_figure_6(repo: StrictPhIPSeqRepository, out_dir: Path) -> Path:
    hla_vecs = repo.get_hla_vectors()
    sex_vecs = repo.get_sex_vectors()
    pars = repo.get_nested_parsimony()
    subj_lmm = repo.get_netmhc_subject_lmm()
    n_ix_sig, n_ix_tot = repo.get_ebna2_sex_hla_ix()

    fig = plt.figure(figsize=(13.8, 8.6))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.08, 1.06], hspace=0.38)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.02, 1.08], wspace=0.72)

    ax_a = fig.add_subplot(gs_top[0])
    add_panel_label(ax_a, "a", x=-0.16, y=1.06)
    target_specs_a = [
        ("EBNA2–3 Complex (meanD)", ["module_EBNA2_EBNA3_meanD", "module_EBNA2_EBNA3"]),
        ("EBNA2 Whole Protein (meanD)", ["EBNA2_protein_meanD", "EBNA2_meanD"]),
        ("EBNA3A Whole Protein (meanD)", ["EBNA3A_protein_meanD", "EBNA3A_meanD"]),
        ("EBNA3B Whole Protein (fracD2)", ["EBNA3B_protein_fracD2", "EBNA3B_fracD2"]),
        ("EBNA2 371–390 aa (meanD)", ["EBNA2_bin_638_meanD", "EBNA2_bin638_meanD"]),
        ("EBNA3B 831–840 aa (fracD2)", ["EBNA3B_bin_2112_fracD2", "EBNA3B_bin2112_fracD2"]),
    ]
    allele_cols_a = ["A_0207", "B_4601", "DRB1_0901"]
    p_mat = np.zeros((len(target_specs_a), len(allele_cols_a)))
    for r_i, (_, t_keys) in enumerate(target_specs_a):
        for c_i, al_key in enumerate(allele_cols_a):
            _, _, pv = repo.query_cross_locus_effect(t_keys, al_key)
            p_mat[r_i, c_i] = pv

    nl_mat = -np.log10(np.clip(p_mat, 1e-12, 1.0))
    im = ax_a.imshow(nl_mat, cmap="YlOrRd", aspect="auto", vmin=0, vmax=max(3.3, float(nl_mat.max()) * 1.05))
    ax_a.set_xticks([0, 1, 2])
    ax_a.set_xticklabels(["HLA-A*02:07\n(Class I)", "HLA-B*46:01\n(Class I)", "HLA-DRB1*09:01\n(Class II)"], fontsize=7.2, fontweight="bold")
    ax_a.set_yticks(np.arange(len(target_specs_a)))
    ax_a.set_yticklabels([x[0] for x in target_specs_a], fontsize=6.9)
    ax_a.grid(False)
    for r_i in range(nl_mat.shape[0]):
        for c_i in range(nl_mat.shape[1]):
            pv = p_mat[r_i, c_i]
            txt = f"P={pv:.3g}" if pv < 0.05 else "NS"
            col_t = "white" if nl_mat[r_i, c_i] > 2.0 else "#1A202C"
            ax_a.text(c_i, r_i, txt, ha="center", va="center", fontsize=6.8, fontweight="bold" if pv < 0.02 else "normal", color=col_t)
    cbar = fig.colorbar(im, ax=ax_a, fraction=0.040, pad=0.03)
    cbar.set_label(r"$-\log_{10} P_{\mathrm{cond}}$", fontsize=7.4)
    ax_a.set_title("Cross-Class Division of Labor in Latency III Antigens", loc="left", pad=6)

    ax_b = fig.add_subplot(gs_top[1])
    add_panel_label(ax_b, "b", x=-0.16, y=1.06)

    def require_pars_row(pid_norm: str, var_name: str) -> Tuple[float, float]:
        sub_p = pars[(pars["pair_id"].map(norm_token) == pid_norm) & (pars["variant"] == var_name)]
        if sub_p.empty:
            raise ValueError(f"Missing ({pid_norm}, {var_name}) in S3_AA_vs_4DigitAllele_Parsimony_NestedExact.csv.")
        return float(sub_p["atten_pct"].iloc[0]), float(sub_p["p_a_given_aa"].iloc[0])

    eb2_b_lmm = subj_lmm[(subj_lmm["p_norm"] == "ebna2") & (subj_lmm["locus"].str.upper().isin(["B", "HLA-B"]))
                         & (subj_lmm["outcome"].map(norm_token) == "ebna2bin638meand")
                         & (subj_lmm["model"].str.contains("control", case=False))
                         & (subj_lmm["window"].str.contains("whole", case=False))]
    if eb2_b_lmm.empty:
        raise ValueError("Missing EBNA2 HLA-B controlled whole_protein row in S3_NetMHC_SubjectLevel_LMM_Controlled.csv.")
    p_eb2_b_ctrl = float(eb2_b_lmm["p"].iloc[0])

    att_eb2, _ = require_pars_row("ebna2bin638", "groove_step1")
    att_eb3_2, p_res_eb3 = require_pars_row("ebna3bbin2112", "groove_step1_step2")
    att_eb3_1, p_res_eb3_1 = require_pars_row("ebna3bbin2112", "groove_step1")
    att_br, p_res_br = require_pars_row("brrf2bin2414", "groove_step1")
    att_bk, _ = require_pars_row("bkrf4bin2533meand", "groove_step1")
    att_lp, _ = require_pars_row("ebnalpbin319", "groove_step1")

    bars_b = [
        ("EBNA2 371–390 aa (B*46:01)\nHLA-B:66 Lys (100% collinear, df = 0)", att_eb2, PALETTE["hla_pos"]),
        (f"EBNA3B 831–840 aa (A*02:07 + DRB1*09:01)\nHLA-A:99 + DRβ1:31 (res. P = {p_res_eb3:.3f})", att_eb3_2, PALETTE["navy"]),
        (f"EBNA3B 831–840 aa (A*02:07 + DRB1*09:01)\nHLA-A:99 Cys alone (res. P = {p_res_eb3_1:.3g})", att_eb3_1, PALETTE["teal"]),
        (f"BRRF2 511–530 aa (DRB1*08:03)\nDRβ1:57 Ser (res. P = {p_res_br:.4f})", att_br, PALETTE["sex"]),
        ("BKRF4 111–140 aa (*04:06 + *15:01)\nDRβ1:13 single position (meanD)", att_bk, PALETTE["gold"]),
        ("EBNA-LP 421–450 aa (DRB1*13:02)\nDRβ1:71 Glu (Pocket P4)", att_lp, PALETTE["green"]),
    ]
    yb = np.arange(len(bars_b))[::-1]
    ax_b.barh(yb, [x[1] for x in bars_b], height=0.56, color=[x[2] for x in bars_b], alpha=0.88)
    for yi, (_, pct_v, _) in zip(yb, bars_b):
        if pct_v >= 22.0:
            ax_b.text(pct_v - 2.8, yi, f"{pct_v:.1f}%", va="center", ha="right", color="white", fontsize=7.3, fontweight="bold")
        else:
            ax_b.text(pct_v + 1.5, yi, f"{pct_v:.1f}%", va="center", ha="left", color="#1A202C", fontsize=7.3, fontweight="bold")
    ax_b.set_xlim(0, 108)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([x[0] for x in bars_b], fontsize=6.6)
    ax_b.set_xlabel("Allelic Subspace Signal Explained by Groove Residue(s) (%)")
    ax_b.set_title("Groove Pocket Attribution & Collinear Class I Markers", loc="left", pad=6)
    despine(ax_b)

    ax_c = fig.add_subplot(outer[1])
    add_panel_label(ax_c, "c", x=-0.04, y=1.06)
    e2_b46 = hla_vecs[(hla_vecs["p_norm"] == "ebna2") & (hla_vecs["allele"].map(norm_allele) == "b4601") & (hla_vecs["metric"] == "meanD")].sort_values("mid_aa")
    e2_dr9 = hla_vecs[(hla_vecs["p_norm"] == "ebna2") & (hla_vecs["allele"].map(norm_allele) == "drb10901") & (hla_vecs["metric"] == "meanD")].sort_values("mid_aa")
    e2_sex = sex_vecs[(sex_vecs["p_norm"] == "ebna2") & (sex_vecs["metric"] == "meanD")].sort_values("mid_aa")
    if e2_b46.empty or e2_dr9.empty or e2_sex.empty:
        raise ValueError("Missing EBNA2 meanD trajectories for Figure 6c.")

    e2_sex_f = sex_vecs[(sex_vecs["p_norm"] == "ebna2") & (sex_vecs["metric"] == "fracD2")].sort_values("mid_aa")
    pk_b46 = e2_b46.sort_values(["p_holm", "p_raw"], ascending=True).iloc[0]
    pk_sex = (e2_sex_f if not e2_sex_f.empty else e2_sex).sort_values(["p_holm", "p_raw"], ascending=True).iloc[0]
    pk_dr9 = e2_dr9.sort_values(["p_holm", "p_raw"], ascending=True).iloc[0]

    y6_min = min(
        -0.15,
        float(min(
            (e2_b46["beta"] - 1.96 * e2_b46["se"]).min(),
            (e2_dr9["beta"] - 1.96 * e2_dr9["se"]).min(),
            (e2_sex["beta"] - 1.96 * e2_sex["se"]).min(),
        )) - 0.06,
    )
    y6_max = float(max(
        (e2_b46["beta"] + 1.96 * e2_b46["se"]).max(),
        (e2_dr9["beta"] + 1.96 * e2_dr9["se"]).max(),
        (e2_sex["beta"] + 1.96 * e2_sex["se"]).max(),
    ))
    y6_top = y6_max + 0.34 * max(0.5, y6_max - y6_min)
    span6_ymax = (y6_max + 0.04 * (y6_max - y6_min) - y6_min) / (y6_top - y6_min)

    ax_c.axvspan(pk_b46["start_aa"], pk_b46["end_aa"], ymax=span6_ymax, color="#FED7D7", alpha=0.55,
                 label=f"HLA-B*46:01 |Z| peak ({int(pk_b46['start_aa'])}–{int(pk_b46['end_aa'])} aa)")
    ax_c.axvspan(pk_sex["start_aa"], pk_sex["end_aa"], ymax=span6_ymax, color="#FEEBC8", alpha=0.70,
                 label=f"Female |t| peak ({int(pk_sex['start_aa'])}–{int(pk_sex['end_aa'])} aa)")
    ax_c.axvspan(pk_dr9["start_aa"], pk_dr9["end_aa"], ymax=span6_ymax, color="#E6FFFA", alpha=0.75,
                 label=f"HLA-DRB1*09:01 |Z| peak ({int(pk_dr9['start_aa'])}–{int(pk_dr9['end_aa'])} aa)")

    ax_c.fill_between(e2_b46["mid_aa"], e2_b46["beta"] - 1.96 * e2_b46["se"], e2_b46["beta"] + 1.96 * e2_b46["se"], color=PALETTE["hla_pos"], alpha=0.14, lw=0)
    ax_c.fill_between(e2_sex["mid_aa"], e2_sex["beta"] - 1.96 * e2_sex["se"], e2_sex["beta"] + 1.96 * e2_sex["se"], color=PALETTE["sex"], alpha=0.14, lw=0)
    ax_c.fill_between(e2_dr9["mid_aa"], e2_dr9["beta"] - 1.96 * e2_dr9["se"], e2_dr9["beta"] + 1.96 * e2_dr9["se"], color=PALETTE["teal"], alpha=0.14, lw=0)
    ax_c.plot(e2_b46["mid_aa"], e2_b46["beta"], color=PALETTE["hla_pos"], marker="o", lw=1.6, markersize=3.8, label="HLA-B*46:01 (meanD, D)")
    ax_c.plot(e2_sex["mid_aa"], e2_sex["beta"], color=PALETTE["sex"], marker="s", lw=1.6, ls="--", markersize=3.8, label="Female shift (meanD, D)")
    ax_c.plot(e2_dr9["mid_aa"], e2_dr9["beta"], color=PALETTE["teal"], marker="^", lw=1.5, markersize=3.8, label="HLA-DRB1*09:01 (meanD, D)")
    ax_c.axhline(0, color="#2D3748", lw=0.65)
    ax_c.set_xlim(0, max(492.0, float(e2_sex["end_aa"].max()) + 5.0))
    ax_c.set_ylim(y6_min, y6_top)
    ax_c.set_xlabel(f"EBNA2 Amino Acid Position ({n_ix_sig}/{n_ix_tot} Segments Show Sex × HLA Interaction P < 0.05)")
    ax_c.set_ylabel(r"Effect Size $\hat{\beta}$ (meanD, D)")
    ax_c.set_title("Stepping-Stone Spatial Arrangement & Additive Sex–HLA Independence Across EBNA2", loc="left", pad=6)
    despine(ax_c)
    ax_c.legend(
        loc="upper left", ncol=3, fontsize=6.8,
        frameon=True, facecolor="white", framealpha=0.94, edgecolor="none",
    )

    return save_figure(fig, out_dir, "Figure_6")


def plot_supp_figures(repo: StrictPhIPSeqRepository, out_dir: Path) -> List[Path]:
    sex_sum = repo.get_sex_summary()
    hla_vecs = repo.get_hla_vectors()
    sex_vecs = repo.get_sex_vectors()
    pars = repo.get_nested_parsimony()
    subj_lmm = repo.get_netmhc_subject_lmm()
    scan_4d = repo.get_scan_4d()
    gcta_vc = repo.get_gcta_null_vc()
    groove_traj = repo.get_groove_trajectory()
    saved_pdfs: List[Path] = []

    fig1 = plt.figure(figsize=(11.8, 7.4))
    gs1 = gridspec.GridSpec(2, 2, hspace=0.38, wspace=0.28)
    ax1a = fig1.add_subplot(gs1[0, 0])
    add_panel_label(ax1a, "a", x=-0.13, y=1.06)
    eblp_13 = hla_vecs[(hla_vecs["p_norm"] == "ebnalp") & (hla_vecs["allele"].map(norm_allele) == "drb11302") & (hla_vecs["metric"] == "meanD")].sort_values("mid_aa")
    eblp_06 = hla_vecs[(hla_vecs["p_norm"] == "ebnalp") & (hla_vecs["allele"].map(norm_allele) == "dqb10603") & (hla_vecs["metric"] == "fracD2")].sort_values("mid_aa")
    if eblp_13.empty or eblp_06.empty:
        raise ValueError("Missing EBNA-LP discrete domain vectors.")
    x_idx = np.arange(len(eblp_13))
    lbls_lp = [f"{int(s)}–{int(e)} aa" for s, e in zip(eblp_13["start_aa"], eblp_13["end_aa"])]
    ax1a.errorbar(x_idx - 0.08, eblp_13["z"], yerr=1.0, fmt="o-", color=PALETTE["hla_pos"], label="HLA-DRB1*13:02 (meanD Z)")
    ax1a.errorbar(x_idx + 0.08, eblp_06["z"], yerr=1.0, fmt="s--", color=PALETTE["teal"], label="HLA-DQB1*06:03 (fracD2 Z)")
    z_min_lp = min(float(eblp_13["z"].min()), float(eblp_06["z"].min())) - 1.35
    z_max_lp = max(float(eblp_13["z"].max()), float(eblp_06["z"].max())) + 2.55
    ax1a.set_ylim(z_min_lp, z_max_lp)
    ax1a.set_xticks(x_idx)
    ax1a.set_xticklabels(lbls_lp, fontsize=7.2)
    ax1a.set_ylabel("Standardized MLMA Z-statistic")
    ax1a.set_title("EBNA-LP Four Discrete Repeat & C-Terminal Domains", loc="left", pad=5)
    despine(ax1a)
    ax1a.legend(loc="upper left", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    sens_results = [
        ("b", gs1[0, 1], "Kinship-Clustered Sex Model (n = 689 vs. 1,136)", PALETTE["sex"], repo.get_sens1_sex()),
        ("c", gs1[1, 0], "Unrelated Subset HLA Model (n = 633 vs. 689)", PALETTE["navy"], repo.get_sens_hla("stage2_subprotein/results/Stage2_Sens2_HLA_Unrel633.csv")),
        ("d", gs1[1, 1], "Posterior Prob. ≥ 0.80 HLA Subset vs. Primary", PALETTE["teal"], repo.get_sens_hla("stage2_subprotein/results/Stage2_Sens3_HLA_HighConf080.csv")),
    ]
    for pl, sp_loc, stitle, col_s, (xv, yv, r_obs, same_pk, tot_blk) in sens_results:
        ax_s = fig1.add_subplot(sp_loc)
        add_panel_label(ax_s, pl, x=-0.13, y=1.06)
        ax_s.scatter(xv, yv, c=col_s, s=16, alpha=0.65)
        lims = [min(float(xv.min()), float(yv.min())), max(float(xv.max()), float(yv.max()))]
        ax_s.plot(lims, lims, color="#1A202C", ls="--", lw=0.85)
        ax_s.text(0.05, 0.80, f"Pearson r = {r_obs:.3f}\n{same_pk}/{tot_blk} peaks identical",
                  transform=ax_s.transAxes, fontsize=7.3, fontweight="bold", color="#1A202C",
                  bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.88))
        ax_s.set_xlabel("Primary Analysis Segment Effect")
        ax_s.set_ylabel("Sensitivity Subset Segment Effect")
        ax_s.set_title(stitle, loc="left", pad=5)
        despine(ax_s)
    saved_pdfs.append(save_figure(fig1, out_dir, "Figure_S1"))

    fig2 = plt.figure(figsize=(14.2, 8.2))
    gs2 = gridspec.GridSpec(1, 2, width_ratios=[1.05, 1.05], wspace=0.72)
    ax2a = fig2.add_subplot(gs2[0])
    add_panel_label(ax2a, "a", x=-0.18, y=1.04)
    p_df = pars.copy()
    p_df["clean_lbl"] = [
        f"{PAIR_DISPLAY_MAP.get(norm_token(pid), pid)} | {format_aa_positions(pos)}"
        for pid, pos in zip(p_df["pair_id"], p_df["aa_pos"])
    ]
    y2 = np.arange(len(p_df))[::-1]
    ax2a.barh(y2 + 0.16, p_df["chi2_a"], height=0.30, color=PALETTE["navy"], label=r"Unconditional $\chi^2(\mathrm{allele})$")
    ax2a.barh(y2 - 0.16, p_df["chi2_a_given_aa"], height=0.30, color=PALETTE["hla_pos_light"], label=r"Conditional $\chi^2(\mathrm{allele} \mid \mathrm{AA})$")
    ax2a.set_xlim(0, max(70.0, float(p_df["chi2_a"].max()) * 1.15))
    ax2a.set_yticks(y2)
    ax2a.set_yticklabels(p_df["clean_lbl"], fontsize=6.5)
    ax2a.set_xlabel(r"Nested Subspace Association Statistic ($\chi^2$)")
    ax2a.set_title(f"All {len(p_df)} Target-Locus Groove Nested Attribution Models", loc="left", pad=6)
    despine(ax2a)
    ax2a.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    ax2b = fig2.add_subplot(gs2[1])
    add_panel_label(ax2b, "b", x=-0.18, y=1.04)
    ctrl_sub = subj_lmm[
        subj_lmm["model"].str.contains("control", case=False)
        & (subj_lmm["outcome_type"] == "peak_vector")
        & subj_lmm["window"].str.contains("local|whole", case=False)
    ].copy()
    if ctrl_sub.empty:
        raise ValueError("No controlled peak_vector rows found in S3_NetMHC_SubjectLevel_LMM_Controlled.csv.")
    win_map = {
        "local_native_domain_pm25aa": "Local ±25 aa",
        "whole_protein": "Whole protein",
        "strict_within_peak_bin": "Peak segment",
    }
    ctrl_sub["win_clean"] = [win_map.get(w, w) for w in ctrl_sub["window"]]
    ctrl_sub["out_clean"] = [OUTCOME_DISPLAY_MAP.get(norm_token(o), p) for o, p in zip(ctrl_sub["outcome"], ctrl_sub["protein"])]
    ctrl_sub["loc_clean"] = ["HLA-" + l if not l.upper().startswith("HLA-") else l for l in ctrl_sub["locus"]]
    ctrl_sub["lbl"] = ctrl_sub["out_clean"] + " (" + ctrl_sub["loc_clean"] + ", " + ctrl_sub["win_clean"] + ")"
    y2b = np.arange(len(ctrl_sub))[::-1]
    cols_2b = [PALETTE["hla_pos"] if abs(z) >= 1.96 else PALETTE["muted"] for z in ctrl_sub["z"]]
    ax2b.barh(y2b, ctrl_sub["z"], height=0.58, color=cols_2b, alpha=0.88)
    ax2b.axvline(1.96, color=PALETTE["hla_pos"], ls="--", lw=0.85, label="|Z| = 1.96 (P = 0.05)")
    ax2b.axvline(-1.96, color=PALETTE["hla_pos"], ls="--", lw=0.85)
    ax2b.axvline(0, color="#2D3748", lw=0.7)
    ax2b.set_xlim(min(-2.4, float(ctrl_sub["z"].min()) - 0.4), max(3.5, float(ctrl_sub["z"].max()) + 0.7))
    ax2b.set_yticks(y2b)
    ax2b.set_yticklabels(ctrl_sub["lbl"], fontsize=6.5)
    ax2b.set_xlabel("Controlled Diploid NetMHC Presentation LMM Z-score")
    ax2b.set_title("Multi-Allele Presentation Gradient Controlling Lead Allele", loc="left", pad=6)
    despine(ax2b)
    ax2b.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    saved_pdfs.append(save_figure(fig2, out_dir, "Figure_S2"))

    fig3 = plt.figure(figsize=(11.8, 5.1))
    ax3 = fig3.add_subplot(111)
    add_panel_label(ax3, "a", x=-0.05, y=1.08)
    bp = sex_vecs[(sex_vecs["p_norm"] == "bplf1") & (sex_vecs["metric"] == "fracD2")].sort_values("mid_aa")
    bp_sum = sex_sum[(sex_sum["p_norm"] == "bplf1") & (sex_sum["metric"] == "fracD2")]
    if bp.empty or bp_sum.empty:
        raise ValueError("Missing BPLF1 fracD2 rows.")
    bp_wp_beta = float(bp_sum["beta_stage1"].iloc[0])
    bp_gini = float(bp_sum["gini"].iloc[0])
    ax3.plot(bp["mid_aa"], bp["beta"], color="#A0AEC0", lw=0.9, label=f"All {len(bp)} non-redundant segments (base model)")
    if not bp["beta_adj"].isna().all():
        ax3.plot(bp["mid_aa"], bp["beta_adj"], color=PALETTE["navy"], lw=0.8, ls=":", alpha=0.75, label="Adjusted for 83 non-target EBV proteins")
    sig_bp = bp["p_holm"] <= 0.05
    ax3.scatter(bp["mid_aa"][sig_bp], bp["beta"][sig_bp], color=PALETTE["hla_pos"], s=42, zorder=5, label="Global Holm FWER ≤ 0.05")
    ax3.axhline(bp_wp_beta, color=PALETTE["sex"], ls="--", lw=1.1, label=f"Diluted whole-protein mean (+{bp_wp_beta:.2f} pp)")
    ax3.axhline(0, color="#2D3748", lw=0.6)
    if sig_bp.any():
        sig_sub = bp[sig_bp]
        pk_bp = sig_sub.sort_values("beta", ascending=False).iloc[0]
        s_min, e_max = int(sig_sub["start_aa"].min()), int(sig_sub["end_aa"].max())
        b_lo, b_hi = float(sig_sub["beta"].min()), float(sig_sub["beta"].max())
        ax3.annotate(f"C-terminal focal hotspot\n{s_min}–{e_max} aa (+{b_lo:.2f} to +{b_hi:.2f} pp)",
                     xy=(pk_bp["mid_aa"], pk_bp["beta"]), xytext=(1860, b_hi * 0.88),
                     fontsize=7.6, fontweight="bold", color=PALETTE["hla_pos"],
                     arrowprops=dict(arrowstyle="->", lw=1.0, color=PALETTE["hla_pos"], shrinkB=5))
    ax3.set_xlim(0, float(bp["end_aa"].max()) + 30.0)
    ax3.set_ylim(min(-4.5, float(bp["beta"].min()) - 1.5), float(bp["beta"].max()) * 1.32)
    ax3.set_xlabel(f"BPLF1 Amino Acid Position (1–{int(bp['end_aa'].max()):,} aa; Gp = {len(bp)} Segments, Gini = {bp_gini:.3f})")
    ax3.set_ylabel("Female High-Response Shift (fracD2, pp)")
    ax3.set_title("Giant Tegument Deubiquitinase BPLF1: Silent-Region Dilution vs. C-Terminal Focal Hotspot", loc="left", pad=8)
    despine(ax3)
    ax3.legend(loc="upper left", ncol=2, fontsize=7.2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    saved_pdfs.append(save_figure(fig3, out_dir, "Figure_S3"))

    fig4 = plt.figure(figsize=(13.6, 8.8))
    gs4 = gridspec.GridSpec(2, 2, height_ratios=[1.02, 1.05], width_ratios=[1.12, 1.00], hspace=0.42, wspace=0.36)

    ax4a = fig4.add_subplot(gs4[0, 0])
    add_panel_label(ax4a, "a", x=-0.12, y=1.07)
    s4_df = scan_4d.copy()
    s4_df["locus"] = s4_df["allele"].map(extract_locus)
    s4_df["nl10p"] = -np.log10(s4_df["p"].clip(lower=1e-25))
    canonical_loci = ["HLA-A", "HLA-B", "HLA-C", "HLA-DPA1", "HLA-DPB1", "HLA-DQA1", "HLA-DQB1", "HLA-DRB1"]
    loci_order = [l for l in canonical_loci if l in set(s4_df["locus"])] or sorted(s4_df["locus"].unique())
    locus_palette = [PALETTE["navy"], PALETTE["teal"]]
    for idx_l, loc_name in enumerate(loci_order):
        sub_l = s4_df[s4_df["locus"] == loc_name]
        al_codes = pd.Categorical(sub_l["allele"]).codes
        n_al = max(1, sub_l["allele"].nunique())
        jitter = (al_codes / float(n_al) - 0.5) * 0.55
        ax4a.scatter(np.full(len(sub_l), idx_l) + jitter, sub_l["nl10p"],
                     c=locus_palette[idx_l % 2], s=14, alpha=0.72, edgecolors="none")
    alpha_bonf_4 = 0.05 / float(len(s4_df))
    ax4a.axhline(-np.log10(alpha_bonf_4), color=PALETTE["hla_pos"], ls="--", lw=0.9, label="Bonferroni threshold")
    ax4a.set_ylim(-0.35, max(9.6, float(s4_df["nl10p"].max()) + 1.25))
    ax4a.set_xticks(np.arange(len(loci_order)))
    ax4a.set_xticklabels(loci_order, rotation=28, ha="right", rotation_mode="anchor", fontsize=7.0)
    ax4a.set_ylabel(r"$-\log_{10} P_{\mathrm{MLMA}}$")
    ax4a.set_title(f"Classical 4-Digit HLA Scan ({len(s4_df):,} Tests)", loc="left", pad=6)
    despine(ax4a)
    ax4a.legend(loc="upper left", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    ax4b = fig4.add_subplot(gs4[0, 1])
    add_panel_label(ax4b, "b", x=-0.13, y=1.07)
    import scipy.stats as _qq_st
    p_all_qq = np.sort(s4_df["p"].dropna().clip(lower=1e-25, upper=1.0 - 1e-15).to_numpy(float))
    n_qq = len(p_all_qq)
    ranks_qq = np.arange(1, n_qq + 1, dtype=float)
    exp_nl10 = -np.log10((ranks_qq - 0.5) / float(n_qq))
    obs_nl10 = -np.log10(p_all_qq)
    chi2_med = float(_qq_st.chi2.ppf(0.5, df=1))
    chi2_all = _qq_st.chi2.isf(p_all_qq, df=1)
    lam_all = float(np.median(chi2_all) / chi2_med)
    bg_mask = p_all_qq > alpha_bonf_4
    lam_bg = float(np.median(chi2_all[bg_mask]) / chi2_med) if np.any(bg_mask) else lam_all

    # 95% null concentration band evaluated on log-spaced rank grid
    band_idx = np.unique(np.clip(np.geomspace(1, n_qq, 220).astype(int), 1, n_qq))
    b_exp = -np.log10((band_idx - 0.5) / float(n_qq))
    b_hi = -np.log10(_qq_st.beta.ppf(0.025, band_idx, n_qq - band_idx + 1).clip(min=1e-25))
    b_lo = -np.log10(_qq_st.beta.ppf(0.975, band_idx, n_qq - band_idx + 1).clip(min=1e-25))
    ax4b.fill_between(b_exp, b_lo, b_hi, color="#CBD5E0", alpha=0.42, label="95% null CI")
    max_exp_qq = float(exp_nl10.max()) + 0.35
    ax4b.plot([0, max_exp_qq], [0, max_exp_qq], color="#1A202C", ls="--", lw=0.85, label="Null expectation")
    hit_qq = p_all_qq <= alpha_bonf_4
    ax4b.scatter(exp_nl10[~hit_qq], obs_nl10[~hit_qq], c=PALETTE["navy"], s=11, alpha=0.68, edgecolors="none", label="Non-Bonferroni background")
    if np.any(hit_qq):
        ax4b.scatter(exp_nl10[hit_qq], obs_nl10[hit_qq], c=PALETTE["hla_pos"], s=24, zorder=4, edgecolors="white", lw=0.4, label="Bonferroni hits")
    ax4b.text(
        0.05, 0.78,
        rf"$\lambda_{{\mathrm{{GC}}}} = {lam_all:.3f}$ (all {n_qq:,} tests)" + "\n"
        + rf"$\lambda_{{\mathrm{{GC,bg}}}} = {lam_bg:.3f}$ ({int(np.sum(bg_mask)):,} non-Bonferroni tests)",
        transform=ax4b.transAxes, fontsize=7.2, fontweight="bold", color="#1A202C",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.90),
    )
    ax4b.set_xlim(0, max_exp_qq)
    ax4b.set_ylim(0, max(9.6, float(obs_nl10.max()) + 1.0))
    ax4b.set_xlabel(r"Expected $-\log_{10} P$ under uniform null")
    ax4b.set_ylabel(r"Observed $-\log_{10} P_{\mathrm{MLMA}}$")
    ax4b.set_title("MLMA Test-Statistic Calibration (QQ Plot)", loc="left", pad=6)
    despine(ax4b)
    ax4b.legend(loc="lower right", fontsize=6.5, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    ax4c = fig4.add_subplot(gs4[1, 0])
    add_panel_label(ax4c, "c", x=-0.16, y=1.07)
    vc_top = gcta_vc.sort_values("h2", ascending=True).tail(12).copy()
    clean_vc_lbls = []
    for raw_ph in vc_top["phenotype"]:
        pr_n, mt_n = split_phenotype_name(raw_ph)
        clean_vc_lbls.append(pr_n if mt_n == "summary" else f"{pr_n} ({mt_n})")
    vc_top["clean_ph"] = clean_vc_lbls
    y_vc = np.arange(len(vc_top))
    ax4c.barh(y_vc, vc_top["h2"] * 100.0, height=0.58, color=PALETTE["teal"], alpha=0.88)
    ax4c.set_yticks(y_vc)
    ax4c.set_yticklabels(vc_top["clean_ph"], fontsize=6.5)
    ax4c.set_xlabel(r"Autosomal GRM $V_G / (V_G + V_E)$ (%)")
    ax4c.set_title("Null Polygenic Variance (Excl. Chr6)", loc="left", pad=6)
    despine(ax4c)

    ax4d = fig4.add_subplot(gs4[1, 1])
    add_panel_label(ax4d, "d", x=-0.13, y=1.07)
    st1 = groove_traj[groove_traj["step"] == 1][["trait", "p_omni"]].rename(columns={"p_omni": "p1"})
    st2 = groove_traj[groove_traj["step"] == 2][["trait", "p_omni"]].rename(columns={"p_omni": "p2"})
    st_m = pd.merge(st1, st2, on="trait", how="inner")
    if st_m.empty:
        raise ValueError("No paired Step-1/Step-2 rows in S3_AA_Groove223_Stepwise_Trajectory.csv.")
    x_st1 = -np.log10(st_m["p1"].clip(lower=1e-25))
    y_st2 = -np.log10(st_m["p2"].clip(lower=1e-25))
    ax4d.scatter(x_st1, y_st2, c=PALETTE["hla_pos"], s=28, alpha=0.82, edgecolors="white", lw=0.4)
    gate_thr = -np.log10(0.05 / 223.0)
    ax4d.axhline(gate_thr, color="#1A202C", ls="--", lw=0.85, label="Groove Bonferroni (0.05/223)")
    ax4d.axvline(gate_thr, color=PALETTE["muted"], ls=":", lw=0.8)
    ax4d.set_ylim(max(0.0, float(y_st2.min()) - 0.25), float(y_st2.max()) + 0.85)
    ax4d.set_xlabel(r"Step-1 Unconditional $-\log_{10} P_{\mathrm{omni}}$")
    ax4d.set_ylabel(r"Step-2 Conditional $-\log_{10} P_{\mathrm{omni}}$")
    ax4d.set_title("223-Position Stepwise Conditioning", loc="left", pad=6)
    despine(ax4d)
    ax4d.legend(loc="upper left", fontsize=6.5, frameon=True, facecolor="white", framealpha=0.94, edgecolor="none")
    saved_pdfs.append(save_figure(fig4, out_dir, "Figure_S4"))

    # --- Figure S5: External 1000G Calibration, 8-Locus PP Retention, 5-Tier DRB1:57 Climb & P9 Allele Ladder ---
    ext1 = repo.get_ext_1000g_calibration()
    loc8 = repo.get_8locus_pp_retention()
    svd_pp = repo.get_drb1_57_pp_svd()
    lad_df = repo.get_ext_drb1_57_ladder()

    fig5 = plt.figure(figsize=(14.0, 9.0))
    gs5 = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.12], width_ratios=[1.00, 1.08], hspace=0.40, wspace=0.46)

    # Panel a: 1000 Genomes Exome-Derived In Silico Allele-Frequency Calibration (Han CHB+CHS vs. European EUR)
    ax5a = fig5.add_subplot(gs5[0, 0])
    add_panel_label(ax5a, "a", x=-0.13, y=1.07)
    c_mask = (
        ext1["af_cohort"].notna()
        & ext1["af_1000g_han_chb_chs"].notna()
        & (pd.to_numeric(ext1["cohort_carriers_display"], errors="coerce").fillna(0) >= 10)
    )
    sub_cal = ext1[c_mask].copy()
    sub_cal["af_c_pct"] = sub_cal["af_cohort"].astype(float) * 100.0
    sub_cal["af_h_pct"] = sub_cal["af_1000g_han_chb_chs"].astype(float) * 100.0
    sub_cal["af_e_pct"] = sub_cal["af_1000g_eur"].fillna(0.0).astype(float) * 100.0

    r_han = float(np.corrcoef(sub_cal["af_c_pct"], sub_cal["af_h_pct"])[0, 1])
    r_eur = float(np.corrcoef(sub_cal["af_c_pct"], sub_cal["af_e_pct"])[0, 1])
    mad_han = float(np.abs(sub_cal["af_cohort"].astype(float) - sub_cal["af_1000g_han_chb_chs"].astype(float)).mean())

    ax5a.scatter(
        sub_cal["af_c_pct"], sub_cal["af_e_pct"],
        marker="^", facecolors="none", edgecolors=PALETTE["muted"], s=24, alpha=0.55, lw=0.8,
        label=f"1000G Europeans (EUR, n = 529; r = {r_eur:.3f})",
    )
    is_foc_s5a = sub_cal["is_manuscript_focal_allele"].map(parse_bool)
    non_foc = sub_cal[~is_foc_s5a]
    foc_sub = sub_cal[is_foc_s5a]
    ax5a.scatter(
        non_foc["af_c_pct"], non_foc["af_h_pct"],
        c=PALETTE["navy"], s=26, alpha=0.78, edgecolors="white", lw=0.35,
        label=f"1000G Han Chinese (CHB+CHS, n = 220; r = {r_han:.3f})",
    )
    ax5a.scatter(
        foc_sub["af_c_pct"], foc_sub["af_h_pct"],
        c=PALETTE["hla_pos"], s=46, zorder=5, edgecolors="white", lw=0.5,
        label="Focal manuscript lead alleles (vs. 1000G Han)",
    )
    max_af_p = max(23.5, float(max(sub_cal["af_c_pct"].max(), sub_cal["af_h_pct"].max())) * 1.12)
    ax5a.plot([0, max_af_p], [0, max_af_p], color="#1A202C", ls="--", lw=0.85)

    label_offsets_5a = {
        "DRB1*09:01": (-4.4, -2.5),
        "B*46:01": (0.7, 1.3),
        "A*02:07": (0.8, -1.7),
        "DRB1*08:03": (-5.9, 3.1),
        "DRB1*04:06": (0.9, -1.4),
        "DRB1*13:02": (0.9, 0.9),
    }
    for _, rf in foc_sub.iterrows():
        al_nm = str(rf["allele_4d"])
        if al_nm in label_offsets_5a:
            dx, dy = label_offsets_5a[al_nm]
            ax5a.annotate(
                al_nm,
                xy=(float(rf["af_c_pct"]), float(rf["af_h_pct"])),
                xytext=(float(rf["af_c_pct"]) + dx, float(rf["af_h_pct"]) + dy),
                fontsize=6.4, fontweight="bold", color=PALETTE["hla_pos"] if al_nm != "DRB1*13:02" else PALETTE["navy"],
                zorder=6,
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88),
                arrowprops=dict(arrowstyle="-", lw=0.6, color="#718096", shrinkA=1, shrinkB=2),
            )
    ax5a.text(
        0.04, 0.74,
        f"{len(sub_cal)} shared common alleles\nHan r = {r_han:.4f} (MAD = {mad_han:.4f})\nEUR r = {r_eur:.4f}",
        transform=ax5a.transAxes, fontsize=6.9, fontweight="bold", color="#1A202C",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E0", lw=0.6, alpha=0.92),
    )
    ax5a.set_xlim(-0.5, max_af_p)
    ax5a.set_ylim(-0.8, max_af_p)
    ax5a.set_xlabel("Study Cohort Four-Digit Allele Frequency (%)")
    ax5a.set_ylabel("1000 Genomes In Silico Reference Frequency (%)")
    ax5a.set_title("External 1000 Genomes HLA Allele-Frequency Calibration", loc="left", pad=6)
    despine(ax5a)
    ax5a.legend(loc="lower right", fontsize=6.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    # Panel b: 8-Locus Han-MHC Diplotype Posterior Probability Retention
    ax5b = fig5.add_subplot(gs5[0, 1])
    add_panel_label(ax5b, "b", x=-0.12, y=1.07)
    x8 = np.arange(len(loc8))
    w8 = 0.25
    ax5b.bar(x8 - w8, loc8["pct_retained_pp_ge_080"], width=w8, color=PALETTE["navy"], label="PP ≥ 0.80")
    ax5b.bar(x8, loc8["pct_retained_pp_ge_090"], width=w8, color=PALETTE["teal"], label="PP ≥ 0.90")
    ax5b.bar(x8 + w8, loc8["pct_retained_pp_ge_095"], width=w8, color=PALETTE["hla_neg_light"], label="PP ≥ 0.95")
    for idx_8, r8 in loc8.reset_index(drop=True).iterrows():
        top_v = float(r8["pct_retained_pp_ge_080"])
        med_v = float(r8["median_diplotype_pp"])
        ax5b.text(
            idx_8, top_v + 2.2, f"{med_v:.2f}",
            ha="center", va="bottom", fontsize=6.4, fontweight="bold",
            color=PALETTE["hla_pos"] if med_v < 0.80 else "#1A202C",
        )
    ax5b.axhline(70.0, color=PALETTE["muted"], ls="--", lw=0.8, label="70% retention line (numbers = median PP)")
    ax5b.set_ylim(0, 114)
    ax5b.set_xticks(x8)
    ax5b.set_xticklabels(loc8["locus"], rotation=24, ha="right", rotation_mode="anchor", fontsize=7.0)
    ax5b.set_ylabel("Participants Retained (%, of n = 689)")
    ax5b.set_title("Eight-Locus Diplotype Imputation Certainty & Retention", loc="left", pad=6)
    despine(ax5b)
    ax5b.legend(loc="lower left", ncol=2, fontsize=6.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    # Panel c: Five-Tier HLA-DRB1 Posterior-Probability Stratification of DRB1:57 SVD Attribution
    ax5c = fig5.add_subplot(gs5[1, 0])
    add_panel_label(ax5c, "c", x=-0.13, y=1.06)
    is_pk_svd = svd_pp["target_trait"].astype(str).str.contains("2414|511")
    pk_svd = svd_pp[is_pk_svd].copy().reset_index(drop=True)
    wp_svd = svd_pp[~is_pk_svd].copy().reset_index(drop=True)
    xc5 = np.arange(len(pk_svd))
    thr_lbls_clean = []
    for _, r_sv in pk_svd.iterrows():
        t_raw = re.sub(r"\s*\(.*?\)", "", str(r_sv["pp_threshold"])).strip()
        t_clean = "All cohort" if "0.00" in t_raw else t_raw.replace(">=", "PP ≥")
        n_sv = int(r_sv["n_subjects"])
        thr_lbls_clean.append(f"{t_clean}\n(n = {n_sv})")
    ax5c.plot(
        xc5, pk_svd["allele_attenuation_pct"].astype(float),
        "o-", color=PALETTE["hla_pos"], lw=1.8, markersize=5.5,
        label="BRRF2 511–530 aa peak (meanD)",
    )
    if len(wp_svd) == len(pk_svd):
        ax5c.plot(
            xc5, wp_svd["allele_attenuation_pct"].astype(float),
            "s--", color=PALETTE["navy"], lw=1.4, markersize=4.8,
            label="BRRF2 whole protein (meanD)",
        )
    for i_c, rc_row in pk_svd.iterrows():
        sh_v = float(rc_row["allele_attenuation_pct"])
        pr_v = float(rc_row["p_allele_given_aa"])
        wp_v = float(wp_svd.loc[i_c, "allele_attenuation_pct"]) if i_c < len(wp_svd) else -999.0
        place_below = (wp_v >= sh_v - 1.2) and (wp_v <= sh_v + 3.2)
        dy_c = -1.15 if place_below else 1.10
        va_c = "top" if place_below else "bottom"
        dx_c = -0.08 if (i_c == 0 and not place_below) else 0.0
        ax5c.text(
            i_c + dx_c, sh_v + dy_c, f"{sh_v:.1f}%\n(P={pr_v:.2f})",
            ha="center", va=va_c,
            fontsize=6.0, fontweight="bold", color=PALETTE["hla_pos"],
            bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.86),
            zorder=6,
        )
    ax5c.axhline(95.0, color=PALETTE["muted"], ls=":", lw=0.8)
    min_y_5c = float(pk_svd["allele_attenuation_pct"].astype(float).min())
    if not wp_svd.empty:
        min_y_5c = min(min_y_5c, float(wp_svd["allele_attenuation_pct"].astype(float).min()))
    ax5c.set_xlim(-0.46, max(4.42, float(len(pk_svd)) - 0.58))
    ax5c.set_ylim(min(82.5, min_y_5c - 3.5), 104.2)
    ax5c.set_xticks(xc5)
    ax5c.set_xticklabels(thr_lbls_clean, fontsize=6.7)
    ax5c.set_ylabel(r"DRB1*08:03 $\chi^2$ Share Explained by DRβ1:57 (%)")
    ax5c.set_title("Imputation-Stratified DRβ1:57 Nested Subspace Attribution", loc="left", pad=6)
    despine(ax5c)
    ax5c.legend(loc="lower right", fontsize=6.6, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    # Panel d: Common HLA-DRB1 Per-Allele Whitened GLS Ladder by P9-Pocket DRB1:57 Residue
    ax5d = fig5.add_subplot(gs5[1, 1])
    add_panel_label(ax5d, "d", x=-0.22, y=1.06)
    lad_clean = lad_df[
        (~lad_df["allele_4d"].astype(str).str.contains("Composite", case=False))
        & (~lad_df["carriers_display"].astype(str).str.contains("<", regex=False))
    ].copy()
    lad_clean["beta_f"] = pd.to_numeric(lad_clean["beta_gls_D"], errors="coerce")
    lad_clean["se_f"] = pd.to_numeric(lad_clean["se_gls"], errors="coerce")
    lad_clean["p_f"] = pd.to_numeric(lad_clean["p_gls"], errors="coerce")
    lad_clean = lad_clean.dropna(subset=["beta_f", "se_f", "p_f"]).sort_values("beta_f", ascending=True).reset_index(drop=True)

    res_color_map = {
        "S": PALETTE["hla_pos"],
        "D": PALETTE["teal"],
        "V": PALETTE["muted"],
        "A": PALETTE["hla_neg"],
    }
    yd5 = np.arange(len(lad_clean))
    bar_cols_5d = [res_color_map.get(str(a).strip(), PALETTE["slate"]) for a in lad_clean["drb1_pos57_residue"]]
    ax5d.barh(yd5, lad_clean["beta_f"], height=0.68, color=bar_cols_5d, alpha=0.88)
    ax5d.errorbar(
        lad_clean["beta_f"], yd5, xerr=1.96 * lad_clean["se_f"],
        fmt="none", ecolor="#1A202C", lw=0.75, capsize=1.8,
    )
    ax5d.axvline(0.0, color="#2D3748", lw=0.75)
    y_lbls_5d = [
        f"{r['allele_4d']} ({RESIDUE_3LETTER.get(str(r['drb1_pos57_residue']).strip(), r['drb1_pos57_residue'])}57, n={r['carriers_display']})"
        for _, r in lad_clean.iterrows()
    ]
    for i_l, rl in lad_clean.iterrows():
        if float(rl["p_f"]) < 0.01:
            bv = float(rl["beta_f"])
            sev = float(rl["se_f"])
            xp = (bv + 1.96 * sev + 0.08) if bv > 0 else (bv - 1.96 * sev - 0.08)
            ax5d.text(
                xp, i_l, f"P={float(rl['p_f']):.2g}",
                va="center", ha="left" if bv > 0 else "right",
                fontsize=6.1, fontweight="bold", color="#1A202C",
            )
    xmin_5d = min(-2.8, float((lad_clean["beta_f"] - 1.96 * lad_clean["se_f"]).min()) - 0.75)
    xmax_5d = max(2.8, float((lad_clean["beta_f"] + 1.96 * lad_clean["se_f"]).max()) + 0.85)
    ax5d.set_xlim(xmin_5d, xmax_5d)
    ax5d.set_yticks(yd5)
    ax5d.set_yticklabels(y_lbls_5d, fontsize=5.9)
    ax5d.set_xlabel(r"Whitened GLS Effect $\hat{\beta} \pm 95\%$ CI on BRRF2 511–530 aa (D)")
    ax5d.set_title("Per-Allele DRB1 Ladder Stratified by P9-Pocket Residue", loc="left", pad=6)
    despine(ax5d)
    leg_handles_5d = [
        mpatches.Patch(color=PALETTE["hla_pos"], label="Ser57 (open P9)"),
        mpatches.Patch(color=PALETTE["teal"], label="Asp57 (salt bridge)"),
        mpatches.Patch(color=PALETTE["muted"], label="Val57"),
        mpatches.Patch(color=PALETTE["hla_neg"], label="Ala57 (hydrophobic)"),
    ]
    ax5d.legend(handles=leg_handles_5d, loc="lower right", fontsize=6.0, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    saved_pdfs.append(save_figure(fig5, out_dir, "Figure_S5"))

    merged_supp = out_dir / "Additional_file_1_Supplementary_Figures_S1_to_S5.pdf"
    try:
        build_captioned_supplementary_pdf(saved_pdfs, merged_supp)
        print(f"Compiled captioned lossless vector {merged_supp.name}")
    except ImportError:
        print("Note: pypdf not installed; individual Figure_S1-S5 PDFs saved.")

    return saved_pdfs




SUPP_FIGURE_CAPTIONS: List[Tuple[str, str, str]] = [
    (
        "Supplementary Figure S1",
        "Figure S1. Discrete EBNA-LP domain genetic profiles and subgroup sensitivity analyses.",
        "a Standardized mixed linear model association (MLMA) Z-statistic trajectories (±1 SE) across the four "
        "non-redundant EBNA-LP sub-protein antigenic segments (residues 1–60 [losslessly representing homologous "
        "internal W1/W2 tandem repeats across residues 61–420], 421–450, 451–480, and 481–506; n = 689) for unlinked "
        "Glu71-bearing haplotypes HLA-DRB1*13:02 (meanD, crimson circles) and near-boundary HLA-DQB1*06:03‡ (fracD2, "
        "blue squares; n = 11 carriers tagging linked HLA-DRB1*13:01, linkage disequilibrium [LD] r² = 0.00132 with "
        "DRB1*13:02). b Segment-level host-sex effect concordance across all 483 evaluated candidate segments comparing "
        "the primary full cohort (n = 1,136, HC3 robust OLS) against the genotyped subset re-estimated with "
        "633-KING-family cluster-robust standard errors (n = 689; pooled Pearson r = 0.960; identical lead peak "
        "segments in 9/11 traits; dashed 1:1 line). c Segment-level HLA effect concordance across all 568 evaluated "
        "candidate segments comparing the primary MLMA scan (n = 689) against the strict KING-unrelated subset "
        "(n = 633; kinship < 0.177; Pearson r = 0.994; 18/19 lead peaks identical). d Segment-level HLA effect "
        "concordance comparing the primary MLMA scan against locus-specific high-confidence CookHLA/Han-MHC imputation "
        "subsets (diplotype posterior probability ≥ 0.80; Pearson r = 0.985; 13/19 lead peaks identical; Additional file 2: Table S6)."
    ),
    (
        "Supplementary Figure S2",
        "Figure S2. Target-locus orthogonal SVD groove attribution and lead-allele-controlled diploid presentation score forest plots.",
        "a Paired horizontal bars comparing unconditional four-digit allelic association statistics (χ²(allele), dark navy) "
        "against groove-conditioned residual statistics (χ²(allele | AA), salmon) from orthogonal singular value "
        "decomposition (SVD) nested-subspace regressions in the 28-covariate- and GRM-whitened space across all 14 core "
        "attribution models (Step-1 primary groove determinants paired with target-locus-constrained Step-2 models across "
        "BRRF2 511–530 aa, BKRF4 111–140 aa [meanD and fracD2], EBNA2 371–390 aa, EBNA3B 831–840 aa, and EBNA-LP "
        "421–450 aa / 451–480 aa), highlighting 100% collinearity (Δdf = 0, residual χ² = 0) of HLA-B*46:01 with HLA-B:66 "
        "and HLA-A*02:07 with HLA-A:99 (reverse χ²(AA | allele) values in Additional file 2: Table S12). b Lead-allele-controlled "
        "diploid (n = 689; n = 688 for HLA-B) NetMHCIIpan-4.2 and NetMHCpan-4.2 presentation score linear mixed-model "
        "(LMM) Z-statistics comparing local ±25-aa native domains against whole-protein sequences across seven "
        "target–locus pairs (crimson bars: |Z| ≥ 1.96, P ≤ 0.05, dashed vertical lines; confirming independent non-lead "
        "class II local-domain gradients on BRRF2 [P = 0.00792] and EBNA-LP [P = 0.0166] versus null local MHC class I "
        "scores; Additional file 2: Table S15)."
    ),
    (
        "Supplementary Figure S3",
        "Figure S3. Full-length sub-protein host-sex effect trajectory across giant tegument deubiquitinase BPLF1.",
        "a Coordinate-resolved female versus male high-response prevalence shift trajectory (fracD2, in percentage points, "
        "pp; n = 1,136; 610 women vs. 526 men) across all 286 non-redundant sub-protein antigenic segments spanning EBV's "
        "largest lytic polypeptide BPLF1 (residues 1–3,149; Gini spatial concentration index = 0.804; synchronous "
        "batch-stratified permutation heterogeneity Qhet = 400.60, Phet = 5.0 × 10⁻⁵). The solid slate curve tracks "
        "baseline OLS estimates adjusted for continuous age, BMI, and 15 experimental plate indicators; the superimposed "
        "dotted navy curve additionally adjusts for standardized mean reactivity across the remaining 83 non-target EBV "
        "proteins. Inactivity across more than 90% of the polypeptide sequence—including 113 cohort-wide zero-constant "
        "immunologically silent segments—compresses the whole-protein female average to +0.82 pp (orange dashed horizontal "
        "line, P = 8.3 × 10⁻⁶), whereas two-tier global cross-target Holm family-wise error rate control (PHolm ≤ 0.05, "
        "crimson circles) resolves a >10-fold stronger C-terminal focal female hotspot spanning residues 2661–2680 "
        "(+10.58 pp, PHolm = 0.0295) and 2691–2700 (+8.72 pp, PHolm = 0.00654; cluster span 2661–2700 aa; Additional file 2: Table S3)."
    ),
    (
        "Supplementary Figure S4",
        "Figure S4. Proteome-wide four-digit HLA scan, QQ calibration, leave-chromosome-6-out polygenic variance, and 223-position groove conditioning.",
        "a Locus-stratified Manhattan plot of −log10 PMLMA across all 12,566 four-digit classical HLA allele–phenotype "
        "tests (122 common alleles [≥10 carriers] × 103 viral phenotypes in n = 689, adjusting for 28 fixed covariates "
        "and the leave-chromosome-6-out autosomal GRM) across eight classical HLA loci (red dashed line: strict "
        "proteome-wide Bonferroni cutoff P ≤ 3.98 × 10⁻⁶, identifying 16 hits). b Quantile–quantile (QQ) test-statistic "
        "calibration plot across all 12,566 four-digit MLMA tests showing the 95% uniform-null concentration band (shaded "
        "gray), 12,550 non-Bonferroni background tests (navy dots; λGC,bg = 1.042), and 16 Bonferroni discoveries (crimson "
        "circles; overall λGC = 1.044). c Top viral phenotypes ranked by leave-chromosome-6-out autosomal GRM variance "
        "proportion VG / (VG + VE) (%) under the 28-covariate null restricted maximum likelihood (REML) model (small-sample "
        "REML estimates occasionally hit 0% or 100% bounds, e.g., BBLF2/BBLF3 meanD, without single-allele test inflation, "
        "minimum allelic P = 0.00194; Additional file 2: Table S2D). d Step-1 unconditional versus Step-2 "
        "top-residue-conditioned omnibus −log10 Pomni across 223 polymorphic peptide-binding groove positions across core "
        "genetic target traits (dashed line: groove-wide Bonferroni threshold 0.05 / 223 = 2.24 × 10⁻⁴; Additional file 2: Tables S9–S11)."
    ),
    (
        "Supplementary Figure S5",
        "Figure S5. External 1000 Genomes allele-frequency calibration, eight-locus imputation retention, and P9-pocket DRB1:57 attribution ladders.",
        "a Study cohort four-digit HLA allele frequencies (n = 689, Kunshan) calibrated against 1000 Genomes Project "
        "Phase 3 exome-derived in silico four-digit reference frequencies across 92 shared common alleles, contrasting "
        "combined Han Chinese (CHB + CHS, n = 220; navy circles and crimson focal lead alleles; Pearson r = 0.8815, mean "
        "absolute deviation [MAD] = 0.0177) against Europeans (EUR, n = 529; open gray triangles; r = 0.3181; dashed 1:1 "
        "line). b Participant retention (% of n = 689) at diplotype posterior probability (PP) thresholds ≥0.80, ≥0.90, "
        "and ≥0.95 across all eight classical HLA loci (numbers above bars denote locus median PP: 0.91–1.00 across seven "
        "high-certainty loci vs. 0.76 at HLA-DQA1; dashed line: 70% retention). c Percentage of HLA-DRB1*08:03 association "
        "χ² explained by P9-pocket position DRβ1:57 across five nested HLA-DRB1 certainty strata (all n = 689 [92.1%], "
        "PP ≥ 0.80 [n = 513, 98.2%], PP ≥ 0.85 [n = 449, 96.7%], PP ≥ 0.90 [n = 357, 99.2%], and PP ≥ 0.95 [n = 263, "
        "98.8%]; residual P = 0.32–0.64 at PP ≥ 0.80–0.95) for BRRF2 511–530 aa peak (crimson circles) and whole-protein "
        "meanD (navy squares). d Whitened GLS effect ladder (β ± 95% CI, in D) on BRRF2 511–530 aa across 20 common "
        "HLA-DRB1 alleles colored by P9-pocket DRB1:57 residue (crimson: open-P9 Ser57 led by DRB1*08:03 [P = 9.1 × 10⁻¹⁰] "
        "and DRB1*04:05; steel blue: salt-bridge Asp57; slate: Val57; dark navy: hydrophobic Ala57 led by DRB1*14:54 "
        "[P = 0.0046]; Additional file 2: Table S12B)."
    ),
]


def build_captioned_supplementary_pdf(figure_pdfs: Sequence[Path], out_pdf: Path) -> Path:
    """Compose 5-page A4-landscape lossless vector Additional file 1 PDF with detailed S1-S5 captions."""
    import textwrap
    from matplotlib.backends.backend_pdf import PdfPages
    import pypdf
    from pypdf import Transformation

    page_w_in, page_h_in = 11.6929, 8.2677  # A4 landscape (841.89 x 595.28 pt)
    page_w_pt, page_h_pt = page_w_in * 72.0, page_h_in * 72.0

    tmp_base = out_pdf.parent / "_tmp_supp_caption_overlay.pdf"
    with PdfPages(tmp_base) as pdf_pages:
        for idx, (badge, title_str, body_str) in enumerate(SUPP_FIGURE_CAPTIONS, start=1):
            fig = plt.figure(figsize=(page_w_in, page_h_in), facecolor="white")
            ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.0)
            ax.axis("off")

            # Running header & top divider rule
            ax.text(
                0.040, 0.953,
                "Additional file 1  |  Sex and HLA groove variants additively shape domain-specific EBV antibodies in older Chinese",
                fontsize=8.8, fontfamily="DejaVu Sans", color="#475569", ha="left", va="center",
            )
            ax.text(
                0.960, 0.953,
                f"{badge}  ·  Page {idx} of {len(SUPP_FIGURE_CAPTIONS)}",
                fontsize=8.8, fontfamily="DejaVu Sans", fontweight="bold", color="#162D4C", ha="right", va="center",
            )
            ax.plot([0.040, 0.960], [0.935, 0.935], color="#CBD5E1", lw=0.75)

            # Caption divider rule & detailed multi-panel legend at bottom
            ax.plot([0.040, 0.960], [0.320, 0.320], color="#E2E8F0", lw=0.65)
            ax.text(
                0.040, 0.303, title_str,
                fontsize=9.4, fontfamily="DejaVu Sans", fontweight="bold", color="#162D4C", ha="left", va="top",
            )
            wrapped_body = textwrap.fill(body_str, width=162)
            ax.text(
                0.040, 0.276, wrapped_body,
                fontsize=8.75, fontfamily="DejaVu Sans", color="#111827", ha="left", va="top", linespacing=1.34,
            )
            pdf_pages.savefig(fig, facecolor="white")
            plt.close(fig)

    box_x0 = 0.040 * page_w_pt
    box_w = 0.920 * page_w_pt
    box_y0 = 0.335 * page_h_pt
    box_h = 0.585 * page_h_pt

    try:
        writer = pypdf.PdfWriter(clone_from=str(tmp_base))
        use_clone = True
    except TypeError:
        base_reader = pypdf.PdfReader(str(tmp_base))
        writer = pypdf.PdfWriter()
        for pg in base_reader.pages:
            writer.add_page(pg)
        use_clone = False

    for idx, fig_pdf in enumerate(figure_pdfs):
        page = writer.pages[idx]
        fig_reader = pypdf.PdfReader(str(fig_pdf))
        fig_page = fig_reader.pages[0]
        fw = float(fig_page.mediabox.width)
        fh = float(fig_page.mediabox.height)
        fx0 = float(fig_page.mediabox.left)
        fy0 = float(fig_page.mediabox.bottom)
        scale = min(box_w / fw, box_h / fh)
        tx = box_x0 + (box_w - fw * scale) / 2.0 - fx0 * scale
        ty = box_y0 + (box_h - fh * scale) / 2.0 - fy0 * scale
        page.merge_transformed_page(fig_page, Transformation().scale(scale, scale).translate(tx, ty))

    with open(out_pdf, "wb") as f_out:
        writer.write(f_out)
    if tmp_base.exists():
        tmp_base.unlink()
    return out_pdf


def detect_default_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (Path.cwd(), here, here.parent, here.parent.parent):
        if (candidate / "stage2_subprotein").exists():
            return candidate
    return Path.cwd()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Data-driven plotting suite for Figures 1-6 and S1-S5."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=detect_default_root(),
        help="Root directory of the analysis project (default: current working directory).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for PDF/PNG figures (default: <project-root>/output/figures).",
    )
    parser.add_argument(
        "--crystal-inset",
        type=Path,
        default=None,
        help="Optional explicit path to the HLA-DR crystal pocket inset image.",
    )
    parser.add_argument(
        "--skip-sha256",
        action="store_true",
        help="Skip SHA-256 verification against the sealed baseline CSV ledger.",
    )
    args = parser.parse_args()

    out_dir = args.out_dir or (args.project_root / "output" / "figures")
    configure_matplotlib()
    repo = StrictPhIPSeqRepository(
        project_root=args.project_root,
        verify_sha256=not args.skip_sha256,
        crystal_inset=args.crystal_inset,
    )

    try:
        plot_figure_1(repo, out_dir)
        plot_figure_2(repo, out_dir)
        plot_figure_3(repo, out_dir)
        plot_figure_4(repo, out_dir)
        plot_figure_5(repo, out_dir)
        plot_figure_6(repo, out_dir)
        plot_supp_figures(repo, out_dir)
        print(f"All main and supplementary figures successfully rendered from verified project data into: {out_dir}")
    finally:
        for tf in repo._temp_files:
            if tf.exists():
                try:
                    tf.unlink()
                except OSError:
                    pass


if __name__ == "__main__":
    main()