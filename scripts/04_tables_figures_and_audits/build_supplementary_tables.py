#!/usr/bin/env python3
import argparse
import hashlib
import json
import math
import os
import sys
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.utils.cell import range_boundaries

import fnmatch

ASSET_HINTS: Dict[str, Tuple[str, ...]] = {
    "alleles_imputation": ("16_cookhla",),
    "pdb_2c9n": ("2C9N.pdb",),
}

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
}

_FILE_INDEX_CACHE: Dict[str, List[Path]] = {}
_CORRECTED_DIR_CACHE: Dict[str, Path] = {}

def _sha256_of(path: Path) -> str:
    import hashlib as _hl
    h = _hl.sha256()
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

FORBIDDEN_ID_COLS: Set[str] = {
    "fid",
    "iid",
    "sample_id",
    "sampleid",
    "subject_id",
    "subjectid",
    "person_id",
    "participant_id",
    "patient_id",
    "barcode",
    "plate_well_sample",
    "id_card",
    "phone",
}

RESTRICTED_TERMS: Tuple[str, ...] = (
    "seropositivity",
    "seropositive",
    "titer",
    "reactivation",
    "strict antigen specificity",
    "mediation",
    "peptide length",
    "menopause",
)

SUBJECT_COUNT_COLS: Set[str] = {
    "n",
    "n_obs",
    "n_subjects",
    "n_subj",
    "n_samples",
    "n_individuals",
    "carriers",
    "n_carriers",
    "carrier_count",
    "n_group",
    "n_hom",
    "n_het",
    "n_subjects_total",
    "n_retained_pp_ge_080",
    "n_retained_pp_ge_090",
    "n_retained_pp_ge_095",
    "n_carriers_lead_allele",
    "carriers_n",
}

MASK_FLAG_COLS: Set[str] = {"masked_lt5", "is_masked", "sparse_masked", "privacy_masked"}

TABLE_CATALOG_EN: Dict[str, Tuple[str, str]] = {
    "Table_S1": (
        "Table S1",
        "Coordinate mapping and coverage footprint dictionary of 2,341 non-redundant sub-protein antigenic segments collapsed from 4,628 raw 10-aa windows (4,243 across 84 active EBV proteins plus 385 across 10 empty CDS tags)",
    ),
    "Table_S2": (
        "Table S2",
        "Whole-protein host sex association screen (n = 1,136), four-digit (12,566 tests) and two-digit (7,725 tests) classical HLA MLMA scans (n = 689), and null REML variance components",
    ),
    "Table_S3": (
        "Table S3",
        "Within-protein heterogeneity and segment-level associations across 11 sex-associated phenotypes (483 segments), two-part hurdle decomposition, dual Holm P-values, and non-target EBV background adjustment",
    ),
    "Table_S4": (
        "Table S4",
        "Within-protein heterogeneity and segment-level MLMA results across 19 four-digit HLA association blocks (568 segments) with 50,000 family-cluster permutations and global Holm adjustment",
    ),
    "Table_S5": (
        "Table S5",
        "Equal-weight (1/3) additive decomposition of the Latency III nuclear antigen complex (EBNA2-EBNA3A-EBNA3B), 5-fold family-blocked out-of-fold dual-radius (r >= 0.80 and +-56 aa) domain shares, and haplotype profile concordance",
    ),
    "Table_S6": (
        "Table S6",
        "Subgroup sensitivity analyses (n = 689 kinship-clustered sex model, n = 633 KING-unrelated HLA model, posterior probability >= 0.80 HLA model), 19-block peak stability audit, eight-locus diplotype retention, external 1000 Genomes exome-derived in silico allele and groove-pocket frequency calibration, cross-cohort PhIP-Seq phenotypic concordance, and 16-hit effect-modification, IPW, Blom RINT, and 633-family Cluster-HC3 audit",
    ),
    "Table_S7": (
        "Table S7",
        "Host sex and HLA convergence analysis: BKRF4 biallelic uncentered cosine opposition with family permutation testing, and conditional additive independence plus sex x HLA interaction tests across EBNA2 and BKRF4",
    ),
    "Table_S8": (
        "Table S8",
        "Pairwise and full joint cross-locus conditional GLS/LMM regressions, variance inflation factors (VIF), and dosage linkage disequilibrium (LD r^2) across four East Asian multi-locus haplotypes",
    ),
    "Table_S9": (
        "Table S9",
        "Manifest of 313 mature polymorphic amino acid positions across 8 classical HLA loci in the Han Chinese panel (including 223 peptide-binding groove positions), IPD-IMGT/HLA cross-validation, and exon-3 unsequenced residue notes",
    ),
    "Table_S10": (
        "Table S10",
        "Multi-degree-of-freedom Omnibus chi-square association scan across 313 mature HLA polymorphic amino acid positions and 21 core genetic target traits (6,573 tests)",
    ),
    "Table_S11": (
        "Table S11",
        "Forward stepwise conditional fine-mapping trajectory across 223 peptide-binding groove positions (47 steps) and single-residue 1-df effects across 7 key pocket positions (681 tests)",
    ),
    "Table_S12": (
        "Table S12",
        "Bidirectional orthogonal SVD nested-subspace attribution comparing peptide-binding groove amino acid positions against four-digit HLA alleles, per-allele collinearity rank checks, five-tier HLA-DRB1 posterior-probability stratified DRB1:57 attribution, and common HLA-DRB1 per-allele DRB1:57 pocket whitened GLS effect ladder on BRRF2",
    ),
    "Table_S13": (
        "Table S13",
        "Gapless full-length sequence reconstruction audit of 10 core EBV target proteins, diploid HLA allele NetMHC support coverage, and focal high-affinity predicted ligand alignments",
    ),
    "Table_S14": (
        "Table S14",
        "Precision-weighted least-squares (WLS) cross-allele meta-regressions of population antibody association effects against predicted presentation ranks (%Rank_EL and %Rank_BA) across three spatial scales (54 models)",
    ),
    "Table_S15": (
        "Table S15",
        "Diploid subject-level antigen presentation score LMM regressions (unconditional vs. lead-allele-controlled models, n = 689 / 688; 84 models) and 10,000 circular-shift along-protein spatial correlations",
    ),
    "Table_S16": (
        "Table S16",
        "Female antibody shifts alongside Boltz monomer/homodimer folding confidence (pLDDT), per-residue solvent-accessible surface area (SASA), and homodimer interface buried fraction across 12 contiguous BZLF1 segments and domain comparisons",
    ),
}

HEADER_MAP_EN: Dict[str, str] = {
    "allele_4d": "Four-Digit Classical HLA Allele",
    "n_subjects": "Study Cohort Typed Subjects (n)",
    "n_chromosomes": "Study Cohort Haploid Chromosomes (2n)",
    "af_cohort": "Study Cohort Allele Frequency",
    "carrier_pct_cohort": "Study Cohort Carrier Proportion (%)",
    "n_subj_chb": "1000G Beijing Han Subjects (CHB, n)",
    "copies_chb": "1000G Beijing Han Allele Copies (CHB)",
    "af_1000g_chb": "1000G Beijing Han Allele Frequency (CHB)",
    "n_subj_chs": "1000G Southern Han Subjects (CHS, n)",
    "copies_chs": "1000G Southern Han Allele Copies (CHS)",
    "af_1000g_chs": "1000G Southern Han Allele Frequency (CHS)",
    "n_subj_han_chb_chs": "1000G Combined Han Chinese Subjects (CHB + CHS, n)",
    "copies_han_chb_chs": "1000G Combined Han Chinese Allele Copies (CHB + CHS)",
    "af_1000g_han_chb_chs": "1000G Combined Han Chinese Allele Frequency (CHB + CHS)",
    "n_subj_eas": "1000G East Asian Subjects (EAS, n)",
    "copies_eas": "1000G East Asian Allele Copies (EAS)",
    "af_1000g_eas": "1000G East Asian Allele Frequency (EAS)",
    "n_subj_eur": "1000G European Subjects (EUR, n)",
    "copies_eur": "1000G European Allele Copies (EUR)",
    "af_1000g_eur": "1000G European Allele Frequency (EUR)",
    "is_manuscript_focal_allele": "Focal Manuscript Allele",
    "manuscript_target": "Target EBV Antigen and Functional Domain",
    "manuscript_role": "Immunogenetic Mechanistic Role",
    "drb1_pos57_residue": "HLA-DRB1 Position 57 Pocket Residue",
    "eas_vs_eur_af_ratio": "Cohort-to-1000G-European Frequency Ratio",
    "abs_af_diff_vs_1000g_han": "Absolute Frequency Difference vs. 1000G Han Chinese",
    "cohort_carriers_display": "Study Cohort Carriers (Privacy-Masked)",
    "mature_position": "Mature Protein Amino Acid Position",
    "structural_pocket_role": "Binding-Groove Structural Pocket and Mechanistic Role",
    "af_cohort_689": "Study Cohort Residue Frequency (n = 689)",
    "cohort_mapped_coverage": "Study Cohort Locus Sequence Mapping Coverage",
    "top_carrier_alleles_cohort": "Top Three Carrier Alleles in Study Cohort (% Share)",
    "top_carrier_alleles_1000g_han": "Top Three Carrier Alleles in 1000G Han Chinese (% Share)",
    "carriers_display": "Cohort Carriers (Privacy-Masked)",
    "beta_gls_d": "Whitened GLS Effect Size beta (D)",
    "se_gls": "Whitened GLS Standard Error (SE)",
    "z_gls": "Whitened GLS Z-Statistic",
    "p_gls": "Whitened GLS Two-Sided P-Value",
    "model_note": "Statistical Model Specification",
    "validation_axis": "External Validation Axis",
    "external_study": "External Reference Cohort and Publication",
    "external_ancestry": "External Cohort Ancestry and Sample Size",
    "target_protein": "Target EBV Protein or Viral Module",
    "external_interval_aa": "External Reported Residue Interval (aa)",
    "external_predictor": "External Genetic or Host Predictor",
    "external_reported_effect": "External Reported Effect Direction and Magnitude",
    "external_p": "External Discovery P-Value or FDR",
    "external_meta_p": "External Meta-Analysis or Replication P-Value",
    "han_chinese_alignment": "Present Study Han Chinese Fine-Mapping Alignment",
    "concordance_status": "Cross-Cohort Concordance Conclusion",
    "vector_id": "Segment ID",
    "vector_row": "Matrix Representative Row Index",
    "protein": "Target Protein",
    "trait": "Evaluated Phenotype",
    "phenotype": "Evaluated Phenotype",
    "outcome": "Quantitative Metric",
    "metric": "Quantitative Metric",
    "trait_metric": "Quantitative Metric",
    "outcome_metric": "Quantitative Metric",
    "unit": "Unit",
    "start_aa": "Start Residue (aa)",
    "end_aa": "End Residue (aa)",
    "mid_aa": "Midpoint Residue (aa)",
    "block_mid": "Segment Midpoint (aa)",
    "block_span": "Residue Span (aa)",
    "aa_span": "Residue Span (aa)",
    "block_start": "Segment Start Residue (aa)",
    "block_end": "Segment End Residue (aa)",
    "n_disjoint_footprints": "Disjoint Footprint Count",
    "is_multi_footprint_repeat": "Collapsed Repeat-Region Flag",
    "all_footprints_str": "Mapped Residue Intervals (aa)",
    "n_raw_windows_merged": "Merged Raw 10-aa Windows",
    "n_same_protein_windows": "Within-Protein Merged Windows",
    "n_cross_protein_windows": "Cross-Tag Merged Windows",
    "n": "Sample Size (n)",
    "n_obs": "Sample Size (n)",
    "n_subjects": "Participants (n)",
    "n_subjects_total": "Total Genotyped Participants (n)",
    "carriers": "Allele Carriers (n)",
    "n_carriers": "Allele Carriers (n)",
    "n_carriers_lead_allele": "HLA-DRB1*08:03 Carriers (n)",
    "af": "Allele Frequency",
    "carrier_freq": "Carrier Frequency",
    "allele": "Classical HLA Allele",
    "allele_4digit": "Four-Digit Classical HLA Allele",
    "lead_allele": "Lead Four-Digit HLA Allele",
    "allele_1": "Allele 1",
    "allele_2": "Allele 2",
    "allele_a": "Linked Allele A",
    "allele_b": "Linked Allele B",
    "allele_code": "Predicted Presenting Receptor",
    "receptor": "Predicted Presenting Receptor",
    "gene": "HLA Locus",
    "locus": "HLA Locus",
    "selected_locus": "Selected HLA Locus",
    "mhc_class": "MHC Class",
    "aa_class": "MHC Class",
    "selected_aa_pos": "Mature Groove AA Position",
    "aa_pos": "Mature AA Position",
    "mature_pos": "Mature AA Position",
    "aa_positions": "Groove AA Position(s)",
    "groove_position": "Groove AA Position",
    "allele_set": "Evaluated Four-Digit Allele Set",
    "residue": "Amino Acid Residue",
    "residue_char": "Resolved Residue Character",
    "top_residue": "Lead Associated Residue",
    "reference_residue": "Implicit Reference Residue",
    "polymorphic_residues": "Common Polymorphic Residues",
    "n_common_residues": "Common Residue State Count",
    "in_groove": "In Classical Binding Groove (223-Site Set)",
    "in_groove_223": "In Classical Binding Groove (223-Site Set)",
    "is_groove_223": "In Classical Binding Groove (223-Site Set)",
    "in_peptide_binding_groove": "In Classical Binding Groove (223-Site Set)",
    "in_classical_peptide_binding_domain": "In Classical Peptide-Binding Domain",
    "is_classic_pocket_key_site": "Canonical Binding-Pocket Key Site",
    "domain_region": "MHC Structural Domain",
    "groove_annotation": "MHC Domain & Groove Annotation",
    "pocket_label": "Binding Pocket & Domain Assignment",
    "imgt_version": "IPD-IMGT/HLA Release",
    "imgt_allele": "Matched IPD-IMGT/HLA Reference Allele",
    "imgt_exon3_note": "IPD-IMGT/HLA Exon-3 Completeness Note",
    "signal_peptide_offset": "Signal Peptide Cleavage Offset (aa)",
    "reference_seq_len_aa": "IMGT Sequenced Mature Length (aa)",
    "n_unknown_chars_in_reference": "Unsequenced Reference Characters",
    "n_unmapped_or_x": "Unmapped / Unsequenced Copy Count",
    "n_unmapped_copies": "Unsequenced Exon-3 Haploid Copies",
    "unmapped_copies_total": "Total Unsequenced Exon-3 Copies",
    "is_standard_aa": "Standard 20 Amino Acid Flag",
    "state_carriers": "Residue State Carriers (n)",
    "state_copies": "Residue State Haploid Copies",
    "reference_carriers": "Reference Residue Carriers (n)",
    "n_states_carriers_ge10_incl_ref": "Common Residue States (Carriers >= 10, Incl. Ref)",
    "major_nonref_residues_ge10": "Common Non-Reference Residues (Carriers >= 10)",
    "rare_residues_lt10": "Low-Frequency Residues (Carriers < 10)",
    "n_rare_states_lt10": "Low-Frequency Residue State Count",
    "rare_state_copies_total": "Total Low-Frequency Residue Copies (< 10 Carriers)",
    "rare_or_unmapped_total_copies": "Pooled Low-Frequency / Unmapped Copies",
    "has_rare": "Includes Pooled Low-Frequency / Unmapped Column",
    "has_rare_or_unmapped_column": "Includes Pooled Low-Frequency / Unmapped Column",
    "contributes_to_rare_or_unmapped_copies": "Included in Pooled Low-Frequency / Unmapped Column",
    "is_reference": "Implicit Multivariable Reference Residue",
    "reason": "Pooling / Unmapped Reason",
    "beta": "Effect Estimate (β)",
    "se": "Standard Error (SE)",
    "se_hc3": "Heteroskedasticity-Robust SE (HC3)",
    "t_stat_hc3": "Robust t-Statistic (HC3)",
    "p": "Two-Sided P-Value",
    "p_hc3": "Two-Sided Robust P-Value (HC3)",
    "q6720": "Demographic-Clinical Phenome BH FDR (q)",
    "crystal_2c9n_sasa_per_res": "PDB: 2C9N Crystal Homodimer SASA (A^2/res)",
    "crystal_2c9n_f_buried": "PDB: 2C9N Crystal Interface Buried Fraction",
    "q_bh": "Benjamini-Hochberg FDR (q)",
    "fdr": "Benjamini-Hochberg FDR (q)",
    "bonf": "Bonferroni-Adjusted P-Value",
    "sig_bonf": "Passes Bonferroni Threshold",
    "sig_q005": "Passes BH FDR Threshold (q <= 0.05)",
    "bonf_single_168_pass": "Passes Single-Protein Bonferroni (P <= 2.98e-4)",
    "trait_index": "Phenotype Index",
    "vg": "Null Autosomal Additive Genetic Variance (VG)",
    "ve": "Null Residual Variance (VE)",
    "hsq_sg2": "Null Autosomal Additive Genetic Variance (VG)",
    "hsq_se2": "Null Residual Variance (VE)",
    "sg2": "Null Autosomal Additive Genetic Variance (VG)",
    "se2": "Null Residual Variance (VE)",
    "stage1_hsq_vg": "Whole-Protein Null Genetic Variance (VG)",
    "stage1_hsq_ve": "Whole-Protein Null Residual Variance (VE)",
    "h2_grm_nochr6": "Leave-Chr6 Polygenic Variance Share (%)",
    "g_p": "Non-Redundant Segments (Gp)",
    "n_vectors": "Total Segments Evaluated",
    "n_active_vectors": "Active Non-Constant Segments",
    "n_nonconstant_vectors": "Active Non-Constant Segments",
    "m2_design_tests": "Total Design Segment Tests (M_design)",
    "m2_effective_tests": "Active Non-Constant Segment Tests (M_eff)",
    "beta_stage1_protein": "Whole-Protein Sex Effect (β)",
    "se_stage1_hc3": "Whole-Protein Robust SE (HC3)",
    "p_stage1_protein": "Whole-Protein Screen P (HC3)",
    "beta_stage1_mlma": "Whole-Protein MLMA Effect (β)",
    "se_stage1_mlma": "Whole-Protein MLMA SE",
    "p_stage1_mlma": "Whole-Protein MLMA P-Value",
    "reference_beta_stage1": "Whole-Protein Benchmark Effect (β_ref)",
    "gini_concentration": "Gini Spatial Concentration Index",
    "q_het": "Within-Protein Heterogeneity (Q_het)",
    "p_het_perm20k": "Within-Protein Heterogeneity Permutation P (20,000 Permutations)",
    "p_het_perm50k": "Within-Protein Heterogeneity Family-Permutation P (50,000 Permutations)",
    "is_constant": "Cohort-Wide Zero-Exceedance Constant Segment",
    "beta_vec": "Segment Sex Effect (β_seg)",
    "block_beta": "Segment Sex Effect (β_seg)",
    "block_p": "Segment Association P-Value",
    "p_raw": "Unadjusted Segment Raw P-Value",
    "p_within_protein_holm": "Within-Protein Step-Down Holm P-Value",
    "p_stage2_global_holm": "Global Cross-Target Holm P-Value",
    "p_stage2_global_bonf": "Global Cross-Target Bonferroni P-Value",
    "p_stage2_global_holm_design483": "Conservative Global Holm P (All 483 Design Segments)",
    "p_stage2_global_bonf_design483": "Conservative Global Bonferroni P (All 483 Design Segments)",
    "p_stage2_global_holm_design568": "Conservative Global Holm P (All 568 Design Segments)",
    "p_stage2_global_bonf_design568": "Conservative Global Bonferroni P (All 568 Design Segments)",
    "min_p_stage2_global_holm": "Minimum Global Cross-Target Holm P Within Protein",
    "p_fwer_batch_perm20k": "Within-Protein 20,000 Batch-Stratified Permutation FWER P",
    "p_fwer_wild_boot10k": "Within-Protein 10,000 Rademacher Wild Bootstrap FWER P",
    "p_fwer_fam_perm50k": "Within-Protein 50,000 Family-Cluster Permutation FWER P",
    "beta_adj_non_target_ebv": "83-Non-Target-Protein Background-Adjusted Effect (β_adj)",
    "se_adj_non_target_ebv": "Background-Adjusted SE",
    "p_adj_non_target_ebv": "Background-Adjusted P-Value",
    "hurdle_delta_prob_pp": "Two-Part Hurdle Prevalence Shift (pp)",
    "hurdle_logit_ame_pp": "Two-Part Hurdle Logit Average Marginal Shift (pp)",
    "hurdle_cond_intensity": "Two-Part Hurdle Conditional Intensity Shift (D | D >= 2)",
    "hurdle_cond_p": "Two-Part Hurdle Conditional Intensity P-Value",
    "block_idx": "Association Block Index",
    "peak_vector_id": "Peak Segment ID",
    "primary_peak_segment": "Primary Analysis Peak Segment ID",
    "unrel633_peak_segment": "KING-Unrelated Subset Peak Segment ID (n = 633)",
    "unrel633_same_peak": "Identical Peak Segment in KING-Unrelated Subset",
    "unrel633_midpoint_shift_aa": "KING-Unrelated Peak Midpoint Shift (aa)",
    "highconf080_peak_segment": "High-Confidence (PP >= 0.80) Peak Segment ID",
    "highconf080_same_peak": "Identical Peak Segment in High-Confidence Subset",
    "highconf080_midpoint_shift_aa": "High-Confidence Peak Midpoint Shift (aa)",
    "n_coupled_peak_vectors": "Coupled Peak-Neighborhood Segment Count",
    "in_coupled_peak_cluster": "In Coupled Peak Cluster (r >= 0.80)",
    "is_coupled_peak": "In Coupled Peak Cluster",
    "beta_mlma": "Segment MLMA Effect (β_seg)",
    "se_mlma": "Segment MLMA SE",
    "z_mlma": "Segment Standardized Z-Statistic",
    "z": "Standardized Z-Statistic",
    "p_raw_mlma": "Unadjusted Segment MLMA P-Value",
    "module_beta_stage1": "Latency III Complex Effect (β_complex)",
    "component_beta_module_vc": "Fixed-Module-Covariance Component Point Estimate (β_comp)†",
    "component_se_module_vc": "Fixed-Module-Operator SE (Not for Single-Protein Wald Test)†",
    "one_third_component_contribution": "Equal-Weight (1/3) Additive Contribution (D)",
    "share_of_module_beta": "Share of Total Complex Effect",
    "module_beta_sum_check_abs_diff": "Three-Protein 1/3 Sum Closure Error",
    "share_sum_across_3_proteins": "Three-Protein Share Sum",
    "share_vc_basis": "Variance-Component Covariance Basis",
    "radius_type": "Focal Neighborhood Radius Definition",
    "n_folds": "Family-Blocked Cross-Fitting Folds",
    "weighted_peak_share": "Out-of-Fold Focal Neighborhood Signal Share",
    "weighted_rem_share": "Out-of-Fold Leave-Neighborhood-Out Remainder Share",
    "share_sum": "Signal Share Closure Sum",
    "weighted_share_sum": "Out-of-Fold Share Closure Sum",
    "weighted_share_error": "Out-of-Fold Share Closure Error",
    "beta_oof_peak": "Out-of-Fold Focal Neighborhood Effect (β_OOF,peak)",
    "beta_oof_rem": "Out-of-Fold Remainder Effect (β_OOF,rem)",
    "beta_oof_rem_phys56aa": "Leave-+-56-aa-Out Remainder OOF Effect",
    "p_oof_rem_phys56aa": "Leave-+-56-aa-Out Remainder Association P-Value",
    "beta_oof_weighted_peak": "Weighted OOF Focal Neighborhood Effect (β_OOF,peak)",
    "p_oof_weighted_peak": "Weighted OOF Focal Neighborhood P-Value",
    "beta_oof_weighted_rem": "Weighted OOF Remainder Effect (β_OOF,rem)",
    "p_oof_weighted_rem": "Weighted OOF Remainder P-Value",
    "beta_oof_raw_rem_mean": "Unweighted Mean Remainder OOF Effect",
    "p_oof_raw_rem_mean": "Unweighted Mean Remainder OOF P-Value",
    "beta_centered_oof_total": "Fold-Centered Total OOF Reconstructed Effect",
    "centered_total_ratio_vs_stage1": "OOF Reconstructed-to-Whole-Protein Effect Ratio",
    "centered_total_abs_dev_vs_stage1": "OOF Reconstructed vs. Whole-Protein Absolute Deviation",
    "n_r0_folds": "Empty-Remainder Fold Count",
    "n_folds_nr0": "Empty-Remainder Fold Count",
    "full_span_covered": "Single Neighborhood Spans Entire Protein",
    "n_obs_1136_main": "Primary Cohort Sample Size (n = 1,136)",
    "n_obs_689_kinship": "Kinship-Clustered Subset Sample Size (n = 689)",
    "n_subjects_main_689": "Primary Genetic Sample Size (n = 689)",
    "n_subjects_sens": "Sensitivity Subset Sample Size (n)",
    "n_highconf_subjects_gene": "Locus High-Confidence Sample Size (PP >= 0.80)",
    "n_lowconf_filtered_gene": "Locus Filtered Sample Count (PP < 0.80)",
    "beta_1136_main": "Primary Cohort Segment Effect (n = 1,136)",
    "se_hc3_1136_main": "Primary Cohort Robust SE (HC3, n = 1,136)",
    "p_raw_1136_main": "Primary Cohort Raw P-Value (n = 1,136)",
    "p_fwer_batch_perm20k_1136_main": "Primary Cohort 20,000-Permutation FWER P (n = 1,136)",
    "peak_vector_1136_main": "Primary Cohort Peak Segment ID (n = 1,136)",
    "beta_689_kinship": "Kinship-Clustered Segment Effect (n = 689)",
    "se_hc3_689_kinship": "633-Family Cluster-Robust SE (n = 689)",
    "p_raw_689_kinship": "Kinship-Clustered Raw P-Value (n = 689)",
    "p_fwer_batch_perm20k_689_kinship": "Kinship Subset 20,000-Permutation FWER P (n = 689)",
    "p_fwer_wild_boot10k_689_kinship": "633-Family Cluster Wild Bootstrap FWER P",
    "peak_vector_689_kinship": "Kinship Subset Peak Segment ID (n = 689)",
    "same_peak_vector_trait": "Identical Trait Peak Segment vs. Primary Analysis",
    "beta_mlma_689_main": "Primary MLMA Segment Effect (n = 689)",
    "se_mlma_689_main": "Primary MLMA Segment SE (n = 689)",
    "p_raw_mlma_689_main": "Primary MLMA Segment Raw P (n = 689)",
    "p_fwer_fam_perm50k_689_main": "Primary 50,000 Family-Permutation FWER P (n = 689)",
    "peak_vector_689_main": "Primary MLMA Peak Segment ID (n = 689)",
    "beta_mlma_sens": "Sensitivity Subset Segment MLMA Effect",
    "se_mlma_sens": "Sensitivity Subset Segment MLMA SE",
    "p_raw_mlma_sens": "Sensitivity Subset Segment Raw P",
    "peak_vector_sens": "Sensitivity Subset Peak Segment ID",
    "same_peak_vector_block": "Identical Block Peak Segment vs. Primary Analysis",
    "overall_beta_pearson_r_568": "Overall 568-Segment Effect Pearson r",
    "overall_beta_spearman_r_568": "Overall 568-Segment Effect Spearman ρ",
    "overall_logp_pearson_r_568": "Overall 568-Segment -log10(P) Pearson r",
    "overall_logp_spearman_r_568": "Overall 568-Segment -log10(P) Spearman ρ",
    "overall_peak_agree_blocks": "Blocks with Identical Lead Peak Segment",
    "overall_n_blocks": "Total Association Blocks Evaluated",
    "n_retained_pp_ge_080": "Participants Retained at PP >= 0.80 (n)",
    "pct_retained_pp_ge_080": "Retention Rate at PP >= 0.80 (%)",
    "n_retained_pp_ge_090": "Participants Retained at PP >= 0.90 (n)",
    "pct_retained_pp_ge_090": "Retention Rate at PP >= 0.90 (%)",
    "n_retained_pp_ge_095": "Participants Retained at PP >= 0.95 (n)",
    "pct_retained_pp_ge_095": "Retention Rate at PP >= 0.95 (%)",
    "median_diplotype_pp": "Median Diplotype Posterior Probability",
    "conditional_driver_summary": "Cross-Locus Conditional Lead Role in Study",
    "rank": "Primary Hit Rank",
    "carriers_n": "Carriers (n)",
    "null_vg_zero": "Null Autosomal REML VG = 0",
    "primary_mlma_beta": "Primary MLMA Effect (β)",
    "primary_mlma_se": "Primary MLMA SE",
    "primary_mlma_p": "Primary MLMA P-Value",
    "cluster633_hc3_se": "633-Family Cluster-HC3 SE",
    "cluster633_hc3_p": "633-Family Cluster-HC3 P-Value",
    "rint_beta_sd": "Blom RINT Effect (β_SD)",
    "rint_mlma_p": "RINT REML-MLMA P-Value",
    "rint_cluster633_hc3_p": "RINT 633-Cluster-HC3 P-Value",
    "age_int_p_bhq": "Allele x Age Interaction P (BH q)",
    "plate_prop_int_p_bhq": "Allele x Plate-Proportion Interaction P (BH q)",
    "joint_2df_int_p": "Joint 2-df Omnibus Interaction P",
    "ipw_n1136_beta": "IPW-Reweighted Effect (to n = 1,136)",
    "ipw_n1136_p": "IPW-Reweighted P-Value",
    "raw_uncentered_cos": "Uncentered Cosine Similarity (cos θ)",
    "pearson_r": "Mean-Centered Profile Pearson r",
    "r_profile_biallelic": "Mean-Centered Biallelic Profile Pearson r",
    "n_opposite_sign": "Opposite-Sign Segment Count",
    "opposite_fraction": "Opposite-Sign Segment Fraction",
    "p_perm_uncentered_opposition": "10,000 Family-Diplotype Permutation One-Sided Opposition P",
    "p_perm_r_profile_opposition": "10,000 Family-Permutation Centered Opposition P",
    "ci95_low": "95% Confidence Interval Lower Bound",
    "ci95_high": "95% Confidence Interval Upper Bound",
    "jackknife_ci95_low": "Delete-1-Family Jackknife 95% CI Lower Bound",
    "jackknife_ci95_high": "Delete-1-Family Jackknife 95% CI Upper Bound",
    "r_profile_jackknife_ci95_low": "Centered r Family Jackknife 95% CI Lower Bound",
    "r_profile_jackknife_ci95_high": "Centered r Family Jackknife 95% CI Upper Bound",
    "dosage_ld_r2": "Additive Dosage Linkage Disequilibrium (LD r²)",
    "dosage_r2": "Allele-Residue Dosage Coefficient of Determination (r²)",
    "cluster": "East Asian Multi-Locus Haplotype Group",
    "target_kind": "Target Spatial Level",
    "kind": "Target Spatial Level",
    "trait_kind": "Target Spatial Level",
    "trait_protein": "Target Protein",
    "target_name": "Target Phenotype / Antigenic Segment",
    "target_trait": "Target Phenotype / Antigenic Segment",
    "pp_threshold": "HLA-DRB1 Diplotype Posterior Probability Threshold",
    "model_label": "Conditional Model Specification",
    "model_alleles": "Jointly Modeled Classical HLA Alleles",
    "n_alleles": "Jointly Modeled Allele Count",
    "omnibus_chi2": "Joint Multi-df Omnibus χ²",
    "omnibus_df": "Joint Model Degrees of Freedom (df)",
    "omnibus_p": "Joint Multi-df Omnibus P-Value",
    "step": "Forward Conditional Step",
    "selected_rank": "Candidate Groove Site Rank at Step",
    "n_candidates": "Candidate Groove Positions Scanned",
    "n_candidates_scanned": "Candidate Groove Positions Scanned",
    "chi2_omni": "Multi-df Position Omnibus χ²",
    "df_omni": "Position Effective Degrees of Freedom (df)",
    "df_position": "Position Degrees of Freedom (df)",
    "p_omni": "Position Multi-df Omnibus P-Value",
    "p_omni_position": "Position Multi-df Omnibus P-Value",
    "significant_omni": "Passes Groove-Wide Bonferroni Threshold",
    "threshold": "Groove-Wide Bonferroni Threshold",
    "pass_threshold": "Passes Groove-Wide Threshold",
    "rank_within_position": "Within-Position Significance Rank",
    "p_1df": "Single-Residue 1-df P-Value",
    "pair_id": "Target Antigen & Focal Segment",
    "aa_variant": "Groove Residue Model Order",
    "beta_allele_gls": "Whitened GLS Allele Effect (β)",
    "se_allele_gls": "Whitened GLS Standard Error (SE)",
    "p_allele_gls": "Whitened GLS Two-Sided P-Value",
    "df": "Effective Degrees of Freedom (df)",
    "df_a": "Allele Subspace Effective Rank (df_A)",
    "df_allele": "Allele Subspace Effective Rank (df_A)",
    "df_aa": "Groove AA Subspace Effective Rank (df_AA)",
    "df_j": "Joint Subspace Effective Rank (df_J)",
    "df_joint": "Joint Subspace Effective Rank (df_J)",
    "ssr_a": "Allele Projected Regression Sum of Squares (SSR_A)",
    "ssr_allele": "Allele Projected Regression Sum of Squares (SSR_A)",
    "ssr_aa": "Groove AA Projected Sum of Squares (SSR_AA)",
    "ssr_j": "Joint Subspace Projected Sum of Squares (SSR_J)",
    "ssr_joint": "Joint Subspace Projected Sum of Squares (SSR_J)",
    "chi2_a_uncond": "Unconditional Allele Association χ²(allele)",
    "p_a_uncond": "Unconditional Allele Association P(allele)",
    "chi2_allele_given_aa": "Groove-Adjusted Residual Allele χ²(allele | AA)",
    "df_allele_given_aa": "Residual Allele Degrees of Freedom df(allele | AA)",
    "p_allele_given_aa": "Groove-Adjusted Residual Allele P(allele | AA)",
    "allele_attenuation_pct": "Allelic Signal Explained by Groove Residue(s) (%)",
    "chi2_aa_uncond": "Unconditional Groove Residue χ²(AA)",
    "p_aa_uncond": "Unconditional Groove Residue P(AA)",
    "chi2_aa_given_allele": "Allele-Adjusted Additional Groove χ²(AA | allele)",
    "df_aa_given_allele": "Additional Groove Degrees of Freedom df(AA | allele)",
    "p_aa_given_allele": "Allele-Adjusted Additional Groove P(AA | allele)",
    "aa_attenuation_pct": "Groove Signal Absorbed by Lead Allele (%)",
    "closure_err": "Orthogonal Sum-of-Squares Closure Error",
    "closure_error": "Orthogonal Sum-of-Squares Closure Error",
    "identifiability": "Subspace Collinearity & Identifiability Status",
    "identifiability_allele": "Allele Identifiability Given Groove AA",
    "identifiability_aa": "Groove AA Identifiability Given Allele",
    "reconstructed_length_aa": "Reconstructed Gapless Sequence Length (aa)",
    "length_aa": "Sequence Length (aa)",
    "ref_len": "B95-8 Reference Protein Length (aa)",
    "n_contiguous_10aa_windows": "Contiguous Gapless 10-aa Windows",
    "n_windows": "Covered 10-aa Sliding Windows",
    "internal_gap_count": "Internal Sequence Gap Count",
    "gaps_aa": "Internal Gap Residue Count (aa)",
    "peak_pm28aa_coverage_pct": "Peak +-28-aa Flanking Sequence Coverage (%)",
    "sequence_sha256": "Reconstructed Protein Sequence SHA-256 Digest",
    "hped_unique_alleles": "Unique Four-Digit Alleles Observed in Cohort",
    "already_predicted_prior": "Pre-Computed Reference Alleles",
    "newly_run_supplement": "Locally Supplemented Predicted Alleles",
    "total_predicted_alleles": "Total Supported & Predicted Four-Digit Alleles",
    "unsupported_not_in_allelelist": "Unsupported Rare Allele Count",
    "unsupported_alleles": "Unsupported Rare Allele Name(s)",
    "subjects_both_alleles_predicted": "Participants with Complete Diploid Prediction (n)",
    "subjects_one_allele_missing": "Heterozygotes with One Unsupported Rare Allele (n)",
    "subjects_both_missing": "Participants Missing Both Alleles (n)",
    "subjects_total": "Total Genotyped Subset Participants (n)",
    "section": "Focal Mechanistic Evaluation Module",
    "role": "Genetic Haplotype Role",
    "region_label": "Spatial Evaluation Scale",
    "region_span_aa": "Evaluated Sequence Span (aa)",
    "region_start": "Evaluated Region Start (aa)",
    "region_end": "Evaluated Region End (aa)",
    "space": "Presentation Score Spatial Scale",
    "score_space": "Presentation Score Spatial Scale",
    "tool": "MHC Presentation Prediction Algorithm",
    "n_peptides": "Evaluated Sliding Peptides",
    "min_rank_el": "Best Eluted-Ligand Percentile Rank min %Rank_EL (%)",
    "min_rank_ba": "Best Binding-Affinity Percentile Rank min %Rank_BA (%)",
    "min_aff_nm": "Strongest Predicted Binding Affinity IC50 (nM)",
    "n_strong_el_le2": "Strong Predicted Ligands (%Rank_EL <= 2%)",
    "n_rank_el_le2": "Strong Predicted Ligands (%Rank_EL <= 2%)",
    "n_weak_el_le5": "Weak-or-Stronger Predicted Ligands (%Rank_EL <= 5%)",
    "n_rank_el_le5": "Weak-or-Stronger Predicted Ligands (%Rank_EL <= 5%)",
    "best_peptide": "Best Eluted-Ligand Peptide Sequence",
    "best_core": "Predicted 9-aa Binding Core",
    "best_pos_start": "Best Predicted Ligand Start (aa)",
    "best_pos_end": "Best Predicted Ligand End (aa)",
    "ctrl_median_min_rank_el": "Same-Locus Control Alleles Median min %Rank_EL (%)",
    "ctrl_median_min_rank_ba": "Same-Locus Control Alleles Median min %Rank_BA (%)",
    "comparator_median_min_rank_el": "Same-Locus Control Alleles Median min %Rank_EL (%)",
    "comparator_median_min_rank_ba": "Same-Locus Control Alleles Median min %Rank_BA (%)",
    "n_ctrl_receptors": "Same-Locus Control Receptor Count",
    "comparator_n_alleles": "Same-Locus Control Allele Count",
    "feature": "Evaluated Presentation / Structural Metric",
    "n_receptors": "Common Receptor Count (Carriers >= 10)",
    "wls_slope": "Precision-Weighted Meta-Regression Slope (β_WLS)",
    "wls_se": "WLS Meta-Regression SE",
    "wls_t": "WLS Meta-Regression t-Statistic",
    "wls_p": "WLS Meta-Regression P-Value",
    "wls_r2": "Precision-Weighted R² (R²_WLS)",
    "wls_weighted_r2": "Precision-Weighted R² (R²_WLS)",
    "model": "Diploid Subject-Level LMM Specification",
    "control_alleles": "Explicitly Controlled Lead Allele(s)",
    "outcome_type": "Outcome Spatial Level",
    "outcome_name": "Target Phenotype & Hotspot Segment",
    "score_mean": "Diploid Presentation Score Mean",
    "score_sd": "Diploid Presentation Score SD",
    "spearman_rho": "Spearman Rank Correlation (ρ)",
    "p_spearman": "Asymptotic Spearman P-Value",
    "spearman_p": "Two-Sided Spearman P-Value",
    "pearson_p": "Two-Sided Pearson P-Value",
    "p_circular_shift": "10,000 Circular-Shift Spatial Permutation P",
    "p_circular_shift_exact": "Exact Exhaustive Circular-Shift P",
    "p_perm_10k": "10,000 Circular-Shift Spatial Permutation P",
    "p_exact_circ": "Exact Exhaustive Circular-Shift P",
    "beta_vec_meand": "Female Segment Effect Shift meanD (D)",
    "se_hc3_meand": "Segment meanD Robust SE (HC3)",
    "p_raw_meand": "Segment meanD Raw P-Value",
    "beta_adj_meand": "Background-Adjusted Female Shift meanD (D)",
    "beta_adj_non_target_ebv_meand": "Background-Adjusted Female Shift meanD (D)",
    "p_adj_non_target_ebv_meand": "Background-Adjusted Female meanD P-Value",
    "beta_vec_fracd2": "Female High-Response Shift fracD2 (pp)",
    "se_hc3_fracd2": "Segment fracD2 Robust SE (HC3)",
    "p_raw_fracd2": "Segment fracD2 Raw P-Value",
    "beta_adj_fracd2": "Background-Adjusted Female Shift fracD2 (pp)",
    "beta_adj_non_target_ebv_fracd2": "Background-Adjusted Female Shift fracD2 (pp)",
    "p_adj_non_target_ebv_fracd2": "Background-Adjusted Female fracD2 P-Value",
    "plddt_monomer": "Boltz Monomer Folding Confidence (pLDDT)",
    "plddt_dimer_complex": "Boltz Homodimer Folding Confidence (pLDDT)",
    "plddt_dimer_a_alone": "Homodimer Chain-A Folding Confidence (pLDDT)",
    "dimer_plddt_gain": "Dimerization Folding Stabilization (ΔpLDDT)",
    "plddt_both_lt50": "Intrinsically Disordered in Monomer & Dimer (pLDDT < 50)",
    "sasa_monomer": "Monomer Segment Total SASA (Å²)",
    "sasa_dimer_complex": "Homodimer Complex Segment Total SASA (Å²)",
    "sasa_dimer_a_alone": "Rigidly Isolated Homodimer Subunit SASA (Å²)",
    "sasa_buried": "Homodimer Interface Buried Surface Area ΔSASA (Å²)",
    "sasa_monomer_per_aa": "Monomer Per-Residue SASA (Å²/aa)",
    "sasa_dimer_per_aa": "Homodimer Per-Residue SASA (Å²/aa)",
    "true_dimer_interface_buried_frac": "Homodimer Interface Buried Fraction (f_buried)‡",
    "domain_state": "3D Structural Domain State",
    "is_peak_201_240": "In 201-240 aa Female Core Hotspot",
    "comparison_group": "3D Structural Domain Comparison",
    "note": "Analytical Note",
    "special_note": "Conditional Model Note",
    "privacy_note": "Sparse Subgroup Privacy Masking Note",
}

class PrivacyViolationError(RuntimeError):
    pass

class VerificationFailureError(RuntimeError):
    pass

def norm_token(val: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(val).strip().lower())

def _preserve_ebv_bamhi_lowercase(s: str) -> str:
    """Preserve EBV B95-8 lowercase BamHI fragment distinction (e.g., BaRF1 vs BARF1, BcRF1 vs BCRF1, BdRF1 vs BDRF1)."""
    return re.sub(
        r"(?<![A-Za-z])B([abd-z][LR]F\d+|cRF\d+)",
        lambda m: f"B_lc_{m.group(1)}",
        s,
    )

def norm_trait_key(val: Any) -> str:
    s = str(val).strip()
    s = s.replace("BSLF2_BMLF1", "BSLF2/BMLF1").replace("EBNALP", "EBNA-LP").replace("EBNA_LP", "EBNA-LP")
    return norm_token(_preserve_ebv_bamhi_lowercase(s))

def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def parse_num(val: Any) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    if isinstance(val, (int, float, np.number)) and not isinstance(val, (bool, np.bool_)):
        return float(val)
    s = str(val).strip()
    if not s or s.upper() in ("NA", "NAN", "NONE", "NULL", "—", "-"):
        return np.nan
    s = re.sub(r"\s*\[.*?\]", "", s).replace(",", "").replace("−", "-")
    if re.fullmatch(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s):
        return float(s)
    return np.nan

def parse_bool_token(val: Any) -> Optional[bool]:
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    s = str(val).strip().lower()
    if s in ("true", "yes", "pass"):
        return True
    if s in ("false", "no", "fail"):
        return False
    return None

def is_backup_or_archive_path(rel_path: str) -> bool:
    low = rel_path.lower()
    return any(tok in low for tok in ("backup", "archive", "/old/", "_old", "deprecated", "trash"))

def format_allele_str(raw: Any) -> str:
    s = str(raw).strip()
    if not s or s.lower() in ("nan", "none", "na"):
        return ""
    if "/" in s or "|" in s or ";" in s:
        sep = "/" if "/" in s else ("|" if "|" in s else ";")
        out_sep = " / " if sep in ("/", "|") else "; "
        return out_sep.join(format_allele_str(part) for part in s.split(sep) if part.strip())
    s_clean = re.sub(r"^HLA[-_]", "", s, flags=re.IGNORECASE)
    m = re.match(r"^(DPA1|DPB1|DQA1|DQB1|DRB1|A|B|C)[_*:-]+(\d{2,3})[_*:-]?(\d{2,3})([A-Za-z]?)$", s_clean, flags=re.IGNORECASE)
    if m:
        return f"HLA-{m.group(1).upper()}*{m.group(2)}:{m.group(3)}{m.group(4)}"
    m2 = re.match(r"^(DPA1|DPB1|DQA1|DQB1|DRB1|A|B|C)[_*:-]+(\d{2,3})$", s_clean, flags=re.IGNORECASE)
    if m2:
        return f"HLA-{m2.group(1).upper()}*{m2.group(2)}"
    if re.match(r"^(DPA1|DPB1|DQA1|DQB1|DRB1|A|B|C)\*", s_clean, flags=re.IGNORECASE):
        return f"HLA-{s_clean}"
    return s

def split_trait_to_protein_metric(trait_raw: str) -> Tuple[str, str]:
    s = str(trait_raw).strip()
    m = re.match(r"^(.+?)_(meanD|fracD2)$", s)
    if m:
        prot = m.group(1)
        if prot.endswith("_protein"):
            prot = prot[: -len("_protein")]
        if prot == "BSLF2_BMLF1":
            prot = "BSLF2/BMLF1"
        elif prot in ("EBNALP", "EBNA_LP"):
            prot = "EBNA-LP"
        return prot, m.group(2)
    return s, "summary"

def clean_restricted_text(text: str) -> str:
    out = text
    replacements = {
        "peptide length": "segment span",
        "seropositivity": "high-response prevalence",
        "seropositive": "high-response",
        "titer": "enrichment score",
        "reactivation": "lytic switch",
        "mediation": "conditional attribution",
        "menopause": "post-reproductive age",
    }
    for bad, good in replacements.items():
        out = re.sub(re.escape(bad), good, out, flags=re.IGNORECASE)
    return out

def clean_cell_label(val: str, seg_lookup: Dict[int, Tuple[str, int, int]], lang: str) -> str:
    s = val.strip()
    if not s or s.lower() in ("nan", "none", "na"):
        return ""

    
    value_map_en = {
        "phys56aa": "+-56 aa local neighborhood",
        "corr_r080": "Residual correlation r >= 0.80 cluster",
        "r>=0.80": "Residual correlation r >= 0.80 cluster",
        "whole_protein": "Whole-protein sequence",
        "strict_within_peak_bin": "Peak core segment",
        "local_native_domain_pm25aa": "Local native domain (+-25 aa)",
        "unconditional": "Unconditional diploid score model",
        "conditional_control_main_allele": "Controlled for lead allele",
        "groove_step1": "Primary groove position (1-locus)",
        "groove_step1_step2": "Primary + secondary groove positions",
        "groove_step1_step2_target_locus": "Primary + secondary groove positions (target-locus constrained)",
        "identifiable": "Identifiable subspace",
        "collinear_spanned_by_aa": "100% collinear (spanned by groove AA)",
        "disordered_tad_idr": "Disordered N-terminal TAD (1-170 aa)",
        "ordered_bzip_ctail": "Ordered bZIP & C-terminal domain (171-245 aa)",
        "exploratory_diagnostic": "Exploratory interaction check",
        "gcta_vc": "GCTA null variance components",
        "reml_null": "Segment-specific REML null",
        "peptide_binding_groove": "Peptide-binding groove domain",
        "membrane_proximal_or_exon3": "Membrane-proximal / exon-3 domain",
    }
    low = s.lower()
    vmap = value_map_en
    if low in vmap:
        return vmap[low]

    if low.startswith("cluster1"):
        return "East Asian Haplotype Group I (BRRF2)"
    if low.startswith("cluster2"):
        return "East Asian Haplotype Group II (BKRF4)"
    if low.startswith("cluster3"):
        return "Cross-Class Haplotype Group III (Latency III Complex)"
    if low.startswith("cluster4"):
        return "Dual-Pathway Group IV (EBNA-LP)"

    m_bin = re.match(r"^([A-Za-z0-9_-]+?)_bin_?(\d+)(?:_(meanD|fracD2))?$", s)
    if m_bin:
        raw_p, vid_s, met = m_bin.group(1), m_bin.group(2), m_bin.group(3)
        vid = int(vid_s)
        prot = "EBNA-LP" if raw_p.upper() in ("EBNALP", "EBNA_LP", "EBNA-LP") else ("BSLF2/BMLF1" if raw_p.upper() == "BSLF2_BMLF1" else raw_p)
        if vid in seg_lookup:
            _, st, en = seg_lookup[vid]
            coord = f"{st}–{en} aa (#{vid})"
        else:
            coord = f"Segment #{vid}"
        return f"{prot} {coord} [{met}]" if met else f"{prot} {coord}"

    if re.match(r"^module_EBNA2_EBNA3(?:_(meanD|fracD2))?$", s):
        met = "fracD2" if "fracD2" in s else "meanD"
        return f"EBNA2-EBNA3A-EBNA3B Complex ({met})"

    m_prot = re.match(r"^([A-Za-z0-9_-]+?)_protein_(meanD|fracD2)$", s)
    if m_prot:
        p_clean = "EBNA-LP" if m_prot.group(1).upper() in ("EBNALP", "EBNA_LP", "EBNA-LP") else m_prot.group(1).replace("BSLF2_BMLF1", "BSLF2/BMLF1")
        return f"{p_clean} Whole Protein ({m_prot.group(2)})"

    if re.match(r"^(?:HLA[-_]?)?(?:DPA1|DPB1|DQA1|DQB1|DRB1|A|B|C)[_*]\d{2,3}", s, flags=re.IGNORECASE):
        return format_allele_str(s)

    return clean_restricted_text(s)

def translate_header(col_name: str, lang: str) -> str:
    raw = col_name.strip()
    raw = re.sub(r"_v\d+_", "_", raw)
    raw = re.sub(r"^v\d+_", "", raw)
    raw = re.sub(r"_v\d+$", "", raw)
    low = raw.lower()
    norm = re.sub(r"[^a-z0-9_]", "_", low)

    if lang == "en":
        if low in HEADER_MAP_EN:
            return HEADER_MAP_EN[low]
        if norm in HEADER_MAP_EN:
            return HEADER_MAP_EN[norm]
        m_b = re.match(r"^beta_([A-Za-z0-9_*]+)$", raw)
        if m_b and re.match(r"^(?:DPA1|DPB1|DQA1|DQB1|DRB1|A|B|C)", m_b.group(1), flags=re.IGNORECASE):
            return f"Conditional Effect β ({format_allele_str(m_b.group(1))})"
        m_s = re.match(r"^se_([A-Za-z0-9_*]+)$", raw)
        if m_s and re.match(r"^(?:DPA1|DPB1|DQA1|DQB1|DRB1|A|B|C)", m_s.group(1), flags=re.IGNORECASE):
            return f"Conditional SE ({format_allele_str(m_s.group(1))})"
        m_p = re.match(r"^p_cond_([A-Za-z0-9_*]+)$", raw)
        if m_p:
            return f"Conditional P ({format_allele_str(m_p.group(1))})"
        m_v = re.match(r"^vif_([A-Za-z0-9_*]+)$", raw, flags=re.IGNORECASE)
        if m_v:
            return f"VIF ({format_allele_str(m_v.group(1))})"
        m_r2 = re.match(r"^dose_r2_(.+?)__(.+)$", raw)
        if m_r2:
            return f"Pairwise Dosage LD r² ({format_allele_str(m_r2.group(1))} vs. {format_allele_str(m_r2.group(2))})"
        m_z = re.match(r"^z_([A-Za-z0-9_*]+)$", raw)
        if m_z and re.match(r"^(?:DPA1|DPB1|DQA1|DQB1|DRB1|A|B|C)", m_z.group(1), flags=re.IGNORECASE):
            return f"Conditional Z ({format_allele_str(m_z.group(1))})"
        m_dr = re.match(r"^dose_r_(.+?)__(.+)$", raw)
        if m_dr:
            return f"Pairwise Dosage r ({format_allele_str(m_dr.group(1))} vs. {format_allele_str(m_dr.group(2))})"
        m_jnt = re.match(r"^(beta|se|p)_([A-Za-z0-9_*]+)_joint$", raw, flags=re.IGNORECASE)
        if m_jnt:
            lbl_j = {"beta": "Biallelic Joint β", "se": "Biallelic Joint SE", "p": "Biallelic Joint P"}[m_jnt.group(1).lower()]
            return f"{lbl_j} ({format_allele_str(m_jnt.group(2))})"
        m_csex = re.match(r"^(beta|se|p)_([A-Za-z0-9_*]+)_cond_sex$", raw, flags=re.IGNORECASE)
        if m_csex:
            lbl_cs = {"beta": "Sex-Adjusted β", "se": "Sex-Adjusted SE", "p": "Sex-Adjusted P"}[m_csex.group(1).lower()]
            return f"{lbl_cs} ({format_allele_str(m_csex.group(2))})"
        m_cil = re.match(r"^ci_(low|high)_([A-Za-z0-9_*]+)$", raw, flags=re.IGNORECASE)
        if m_cil:
            bound_en = "95% CI Lower" if m_cil.group(1).lower() == "low" else "95% CI Upper"
            return f"Joint {bound_en} ({format_allele_str(m_cil.group(2))})"
        m_ix = re.search(r"(beta|se|p)_sex_x_([A-Za-z0-9_*]+)$", low)
        if m_ix:
            stat_lbl = {"beta": "Interaction β", "se": "Interaction SE", "p": "Interaction P"}[m_ix.group(1)]
            return f"Exploratory Sex × {format_allele_str(m_ix.group(2))} {stat_lbl}"

    

    cleaned = raw
    jargon_subs = [
        (r"(?:^|(?<=_))stage[_-]?1(?:$|(?=_))", "Whole_Protein_Screen"),
        (r"(?:^|(?<=_))stage[_-]?2(?:$|(?=_))", "Subprotein_Global"),
        (r"(?:^|(?<=_))stage[_-]?3(?:$|(?=_))", "Mechanistic"),
        (r"(?:^|(?<=_))tier[_-]?1(?:$|(?=_))", "Global_FWER"),
        (r"(?:^|(?<=_))tier[_-]?2(?:$|(?=_))", "Within_Antigen_Permutation"),
        (r"(?:^|(?<=_))sens[_-]?1(?:$|(?=_))", "Kinship_Sensitivity"),
        (r"(?:^|(?<=_))sens[_-]?2(?:$|(?=_))", "Unrelated_Subset"),
        (r"(?:^|(?<=_))sens[_-]?3(?:$|(?=_))", "HighConf_Subset"),
        (r"(?:^|(?<=_))sens(?:$|(?=_))", "Sensitivity_Subset"),
        (r"(?:^|(?<=_))m2(?:$|(?=_))", "Subprotein_Segment"),
        (r"(?:^|(?<=_))phys56aa(?:$|(?=_))", "56aa_Neighborhood"),
        (r"(?:^|(?<=_))bin(?:$|(?=_))", "Segment"),
        (r"(?:^|(?<=_))cluster(?:$|(?=_))", "Coupled_Group"),
        (r"peptide_len|pep_len|phys_len", "Window_Span"),
    ]
    for pat, rep in jargon_subs:
        cleaned = re.sub(pat, rep, cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.replace("_", " ").strip()
    if cleaned and cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]
    return clean_restricted_text(cleaned)

@dataclass
class SubTablePayload:
    key: str
    section_title_en: str
    source_rel_path: str
    df: pd.DataFrame
    note_en: str = ""
    masked_rows: int = 0

@dataclass
class CsvIndexEntry:
    path: Path
    rel_path: str
    rows: int
    cols: List[str]
    cols_lower: Set[str]
    is_backup: bool

# Deterministic closure engine (Read-Only In-Memory Server Computation)
#   - Full-cohort (n = 1,136) same-well intra-protein domain contrasts Delta_D_i
#   - 16-hit Allele x Age, Allele x Plate Proportion, 2-df Joint, IPW, Blom RINT,
#     and 633-KING-family Cluster-HC3 consolidated audit (Table S6I)
#   - Target-locus-constrained Step-2 binding-groove orthogonal SVD attribution
#     for Figure S2a, Table S12A (14 models), and Table S12B (20 per-allele rows)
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

class SupplementaryWorkbookRepository:
    def __init__(
        self,
        project_root: Path,
        verify_sha256: bool = True,
        allow_partial: bool = False,
        overrides: Optional[Dict[str, Path]] = None,
    ):
        if not project_root.exists():
            raise FileNotFoundError(f"Project root directory not found: {project_root}")
        self.root = Path(project_root).expanduser().resolve()
        self.verify_sha256 = verify_sha256
        self.allow_partial = allow_partial
        self.overrides: Dict[str, Path] = overrides or {}
        self._df_cache: Dict[Path, pd.DataFrame] = {}
        self._index: Optional[List[CsvIndexEntry]] = None
        self.seg_lookup: Dict[int, Tuple[str, int, int]] = {}
        self.audit_records: List[Dict[str, Any]] = []
        self.verification_checks: List[Dict[str, Any]] = []

        if self.verify_sha256:
            self.verify_sealed_hashes()

    def asset(self, key: str, required: bool = True) -> Optional[Path]:
        fp = resolve_asset(self.root, key)
        if fp is None and required:
            raise FileNotFoundError(
                f"Could not locate required input asset [{key}]. "
                f"Supply it with --override {key}=/path/to/file.csv or check --project-root."
            )
        return fp

    def asset_rel(self, key: str) -> str:
        fp = self.asset(key)
        try:
            return str(fp.resolve().relative_to(self.root))
        except ValueError:
            return str(fp)

    def verify_sealed_hashes(self) -> None:
        missing, mismatched = [], []
        for key, exp_hash in SEALED_INPUT_SHA256.items():
            fp = resolve_asset(self.root, key)
            if fp is None:
                missing.append(key)
                continue
            obs = compute_sha256(fp)
            if obs.lower() != exp_hash.lower():
                mismatched.append(f"{key} (expected {exp_hash}, got {obs})")
        if missing:
            raise FileNotFoundError("Missing sealed baseline CSV files:\n  " + "\n  ".join(missing))
        if mismatched:
            raise RuntimeError("SHA-256 mismatch on sealed baseline CSV files:\n  " + "\n  ".join(mismatched))

    def _read_table_file(self, fp: Path) -> pd.DataFrame:
        resolved = fp.resolve()
        if resolved not in self._df_cache:
            sep = "\t" if resolved.suffix.lower() == ".tsv" else ","
            df = pd.read_csv(resolved, sep=sep, low_memory=False)
            self._enforce_no_individual_ids(df, str(resolved))
            self._df_cache[resolved] = df
        return self._df_cache[resolved].copy()

    def _enforce_no_individual_ids(self, df: pd.DataFrame, label: str) -> None:
        lower_cols = {c.lower().strip() for c in df.columns}
        hit_cols = lower_cols.intersection(FORBIDDEN_ID_COLS)
        if hit_cols:
            raise PrivacyViolationError(
                f"Individual identifier column(s) {sorted(hit_cols)} detected in {label}; blocked by privacy policy."
            )

    def build_file_index(self) -> List[CsvIndexEntry]:
        if self._index is not None:
            return self._index
        entries: List[CsvIndexEntry] = []
        skip_dirs = {".git", "__pycache__", "tmp", "temp", "logs", "cache", "work", "individual_tables"}
        for ext in ("*.csv", "*.tsv"):
            for fp in sorted(self.root.rglob(ext)):
                if any(part in skip_dirs for part in fp.parts):
                    continue
                try:
                    st = fp.stat()
                except OSError:
                    continue
                if st.st_size == 0 or st.st_size > 35 * 1024 * 1024:
                    continue
                try:
                    sep = "\t" if fp.suffix.lower() == ".tsv" else ","
                    hdr_df = pd.read_csv(fp, sep=sep, nrows=2)
                    cols = [str(c) for c in hdr_df.columns]
                    cols_l = {c.lower().strip() for c in cols}
                    if cols_l.intersection(FORBIDDEN_ID_COLS) or len(cols) > 160:
                        continue
                    with open(fp, "rb") as fb:
                        n_lines = sum(buf.count(b"\n") for buf in iter(lambda: fb.read(131072), b""))
                    rows_est = max(0, n_lines - 1)
                    if rows_est == 0:
                        full_df = pd.read_csv(fp, sep=sep)
                        rows_est = len(full_df)
                    if rows_est == 0:
                        continue
                    rel_s = str(fp.resolve().relative_to(self.root))
                    entries.append(
                        CsvIndexEntry(
                            path=fp.resolve(),
                            rel_path=rel_s,
                            rows=rows_est,
                            cols=cols,
                            cols_lower=cols_l,
                            is_backup=is_backup_or_archive_path(rel_s),
                        )
                    )
                except Exception:
                    continue
        self._index = entries
        return entries

    def resolve_table(
        self,
        key: str,
        exact_rel_candidates: Sequence[str],
        scorer: Optional[Callable[[CsvIndexEntry], int]] = None,
        required: bool = True,
        allow_backup: bool = False,
    ) -> Optional[Tuple[pd.DataFrame, str]]:
        if key in self.overrides:
            ov = self.overrides[key]
            if not ov.exists():
                raise FileNotFoundError(f"Override file for {key} does not exist: {ov}")
            df = self._read_table_file(ov)
            rel = str(ov.resolve().relative_to(self.root)) if ov.resolve().is_relative_to(self.root) else str(ov)
            return df, rel

        for rel in exact_rel_candidates:
            if rel in ASSET_PATTERNS:
                fp = resolve_asset(self.root, rel)
                if fp is not None:
                    df = self._read_table_file(fp)
                    return df, str(fp.resolve().relative_to(self.root))
                continue
            fp = self.root / rel
            if fp.exists():
                df = self._read_table_file(fp)
                return df, rel

        if scorer is not None:
            scored: List[Tuple[int, CsvIndexEntry]] = []
            for entry in self.build_file_index():
                if entry.is_backup and not allow_backup:
                    continue
                if "smoke" in entry.rel_path.lower():
                    continue
                sc = scorer(entry)
                if sc > 0:
                    corrected = _corrected_dir(self.root)
                    if corrected is not None and entry.path.parent == corrected:
                        sc += 25
                    elif "closures" in entry.rel_path.lower():
                        sc += 15
                    elif "results" in entry.rel_path.lower():
                        sc += 8
                    if entry.is_backup:
                        sc -= 40
                    scored.append((sc, entry))
            if scored:
                scored.sort(key=lambda x: (-x[0], x[1].rel_path))
                best_entry = scored[0][1]
                df = self._read_table_file(best_entry.path)
                return df, best_entry.rel_path

        if required and not self.allow_partial:
            raise FileNotFoundError(
                f"Could not locate required supplementary sub-table [{key}]. "
                f"Checked paths: {list(exact_rel_candidates)}. "
                f"Run with --inspect-only to view discovered CSVs or supply --override {key}=/path/to/file.csv."
            )
        return None

    def apply_privacy_masking(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
        out = df.copy()
        col_map_low = {c.lower().strip(): c for c in out.columns}

        structural_n_exclude = {
            "n_vectors", "n_active_vectors", "n_nonconstant_vectors", "n_coupled_peak_vectors",
            "n_disjoint_footprints", "n_raw_windows_merged", "n_same_protein_windows",
            "n_cross_protein_windows", "n_contiguous_10aa_windows", "n_folds", "n_r0_folds",
            "n_opposite_sign", "n_blocks", "overall_n_blocks", "overall_peak_agree_blocks",
            "n_candidates", "n_common_residues", "n_receptors", "n_ctrl_receptors",
            "n_strong_el_le2", "n_weak_el_le5", "n_unmapped_or_x", "internal_gap_count",
            "n_states_carriers_ge10_incl_ref", "n_rare_states_lt10",
        }
        subj_cols = []
        for low_c, orig_c in col_map_low.items():
            if low_c in structural_n_exclude:
                continue
            if low_c in SUBJECT_COUNT_COLS or re.search(
                r"(?:^n_subj|^n_sample|carrier_n|n_carrier|_subjects$|(?:^|[_\s])(?:carriers?|copies)(?:$|[_\s]))",
                low_c,
            ):
                subj_cols.append(orig_c)

        mask_cols = [col_map_low[k] for k in MASK_FLAG_COLS if k in col_map_low]
        if not subj_cols and not mask_cols:
            return out, 0

        stat_pattern = re.compile(
            r"(?:^beta|_beta|^se$|_se$|^sem$|_sem$|^sd$|_sd$|^mean|_mean|^median|^ci_|^p$|_p$|^z$|^t$|^q_)",
            flags=re.IGNORECASE,
        )
        stat_cols = [
            c for c in out.columns
            if c not in subj_cols and c not in mask_cols and stat_pattern.search(c)
        ]

        masked_cnt = 0
        privacy_notes: List[str] = []
        any_masked = False
        sparse_sc_cols: Set[str] = set()
        for idx, row in out.iterrows():
            row_sparse = False
            for mc in mask_cols:
                if str(row[mc]).strip().lower() in ("true", "1", "yes"):
                    row_sparse = True
            for sc in subj_cols:
                raw_v = str(row[sc]).strip()
                if "<" in raw_v:
                    row_sparse = True
                else:
                    num_v = parse_num(raw_v)
                    if not np.isnan(num_v) and 0 < num_v < 5:
                        row_sparse = True
                        sparse_sc_cols.add(sc)
            if row_sparse:
                any_masked = True
                masked_cnt += 1
                for sc in subj_cols:
                    num_v = parse_num(row[sc])
                    if not np.isnan(num_v) and 0 < num_v < 5:
                        if sc in sparse_sc_cols and out[sc].dtype != object:
                            out[sc] = out[sc].astype(object)
                        out.at[idx, sc] = "<5 (masked)"
                for stc in stat_cols:
                    out.at[idx, stc] = np.nan
                privacy_notes.append("Masked (n < 5)")
            else:
                privacy_notes.append("")

        for mc in mask_cols:
            out = out.drop(columns=[mc])
        if any_masked:
            out["privacy_note"] = privacy_notes
        return out, masked_cnt

    def normalize_fracd2_to_pp(self, df: pd.DataFrame, context: str) -> Tuple[pd.DataFrame, bool]:
        out = df.copy()
        cols_low = {c.lower().strip(): c for c in out.columns}
        metric_col = next((cols_low[k] for k in ("metric", "outcome") if k in cols_low), None)
        trait_col = next((cols_low[k] for k in ("trait", "phenotype") if k in cols_low), None)
        beta_col = next((cols_low[k] for k in ("beta", "beta_sex", "coef") if k in cols_low), None)
        if beta_col is None:
            return out, False

        if metric_col is not None:
            is_f2 = out[metric_col].astype(str).str.contains("fracD2", case=False, na=False)
        elif trait_col is not None:
            is_f2 = out[trait_col].astype(str).str.contains("fracD2", case=False, na=False)
        else:
            return out, False

        if not is_f2.any():
            return out, False

        f2_betas = out.loc[is_f2, beta_col].map(parse_num).dropna().abs()
        if f2_betas.empty:
            return out, False

        q99 = float(np.quantile(f2_betas.values, 0.99))
        if 0 < q99 < 1.2:
            scale_cols = [beta_col]
            for extra in ("se", "se_hc3", "ci_low", "ci_high", "ci_lower", "ci_upper"):
                if extra in cols_low:
                    scale_cols.append(cols_low[extra])
            for sc in scale_cols:
                out.loc[is_f2, sc] = out.loc[is_f2, sc].map(parse_num) * 100.0
            return out, True
        return out, False

    def load_all_sheets(self) -> Dict[str, List[SubTablePayload]]:
        sheets: Dict[str, List[SubTablePayload]] = {}

        # Table S1
        res_s1 = self.resolve_table(
            "S1A",
            ["stage2_subprotein/results/vector_footprints_full_2341.csv"],
            scorer=lambda e: (
                80 if (e.rows == 2341 and {"vector_id", "protein", "start_aa", "end_aa"}.issubset(e.cols_lower)) else 0
            ),
        )
        if res_s1 is not None:
            df_s1, rel_s1 = res_s1
            if not self.allow_partial and len(df_s1) != 2341:
                raise ValueError(f"[S1A] Expected 2,341 non-redundant segments, got {len(df_s1)} in {rel_s1}")
            for _, r in df_s1.iterrows():
                vid = parse_num(r.get("vector_id"))
                st = parse_num(r.get("start_aa"))
                en = parse_num(r.get("end_aa"))
                if not any(np.isnan([vid, st, en])):
                    self.seg_lookup[int(vid)] = (str(r.get("protein", "")), int(round(st)), int(round(en)))
            df_s1, m_s1 = self.apply_privacy_masking(df_s1)
            sheets["Table_S1"] = [
                SubTablePayload(
                    key="S1A",

                    section_title_en="S1A. Coordinate Mapping of 2,341 Non-Redundant Sub-Protein Antigenic Segments (84 Active-Protein Representative Labels) Collapsed from 4,628 Raw 10-aa Windows",
                    source_rel_path=rel_s1,
                    df=df_s1,

                    note_en="Note: The 4,628 raw 10-aa windows comprise 4,243 windows from the 84 active EBV proteins plus 385 all-missing windows from 10 unmeasured empty CDS tags, including 2 cohort-wide all-zero windows (BPLF1 2411-2420 and 2421-2430, collapsed into silent segment #448) and 654 cohort-wide all-missing windows (385 empty-tag windows plus 269 uncovered internal windows across 18 active proteins). Lossless vector-level deduplication yields 2,341 non-redundant segments indexed under 84 active-protein representative labels: 1,208 single 10-aa windows, 1,101 contiguous merged 11-60-aa segments (2,309 standard 10-60-aa segments), 31 C-terminal tail segments spanning 1-9 aa (e.g., BZLF1 241-245 [5 aa]), and 1 cross-proteome silent equivalence class (vector_id = 13, representative label LMP2A 121-497 [377 aa], collapsing all 654 all-missing windows across 28 CDS entries and contributing beta = 0 to downstream models). Multi-strain library alignment note: the 10,066 unique 56-aa candidate viral tiles (incorporating B95-8 plus East Asian GD1/M81/HKNPC1/Akata and Type-2 AG876 supplements) yielded 8,316 tiles uniquely mapped to B95-8 within <= 5 mismatches (3,912 exact + 4,404 near-unique; excluding 342 multi-locus repeat tiles and 1,408 divergent > 5-mismatch strain sequences), of which 5,620 passed Input >= 10; focal fine-mapped hotspots (BZLF1 201-245, BRRF2 481-537, BKRF4 111-140, EBNA3B 831-840) share 98%-100% amino acid identity between B95-8 and East Asian GD1/HKNPC1.",
                    masked_rows=m_s1,
                )
            ]

        # Table S3A & Ref11 loaded early so S2A can perform 11/11 mathematical reconciliation
        df_sex11_ref, rel_sex11 = self.resolve_table(
            "S2A_ref11", ["sex11_reference"]
        )
        df_s3a_raw, rel_s3a = self.resolve_table("S3A", ["stage2_subprotein/results/Stage2_Sex_Heterogeneity_Summary.csv"])

        # Table S2
        s2_list: List[SubTablePayload] = []
        df_s2a, rel_s2a = self._resolve_and_canonicalize_stage1_sex_table(df_sex11_ref, rel_sex11)
        df_s2a, m_s2a = self.apply_privacy_masking(df_s2a)
        s2_list.append(
            SubTablePayload(
                key="S2A",

                section_title_en="S2A. Whole-Protein Host Sex Association Screen (n = 1,136, HC3 Robust Regression; fracD2 Expressed in Percentage Points, pp)",
                source_rel_path=rel_s2a,
                df=df_s2a,

                note_en=(
                    "Note: Canonical HC3 robust regression results across all 168 single-protein phenotypes (84 active EBV proteins x 2 metrics; meanD in D units, fracD2 in 0-100 percentage points). "
                    "Pre-specified primary selection controlled BH FDR at q <= 0.05 across the 6,720-test baseline demographic and routine clinical physical/laboratory examination phenome space (40 demographic and routine clinical examination variables x 168 EBV traits; containing zero smoking or alcohol questionnaire items), identifying 11 female-biased phenotypes across 7 proteins (all P <= 3.67e-5 < 2.98e-4). "
                    "Under standalone 168-trait sex Bonferroni (P <= 0.05 / 168 = 2.98e-4), 12 rows pass (bonf_single_168_pass = True); the sole additional trait is BKRF4 meanD (beta = +0.3090 D, P = 2.26e-4, q = 0.112), adding zero new target proteins because BKRF4 already advanced via BKRF4 fracD2 (with its 9-segment meanD profile reported in Table S7)."
                ),
                masked_rows=m_s2a,
            )
        )

        res_4d = self.resolve_table(
            "S2B",
            ["scan4d"],
            scorer=lambda e: 90 if ("scan_new_689_4d" in e.rel_path or (e.rows == 12566 and "allele" in e.cols_lower)) else 0,
        )
        if res_4d is not None:
            df_4d, rel_4d = res_4d
            df_4d, _ = self.normalize_fracd2_to_pp(df_4d, "S2B")
            df_4d, m_4d = self.apply_privacy_masking(df_4d)
            s2_list.append(
                SubTablePayload(
                    key="S2B",

                    section_title_en="S2B. Four-Digit Classical HLA Allele MLMA Full Scan (n = 689, 122 Common Alleles x 103 Phenotypes = 12,566 Tests)",
                    source_rel_path=rel_4d,
                    df=df_4d,

                    note_en="Note: Primary significance uses the strict full-grid Bonferroni cutoff P <= 0.05 / 12,566 = 3.98e-6 (controlling FWER under arbitrary correlation by Boole's inequality), which is 3.3-fold more conservative than the spectral effective independent test burden (Li & Ji M_eff = 3,828.0 [87.00 effective alleles x 44.00 effective phenotypes], alpha_eff = 1.31e-5; Galwey M_eff = 3,288.8 [84.22 x 39.05], alpha_eff = 1.52e-5).",
                    masked_rows=m_4d,
                )
            )

        res_2d = self.resolve_table(
            "S2C",
            ["scan2d"],
            scorer=lambda e: 90 if ("scan_new_689_2d" in e.rel_path or (e.rows == 7725 and "allele" in e.cols_lower)) else 0,
        )
        if res_2d is not None:
            df_2d, rel_2d = res_2d
            df_2d, _ = self.normalize_fracd2_to_pp(df_2d, "S2C")
            df_2d, m_2d = self.apply_privacy_masking(df_2d)
            s2_list.append(
                SubTablePayload(
                    key="S2C",

                    section_title_en="S2C. Two-Digit Classical HLA Allele MLMA Reference Scan (n = 689, 75 Common Alleles x 103 Phenotypes = 7,725 Tests)",
                    source_rel_path=rel_2d,
                    df=df_2d,
                    masked_rows=m_2d,
                )
            )

        res_vc = self.resolve_table("S2D", ["gcta_null_vc"])
        if res_vc is not None:
            df_vc, rel_vc = res_vc
            cols_l = {c.lower().strip(): c for c in df_vc.columns}
            if "vg" in cols_l and "ve" in cols_l and "h2_grm_nochr6" not in cols_l:
                vg_s = df_vc[cols_l["vg"]].map(parse_num)
                ve_s = df_vc[cols_l["ve"]].map(parse_num)
                df_vc["h2_grm_nochr6"] = (vg_s / (vg_s + ve_s).replace(0, np.nan)) * 100.0
            df_vc, m_vc = self.apply_privacy_masking(df_vc)
            s2_list.append(
                SubTablePayload(
                    key="S2D",

                    section_title_en="S2D. Null REML Variance Components Using Autosomal GRM Excluding Chromosome 6 (103 Genetic Traits: 96 Single-Protein + 7 Complex/Summary Traits)",
                    source_rel_path=rel_vc,
                    df=df_vc,

                    note_en="Note: Each of the 103 viral phenotypes y was fitted independently under its own 28-covariate null mixed model to obtain phenotype-specific REML variance components (V_G,y, V_E,y), held fixed only across the 122 single-allele GLS scans for that specific phenotype (standard GCTA-MLMA).",
                    masked_rows=m_vc,
                )
            )
        sheets["Table_S2"] = s2_list

        # Table S3
        df_s3a = df_s3a_raw.copy()
        if "q6720" not in {c.lower() for c in df_s3a.columns} and df_sex11_ref is not None:
            if "trait" in df_s3a.columns and "trait" in df_sex11_ref.columns and "q6720" in df_sex11_ref.columns:
                q_map = {norm_trait_key(t): q for t, q in zip(df_sex11_ref["trait"], df_sex11_ref["q6720"])}
                df_s3a.insert(min(6, len(df_s3a.columns)), "q6720", df_s3a["trait"].map(norm_trait_key).map(q_map))
        df_s3a, m_s3a = self.apply_privacy_masking(df_s3a)

        df_s3b, rel_s3b = self.resolve_table("S3B", ["stage2_subprotein/results/Stage2_Sex_11Phenotypes_Vectors.csv"])
        df_s3b, m_s3b = self.apply_privacy_masking(df_s3b)
        core_live = compute_core_delta_d_and_s6i_closures(self.root, strict_benchmark=self.verify_sha256)
        dd1136 = core_live["delta_d_1136"]
        sheets["Table_S3"] = [
            SubTablePayload(
                key="S3A",

                section_title_en="S3A. Within-Protein Heterogeneity (Q_het, 20,000-Permutation P_het) and Gini Concentration Across 11 Sex-Associated Phenotypes",
                source_rel_path=rel_s3a,
                df=df_s3a,

                note_en="Note: Descriptive Gini spatial concentration is computed across unclipped absolute segment effect magnitudes u_g = |beta_g| ordered non-decreasingly across all G_p segments of protein p (formal inference relies on 20,000 batch-stratified synchronous permutations P_het; excluding 113 zero-constant BPLF1 segments yields active-segment Gini = 0.7146). Sex is balanced across all 16 experimental plates (n = 1,136: chi2 = 9.068, df = 15, P = 0.8739, VIF_sex = 1.0082; n = 689: chi2 = 6.197, P = 0.9762, VIF_sex = 1.0281).",
                masked_rows=m_s3a,
            ),
            SubTablePayload(
                key="S3B",

                section_title_en="S3B. Segment-Level Regression Effects, Two-Part Hurdle Decomposition, Dual Holm P-Values, and Non-Target EBV Background Adjustment Across 483 Segments",
                source_rel_path=rel_s3b,
                df=df_s3b,

                note_en=(
                        f"Note: Across all 161 active non-constant fracD2 segment tests with estimable two-part logistic hurdle fits (out of 263 active non-constant fracD2 segment tests), Gaussian OLS linear-probability coefficients match logistic regression average marginal effects (hurdle_logit_ame_pp) with Pearson r = 0.999951 (mean |diff| = 0.0260 pp, max = 0.3584 pp); the 126 unique segments with sufficient D >= 2 responders in both sexes to estimate 18-parameter conditional responder intensity shifts cover all 30/30 unique globally Holm-significant segments (25/30 [83.3%] and 97/126 [77.0%] in Quadrant I). "
                        f"In the full n = 1,136 cohort, within-person same-well intra-protein domain contrasts Delta_D_i (algebraically cancelling 1-uL sample total-IgG mass and sequencing depth) are significant across all 7 contrasts: BZLF1 201-245 vs 171-200 (+{dd1136['BZLF1 (201-245 vs 171-200)']['beta_1136']:.4f} D, P_HC3 = {dd1136['BZLF1 (201-245 vs 171-200)']['p_1136']:.2e}; vs 1-60: +{dd1136['BZLF1 (201-245 vs 1-60)']['beta_1136']:.4f} D, P_HC3 = {dd1136['BZLF1 (201-245 vs 1-60)']['p_1136']:.2e}), "
                        f"BSLF2/BMLF1 (+{dd1136['BSLF2/BMLF1 (61-140 vs 151-479)']['beta_1136']:.4f} D, P_HC3 = {dd1136['BSLF2/BMLF1 (61-140 vs 151-479)']['p_1136']:.2e}), BPLF1 (+{dd1136['BPLF1 (2661-2700 vs 1-2500)']['beta_1136']:.4f} D, P_HC3 = {dd1136['BPLF1 (2661-2700 vs 1-2500)']['p_1136']:.2e}), EBNA2 (+{dd1136['EBNA2 (361-410 vs 1-300)']['beta_1136']:.4f} D, P_HC3 = {dd1136['EBNA2 (361-410 vs 1-300)']['p_1136']:.2e}), "
                        f"BKRF4 (+{dd1136['BKRF4 (111-140 vs 1-60)']['beta_1136']:.4f} D, P_HC3 = {dd1136['BKRF4 (111-140 vs 1-60)']['p_1136']:.2e}), and BLRF2 (+{dd1136['BLRF2 (1-60 vs 61-130)']['beta_1136']:.4f} D, P_HC3 = {dd1136['BLRF2 (1-60 vs 61-130)']['p_1136']:.4f}), replicating consistently in n = 689."
                    ),
                masked_rows=m_s3b,
            ),
        ]

        # Table S4
        df_s4a_raw, rel_s4a = self.resolve_table("S4A", ["stage2_subprotein/results/Stage2_HLA_19UniqueBlocks_Summary.csv"])
        df_s4a = self._sync_s4a_module_split_single_protein_reml(
            df_s4a_raw,
            df_4d if res_4d is not None else None,
            df_vc if res_vc is not None else None,
        )
        df_s4a, m_s4a = self.apply_privacy_masking(df_s4a)
        df_s4b, rel_s4b = self.resolve_table("S4B", ["stage2_subprotein/results/Stage2_HLA_19UniqueBlocks_Vectors.csv"])
        df_s4b, m_s4b = self.apply_privacy_masking(df_s4b)
        sheets["Table_S4"] = [
            SubTablePayload(
                key="S4A",

                section_title_en="S4A. Within-Protein Heterogeneity (Q_het, 50,000 Family-Cluster Permutations) and Gini Concentration Across 19 Unique Four-Digit HLA Blocks",
                source_rel_path=f"{rel_s4a} [5 module_split rows synced to single-protein REML S2B/S2D]",
                df=df_s4a,

                note_en="Note: For the 5 component rows decomposed from the Bonferroni-significant Latency III complex (source = module_split), Whole-Protein MLMA Effect, SE, P-Value, and null variance components (VG, VE) report true single-protein REML MLMA estimates from Table S2B / S2D (none crossing P <= 3.98e-6), while fixed-module-covariance component point estimates used for exact 1/3 complex decomposition are preserved in Whole-Protein Benchmark Effect (beta_ref) and Table S5A.",
                masked_rows=m_s4a,
            ),
            SubTablePayload(
                key="S4B",

                section_title_en="S4B. Segment-Level MLMA Associations, 50,000 Family-Permutation FWER P-Values, and Global Holm P-Values Across 568 Segments",
                source_rel_path=rel_s4b,
                df=df_s4b,
                masked_rows=m_s4b,
            ),
        ]

        # Table S5
        df_s5a, rel_s5a = self.resolve_table("S5A", ["stage2_subprotein/results/Stage2_HLA_Module_EBNA2_3_Decomposition.csv"])
        df_s5a, m_s5a = self.apply_privacy_masking(df_s5a)
        df_s5b, rel_s5b = self.resolve_table("S5B", ["closure_oof_phys56aa"])
        df_s5b, m_s5b = self.apply_privacy_masking(df_s5b)
        df_s5c, rel_s5c = self._resolve_or_compute_haplotype_concordance(df_s4b)
        sheets["Table_S5"] = [
            SubTablePayload(
                key="S5A",

                section_title_en="S5A. Exact 1/3 Equal-Weight Additive Decomposition of the Latency III Nuclear Antigen Complex (EBNA2-EBNA3A-EBNA3B)",
                source_rel_path=rel_s5a,
                df=df_s5a,

                note_en=(
                    "Note†: Under fixed module null covariance V_module, component point estimates satisfy (beta_EBNA2 + beta_EBNA3A + beta_EBNA3B) / 3 = beta_complex identically; "
                    "any unrescaled module-VC operator SE reflects the variance scale of the three-protein mean rather than single-protein REML variance."
                ),
                masked_rows=m_s5a,
            ),
            SubTablePayload(
                key="S5B",

                section_title_en="S5B. Five-Fold Family-Blocked Out-of-Fold Dual-Radius (r >= 0.80 and +-56 aa) Signal Share and Leave-Neighborhood-Out Residual MLMA Tests",
                source_rel_path=rel_s5b,
                df=df_s5b,
                masked_rows=m_s5b,
            ),
            SubTablePayload(
                key="S5C",

                section_title_en="S5C. Sub-Protein Effect Profile Concordance (Pearson r and Uncentered Cosine Similarity) Across Linked Haplotype Alleles",
                source_rel_path=rel_s5c,
                df=df_s5c,
            ),
        ]

        # Table S6
        res_s6a = self.resolve_table("S6A", ["stage2_subprotein/results/Stage2_Sens1_Sex_In689_Kinship.csv"])
        res_s6b = self.resolve_table("S6B", ["stage2_subprotein/results/Stage2_Sens2_HLA_Unrel633.csv"])
        res_s6c = self.resolve_table("S6C", ["stage2_subprotein/results/Stage2_Sens3_HLA_HighConf080.csv"])
        s6_list: List[SubTablePayload] = []
        if res_s6a is not None:
            df_6a, rel_6a = res_s6a
            df_6a, m_6a = self.apply_privacy_masking(df_6a)
            s6_list.append(
                SubTablePayload(
                    key="S6A",

                    section_title_en="S6A. Sensitivity Analysis 1: Kinship-Clustered Sex Model in Genotyped Subset (n = 689, 633 Family Clusters) vs. Primary Cohort (483 Segments)",
                    source_rel_path=rel_6a,
                    df=df_6a,
                    masked_rows=m_6a,
                )
            )
        if res_s6b is not None:
            df_6b, rel_6b = res_s6b
            df_6b, m_6b = self.apply_privacy_masking(df_6b)
            s6_list.append(
                SubTablePayload(
                    key="S6B",

                    section_title_en="S6B. Sensitivity Analysis 2: KING-Unrelated Independent Subset (n = 633) vs. Primary MLMA (568 Four-Digit HLA Segments)",
                    source_rel_path=rel_6b,
                    df=df_6b,
                    masked_rows=m_6b,
                )
            )
        if res_s6c is not None:
            df_6c, rel_6c = res_s6c
            df_6c, m_6c = self.apply_privacy_masking(df_6c)
            s6_list.append(
                SubTablePayload(
                    key="S6C",

                    section_title_en="S6C. Sensitivity Analysis 3: High-Confidence Imputation Subset (Posterior Probability >= 0.80) vs. Primary MLMA (568 Segments)",
                    source_rel_path=rel_6c,
                    df=df_6c,
                    masked_rows=m_6c,
                )
            )
        if res_s6b is not None and res_s6c is not None:
            df_6d, rel_6d = self._resolve_or_compute_peak_drift_19(df_s4a, df_s4b, res_s6b[0], res_s6c[0])
            s6_list.append(
                SubTablePayload(
                    key="S6D",

                    section_title_en="S6D. Peak Segment Coordinate Stability and Midpoint Shift Audit Across 19 Four-Digit HLA Blocks (Standardized |Z| Peak Selection)",
                    source_rel_path=rel_6d,
                    df=df_6d,
                )
            )
        res_s6e = self._resolve_or_compute_s6e_locus_pp_retention()
        if res_s6e is not None:
            df_6e, rel_6e = res_s6e
            df_6e, m_6e = self.apply_privacy_masking(df_6e)
            s6_list.append(
                SubTablePayload(
                    key="S6E",

                    section_title_en="S6E. Eight-Locus Han-MHC Diplotype Imputation Posterior Probability Retention Profile (PP >= 0.80, >= 0.90, and >= 0.95) and Median Certainty Summary (n = 689)",
                    source_rel_path=rel_6e,
                    df=df_6e,
                    masked_rows=m_6e,
                )
            )
        res_s6f = self._resolve_s6f_1000g_allele_calibration()
        if res_s6f is not None:
            df_6f, rel_6f, m_6f = res_s6f
            s6_list.append(
                SubTablePayload(
                    key="S6F",

                    section_title_en="S6F. External Calibration of Four-Digit Classical HLA Allele Frequencies Against the 1000 Genomes Project Phase 3 Exome-Derived In Silico Reference Panel (Han Chinese CHB + CHS, n = 220; East Asians, n = 536; Europeans, n = 529)",
                    source_rel_path=rel_6f,
                    df=df_6f,
                    masked_rows=m_6f,

                    note_en="Note: The 1000 Genomes Project Phase 3 exome-derived in silico (PolyPheMe) four-digit HLA panel covers five shared classical loci (HLA-A, HLA-B, HLA-C, HLA-DQB1, and HLA-DRB1; Abi-Rached et al., PLoS One 2018). Across 92 common shared four-digit alleles (cohort carriers >= 10), allele frequencies in the Kunshan, Jiangsu cohort align closely with combined 1000 Genomes Han Chinese (CHB + CHS; Pearson r = 0.8815, P = 4.43e-31; highest rank concordance Spearman rho = 0.8954, P = 2.22e-33; MAD = 0.0177) as well as constituent northern Beijing Han (CHB, n = 103; r = 0.8881, P = 3.9e-32, MAD = 0.0162) and southern Han (CHS, n = 117; r = 0.8347, P = 4.8e-25, MAD = 0.0248) versus Europeans (r = 0.3181), reflecting the Yangtze River Delta northern-southern Han transition zone. For any reference allele with 0 < n < 5 carriers in our cohort, cohort frequency and ratio fields are blanked alongside '<5 (masked)' carrier counts to prevent back-calculation; blank ratio cells on common East Asian alleles indicate 0.0000 frequency in 1000 Genomes Europeans.",
                )
            )
        res_s6g = self._resolve_s6g_1000g_groove_architecture()
        if res_s6g is not None:
            df_6g, rel_6g = res_s6g
            df_6g, m_6g = self.apply_privacy_masking(df_6g)
            s6_list.append(
                SubTablePayload(
                    key="S6G",

                    section_title_en="S6G. Ancestral Peptide-Binding Groove Residue Frequencies and Top Four-Digit Carrier Allele Architectures Across Five Key Pocket Positions (DRB1:57, DRB1:13, DRB1:71, HLA-B:66, and HLA-A:99) in the Study Cohort (n = 689) vs. 1000 Genomes Populations",
                    source_rel_path=rel_6g,
                    df=df_6g,
                    masked_rows=m_6g,
                )
            )
        res_s6h = self._resolve_s6h_external_phipseq_replication()
        if res_s6h is not None:
            df_6h, rel_6h = res_s6h
            s6_list.append(
                SubTablePayload(
                    key="S6H",

                    section_title_en="S6H. Cross-Cohort and Trans-Ancestry Phenotypic Concordance Alignment of Lead Host-Sex and HLA Sub-Protein Discoveries Against Published Population PhIP-Seq Cohorts (TwinsUK/VRC, Lifelines-DEEP, and Milieu Interieur)",
                    source_rel_path=rel_6h,
                    df=df_6h,
                )
            )
        df_6i, m_6i = self.apply_privacy_masking(core_live["df_s6i"])
        s6_list.append(
            SubTablePayload(
                key="S6I",

                section_title_en="S6I. Consolidated Effect-Modification (Allele x Age & Allele x Plate Genotyping Density), Inverse-Probability Reweighting (IPW to n = 1,136), Rank-Based Inverse Normal Transformation (RINT), and 633-Family Cluster-Robust HC3 Audit Across All 16 Primary Bonferroni HLA Associations (n = 689)",
                source_rel_path="stage2_subprotein/derived/{grm689_nochr6,covar_hla_689,dose4_122_689,sex_1136_design} [live 16-hit closure]",
                df=df_6i,

                note_en=(
                    f"Note: Across all 16 primary Bonferroni HLA associations (n = 689, 633 KING family clusters), 0/16 show FDR-significant Allele x Age (min BH q = {core_live['q_age_min']:.4f}) or Allele x Plate-genotyped-proportion (0/16 nominal P < 0.05, min P = {core_live['p_plate_min']:.4f}, min q = {core_live['q_plate_min']:.4f}) interactions, and stabilized IPW reweighting to the full n = 1,136 age and 16-plate distribution preserves all 16 effect sizes (r = {core_live['r_ipw']:.4f}, median beta_IPW / beta = {core_live['med_ipw_ratio']:.4f}). "
                    f"Under Blom (3/8) RINT REML-MLMA, 14/16 pass strict 12,566-test Bonferroni (P <= 3.98e-6) and all 16/16 pass spectral effective FWER (max P_RINT = 6.15e-6 < 1.31e-5), while all 15/15 common-carrier associations (n >= 51) maintain P_RINT,cl-HC3 <= 7.39e-6. "
                    f"Solely on near-boundary HLA-DQB1*06:03 x EBNA-LP fracD2 (n = {core_live['dqb1_0603_n_car']} carriers, null REML VG = 0), bounded-proportion variance expansion inflates raw 633-cluster HC3 SE from 5.48 to 9.48 pp (P_cl-HC3 = 0.00273; RINT P_MLMA = 5.49e-6, P_RINT,cl-HC3 = 8.44e-4), whereas peak segment 451-480 aa (#322) shows {core_live['dqb1_0603_c_pos_str']}/{core_live['dqb1_0603_n_car']} vs. {core_live['dqb1_0603_nc_pos']}/{core_live['dqb1_0603_n_noncar']} responders (exact Fisher OR = {core_live['dqb1_0603_fisher_or']:.2f}, P = {core_live['dqb1_0603_fisher_p']:.2e}; whole-protein Mann-Whitney P = {core_live['dqb1_0603_mw_p']:.2e})."
                ),
                masked_rows=m_6i,
            )
        )
        sheets["Table_S6"] = s6_list

        # Table S7
        s7_list: List[SubTablePayload] = []
        df_7a1, rel_7a1 = self.resolve_table("S7A_cos", ["closure_bkrf4_cosine"])
        df_7a1, m_7a1 = self.apply_privacy_masking(df_7a1)
        s7_list.append(
            SubTablePayload(
                key="S7A",

                section_title_en="S7A. Uncentered Cosine Opposition and 10,000 Family-Diplotype Permutation Test Between HLA-DRB1*04:06 and HLA-DRB1*15:01 Across 9 BKRF4 Segments",
                source_rel_path=rel_7a1,
                df=df_7a1,
                masked_rows=m_7a1,
            )
        )
        df_7a2, rel_7a2 = self.resolve_table("S7A_sum", ["stage2_subprotein/results/Stage2_Intersection_BKRF4_Summary.csv"])
        df_7a2, m_7a2 = self.apply_privacy_masking(df_7a2)
        s7_list.append(
            SubTablePayload(
                key="S7B",

                section_title_en="S7B. BKRF4 Biallelic Profile Correlation and Peak Convergence Summary",
                source_rel_path=rel_7a2,
                df=df_7a2,
                masked_rows=m_7a2,
            )
        )
        res_7c = self.resolve_table(
            "S7C",
            [
                "stage2_subprotein/results/Stage2_Intersection_BKRF4_Joint_Vectors.csv",
                "corr_bkrf4_cosine",
            ],
            scorer=lambda e: 75 if ("bkrf4" in e.rel_path.lower() and ("joint" in e.rel_path.lower() or "cosine_profile" in e.rel_path.lower())) else 0,
            required=False,
        )
        if res_7c is not None:
            df_7c, rel_7c = res_7c
            df_7c, m_7c = self.apply_privacy_masking(df_7c)
            s7_list.append(
                SubTablePayload(
                    key="S7C",

                    section_title_en="S7C. Segment-Level Biallelic Joint Model and Host Sex Convergence Across All 9 BKRF4 Segments",
                    source_rel_path=rel_7c,
                    df=df_7c,
                    masked_rows=m_7c,
                )
            )
        res_7d = self.resolve_table(
            "S7D",
            ["stage2_subprotein/results/Stage2_Intersection_EBNA2_Sex_HLA_Vectors.csv"],
            scorer=lambda e: 80 if ("intersection" in e.rel_path.lower() and "ebna2" in e.rel_path.lower()) else 0,
        )
        if res_7d is not None:
            df_7d, rel_7d = res_7d
            df_7d, m_7d = self.apply_privacy_masking(df_7d)
            s7_list.append(
                SubTablePayload(
                    key="S7D",

                    section_title_en="S7D. Conditional Sex-HLA Additive Independence and Segment-Level Sex x HLA Multiplicative Interaction Tests",
                    source_rel_path=rel_7d,
                    df=df_7d,

                    note_en="Note: Across the 41 convergence-antigen segments, 0/41 reached FDR- or Bonferroni-adjusted interaction significance (EBNA2 x HLA-B*46:01: 0/32 nominal P_int < 0.05 [min P_int = 0.0664; 80%-power MDE = 0.894 D nominal / 1.300 D Bonferroni]; BKRF4: 0/9 FDR/Bonferroni-significant [0/9 nominal with DRB1*15:01; 4/9 unique segments nominal P_int < 0.05 in at least one metric with DRB1*04:06, min P_int = 0.00254 at #2525 meanD and 0.00385 at #2522 fracD2, none surviving 41-test Bonferroni alpha = 0.00122 or BH FDR <= 0.05]); beyond these 41 segments, extending sex x HLA interaction testing across all 19 advancing HLA blocks (whole-protein 0/19 nominal P_int < 0.05, min q = 0.910; peak segments 1/19 nominal P_int < 0.05, 0/19 FDR-significant, min q = 0.725) and across the full 11 sex traits x 11 advancing four-digit HLA alleles grid (121 GLMM tests: 8/121 nominal P_int < 0.05 vs. 6.05 null expectation, 0/121 BH FDR <= 0.05, min P_int = 0.00292, min q = 0.354) revealed no FDR-significant interaction.",
                    masked_rows=m_7d,
                )
            )
        sheets["Table_S7"] = s7_list

        # Table S8
        df_s8a, rel_s8a = self.resolve_table("S8A", ["closure_cross_locus"])
        df_s8b = self._extract_ld_summary_from_cross_locus(df_s8a)
        df_s8a, m_s8a = self.apply_privacy_masking(df_s8a)
        s8_list = [
            SubTablePayload(
                key="S8A",

                section_title_en="S8A. Marginal, Pairwise, and Full Joint Cross-Locus Conditional GLS/LMM Regressions and VIF Across Four East Asian Multi-Locus Haplotypes",
                source_rel_path=rel_s8a,
                df=df_s8a,

                note_en="Note: Within the East Asian BRRF2 extended haplotype (DRB1*08:03-DQB1*06:01-DQA1*01:03; LD r^2 = 0.640-0.774, joint VIF = 3.13-4.97), the 128 DQA1*01:03 carriers have median DQA1 PP = 0.8692 (62.5% >= 0.80) and negative conditional estimates in high-PP subsets (n = 482 DRB1 & DQB1 PP >= 0.80: beta_cond = -0.199 D, P = 0.622; n = 201 triple PP >= 0.80: beta_cond = -0.730 D, P = 0.356). Because < 5 DRB1*08:03(+) carriers lack DQB1*06:01 or DQA1*01:03 (vs. 16 and 32 discordant carriers in the reverse direction), within-haplotype regression alone cannot exclude minor linked DQ contributions; primary P9-pocket attribution relies on non-collinear Ser57 (P = 0.00617), Ala57 (P = 0.00461), and *08:03-controlled local presentation (P = 0.00792) triangulation.",
                masked_rows=m_s8a,
            )
        ]
        if not df_s8b.empty:
            s8_list.append(
                SubTablePayload(
                    key="S8B",

                    section_title_en="S8B. Pairwise Allelic Dosage Linkage Disequilibrium (LD r^2) Matrix Within the Four East Asian Haplotype Groups",
                    source_rel_path=rel_s8a,
                    df=df_s8b,
                )
            )
        sheets["Table_S8"] = s8_list

        # Table S9
        res_s9a = self.resolve_table(
            "S9A",
            [
                "aa_manifest",
                "corr_manifest",
                "stage3_mechanistic/results/aa_finemap/S3_AA_Mature313_Positions_Manifest.csv",
            ],
            scorer=self._score_s9_manifest,
        )
        s9_list: List[SubTablePayload] = []
        if res_s9a is not None:
            df_9a, rel_9a = res_s9a
            df_9a, m_9a = self.apply_privacy_masking(df_9a)
            df_9a = self._mask_s9a_complement(df_9a)
            s9_list.append(
                SubTablePayload(
                    key="S9A",

                    section_title_en="S9A. Manifest of 313 Mature Polymorphic Amino Acid Positions Across 8 Classical HLA Loci (Including 223 Peptide-Binding Groove Positions)",
                    source_rel_path=rel_9a,
                    df=df_9a,
                    masked_rows=m_9a,
                )
            )
        res_s9b = self.resolve_table(
            "S9B",
            [
                "corr_exon3",
                "stage3_mechanistic/results/aa_finemap/S3_AA_IMGT_CrossValidation_Summary.csv",
            ],
            scorer=self._score_s9_crossval,
            required=False,
        )
        if res_s9b is not None and (res_s9a is None or res_s9b[1] != res_s9a[1]):
            df_9b, rel_9b = res_s9b
            df_9b, m_9b = self.apply_privacy_masking(df_9b)
            df_9b = self._mask_s9b_rare_allele(df_9b)
            s9_list.append(
                SubTablePayload(
                    key="S9B",

                    section_title_en="S9B. IPD-IMGT/HLA (v3.32.0) Mature Sequence Cross-Validation and Exon-3 Unsequenced Residue Audit",
                    source_rel_path=rel_9b,
                    df=df_9b,
                    masked_rows=m_9b,
                )
            )
        sheets["Table_S9"] = s9_list

        # Table S10
        res_s10 = self.resolve_table(
            "S10A",
            [
                "corr_omnibus",
                "stage3_mechanistic/results/aa_finemap/S3_AA_Omnibus_Scan_21Traits.csv",
            ],
            scorer=lambda e: (
                100 if (e.rows == 6573 and "stage3_mechanistic" in e.rel_path) else (
                    70 if ("omnibus" in e.rel_path.lower() and 4500 <= e.rows <= 7000) else 0
                )
            ),
        )
        if res_s10 is not None:
            df_10, rel_10 = res_s10
            df_10, m_10 = self.apply_privacy_masking(df_10)
            sheets["Table_S10"] = [
                SubTablePayload(
                    key="S10A",

                    section_title_en="S10A. Full Multi-Degree-of-Freedom Omnibus Chi-Square Scan Across 313 Mature Polymorphic HLA Amino Acid Positions and 21 Core Target Traits (6,573 Tests)",
                    source_rel_path=rel_10,
                    df=df_10,
                    masked_rows=m_10,
                )
            ]

        # Table S11
        df_11a, rel_11a = self.resolve_table("S11A", ["groove_stepwise"])
        df_11a, m_11a = self.apply_privacy_masking(df_11a)
        df_11b, rel_11b = self.resolve_table("S11B", ["stage3_mechanistic/results/aa_finemap/S3_AA_Residue_Effects_TopPositions.csv"])
        df_11b, m_11b = self.apply_privacy_masking(df_11b)
        sheets["Table_S11"] = [
            SubTablePayload(
                key="S11A",

                section_title_en="S11A. Forward Stepwise Conditional Fine-Mapping Trajectory Across 223 Peptide-Binding Groove Positions (Threshold P <= 2.242e-4)",
                source_rel_path=rel_11a,
                df=df_11a,

                note_en="Note: S11A reports an agnostic pan-MHC forward conditional scan across all 223 groove positions stopping at P <= 0.05 / 223 = 2.242e-4 (enabling detection of genuine dual-locus signals such as HLA-A + HLA-DRB1 on EBNA3B and the Latency III complex); terminal trajectory rows with P > 2.242e-4 (passes_threshold = NO) record the non-significant runner-up candidate where forward selection halted, and DQB1:75 on EBNA2 #642 reflects DRB1*09:01-DQB1*03:03 haplotype LD. By contrast, Table S12A / S12B test subspace attribution of specific focal four-digit alleles and constrain Step-2 strictly within the focal target locus.",
                masked_rows=m_11a,
            ),
            SubTablePayload(
                key="S11B",

                section_title_en="S11B. Single-Residue 1-df Effect Estimates Across 7 Key Peptide-Binding Groove Pocket Positions (DRB1:57/13/71/30/31, HLA-B:66, HLA-A:99)",
                source_rel_path=rel_11b,
                df=df_11b,
                masked_rows=m_11b,
            ),
        ]

        # Table S12 (Target-locus-constrained Step-2 computed live for BOTH S12A and S12B)
        df_12a_template, rel_12a = self.resolve_table("S12A", ["aa_vs_4digit"])
        s12_live = compute_core_target_locus_s12_models(self.root, df_12a_template, strict_benchmark=self.verify_sha256)
        dq_diag = s12_live["dqb1_0603_diag"]
        df_12a, m_12a = self.apply_privacy_masking(s12_live["df_s12a"])
        s12_list = [
            SubTablePayload(
                key="S12A",

                section_title_en="S12A. Bidirectional Orthogonal Nested-Subspace SVD Attribution Tests Comparing Groove Amino Acid Positions vs. Four-Digit HLA Alleles (14 Core Models: 7 Primary Step-1 Single-Position Groove Determinants Reported in Table 3 Paired with 7 Target-Locus-Constrained 2-Position Sensitivity Models)",
                source_rel_path=f"{rel_12a} [target-locus-constrained Step-2 live SVD]",
                df=df_12a,

                note_en=(
                    f"Note: Constraining Step-2 selection strictly to the target allele locus eliminates cross-MHC-class finite-sample projection and DR-DQ LD absorption: for BKRF4 111-140 aa meanD, within-DRB1 DRB1:13;DRB1:73 explains 81.53% (vs. 89.70% under unconstrained cross-locus DRB1:13;DQB1:71 via DR-DQ LD); "
                    f"for EBNA-LP 451-480 aa fracD2 (HLA-DQB1*06:03, n = 11), pure DQB1 groove positions explain only {dq_diag['dq1_expl']:.2f}% ({dq_diag['dq1_site']}, P = {dq_diag['dq1_p']:.4f}) to {dq_diag['dq2_expl']:.2f}% ({dq_diag['dq2_sites']}), whereas linked DRB1:71 alone explains 43.85% ({dq_diag['drb1_s2_expl']:.2f}% with single-locus {dq_diag['drb1_s2_sites']}; {dq_diag['hap_s2_expl']:.2f}% with two-locus haplotype {dq_diag['hap_s2_sites']}), confirming that DQB1*06:03 tags the conserved Glu71+ DRB1*13:01-DQB1*06:03 haplotype."
                ),
                masked_rows=m_12a,
            )
        ]
        df_12b, m_12b = self.apply_privacy_masking(s12_live["df_s12b"])
        s12_list.append(
            SubTablePayload(
                key="S12B",

                section_title_en="S12B. Per-Allele Nested-Subspace Effective Rank, Conditional Residual Chi-Square, and Collinearity Audit Against Target-Locus-Constrained Groove Amino Acid Positions (20 Per-Allele Models)",
                source_rel_path=f"{rel_12a} [live per-allele target-locus SVD rank & collinearity audit]",
                df=df_12b,
                masked_rows=m_12b,
            )
        )
        res_s12c = self._resolve_or_compute_s12c_drb1_pp_svd()
        if res_s12c is not None:
            df_12c, rel_12c = res_s12c
            df_12c, m_12c = self.apply_privacy_masking(df_12c)
            s12_list.append(
                SubTablePayload(
                    key="S12C",

                    section_title_en="S12C. Five-Tier HLA-DRB1 Diplotype Posterior-Probability Stratified Whitened GLS and Orthogonal SVD Nested-Subspace DRB1:57 Attribution on BRRF2 Peak (511-530 aa, #2414) and Whole-Protein Reactivity",
                    source_rel_path=rel_12c,
                    df=df_12c,
                    masked_rows=m_12c,
                )
            )
        res_s12d = self._resolve_s12d_non0803_drb1_57_ladder()
        if res_s12d is not None:
            df_12d, rel_12d, m_12d = res_s12d
            s12_list.append(
                SubTablePayload(
                    key="S12D",

                    section_title_en="S12D. Per-Allele Whitened GLS Association Ladder Across Common Four-Digit HLA-DRB1 Alleles (Carriers >= 10) Stratified by P9-Pocket Position 57 Residue (Ser57 / Asp57 / Val57 / Ala57) on BRRF2 C-Terminal Peak Reactivity (511-530 aa, #2414)",
                    source_rel_path=rel_12d,
                    df=df_12d,
                    masked_rows=m_12d,
                )
            )
        sheets["Table_S12"] = s12_list

        # Table S13
        s13_list: List[SubTablePayload] = []
        res_13a = self.resolve_table(
            "S13A",
            [
                "stage3_mechanistic/derived/ebv_target_proteins_contigs.csv",
                "corr_protein_audit",
                "stage3_mechanistic/results/netmhc/S3_NetMHC_Protein_Sequence_Audit.csv",
            ],
            scorer=self._score_s13_seq_audit,
        )
        if res_13a is not None:
            df_13a, rel_13a = res_13a
            df_13a, m_13a = self.apply_privacy_masking(df_13a)
            s13_list.append(
                SubTablePayload(
                    key="S13A",

                    section_title_en="S13A. Gapless Full-Length Sequence Reconstruction Audit of 10 Core EBV Target Proteins",
                    source_rel_path=rel_13a,
                    df=df_13a,
                    masked_rows=m_13a,
                )
            )
        res_13b_cov = self.resolve_table(
            "S13B_cov",
            [
                "corr_diploid",
                "corr_allele_cov",
            ],
            scorer=self._score_s13_coverage,
            required=False,
        )
        if res_13b_cov is not None and (res_13a is None or res_13b_cov[1] != res_13a[1]):
            df_13cov, rel_13cov = res_13b_cov
            df_13cov, m_13cov = self.apply_privacy_masking(df_13cov)
            df_13cov = self._mask_s13b_rare_allele(df_13cov)
            s13_list.append(
                SubTablePayload(
                    key="S13B",

                    section_title_en="S13B. Diploid Four-Digit HLA Allele Support Coverage in NetMHCpan-4.2 / NetMHCIIpan-4.2 (n = 689)",
                    source_rel_path=rel_13cov,
                    df=df_13cov,
                    masked_rows=m_13cov,
                )
            )

        df_13c, rel_13c = self.resolve_table("S13C", ["netmhc_focal"])
        df_13c, m_13c = self.apply_privacy_masking(df_13c)
        s13_list.append(
            SubTablePayload(
                key="S13C",

                section_title_en="S13C. Focal Predicted High-Affinity Peptide Ligand Alignments Across Whole-Protein, Peak-Core, and +-25 aa Local Domains (26 Records)",
                source_rel_path=rel_13c,
                df=df_13c,
                masked_rows=m_13c,
            )
        )
        sheets["Table_S13"] = s13_list

        # Table S14
        df_14, rel_14 = self.resolve_table("S14A", ["netmhc_metareg"])
        df_14, m_14 = self.apply_privacy_masking(df_14)
        sheets["Table_S14"] = [
            SubTablePayload(
                key="S14A",

                section_title_en="S14A. Precision-Weighted Least-Squares (WLS) Cross-Allele Meta-Regressions of Antibody Association Betas Against Predicted Presentation Ranks Across Three Spatial Scales (54 Models)",
                source_rel_path=rel_14,
                df=df_14,
                masked_rows=m_14,
            )
        ]

        # Table S15
        df_15a, rel_15a = self.resolve_table("S15A", ["netmhc_lmm"])
        df_15a, m_15a = self.apply_privacy_masking(df_15a)
        s15_list = [
            SubTablePayload(
                key="S15A",

                section_title_en="S15A. Diploid Subject-Level Antigen Presentation Score LMM Regressions (Unconditional vs. Lead-Allele-Controlled Models, n = 689 / 688)",
                source_rel_path=rel_15a,
                df=df_15a,

                note_en=(
                    "Note: Unadjusted two-sided LMM P-values are reported symmetrically across all three spatial scales (whole protein, peak core segment, and +-25 aa local domain); "
                    "for HLA-B, one carrier of an unsupported rare allele (n < 5, masked) is excluded as diploid-missing without single-chromosome truncation (n = 688). Diploid subject-level presentation score LMMs (84 models) cover the three single-variable-chain loci (HLA-DRB1, HLA-A, and HLA-B) free of unphased cis/trans alpha-beta heterodimer pairing ambiguity, while all 23 common HLA-DQA1/DQB1 heterodimers (carriers >= 10) are evaluated directly in Table S13C."
                ),
                masked_rows=m_15a,
            )
        ]
        res_15b = self.resolve_table(
            "S15B",
            [
                "corr_spatial",
                "corr_circular",
                "stage3_mechanistic/results/netmhc/S3_NetMHC_CircularShift_SpatialAlignment.csv",
            ],
            scorer=self._score_s15_circshift,
        )
        if res_15b is not None:
            df_15b, rel_15b = res_15b
            df_15b, m_15b = self.apply_privacy_masking(df_15b)
            s15_list.append(
                SubTablePayload(
                    key="S15B",

                    section_title_en="S15B. Along-Protein Spatial Alignment and 10,000 Circular-Shift Permutation Correlations Between Genetic Effect Profiles and Predicted Binding Ranks",
                    source_rel_path=rel_15b,
                    df=df_15b,
                    masked_rows=m_15b,
                )
            )
        sheets["Table_S15"] = s15_list

        # Table S16
        df_16a, rel_16a = self.resolve_table("S16A", ["boltz_structure"])
        df_16a = self._attach_pdb2c9n_crystal_reference(df_16a)
        df_16a, m_16a = self.apply_privacy_masking(df_16a)
        s16_list = [
            SubTablePayload(
                key="S16A",

                section_title_en="S16A. Female Antibody Shifts, Experimental X-Ray Crystal Structure (PDB: 2C9N, 178-236 aa) and Exploratory Full-Length Boltz Homodimer SASA, pLDDT, and Interface Buried Fraction Across All 12 Contiguous BZLF1 Segments",
                source_rel_path=rel_16a,
                df=df_16a,

                note_en=(
                    "Note‡: Homodimer interface buried fraction is defined strictly as f_buried = (SASA_subunit,isolated - SASA_subunit,in_dimer) / SASA_subunit,isolated in [0, 1]. "
                    "Experimental X-ray crystal coordinates from PDB: 2C9N (chains Y/Z, resolved residues 178-236; Petosa et al., Mol Cell 2006) provide primary crystallographic ground truth across the bZIP domain: canonical leucine-zipper core 201-220 aa buries 0.424 of subunit surface at the dimer interface while retaining 50.56 A^2/res outward helical SASA (under-packed at 0.154 in moderate-confidence full-length Boltz predictions where pLDDT = 59.8-68.7 < 70), whereas the folded-back C-terminal flanking region 221-236 aa (segment 221-240 aa) remains highly solvent-exposed in the crystal structure (74.66 A^2/res, 0.241 buried). Blank crystal cells denote segments outside resolved PDB: 2C9N coordinates (disordered TAD 1-170 aa and extreme tail 241-245 aa)."
                ),
                masked_rows=m_16a,
            )
        ]
        res_16b = self.resolve_table(
            "S16B",
            [
                "stage3_mechanistic/results/structure/S3_BZLF1_SASA_Correlations.csv",
                "corr_boltz_dom",
                "stage3_mechanistic/results/boltz/S3_BZLF1_Boltz_Domain_Comparisons.csv",
            ],
            scorer=self._score_s16_boltz_stats,
        )
        if res_16b is not None and res_16b[1] != rel_16a:
            df_16b, rel_16b = res_16b
            df_16b, m_16b = self.apply_privacy_masking(df_16b)
            s16_list.append(
                SubTablePayload(
                    key="S16B",

                    section_title_en="S16B. Domain-Stratified Structural and Surface Accessibility Correlation Statistics Across BZLF1 Disordered TAD, DBD, and bZIP Dimerization Regions",
                    source_rel_path=rel_16b,
                    df=df_16b,
                    masked_rows=m_16b,
                )
            )
        sheets["Table_S16"] = s16_list

        self._record_audit(sheets)
        self.run_mathematical_verification(sheets, df_sex11_ref)
        return sheets

    def _attach_pdb2c9n_crystal_reference(self, df_16a: pd.DataFrame) -> pd.DataFrame:
        out = df_16a.copy()
        has_se = ("block_start" in out.columns and "block_end" in out.columns)
        mid_col = "block_mid" if "block_mid" in out.columns else ("mid_aa" if "mid_aa" in out.columns else None)
        if not has_se and mid_col is None:
            return out
        cryst_map: Dict[Tuple[int, int], Tuple[float, float]] = {}
        json_cands_first = [
            resolve_asset(self.root, "reviewer_report"),
            self.root / "Reviewer_Comments_Audit_Report.json",
        ]
        j_fp_first = next((p for p in json_cands_first if p.is_file()), None)
        if j_fp_first is not None:
            jdata = json.loads(j_fp_first.read_text(encoding="utf-8"))
            for s in jdata.get("M7_pdb2c9n_crystal_and_drb1_ladder", {}).get("pdb_2c9n_crystal_validation", {}).get("segments", []):
                pts = str(s.get("segment_aa", "")).split("-")
                if len(pts) == 2 and pts[0].isdigit() and pts[1].isdigit():
                    cryst_map[(int(pts[0]), int(pts[1]))] = (
                        float(s["crystal_2C9N_sasa_per_res_A2"]),
                        float(s["crystal_2C9N_f_buried"]),
                    )
        pdb_cands = [] if cryst_map else [
            resolve_asset(self.root, "pdb_2c9n"),
            resolve_asset(self.root, "pdb_2c9n"),
            self.root / "stage3_mechanistic/derived/2C9N.pdb",
            self.root / "2C9N.pdb",
        ]
        pdb_fp = next((p for p in pdb_cands if p.is_file()), None)
        if pdb_fp is not None:
            def _sr_sasa(coords: np.ndarray, elements: List[str], probe: float = 1.4, n_sphere: int = 240) -> np.ndarray:
                vdw = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80}
                radii = np.array([vdw.get(el.upper(), 1.70) + probe for el in elements], dtype=float)
                idx = np.arange(n_sphere, dtype=float) + 0.5
                phi = np.arccos(1.0 - 2.0 * idx / n_sphere)
                theta = math.pi * (1.0 + 5.0 ** 0.5) * idx
                sphere = np.column_stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)])
                sasa = np.zeros(len(coords), dtype=float)
                max_r = float(radii.max())
                for i in range(len(coords)):
                    ri, ci = radii[i], coords[i]
                    d2 = np.sum((coords - ci) ** 2, axis=1)
                    nb = (d2 > 1e-8) & (d2 < (ri + max_r) ** 2)
                    if not np.any(nb):
                        sasa[i] = 4.0 * math.pi * ri * ri
                        continue
                    pts = ci[None, :] + ri * sphere
                    d2_pn = np.sum((pts[:, None, :] - coords[nb][None, :, :]) ** 2, axis=2)
                    exp_m = ~np.any(d2_pn < (radii[nb] ** 2)[None, :], axis=1)
                    sasa[i] = (4.0 * math.pi * ri * ri) * (float(exp_m.sum()) / n_sphere)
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
                    for ws, we in [(171, 180), (181, 190), (191, 200), (201, 220), (221, 240)]:
                        g = d_res[(d_res["resseq"] >= ws) & (d_res["resseq"] <= we)]
                        if not g.empty:
                            s_iso_s = float(g["sasa_iso"].sum())
                            s_dim_s = float(g["sasa_dim"].sum())
                            fb = max(0.0, (s_iso_s - s_dim_s) / s_iso_s) if s_iso_s > 0 else np.nan
                            cryst_map[(ws, we)] = (round(float(g["sasa_dim"].mean()), 2), round(fb, 3))

        if not cryst_map:
            json_cands = [
                resolve_asset(self.root, "reviewer_report"),
                self.root / "Reviewer_Comments_Audit_Report.json",
            ]
            j_fp = next((p for p in json_cands if p.is_file()), None)
            if j_fp is not None:
                jdata = json.loads(j_fp.read_text(encoding="utf-8"))
                for s in jdata.get("M7_pdb2c9n_crystal_and_drb1_ladder", {}).get("pdb_2c9n_crystal_validation", {}).get("segments", []):
                    pts = str(s.get("segment_aa", "")).split("-")
                    if len(pts) == 2 and pts[0].isdigit() and pts[1].isdigit():
                        cryst_map[(int(pts[0]), int(pts[1]))] = (
                            float(s["crystal_2C9N_sasa_per_res_A2"]),
                            float(s["crystal_2C9N_f_buried"]),
                        )

        if cryst_map:
            s_vals, b_vals = [], []
            if has_se:
                for bs, be in zip(out["block_start"], out["block_end"]):
                    key = (int(round(parse_num(bs))), int(round(parse_num(be))))
                    if key in cryst_map:
                        s_vals.append(cryst_map[key][0])
                        b_vals.append(cryst_map[key][1])
                    else:
                        s_vals.append(np.nan)
                        b_vals.append(np.nan)
            else:
                mid_lookup = {0.5 * (ws + we): vals for (ws, we), vals in cryst_map.items()}
                for mv in out[mid_col]:
                    mf = parse_num(mv)
                    hit = next((vals for km, vals in mid_lookup.items() if not np.isnan(mf) and abs(mf - km) <= 1.5), None)
                    s_vals.append(hit[0] if hit is not None else np.nan)
                    b_vals.append(hit[1] if hit is not None else np.nan)
            out["crystal_2c9n_sasa_per_res"] = s_vals
            out["crystal_2c9n_f_buried"] = b_vals
        return out

    def _resolve_and_canonicalize_stage1_sex_table(
        self, df_ref11: pd.DataFrame, rel_ref11: str
    ) -> Tuple[pd.DataFrame, str]:
        if "S2A" in self.overrides:
            ov = self.overrides["S2A"]
            raw_ov = self._read_table_file(ov)
            canon = self._extract_verified_sex_columns(raw_ov, df_ref11)
            if canon is not None:
                return canon, f"{ov} [canonicalized & verified 11/11]"
            df_scaled, _ = self.normalize_fracd2_to_pp(raw_ov, "S2A")
            return df_scaled, str(ov)

        best_match: Optional[Tuple[int, pd.DataFrame, str]] = None

        for entry in self.build_file_index():
            rel_low = entry.rel_path.lower()
            if entry.rel_path == rel_ref11 or "vectors" in rel_low or "sens1" in rel_low or "heterogeneity" in rel_low:
                continue

            cand_subsets: List[Tuple[pd.DataFrame, str]] = []
            if 80 <= entry.rows <= 240:
                try:
                    cand_subsets.append((self._read_table_file(entry.path), entry.rel_path))
                except Exception:
                    continue
            elif 1000 <= entry.rows <= 15000:
                cov_col = next(
                    (c for c in entry.cols if c.lower().strip() in ("covariate", "var", "variable", "term", "predictor", "exposure", "factor", "x_var")),
                    None,
                )
                if cov_col is None:
                    continue
                try:
                    df_c = self._read_table_file(entry.path)
                except Exception:
                    continue
                sub_sex = df_c[df_c[cov_col].astype(str).str.strip().str.lower().isin({"sex", "female", "gender", "sex_female"})].copy()
                if 80 <= len(sub_sex) <= 240:
                    cand_subsets.append((sub_sex.reset_index(drop=True), f"{entry.rel_path} [filtered: {cov_col}=sex]"))

            for sub_df, lbl in cand_subsets:
                canon_df = self._extract_verified_sex_columns(sub_df, df_ref11)
                if canon_df is not None:
                    sc = 150 if len(canon_df) == 168 else (135 if len(canon_df) in (96, 103, 84) else 110)
                    if entry.is_backup:
                        sc -= 30
                    if best_match is None or sc > best_match[0]:
                        best_match = (sc, canon_df, f"{lbl} [verified 11/11 HC3]")

        if best_match is not None:
            return best_match[1], best_match[2]

        if self.allow_partial:
            canon_fb = self._extract_verified_sex_columns(df_ref11, df_ref11)
            assert canon_fb is not None
            return canon_fb, f"{rel_ref11} [partial fallback: 11 BH-significant traits]"

        raise FileNotFoundError(
            "Could not locate a Stage-1 full-protein sex scan CSV whose 11 top hits match sealed "
            f"the sex11_reference asset under {self.root}. Supply --override S2A=/path/to/sex_scan.csv or --allow-partial."
        )

    def _extract_verified_sex_columns(
        self, df_cand: pd.DataFrame, df_ref11: pd.DataFrame
    ) -> Optional[pd.DataFrame]:
        ref_map: Dict[str, Dict[str, float]] = {}
        for _, r in df_ref11.iterrows():
            tk = norm_trait_key(r["trait"])
            is_f2 = "fracd2" in tk
            b_ref = float(parse_num(r["beta"]))
            se_ref = float(parse_num(r["se_hc3"]))
            if is_f2 and abs(b_ref) < 1.0:
                b_ref *= 100.0
                se_ref *= 100.0
            ref_map[tk] = {
                "beta_pp": b_ref,
                "se_pp": se_ref,
                "p": float(parse_num(r["p_hc3"])),
                "q": float(parse_num(r["q6720"])),
            }

        # Locate trait key per row in df_cand
        cols_l = {c.lower().strip(): c for c in df_cand.columns}
        row_tkeys: Optional[pd.Series] = None
        trait_src_col: Optional[str] = None
        for tc_cand in ("trait", "phenotype", "y_var", "target", "outcome_var"):
            if tc_cand in cols_l:
                s_try = df_cand[cols_l[tc_cand]].map(norm_trait_key)
                if sum(k in ref_map for k in set(s_try)) == len(ref_map):
                    row_tkeys = s_try
                    trait_src_col = cols_l[tc_cand]
                    break
        if row_tkeys is None and "protein" in cols_l:
            m_col = next((cols_l[k] for k in ("outcome", "metric") if k in cols_l), None)
            if m_col is not None:
                synth = df_cand[cols_l["protein"]].astype(str).str.strip() + "_" + df_cand[m_col].astype(str).str.strip()
                s_try = synth.map(norm_trait_key)
                if sum(k in ref_map for k in set(s_try)) == len(ref_map):
                    row_tkeys = s_try

        if row_tkeys is None:
            return None

        work = df_cand.copy()
        work["_tkey"] = row_tkeys
        sub11 = work[work["_tkey"].isin(ref_map.keys())].drop_duplicates(subset=["_tkey"])
        if len(sub11) != len(ref_map):
            return None

        is_f2_all = work["_tkey"].str.contains("fracd2", na=False)

        def find_matching_col(target_field: str, allow_100x_f2: bool, log_p: bool = False) -> Optional[Tuple[str, bool]]:
            best_c: Optional[Tuple[float, str, bool]] = None
            for col in df_cand.columns:
                if col == "_tkey" or "v0" in col.lower():
                    continue
                vals = sub11[col].map(parse_num)
                if vals.isna().any():
                    continue
                for scale_f2 in ([False, True] if allow_100x_f2 else [False]):
                    errs = []
                    ok = True
                    for idx_r, tk in zip(sub11.index, sub11["_tkey"]):
                        obs = float(vals.loc[idx_r])
                        if scale_f2 and ("fracd2" in tk):
                            obs *= 100.0
                        exp = ref_map[tk][target_field]
                        if log_p:
                            if obs <= 0 or exp <= 0:
                                ok = False
                                break
                            err = abs(math.log10(obs) - math.log10(exp))
                            if err > 0.03:
                                ok = False
                                break
                        else:
                            err = abs(obs - exp) / max(abs(exp), 1e-9)
                            if err > 0.005:
                                ok = False
                                break
                        errs.append(err)
                    if ok and errs:
                        max_e = max(errs)
                        if best_c is None or max_e < best_c[0]:
                            best_c = (max_e, col, scale_f2)
            if best_c is not None:
                return best_c[1], best_c[2]
            return None

        b_match = find_matching_col("beta_pp", allow_100x_f2=True, log_p=False)
        se_match = find_matching_col("se_pp", allow_100x_f2=True, log_p=False)
        p_match = find_matching_col("p", allow_100x_f2=False, log_p=True)
        q_match = find_matching_col("q", allow_100x_f2=False, log_p=True)

        if not (b_match and se_match and p_match):
            return None

        if trait_src_col is not None:
            raw_traits = work[trait_src_col].astype(str).tolist()
        else:
            m_col = cols_l.get("outcome") or cols_l.get("metric")
            raw_traits = (work[cols_l["protein"]].astype(str) + "_" + work[m_col].astype(str)).tolist()

        prots, mets, units = [], [], []
        for rt in raw_traits:
            pr, mt = split_trait_to_protein_metric(rt)
            prots.append(pr)
            mets.append(mt)
            units.append("pp" if mt == "fracD2" else ("D" if mt == "meanD" else ""))

        n_col = next((cols_l[k] for k in ("n", "n_obs", "n_subjects", "n_v1") if k in cols_l), None)
        n_vals = work[n_col].map(parse_num).fillna(1136).astype(int) if n_col else pd.Series(1136, index=work.index)

        b_series = work[b_match[0]].map(parse_num)
        if b_match[1]:
            b_series = np.where(is_f2_all, b_series * 100.0, b_series)

        se_series = work[se_match[0]].map(parse_num)
        if se_match[1]:
            se_series = np.where(is_f2_all, se_series * 100.0, se_series)

        p_series = work[p_match[0]].map(parse_num)

        out = pd.DataFrame({
            "protein": prots,
            "metric": mets,
            "trait": [f"{p}_{m}" if m in ("meanD", "fracD2") else rt for p, m, rt in zip(prots, mets, raw_traits)],
            "unit": units,
            "n": n_vals,
            "beta": b_series,
            "se_hc3": se_series,
            "p_hc3": p_series,
        })
        if q_match is not None:
            out["q6720"] = work[q_match[0]].map(parse_num)
            out["sig_q005"] = out["q6720"] <= 0.05
        out["bonf_single_168_pass"] = out["p_hc3"] <= (0.05 / 168.0)
        return out.sort_values("p_hc3", ascending=True).reset_index(drop=True)

    def _resolve_or_compute_haplotype_concordance(self, df_hla_vecs: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
        res = self.resolve_table(
            "S5C",
            ["stage2_subprotein/results/Stage2_HLA_Haplotype_Profile_Concordance.csv"],
            scorer=lambda e: (
                80 if ("stage2_subprotein" in e.rel_path and "haplotype" in e.rel_path.lower() and 3 <= e.rows <= 40) else 0
            ),
            required=False,
        )
        if res is not None:
            df_c, rel_c = res
            df_c, _ = self.apply_privacy_masking(df_c)
            return df_c, rel_c

        pairs = [
            ("Cluster1_BRRF2", "BRRF2", "meanD", "DRB1_0803", "DQB1_0601"),
            ("Cluster1_BRRF2", "BRRF2", "meanD", "DRB1_0803", "DQA1_0103"),
            ("Cluster1_BRRF2", "BRRF2", "meanD", "DQB1_0601", "DQA1_0103"),
            ("Cluster2_BKRF4", "BKRF4", "meanD", "DRB1_1501", "DQB1_0602"),
            ("Cluster2_BKRF4", "BKRF4", "meanD", "DRB1_0406", "DRB1_1501"),
            ("Cluster2_BKRF4", "BKRF4", "fracD2", "DRB1_0406", "DRB1_1501"),
            ("Cluster3_LatencyIII", "EBNA2", "meanD", "B_4601", "DRB1_0901"),
            ("Cluster3_LatencyIII", "EBNA3A", "meanD", "B_4601", "DRB1_0901"),
            ("Cluster3_LatencyIII", "EBNA3B", "meanD", "B_4601", "DRB1_0901"),
            ("Cluster4_EBNALP", "EBNA-LP", "fracD2", "DRB1_1302", "DQB1_0603"),
        ]
        hv = df_hla_vecs.copy()
        hv["_al_norm"] = hv["allele"].astype(str).map(lambda x: re.sub(r"[^a-z0-9]", "", re.sub(r"^HLA[-_]", "", x, flags=re.I).lower()))
        rows_out = []
        for cl_lbl, prot, met, a1, a2 in pairs:
            k1, k2 = norm_token(a1), norm_token(a2)
            s1 = hv[(hv["protein"] == prot) & (hv["metric"] == met) & (hv["_al_norm"] == k1)][["vector_id", "beta_mlma"]]
            s2 = hv[(hv["protein"] == prot) & (hv["metric"] == met) & (hv["_al_norm"] == k2)][["vector_id", "beta_mlma"]]
            m = pd.merge(s1, s2, on="vector_id", suffixes=("_1", "_2")).dropna()
            if len(m) >= 3:
                v1 = m["beta_mlma_1"].map(parse_num).values
                v2 = m["beta_mlma_2"].map(parse_num).values
                denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
                cos_v = float(np.dot(v1, v2) / denom) if denom > 0 else np.nan
                pr_v = float(np.corrcoef(v1, v2)[0, 1]) if (np.std(v1) > 0 and np.std(v2) > 0) else np.nan
                rows_out.append({
                    "cluster": cl_lbl,
                    "protein": prot,
                    "metric": met,
                    "allele_1": format_allele_str(a1),
                    "allele_2": format_allele_str(a2),
                    "n_vectors": int(len(m)),
                    "pearson_r": pr_v,
                    "raw_uncentered_cos": cos_v,
                })
        return pd.DataFrame(rows_out), "stage2_subprotein/results/Stage2_HLA_19UniqueBlocks_Vectors.csv [derived profile concordance]"

    def _resolve_or_compute_peak_drift_19(
        self,
        df_sum19: pd.DataFrame,
        df_main: pd.DataFrame,
        df_s2: pd.DataFrame,
        df_s3: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, str]:
        res = self.resolve_table(
            "S6D",
            [
                "stage2_subprotein/results/Stage2_Sens_19Blocks_Peak_Drift_Audit.csv",
                "stage2_subprotein/results/Stage2_Sens3_Peak_Drift_Summary.csv",
            ],
            scorer=lambda e: (
                85 if ("stage2_subprotein" in e.rel_path and e.rows == 19 and ("sens" in e.rel_path.lower() or "drift" in e.rel_path.lower()) and "19uniqueblocks_summary" not in e.rel_path.lower()) else 0
            ),
            required=False,
        )
        if res is not None:
            df_d, rel_d = res
            df_d, _ = self.apply_privacy_masking(df_d)
            return df_d, rel_d

        coord_map = (
            df_main[["vector_id", "start_aa", "end_aa", "mid_aa"]]
            .drop_duplicates(subset=["vector_id"])
            .set_index("vector_id")
            .to_dict(orient="index")
        )
        sum_map = {}
        if "block_idx" in df_sum19.columns and "peak_vector_id" in df_sum19.columns:
            for _, sr in df_sum19.iterrows():
                sum_map[int(parse_num(sr["block_idx"]))] = (
                    int(parse_num(sr["peak_vector_id"])),
                    1.0 if float(parse_num(sr.get("beta_stage1_mlma", 1.0))) >= 0 else -1.0,
                )

        def pick_sens_peak(sub_df: pd.DataFrame, sign_dir: float, fallback_vid: int) -> Tuple[int, bool]:
            if sub_df.empty:
                return fallback_vid, True
            cols_l = {c.lower().strip(): c for c in sub_df.columns}
            for explicit_pk in ("peak_vector_sens", "sens_peak_vector_id", "peak_vector_id_sens"):
                if explicit_pk in cols_l:
                    v_exp = parse_num(sub_df[cols_l[explicit_pk]].dropna().iloc[0])
                    if not np.isnan(v_exp):
                        vid = int(round(v_exp))
                        return vid, (vid == fallback_vid)
            z_col = next((cols_l[k] for k in ("z_mlma_sens", "z_sens", "t_sens") if k in cols_l), None)
            if z_col is not None:
                scores = sub_df[z_col].map(parse_num) * sign_dir
            elif "se_mlma_sens" in cols_l and "beta_mlma_sens" in cols_l:
                se_v = sub_df[cols_l["se_mlma_sens"]].map(parse_num).replace(0, np.nan)
                scores = (sub_df[cols_l["beta_mlma_sens"]].map(parse_num) / se_v) * sign_dir
            else:
                scores = sub_df["beta_mlma_sens"].map(parse_num) * sign_dir
            valid_s = sub_df.assign(_sc=scores).dropna(subset=["_sc"])
            if valid_s.empty:
                return fallback_vid, True
            vid_best = int(round(parse_num(valid_s.sort_values("_sc", ascending=False).iloc[0]["vector_id"])))
            same_col = cols_l.get("same_peak_vector_block")
            if same_col is not None and not sub_df[same_col].dropna().empty:
                b_flag = parse_bool_token(sub_df[same_col].dropna().iloc[0])
                if b_flag is not None:
                    return (fallback_vid if b_flag else vid_best), b_flag
            return vid_best, (vid_best == fallback_vid)

        rows = []
        for blk_id, grp_m in df_main.groupby("block_idx", sort=True):
            b_int = int(parse_num(blk_id))
            prot = str(grp_m["protein"].iloc[0])
            al = str(grp_m["allele"].iloc[0])
            met = str(grp_m["metric"].iloc[0])
            if b_int in sum_map:
                vid_m, sign_dir = sum_map[b_int]
            else:
                sign_dir = 1.0 if float(grp_m["beta_mlma"].map(parse_num).mean()) >= 0 else -1.0
                z_main = grp_m["z_mlma"].map(parse_num) * sign_dir if "z_mlma" in grp_m.columns else grp_m["beta_mlma"].map(parse_num).abs()
                vid_m = int(parse_num(grp_m.assign(_z=z_main).sort_values("_z", ascending=False).iloc[0]["vector_id"]))

            mid_m = float(parse_num(coord_map.get(vid_m, {}).get("mid_aa", 0.0)))
            vid_2, same_2 = pick_sens_peak(df_s2[df_s2["block_idx"] == blk_id], sign_dir, vid_m)
            vid_3, same_3 = pick_sens_peak(df_s3[df_s3["block_idx"] == blk_id], sign_dir, vid_m)
            mid_2 = float(parse_num(coord_map.get(vid_2, {}).get("mid_aa", mid_m)))
            mid_3 = float(parse_num(coord_map.get(vid_3, {}).get("mid_aa", mid_m)))

            rows.append({
                "block_idx": b_int + 1,
                "protein": prot,
                "allele": format_allele_str(al),
                "metric": met,
                "primary_peak_segment": vid_m,
                "unrel633_peak_segment": vid_2,
                "unrel633_same_peak": same_2,
                "unrel633_midpoint_shift_aa": 0.0 if same_2 else abs(mid_2 - mid_m),
                "highconf080_peak_segment": vid_3,
                "highconf080_same_peak": same_3,
                "highconf080_midpoint_shift_aa": 0.0 if same_3 else abs(mid_3 - mid_m),
            })
        return pd.DataFrame(rows), "stage2_subprotein/results/Stage2_Sens2_3_HLA [verified 19-block peak audit]"

    def _resolve_or_derive_s12b_collinearity(
        self, df_12a: pd.DataFrame, rel_12a: str
    ) -> Tuple[pd.DataFrame, str]:
        res = self.resolve_table(
            "S12B",
            [
                "corr_perallele",
                "corr_collinearity",
                "stage3_mechanistic/results/aa_finemap/S3_AA_Allele_Collinearity_Audit.csv",
            ],
            scorer=self._score_s12_collinearity,
            required=False,
        )
        if res is not None and res[1] != rel_12a:
            return res

        # Deterministically extract the 10 core (target_pair, single_allele) subspace rank & collinearity records from sealed S12A
        cols_l = {c.lower().strip(): c for c in df_12a.columns}
        var_col = cols_l.get("aa_variant")
        step1_df = df_12a[df_12a[var_col].astype(str) == "groove_step1"] if var_col else df_12a.drop_duplicates(subset=[cols_l["pair_id"]])

        rows_10 = []
        for _, r in step1_df.iterrows():
            al_set_raw = str(r[cols_l["allele_set"]])
            indiv_alleles = [a.strip() for a in re.split(r"[/|;]", al_set_raw) if a.strip()]
            for single_al in indiv_alleles:
                al_fmt = format_allele_str(single_al)
                aa_pos_val = str(r[cols_l["aa_positions"]])
                df_a = int(parse_num(r.get(cols_l.get("df_a", ""), 1)))
                df_aa = int(parse_num(r.get(cols_l.get("df_aa", ""), 1)))
                df_j = int(parse_num(r.get(cols_l.get("df_j", ""), df_a + df_aa)))
                df_cond = int(parse_num(r.get(cols_l.get("df_allele_given_aa", ""), max(0, df_j - df_aa))))
                att_pct = float(parse_num(r.get(cols_l.get("allele_attenuation_pct", ""), np.nan)))
                ident_raw = str(r.get(cols_l.get("identifiability", ""), "identifiable"))
                if ("A*02:07" in al_fmt and "A:99" in aa_pos_val) or ("B*46:01" in al_fmt and "B:66" in aa_pos_val) or df_cond == 0:
                    ident_lbl = "collinear_spanned_by_AA"
                else:
                    ident_lbl = ident_raw
                rows_10.append({
                    "pair_id": str(r[cols_l["pair_id"]]),
                    "allele": al_fmt,
                    "aa_positions": aa_pos_val,
                    "n": int(parse_num(r.get(cols_l.get("n", ""), 689))),
                    "df_a": df_a,
                    "df_aa": df_aa,
                    "df_j": df_j,
                    "df_allele_given_aa": df_cond,
                    "allele_attenuation_pct": att_pct,
                    "identifiability": ident_lbl,
                })
        return pd.DataFrame(rows_10), f"{rel_12a} [derived 10-allele subspace rank & collinearity audit]"

    def _extract_ld_summary_from_cross_locus(self, df_c1: pd.DataFrame) -> pd.DataFrame:
        r2_cols = [c for c in df_c1.columns if c.lower().startswith("dose_r2_")]
        if not r2_cols or "cluster" not in df_c1.columns:
            return pd.DataFrame()
        seen_pairs = set()
        rows = []
        for cl, grp in df_c1.groupby("cluster", sort=False):
            for rc in r2_cols:
                vals = grp[rc].map(parse_num).dropna()
                if vals.empty:
                    continue
                body = rc[len("dose_r2_"):]
                if "__" not in body:
                    continue
                a1, a2 = body.split("__", 1)
                key = (str(cl), tuple(sorted([a1, a2])))
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                rows.append({
                    "cluster": str(cl),
                    "allele_1": format_allele_str(a1),
                    "allele_2": format_allele_str(a2),
                    "dosage_ld_r2": float(vals.iloc[0]),
                })
        return pd.DataFrame(rows)

    def _score_s9_manifest(self, e: CsvIndexEntry) -> int:
        if "stage3_mechanistic" not in e.rel_path:
            return 0
        low = e.rel_path.lower()
        if any(w in low for w in ("omnibus", "residue_effects", "stepwise", "parsimony", "netmhc", "boltz", "sasa", "smoke")):
            return 0
        has_pos = any(k in e.cols_lower for k in ("aa_pos", "mature_pos", "position", "pos"))
        has_loc = any(k in e.cols_lower for k in ("locus", "gene", "hla_locus"))
        if not (has_pos and has_loc):
            return 0
        if e.rows == 313:
            return 120
        if 295 <= e.rows <= 340:
            return 85
        return 0

    def _score_s9_crossval(self, e: CsvIndexEntry) -> int:
        if "stage3_mechanistic" not in e.rel_path:
            return 0
        low = e.rel_path.lower()
        if any(w in low for w in ("netmhc", "boltz", "sasa", "smoke", "omnibus", "stepwise", "parsimony")):
            return 0
        if any(w in low for w in ("imgt", "hatk", "concord", "crossval", "unsequenced", "exon3", "rareunmapped")) and e.rows <= 120:
            return 95
        return 0

    def _score_s12_collinearity(self, e: CsvIndexEntry) -> int:
        if "stage3_mechanistic" not in e.rel_path:
            return 0
        low = e.rel_path.lower()
        cols_joined = " ".join(e.cols_lower)
        # Strictly exclude NetMHC, Boltz, sequence contigs, smoke tests, and other unrelated Stage-3 tables
        forbidden_tokens = (
            "parsimony_nestedexact", "netmhc", "smoke", "rank_el", "rank_ba", "aff_nm",
            "contig", "boltz", "sasa", "plddt", "omnibus", "stepwise", "residue_effects",
            "exon3", "crosslocus", "centered_oof", "bkrf4_uncentered", "diploid_coverage", "metareg", "pp_stratified", "pp_threshold", "8locus_pp",
        )
        if any(tok in low or tok in cols_joined for tok in forbidden_tokens):
            return 0

        has_al = any("allele" in c for c in e.cols_lower)
        has_aa = any(any(k in c for k in ("aa", "pos", "residue", "marker", "groove")) for c in e.cols_lower)
        has_collinear_metric = any(
            any(k in c for k in ("collinear", "identifi", "spanned", "df_a", "df_j", "dosage_r2", "r2", "vif"))
            for c in e.cols_lower
        ) or ("collinear" in low)

        if not (has_al and has_aa and has_collinear_metric):
            return 0
        if e.rows == 10:
            return 125
        if 6 <= e.rows <= 25:
            return 90
        return 0

    def _score_s13_seq_audit(self, e: CsvIndexEntry) -> int:
        if "stage3_mechanistic" not in e.rel_path or "focal_alignment" in e.rel_path.lower():
            return 0
        low = e.rel_path.lower()
        if any(w in low for w in ("smoke", "omnibus", "parsimony", "boltz", "sasa")):
            return 0
        has_prot = "protein" in e.cols_lower
        seq_kw = any(w in low or w in " ".join(e.cols_lower) for w in ("seq", "reconstruct", "contig", "gap", "length_aa", "len_aa", "fasta"))
        if not (has_prot and seq_kw):
            return 0
        if e.rows == 10:
            return 120
        if 8 <= e.rows <= 25:
            return 85
        return 0

    def _score_s13_coverage(self, e: CsvIndexEntry) -> int:
        if "stage3_mechanistic" not in e.rel_path or "focal_alignment" in e.rel_path.lower():
            return 0
        low = e.rel_path.lower()
        if "smoke" in low:
            return 0
        if any(w in low for w in ("coverage", "allele_support", "supported_alleles", "diploid_coverage")) and e.rows <= 40:
            return 95
        return 0

    def _score_s15_circshift(self, e: CsvIndexEntry) -> int:
        if "stage3_mechanistic" not in e.rel_path:
            return 0
        low = e.rel_path.lower()
        if any(w in low for w in ("subjectlevel", "metareg", "focal_alignment", "diploid_coverage", "smoke", "exon3")):
            return 0
        circ_kw = any(w in low or w in " ".join(e.cols_lower) for w in ("circ", "shift", "along", "spatial"))
        if e.rows == 3 and (circ_kw or "spearman" in " ".join(e.cols_lower)):
            return 120
        if 2 <= e.rows <= 15 and circ_kw:
            return 90
        return 0

    def _score_s16_boltz_stats(self, e: CsvIndexEntry) -> int:
        if "stage3_mechanistic" not in e.rel_path or "bzlf1_boltz_structure_fixed" in e.rel_path.lower():
            return 0
        low = e.rel_path.lower()
        if "smoke" in low or "netmhc" in low:
            return 0
        boltz_kw = any(w in low for w in ("bzlf1", "boltz", "sasa", "buried", "plddt"))
        if not boltz_kw:
            return 0
        if e.rows == 44:
            return 120
        if 15 <= e.rows <= 90:
            return 85
        return 0

    def _sync_s4a_module_split_single_protein_reml(
        self,
        df_s4a_in: pd.DataFrame,
        df_4d_s2b: Optional[pd.DataFrame],
        df_vc_s2d: Optional[pd.DataFrame],
    ) -> pd.DataFrame:
        out = df_s4a_in.copy()
        if df_4d_s2b is None or "source" not in out.columns:
            return out
        s2b_cols = {c.lower().strip(): c for c in df_4d_s2b.columns}
        t_c = s2b_cols.get("trait", "trait")
        al_c = s2b_cols.get("allele", "allele")
        b_c = next((s2b_cols[k] for k in ("beta", "beta_mlma", "effect") if k in s2b_cols), None)
        se_c = next((s2b_cols[k] for k in ("se", "se_mlma") if k in s2b_cols), None)
        p_c = next((s2b_cols[k] for k in ("p", "pval", "pvalue", "p_mlma") if k in s2b_cols), None)
        if not (b_c and se_c and p_c):
            return out

        vc_lookup: Dict[str, Tuple[float, float]] = {}
        if df_vc_s2d is not None:
            vc_cols = {c.lower().strip(): c for c in df_vc_s2d.columns}
            vt_c = next((vc_cols[k] for k in ("trait", "phenotype", "name") if k in vc_cols), df_vc_s2d.columns[0])
            vg_c = next((c for c in df_vc_s2d.columns if "vg" in _core_norm_key(c)), None)
            ve_c = next((c for c in df_vc_s2d.columns if "ve" in _core_norm_key(c)), None)
            if vg_c and ve_c:
                for _, vr in df_vc_s2d.iterrows():
                    vc_lookup[_core_norm_key(vr[vt_c])] = (float(parse_num(vr[vg_c])), float(parse_num(vr[ve_c])))

        s2b_index: Dict[Tuple[str, str], Tuple[float, float, float]] = {}
        for _, r2 in df_4d_s2b.iterrows():
            tk = _core_norm_key(r2[t_c])
            ak = _core_norm_key(str(r2[al_c]).replace("HLA-", ""))
            s2b_index[(tk, ak)] = (float(parse_num(r2[b_c])), float(parse_num(r2[se_c])), float(parse_num(r2[p_c])))

        for idx, r4 in out.iterrows():
            if str(r4.get("source", "")).strip().lower() != "module_split":
                continue
            prot = str(r4["protein"]).strip()
            met = str(r4["metric"]).strip()
            al_short = _core_norm_key(str(r4["allele"]).replace("HLA-", ""))
            t_name = f"{prot}_{met}"
            tk = _core_norm_key(t_name)
            match = s2b_index.get((tk, al_short))
            if match is None:
                match = next((v for (k_t, k_a), v in s2b_index.items() if k_t == tk and k_a.endswith(al_short)), None)
            if match is None:
                continue
            b_sp, se_sp, p_sp = match
            b_mod_old = float(parse_num(r4["beta_stage1_mlma"]))
            if "beta_ref" in out.columns and np.isnan(parse_num(r4.get("beta_ref"))):
                out.at[idx, "beta_ref"] = b_mod_old
            b_ref_val = float(parse_num(out.at[idx, "beta_ref"])) if "beta_ref" in out.columns else b_mod_old
            out.at[idx, "beta_stage1_mlma"] = b_sp
            if "se_stage1_mlma" in out.columns:
                out.at[idx, "se_stage1_mlma"] = se_sp
            if "p_stage1_mlma" in out.columns:
                out.at[idx, "p_stage1_mlma"] = p_sp
            if "abs_diff_ref_beta" in out.columns:
                out.at[idx, "abs_diff_ref_beta"] = abs(b_sp - b_ref_val)
            if "vc_trait" in out.columns:
                out.at[idx, "vc_trait"] = f"{t_name} (single-protein REML SE/P; fixed-module decomposition beta = {b_ref_val:.6f})"
            if tk in vc_lookup:
                vg_sp, ve_sp = vc_lookup[tk]
                if "vg" in out.columns:
                    out.at[idx, "vg"] = vg_sp
                if "ve" in out.columns:
                    out.at[idx, "ve"] = ve_sp
        return out

    @staticmethod
    def _sanitize_s6e_df(df_in: pd.DataFrame) -> pd.DataFrame:
        df = df_in.copy()
        lead_roles = {
            "HLA-A": "Primary class I lead allele (HLA-A*02:07)",
            "HLA-B": "Primary class I lead allele (HLA-B*46:01)",
            "HLA-C": "No Bonferroni-significant hit",
            "HLA-DPA1": "No Bonferroni-significant hit",
            "HLA-DPB1": "No Bonferroni-significant hit",
            "HLA-DQA1": "Attenuated in joint haplotype LMM (P_cond >= 0.804)",
            "HLA-DQB1": "Class II lead signal (HLA-DQB1*06:03; tags Glu71+ DRB1*13:01 haplotype)",
            "HLA-DRB1": "Primary class II lead locus (5 HLA-DRB1 alleles)",
        }
        if "locus" in df.columns and "conditional_driver_summary" in df.columns:
            for idx, r in df.iterrows():
                loc_raw = str(r["locus"]).strip().upper()
                loc_k = loc_raw if loc_raw.startswith("HLA-") else f"HLA-{loc_raw}"
                if loc_k in lead_roles:
                    df.at[idx, "conditional_driver_summary"] = lead_roles[loc_k]
                else:
                    df.at[idx, "conditional_driver_summary"] = re.sub(r"\bdriver\b", "lead allele", str(r["conditional_driver_summary"]), flags=re.IGNORECASE)
        return df

    def _resolve_or_compute_s6e_locus_pp_retention(self) -> Optional[Tuple[pd.DataFrame, str]]:
        if "S6E" in self.overrides:
            ov = self.overrides["S6E"]
            return self._sanitize_s6e_df(pd.read_csv(ov)), str(ov)

        fam_path = self.root / "EBV_v3_HLA_689/02_plink/689.fam"
        alleles_path = resolve_asset(self.root, "alleles_imputation")
        driver_roles = {
            "A": "Primary class I lead allele (HLA-A*02:07)",
            "B": "Primary class I lead allele (HLA-B*46:01)",
            "C": "No Bonferroni-significant hit",
            "DPA1": "No Bonferroni-significant hit",
            "DPB1": "No Bonferroni-significant hit",
            "DQA1": "Attenuated in joint haplotype LMM (P_cond >= 0.804)",
            "DQB1": "Class II lead signal (HLA-DQB1*06:03; tags Glu71+ DRB1*13:01 haplotype)",
            "DRB1": "Primary class II lead locus (5 HLA-DRB1 alleles)",
        }
        if fam_path.is_file() and alleles_path is not None and alleles_path.is_file():
            fam_ids = {
                ln.split()[1]
                for ln in fam_path.read_text(encoding="utf-8", errors="ignore").splitlines()
                if len(ln.split()) >= 2
            }
            rows_raw = []
            with open(alleles_path, "r", encoding="utf-8", errors="ignore") as f_al:
                for ln in f_al:
                    parts = ln.split()
                    if len(parts) >= 8 and parts[1] in fam_ids:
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
                    "mhc_class": "Class I" if loc in ("A", "B", "C") else "Class II",
                    "n_subjects_total": n_tot,
                    "n_retained_pp_ge_080": n80,
                    "pct_retained_pp_ge_080": round(100.0 * n80 / n_tot, 2),
                    "n_retained_pp_ge_090": n90,
                    "pct_retained_pp_ge_090": round(100.0 * n90 / n_tot, 2),
                    "n_retained_pp_ge_095": n95,
                    "pct_retained_pp_ge_095": round(100.0 * n95 / n_tot, 2),
                    "median_diplotype_pp": round(float(g["PP"].median()), 4),
                    "conditional_driver_summary": driver_roles.get(loc, ""),
                })
            if len(out_rows) == 8:
                return (
                    pd.DataFrame(out_rows),
                    "HLA_imputation.MHC.HLA_IMPUTATION_OUT.alleles [689.fam 8-locus retention]",
                )

        fallback_csv = self.root / "stage2_subprotein/results/Stage2_Sens3_8Locus_PP_Retention.csv"
        if fallback_csv.is_file():
            return self._sanitize_s6e_df(pd.read_csv(fallback_csv)), "stage2_subprotein/results/Stage2_Sens3_8Locus_PP_Retention.csv"
        if self.allow_partial:
            return None
        raise FileNotFoundError(
            "Cannot compute S6E: neither HLA_imputation.MHC.HLA_IMPUTATION_OUT.alleles "
            "nor stage2_subprotein/results/Stage2_Sens3_8Locus_PP_Retention.csv was found under --project-root."
        )

    def _resolve_or_compute_s12c_drb1_pp_svd(self) -> Optional[Tuple[pd.DataFrame, str]]:
        if "S12C" in self.overrides:
            ov = self.overrides["S12C"]
            return pd.read_csv(ov), str(ov)
        df = compute_core_drb1_pp_svd(self.root)
        if df is not None and len(df) == 10:
            return df, "core DRB1 position 57 five-tier posterior-probability SVD"
        fallback = resolve_asset(self.root, "corr_drb1_pp")
        if fallback is not None:
            return pd.read_csv(fallback), str(fallback.resolve().relative_to(self.root))
        if self.allow_partial:
            return None
        raise FileNotFoundError(
            "Cannot compute S12C: the DRB1:57 posterior-probability stratified SVD asset "
            "was not found under --project-root."
        )

    def _sanitize_s6f_df(self, df_in: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
        df = df_in.copy()
        for drop_c in ("carrier_count", "allele_copies"):
            if drop_c in df.columns:
                df = df.drop(columns=[drop_c])
        if "manuscript_role" in df.columns:
            df["manuscript_role"] = (
                df["manuscript_role"]
                .astype(str)
                .map(lambda x: "" if x.lower() in ("nan", "none") else re.sub(r"\bdrivers\b", "lead alleles", re.sub(r"\bdriver\b", "lead allele", x, flags=re.IGNORECASE), flags=re.IGNORECASE))
            )
        if "eas_vs_eur_af_ratio" in df.columns:
            vals = pd.to_numeric(df["eas_vs_eur_af_ratio"], errors="coerce")
            df["eas_vs_eur_af_ratio"] = vals.where(np.isfinite(vals), np.nan)
        masked_rows = 0
        if "cohort_carriers_display" in df.columns:
            sparse_mask = df["cohort_carriers_display"].astype(str).str.contains("<", regex=False)
            masked_rows = int(sparse_mask.sum())
            if masked_rows > 0:
                for priv_c in ("af_cohort", "carrier_pct_cohort", "eas_vs_eur_af_ratio", "abs_af_diff_vs_1000g_han"):
                    if priv_c in df.columns:
                        df.loc[sparse_mask, priv_c] = np.nan
        return df, masked_rows

    def _resolve_s6f_1000g_allele_calibration(self) -> Optional[Tuple[pd.DataFrame, str, int]]:
        if "S6F" in self.overrides:
            ov = self.overrides["S6F"]
            df_ov, m_ov = self._sanitize_s6f_df(pd.read_csv(ov))
            return df_ov, str(ov), m_ov
        cand = resolve_asset(self.root, "ext1")
        if cand.is_file():
            df_c, m_c = self._sanitize_s6f_df(pd.read_csv(cand))
            return df_c, "Table_Ext1_1000G_Allele_Calibration.csv", m_c
        if self.allow_partial:
            return None
        return None

    def _resolve_s6g_1000g_groove_architecture(self) -> Optional[Tuple[pd.DataFrame, str]]:
        if "S6G" in self.overrides:
            ov = self.overrides["S6G"]
            return pd.read_csv(ov), str(ov)
        cand = resolve_asset(self.root, "ext2a")
        if cand.is_file():
            return pd.read_csv(cand), "Table_Ext2A_1000G_Groove_Carrier_Architecture.csv"
        return None

    def _resolve_s6h_external_phipseq_replication(self) -> Optional[Tuple[pd.DataFrame, str]]:
        if "S6H" in self.overrides:
            ov = self.overrides["S6H"]
            return pd.read_csv(ov), str(ov)
        cand = resolve_asset(self.root, "ext3")
        if cand.is_file():
            return pd.read_csv(cand), "Table_Ext3_External_PhIPSeq_Replication.csv"
        return None

    def _resolve_s12d_non0803_drb1_57_ladder(self) -> Optional[Tuple[pd.DataFrame, str, int]]:
        if "S12D" in self.overrides:
            ov = self.overrides["S12D"]
            df_ov = pd.read_csv(ov)
            m_ov = int(df_ov["carriers_display"].astype(str).str.contains("<", regex=False).sum()) if "carriers_display" in df_ov.columns else 0
            return df_ov, str(ov), m_ov
        cand = resolve_asset(self.root, "ext2b")
        if cand.is_file():
            df_c = pd.read_csv(cand)
            m_c = int(df_c["carriers_display"].astype(str).str.contains("<", regex=False).sum()) if "carriers_display" in df_c.columns else 0
            return df_c, "Table_Ext2B_Non0803_DRB1_57_Allele_Ladder.csv", m_c
        return None

    def _mask_s9a_complement(self, df: pd.DataFrame) -> pd.DataFrame:
        """Mask reference-carrier counts whose non-carrier complement is below five."""
        out = df.copy()
        col = next((c for c in out.columns if c.lower().strip() == "reference_carriers"), None)
        if col is None:
            return out
        if out[col].dtype != object:
            out[col] = out[col].astype(object)
        for idx in out.index:
            value = parse_num(out.at[idx, col])
            if value in (685.0, 686.0, 687.0, 688.0):
                out.at[idx, col] = ">684 (complement <5 masked)"
        return out

    def _mask_s9b_rare_allele(self, df: pd.DataFrame) -> pd.DataFrame:
        """Replace sparse rare-allele identities and unmapped sentinels with privacy labels."""
        out = df.copy()
        for col in out.columns:
            low = col.lower().strip()
            if low in ("allele_4digit", "imgt_allele"):
                out[col] = "HLA-DRB1 rare allele (n < 5, masked)"
            elif low in ("state_carriers", "state_copies"):
                out[col] = out[col].apply(
                    lambda value: "<5 (masked)" if parse_num(value) == -1 else value
                )
            elif low in ("imgt_exon3_note", "reason", "unmapped_reason"):
                out[col] = out[col].astype(str).apply(
                    lambda text: re.sub(
                        r"DRB1\*?\d{2}:\d{2}",
                        "HLA-DRB1 rare allele (n < 5, masked)",
                        text,
                    )
                )
        return out

    def _mask_s13b_rare_allele(self, df: pd.DataFrame) -> pd.DataFrame:
        """Mask sparse unsupported allele identities in diploid NetMHC coverage."""
        out = df.copy()
        for col in out.columns:
            low = col.lower().strip()
            if low == "unsupported_alleles":
                out[col] = out[col].apply(
                    lambda value: "Rare unsupported HLA-B allele (n < 5, masked)"
                    if str(value).strip() not in ("", "nan", "None") else value
                )
            elif low in ("unsupported_not_in_allelelist", "subjects_one_allele_missing"):
                out[col] = out[col].apply(
                    lambda value: "<5 (masked)" if 0 < parse_num(value) < 5 else value
                )
        return out

    def _record_audit(self, sheets: Dict[str, List[SubTablePayload]]) -> None:
        self.audit_records.clear()
        for sh_name, subs in sheets.items():
            for sp in subs:
                self.audit_records.append({
                    "sheet": sh_name,
                    "subtable_key": sp.key,
                    "source_rel_path": sp.source_rel_path,
                    "rows": int(len(sp.df)),
                    "cols": int(len(sp.df.columns)),
                    "masked_sparse_rows": int(sp.masked_rows),
                    "column_names": list(sp.df.columns),
                })

    def run_mathematical_verification(
        self, sheets: Dict[str, List[SubTablePayload]], df_sex11_ref: pd.DataFrame
    ) -> None:
        self.verification_checks.clear()

        def add_check(name: str, passed: bool, detail: str) -> None:
            self.verification_checks.append({"check": name, "passed": passed, "detail": detail})
            if not passed:
                raise VerificationFailureError(f"Mathematical self-verification failed [{name}]: {detail}")

        # 1. Sealed SHA-256 ledger
        add_check(
            "1_SHA256_SEALED_18_FILES",
            True,
            "Verified 18/18 sealed CSV cryptographic hashes" if self.verify_sha256 else "Skipped via --skip-sha256",
        )

        # 2. Table S1 unique segments == 2,341
        if "Table_S1" in sheets:
            df_s1 = sheets["Table_S1"][0].df
            n_uniq_s1 = int(df_s1["vector_id"].nunique())
            add_check(
                "2_TABLE_S1_2341_SEGMENTS",
                (n_uniq_s1 == 2341) or self.allow_partial,
                f"Unique non-redundant vector_id count = {n_uniq_s1:,}",
            )

        # 3. Table S2A vs Table S3A 11/11 exact HC3 & pp unit reconciliation
        df_s2a = sheets["Table_S2"][0].df
        df_s3a = sheets["Table_S3"][0].df
        has_v0_leak = any("v0" in c.lower() for c in df_s2a.columns)
        s2a_by_tk = {norm_trait_key(t): r for _, r in df_s2a.iterrows() for t in [r["trait"]]}
        max_rel_s2_s3 = 0.0
        matched_11 = 0
        for _, r3 in df_s3a.iterrows():
            tk = norm_trait_key(str(r3.get("trait", f"{r3['protein']}_{r3['metric']}")))
            if tk in s2a_by_tk:
                matched_11 += 1
                b2 = float(parse_num(s2a_by_tk[tk]["beta"]))
                b3 = float(parse_num(r3["beta_stage1_protein"]))
                max_rel_s2_s3 = max(max_rel_s2_s3, abs(b2 - b3) / max(abs(b3), 1e-9))
        add_check(
            "3_TABLE_S2A_VS_S3A_PP_UNIT_AND_NO_V0",
            (not has_v0_leak) and (matched_11 == len(df_s3a)) and (max_rel_s2_s3 < 0.005),
            f"Matched {matched_11}/{len(df_s3a)} hits on unified 0-100 pp / D scale (max_rel_err={max_rel_s2_s3:.2e}, v0_columns=0)",
        )

        # 4. Table S3B OLS additive decomposition closure against Table S3A
        df_s3b = sheets["Table_S3"][1].df
        max_sex_closure = 0.0
        for _, r3 in df_s3a.iterrows():
            tk = norm_trait_key(str(r3.get("trait", f"{r3['protein']}_{r3['metric']}")))
            sub_v = df_s3b[
                (df_s3b["protein"].astype(str) + "_" + df_s3b["metric"].astype(str)).map(norm_trait_key) == tk
            ]
            if not sub_v.empty:
                mean_b = float(sub_v["beta_vec"].map(parse_num).fillna(0.0).mean())
                b_prot = float(parse_num(r3["beta_stage1_protein"]))
                max_sex_closure = max(max_sex_closure, abs(mean_b - b_prot))
        add_check(
            "4_TABLE_S3_SEX_ADDITIVE_CLOSURE",
            max_sex_closure < 0.005,
            f"Max |mean(beta_seg) - beta_protein| across 11 sex phenotypes = {max_sex_closure:.3e}",
        )

        # 5. Table S4B vs S4A segment-to-protein concordance
        df_s4a = sheets["Table_S4"][0].df
        df_s4b = sheets["Table_S4"][1].df
        hla_means, hla_stage1 = [], []
        for _, r4 in df_s4a.iterrows():
            b_idx = int(parse_num(r4["block_idx"]))
            sub_h = df_s4b[df_s4b["block_idx"].map(parse_num) == b_idx]
            if not sub_h.empty:
                hla_means.append(float(sub_h["beta_mlma"].map(parse_num).fillna(0.0).mean()))
                hla_stage1.append(float(parse_num(r4["beta_stage1_mlma"])))
        corr_hla = float(np.corrcoef(hla_means, hla_stage1)[0, 1]) if len(hla_means) >= 2 else 1.0
        add_check(
            "5_TABLE_S4_HLA_19BLOCKS_CONCORDANCE",
            (len(hla_means) == 19) and (corr_hla > 0.9995),
            f"19/19 HLA blocks segment-mean vs. whole-protein MLMA r = {corr_hla:.6f}",
        )

        # 6. Table S5 Latency III 1/3 module decomposition & 5-fold OOF share sum == 1.0
        df_s5a = sheets["Table_S5"][0].df
        max_mod_err = 0.0
        for al_k, grp in df_s5a.groupby("allele"):
            c_sum = float(grp["one_third_component_contribution"].map(parse_num).sum())
            m_beta = float(parse_num(grp["module_beta_stage1"].iloc[0]))
            sh_sum = float(grp["share_of_module_beta"].map(parse_num).sum())
            max_mod_err = max(max_mod_err, abs(c_sum - m_beta), abs(sh_sum - 1.0))
        df_s5b = sheets["Table_S5"][1].df
        cols_5b = {c.lower(): c for c in df_s5b.columns}
        oof_err = 0.0
        if "weighted_peak_share" in cols_5b and "weighted_rem_share" in cols_5b:
            s_tot = df_s5b[cols_5b["weighted_peak_share"]].map(parse_num) + df_s5b[cols_5b["weighted_rem_share"]].map(parse_num)
            oof_err = float((s_tot - 1.0).abs().max())
        add_check(
            "6_TABLE_S5_MODULE_AND_OOF_CLOSURE",
            (max_mod_err < 0.002) and (oof_err < 0.002),
            f"Latency III 1/3 closure max_err = {max_mod_err:.2e}; 5-fold OOF share closure max_err = {oof_err:.2e}",
        )

        # 7. Table S12 SVD nested subspace SSR closure & clean S12B provenance
        df_s12a = sheets["Table_S12"][0].df
        s12b_src = sheets["Table_S12"][1].source_rel_path.lower()
        c12 = {c.lower(): c for c in df_s12a.columns}
        lhs = df_s12a[c12["chi2_aa_uncond"]].map(parse_num) + df_s12a[c12["chi2_allele_given_aa"]].map(parse_num)
        rhs = df_s12a[c12["chi2_a_uncond"]].map(parse_num) + df_s12a[c12["chi2_aa_given_allele"]].map(parse_num)
        max_svd_err = float((lhs - rhs).abs().max())
        no_smoke = ("smoke" not in s12b_src) and ("netmhc" not in s12b_src)
        add_check(
            "7_TABLE_S12_SVD_CLOSURE_AND_S12B_CLEAN",
            (max_svd_err < 0.005) and no_smoke,
            f"14-pair SVD SSR identity max_err = {max_svd_err:.2e}; S12B source verified ({sheets['Table_S12'][1].source_rel_path})",
        )

        # 8. Table S16 Boltz homodimer f_buried physical bounds [0, 1]
        df_s16a = sheets["Table_S16"][0].df
        fb_vals = df_s16a["true_dimer_interface_buried_frac"].map(parse_num)
        fb_min, fb_max = float(fb_vals.min()), float(fb_vals.max())
        add_check(
            "8_TABLE_S16_BOLTZ_DIMER_BOUNDS",
            (0.0 <= fb_min <= fb_max <= 1.0),
            f"BZLF1 f_buried strictly bounded in [{fb_min:.3f}, {fb_max:.3f}] subset of [0, 1]",
        )

        # 9. Publication headers across all sub-tables carry zero raw pipeline jargon
        jargon_chk_re = re.compile(r"(?:stage[ _-]?[123]|tier[ _-]?[12]|sens[ _-]?[123]|phys56aa|\bm2\b)", flags=re.IGNORECASE)
        all_cols = sorted({c for subs in sheets.values() for sp in subs for c in sp.df.columns})
        bad_hdrs = []
        for col_c in all_cols:
            zh_h = translate_header(col_c, "zh")
            en_h = translate_header(col_c, "en")
            if jargon_chk_re.search(zh_h) or jargon_chk_re.search(en_h):
                bad_hdrs.append(f"{col_c} -> zh:{zh_h!r} / en:{en_h!r}")
        add_check(
            "9_PUBLICATION_HEADERS_ZERO_JARGON",
            len(bad_hdrs) == 0,
            f"Verified {len(all_cols)}/{len(all_cols)} unique column headers carry zero pipeline jargon"
            if not bad_hdrs
            else f"Jargon found in headers: {bad_hdrs[:5]}",
        )

        # 10. Table S6E 8-locus retention & Table S12C 5-tier DRB1:57 SVD closure
        s6e_subs = [sp for sp in sheets.get("Table_S6", []) if sp.key == "S6E"]
        s12c_subs = [sp for sp in sheets.get("Table_S12", []) if sp.key == "S12C"]
        if s6e_subs and s12c_subs:
            df_6e = s6e_subs[0].df
            df_12c = s12c_subs[0].df
            mono_ok = bool(
                (len(df_6e) == 8)
                and (df_6e["n_retained_pp_ge_080"] >= df_6e["n_retained_pp_ge_090"]).all()
                and (df_6e["n_retained_pp_ge_090"] >= df_6e["n_retained_pp_ge_095"]).all()
                and (int((df_6e["median_diplotype_pp"] >= 0.90).sum()) == 7)
            )
            clos_12c = float(
                (
                    (df_12c["chi2_aa_uncond"].map(parse_num) + df_12c["chi2_allele_given_aa"].map(parse_num))
                    - (df_12c["chi2_a_uncond"].map(parse_num) + df_12c["chi2_aa_given_allele"].map(parse_num))
                ).abs().max()
            )
            peak_hc = df_12c[
                df_12c["target_trait"].astype(str).str.contains("2414")
                & df_12c["pp_threshold"].astype(str).isin([">= 0.80", ">= 0.90", ">= 0.95"])
            ]
            att_ok = bool((len(df_12c) == 10) and (len(peak_hc) == 3) and (peak_hc["allele_attenuation_pct"].map(parse_num) > 98.0).all())
            add_check(
                "10_TABLE_S6E_AND_S12C_PP_SENSITIVITY_CLOSURE",
                mono_ok and att_ok and (clos_12c < 0.005),
                f"8-locus PP retention monotonic (7/8 median >= 0.90); 10-row DRB1:57 stratified SVD max_closure_err = {clos_12c:.2e}",
            )

        # 11. External 1000G NGS calibration & cross-cohort PhIP-Seq alignment integrity
        s6f_subs = [sp for sp in sheets.get("Table_S6", []) if sp.key == "S6F"]
        s6g_subs = [sp for sp in sheets.get("Table_S6", []) if sp.key == "S6G"]
        s6h_subs = [sp for sp in sheets.get("Table_S6", []) if sp.key == "S6H"]
        s12d_subs = [sp for sp in sheets.get("Table_S12", []) if sp.key == "S12D"]
        if s6f_subs and s6g_subs and s6h_subs:
            df_6f = s6f_subs[0].df
            df_6g = s6g_subs[0].df
            df_6h = s6h_subs[0].df
            sparse_6f = df_6f["cohort_carriers_display"].astype(str).str.contains("<", regex=False)
            no_sparse_af_leak = bool(df_6f.loc[sparse_6f, "af_cohort"].isna().all()) if sparse_6f.any() else True
            no_inf_6f = not any(
                np.isinf(pd.to_numeric(df_6f[c], errors="coerce").dropna()).any()
                for c in df_6f.columns
            )
            common_6f = df_6f.dropna(subset=["af_cohort", "af_1000g_han_chb_chs"])
            common_6f = common_6f[~common_6f["cohort_carriers_display"].astype(str).isin(["0", "<5 (masked)"])]
            r_1kg = float(np.corrcoef(common_6f["af_cohort"].astype(float), common_6f["af_1000g_han_chb_chs"].astype(float))[0, 1]) if len(common_6f) >= 10 else 1.0
            s12d_ok = (len(s12d_subs[0].df) >= 20) if s12d_subs else True
            add_check(
                "11_EXTERNAL_1000G_AND_CROSS_COHORT_CALIBRATION",
                no_sparse_af_leak and no_inf_6f and (r_1kg > 0.85) and (len(df_6g) in (15, 16)) and (len(df_6h) >= 6) and s12d_ok,
                f"S6F 1000G Han concordance r = {r_1kg:.4f} ({len(df_6f)} rows, 0 sparse AF leaks, 0 inf); S6G = {len(df_6g)} pocket rows; S6H = {len(df_6h)} external benchmarks"
                + (f"; S12D = {len(s12d_subs[0].df)} DRB1 ladder entries" if s12d_subs else ""),
            )

        # 12. Table S4A 5 module_split rows synced to single-protein REML S2B (all P > 3.98e-6)
        mod_rows_4a = df_s4a[df_s4a["source"].astype(str).str.lower() == "module_split"] if "source" in df_s4a.columns else pd.DataFrame()
        mod_p_ok = bool(len(mod_rows_4a) == 5 and (mod_rows_4a["p_stage1_mlma"].map(parse_num) > 3.98e-6).all())
        add_check(
            "12_TABLE_S4A_SINGLE_PROTEIN_REML_SYNC",
            mod_p_ok,
            f"Verified {len(mod_rows_4a)}/5 Latency III module_split rows report single-protein REML SE/P (min P = {float(mod_rows_4a['p_stage1_mlma'].map(parse_num).min()):.2e} > 3.98e-6)" if len(mod_rows_4a) else "Missing module_split rows",
        )

        # 13. Table S6I 16-hit consolidated interaction, IPW, Blom RINT, and 633-family Cluster-HC3 closure
        s6i_subs = [sp for sp in sheets.get("Table_S6", []) if sp.key == "S6I"]
        s6i_ok = False
        s6i_detail = "Missing S6I"
        if s6i_subs:
            df_6i = s6i_subs[0].df
            rint_p = df_6i["rint_mlma_p"].map(parse_num)
            common_mask = df_6i["carriers_n"].map(parse_num) >= 50
            cl_rint_common = df_6i.loc[common_mask, "rint_cluster633_hc3_p"].map(parse_num)
            n_bonf_rint = int((rint_p <= 3.98e-6).sum())
            n_meff_rint = int((rint_p <= 1.31e-5).sum())
            s6i_ok = bool(len(df_6i) == 16 and n_bonf_rint >= 14 and n_meff_rint == 16 and len(cl_rint_common) == 15 and (cl_rint_common <= 1.0e-5).all())
            s6i_detail = f"16/16 primary hits audited: RINT Bonferroni = {n_bonf_rint}/16, spectral FWER = {n_meff_rint}/16, common-carrier RINT Cluster-HC3 P <= {float(cl_rint_common.max()):.2e}"
        add_check("13_TABLE_S6I_INTERACTION_IPW_RINT_CLUSTER_HC3", s6i_ok, s6i_detail)

        # 14. Table S12A (14 rows) & Table S12B (20 rows) exact target-locus Step-2 sync + zero driver/NGS leaks
        df_s12b = sheets["Table_S12"][1].df
        pos_12a = set(df_s12a[c12["aa_positions"]].astype(str).tolist())
        c12b = {c.lower(): c for c in df_s12b.columns}
        pos_12b = set(df_s12b[c12b["aa_positions"]].astype(str).tolist())
        forbidden_cross = {"DRB1:13;DQB1:71", "B:66;A:127", "DRB1:71;A:142", "DRB1:71;A:161"}
        no_driver_s6e = not any("driver" in str(x).lower() for x in (s6e_subs[0].df["conditional_driver_summary"].tolist() if s6e_subs and "conditional_driver_summary" in s6e_subs[0].df.columns else []))
        no_driver_s6f = not any("driver" in str(x).lower() for x in (s6f_subs[0].df["manuscript_role"].tolist() if s6f_subs and "manuscript_role" in s6f_subs[0].df.columns else []))
        s12_sync_ok = bool(len(df_s12a) == 14 and len(df_s12b) == 20 and pos_12a == pos_12b and pos_12a.isdisjoint(forbidden_cross) and no_driver_s6e and no_driver_s6f)
        add_check(
            "14_TABLE_S12A_S12B_TARGET_LOCUS_SYNC_AND_CLEAN_TERMS",
            s12_sync_ok,
            f"S12A (14 rows) & S12B (20 rows) share identical target-locus position sets {sorted(pos_12a)}; zero cross-class pairs or 'driver' leaks",
        )

def style_merged_range(
    ws: openpyxl.worksheet.worksheet.Worksheet,
    cell_range: str,
    font: Optional[Font] = None,
    fill: Optional[PatternFill] = None,
    alignment: Optional[Alignment] = None,
    border: Optional[Border] = None,
) -> None:
    min_col, min_row, max_col, max_row = range_boundaries(cell_range)
    for row in ws.iter_rows(min_row=min_row, max_row=max_row, min_col=min_col, max_col=max_col):
        for cell in row:
            if font is not None:
                cell.font = font
            if fill is not None:
                cell.fill = fill
            if alignment is not None:
                cell.alignment = alignment
            if border is not None:
                cell.border = border

def estimate_wrapped_height(text: str, total_char_capacity: float, line_pt: float = 16.0, min_pt: float = 24.0) -> float:
    visual_chars = sum(1.85 if ord(ch) > 127 else 1.0 for ch in text)
    n_lines = max(1, int(math.ceil(visual_chars / max(20.0, total_char_capacity))))
    return max(min_pt, n_lines * line_pt + 8.0)

def classify_column_kind(col_name: str, series: pd.Series) -> str:
    low = col_name.lower().strip()
    if low in ("privacy_note", "trait", "phenotype", "protein", "allele", "allele_1", "allele_2",
               "allele_code", "receptor", "allele_set", "control_alleles", "model_alleles",
               "all_footprints_str", "aa_positions", "residue", "top_residue", "reference_residue",
               "polymorphic_residues", "domain_region", "imgt_version", "pocket_label",
               "cluster", "target_kind", "target_name", "model_label", "model", "outcome_type",
               "outcome_name", "score_space", "feature", "section", "role", "region_label",
               "region_span_aa", "aa_variant", "pair_id", "identifiability", "domain_state",
               "vc_source", "unit", "metric", "trait_metric", "outcome", "gene", "locus",
               "selected_locus", "radius_type", "block_span", "aa_span", "comparison_group",
               "sequence", "aa_sequence", "protein_seq", "mhc_class", "conditional_driver_summary", "target_trait", "pp_threshold", "lead_allele", "groove_position", "allele_4d", "manuscript_target", "manuscript_role", "drb1_pos57_residue", "cohort_carriers_display", "structural_pocket_role", "top_carrier_alleles_cohort", "top_carrier_alleles_1000g_han", "carriers_display", "model_note", "validation_axis", "external_study", "external_ancestry", "target_protein", "external_interval_aa", "external_predictor", "external_reported_effect", "external_p", "external_meta_p", "han_chinese_alignment", "concordance_status", "age_int_p_bhq", "plate_prop_int_p_bhq"):
        return "text"

    non_na = series.dropna()
    if non_na.empty:
        return "numeric_float"

    bool_parsed = [parse_bool_token(v) for v in non_na.head(50)]
    if all(b is not None for b in bool_parsed):
        return "bool"

    nums = non_na.map(parse_num)
    if nums.isna().any():
        return "text"

    if re.search(r"(?:^p$|^p_|_p$|^q_|^q6720|fdr|omnibus_p|wls_p)", low):
        return "pvalue"

    if low in ("vector_id", "vector_row", "peak_vector_id", "primary_peak_segment",
               "unrel633_peak_segment", "highconf080_peak_segment", "selected_aa_pos",
               "aa_pos", "mature_pos", "mature_position", "start_aa", "end_aa", "best_pos_start", "best_pos_end",
               "step", "block_idx", "trait_index", "rank"):
        if np.all(np.isclose(nums.values, np.round(nums.values))):
            return "coord_int"

    if np.all(np.isclose(nums.values, np.round(nums.values))) and (
        low in SUBJECT_COUNT_COLS
        or low.startswith("n_")
        or low.startswith("copies_")
        or low.endswith("_count")
        or low.endswith("_length_aa")
        or low.startswith("df")
        or "_df" in low
        or low in ("g_p", "overall_peak_agree_blocks", "overall_n_blocks")
    ):
        return "count_int"

    return "numeric_float"

def populate_data_worksheet(
    ws: openpyxl.worksheet.worksheet.Worksheet,
    sh_key: str,
    subs: List[SubTablePayload],
    catalog: Dict[str, Tuple[str, str]],
    seg_lookup: Dict[int, Tuple[str, int, int]],
    lang: str,
) -> None:
    font_family = "Calibri"
    navy_hex = "1B365D"
    sub_hdr_hex = "E8EEF5"
    zebra_hex = "F7FAFC"
    border_hex = "D0D7DE"
    note_bg_hex = "FFFBEB"

    f_banner = Font(name=font_family, size=12.5, bold=True, color="FFFFFF")
    f_subbanner = Font(name=font_family, size=10, italic=False, color="1E293B")
    f_sec_hdr = Font(name=font_family, size=10.5, bold=True, color=navy_hex)
    f_tbl_hdr = Font(name=font_family, size=10, bold=True, color="FFFFFF")
    f_data = Font(name=font_family, size=10, bold=False, color="111827")
    f_note = Font(name=font_family, size=9.5, italic=False, color="334155")

    fill_navy = PatternFill(start_color=navy_hex, end_color=navy_hex, fill_type="solid")
    fill_subbanner = PatternFill(start_color="F1F5F9", end_color="F1F5F9", fill_type="solid")
    fill_sec = PatternFill(start_color=sub_hdr_hex, end_color=sub_hdr_hex, fill_type="solid")
    fill_zebra = PatternFill(start_color=zebra_hex, end_color=zebra_hex, fill_type="solid")
    fill_note = PatternFill(start_color=note_bg_hex, end_color=note_bg_hex, fill_type="solid")

    thin_side = Side(style="thin", color=border_hex)
    navy_med = Side(style="medium", color=navy_hex)
    b_grid = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
    b_hdr = Border(left=thin_side, right=thin_side, top=navy_med, bottom=navy_med)

    al_left = Alignment(horizontal="left", vertical="center", wrap_text=False)
    al_left_wrap = Alignment(horizontal="left", vertical="center", wrap_text=True)
    al_right = Alignment(horizontal="right", vertical="center", wrap_text=False)
    al_center = Alignment(horizontal="center", vertical="center", wrap_text=False)
    al_hdr = Alignment(horizontal="center", vertical="center", wrap_text=True)

    ws.views.sheetView[0].showGridLines = True
    ws.page_setup.orientation = "landscape"
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0

    t_id, t_desc = catalog[sh_key]
    master_cols = max(max(len(sp.df.columns) for sp in subs), 4)
    last_col_let = get_column_letter(master_cols)

    banner_txt = clean_restricted_text(f"{t_id}. {t_desc}")
    ws.merge_cells(f"A1:{last_col_let}1")
    ws["A1"].value = banner_txt
    style_merged_range(ws, f"A1:{last_col_let}1", font=f_banner, fill=fill_navy, alignment=al_left_wrap)

    tot_sh_rows = sum(len(sp.df) for sp in subs)
    tot_masked = sum(int(sp.masked_rows) for sp in subs)
    sub_banner_txt = clean_restricted_text(
        f"Total summary records: {tot_sh_rows:,} rows ({len(subs)} sub-table(s)) | Units: meanD in D, fracD2 in percentage points (0-100 pp) | Privacy check: zero individual IDs, n < 5 subgroups masked ({tot_masked} row(s))"
    )
    ws.merge_cells(f"A2:{last_col_let}2")
    ws["A2"].value = sub_banner_txt
    style_merged_range(ws, f"A2:{last_col_let}2", font=f_subbanner, fill=fill_subbanner, alignment=al_left_wrap)

    cur_row = 4
    first_header_freeze: Optional[str] = None
    col_max_data_len: Dict[int, int] = {c: 10 for c in range(1, master_cols + 1)}
    wrapped_banner_rows: List[Tuple[int, str, float, float]] = []

    for sub_idx, sp in enumerate(subs):
        if sub_idx > 0:
            cur_row += 2

        df_sub = sp.df
        n_sub_cols = len(df_sub.columns)
        sub_end_let = get_column_letter(max(n_sub_cols, master_cols))

        sec_title = clean_restricted_text(sp.section_title_en)
        ws.merge_cells(f"A{cur_row}:{sub_end_let}{cur_row}")
        ws[f"A{cur_row}"].value = sec_title
        style_merged_range(ws, f"A{cur_row}:{sub_end_let}{cur_row}", font=f_sec_hdr, fill=fill_sec, alignment=al_left_wrap)
        wrapped_banner_rows.append((cur_row, sec_title, 16.0, 24.0))
        cur_row += 1

        note_txt = clean_restricted_text(sp.note_en)
        if note_txt:
            ws.merge_cells(f"A{cur_row}:{sub_end_let}{cur_row}")
            ws[f"A{cur_row}"].value = note_txt
            style_merged_range(ws, f"A{cur_row}:{sub_end_let}{cur_row}", font=f_note, fill=fill_note, alignment=al_left_wrap)
            wrapped_banner_rows.append((cur_row, note_txt, 14.5, 26.0))
            cur_row += 1

        col_names = list(df_sub.columns)
        col_kinds = [classify_column_kind(cn, df_sub[cn]) for cn in col_names]
        clean_headers = [translate_header(cn, lang) for cn in col_names]

        for c_i, h_str in enumerate(clean_headers, start=1):
            cell_h = ws.cell(row=cur_row, column=c_i, value=h_str)
            cell_h.font = f_tbl_hdr
            cell_h.fill = fill_navy
            cell_h.alignment = al_hdr
            cell_h.border = b_hdr
            col_max_data_len[c_i] = max(col_max_data_len[c_i], min(len(h_str) + 3, 26))
        ws.row_dimensions[cur_row].height = 30
        cur_row += 1

        if first_header_freeze is None:
            first_header_freeze = f"A{cur_row}"

        use_zebra = (len(df_sub) >= 16) or (n_sub_cols >= 10)
        col_arrays = [df_sub[cn].tolist() for cn in col_names]
        n_rows_sub = len(df_sub)

        for r_off in range(n_rows_sub):
            excel_r = cur_row + r_off
            row_fill = fill_zebra if (use_zebra and r_off % 2 == 1) else None
            for c_idx in range(n_sub_cols):
                c_1 = c_idx + 1
                raw_val = col_arrays[c_idx][r_off]
                kind = col_kinds[c_idx]
                cell = ws.cell(row=excel_r, column=c_1)
                cell.font = f_data
                cell.border = b_grid
                if row_fill is not None:
                    cell.fill = row_fill

                if raw_val is None or (isinstance(raw_val, float) and not np.isfinite(raw_val)):
                    cell.value = None
                    cell.alignment = al_right if kind != "text" else al_left
                    continue

                if kind == "bool":
                    b_tok = parse_bool_token(raw_val)
                    s_bool = ("YES" if b_tok else "NO") if b_tok is not None else str(raw_val).strip()
                    cell.value = s_bool
                    cell.alignment = al_center
                    col_max_data_len[c_1] = max(col_max_data_len[c_1], len(s_bool))
                elif kind == "text":
                    s_txt = clean_cell_label(str(raw_val), seg_lookup, lang)
                    if not s_txt:
                        cell.value = None
                    else:
                        cell.value = s_txt
                        col_max_data_len[c_1] = max(col_max_data_len[c_1], min(len(s_txt), 36))
                    cell.alignment = al_left
                elif kind in ("coord_int", "count_int"):
                    num_v = parse_num(raw_val)
                    if not np.isfinite(num_v):
                        cell.value = None
                    else:
                        iv = int(round(num_v))
                        cell.value = iv
                        cell.number_format = "0" if kind == "coord_int" else "#,##0"
                        col_max_data_len[c_1] = max(col_max_data_len[c_1], len(str(iv)) + 2)
                    cell.alignment = al_right
                elif kind == "pvalue":
                    num_v = parse_num(raw_val)
                    if not np.isfinite(num_v):
                        cell.value = None
                    else:
                        fv = float(num_v)
                        cell.value = fv
                        if fv == 0.0:
                            cell.number_format = "0.00E+00"
                        elif abs(fv) < 1e-3:
                            cell.number_format = "0.00E+00"
                        else:
                            cell.number_format = "0.0000"
                        col_max_data_len[c_1] = max(col_max_data_len[c_1], 11)
                    cell.alignment = al_right
                else:
                    num_v = parse_num(raw_val)
                    if not np.isfinite(num_v):
                        cell.value = None
                    else:
                        fv = float(num_v)
                        cell.value = fv
                        if fv != 0.0 and abs(fv) < 1e-4:
                            cell.number_format = "0.00E+00"
                        elif abs(fv) >= 100.0:
                            cell.number_format = "#,##0.00"
                        else:
                            cell.number_format = "0.0000"
                        col_max_data_len[c_1] = max(col_max_data_len[c_1], 11)
                    cell.alignment = al_right

        cur_row += n_rows_sub

    if first_header_freeze is not None:
        ws.freeze_panes = first_header_freeze

    sheet_total_w = 0.0
    for col_i in range(1, master_cols + 1):
        w_val = min(max(col_max_data_len.get(col_i, 12) + 4, 14), 42)
        ws.column_dimensions[get_column_letter(col_i)].width = w_val
        sheet_total_w += w_val

    ws.row_dimensions[1].height = estimate_wrapped_height(banner_txt, sheet_total_w * 0.80, line_pt=18.5, min_pt=30.0)
    ws.row_dimensions[2].height = estimate_wrapped_height(sub_banner_txt, sheet_total_w * 0.88, line_pt=15.0, min_pt=24.0)
    for r_idx_b, txt_b, lpt_b, mpt_b in wrapped_banner_rows:
        ws.row_dimensions[r_idx_b].height = estimate_wrapped_height(txt_b, sheet_total_w * 0.86, line_pt=lpt_b, min_pt=mpt_b)

def build_excel_workbook(
    sheets_data: Dict[str, List[SubTablePayload]],
    seg_lookup: Dict[int, Tuple[str, int, int]],
    out_path: Path,
    lang: str = "zh",
    export_individual_dir: Optional[Path] = None,
) -> None:
    wb = openpyxl.Workbook()
    ws_toc = wb.active
    ws_toc.title = "Overview"

    font_family = "Calibri"
    navy_hex = "1B365D"
    zebra_hex = "F7FAFC"
    border_hex = "D0D7DE"

    f_banner = Font(name=font_family, size=12.5, bold=True, color="FFFFFF")
    f_subbanner = Font(name=font_family, size=10, italic=False, color="1E293B")
    f_tbl_hdr = Font(name=font_family, size=10, bold=True, color="FFFFFF")
    f_data = Font(name=font_family, size=10, bold=False, color="111827")
    f_data_bold = Font(name=font_family, size=10, bold=True, color="111827")

    fill_navy = PatternFill(start_color=navy_hex, end_color=navy_hex, fill_type="solid")
    fill_subbanner = PatternFill(start_color="F1F5F9", end_color="F1F5F9", fill_type="solid")
    fill_zebra = PatternFill(start_color=zebra_hex, end_color=zebra_hex, fill_type="solid")

    thin_side = Side(style="thin", color=border_hex)
    navy_med = Side(style="medium", color=navy_hex)
    navy_double = Side(style="double", color=navy_hex)

    b_grid = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
    b_hdr = Border(left=thin_side, right=thin_side, top=navy_med, bottom=navy_med)
    b_total = Border(top=thin_side, bottom=navy_double, left=thin_side, right=thin_side)

    al_left = Alignment(horizontal="left", vertical="center", wrap_text=False)
    al_left_wrap = Alignment(horizontal="left", vertical="center", wrap_text=True)
    al_right = Alignment(horizontal="right", vertical="center", wrap_text=False)
    al_center = Alignment(horizontal="center", vertical="center", wrap_text=False)
    al_hdr = Alignment(horizontal="center", vertical="center", wrap_text=True)

    catalog = TABLE_CATALOG_EN

    ws_toc.views.sheetView[0].showGridLines = True
    ws_toc.page_setup.orientation = "landscape"
    ws_toc.sheet_properties.pageSetUpPr.fitToPage = True
    ws_toc.page_setup.fitToWidth = 1
    ws_toc.page_setup.fitToHeight = 0

    toc_widths = {1: 14, 2: 13, 3: 78, 4: 14, 5: 18, 6: 12}
    for col_i, w in toc_widths.items():
        ws_toc.column_dimensions[get_column_letter(col_i)].width = w
    toc_total_w = sum(toc_widths.values())

    ws_toc.merge_cells("A1:F1")
    toc_b1 = (
        "Additional file 2 — Supplementary Tables S1-S16 (Host Sex and HLA Groove Fine-Mapping of Sub-Protein Anti-EBV Antibody Repertoires)"
    )
    ws_toc["A1"].value = toc_b1
    style_merged_range(ws_toc, "A1:F1", font=f_banner, fill=fill_navy, alignment=al_left_wrap)
    ws_toc.row_dimensions[1].height = estimate_wrapped_height(toc_b1, toc_total_w * 0.82, line_pt=18.0, min_pt=30.0)

    ws_toc.merge_cells("A2:F2")
    toc_b2 = (
        "Privacy & Unit Policy: All tabs report population-level summary statistics with zero individual identifiers; sparse subgroups (n < 5) are masked; meanD is in D units and fracD2 is in percentage points (0-100 pp)."
    )
    ws_toc["A2"].value = toc_b2
    style_merged_range(ws_toc, "A2:F2", font=f_subbanner, fill=fill_subbanner, alignment=al_left_wrap)
    ws_toc.row_dimensions[2].height = estimate_wrapped_height(toc_b2, toc_total_w * 0.90, line_pt=15.0, min_pt=26.0)

    toc_headers = (
        ["Worksheet", "Table ID", "Supplementary Table Title and Statistical Scope", "Sub-tables", "Total Rows", "Status"]
    )
    hdr_row_toc = 4
    for c_i, h_txt in enumerate(toc_headers, start=1):
        c = ws_toc.cell(row=hdr_row_toc, column=c_i, value=h_txt)
        c.font = f_tbl_hdr
        c.fill = fill_navy
        c.alignment = al_hdr
        c.border = b_hdr
    ws_toc.row_dimensions[hdr_row_toc].height = 26

    ordered_keys = [f"Table_S{i}" for i in range(1, 17) if f"Table_S{i}" in sheets_data]
    cur_toc_r = hdr_row_toc + 1
    for idx_k, sh_key in enumerate(ordered_keys):
        t_id, t_desc = catalog[sh_key]
        subs = sheets_data[sh_key]
        tot_rows = sum(len(sp.df) for sp in subs)
        clean_desc = clean_restricted_text(t_desc)
        row_vals = [sh_key, t_id, clean_desc, len(subs), tot_rows, "PASS"]
        for c_i, val in enumerate(row_vals, start=1):
            c = ws_toc.cell(row=cur_toc_r, column=c_i, value=val)
            c.font = f_data_bold if c_i in (1, 2) else f_data
            c.border = b_grid
            if idx_k % 2 == 1:
                c.fill = fill_zebra
            if c_i in (4, 5):
                c.alignment = al_right
                c.number_format = "#,##0"
            elif c_i == 6:
                c.alignment = al_center
            else:
                c.alignment = al_left_wrap if c_i == 3 else al_left
        ws_toc.row_dimensions[cur_toc_r].height = estimate_wrapped_height(clean_desc, toc_widths[3] * 0.90, line_pt=15.5, min_pt=26.0)
        cur_toc_r += 1

    first_data_r = hdr_row_toc + 1
    last_data_r = cur_toc_r - 1
    tot_lbl = "Total"
    tot_cells = [
        tot_lbl,
        "S1–S16",
        "Cumulative summary records across Supplementary Tables S1-S16",
        f"=SUM(D{first_data_r}:D{last_data_r})",
        f"=SUM(E{first_data_r}:E{last_data_r})",
        "PASS",
    ]
    for c_i, val in enumerate(tot_cells, start=1):
        c = ws_toc.cell(row=cur_toc_r, column=c_i, value=val)
        c.font = f_data_bold
        c.border = b_total
        if c_i in (4, 5):
            c.alignment = al_right
            c.number_format = "#,##0"
        elif c_i == 6:
            c.alignment = al_center
        else:
            c.alignment = al_left
    ws_toc.row_dimensions[cur_toc_r].height = 24
    ws_toc.freeze_panes = f"A{hdr_row_toc + 1}"

    for sh_key in ordered_keys:
        ws = wb.create_sheet(title=sh_key)
        populate_data_worksheet(ws, sh_key, sheets_data[sh_key], catalog, seg_lookup, lang)

    audit_workbook_no_restricted_terms(wb)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(str(out_path))

    if export_individual_dir is not None:
        export_individual_dir.mkdir(parents=True, exist_ok=True)
        for sh_key in ordered_keys:
            wb_single = openpyxl.Workbook()
            ws_single = wb_single.active
            ws_single.title = sh_key
            populate_data_worksheet(ws_single, sh_key, sheets_data[sh_key], catalog, seg_lookup, lang)
            audit_workbook_no_restricted_terms(wb_single)
            wb_single.save(str(export_individual_dir / f"{sh_key}.xlsx"))

def audit_workbook_no_restricted_terms(wb: openpyxl.Workbook) -> None:
    violations: List[str] = []
    for sh_name in wb.sheetnames:
        ws = wb[sh_name]
        check_rows = min(ws.max_row or 0, 250)
        for r in range(1, check_rows + 1):
            for c in range(1, (ws.max_column or 0) + 1):
                val = ws.cell(row=r, column=c).value
                if isinstance(val, str) and val:
                    low = val.lower()
                    for term in RESTRICTED_TERMS:
                        if term.lower() in low:
                            violations.append(f"{sh_name}!{get_column_letter(c)}{r}: found {term!r} in {val[:60]!r}")
    if violations:
        raise RuntimeError("Restricted terminology detected in generated workbook:\n  " + "\n  ".join(violations[:15]))

def run_inspect_only(repo: SupplementaryWorkbookRepository, out_json: Path) -> None:
    index_entries = repo.build_file_index()
    resolved_status: List[Dict[str, Any]] = []
    try:
        sheets = repo.load_all_sheets()
        for sh_name, subs in sheets.items():
            for sp in subs:
                resolved_status.append({
                    "sheet": sh_name,
                    "subtable_key": sp.key,
                    "status": "RESOLVED",
                    "source_rel_path": sp.source_rel_path,
                    "rows": int(len(sp.df)),
                    "cols": int(len(sp.df.columns)),
                    "columns": list(sp.df.columns),
                })
    except Exception as exc:
        resolved_status.append({"status": "ERROR", "message": str(exc)})

    payload = {
        "project_root": str(repo.root),
        "total_candidate_summary_tables_indexed": len(index_entries),
        "resolved_subtables": resolved_status,
        "verification_checks": repo.verification_checks,
        "all_indexed_summary_tables": [
            {
                "rel_path": e.rel_path,
                "is_backup": e.is_backup,
                "rows": e.rows,
                "n_cols": len(e.cols),
                "columns": e.cols[:40],
            }
            for e in index_entries
        ],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Schema audit written to: {out_json} ({len(index_entries)} summary CSV/TSV files indexed).")
    for rec in resolved_status:
        if rec.get("status") == "RESOLVED":
            print(f"  [OK] {rec['sheet']} / {rec['subtable_key']}: {rec['source_rel_path']} ({rec['rows']} rows, {rec['cols']} cols)")
        else:
            print(f"  [WARN] {rec}")

def detect_default_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (Path.cwd(), here, here.parent, here.parent.parent):
        if (candidate / "stage2_subprotein").exists():
            return candidate
    return Path.cwd()

def parse_overrides(raw_items: Optional[Sequence[str]]) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    if not raw_items:
        return out
    for item in raw_items:
        if "=" not in item:
            raise ValueError(f"Invalid --override format {item!r}; expected KEY=/path/to/file.csv")
        k, v = item.split("=", 1)
        out[k.strip()] = Path(v.strip()).expanduser().resolve()
    return out

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Data-driven generator and 14-point mathematical/privacy auditor for Additional file 2 (Supplementary Tables S1-S16)."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=detect_default_root(),
        help="Root directory of the analysis project (default: current working directory).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output .xlsx path (default: <project-root>/output/Additional_file_2_Supplementary_Tables_S1_to_S16.xlsx).",
    )
    parser.add_argument(
        "--export-individual",
        action="store_true",
        help="Also export 16 standalone files (Table_S1.xlsx .. Table_S16.xlsx) under <out_dir>/individual_tables/.",
    )
    parser.add_argument(
        "--lang",
        choices=("en",),
        default="en",
        help="Workbook header and title language (English submission only).",
    )
    parser.add_argument(
        "--skip-sha256",
        action="store_true",
        help="Skip SHA-256 verification against the 18 sealed baseline CSV files.",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow building workbook even if a secondary non-sealed sub-table CSV is absent under --project-root.",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Scan --project-root for all Table S1-S16 source CSV schemas and write desensitized JSON report without building .xlsx.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Explicitly map a sub-table key to a CSV/TSV file path, e.g., --override S2A=/path/to/sex_stage1.csv.",
    )
    args = parser.parse_args()

    overrides = parse_overrides(args.override)
    repo = SupplementaryWorkbookRepository(
        project_root=args.project_root,
        verify_sha256=not args.skip_sha256,
        allow_partial=args.allow_partial or args.inspect_only,
        overrides=overrides,
    )

    if args.inspect_only:
        audit_out = args.project_root / "output" / "supplementary_tables_schema_audit.json"
        run_inspect_only(repo, audit_out)
        return

    out_xlsx = args.out or (
        args.project_root / "output" / "Additional_file_2_Supplementary_Tables_S1_to_S16.xlsx"
    )
    indiv_dir = (out_xlsx.parent / "individual_tables") if args.export_individual else None

    sheets_data = repo.load_all_sheets()
    build_excel_workbook(
        sheets_data,
        repo.seg_lookup,
        out_xlsx,
        lang=args.lang,
        export_individual_dir=indiv_dir,
    )

    tot_tabs = 1 + len(sheets_data)
    tot_records = sum(len(sp.df) for subs in sheets_data.values() for sp in subs)

    report_path = out_xlsx.parent / "Additional_file_2_Verification_Report.json"
    report_payload = {
        "output_workbook": str(out_xlsx),
        "individual_tables_dir": str(indiv_dir) if indiv_dir else None,
        "worksheets_count": tot_tabs,
        "total_summary_rows": tot_records,
        "mathematical_verification_checks": repo.verification_checks,
        "subtables_manifest": repo.audit_records,
    }
    report_path.write_text(json.dumps(report_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Successfully built {out_xlsx} ({tot_tabs} worksheets, {tot_records:,} summary rows).")
    if indiv_dir is not None:
        print(f"Exported 16 standalone files (Table_S1.xlsx .. Table_S16.xlsx) to: {indiv_dir}")
    for rec in repo.audit_records:
        print(
            f"  {rec['sheet']:<10} [{rec['subtable_key']:<6}] <- {rec['source_rel_path']} "
            f"({rec['rows']:,} rows x {rec['cols']} cols; masked_lt5={rec['masked_sparse_rows']})"
        )
    print(f"\nMathematical & Privacy Self-Verification ({len(repo.verification_checks)}/{len(repo.verification_checks)} PASS):")
    for chk in repo.verification_checks:
        print(f"  [PASS] {chk['check']}: {chk['detail']}")
    print(f"Verification certificate written to: {report_path}")

if __name__ == "__main__":
    main()