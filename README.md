# EBV PhIP-Seq host-sex and HLA-groove repository

Reproducible analysis code for the manuscript:

> **Sex and HLA groove variants additively shape domain-specific Epstein-Barr virus antibodies in older Chinese**

This repository contains the complete statistical, bioinformatic, structural, table-generation and visualization pipeline used in the study. It runs from a lossless folding of overlapping peptide windows through whole-protein screening, sub-protein fine-mapping, cross-locus conditional models, peptide-binding-groove attribution, diploid NetMHC modelling and three-dimensional surface analysis, to the final supplementary workbook, publication figures and robustness audits.

All released data products are **population-level summary statistics**. No individual genotypes, phenotypes or sample identifiers are distributed here.

---

## 1. Architecture

```
ebv-phipseq-hla-sex/
├── .gitignore
├── CITATION.cff
├── LICENSE
├── README.md
├── environment.yml
├── requirements.txt
└── scripts/
    ├── 01_preprocessing_and_screening/
    │   ├── fold_subprotein_segments.py
    │   ├── run_whole_protein_sex_screen.py
    │   └── run_whole_protein_hla_mlma.py
    ├── 02_subprotein_finemapping/
    │   ├── run_sex_subprotein_permutations.py
    │   ├── run_hla_subprotein_permutations.py
    │   └── run_sex_hla_interaction_and_sensitivity.py
    ├── 03_mechanistic_groove_netmhc_structure/
    │   ├── run_haplotype_conditional_and_oof.py
    │   ├── run_hla_groove_omnibus_and_svd.py
    │   ├── run_external_1000g_and_cohort_calibration.py
    │   ├── run_diploid_netmhc_models.py
    │   └── run_bzlf1_structural_sasa.py
    └── 04_tables_figures_and_audits/
        ├── run_sensitivity_audits.py
        ├── build_supplementary_tables.py
        └── plot_figures.py
```

### Analytical stages

| Stage | Scientific content | Main outputs |
|---|---|---|
| 1 | Lossless folding of 4,628 raw 10-aa windows into 2,341 non-redundant segments; cohort design; whole-protein host-sex OLS/HC3 screen; hurdle models; non-target EBV background offsets; leave-chromosome-6 GRM; REML null variance components; classical four-digit and two-digit HLA MLMA | Supplementary Tables S1–S2; Figure 1 |
| 2 | Sub-protein regression across advancing sex phenotypes with batch-stratified synchronous permutations and wild bootstrap; Cochran heterogeneity and Gini concentration; family-cluster synchronous HLA permutation scans; intra-protein domain contrasts; sex × HLA interaction and power/MDE sensitivity grids | Supplementary Tables S3–S7; Figures 2–3 |
| 3 | Cross-locus conditional GLS/LMMs with LD and VIF; family-blocked out-of-fold signal attribution; uncentered profile cosine opposition; mature-position and peptide-binding-groove omnibus/stepwise scans; orthogonal SVD nested-subspace allele-versus-groove attribution; posterior-probability stratified SVD; external 1000 Genomes calibration; diploid NetMHC models across three spatial scales; three-scale and length-invariant diploid NetMHC models; Boltz-1 and experimental crystal SASA (PDB: 2C9N, 1BX2) | Supplementary Tables S8–S16; Figures 4–6 and S1–S5 |
| 4 | Consolidated robustness audits (interaction, IPW, RINT, family-cluster HC3, E-value sensitivity, posterior-probability thresholds, EBNA2 six-strain conservation, clinical-laboratory adjustment, and 6,720-test phenome FDR breakdown); 17-worksheet supplementary workbook; 11 publication figures and captioned lossless vector supplementary PDF | Additional file 2 workbook; captioned Additional file 1 PDF; audit reports |

---

## 2. Dependencies

### Python

```bash
conda env create -f environment.yml
conda activate ebv-phipseq-hla-sex
```

or

```bash
python -m pip install -r requirements.txt
```

Python 3.8 or newer is supported (primary manuscript analyses were executed in Python 3.8 with Statsmodels 0.14.1 and verified through Python 3.10–3.13). Core libraries: `numpy`, `scipy`, `pandas`, `statsmodels`, `openpyxl`, `matplotlib` (Agg backend), `Pillow`, `pypdf` for the captioned lossless vector supplementary figure PDF, and optional `biopython` for direct CIF/PDB structural recomputation.

### External command-line tools

Upstream bioinformatic steps wrap established third-party academic tools. They are **not** bundled with this repository and must be configured separately only when regenerating raw upstream imputations or sequence predictions from scratch (Stage-4 workbook compilation, figure rendering, and summary-table audits run directly from pre-computed aggregate tables without requiring external binaries):

- `CookHLA` (with the deep-sequenced Han-MHC reference panel for four-digit and two-digit HLA imputation)
- `KING` (2.3; autosomal kinship inference and independent family clustering)
- `PLINK2`
- `GCTA` (1.94; leave-chromosome-6 GRM construction, REML variance components, and MLMA scans)
- `NetMHCIIpan-4.2` and `NetMHCpan-4.2` (academic license from DTU Health Tech)
- `Boltz-1` (exploratory full-length monomer and homodimer structure prediction alongside experimental crystal structures `PDB: 2C9N` and `PDB: 1BX2`)
- optional: `pdftoppm` and `PyMOL` (crystal-pocket inset rendering)

Binary locations are parameterised through CLI flags (`--plink2-bin`, `--gcta-bin`, `--netmhciipan-bin`, `--netmhcpan-bin`, `--pdftoppm-bin` where relevant).

---

## 3. Input data schema and two-tier HGRAC data classification

Data assets fall into two governance tiers:

- **Tier A — Publicly released de-identified summary statistics**: All 17 worksheets (33,904 summary rows) in **Additional file 2 (Supplementary Tables S1–S16)** published with the manuscript and archived on Zenodo (covering the 2,341-segment B95-8 coordinate dictionary, whole-protein and sub-protein regression summaries, cross-locus conditional models, 313/223-position groove scans, SVD subspace attributions, diploid NetMHC summaries, and BZLF1 `PDB: 2C9N` / `Boltz-1` accessibility metrics, with all `0 < n < 5` and complement `< 5` counts masked).
- **Tier B — Controlled individual-level analysis matrices (governed by HGRAC)**: Participant-level genotype dosages, autosomal GRMs, reactivity matrices, and clinical checkup records listed below are used by Stages 1–3 on the approved institutional server and are not publicly distributed (see Section 7 for qualified academic access procedures).

Every script locates inputs by canonical relative path first and then by sanitized basename search under `--project-root`:

| File | Content |
|---|---|
| `dedup_4628_to_2341_map.csv` | Raw-window-to-segment folding map |
| `vector_index_2341.csv` | Segment index (`vector_row`, segment id, protein, `aa_start`, `aa_end`) |
| `vector_footprints_full_2341.csv` | Per-segment residue footprints and merge metadata |
| `sex_1136_design.csv` | Full-cohort design (`sex`, `age`, `bmi`, plate/box) |
| `sex_1136_vectors.npy` | Full-cohort reactivity matrix, one row per participant, one column per segment |
| `sex_1136_bg_other_84.csv` | Per-protein background reactivity for non-target EBV proteins |
| `covar_hla_689.csv` | Immunogenetic-subset covariates, including `PC1`–`PC10` |
| `dose4_122_689.csv` | Four-digit HLA allele dosage matrix |
| `family_ids_689.csv` | Family-cluster labels |
| `grm689_nochr6.grm.bin`, `grm689_nochr6.grm.id` | Leave-chromosome-6 GRM in GCTA binary format |
| `gcta_null_vc.csv` | Trait-level REML null variance components (`VG`, `VE`) |
| `pheno_gcta.txt`, `trait_cols.txt` | Phenotype matrix and trait-name list |
| `*AA_positions_manifest.csv` | Mature HLA polymorphic-position manifest |
| `*AA_dosage*` | Per-participant HLA amino-acid dosage matrix |
| `*.alleles` | Per-participant HLA diplotype posterior probabilities |
| `2C9N.pdb` | Experimental bZIP crystal structure |
| Stage-2 and Stage-3 result CSVs | Sub-protein scans, closures, NetMHC summaries and structural audits |
| External calibration tables | 1000 Genomes allele and pocket references, cross-cohort replication |

Individual-level source files are **not** part of this repository and are never written by these scripts. All scripts read only aggregated outputs and enforce a privacy check that rejects tables containing individual identifier columns.

---

## 4. Step-by-step CLI usage

Each script supports `--help`. Run them in order; outputs accumulate in a working directory chosen by the user.

### Stage 1 — preprocessing and screening

```bash
python scripts/01_preprocessing_and_screening/fold_subprotein_segments.py \
  --project-root /path/to/project --out-dir derived_inputs

python scripts/01_preprocessing_and_screening/run_whole_protein_sex_screen.py \
  --project-root /path/to/project --out-dir results/stage1

python scripts/01_preprocessing_and_screening/run_whole_protein_hla_mlma.py \
  --project-root /path/to/project --out-dir results/stage1 \
  --plink2-bin plink2 --gcta-bin gcta64
```

### Stage 2 — sub-protein fine-mapping

```bash
python scripts/02_subprotein_finemapping/run_sex_subprotein_permutations.py \
  --project-root /path/to/project --out-dir results/stage2 \
  --n-perm 20000 --n-bootstrap 10000

python scripts/02_subprotein_finemapping/run_hla_subprotein_permutations.py \
  --project-root /path/to/project --out-dir results/stage2 --n-perm 50000

python scripts/02_subprotein_finemapping/run_sex_hla_interaction_and_sensitivity.py \
  --project-root /path/to/project --out-dir results/stage2
```

### Stage 3 — mechanistic, groove, NetMHC and structural analyses

```bash
python scripts/03_mechanistic_groove_netmhc_structure/run_haplotype_conditional_and_oof.py \
  --project-root /path/to/project --out-dir results/stage3

python scripts/03_mechanistic_groove_netmhc_structure/run_hla_groove_omnibus_and_svd.py \
  --project-root /path/to/project --out-dir results/stage3

python scripts/03_mechanistic_groove_netmhc_structure/run_external_1000g_and_cohort_calibration.py \
  --project-root /path/to/project --out-dir results/stage3

python scripts/03_mechanistic_groove_netmhc_structure/run_diploid_netmhc_models.py \
  --project-root /path/to/project --out-dir results/stage3 \
  --netmhciipan-bin netMHCIIpan --netmhcpan-bin netMHCpan --n-shift 10000

python scripts/03_mechanistic_groove_netmhc_structure/run_bzlf1_structural_sasa.py \
  --project-root /path/to/project --out-dir results/stage3
```

### Stage 4 — workbook, figures and sensitivity audits

```bash
python scripts/04_tables_figures_and_audits/run_sensitivity_audits.py \
  --project-root /path/to/project --out-dir results/audits

python scripts/04_tables_figures_and_audits/build_supplementary_tables.py \
  --project-root /path/to/project \
  --out output/Additional_file_2_Supplementary_Tables_S1_to_S16.xlsx

python scripts/04_tables_figures_and_audits/plot_figures.py \
  --project-root /path/to/project --out-dir output/figures
```

The workbook generator performs 14 built-in mathematical and privacy checks before writing the file. The plotting suite renders `Figure_1`–`Figure_6` and `Figure_S1`–`Figure_S5` in both PDF and PNG and compiles the 5-page captioned lossless vector `Additional_file_1_Supplementary_Figures_S1_to_S5.pdf`.

---

## 5. Outputs

- `output/Additional_file_2_Supplementary_Tables_S1_to_S16.xlsx` — 17 worksheets (`Overview` plus `Table_S1`–`Table_S16`), 33,904 summary records.
- `output/figures/` — 11 publication figures, each as PDF and PNG.
- `results/audits/` — consolidated aggregate audit tables, JSON and Markdown reports.
- The workbook generator additionally emits a verification certificate next to the workbook.

All tables contain aggregate statistics only. Sparse genotype subgroups with `0 < n < 5` are masked as `<5 (masked)`; complement-based carrier counts at reference residues are masked as `>684 (complement <5 masked)`; unsupported rare HLA alleles are reported as `Rare unsupported HLA-B allele (n < 5, masked)` or `HLA-DRB1 rare allele (n < 5, masked)`.

---

## 6. Reproducibility notes

- Synchronous permutation analyses use batch-stratified designs so that the sex distribution is preserved within each experimental batch.
- Family-cluster permutations operate on KING-derived clusters, not on independent participants.
- The four-digit MLMA scan uses a strict two-sided Bonferroni threshold of `0.05 / 12,566`.
- Sealed input CSVs are verified against a SHA-256 ledger before the workbook is built; the ledger may be skipped with `--skip-sha256` for exploratory use.
- Random seeds and analysis parameters are exposed through CLI flags; the default values reproduce the published results.

---

## 7. Data privacy and HGRAC statement

This repository is released under the **Human Genetic Resources Administration of China (HGRAC)** framework and the institutional review board approvals governing the original cohort.

- **No individual-level data are included.** The repository contains source code and aggregate tables only. Raw genotypes, phenotypes, sequencing matrices, sample identifiers and any clinical identifier vault are excluded.
- **No participant identifiers are distributed.** Sample codes and family identifiers are never written by the released scripts.
- **Small subgroups are masked.** Any genotype subgroup with `0 < n < 5` is suppressed in the released workbook, and counts exposed by complement arithmetic are masked as described above.
- Access to the underlying individual-level data requires separate HGRAC approval and a data-use agreement with the originating institution. The code in this repository is provided to document and reproduce the published aggregate results; it does not grant access to the individual data.

---

## 8. Citation and license

Citation metadata are provided in `CITATION.cff`. The code is released under the MIT License; see `LICENSE`.
