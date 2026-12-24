# HiFlow-ACP

**Hierarchical State-Space Fusion and Preference-Aligned Discrete Flow Matching for Anticancer Peptide Discovery**

![HiFlow-ACP Architecture](docs/HiFlow_Fig1_Architecture_300dpi.png)

## Overview

HiFlow-ACP is a unified computational framework for anticancer peptide (ACP) screening and *de novo* sequence design, evaluated across **4,769 deduplicated peptides** clustered at **40% sequence identity** (1,977 clusters) under both stratified random (**Split A**) and cluster-grouped out-of-distribution (**Split B**) five-fold cross-validation.

- **Predictive Pipeline:** Fuses frozen per-residue embeddings from five protein language models (ProtBERT, ESM-2 650M, ProtT5-XL-UniRef50, ESM-C, and ProtGPT2) with 16-D per-residue and 577-D global biophysical descriptors via residue-level Mixture-of-Experts, bio-gated cross-modal attention, a bidirectional Mamba state-space backbone, and level-2 logit stacking.
- **Generative Pipeline:** Replaces continuous Gaussian diffusion with a cancer-conditioned **Discrete Flow Matching (DFM)** generator aligned via **Multi-Objective Direct Preference Optimization (MO-DPO)** against distilled activity, nine-class cancer specificity, and non-hemolysis oracles.
- **Post-Generation Biophysical Audit:** Filters all 4,500 generated sequences for length (8–30 aa), homopolymer runs (≤ 3), single-residue fraction (≤ 0.40), Shannon entropy (≥ 2.2 bits), Eisenberg α-helical hydrophobic moment (μH ≥ 0.35), non-signal-peptide N-termini, and oracle safety thresholds (`190 / 4,500` passing).

## Key Results Summary

| Task | Split | Baseline (UACD-ACPs) | HiFlow-ACP |
| --- | --- | --- | --- |
| Stage 1 Binary ACP (Original, *n* = 3,306) | Split A (Random) | 83.24% | **90.99%** (AUROC 0.9604) |
| Stage 1 Binary ACP (Original, *n* = 3,306) | Split B (40%-ID OOD) | 81.00% | **88.99%** (AUROC 0.9325) |
| Stage 1 Clean-40% (*n* = 2,880) | Split A / Split B | — | **94.65% / 92.33%** |
| Stage 2 9-Class Specificity (*n* = 761 unambiguous) | Split A / Split B | 59.53% / 42.97% | **69.64% / 57.95%** |
| Stage 3 Hemolysis (HemoPI-2 Test, *n* = 386) | Independent Test | — | **82.12%** (AUROC 0.8968) |
| *De Novo* Generation (*n* = 4,500) | Safe Yield / Hemolysis | 2.71% / 32.31% | **89.56% / 7.96%** |

*All generative candidates are prioritized **in silico** candidates; external third-party web-server validation (`HiFlow_Filtered_Top9_Candidates.fasta`) and wet-laboratory IC₅₀/HC₅₀ assays are required before therapeutic claims.*

## Repository Structure

```text
HiFlow-ACP/
├── docs/                          # Architecture diagram & ACS TOC graphic (300 DPI)
├── data/
│   ├── HiFlow_ACP_dataset/        # Raw benchmark FASTA & CSV files
│   └── processed/                 # Leak-free Split A/B CSVs & dataset audit JSON
├── src/hiflow_acp/                # Core model, biophysics, DFM, metrics & figure scripts
├── kaggle_kernels/                # Reproducible Kaggle GPU training notebooks & scripts
├── results/
│   ├── predictive/                # Stage 1–3 CV & test metrics (JSON/CSV)
│   ├── boost/ & v4/               # Gradient-boosted & level-2 stacking results
│   └── generative/                # 4,500 generated peptides, PDBs & filtered FASTA
├── scripts/
│   └── filter_top_candidates.py   # Sequential biophysical filter audit (Table 7)
├── requirements.txt
└── README.md
```

## Quick Start

```bash
git clone https://github.com/Farman335/HiFlow-ACP.git
cd HiFlow-ACP
pip install -r requirements.txt
```

To reproduce the Table 7 sequential biophysical filter audit on the saved 4,500 generated peptides:

```bash
python scripts/filter_top_candidates.py
```

*(Note: Large precomputed `.npy` feature tensors > 8 MB are excluded from Git tracking and can be regenerated with `kaggle_kernels/nb_stage2_plm.py` or `src/hiflow_acp/biophysics.py`.)*

## Citation

If you use this code or dataset splits, please cite the accompanying manuscript:

> *HiFlow-ACP: Hierarchical State-Space Fusion and Preference-Aligned Discrete Flow Matching for Anticancer Peptide Discovery.* (Manuscript submitted to *ACS Synthetic Biology*, Special Issue: *AI-Powered Biomedical Intelligence*.)
