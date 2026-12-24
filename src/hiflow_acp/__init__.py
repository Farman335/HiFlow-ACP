"""HiFlow-ACP: Hierarchical Residue-Level Multi-PLM BiMamba and Guided Discrete Flow Matching."""

from __future__ import annotations

CANONICAL_AAS: tuple[str, ...] = tuple("ACDEFGHIKLMNPQRSTVWY")
AA_TO_IDX: dict[str, int] = {aa: i for i, aa in enumerate(CANONICAL_AAS)}
MASK_TOKEN_IDX: int = 20
PAD_TOKEN_IDX: int = 21
DFM_VOCAB_SIZE: int = 22

# Canonical 9-class cancer mapping aligned with UACD-ACPs (Li et al., 2026) Table 1.
CANCER_TYPES: tuple[str, ...] = (
    "Gastric Adenocarcinoma",
    "Breast Adenocarcinoma",
    "Cervical Carcinoma",
    "Colon Adenocarcinoma",
    "Hepatocellular Carcinoma",
    "Histiocytic Lymphoma",
    "Leukemia",
    "Lung Adenocarcinoma",
    "Prostate Adenocarcinoma",
)

CANCER_TYPE_TO_ID: dict[str, int] = {name: i for i, name in enumerate(CANCER_TYPES)}
ID_TO_CANCER_TYPE: dict[int, str] = {i: name for i, name in enumerate(CANCER_TYPES)}

CANCER_TYPE_ALIASES: dict[str, str] = {
    "gastric adenocarcinoma": "Gastric Adenocarcinoma",
    "breast adenocarcinoma": "Breast Adenocarcinoma",
    "cervical carcinoma": "Cervical Carcinoma",
    "colon adenocarcinoma": "Colon Adenocarcinoma",
    "hepatocellular carcinoma": "Hepatocellular Carcinoma",
    "histiocytic lymphoma": "Histiocytic Lymphoma",
    "leukemia": "Leukemia",
    "lung adenocarcinoma": "Lung Adenocarcinoma",
    "prostate adenocarcinoma": "Prostate Adenocarcinoma",
}

L_MAX: int = 54
GEN_L_MIN: int = 8
GEN_L_MAX: int = 50


def normalize_cancer_type(raw_name: str) -> str:
    """Map raw cancer type strings to canonical Title-Case names."""
    key = str(raw_name).strip().lower()
    if key not in CANCER_TYPE_ALIASES:
        raise ValueError(f"Unknown cancer type: {raw_name!r}")
    return CANCER_TYPE_ALIASES[key]
