"""Deterministic per-residue and global biophysical feature extraction using Biopython."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from Bio.Data import IUPACData
from Bio.SeqUtils import IsoelectricPoint, ProtParamData
from Bio.SeqUtils.ProtParam import ProteinAnalysis

from . import AA_TO_IDX, CANONICAL_AAS, L_MAX

# Standard 7-group Dubchak CTD physicochemical property partitions.
CTD_GROUPS: dict[str, tuple[str, str, str]] = {
    "hydrophobicity": ("RKEDQN", "GASTPHY", "CLVIMFW"),
    "norm_vdw_volume": ("GASTPDC", "NVEQIL", "MHKFRYW"),
    "polarity": ("LIFWCMVY", "PATGS", "HQRKNED"),
    "polarizability": ("GASDT", "CPNVEQIL", "KMHFRYW"),
    "charge": ("KR", "ANCQGHILMFPSTWYV", "DE"),
    "secondary_struct": ("EALMQKRH", "VIYCWFT", "GNPSD"),
    "solvent_access": ("ALFCGIVW", "PKQEND", "MRSTHY"),
}

_CTD_AA_TO_GROUP: list[dict[str, int]] = []
for _prop_groups in CTD_GROUPS.values():
    _mapping: dict[str, int] = {}
    for _g_idx, _aas in enumerate(_prop_groups):
        for _aa in _aas:
            _mapping[_aa] = _g_idx
    _CTD_AA_TO_GROUP.append(_mapping)

_DIPEPTIDES: list[str] = [a + b for a in CANONICAL_AAS for b in CANONICAL_AAS]
_DIPEPTIDE_TO_IDX: dict[str, int] = {dp: i for i, dp in enumerate(_DIPEPTIDES)}

# Side-chain Henderson-Hasselbalch charge at pH 7.4 from Biopython IsoelectricPoint pKas.
_PH = 7.4
_POS_PKS = IsoelectricPoint.positive_pKs
_NEG_PKS = IsoelectricPoint.negative_pKs
_SIDECHAIN_CHARGE_74: dict[str, float] = {aa: 0.0 for aa in CANONICAL_AAS}
for _aa, _pk in _POS_PKS.items():
    if _aa in _SIDECHAIN_CHARGE_74:
        _SIDECHAIN_CHARGE_74[_aa] = 1.0 / (1.0 + 10.0 ** (_PH - _pk))
for _aa, _pk in _NEG_PKS.items():
    if _aa in _SIDECHAIN_CHARGE_74:
        _SIDECHAIN_CHARGE_74[_aa] = -1.0 / (1.0 + 10.0 ** (_pk - _PH))

_NTERM_CHARGE_74 = 1.0 / (1.0 + 10.0 ** (_PH - _POS_PKS["Nterm"]))
_CTERM_CHARGE_74 = -1.0 / (1.0 + 10.0 ** (_NEG_PKS["Cterm"] - _PH))

# Precomputed per-AA lookup vectors for fast vectorized per-residue feature extraction.
_KD_VEC = np.array([ProtParamData.kd[a] for a in CANONICAL_AAS], dtype=np.float32)
_ES_VEC = np.array([ProtParamData.es[a] for a in CANONICAL_AAS], dtype=np.float32)
_CHG_VEC = np.array([_SIDECHAIN_CHARGE_74[a] for a in CANONICAL_AAS], dtype=np.float32)
_MASS_VEC = np.array([IUPACData.protein_weights[a] - 18.0153 for a in CANONICAL_AAS], dtype=np.float32)
_ZI_VEC = np.array([ProtParamData.zi[a] for a in CANONICAL_AAS], dtype=np.float32)
_FLEX_VEC = np.array([ProtParamData.Flex[a] for a in CANONICAL_AAS], dtype=np.float32)
_EM_VEC = np.array([ProtParamData.em[a] for a in CANONICAL_AAS], dtype=np.float32)
_PA_VEC = np.array([ProtParamData.pa[a] for a in CANONICAL_AAS], dtype=np.float32)
_GD_VEC = np.array([ProtParamData.gd[a] for a in CANONICAL_AAS], dtype=np.float32)


def clean_sequence(seq: str) -> str:
    """Normalize a peptide sequence to uppercase canonical amino acids."""
    cleaned = "".join(ch for ch in str(seq).strip().upper() if ch in AA_TO_IDX)
    if not cleaned:
        raise ValueError(f"Sequence contains no canonical amino acids: {seq!r}")
    return cleaned


def hydrophobic_moment(hydro_vals: np.ndarray, angle_deg: float = 100.0) -> float:
    """Compute Eisenberg mean helical hydrophobic moment over a 1D hydrophobicity array."""
    if len(hydro_vals) == 0:
        return 0.0
    theta = np.deg2rad(angle_deg) * np.arange(len(hydro_vals), dtype=np.float64)
    sx = float(np.sum(hydro_vals * np.cos(theta)))
    sy = float(np.sum(hydro_vals * np.sin(theta)))
    return float(math.sqrt(sx * sx + sy * sy) / len(hydro_vals))


def compute_residue_features(
    seqs: Sequence[str],
    max_len: int = L_MAX,
    window: int = 11,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (N, max_len, 16) residue biophysical tensors, binary masks, and lengths."""
    n = len(seqs)
    feats = np.zeros((n, max_len, 16), dtype=np.float32)
    masks = np.zeros((n, max_len), dtype=np.float32)
    lengths = np.zeros(n, dtype=np.int32)
    half_w = window // 2

    for idx, raw_seq in enumerate(seqs):
        seq = clean_sequence(raw_seq)[:max_len]
        L = len(seq)
        lengths[idx] = L
        masks[idx, :L] = 1.0

        aa_ids = np.array([AA_TO_IDX[ch] for ch in seq], dtype=np.int32)
        kd = _KD_VEC[aa_ids]
        es = _ES_VEC[aa_ids]
        chg = _CHG_VEC[aa_ids].copy()
        chg[0] += _NTERM_CHARGE_74
        chg[L - 1] += _CTERM_CHARGE_74

        feats[idx, :L, 0] = kd
        feats[idx, :L, 1] = es
        feats[idx, :L, 2] = chg
        feats[idx, :L, 3] = _MASS_VEC[aa_ids]
        feats[idx, :L, 4] = _ZI_VEC[aa_ids]
        feats[idx, :L, 5] = _FLEX_VEC[aa_ids]
        feats[idx, :L, 6] = _EM_VEC[aa_ids]
        feats[idx, :L, 7] = _PA_VEC[aa_ids]
        feats[idx, :L, 8] = _GD_VEC[aa_ids]

        for pos in range(L):
            lo = max(0, pos - half_w)
            hi = min(L, pos + half_w + 1)
            feats[idx, pos, 9] = hydrophobic_moment(es[lo:hi], angle_deg=100.0)
            feats[idx, pos, 10] = float(np.mean(es[lo:hi]))
            feats[idx, pos, 11] = float(np.mean(kd[lo:hi]))
            feats[idx, pos, 12] = float(np.mean(chg[lo:hi]))
            feats[idx, pos, 13] = hydrophobic_moment(es[lo:hi], angle_deg=160.0)
            feats[idx, pos, 14] = (pos + 0.5) / L
            feats[idx, pos, 15] = min(pos, L - 1 - pos) / max(L / 2.0, 1.0)

    return feats, masks, lengths


def _compute_ctd_single(seq: str) -> np.ndarray:
    """Compute 147-D CTD (21-D Comp + 21-D Trans + 105-D Dist) vector for one sequence."""
    L = len(seq)
    comp_parts = []
    trans_parts = []
    dist_parts = []

    for mapping in _CTD_AA_TO_GROUP:
        groups = [mapping[ch] for ch in seq]
        counts = [groups.count(g) for g in range(3)]
        comp_parts.extend([c / L for c in counts])

        trans = [0.0, 0.0, 0.0]  # (0<->1), (0<->2), (1<->2)
        if L > 1:
            denom = L - 1
            for a, b in zip(groups[:-1], groups[1:]):
                pair = (min(a, b), max(a, b))
                if pair == (0, 1):
                    trans[0] += 1.0 / denom
                elif pair == (0, 2):
                    trans[1] += 1.0 / denom
                elif pair == (1, 2):
                    trans[2] += 1.0 / denom
        trans_parts.extend(trans)

        for g in range(3):
            positions = [i + 1 for i, gv in enumerate(groups) if gv == g]
            m = len(positions)
            if m == 0:
                dist_parts.extend([0.0, 0.0, 0.0, 0.0, 0.0])
            else:
                q_indices = [
                    0,
                    max(0, int(math.ceil(0.25 * m)) - 1),
                    max(0, int(math.ceil(0.50 * m)) - 1),
                    max(0, int(math.ceil(0.75 * m)) - 1),
                    m - 1,
                ]
                dist_parts.extend([positions[qi] / L for qi in q_indices])

    return np.array(comp_parts + trans_parts + dist_parts, dtype=np.float32)


def compute_global_descriptors(seqs: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Compute 577-D full global descriptors and 430-D UACD-ACPs descriptors."""
    n = len(seqs)
    x_577 = np.zeros((n, 577), dtype=np.float32)
    x_430 = np.zeros((n, 430), dtype=np.float32)

    for idx, raw_seq in enumerate(seqs):
        seq = clean_sequence(raw_seq)
        L = len(seq)

        aac = np.zeros(20, dtype=np.float32)
        for ch in seq:
            aac[AA_TO_IDX[ch]] += 1.0 / L

        dpc = np.zeros(400, dtype=np.float32)
        if L > 1:
            inv_dp = 1.0 / (L - 1)
            for i in range(L - 1):
                dp = seq[i : i + 2]
                dpc[_DIPEPTIDE_TO_IDX[dp]] += inv_dp

        pa = ProteinAnalysis(seq)
        aliphatic_idx = 100.0 * (aac[AA_TO_IDX["A"]] + 2.9 * aac[AA_TO_IDX["V"]] + 3.9 * (aac[AA_TO_IDX["I"]] + aac[AA_TO_IDX["L"]]))
        es_arr = np.array([ProtParamData.es[ch] for ch in seq], dtype=np.float32)
        if L <= 11:
            global_mu_h = hydrophobic_moment(es_arr, angle_deg=100.0)
        else:
            global_mu_h = max(hydrophobic_moment(es_arr[i : i + 11], angle_deg=100.0) for i in range(L - 10))

        phys10 = np.array(
            [
                float(L),
                float(pa.molecular_weight()),
                float(pa.charge_at_pH(7.4)),
                float(pa.isoelectric_point()),
                float(pa.gravy()),
                float(pa.aromaticity()),
                float(aliphatic_idx),
                float(pa.instability_index()),
                float(pa.secondary_structure_fraction()[0]),
                float(global_mu_h),
            ],
            dtype=np.float32,
        )

        ctd = _compute_ctd_single(seq)
        vec430 = np.concatenate([aac, dpc, phys10], axis=0)
        vec577 = np.concatenate([vec430, ctd], axis=0)
        x_430[idx] = vec430
        x_577[idx] = vec577

    return x_577, x_430


def summarize_peptide_biophysics(seq: str) -> dict[str, float]:
    """Compute human-readable physicochemical summary metrics for a single peptide."""
    seq = clean_sequence(seq)
    L = len(seq)
    pa = ProteinAnalysis(seq)
    es_arr = np.array([ProtParamData.es[ch] for ch in seq], dtype=np.float32)
    if L <= 11:
        mu_h = hydrophobic_moment(es_arr, angle_deg=100.0)
    else:
        mu_h = max(hydrophobic_moment(es_arr[i : i + 11], angle_deg=100.0) for i in range(L - 10))
    helix, turn, sheet = pa.secondary_structure_fraction()
    return {
        "length": float(L),
        "molecular_weight": round(float(pa.molecular_weight()), 2),
        "charge_ph74": round(float(pa.charge_at_pH(7.4)), 3),
        "isoelectric_point": round(float(pa.isoelectric_point()), 3),
        "gravy": round(float(pa.gravy()), 4),
        "aromaticity": round(float(pa.aromaticity()), 4),
        "instability_index": round(float(pa.instability_index()), 3),
        "mu_h_alpha": round(float(mu_h), 4),
        "cf_helix_frac": round(float(helix), 4),
        "cf_turn_frac": round(float(turn), 4),
        "cf_sheet_frac": round(float(sheet), 4),
    }
