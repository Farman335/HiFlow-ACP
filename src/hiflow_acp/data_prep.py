"""Stage 1 Data Curation, Audit, 40%-Identity Clustering, and Leakage-Free Splitting."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from . import (
    AA_TO_IDX,
    CANCER_TYPE_TO_ID,
    CANCER_TYPES,
    L_MAX,
    normalize_cancer_type,
)
from .biophysics import clean_sequence, compute_global_descriptors, compute_residue_features

TABLE3_NEW_LUNG: list[dict[str, Any]] = [
    {"ID": "DBAASPR_21170", "Name": "Brevinnin 1 AW", "Sequence": "FLPLGLAANFLPQICKIARKC", "Expected_Label": 7},
    {"ID": "DBAASPR_18209", "Name": "Temporin HLa, Temporin FL", "Sequence": "FPFLFGIALSSLPKIL", "Expected_Label": 7},
    {"ID": "DBAASPR_15994", "Name": "Kassinatuerin 3", "Sequence": "FIQHILPLPIHAIQGKIDIF", "Expected_Label": 7},
    {"ID": "DBAASPR_15602", "Name": "Brevinnin 1Ghd, Brevinnin 1HL", "Sequence": "FLGALFKVASKLVPAAICSISKC", "Expected_Label": 7},
    {"ID": "DBAASPR_13836", "Name": "Tat (48-56) + PPF BBI [5-15]", "Sequence": "RKKRQRRRRCWTKSIPPKPC", "Expected_Label": 7},
    {"ID": "DBAASPR_13833", "Name": "PPF BBI [P16]", "Sequence": "ALRGCWTKSIPPKC", "Expected_Label": 7},
    {"ID": "DBAASPR_13832", "Name": "PPF BBI [K8F]", "Sequence": "ALRGCWTKSIFPPC", "Expected_Label": 7},
    {"ID": "DBAASPR_13831", "Name": "PPF BBI", "Sequence": "ALRGCWTKSIPPKC", "Expected_Label": 7},
    {"ID": "DBAASPR_12644", "Name": "Japonicin 2LF", "Sequence": "FIVPSIFLLKAFICALKCC", "Expected_Label": 7},
    {"ID": "DBAASPS_887", "Name": "Buforin 2 (5-13) [17-203]", "Sequence": "RAGLQFVGGRRLLRRRRRRRR", "Expected_Label": 7},
]


def _seq_aa_counts(seqs: list[str]) -> np.ndarray:
    """Build (N, 20) uint16 amino-acid count matrix for lossless identity upper-bounding."""
    mat = np.zeros((len(seqs), 20), dtype=np.int16)
    for i, s in enumerate(seqs):
        for ch in s:
            mat[i, AA_TO_IDX[ch]] += 1
    return mat


def _build_aligner() -> tuple[PairwiseAligner, PairwiseAligner, PairwiseAligner]:
    """Create C-backed LCS, global, and local aligners for fast CD-HIT/MMseqs clustering."""
    lcs_aln = PairwiseAligner()
    lcs_aln.mode = "global"
    lcs_aln.match_score = 1.0
    lcs_aln.mismatch_score = 0.0
    lcs_aln.open_gap_score = 0.0
    lcs_aln.extend_gap_score = 0.0

    g_aln = PairwiseAligner()
    g_aln.mode = "global"
    g_aln.match_score = 1.0
    g_aln.mismatch_score = -1.0
    g_aln.open_gap_score = -2.0
    g_aln.extend_gap_score = -0.5

    l_aln = PairwiseAligner()
    l_aln.mode = "local"
    l_aln.match_score = 1.0
    l_aln.mismatch_score = -1.0
    l_aln.open_gap_score = -2.0
    l_aln.extend_gap_score = -0.5
    return lcs_aln, g_aln, l_aln


def _check_global_40(
    lcs_aligner: PairwiseAligner,
    global_aligner: PairwiseAligner,
    rep_seq: str,
    query_seq: str,
    min_seq_id: float = 0.40,
    min_cov: float = 0.80,
) -> bool:
    """Losslessly prefilter with LCS score before exact global Needleman-Wunsch alignment."""
    if rep_seq == query_seq:
        return True
    lr, lq = len(rep_seq), len(query_seq)
    if lq < int(math.ceil(min_cov * lr)):
        return False
    # Lossless mathematical bound: global identities <= LCS(rep_seq, query_seq)
    if lcs_aligner.score(rep_seq, query_seq) < math.ceil(min_seq_id * lr):
        return False
    aln = global_aligner.align(rep_seq, query_seq)[0]
    identities = int(aln.counts().identities)
    aln_len = max(int(aln.length), 1)
    aligned_pairs = int(sum(end - start for start, end in aln.aligned[0]))
    return (
        (identities / aln_len) >= min_seq_id
        and (aligned_pairs / lr) >= min_cov
        and (aligned_pairs / lq) >= min_cov
    )


def _check_subfragment(
    local_aligner: PairwiseAligner,
    rep_seq: str,
    query_seq: str,
    min_cov: float = 0.80,
) -> bool:
    """Check if shorter query is an exact substring or >=70% local sub-fragment of rep_seq."""
    lq = len(query_seq)
    if lq >= 8 and query_seq in rep_seq:
        return True
    if lq >= 10 and local_aligner.score(rep_seq, query_seq) >= 0.30 * lq:
        laln = local_aligner.align(rep_seq, query_seq)[0]
        l_id = int(laln.counts().identities)
        l_span = max(int(laln.length), 1)
        l_cov_q = sum(end - start for start, end in laln.aligned[1]) / lq
        return l_cov_q >= min_cov and (l_id / l_span) >= 0.70
    return False


def cluster_sequences_cdhit(
    seqs: list[str],
    min_seq_id: float = 0.40,
    min_cov: float = 0.80,
) -> np.ndarray:
    """Greedy length-descending sequence clustering at min_seq_id with LCS + 3-mer prefilters."""
    n = len(seqs)
    order = sorted(range(n), key=lambda i: (-len(seqs[i]), seqs[i]))
    counts = _seq_aa_counts(seqs)
    lcs_aligner, global_aligner, local_aligner = _build_aligner()

    cluster_ids = np.full(n, -1, dtype=np.int32)
    rep_seqs: list[str] = []
    rep_mat = np.zeros((n, 20), dtype=np.int16)
    rep_lens = np.zeros(n, dtype=np.int32)
    kmer3_to_reps: dict[str, list[int]] = defaultdict(list)
    n_reps = 0

    for pos, idx in enumerate(order):
        q_seq = seqs[idx]
        q_len = len(q_seq)
        q_cnt = counts[idx]

        assigned = -1
        if n_reps > 0:
            active_reps = rep_mat[:n_reps]
            active_lens = rep_lens[:n_reps]
            # 1. Bidirectional 40% candidates: q_len >= ceil(0.8 * r_len) and 1-mer overlap >= ceil(0.4 * r_len)
            len_ok = q_len >= np.ceil(min_cov * active_lens)
            if np.any(len_ok):
                ok_idx = np.where(len_ok)[0]
                ub = np.minimum(active_reps[ok_idx], q_cnt[None, :]).sum(axis=1)
                pass_mask = ub >= np.ceil(min_seq_id * active_lens[ok_idx])
                pass_ok = ok_idx[pass_mask]
                if len(pass_ok) > 1:
                    pass_ok = pass_ok[np.argsort(-ub[pass_mask])]
                for cid in pass_ok:
                    if _check_global_40(lcs_aligner, global_aligner, rep_seqs[cid], q_seq, min_seq_id=min_seq_id, min_cov=min_cov):
                        assigned = int(cid)
                        break

            # 2. Sub-fragment candidates (3-mer index >= 2 shared 3-mers) for longer parent reps
            if assigned == -1 and q_len >= 8:
                kmer_hits: Counter[int] = Counter()
                for k_i in range(q_len - 2):
                    km = q_seq[k_i : k_i + 3]
                    for cid in kmer3_to_reps.get(km, ()):
                        kmer_hits[cid] += 1
                for cid, hits in kmer_hits.most_common():
                    if hits < 2 and q_len >= 10:
                        break
                    if _check_subfragment(local_aligner, rep_seqs[cid], q_seq, min_cov=min_cov):
                        assigned = int(cid)
                        break

        if assigned == -1:
            assigned = n_reps
            rep_seqs.append(q_seq)
            rep_mat[n_reps] = q_cnt
            rep_lens[n_reps] = q_len
            if q_len >= 3:
                for km in {q_seq[k_i : k_i + 3] for k_i in range(q_len - 2)}:
                    kmer3_to_reps[km].append(assigned)
            n_reps += 1

        cluster_ids[idx] = assigned
        if (pos + 1) % 1000 == 0 or (pos + 1) == n:
            print(f"[data_prep] Clustered {pos + 1}/{n} unique sequences -> {n_reps} clusters", flush=True)

    return cluster_ids


def run_data_prep(project_root: Path | None = None) -> dict[str, Any]:
    """Run Stage 1 cleaning, auditing, 40%-identity clustering, and split export."""
    root = project_root or Path(__file__).resolve().parents[2]
    raw_dir = root / "data" / "HiFlow_ACP_dataset"
    out_dir = root / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    s1_raw = pd.read_csv(raw_dir / "stage1_binary_unique.csv")
    s2_raw = pd.read_csv(raw_dir / "stage2_9class_acp.csv")
    hm_raw = pd.read_csv(raw_dir / "hemolysis_hemopi2.csv")

    s1_raw["seq_clean"] = s1_raw["Sequence"].map(clean_sequence)
    s2_raw["seq_clean"] = s2_raw["Sequence"].map(clean_sequence)
    s2_raw["cancer_type"] = s2_raw["Cancer_Type"].map(normalize_cancer_type)
    s2_raw["label"] = s2_raw["cancer_type"].map(CANCER_TYPE_TO_ID)
    hm_raw["seq_clean"] = hm_raw["Sequence"].map(clean_sequence)

    # Audit multi-label ambiguity and exact Bayes single-label ceiling on 1,680 rows.
    s2_group = s2_raw.groupby("seq_clean")["label"].agg(["count", "nunique"])
    bayes_correct = int(s2_raw.groupby(["seq_clean", "label"]).size().groupby(level=0).max().sum())
    exact_pair_dups = int(len(s2_raw) - len(s2_raw.drop_duplicates(["seq_clean", "label"])))

    # Master unique sequences table across all datasets + Table 3 evaluation peptides.
    table3_df = pd.DataFrame(TABLE3_NEW_LUNG)
    table3_df["seq_clean"] = table3_df["Sequence"].map(clean_sequence)

    all_seqs = sorted(
        set(s1_raw["seq_clean"])
        | set(s2_raw["seq_clean"])
        | set(hm_raw["seq_clean"])
        | set(table3_df["seq_clean"])
    )
    seq_to_idx = {seq: i for i, seq in enumerate(all_seqs)}

    print(f"[data_prep] Unique sequences across all sets: {len(all_seqs)}", flush=True)
    cluster_ids = cluster_sequences_cdhit(all_seqs, min_seq_id=0.40, min_cov=0.80)

    unique_df = pd.DataFrame(
        {
            "seq_idx": np.arange(len(all_seqs), dtype=np.int32),
            "Sequence": all_seqs,
            "length": [len(s) for s in all_seqs],
            "cluster_id": cluster_ids,
        }
    )
    unique_df.to_csv(out_dir / "unique_sequences.csv", index=False)

    # 1. Stage 1 binary unique splits (3,306 unique sequences)
    s1_df = pd.DataFrame(
        {
            "seq_idx": s1_raw["seq_clean"].map(seq_to_idx),
            "ID": s1_raw["ID"],
            "Sequence": s1_raw["seq_clean"],
            "Binary_Label": s1_raw["Binary_Label"].astype(int),
            "Source": s1_raw["Source"],
            "cluster_id": s1_raw["seq_clean"].map(lambda s: int(cluster_ids[seq_to_idx[s]])),
        }
    )
    skf_s1 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    s1_df["split_a_fold"] = -1
    for f, (_, val_idx) in enumerate(skf_s1.split(s1_df, s1_df["Binary_Label"])):
        s1_df.loc[val_idx, "split_a_fold"] = f
    s1_df["split_a_is_test"] = (s1_df["split_a_fold"] == 0).astype(int)

    sgkf_s1 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    s1_df["split_b_fold"] = -1
    for f, (_, val_idx) in enumerate(sgkf_s1.split(s1_df, s1_df["Binary_Label"], s1_df["cluster_id"])):
        s1_df.loc[val_idx, "split_b_fold"] = f
    s1_df["split_b_is_test"] = (s1_df["split_b_fold"] == 0).astype(int)
    s1_df.to_csv(out_dir / "stage1_splits.csv", index=False)

    # 2. Stage 2 multi-label unique ACPs (1,122 sequences)
    ml_rows = []
    for seq, grp in s2_raw.groupby("seq_clean", sort=True):
        sidx = seq_to_idx[seq]
        y_vec = [0] * len(CANCER_TYPES)
        counts = grp["label"].value_counts()
        for lbl in counts.index:
            y_vec[int(lbl)] = 1
        primary_lbl = int(counts.index[0])
        row = {
            "seq_idx": sidx,
            "Sequence": seq,
            "cluster_id": int(cluster_ids[sidx]),
            "primary_label": primary_lbl,
            "num_labels": int(sum(y_vec)),
        }
        for c in range(len(CANCER_TYPES)):
            row[f"y_{c}"] = y_vec[c]
        ml_rows.append(row)
    ml_df = pd.DataFrame(ml_rows)

    skf_ml = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    ml_df["split_a_fold"] = -1
    for f, (_, val_idx) in enumerate(skf_ml.split(ml_df, ml_df["primary_label"])):
        ml_df.loc[val_idx, "split_a_fold"] = f
    ml_df["split_a_is_test"] = (ml_df["split_a_fold"] == 0).astype(int)

    sgkf_ml = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    ml_df["split_b_fold"] = -1
    for f, (_, val_idx) in enumerate(sgkf_ml.split(ml_df, ml_df["primary_label"], ml_df["cluster_id"])):
        ml_df.loc[val_idx, "split_b_fold"] = f
    ml_df["split_b_is_test"] = (ml_df["split_b_fold"] == 0).astype(int)
    ml_df.to_csv(out_dir / "stage2_multilabel_splits.csv", index=False)

    # 3. Stage 2 single-label 1,680 rows (Split A parity with UACD-ACPs + Split B cluster-safe!)
    s2_df = pd.DataFrame(
        {
            "seq_idx": s2_raw["seq_clean"].map(seq_to_idx),
            "ID": s2_raw["ID"],
            "Sequence": s2_raw["seq_clean"],
            "label": s2_raw["label"].astype(int),
            "cancer_type": s2_raw["cancer_type"],
            "cluster_id": s2_raw["seq_clean"].map(lambda s: int(cluster_ids[seq_to_idx[s]])),
        }
    )
    skf_s2 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    s2_df["split_a_fold"] = -1
    for f, (_, val_idx) in enumerate(skf_s2.split(s2_df, s2_df["label"])):
        s2_df.loc[val_idx, "split_a_fold"] = f
    s2_df["split_a_is_test"] = (s2_df["split_a_fold"] == 0).astype(int)

    # Map Split B folds from cluster_id so identical & >=40%-similar seqs stay in exact same fold.
    cluster_to_b_fold = dict(zip(ml_df["cluster_id"], ml_df["split_b_fold"]))
    s2_df["split_b_fold"] = s2_df["cluster_id"].map(cluster_to_b_fold).astype(int)
    s2_df["split_b_is_test"] = (s2_df["split_b_fold"] == 0).astype(int)
    s2_df.to_csv(out_dir / "stage2_single_splits.csv", index=False)

    # 4. Unambiguous single-cancer ACPs (761 unique sequences with n_labels == 1)
    unamb_df = ml_df[ml_df["num_labels"] == 1].copy().reset_index(drop=True)
    unamb_df["label"] = unamb_df["primary_label"].astype(int)
    unamb_df["cancer_type"] = unamb_df["label"].map(lambda i: CANCER_TYPES[i])
    unamb_df.to_csv(out_dir / "stage2_unambiguous_splits.csv", index=False)

    # 5. Hemolysis HemoPI-2 splits (5-fold CV on train_cv + official independent_test)
    hm_df = pd.DataFrame(
        {
            "seq_idx": hm_raw["seq_clean"].map(seq_to_idx),
            "ID": hm_raw["ID"],
            "Sequence": hm_raw["seq_clean"],
            "Hemolytic_Label": hm_raw["Hemolytic_Label"].astype(int),
            "HC50_uM": hm_raw["HC50_uM"],
            "Split": hm_raw["Split"],
            "cluster_id": hm_raw["seq_clean"].map(lambda s: int(cluster_ids[seq_to_idx[s]])),
        }
    )
    hm_df["fold"] = -1
    train_mask = hm_df["Split"] == "train_cv"
    skf_hm = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_indices = hm_df.index[train_mask].to_numpy()
    for f, (_, val_pos) in enumerate(skf_hm.split(train_indices, hm_df.loc[train_indices, "Hemolytic_Label"])):
        hm_df.loc[train_indices[val_pos], "fold"] = f
    hm_df.to_csv(out_dir / "hemolysis_splits.csv", index=False)

    # 6. Table 3 newly discovered anti-lung cancer peptides
    table3_df["seq_idx"] = table3_df["seq_clean"].map(seq_to_idx)
    table3_df["cluster_id"] = table3_df["seq_idx"].map(lambda i: int(cluster_ids[i]))
    table3_df["in_stage2_train_exact"] = table3_df["seq_clean"].isin(set(s2_raw["seq_clean"])).astype(int)
    table3_df.to_csv(out_dir / "table3_new_lung.csv", index=False)

    # 7. Precompute deterministic biophysical features for all unique sequences
    print("[data_prep] Extracting per-residue (N, 54, 16) and global (577-D / 430-D) biophysics...", flush=True)
    bio_res, seq_mask, seq_lengths = compute_residue_features(all_seqs, max_len=L_MAX, window=11)
    bio_577, bio_430 = compute_global_descriptors(all_seqs)

    np.save(out_dir / "bio_residue.npy", bio_res)
    np.save(out_dir / "seq_mask.npy", seq_mask)
    np.save(out_dir / "seq_lengths.npy", seq_lengths)
    np.save(out_dir / "bio_global_577.npy", bio_577)
    np.save(out_dir / "bio_global_430.npy", bio_430)

    # Verify zero cluster overlap across Split B folds.
    for name, df in [("stage1", s1_df), ("stage2_single", s2_df), ("stage2_multilabel", ml_df)]:
        fold_clusters = [set(df[df["split_b_fold"] == f]["cluster_id"]) for f in range(5)]
        for i in range(5):
            for j in range(i + 1, 5):
                overlap = fold_clusters[i] & fold_clusters[j]
                if overlap:
                    raise RuntimeError(f"Split B cluster leakage in {name} between folds {i} & {j}: {len(overlap)}")

    audit: dict[str, Any] = {
        "n_unique_all": len(all_seqs),
        "n_clusters_40pct": int(cluster_ids.max() + 1),
        "stage1_total": len(s1_df),
        "stage1_pos": int((s1_df["Binary_Label"] == 1).sum()),
        "stage1_neg": int((s1_df["Binary_Label"] == 0).sum()),
        "stage2_raw_rows": len(s2_df),
        "stage2_unique_seqs": int(s2_raw["seq_clean"].nunique()),
        "stage2_exact_seq_label_duplicates": exact_pair_dups,
        "stage2_single_label_unique_seqs": int((s2_group["nunique"] == 1).sum()),
        "stage2_multi_label_unique_seqs": int((s2_group["nunique"] >= 2).sum()),
        "stage2_multi_label_rows": int(s2_group[s2_group["nunique"] >= 2]["count"].sum()),
        "stage2_bayes_single_class_ceiling_correct": bayes_correct,
        "stage2_bayes_single_class_ceiling_acc": round(bayes_correct / len(s2_df), 6),
        "stage2_class_counts": {CANCER_TYPES[int(k)]: int(v) for k, v in s2_df["label"].value_counts().sort_index().items()},
        "hemolysis_train_cv": int((hm_df["Split"] == "train_cv").sum()),
        "hemolysis_independent_test": int((hm_df["Split"] == "independent_test").sum()),
        "table3_exact_in_stage2": int(table3_df["in_stage2_train_exact"].sum()),
        "l_max_predictive": L_MAX,
        "split_b_cluster_leakage_verified_zero": True,
    }
    (out_dir / "dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("[data_prep] Audit summary:", json.dumps(audit, indent=2), flush=True)
    return audit


if __name__ == "__main__":
    run_data_prep()
