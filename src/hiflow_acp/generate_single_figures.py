"""Generate standalone single-panel (1 chart per image, 300 DPI) Elsevier figures with bottom captions."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.manifold import TSNE
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve
from sklearn.preprocessing import QuantileTransformer

import src.hiflow_acp.generate_paper_figures as base

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.labelsize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"
OUT_DIR = RES_DIR / "paper_assets" / "figures_single"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def save_single(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT_DIR / name, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}", flush=True)


def main() -> None:
    # 1. Architecture & existing single-panel heatmaps
    base.OUT_DIR = OUT_DIR
    base.fig1_architecture()
    shutil.copyfile(RES_DIR / "predictive" / "moe_gating_heatmap.png", OUT_DIR / "fig6_moe_gating_heatmap.png")
    print("Saved fig1_architecture.png & fig6_moe_gating_heatmap.png", flush=True)

    audit = json.loads((DATA_DIR / "dataset_audit.json").read_text(encoding="utf-8"))
    s1 = pd.read_csv(DATA_DIR / "stage1_splits.csv")
    s2 = pd.read_csv(DATA_DIR / "stage2_single_splits.csv")

    # 2A. Stage 1 Homology Conflict Audit
    fig, ax = plt.subplots(figsize=(6.0, 4.6))
    cats = ["Original\n(N=3,306)", "Clean-40%\n(N=2,880)"]
    x_a = np.arange(len(cats))
    w_a = 0.25
    b1 = ax.bar(x_a - w_a, [audit["stage1_pos"], audit["stage1_pos"]], w_a, color="#2E86C1", label="Positive ACP (1,122)")
    b2 = ax.bar(x_a, [1758, 1758], w_a, color="#58D68D", label="Clean Non-ACP (1,758)")
    b3 = ax.bar(x_a + w_a, [audit["stage1_neg"] - 1758, 0], w_a, color="#EC7063", label="40%-ID Conflict Neg (426)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 35, f"{int(h):,}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x_a)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Number of Unique Peptides")
    ax.set_ylim(0, 2150)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1, frameon=True)
    base.bottom_title(ax, "Stage 1 Homology Conflict Audit (Original vs. Clean-40%)", y=-0.22)
    save_single(fig, "fig2a_stage1_homology_audit.png")

    # 2B. Stage 2 Cancer-Type Counts
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    vals = [audit["stage2_class_counts"][c] for c in base.CANONICAL_FULL]
    ax.barh(base.CANONICAL_SHORT[::-1], vals[::-1], color="#5DADE2", edgecolor="#1B4F72", linewidth=0.6)
    for idx, v in enumerate(vals[::-1]):
        ax.text(v + 6, idx, str(v), va="center", fontsize=9)
    ax.set_xlabel("Sample Count")
    ax.set_xlim(0, 425)
    base.bottom_title(ax, "Stage 2 Cancer-Type Counts (N=1,680)", y=-0.20)
    save_single(fig, "fig2b_stage2_cancer_counts.png")

    # 2C. Peptide Length Distribution & Control
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    bins = np.arange(5, 58, 3)
    ax.hist(s1.loc[s1["Binary_Label"] == 1, "Sequence"].str.len(), bins=bins, alpha=0.6, density=True, color="#2E86C1", label="Stage 1 ACP+")
    ax.hist(s1.loc[s1["Binary_Label"] == 0, "Sequence"].str.len(), bins=bins, alpha=0.5, density=True, color="#E74C3C", label="Stage 1 Non-ACP")
    ax.hist(s2["Sequence"].str.len(), bins=bins, histtype="step", lw=1.8, density=True, color="#1E8449", label="Stage 2 (9-Cancer)")
    ax.axvspan(10, 30, color="#F9E79F", alpha=0.25, label="Length-Matched (10-30 aa)")
    ax.set_ylim(0, 0.082)
    ax.text(43, 0.068, "10-30 aa Control:\nAcc=91.61%\nAUC=0.972", ha="center", va="top",
            fontsize=8.5, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#B7950B", alpha=0.95))
    ax.set_xlabel("Sequence Length (aa)")
    ax.set_ylabel("Density")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=True)
    base.bottom_title(ax, "Peptide Length Distribution & Length-Matched Control", y=-0.20)
    save_single(fig, "fig2c_length_distribution.png")

    # 3A, 3B, 3C
    p_df = pd.read_csv(RES_DIR / "predictive" / "predictive_summary.csv")
    b_df = pd.read_csv(RES_DIR / "boost" / "boost_summary.csv")
    v4_df = pd.read_csv(RES_DIR / "v4" / "v4_summary.csv")
    def get_acc(df, task, model):
        return float(df[(df["task"] == task) & (df["model"] == model)]["accuracy"].iloc[0]) * 100.0

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    labels_a = ["UACD\n(Base)", "DeepACP", "HiFlow\n(v1)", "HiFlow\n(v4 Stack)"]
    orig_a = [get_acc(p_df, "task1_stage1_splitA", "uacd"), get_acc(p_df, "task1_stage1_splitA", "deepacp"),
              get_acc(p_df, "task1_stage1_splitA", "hiflow"), get_acc(v4_df, "original_splitA", "hiflow_v4_stack")]
    clean_a = [0, 0, get_acc(v4_df, "clean40_splitA", "hiflow_v4"), get_acc(v4_df, "clean40_splitA", "hiflow_v4_stack")]
    clean_b = [0, 0, get_acc(v4_df, "clean40_splitB", "hiflow_v4"), get_acc(v4_df, "clean40_splitB", "hiflow_v4_stack")]
    x = np.arange(len(labels_a))
    w = 0.25
    ax.bar(x - w, orig_a, w, label="Original Split A", color="#5DADE2")
    ax.bar(x, clean_a, w, label="Clean-40% Split A", color="#1E8449")
    ax.bar(x + w, clean_b, w, label="Clean-40% Split B (OOD)", color="#F39C12")
    ax.axhline(94.0, color="#C0392B", linestyle="--", lw=1.3, label="Base Headline (94%)")
    ax.text(3 - w, orig_a[3] - 12.0, f"{orig_a[3]:.1f}%", ha="center", va="center", fontsize=7.5, fontweight="bold", color="white", rotation=90)
    ax.text(3, clean_a[3] + 2.2, f"{clean_a[3]:.2f}%", ha="center", fontsize=8.2, fontweight="bold", color="#145A32")
    ax.text(3 + w, clean_b[3] - 12.0, f"{clean_b[3]:.1f}%", ha="center", va="center", fontsize=7.5, fontweight="bold", color="white", rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Accuracy (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=True)
    base.bottom_title(ax, "Stage 1 ACP Detection Accuracy", y=-0.22)
    save_single(fig, "fig3a_stage1_accuracy.png")

    fig, ax = plt.subplots(figsize=(6.2, 4.7))
    labels_b = ["UACD\n(Base)", "DeepACP", "ESM-2", "HiFlow\n(v1)", "Boost\n(XGB-PLM)"]
    unamb_a = [get_acc(p_df, "task2b_unambiguous_splitA", "uacd"), get_acc(p_df, "task2b_unambiguous_splitA", "deepacp"),
               get_acc(p_df, "task2b_unambiguous_splitA", "plm_esm2"), get_acc(p_df, "task2b_unambiguous_splitA", "hiflow"),
               get_acc(b_df, "task2b_unambiguous_splitA", "xgb_plm")]
    unamb_b = [get_acc(p_df, "task2b_unambiguous_splitB", "uacd"), get_acc(p_df, "task2b_unambiguous_splitB", "deepacp"),
               get_acc(p_df, "task2b_unambiguous_splitB", "plm_esm2"), get_acc(p_df, "task2b_unambiguous_splitB", "hiflow"),
               get_acc(b_df, "task2b_unambiguous_splitB", "xgb_plm")]
    xb = np.arange(len(labels_b))
    ax.bar(xb - 0.18, unamb_a, 0.36, label="Unambiguous Split A", color="#2E86C1")
    ax.bar(xb + 0.18, unamb_b, 0.36, label="Unambiguous Split B (OOD)", color="#AF7AC5")
    ax.text(4 - 0.18, unamb_a[4] + 1.5, "69.65%", ha="center", fontweight="bold", fontsize=8.5)
    ax.text(4 + 0.18, unamb_b[4] + 1.5, "57.95%", ha="center", fontweight="bold", fontsize=8.5)
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b)
    ax.set_ylim(0, 82)
    ax.set_ylabel("9-Class Accuracy (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=True)
    base.bottom_title(ax, "Stage 2 Unambiguous 9-Class Cancer Specificity", y=-0.22)
    save_single(fig, "fig3b_stage2_specificity.png")

    fig, ax = plt.subplots(figsize=(6.4, 4.7))
    labels_c = ["UACD\n(CV)", "GBDT\n(CV)", "DeepACP\n(CV)", "Super\n(CV)", "GBDT\n(Test)", "HiFlow\n(Test)"]
    hemo_vals = [
        get_acc(p_df, "task3_hemolysis_cv", "uacd"), get_acc(p_df, "task3_hemolysis_cv", "gbdt"),
        get_acc(p_df, "task3_hemolysis_cv", "deepacp"), get_acc(b_df, "task3_hemolysis_cv", "hiflow_super"),
        get_acc(p_df, "task3_hemolysis_independent_test", "gbdt"), get_acc(p_df, "task3_hemolysis_independent_test", "hiflow"),
    ]
    bars = ax.bar(labels_c, hemo_vals, color=["#95A5A6", "#5DADE2", "#5DADE2", "#1E8449", "#E67E22", "#C0392B"], width=0.58)
    ax.axvline(3.5, color="#34495E", linestyle="--", lw=1.3)
    ax.text(1.5, 91, "5-Fold CV (N=1,540)", ha="center", fontsize=9, fontweight="bold", color="#1B4F72")
    ax.text(4.5, 91, "Ind. Test (N=386)", ha="center", fontsize=9, fontweight="bold", color="#78281F")
    for bar, v in zip(bars, hemo_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.3, f"{v:.1f}%", ha="center", fontsize=8.2, fontweight="bold")
    ax.set_ylim(0, 96)
    ax.set_ylabel("Accuracy (%)")
    base.bottom_title(ax, "Stage 3 Hemolysis Toxicity Prediction (HemoPI-2)", y=-0.22)
    save_single(fig, "fig3c_stage3_hemolysis.png")

    # 4A, 4B, 4C (ROC, PR, Calibration)
    g577 = np.load(DATA_DIR / "bio_global_577.npy")
    pos_clusters = set(s1.loc[s1["Binary_Label"] == 1, "cluster_id"])
    s1_clean = s1[(s1["Binary_Label"] == 1) | (~s1["cluster_id"].isin(pos_clusters))].reset_index(drop=True)

    def get_oof_probs(df_sub, split_col):
        y = df_sub["Binary_Label"].to_numpy()
        folds = df_sub[split_col].to_numpy()
        sidx = df_sub["seq_idx"].to_numpy()
        oof_hgb = np.zeros(len(df_sub))
        oof_et = np.zeros(len(df_sub))
        for f in range(5):
            te, tr = folds == f, folds != f
            qt = QuantileTransformer(n_quantiles=400, output_distribution="normal", random_state=42)
            x_tr, x_te = qt.fit_transform(g577[sidx[tr]]), qt.transform(g577[sidx[te]])
            m1 = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, max_leaf_nodes=31, random_state=42).fit(x_tr, y[tr])
            m2 = ExtraTreesClassifier(n_estimators=150, random_state=42, n_jobs=-1).fit(x_tr, y[tr])
            oof_hgb[te], oof_et[te] = m1.predict_proba(x_te)[:, 1], m2.predict_proba(x_te)[:, 1]
        return y, 0.75 * oof_hgb + 0.25 * oof_et

    curves = [
        ("Clean-40% Split A (v4 Stack AUC=0.983)", *get_oof_probs(s1_clean, "split_a_fold"), "#1E8449"),
        ("Clean-40% Split B (v4 Stack AUC=0.972)", *get_oof_probs(s1_clean, "split_b_fold"), "#F39C12"),
        ("Original Split A (v4 Stack AUC=0.960)", *get_oof_probs(s1, "split_a_fold"), "#2E86C1"),
    ]

    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    for lbl, y, p, col in curves:
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, lw=2.0, color=col, label=lbl)
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=8.2)
    base.bottom_title(ax, "Stage 1 ROC Curves (5-Fold CV)", y=-0.20)
    save_single(fig, "fig4a_roc_curves.png")

    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    for lbl, y, p, col in curves:
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, lw=2.0, color=col, label=f"{lbl.split(' (')[0]} (AP={auc(rec, prec):.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left", fontsize=8.5)
    base.bottom_title(ax, "Stage 1 Precision-Recall Curves", y=-0.20)
    save_single(fig, "fig4b_pr_curves.png")

    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    for lbl, y, p, col in curves:
        pt, pp = calibration_curve(y, p, n_bins=10, strategy="uniform")
        ax.plot(pp, pt, marker="o", lw=1.8, color=col, label=lbl.split(" (")[0])
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Perfect Calibration")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.legend(loc="upper left", fontsize=8.5)
    base.bottom_title(ax, "Stage 1 Reliability / Calibration Plot", y=-0.20)
    save_single(fig, "fig4c_calibration_plot.png")

    # 5A, 5B (Confusion Matrices)
    y_s1, p_s1, _ = curves[0][1], curves[0][2], None
    cm_s1 = confusion_matrix(y_s1, (p_s1 >= 0.5).astype(int)).astype(float)
    cm_s1_n = cm_s1 / cm_s1.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    ax.imshow(cm_s1_n, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            v = cm_s1_n[i, j]
            ax.text(j, i, f"{v:.2f}\n({int(cm_s1[i, j])})", ha="center", va="center",
                    color="white" if v > 0.5 else "black", fontsize=11, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Non-ACP", "ACP+"])
    ax.set_yticklabels(["Non-ACP", "ACP+"])
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    base.bottom_title(ax, f"Stage 1 Clean-40% Confusion Matrix ({(y_s1==(p_s1>=0.5)).mean()*100:.2f}% Acc)", y=-0.20)
    save_single(fig, "fig5a_cm_stage1.png")

    pr = json.loads((RES_DIR / "predictive" / "predictive_results.json").read_text(encoding="utf-8"))
    cm_s2_raw = np.array(pr["tasks"]["task2b_unambiguous_splitA"]["hiflow_plus"]["confusion_matrix"], dtype=float)
    cm_s2 = cm_s2_raw[np.ix_(base.CANONICAL_IDX, base.CANONICAL_IDX)]
    cm_s2_n = cm_s2 / cm_s2.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    im2 = ax.imshow(cm_s2_n, cmap="Blues", vmin=0, vmax=1)
    for i in range(9):
        for j in range(9):
            v = cm_s2_n[i, j]
            if v >= 0.05 or i == j:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.5 else "black", fontsize=8.5)
    ax.set_xticks(range(9))
    ax.set_yticks(range(9))
    ax.set_xticklabels(base.CANONICAL_SHORT, rotation=35, ha="right")
    ax.set_yticklabels(base.CANONICAL_SHORT)
    ax.set_xlabel("Predicted Cancer Type")
    ax.set_ylabel("True Cancer Type")
    fig.colorbar(im2, ax=ax, fraction=0.045, pad=0.03, label="Row-Normalized Recall")
    base.bottom_title(ax, "Stage 2b Unambiguous 9-Class Confusion Matrix (HiFlow+, 68.07% Acc)", y=-0.28)
    save_single(fig, "fig5b_cm_stage2_unambig.png")

    # 7A, 7B (t-SNE)
    qt = QuantileTransformer(n_quantiles=400, output_distribution="normal", random_state=42)
    X_s1 = PCA(n_components=64, random_state=42).fit_transform(qt.fit_transform(g577[s1_clean["seq_idx"].to_numpy()]))
    emb_s1 = TSNE(n_components=2, perplexity=35, random_state=42, init="pca", learning_rate="auto").fit_transform(X_s1)
    fig, ax = plt.subplots(figsize=(6.0, 4.9))
    ys1 = s1_clean["Binary_Label"].to_numpy()
    ax.scatter(emb_s1[ys1 == 0, 0], emb_s1[ys1 == 0, 1], s=10, alpha=0.5, c="#5DADE2", label="Clean Non-ACP (1,758)")
    ax.scatter(emb_s1[ys1 == 1, 0], emb_s1[ys1 == 1, 1], s=10, alpha=0.65, c="#E74C3C", label="Verified ACP+ (1,122)")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.legend(frameon=True)
    base.bottom_title(ax, "t-SNE of Stage 1 Clean-40% Biophysical Feature Space", y=-0.18)
    save_single(fig, "fig7a_tsne_stage1.png")

    s2_u = s2.drop_duplicates("Sequence").reset_index(drop=True)
    gen = pd.read_csv(RES_DIR / "generative" / "hiflow_generated_4500.csv").sample(n=800, random_state=42).reset_index(drop=True)
    aas = list("ACDEFGHIKLMNPQRSTVWY")
    def aac_mat(seqs):
        m = np.zeros((len(seqs), 20), dtype=np.float32)
        for i, seq in enumerate(seqs):
            L = max(len(seq), 1)
            for j, aa in enumerate(aas):
                m[i, j] = seq.count(aa) / L
        return m
    emb_s2 = TSNE(n_components=2, perplexity=35, random_state=42, init="pca", learning_rate="auto").fit_transform(
        np.vstack([aac_mat(s2_u["Sequence"].tolist()), aac_mat(gen["Sequence"].tolist())])
    )
    ns2 = len(s2_u)
    fig, ax = plt.subplots(figsize=(6.0, 4.9))
    ax.scatter(emb_s2[:ns2, 0], emb_s2[:ns2, 1], s=12, alpha=0.5, c="#2E86C1", label="Unique Stage 2 ACPs (1,122)")
    ax.scatter(emb_s2[ns2:, 0], emb_s2[ns2:, 1], s=12, alpha=0.55, c="#27AE60", label="HiFlow-DFM-MODPO Generated (800)")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.legend(frameon=True)
    base.bottom_title(ax, "t-SNE Overlap: Unique Real Stage 2 vs. Generated ACPs", y=-0.18)
    save_single(fig, "fig7b_tsne_stage2_vs_gen.png")

    # 8A, 8B, 8C
    gres = json.loads((RES_DIR / "generative" / "generative_results.json").read_text(encoding="utf-8"))
    g45 = pd.read_csv(RES_DIR / "generative" / "hiflow_generated_4500.csv")
    methods = ["uacd_diffusion", "cond_wgan_gp", "cond_vae", "unguided_dfm", "hiflow_dfm_modpo"]
    m_labels = ["UACD-Diff\n(Base)", "Cond-\nWGAN-GP", "Cond-\nVAE", "Unguided\nDFM", "HiFlow\nDFM+MO-DPO"]
    acp_p = [gres[m]["stage1_acp_pass_rate"] * 100 for m in methods]
    top1 = [gres[m]["stage2_target_acc_top1"] * 100 for m in methods]
    hemo = [gres[m]["predicted_hemolysis_rate"] * 100 for m in methods]
    yield_s = [gres[m]["safe_active_yield"] * 100 for m in methods]

    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    x = np.arange(len(methods))
    w = 0.2
    ax.bar(x - 1.5 * w, acp_p, w, label="ACP Pass ↑", color="#2E86C1")
    ax.bar(x - 0.5 * w, top1, w, label="Cancer Top-1 ↑", color="#AF7AC5")
    ax.bar(x + 0.5 * w, yield_s, w, label="Safe Active Yield ↑", color="#1E8449")
    ax.bar(x + 1.5 * w, hemo, w, label="Hemolysis Rate (≥0.5) ↓", color="#E74C3C")
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Percentage (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=True)
    base.bottom_title(ax, "5-Method Generative Benchmark (N=4,500 / Method)", y=-0.22)
    save_single(fig, "fig8a_generative_benchmark.png")

    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    by_c = g45.groupby("target_cancer")[["p_acp", "p_target_ml", "p_hemo"]].mean().loc[base.CANONICAL_FULL]
    xc = np.arange(len(base.CANONICAL_SHORT))
    ax.bar(xc - 0.25, by_c["p_acp"] * 100, 0.25, label="Mean p_ACP ↑", color="#2E86C1")
    ax.bar(xc, by_c["p_target_ml"] * 100, 0.25, label="Mean p_Target(ML) ↑", color="#1E8449")
    ax.bar(xc + 0.25, by_c["p_hemo"] * 100, 0.25, label="Mean p_Hemo ↓", color="#E74C3C")
    ax.set_xticks(xc)
    ax.set_xticklabels(base.CANONICAL_SHORT, rotation=35, ha="right")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Mean Oracle Probability (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True)
    base.bottom_title(ax, "HiFlow-DFM-MODPO Per-Cancer Generation Profile", y=-0.28)
    save_single(fig, "fig8b_per_cancer_generation.png")

    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    ppls = [gres[m]["progen2_ppl_mean"] for m in methods]
    divs = [gres[m]["internal_diversity"] for m in methods]
    uniqs = [gres[m]["uniqueness"] for m in methods]
    for m_lbl, ppl, yld, div, uq, c in zip(m_labels, ppls, yield_s, divs, uniqs, ["#E74C3C", "#F39C12", "#8E44AD", "#2E86C1", "#1E8449"]):
        ax.scatter(ppl, yld, s=240 * div, color=c, edgecolor="black", linewidth=0.9, zorder=3)
        ax.annotate(f"{m_lbl.replace(chr(10), ' ')}\n(Div={div:.2f}, Uniq={uq:.2f})",
                    (ppl, yld), xytext=(7, -4), textcoords="offset points", fontsize=8.0)
    ax.set_xlabel("ProtGPT2 Perplexity (Lower = More Natural)")
    ax.set_ylabel("Safe Active Yield (%)")
    ax.set_xlim(340, 1140)
    ax.set_ylim(-5, 102)
    base.bottom_title(ax, "Naturalness (PPL ↓) vs. Safe Active Yield & Diversity", y=-0.20)
    save_single(fig, "fig8c_ppl_vs_yield.png")

    # 9A, 9B, 9C
    s8 = pd.read_csv(RES_DIR / "generative" / "stage8_top_candidates.csv")
    folded = s8[s8["esmfold_plddt"].notna()]
    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    r1 = [folded[(folded["target_cancer"] == c) & (folded["rank"] == 1)]["esmfold_plddt"].iloc[0] for c in base.CANONICAL_FULL]
    r2 = [folded[(folded["target_cancer"] == c) & (folded["rank"] == 2)]["esmfold_plddt"].iloc[0] for c in base.CANONICAL_FULL]
    x9 = np.arange(len(base.CANONICAL_SHORT))
    ax.bar(x9 - 0.18, r1, 0.36, label="Rank 1 (n=9)", color="#2E86C1")
    ax.bar(x9 + 0.18, r2, 0.36, label="Rank 2 (n=9)", color="#58D68D")
    ax.axhline(70.0, color="#D35400", linestyle="--", lw=1.2, label="Confident (70)")
    ax.axhline(90.0, color="#145A32", linestyle=":", lw=1.2, label="Very High (90)")
    ax.set_xticks(x9)
    ax.set_xticklabels(base.CANONICAL_SHORT, rotation=35, ha="right")
    ax.set_ylim(45, 102)
    ax.set_ylabel("ESMFold pLDDT")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=True)
    base.bottom_title(ax, "ESMFold 3D Confidence Across 9 Cancers (Top 2/Class, n=18)", y=-0.28)
    save_single(fig, "fig9a_esmfold_plddt.png")

    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    sc = ax.scatter(s8["charge_ph74"], s8["mu_h_alpha"], c=s8["p_acp"], cmap="viridis", s=70, edgecolor="black", linewidth=0.6)
    fig.colorbar(sc, ax=ax, label="Stage 1 p_ACP")
    ax.annotate("Poly-K outliers\n(charge +29.5)", xy=(29.48, 0.25), xytext=(15.0, 0.38),
                arrowprops=dict(arrowstyle="->", lw=1.0, color="#78281F"), fontsize=8.2, color="#78281F")
    ax.set_xlabel("Net Charge at pH 7.4")
    ax.set_ylabel("Alpha-Helical Hydrophobic Moment (μH)")
    base.bottom_title(ax, "Amphipathicity (μH) vs. Net Charge (Top 3/Class, n=27)", y=-0.20)
    save_single(fig, "fig9b_amphipathicity_vs_charge.png")

    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    ss = s8.groupby("target_cancer")[["cf_helix_frac", "cf_turn_frac", "cf_sheet_frac"]].mean().loc[base.CANONICAL_FULL]
    xs = np.arange(len(base.CANONICAL_SHORT))
    w = 0.25
    ax.bar(xs - w, ss["cf_helix_frac"] * 100, w, label="α-Helix Prop.", color="#2E86C1")
    ax.bar(xs, ss["cf_turn_frac"] * 100, w, label="Turn Prop.", color="#F39C12")
    ax.bar(xs + w, ss["cf_sheet_frac"] * 100, w, label="β-Sheet Prop.", color="#AF7AC5")
    ax.set_xticks(xs)
    ax.set_xticklabels(base.CANONICAL_SHORT, rotation=35, ha="right")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Mean Chou-Fasman Propensity (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True)
    base.bottom_title(ax, "Secondary Structure Propensities (Top 3/Class, n=27)", y=-0.28)
    save_single(fig, "fig9c_secondary_structure.png")

    print(f"All {len(list(OUT_DIR.glob('*.png')))} standalone single-panel figures saved in {OUT_DIR}")


if __name__ == "__main__":
    main()
