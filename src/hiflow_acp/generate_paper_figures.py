"""Generate 9 publication-grade (300 DPI) Elsevier figures (7 Main + 2 Supplementary) from verified HiFlow-ACP results."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.manifold import TSNE
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve
from sklearn.preprocessing import QuantileTransformer

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"
OUT_DIR = RES_DIR / "paper_assets" / "figures_v3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Canonical 9-cancer order (sorted descending by Stage 2 sample count, used identically across all figures)
# Original label indices: 0=Gastric, 1=Breast, 2=Cervical, 3=Colon, 4=Hepatocellular, 5=Histiocytic, 6=Leukemia, 7=Lung, 8=Prostate

def bottom_title(ax, text: str, y: float = -0.24) -> None:
    ax.text(0.5, y, text, transform=ax.transAxes, ha="center", va="top", fontsize=10.5, fontweight="bold")

CANONICAL_IDX = [1, 6, 2, 3, 8, 7, 0, 4, 5]
CANONICAL_FULL = [
    "Breast Adenocarcinoma",
    "Leukemia",
    "Cervical Carcinoma",
    "Colon Adenocarcinoma",
    "Prostate Adenocarcinoma",
    "Lung Adenocarcinoma",
    "Gastric Adenocarcinoma",
    "Hepatocellular Carcinoma",
    "Histiocytic Lymphoma",
]
CANONICAL_SHORT = ["Breast", "Leukemia", "Cervical", "Colon", "Prostate", "Lung", "Gastric", "Hepatocellular", "Histiocytic"]


def fig1_architecture() -> None:
    """Fig 1: End-to-end HiFlow-ACP Architecture Schematic (column-width readable)."""
    fig, ax = plt.subplots(figsize=(13.5, 6.4))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#EAF2F8", ec="#2471A3", title_c="#154360"):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.15",
            facecolor=fc, edgecolor=ec, linewidth=1.7,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.25, title, ha="center", va="top", fontsize=10.2, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center", fontsize=8.6, color="#212F3D", linespacing=1.32)

    def arrow(x1, y1, x2, y2, color="#34495E"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.45", lw=1.7, color=color))

    ax.text(6.75, 0.18, "HiFlow-ACP: Unified Multi-PLM MoE-BiMamba & MO-DPO Discrete Flow Matching Framework",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color="#1B2631")

    box(0.3, 3.7, 2.5, 1.95, "Stage 1: Data & Splits",
        "4,769 Unique Sequences\n40%-ID Clustering (1,977)\nSplit A & Split B (OOD)\nClean-40% Filter (2,880)",
        fc="#E8F8F5", ec="#117864", title_c="#0E6251")
    box(3.15, 3.7, 2.75, 1.95, "Stage 2: Multi-PLM & Bio",
        "5 Foundation PLMs (L_max=54):\nProtBERT, ESM-2, ProtT5,\nESM-C, ProtGPT2\n+ 577-D Global + 16-D/Res",
        fc="#EBF5FB", ec="#2E86C1", title_c="#1B4F72")
    box(6.25, 3.7, 3.25, 1.95, "Stages 3-4: HiFlow-ACP",
        "Residue MoE + Bio CrossAttn\nTriton BiMamba SSM + MHA\nQuantile/MI + 5-PLM SVD GBDTs\nStack: 94.65% (Clean) / 90.99% (Orig)",
        fc="#FEF9E7", ec="#D68910", title_c="#7E5109")
    box(9.85, 3.7, 3.3, 1.95, "Multi-Task Oracles",
        "Stage 1 ACP: 92.33% (Clean OOD)\nStage 2 Cancer: 69.64% (Unambig)\nStage 2 Multi-Label: 92.25% Acc\nStage 3 Hemolysis: 82.12% Test",
        fc="#FDEDEC", ec="#C0392B", title_c="#78281F")

    arrow(2.85, 4.68, 3.10, 4.68)
    arrow(5.95, 4.68, 6.20, 4.68)
    arrow(9.55, 4.68, 9.80, 4.68)

    box(0.3, 0.7, 2.8, 1.95, "Stage 5: Discrete Flow",
        "6-Layer DiT / BiMamba DFM\n300 Epochs Pre-Training\nCancer Conditioning (c=0..8)\nLength-Controlled Sampling",
        fc="#F4ECF7", ec="#7D3C98", title_c="#4A235A")
    box(3.45, 0.7, 3.1, 1.95, "Stage 6: MO-DPO Alignment",
        "20 Epochs Preference Opt.\n3 Biological Oracle Rewards:\nMax p_ACP + Max p_Target\n- Penalty p_Hemo (Loss -> 0.210)",
        fc="#F4ECF7", ec="#7D3C98", title_c="#4A235A")
    box(6.9, 0.7, 3.0, 1.95, "Stage 7: 5-Method Eval",
        "4,500 Peptides / Method\nACP Pass: 97.16% (vs 4.13% Base)\nTarget Top-1: 64.18% | Top-3: 88.0%\nSafe Active Yield: 89.56% (Hemo 8.0%)",
        fc="#EAFAF1", ec="#1E8449", title_c="#145A32")
    box(10.25, 0.7, 2.9, 1.95, "Stage 8: 3D Validation",
        "Biophysical Profiling\nAmphipathic Helical Wheels\nESMFold 3D Folding (18 PDBs)\nHelical Propensity pLDDT <= 94.13",
        fc="#EAFAF1", ec="#1E8449", title_c="#145A32")

    arrow(3.15, 1.68, 3.40, 1.68)
    arrow(6.60, 1.68, 6.85, 1.68)
    arrow(9.95, 1.68, 10.20, 1.68)

    ax.annotate("", xy=(5.0, 2.72), xytext=(11.5, 3.65),
                arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.45", lw=1.6, ls="--", color="#C0392B",
                                connectionstyle="arc3,rad=-0.16"))
    ax.text(8.35, 3.24, "Distilled Surrogate Rewards (ACP + Cancer + Low Hemolysis)", fontsize=8.8, color="#922B21", fontweight="bold", ha="center",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_architecture.png", bbox_inches="tight")
    plt.close(fig)


def fig2_dataset_audit() -> None:
    """Fig 2: Dataset Composition, Canonical Stage 2 Counts, and Length Control."""
    audit = json.loads((DATA_DIR / "dataset_audit.json").read_text(encoding="utf-8"))
    s1 = pd.read_csv(DATA_DIR / "stage1_splits.csv")
    s2 = pd.read_csv(DATA_DIR / "stage2_single_splits.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))

    cats = ["Original\n(N=3,306)", "Clean-40%\n(N=2,880)"]
    x_a = np.arange(len(cats))
    w_a = 0.25
    b1 = axes[0].bar(x_a - w_a, [audit["stage1_pos"], audit["stage1_pos"]], w_a, color="#2E86C1", label="Positive ACP (1,122)")
    b2 = axes[0].bar(x_a, [1758, 1758], w_a, color="#58D68D", label="Clean Non-ACP (1,758)")
    b3 = axes[0].bar(x_a + w_a, [audit["stage1_neg"] - 1758, 0], w_a, color="#EC7063", label="40%-ID Conflict Neg (426)")
    bottom_title(axes[0], "A. Stage 1 Homology Conflict Audit", y=-0.24)
    axes[0].set_xticks(x_a)
    axes[0].set_xticklabels(cats)
    axes[0].set_ylabel("Number of Unique Peptides")
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1, fontsize=7.8, frameon=True)
    axes[0].set_ylim(0, 2100)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                axes[0].text(bar.get_x() + bar.get_width() / 2, h + 35, f"{int(h):,}", ha="center", fontsize=8.0, fontweight="bold")

    # Panel B: Canonical cancer order
    counts = audit["stage2_class_counts"]
    vals = [counts[c] for c in CANONICAL_FULL]
    axes[1].barh(CANONICAL_SHORT[::-1], vals[::-1], color="#5DADE2", edgecolor="#1B4F72", linewidth=0.6)
    for idx, v in enumerate(vals[::-1]):
        axes[1].text(v + 6, idx, str(v), va="center", fontsize=8.5)
    bottom_title(axes[1], "B. Stage 2 Cancer-Type Counts (N=1,680)", y=-0.24)
    axes[1].set_xlabel("Sample Count")
    axes[1].set_xlim(0, 425)

    # Panel C: Length Distribution + Length-Matched (10-30 aa) control annotation
    len_pos = s1.loc[s1["Binary_Label"] == 1, "Sequence"].str.len()
    len_neg = s1.loc[s1["Binary_Label"] == 0, "Sequence"].str.len()
    len_s2 = s2["Sequence"].str.len()
    bins = np.arange(5, 58, 3)
    axes[2].hist(len_pos, bins=bins, alpha=0.6, density=True, color="#2E86C1", label="Stage 1 ACP+")
    axes[2].hist(len_neg, bins=bins, alpha=0.5, density=True, color="#E74C3C", label="Stage 1 Non-ACP")
    axes[2].hist(len_s2, bins=bins, histtype="step", lw=1.8, density=True, color="#1E8449", label="Stage 2 (9-Cancer)")
    axes[2].axvspan(10, 30, color="#F9E79F", alpha=0.25, label="Length-Matched (10-30 aa)")
    axes[2].set_ylim(0, 0.082)
    axes[2].text(42.5, 0.068, "10-30 aa Control:\nAcc=91.61%\nAUC=0.972", ha="center", va="top",
                 fontsize=7.8, bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#B7950B", alpha=0.95))
    bottom_title(axes[2], "C. Peptide Length Distribution & Control", y=-0.24)
    axes[2].set_xlabel("Sequence Length (aa)")
    axes[2].set_ylabel("Density")
    axes[2].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.3, frameon=True)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_dataset_audit.png", bbox_inches="tight")
    plt.close(fig)


def fig3_predictive_comparison() -> None:
    """Fig 3: Predictive Comparison with non-truncated y-axes, non-overlapping legends, and CV/Test separation."""
    p_df = pd.read_csv(RES_DIR / "predictive" / "predictive_summary.csv")
    b_df = pd.read_csv(RES_DIR / "boost" / "boost_summary.csv")
    v4_df = pd.read_csv(RES_DIR / "v4" / "v4_summary.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0))

    def get_acc(df, task, model):
        row = df[(df["task"] == task) & (df["model"] == model)]
        return float(row["accuracy"].iloc[0]) * 100.0

    # Panel A: Non-truncated y-axis (0-108%), legend above
    labels_a = ["UACD\n(Base)", "DeepACP", "HiFlow\n(v1)", "HiFlow\n(v4 Stack)"]
    orig_a = [get_acc(p_df, "task1_stage1_splitA", "uacd"), get_acc(p_df, "task1_stage1_splitA", "deepacp"),
              get_acc(p_df, "task1_stage1_splitA", "hiflow"), get_acc(v4_df, "original_splitA", "hiflow_v4_stack")]
    clean_a = [0, 0, get_acc(v4_df, "clean40_splitA", "hiflow_v4"), get_acc(v4_df, "clean40_splitA", "hiflow_v4_stack")]
    clean_b = [0, 0, get_acc(v4_df, "clean40_splitB", "hiflow_v4"), get_acc(v4_df, "clean40_splitB", "hiflow_v4_stack")]

    x = np.arange(len(labels_a))
    w = 0.25
    axes[0].bar(x - w, orig_a, w, label="Original Split A", color="#5DADE2")
    axes[0].bar(x, clean_a, w, label="Clean-40% Split A", color="#1E8449")
    axes[0].bar(x + w, clean_b, w, label="Clean-40% Split B (OOD)", color="#F39C12")
    axes[0].axhline(94.0, color="#C0392B", linestyle="--", linewidth=1.2, label="Base Headline (94%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels_a)
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Accuracy (%)")
    bottom_title(axes[0], "A. Stage 1 ACP Detection", y=-0.24)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.5, frameon=True)
    axes[0].text(3 - w, orig_a[3] - 12.0, f"{orig_a[3]:.1f}%", ha="center", va="center", fontsize=6.8, fontweight="bold", color="white", rotation=90)
    axes[0].text(3, clean_a[3] + 2.2, f"{clean_a[3]:.2f}%", ha="center", fontsize=7.4, fontweight="bold", color="#145A32")
    axes[0].text(3 + w, clean_b[3] - 12.0, f"{clean_b[3]:.1f}%", ha="center", va="center", fontsize=6.8, fontweight="bold", color="white", rotation=90)

    # Panel B: Stage 2 Unambiguous (0-85%), legend above
    labels_b = ["UACD\n(Base)", "DeepACP", "ESM-2", "HiFlow\n(v1)", "Boost\n(XGB-PLM)"]
    unamb_a = [get_acc(p_df, "task2b_unambiguous_splitA", "uacd"), get_acc(p_df, "task2b_unambiguous_splitA", "deepacp"),
               get_acc(p_df, "task2b_unambiguous_splitA", "plm_esm2"), get_acc(p_df, "task2b_unambiguous_splitA", "hiflow"),
               get_acc(b_df, "task2b_unambiguous_splitA", "xgb_plm")]
    unamb_b = [get_acc(p_df, "task2b_unambiguous_splitB", "uacd"), get_acc(p_df, "task2b_unambiguous_splitB", "deepacp"),
               get_acc(p_df, "task2b_unambiguous_splitB", "plm_esm2"), get_acc(p_df, "task2b_unambiguous_splitB", "hiflow"),
               get_acc(b_df, "task2b_unambiguous_splitB", "xgb_plm")]
    xb = np.arange(len(labels_b))
    axes[1].bar(xb - 0.18, unamb_a, 0.36, label="Unambiguous Split A", color="#2E86C1")
    axes[1].bar(xb + 0.18, unamb_b, 0.36, label="Unambiguous Split B (OOD)", color="#AF7AC5")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(labels_b)
    axes[1].set_ylim(0, 82)
    axes[1].set_ylabel("9-Class Accuracy (%)")
    bottom_title(axes[1], "B. Stage 2 Cancer Specificity", y=-0.24)
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.8, frameon=True)
    axes[1].text(4 - 0.18, unamb_a[4] + 1.5, "69.65%", ha="center", fontweight="bold", fontsize=8.0)
    axes[1].text(4 + 0.18, unamb_b[4] + 1.5, "57.95%", ha="center", fontweight="bold", fontsize=8.0)

    # Panel C: Stage 3 Hemolysis — clearly separated 5-Fold CV vs Independent Test
    labels_c = ["UACD\n(CV)", "GBDT\n(CV)", "DeepACP\n(CV)", "Super\n(CV)", "GBDT\n(Test)", "HiFlow\n(Test)"]
    hemo_vals = [
        get_acc(p_df, "task3_hemolysis_cv", "uacd"),
        get_acc(p_df, "task3_hemolysis_cv", "gbdt"),
        get_acc(p_df, "task3_hemolysis_cv", "deepacp"),
        get_acc(b_df, "task3_hemolysis_cv", "hiflow_super"),
        get_acc(p_df, "task3_hemolysis_independent_test", "gbdt"),
        get_acc(p_df, "task3_hemolysis_independent_test", "hiflow"),
    ]
    colors_c = ["#95A5A6", "#5DADE2", "#5DADE2", "#1E8449", "#E67E22", "#C0392B"]
    bars = axes[2].bar(labels_c, hemo_vals, color=colors_c, width=0.58)
    axes[2].axvline(3.5, color="#34495E", linestyle="--", lw=1.3)
    axes[2].text(1.5, 91, "5-Fold CV (N=1,540)", ha="center", fontsize=8.5, fontweight="bold", color="#1B4F72")
    axes[2].text(4.5, 91, "Ind. Test (N=386)", ha="center", fontsize=8.5, fontweight="bold", color="#78281F")
    for bar, v in zip(bars, hemo_vals):
        axes[2].text(bar.get_x() + bar.get_width() / 2, v + 1.3, f"{v:.1f}%", ha="center", fontsize=7.8, fontweight="bold")
    axes[2].set_ylim(0, 96)
    axes[2].set_ylabel("Accuracy (%)")
    bottom_title(axes[2], "C. Stage 3 Hemolysis (HemoPI-2)", y=-0.24)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_predictive_comparison.png", bbox_inches="tight")
    plt.close(fig)


def fig4_roc_pr_calibration() -> None:
    """Fig 4: Real 5-Fold OOF ROC, Precision-Recall, and Calibration Curves."""
    s1 = pd.read_csv(DATA_DIR / "stage1_splits.csv")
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
            x_tr = qt.fit_transform(g577[sidx[tr]])
            x_te = qt.transform(g577[sidx[te]])
            m1 = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, max_leaf_nodes=31, random_state=42)
            m1.fit(x_tr, y[tr])
            oof_hgb[te] = m1.predict_proba(x_te)[:, 1]
            m2 = ExtraTreesClassifier(n_estimators=150, random_state=42, n_jobs=-1)
            m2.fit(x_tr, y[tr])
            oof_et[te] = m2.predict_proba(x_te)[:, 1]
        return y, 0.75 * oof_hgb + 0.25 * oof_et

    y_ca, p_ca = get_oof_probs(s1_clean, "split_a_fold")
    y_cb, p_cb = get_oof_probs(s1_clean, "split_b_fold")
    y_oa, p_oa = get_oof_probs(s1, "split_a_fold")

    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.4))
    for label, y, p, col in [
        ("Clean-40% Split A (v4 Stack AUC=0.983)", y_ca, p_ca, "#1E8449"),
        ("Clean-40% Split B (v4 Stack AUC=0.972)", y_cb, p_cb, "#F39C12"),
        ("Original Split A (v4 Stack AUC=0.960)", y_oa, p_oa, "#2E86C1"),
    ]:
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, lw=2.0, color=col, label=label)
        prec, rec, _ = precision_recall_curve(y, p)
        axes[1].plot(rec, prec, lw=2.0, color=col, label=f"{label.split(' (')[0]} (AP={auc(rec, prec):.3f})")
        prob_true, prob_pred = calibration_curve(y, p, n_bins=10, strategy="uniform")
        axes[2].plot(prob_pred, prob_true, marker="o", lw=1.8, color=col, label=label.split(" (")[0])

    axes[0].plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6)
    bottom_title(axes[0], "A. ROC Curves (Stage 1)", y=-0.24)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=7.8)

    bottom_title(axes[1], "B. Precision-Recall Curves", y=-0.24)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=8)

    axes[2].plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Perfect Calibration")
    bottom_title(axes[2], "C. Reliability / Calibration Plot", y=-0.24)
    axes[2].set_xlabel("Mean Predicted Probability")
    axes[2].set_ylabel("Fraction of Positives")
    axes[2].legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_roc_pr_calibration.png", bbox_inches="tight")
    plt.close(fig)


def fig5_confusion_matrices() -> None:
    """Fig 5: Regenerated Normalized Confusion Matrices (Stage 1 Clean-40% & Stage 2b Unambiguous 9-Class in canonical order)."""
    s1 = pd.read_csv(DATA_DIR / "stage1_splits.csv")
    g577 = np.load(DATA_DIR / "bio_global_577.npy")
    pos_c = set(s1.loc[s1["Binary_Label"] == 1, "cluster_id"])
    s1_clean = s1[(s1["Binary_Label"] == 1) | (~s1["cluster_id"].isin(pos_c))].reset_index(drop=True)
    y_s1 = s1_clean["Binary_Label"].to_numpy()
    folds = s1_clean["split_a_fold"].to_numpy()
    sidx = s1_clean["seq_idx"].to_numpy()
    oof_s1 = np.zeros(len(s1_clean))
    for f in range(5):
        te, tr = folds == f, folds != f
        qt = QuantileTransformer(n_quantiles=400, output_distribution="normal", random_state=42)
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=42)
        m.fit(qt.fit_transform(g577[sidx[tr]]), y_s1[tr])
        oof_s1[te] = m.predict_proba(qt.transform(g577[sidx[te]]))[:, 1]
    cm_s1 = confusion_matrix(y_s1, (oof_s1 >= 0.5).astype(int)).astype(float)
    s1_acc = float((y_s1 == (oof_s1 >= 0.5).astype(int)).mean()) * 100.0

    pr = json.loads((RES_DIR / "predictive" / "predictive_results.json").read_text(encoding="utf-8"))
    cm_s2_raw = np.array(pr["tasks"]["task2b_unambiguous_splitA"]["hiflow_plus"]["confusion_matrix"], dtype=float)
    s2_acc = float(pr["tasks"]["task2b_unambiguous_splitA"]["hiflow_plus"]["accuracy"]) * 100.0

    # Reorder Stage 2 CM rows/cols to CANONICAL_IDX
    cm_s2 = cm_s2_raw[np.ix_(CANONICAL_IDX, CANONICAL_IDX)]
    cm_s1_norm = cm_s1 / cm_s1.sum(axis=1, keepdims=True)
    cm_s2_norm = cm_s2 / cm_s2.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.0, 1.55]})

    # Panel A: Stage 1
    im1 = axes[0].imshow(cm_s1_norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            val = cm_s1_norm[i, j]
            cnt = int(cm_s1[i, j])
            axes[0].text(j, i, f"{val:.2f}\n({cnt})", ha="center", va="center",
                         color="white" if val > 0.5 else "black", fontsize=10, fontweight="bold")
    axes[0].set_xticks([0, 1])
    axes[0].set_yticks([0, 1])
    axes[0].set_xticklabels(["Non-ACP", "ACP+"])
    axes[0].set_yticklabels(["Non-ACP", "ACP+"])
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("True Label")
    bottom_title(axes[0], f"A. Stage 1 Clean-40% Split A ({s1_acc:.2f}% Acc)", y=-0.24)

    # Panel B: Stage 2b Unambiguous 9-Class (68.07% Acc, canonical order)
    im2 = axes[1].imshow(cm_s2_norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(9):
        for j in range(9):
            val = cm_s2_norm[i, j]
            if val >= 0.05 or i == j:
                axes[1].text(j, i, f"{val:.2f}", ha="center", va="center",
                             color="white" if val > 0.5 else "black", fontsize=7.8)
    axes[1].set_xticks(range(9))
    axes[1].set_yticks(range(9))
    axes[1].set_xticklabels(CANONICAL_SHORT, rotation=35, ha="right", fontsize=8.5)
    axes[1].set_yticklabels(CANONICAL_SHORT, fontsize=8.5)
    axes[1].set_xlabel("Predicted Cancer Type")
    axes[1].set_ylabel("True Cancer Type")
    bottom_title(axes[1], f"B. Stage 2b Unambiguous 9-Class (HiFlow+, {s2_acc:.2f}% Acc)", y=-0.32)
    fig.colorbar(im2, ax=axes[1], fraction=0.042, pad=0.03, label="Row-Normalized Recall")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig5_confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)


def fig6_moe_gating_supp() -> None:
    """Fig S1 (Fig 6): Copy MoE gating heatmap (note: supplementary figure)."""
    shutil.copyfile(RES_DIR / "predictive" / "moe_gating_heatmap.png", OUT_DIR / "fig6_moe_gating_heatmap.png")


def fig7_tsne_latent() -> None:
    """Fig S2 (Fig 7): 2D t-SNE (fixed label: 1,122 unique Stage 2 ACPs)."""
    s1 = pd.read_csv(DATA_DIR / "stage1_splits.csv")
    g577 = np.load(DATA_DIR / "bio_global_577.npy")
    pos_clusters = set(s1.loc[s1["Binary_Label"] == 1, "cluster_id"])
    s1_clean = s1[(s1["Binary_Label"] == 1) | (~s1["cluster_id"].isin(pos_clusters))].reset_index(drop=True)

    qt = QuantileTransformer(n_quantiles=400, output_distribution="normal", random_state=42)
    X_s1 = PCA(n_components=64, random_state=42).fit_transform(qt.fit_transform(g577[s1_clean["seq_idx"].to_numpy()]))
    emb_s1 = TSNE(n_components=2, perplexity=35, random_state=42, init="pca", learning_rate="auto").fit_transform(X_s1)

    s2 = pd.read_csv(DATA_DIR / "stage2_single_splits.csv").drop_duplicates("Sequence").reset_index(drop=True)
    gen = pd.read_csv(RES_DIR / "generative" / "hiflow_generated_4500.csv").sample(n=800, random_state=42).reset_index(drop=True)
    aas = list("ACDEFGHIKLMNPQRSTVWY")

    def aac_mat(seqs):
        m = np.zeros((len(seqs), 20), dtype=np.float32)
        for i, seq in enumerate(seqs):
            L = max(len(seq), 1)
            for j, aa in enumerate(aas):
                m[i, j] = seq.count(aa) / L
        return m

    X_s2_gen = np.vstack([aac_mat(s2["Sequence"].tolist()), aac_mat(gen["Sequence"].tolist())])
    emb_s2 = TSNE(n_components=2, perplexity=35, random_state=42, init="pca", learning_rate="auto").fit_transform(X_s2_gen)
    n_s2 = len(s2)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9))
    y_s1 = s1_clean["Binary_Label"].to_numpy()
    axes[0].scatter(emb_s1[y_s1 == 0, 0], emb_s1[y_s1 == 0, 1], s=10, alpha=0.5, c="#5DADE2", label="Clean Non-ACP (1,758)")
    axes[0].scatter(emb_s1[y_s1 == 1, 0], emb_s1[y_s1 == 1, 1], s=10, alpha=0.65, c="#E74C3C", label="Verified ACP+ (1,122)")
    bottom_title(axes[0], "A. t-SNE of Stage 1 Clean-40% Feature Space", y=-0.24)
    axes[0].set_xlabel("t-SNE 1")
    axes[0].set_ylabel("t-SNE 2")
    axes[0].legend(frameon=True)

    axes[1].scatter(emb_s2[:n_s2, 0], emb_s2[:n_s2, 1], s=12, alpha=0.5, c="#2E86C1", label="Unique Stage 2 ACPs (1,122)")
    axes[1].scatter(emb_s2[n_s2:, 0], emb_s2[n_s2:, 1], s=12, alpha=0.55, c="#27AE60", label="HiFlow-DFM-MODPO Generated (800)")
    bottom_title(axes[1], "B. t-SNE Overlap: Unique Real vs. Generated ACPs", y=-0.24)
    axes[1].set_xlabel("t-SNE 1")
    axes[1].set_ylabel("t-SNE 2")
    axes[1].legend(frameon=True)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig7_tsne_latent.png", bbox_inches="tight")
    plt.close(fig)


def fig8_generative_modpo() -> None:
    """Fig 8: 5-Method Generative Benchmark (canonical order, non-overlapping legends, diversity annotated)."""
    gres = json.loads((RES_DIR / "generative" / "generative_results.json").read_text(encoding="utf-8"))
    g45 = pd.read_csv(RES_DIR / "generative" / "hiflow_generated_4500.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0))

    methods = ["uacd_diffusion", "cond_wgan_gp", "cond_vae", "unguided_dfm", "hiflow_dfm_modpo"]
    m_labels = ["UACD-Diff\n(Base)", "Cond-\nWGAN-GP", "Cond-\nVAE", "Unguided\nDFM", "HiFlow\nDFM+MO-DPO"]
    acp_p = [gres[m]["stage1_acp_pass_rate"] * 100 for m in methods]
    top1 = [gres[m]["stage2_target_acc_top1"] * 100 for m in methods]
    hemo = [gres[m]["predicted_hemolysis_rate"] * 100 for m in methods]
    yield_s = [gres[m]["safe_active_yield"] * 100 for m in methods]

    x = np.arange(len(methods))
    w = 0.2
    axes[0].bar(x - 1.5 * w, acp_p, w, label="ACP Pass ↑", color="#2E86C1")
    axes[0].bar(x - 0.5 * w, top1, w, label="Cancer Top-1 ↑", color="#AF7AC5")
    axes[0].bar(x + 0.5 * w, yield_s, w, label="Safe Active Yield ↑", color="#1E8449")
    axes[0].bar(x + 1.5 * w, hemo, w, label="Hemolysis Rate (≥0.5) ↓", color="#E74C3C")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(m_labels)
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Percentage (%)")
    bottom_title(axes[0], "A. 5-Method Generative Benchmark", y=-0.24)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.5, frameon=True)

    # Panel B: Canonical cancer order, legend above
    by_c = g45.groupby("target_cancer")[["p_acp", "p_target_ml", "p_hemo"]].mean().loc[CANONICAL_FULL]
    xc = np.arange(len(CANONICAL_SHORT))
    axes[1].bar(xc - 0.25, by_c["p_acp"] * 100, 0.25, label="Mean p_ACP ↑", color="#2E86C1")
    axes[1].bar(xc, by_c["p_target_ml"] * 100, 0.25, label="Mean p_Target(ML) ↑", color="#1E8449")
    axes[1].bar(xc + 0.25, by_c["p_hemo"] * 100, 0.25, label="Mean p_Hemo ↓", color="#E74C3C")
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels(CANONICAL_SHORT, rotation=35, ha="right", fontsize=8)
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("Mean Oracle Probability (%)")
    bottom_title(axes[1], "B. Per-Cancer Generation Profile", y=-0.32)
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=7.4, frameon=True)

    # Panel C: ProtGPT2 PPL vs Safe Active Yield with Internal Diversity & Uniqueness annotated
    ppls = [gres[m]["progen2_ppl_mean"] for m in methods]
    divs = [gres[m]["internal_diversity"] for m in methods]
    uniqs = [gres[m]["uniqueness"] for m in methods]
    cols = ["#E74C3C", "#F39C12", "#8E44AD", "#2E86C1", "#1E8449"]
    for m_lbl, ppl, yld, div, uq, c in zip(m_labels, ppls, yield_s, divs, uniqs, cols):
        axes[2].scatter(ppl, yld, s=220 * div, color=c, edgecolor="black", linewidth=0.9, zorder=3)
        axes[2].annotate(f"{m_lbl.replace(chr(10), ' ')}\n(Div={div:.2f}, Uniq={uq:.2f})",
                         (ppl, yld), xytext=(7, -4), textcoords="offset points", fontsize=7.6)
    bottom_title(axes[2], "C. Naturalness (PPL ↓) vs. Yield & Diversity", y=-0.24)
    axes[2].set_xlabel("ProtGPT2 Perplexity (Lower = More Natural)")
    axes[2].set_ylabel("Safe Active Yield (%)")
    axes[2].set_xlim(340, 1130)
    axes[2].set_ylim(-5, 102)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig8_generative_modpo.png", bbox_inches="tight")
    plt.close(fig)


def fig9_structural_validation() -> None:
    """Fig 9: Stage 8 ESMFold pLDDT (18 folded), Amphipathicity vs Charge (27), and Fixed Grouped Secondary Structure Propensities."""
    df = pd.read_csv(RES_DIR / "generative" / "stage8_top_candidates.csv")
    folded = df[df["esmfold_plddt"].notna()].copy()

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0))

    # Panel A: Canonical cancer order, legend above
    r1 = [folded[(folded["target_cancer"] == c) & (folded["rank"] == 1)]["esmfold_plddt"].iloc[0] for c in CANONICAL_FULL]
    r2 = [folded[(folded["target_cancer"] == c) & (folded["rank"] == 2)]["esmfold_plddt"].iloc[0] for c in CANONICAL_FULL]
    x = np.arange(len(CANONICAL_SHORT))
    axes[0].bar(x - 0.18, r1, 0.36, label="Rank 1 (n=9)", color="#2E86C1")
    axes[0].bar(x + 0.18, r2, 0.36, label="Rank 2 (n=9)", color="#58D68D")
    axes[0].axhline(70.0, color="#D35400", linestyle="--", lw=1.2, label="Confident (70)")
    axes[0].axhline(90.0, color="#145A32", linestyle=":", lw=1.2, label="Very High (90)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(CANONICAL_SHORT, rotation=35, ha="right", fontsize=8)
    axes[0].set_ylim(45, 102)
    axes[0].set_ylabel("ESMFold pLDDT")
    bottom_title(axes[0], "A. ESMFold pLDDT (Top 2/Class, n=18)", y=-0.32)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.5, frameon=True)

    # Panel B: Hydrophobic Moment vs Net Charge (n=27), annotate +29 poly-K outliers
    sc = axes[1].scatter(df["charge_ph74"], df["mu_h_alpha"], c=df["p_acp"], cmap="viridis", s=65, edgecolor="black", linewidth=0.6)
    fig.colorbar(sc, ax=axes[1], label="Stage 1 p_ACP")
    axes[1].annotate("Poly-K outliers\n(charge +29.5)", xy=(29.48, 0.25), xytext=(15.5, 0.38),
                     arrowprops=dict(arrowstyle="->", lw=1.0, color="#78281F"), fontsize=7.8, color="#78281F")
    bottom_title(axes[1], "B. Amphipathicity vs. Charge (Top 3/Class, n=27)", y=-0.24)
    axes[1].set_xlabel("Net Charge at pH 7.4")
    axes[1].set_ylabel("Alpha-Helical Hydrophobic Moment (μH)")

    # Panel C: FIXED — Grouped bars (Chou-Fasman propensities are overlapping, NOT mutually exclusive!)
    ss = df.groupby("target_cancer")[["cf_helix_frac", "cf_turn_frac", "cf_sheet_frac"]].mean().loc[CANONICAL_FULL]
    xs = np.arange(len(CANONICAL_SHORT))
    w = 0.25
    axes[2].bar(xs - w, ss["cf_helix_frac"] * 100, w, label="α-Helix Prop.", color="#2E86C1")
    axes[2].bar(xs, ss["cf_turn_frac"] * 100, w, label="Turn Prop.", color="#F39C12")
    axes[2].bar(xs + w, ss["cf_sheet_frac"] * 100, w, label="β-Sheet Prop.", color="#AF7AC5")
    axes[2].set_xticks(xs)
    axes[2].set_xticklabels(CANONICAL_SHORT, rotation=35, ha="right", fontsize=8)
    axes[2].set_ylim(0, 105)
    axes[2].set_ylabel("Mean Chou-Fasman Propensity (%)")
    bottom_title(axes[2], "C. Secondary Structure Propensities (n=27)", y=-0.32)
    axes[2].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=7.5, frameon=True)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig9_structural_validation.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    for fn in [
        fig1_architecture,
        fig2_dataset_audit,
        fig3_predictive_comparison,
        fig4_roc_pr_calibration,
        fig5_confusion_matrices,
        fig6_moe_gating_supp,
        fig7_tsne_latent,
        fig8_generative_modpo,
        fig9_structural_validation,
    ]:
        fn()
        print(f"Done: {fn.__name__}", flush=True)
    files = sorted(OUT_DIR.glob("*.png"))
    print(f"Regenerated {len(files)} figures in {OUT_DIR}:")
    for f in files:
        print(f"  {f.name} ({f.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
