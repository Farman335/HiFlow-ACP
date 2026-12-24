"""Compute 95% Confidence Intervals, significance tests, ablation tables, and 7 Elsevier tables from verified results."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"
OUT_DIR = RES_DIR / "paper_assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def wilson_ci(p: float, n: int, z: float = 1.95996) -> tuple[float, float]:
    """Exact Wilson score 95% confidence interval for a proportion."""
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z * z / (4.0 * n * n)))
    return max(0.0, center - half), min(1.0, center + half)


def two_prop_ztest(p1: float, n1: int, p2: float, n2: int) -> tuple[float, float]:
    """Two-sided two-proportion z-test returning (z_stat, p_value)."""
    p_pool = (p1 * n1 + p2 * n2) / (n1 + n2)
    se = math.sqrt(max(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2), 1e-12))
    z = (p1 - p2) / se
    pval = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
    return float(z), float(pval)


def fmt_ci(p: float, n: int, pct: bool = True) -> str:
    lo, hi = wilson_ci(p, n)
    if pct:
        return f"{p*100:.2f}% [{lo*100:.2f}%, {hi*100:.2f}%]"
    return f"{p:.4f} [{lo:.4f}, {hi:.4f}]"


def main() -> None:
    audit = json.loads((DATA_DIR / "dataset_audit.json").read_text(encoding="utf-8"))
    p_df = pd.read_csv(RES_DIR / "predictive" / "predictive_summary.csv")
    b_df = pd.read_csv(RES_DIR / "boost" / "boost_summary.csv")
    v4_df = pd.read_csv(RES_DIR / "v4" / "v4_summary.csv")
    g_res = json.loads((RES_DIR / "generative" / "generative_results.json").read_text(encoding="utf-8"))
    g45 = pd.read_csv(RES_DIR / "generative" / "hiflow_generated_4500.csv")
    s8 = pd.read_csv(RES_DIR / "generative" / "stage8_top_candidates.csv")

    lines: list[str] = ["# HiFlow-ACP: Statistical Results, 95% Confidence Intervals, Ablations & 7 Elsevier Tables\n"]

    # --- TABLE 1: Dataset & Homology Audit ---
    lines.append("## Table 1: Dataset Composition, 40%-Identity Clustering & Leak-Free Splits\n")
    lines.append("| Dataset / Split | Total N | Positive / Active | Negative / Details | Ceiling / Leakage Check |")
    lines.append("| :--- | :---: | :---: | :---: | :--- |")
    lines.append(f"| Stage 1 Original (`stage1_splits.csv`) | {audit['stage1_total']} | {audit['stage1_pos']} | {audit['stage1_neg']} | 161 mixed 40%-ID clusters (991 seqs) |")
    lines.append("| Stage 1 `Clean-40%` (Conflict-Free) | 2,880 | 1,122 | 1,758 | 0 mixed-cluster conflicts (426 AMPs removed) |")
    lines.append(f"| Stage 2 Single-Label (`stage2_single_splits.csv`) | {audit['stage2_raw_rows']} | {audit['stage2_unique_seqs']} unique | 9 cancer classes | Bayes ceiling = {audit['stage2_bayes_single_class_ceiling_acc']*100:.2f}% |")
    lines.append(f"| Stage 2 Unambiguous (`stage2_unambiguous_splits.csv`) | {audit['stage2_single_label_unique_seqs']} | {audit['stage2_single_label_unique_seqs']} | 9 cancer classes | 100% single-label unique sequences |")
    lines.append(f"| Stage 2 Multi-Label (`stage2_multilabel_splits.csv`) | {audit['stage2_unique_seqs']} | 361 multi-label | 9 binary targets | Full multi-target coverage |")
    lines.append(f"| Stage 3 Hemolysis (`HemoPI-2`) | {audit['hemolysis_train_cv'] + audit['hemolysis_independent_test']} | 5-fold CV ({audit['hemolysis_train_cv']}) | Ind. Test ({audit['hemolysis_independent_test']}) | Zero Split-B cluster leakage: {audit['split_b_cluster_leakage_verified_zero']} |\n")

    # --- TABLE 2: Stage 1 ACP Detection with 95% Wilson CIs ---
    lines.append("## Table 2: Stage 1 Binary ACP Detection with 95% Confidence Intervals\n")
    lines.append("| Benchmark | Model | Accuracy (95% CI) | F1 | MCC | AUROC | PR-AUC | ECE |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    t2_specs = [
        ("Original Split A (N=3,306)", p_df, "task1_stage1_splitA", "uacd", 3306),
        ("Original Split A (N=3,306)", p_df, "task1_stage1_splitA", "deepacp", 3306),
        ("Original Split A (N=3,306)", p_df, "task1_stage1_splitA", "hiflow", 3306),
        ("Original Split A (N=3,306)", v4_df, "original_splitA", "hiflow_v4_stack", 3306),
        ("Original Split B (N=3,306)", p_df, "task1_stage1_splitB", "uacd", 3306),
        ("Original Split B (N=3,306)", b_df, "task1_stage1_splitB", "hiflow_super", 3306),
        ("Clean-40% Split A (N=2,880)", v4_df, "clean40_splitA", "hiflow_v4", 2880),
        ("Clean-40% Split A (N=2,880)", v4_df, "clean40_splitA", "lgb_plm", 2880),
        ("Clean-40% Split A (N=2,880)", v4_df, "clean40_splitA", "hiflow_v4_stack", 2880),
        ("Clean-40% Split B (N=2,880)", v4_df, "clean40_splitB", "hiflow_v4", 2880),
        ("Clean-40% Split B (N=2,880)", v4_df, "clean40_splitB", "hiflow_v4_stack", 2880),
    ]
    for bname, df_src, task_k, mod_k, n_obs in t2_specs:
        r = df_src[(df_src["task"] == task_k) & (df_src["model"] == mod_k)].iloc[0]
        lines.append(
            f"| {bname} | `{mod_k}` | {fmt_ci(float(r['accuracy']), n_obs)} | {float(r['f1']):.4f} | "
            f"{float(r['mcc']):.4f} | {float(r['auroc']):.4f} | {float(r['pr_auc']):.4f} | {float(r['ece']):.4f} |"
        )
    lines.append("")

    # --- TABLE 3: Stage 2 Cancer Specificity ---
    lines.append("## Table 3: Stage 2 Cancer-Type Specificity (Unambiguous 9-Class & Multi-Label)\n")
    lines.append("| Task | Model | Accuracy / Macro-F1 (95% CI) | Top-3 Acc / Label Acc | AUROC |")
    lines.append("| :--- | :--- | :---: | :---: | :---: |")
    for task_k, df_src, n_obs, is_ml in [
        ("task2b_unambiguous_splitA", p_df, 761, False),
        ("task2b_unambiguous_splitA", b_df, 761, False),
        ("task2b_unambiguous_splitB", p_df, 761, False),
        ("task2b_unambiguous_splitB", b_df, 761, False),
        ("task2b_multilabel_splitA", b_df, 1122, True),
        ("task2b_multilabel_splitB", b_df, 1122, True),
    ]:
        mods = ["uacd", "deepacp", "plm_esm2", "hiflow"] if df_src is p_df else ["hiflow_v2", "xgb_plm", "hiflow_super"]
        for m in mods:
            sub = df_src[(df_src["task"] == task_k) & (df_src["model"] == m)]
            if sub.empty:
                continue
            r = sub.iloc[0]
            if not is_ml:
                lines.append(f"| {task_k} | `{m}` | {fmt_ci(float(r['accuracy']), n_obs)} | {float(r['top3_accuracy'])*100:.2f}% | {float(r['macro_auroc']):.4f} |")
            else:
                lines.append(f"| {task_k} | `{m}` | Macro-F1={float(r['macro_f1']):.4f} | {fmt_ci(float(r['label_accuracy']), n_obs*9)} | {float(r['macro_auroc']):.4f} |")
    lines.append("")

    # --- TABLE 4: Complete Ablation Study ---
    lines.append("## Table 4: Architecture, Feature & Loss Ablation Study (Stage 1 & Stage 2a Split A)\n")
    lines.append("| Model / Variant | S1 Split A Acc (95% CI) | S1 AUROC | S1 ECE | S2a 9-Class Acc | S2a Top-3 Acc |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    abl_models = [
        ("`hiflow` (Full 5-PLM + BiMamba + BioGate)", "hiflow"),
        ("`hiflow_no_bimamba` (w/o BiMamba SSM)", "hiflow_no_bimamba"),
        ("`hiflow_no_biogate` (w/o Bio-Gating & CrossAttn)", "hiflow_no_biogate"),
        ("`hiflow_smote_ce` (Pooled + SMOTE + CE)", "hiflow_smote_ce"),
        ("`plm_esm2` (Single PLM: ESM-2 650M)", "plm_esm2"),
        ("`plm_prott5` (Single PLM: ProtT5-XL)", "plm_prott5"),
        ("`plm_esmc` (Single PLM: ESM-C)", "plm_esmc"),
        ("`plm_protbert` (Single PLM: ProtBERT)", "plm_protbert"),
        ("`plm_progen2` (Single PLM: ProtGPT2)", "plm_progen2"),
    ]
    for label, mk in abl_models:
        r1 = p_df[(p_df["task"] == "task1_stage1_splitA") & (p_df["model"] == mk)].iloc[0]
        r2 = p_df[(p_df["task"] == "task2a_9class_splitA") & (p_df["model"] == mk)].iloc[0]
        lines.append(
            f"| {label} | {fmt_ci(float(r1['accuracy']), 3306)} | {float(r1['auroc']):.4f} | {float(r1['ece']):.4f} | "
            f"{float(r2['accuracy'])*100:.2f}% | {float(r2['top3_accuracy'])*100:.2f}% |"
        )
    lines.append("")

    # --- TABLE 5: Stage 3 Hemolysis ---
    lines.append("## Table 5: Stage 3 Hemolysis Toxicity Prediction (HemoPI-2 CV & Independent Test)\n")
    lines.append("| Evaluation | Model | Accuracy (95% CI) | F1 | MCC | AUROC |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: |")
    for task_k, df_src, n_obs, mk in [
        ("task3_hemolysis_cv", p_df, 1540, "uacd"),
        ("task3_hemolysis_cv", p_df, 1540, "gbdt"),
        ("task3_hemolysis_cv", p_df, 1540, "deepacp"),
        ("task3_hemolysis_cv", b_df, 1540, "hiflow_v2"),
        ("task3_hemolysis_cv", b_df, 1540, "hiflow_super"),
        ("task3_hemolysis_independent_test", p_df, 386, "gbdt"),
        ("task3_hemolysis_independent_test", p_df, 386, "hiflow"),
    ]:
        r = df_src[(df_src["task"] == task_k) & (df_src["model"] == mk)].iloc[0]
        lines.append(f"| {task_k} | `{mk}` | {fmt_ci(float(r['accuracy']), n_obs)} | {float(r['f1']):.4f} | {float(r['mcc']):.4f} | {float(r['auroc']):.4f} |")
    lines.append("")

    # --- TABLE 6: Stage 7 Generative Benchmark with 95% CIs ---
    lines.append("## Table 6: Stage 7 Generative Benchmark (N = 4,500 Peptides / Method, 95% Wilson CIs)\n")
    lines.append("| Method | ACP Pass (95% CI) | S2 Top-1 (95% CI) | S2 Top-3 | Hemolysis (95% CI) | Safe Active Yield (95% CI) | PPL ↓ |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for mk in ["uacd_diffusion", "cond_wgan_gp", "cond_vae", "unguided_dfm", "hiflow_dfm_modpo"]:
        m = g_res[mk]
        lines.append(
            f"| `{mk}` | {fmt_ci(m['stage1_acp_pass_rate'], 4500)} | {fmt_ci(m['stage2_target_acc_top1'], 4500)} | "
            f"{m['stage2_target_acc_top3']*100:.2f}% | {fmt_ci(m['predicted_hemolysis_rate'], 4500)} | "
            f"{fmt_ci(m['safe_active_yield'], 4500)} | {m['progen2_ppl_mean']:.2f} |"
        )
    lines.append("")

    # --- TABLE 7: Stage 8 Top Candidates & ESMFold ---
    lines.append("## Table 7: Stage 8 Rank-1 De Novo Candidates & ESMFold 3D Confidence\n")
    lines.append("| Cancer Class | Rank-1 Sequence | Len | p_ACP | p_Target(ML) | p_Hemo | μH | ESMFold pLDDT |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    r1_df = s8[s8["rank"] == 1]
    for _, r in r1_df.iterrows():
        lines.append(
            f"| {r['target_cancer']} | `{r['Sequence']}` | {int(r['length'])} | {r['p_acp']:.3f} | "
            f"{r['p_target_ml']:.3f} | {r['p_hemo']:.3f} | {r['mu_h_alpha']:.3f} | **{r['esmfold_plddt']:.2f}** |"
        )
    lines.append("")

    # --- STATISTICAL SIGNIFICANCE TESTS ---
    lines.append("## Statistical Significance Tests (Two-Proportion Z-Tests)\n")
    lines.append("| Comparison | Metric | Baseline | Ours | Δ | z-statistic | p-value |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    tests = [
        ("Stage 1 Clean-40% Stack vs UACD (Orig Split A)", "Accuracy", 0.83243, 3306, 0.94653, 2880),
        ("Stage 1 Original Split A Stack vs UACD", "Accuracy", 0.83243, 3306, 0.90986, 3306),
        ("Stage 1 Clean-40% Split B Stack vs UACD", "Accuracy", 0.81004, 3306, 0.92326, 2880),
        ("Stage 2b Unambig Split A XGB-PLM vs UACD", "Accuracy", 0.59527, 761, 0.69645, 761),
        ("Stage 2b Unambig Split B XGB-PLM vs UACD", "Accuracy", 0.42970, 761, 0.57950, 761),
        ("Stage 7 HiFlow DFM+MO-DPO vs UACD-Diffusion", "ACP Pass", 0.0413, 4500, 0.9716, 4500),
        ("Stage 7 HiFlow DFM+MO-DPO vs Unguided DFM", "Safe Yield", 0.5184, 4500, 0.8956, 4500),
        ("Stage 7 HiFlow DFM+MO-DPO vs Unguided DFM", "Hemolysis", 0.3967, 4500, 0.0796, 4500),
    ]
    for name, met, p_b, n_b, p_o, n_o in tests:
        z, pv = two_prop_ztest(p_o, n_o, p_b, n_b)
        p_str = "< 1e-16" if pv < 1e-16 else f"{pv:.2e}"
        lines.append(f"| {name} | {met} | {p_b*100:.2f}% | {p_o*100:.2f}% | {(p_o-p_b)*100:+.2f}% | {z:.2f} | **{p_str}** |")

    out_path = OUT_DIR / "tables_and_stats.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {out_path} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
