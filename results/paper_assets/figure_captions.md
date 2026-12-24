# HiFlow-ACP Elsevier Manuscript Figures & Captions (Captions Placed Below Figures)

![Fig 1](figures_v3/fig1_architecture.png)

**Fig. 1.** Overview of the unified **HiFlow-ACP** predictive and generative framework. Stages 1–4 construct homology-audited splits (`Split A`, `Split B` 40%-identity OOD, and `Clean-40%`), extract residue-level embeddings from five foundation PLMs (`ProtBERT`, `ESM-2 650M`, `ProtT5-XL`, `ESM-C`, `ProtGPT2`) alongside 577 global and 16 per-residue biophysical descriptors, and train multi-task predictive oracles (`94.65%` Clean-40% Split A; `90.99%` Original Split A; `69.64%` unambiguous 9-class; `82.12%` independent hemolysis test). Stages 5–8 pre-train a 6-layer DiT/BiMamba Discrete Flow Matching (DFM) generator and align it via Multi-Objective Direct Preference Optimization (MO-DPO) using distilled surrogate rewards, achieving `97.16%` ACP pass rate, `64.18%` Top-1 cancer specificity, `89.56%` safe active yield, and `7.96%` hemolysis, followed by ESMFold 3D structural profiling.

---

![Fig 2](figures_v3/fig2_dataset_audit.png)

**Fig. 2.** Dataset composition, homology-conflict audit, and sequence-length control. **(A)** Stage 1 `Original` ($N=3,306$: 1,122 ACP+, 2,184 non-ACP) vs. `Clean-40%` ($N=2,880$: 1,122 ACP+, 1,758 clean non-ACP) after removing 426 negative AMPs that share $\ge 40\%$ sequence identity with verified ACPs in mixed clusters. **(B)** Stage 2 cancer-type sample counts ($N=1,680$ rows across 1,122 unique ACPs) in canonical descending order. **(C)** Sequence length distributions of Stage 1 ACP+, Stage 1 non-ACP, and Stage 2 peptides; restricting evaluation to the length-matched 10–30 aa overlap zone ($N=1,907$: 1,037 ACP+, 870 non-ACP) yields `91.61%` accuracy (`AUROC = 0.972`), confirming performance is not driven by sequence-length shortcuts.

---

![Fig 3](figures_v3/fig3_predictive_comparison.png)

**Fig. 3.** Predictive benchmark comparison across Stages 1–3 (non-truncated 0% y-axes). **(A)** Stage 1 ACP detection comparing `UACD`, `DeepACP`, `HiFlow (v1)`, and `HiFlow (v4 Stack)` on like-for-like `Original Split A` (`90.99%` vs. `83.24%` UACD), `Clean-40% Split A` (`94.65%`), and `Clean-40% Split B` OOD (`92.33%`). **(B)** Stage 2b Unambiguous 9-class cancer specificity ($N=761$) on Split A (`69.65%`) and Split B OOD (`57.95%`). **(C)** Stage 3 Hemolysis toxicity prediction (`HemoPI-2`), separating 5-fold CV ($N=1,540$, `78.38%` `HiFlow-Super`) from the held-out independent test set ($N=386$, `82.12%` `HiFlow`).

---

![Fig 4](figures_v3/fig4_roc_pr_calibration.png)

**Fig. 4.** Stage 1 discrimination and probability calibration across 5-fold CV. **(A)** Receiver Operating Characteristic (ROC) curves (`v4 Stack` `AUROC = 0.983` on Clean-40% Split A, `0.972` on Clean-40% Split B OOD, `0.960` on Original Split A). **(B)** Precision-Recall curves. **(C)** Reliability / calibration diagram; overall Expected Calibration Error is low (`ECE = 0.0056`–`0.0131`), though Split B exhibits moderate mid-bin variance (`0.35` predicted vs. `0.48` observed; `0.55` vs. `0.39`).

---

![Fig 5](figures_v3/fig5_confusion_matrices.png)

**Fig. 5.** Row-normalized confusion matrices in canonical cancer order. **(A)** Stage 1 `Clean-40%` Split A (`93.65%` 5-fold OOF HGB; `95%` specificity, `91%` sensitivity). **(B)** Stage 2b Unambiguous 9-class cancer specificity (`HiFlow+`, `68.07%` accuracy, $N=761$), showing strong diagonal recall on Breast (`0.77`), Leukemia (`0.80`), Cervical (`0.71`), and Histiocytic (`0.80`), with expected confusion between Lung/Gastric and lower recall on Hepatocellular (`0.44`).

---

![Fig 6](figures_v3/fig8_generative_modpo.png)

**Fig. 6.** Stage 7 generative benchmark across 5 methods ($N=4,500$ peptides per method, 500 per cancer class). **(A)** Comparison of thresholded ACP pass rate, Stage 2 cancer Top-1 accuracy, Safe Active Yield (`97.16%` ACP pass $\times (1 - 7.96\%\text{ hemolysis}) = 89.56\%$), and thresholded hemolysis rate (`p_Hemo >= 0.5`). Note: `uacd_diffusion` (`4.13%` ACP pass) reflects unaligned continuous Gaussian decoding. **(B)** Per-cancer oracle probability profile for `HiFlow-DFM-MODPO` (mean `p_ACP`, mean multi-label `p_Target`, and mean `p_Hemo` $\approx 17.3\%$; Hepatocellular is the hardest target with `p_Target ~ 55%` and `p_Hemo ~ 32%`). **(C)** ProtGPT2 perplexity vs. Safe Active Yield with Internal Diversity (`Div`) and Uniqueness (`Uniq`) annotated; oracle-scored and ProtGPT2-based metrics are partially coupled to the training backbone.

---

![Fig 7](figures_v3/fig9_structural_validation.png)

**Fig. 7.** Stage 8 biophysical and ESMFold 3D structural profiling of top `HiFlow-DFM-MODPO` candidates. **(A)** ESMFold pLDDT scores for Rank 1 and Rank 2 candidates per cancer class ($n=18$ folded structures; up to `94.13` pLDDT; 4 structures fall below `70`: Gastric rank 2, Hepatocellular rank 2, and Leukemia ranks 1–2). On short peptides, high pLDDT primarily reflects $\alpha$-helical propensity rather than direct anticancer activity. **(B)** $\alpha$-helical hydrophobic moment ($\mu_H$) vs. net charge at pH 7.4 across the top 3 candidates per class ($n=27$), highlighting two extreme poly-K cationic outliers (`+29.5` charge) produced by low-perplexity/high-`p_ACP` reward exploitation. **(C)** Mean Chou-Fasman secondary structure propensities ($n=27$) plotted as grouped (non-additive) bars.

---

## Supplementary Figures

![Fig S1](figures_v3/fig6_moe_gating_heatmap.png)

**Fig. S1.** Residue-level 5-PLM Mixture-of-Experts (MoE) gating weights across `ProtBERT`, `ESM-2`, `ProtT5`, `ESM-C`, and `ProtGPT2` (`progen2`), showing balanced multi-PLM utilization (`0.14–0.27`, centered near uniform `0.20`).

---

![Fig S2](figures_v3/fig7_tsne_latent.png)

**Fig. S2.** Two-dimensional t-SNE projections. **(A)** Stage 1 `Clean-40%` biophysical feature space (`1,122` ACP+ vs. `1,758` clean non-ACP), showing peripheral clustering alongside central overlap. **(B)** Amino-acid composition t-SNE of unique real Stage 2 ACPs (`1,122`) vs. `HiFlow-DFM-MODPO` generated candidates (`800`), illustrating partial mode coverage in MO-DPO-aligned regions.
