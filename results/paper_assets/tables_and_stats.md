# HiFlow-ACP: Statistical Results, 95% Confidence Intervals, Ablations & 7 Elsevier Tables

## Table 1: Dataset Composition, 40%-Identity Clustering & Leak-Free Splits

| Dataset / Split | Total N | Positive / Active | Negative / Details | Ceiling / Leakage Check |
| :--- | :---: | :---: | :---: | :--- |
| Stage 1 Original (`stage1_splits.csv`) | 3306 | 1122 | 2184 | 161 mixed 40%-ID clusters (991 seqs) |
| Stage 1 `Clean-40%` (Conflict-Free) | 2,880 | 1,122 | 1,758 | 0 mixed-cluster conflicts (426 AMPs removed) |
| Stage 2 Single-Label (`stage2_single_splits.csv`) | 1680 | 1122 unique | 9 cancer classes | Bayes ceiling = 67.68% |
| Stage 2 Unambiguous (`stage2_unambiguous_splits.csv`) | 761 | 761 | 9 cancer classes | 100% single-label unique sequences |
| Stage 2 Multi-Label (`stage2_multilabel_splits.csv`) | 1122 | 361 multi-label | 9 binary targets | Full multi-target coverage |
| Stage 3 Hemolysis (`HemoPI-2`) | 1926 | 5-fold CV (1540) | Ind. Test (386) | Zero Split-B cluster leakage: True |

## Table 2: Stage 1 Binary ACP Detection with 95% Confidence Intervals

| Benchmark | Model | Accuracy (95% CI) | F1 | MCC | AUROC | PR-AUC | ECE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Original Split A (N=3,306) | `uacd` | 83.24% [81.93%, 84.48%] | 0.7583 | 0.6305 | 0.8945 | 0.8092 | 0.0242 |
| Original Split A (N=3,306) | `deepacp` | 86.90% [85.71%, 88.01%] | 0.8146 | 0.7149 | 0.9250 | 0.8573 | 0.0165 |
| Original Split A (N=3,306) | `hiflow` | 87.51% [86.34%, 88.59%] | 0.8224 | 0.7273 | 0.9377 | 0.8872 | 0.0100 |
| Original Split A (N=3,306) | `hiflow_v4_stack` | 90.99% [89.96%, 91.92%] | 0.8653 | 0.7978 | 0.9604 | 0.9322 | 0.0131 |
| Original Split B (N=3,306) | `uacd` | 81.00% [79.63%, 82.30%] | 0.7231 | 0.5786 | 0.8708 | 0.7812 | 0.0338 |
| Original Split B (N=3,306) | `hiflow_super` | 88.99% [87.88%, 90.01%] | 0.8316 | 0.7512 | 0.9325 | 0.8940 | 0.0139 |
| Clean-40% Split A (N=2,880) | `hiflow_v4` | 93.40% [92.44%, 94.25%] | 0.9156 | 0.8615 | 0.9763 | 0.9650 | 0.0092 |
| Clean-40% Split A (N=2,880) | `lgb_plm` | 94.03% [93.10%, 94.84%] | 0.9227 | 0.8741 | 0.9805 | 0.9733 | 0.0070 |
| Clean-40% Split A (N=2,880) | `hiflow_v4_stack` | 94.65% [93.77%, 95.42%] | 0.9310 | 0.8874 | 0.9833 | 0.9771 | 0.0056 |
| Clean-40% Split B (N=2,880) | `hiflow_v4` | 90.59% [89.47%, 91.60%] | 0.8802 | 0.8028 | 0.9595 | 0.9375 | 0.0109 |
| Clean-40% Split B (N=2,880) | `hiflow_v4_stack` | 92.33% [91.30%, 93.24%] | 0.9009 | 0.8384 | 0.9717 | 0.9553 | 0.0081 |

## Table 3: Stage 2 Cancer-Type Specificity (Unambiguous 9-Class & Multi-Label)

| Task | Model | Accuracy / Macro-F1 (95% CI) | Top-3 Acc / Label Acc | AUROC |
| :--- | :--- | :---: | :---: | :---: |
| task2b_unambiguous_splitA | `uacd` | 59.53% [56.00%, 62.96%] | 81.87% | 0.8725 |
| task2b_unambiguous_splitA | `deepacp` | 59.00% [55.47%, 62.44%] | 86.07% | 0.8988 |
| task2b_unambiguous_splitA | `plm_esm2` | 62.02% [58.52%, 65.40%] | 85.68% | 0.9102 |
| task2b_unambiguous_splitA | `hiflow` | 65.18% [61.72%, 68.48%] | 85.41% | 0.9121 |
| task2b_unambiguous_splitA | `hiflow_v2` | 68.73% [65.34%, 71.92%] | 88.83% | 0.9412 |
| task2b_unambiguous_splitA | `xgb_plm` | 69.64% [66.29%, 72.81%] | 90.80% | 0.9411 |
| task2b_unambiguous_splitA | `hiflow_super` | 69.51% [66.15%, 72.68%] | 90.80% | 0.9401 |
| task2b_unambiguous_splitB | `uacd` | 42.97% [39.50%, 46.51%] | 71.75% | 0.8312 |
| task2b_unambiguous_splitB | `deepacp` | 45.73% [42.22%, 49.28%] | 74.11% | 0.8327 |
| task2b_unambiguous_splitB | `plm_esm2` | 47.96% [44.43%, 51.51%] | 75.82% | 0.8560 |
| task2b_unambiguous_splitB | `hiflow` | 52.43% [48.88%, 55.96%] | 80.29% | 0.8631 |
| task2b_unambiguous_splitB | `hiflow_v2` | 55.72% [52.17%, 59.21%] | 83.05% | 0.8909 |
| task2b_unambiguous_splitB | `xgb_plm` | 57.95% [54.41%, 61.41%] | 84.36% | 0.8876 |
| task2b_unambiguous_splitB | `hiflow_super` | 55.06% [51.51%, 58.56%] | 84.23% | 0.8726 |
| task2b_multilabel_splitA | `hiflow_v2` | Macro-F1=0.7268 | 91.94% [91.39%, 92.45%] | 0.9253 |
| task2b_multilabel_splitA | `xgb_plm` | Macro-F1=0.5997 | 91.07% [90.50%, 91.61%] | 0.9198 |
| task2b_multilabel_splitA | `hiflow_super` | Macro-F1=0.6812 | 92.25% [91.71%, 92.75%] | 0.9218 |
| task2b_multilabel_splitB | `hiflow_v2` | Macro-F1=0.6339 | 88.27% [87.62%, 88.88%] | 0.8833 |
| task2b_multilabel_splitB | `xgb_plm` | Macro-F1=0.4904 | 88.67% [88.04%, 89.27%] | 0.8794 |
| task2b_multilabel_splitB | `hiflow_super` | Macro-F1=0.5474 | 89.31% [88.70%, 89.90%] | 0.8817 |

## Table 4: Architecture, Feature & Loss Ablation Study (Stage 1 & Stage 2a Split A)

| Model / Variant | S1 Split A Acc (95% CI) | S1 AUROC | S1 ECE | S2a 9-Class Acc | S2a Top-3 Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `hiflow` (Full 5-PLM + BiMamba + BioGate) | 87.51% [86.34%, 88.59%] | 0.9377 | 0.0100 | 36.25% | 82.68% |
| `hiflow_no_bimamba` (w/o BiMamba SSM) | 87.20% [86.02%, 88.30%] | 0.9350 | 0.0100 | 37.62% | 80.59% |
| `hiflow_no_biogate` (w/o Bio-Gating & CrossAttn) | 87.11% [85.93%, 88.21%] | 0.9340 | 0.0152 | 34.41% | 83.16% |
| `hiflow_smote_ce` (Pooled + SMOTE + CE) | 88.23% [87.09%, 89.29%] | 0.9369 | 0.0788 | 36.96% | 83.81% |
| `plm_esm2` (Single PLM: ESM-2 650M) | 86.27% [85.05%, 87.40%] | 0.9276 | 0.0107 | 35.95% | 80.36% |
| `plm_prott5` (Single PLM: ProtT5-XL) | 86.15% [84.93%, 87.28%] | 0.9258 | 0.0129 | 36.91% | 80.71% |
| `plm_esmc` (Single PLM: ESM-C) | 85.97% [84.74%, 87.11%] | 0.9264 | 0.0121 | 36.84% | 79.29% |
| `plm_protbert` (Single PLM: ProtBERT) | 85.57% [84.33%, 86.73%] | 0.9221 | 0.0093 | 33.81% | 77.56% |
| `plm_progen2` (Single PLM: ProtGPT2) | 84.12% [82.83%, 85.33%] | 0.9102 | 0.0166 | 33.75% | 76.79% |

## Table 5: Stage 3 Hemolysis Toxicity Prediction (HemoPI-2 CV & Independent Test)

| Evaluation | Model | Accuracy (95% CI) | F1 | MCC | AUROC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| task3_hemolysis_cv | `uacd` | 70.97% [68.66%, 73.19%] | 0.6859 | 0.4161 | 0.7630 |
| task3_hemolysis_cv | `gbdt` | 75.33% [73.11%, 77.41%] | 0.7286 | 0.5028 | 0.8260 |
| task3_hemolysis_cv | `deepacp` | 76.04% [73.84%, 78.10%] | 0.7418 | 0.5183 | 0.8219 |
| task3_hemolysis_cv | `hiflow_v2` | 77.66% [75.51%, 79.67%] | 0.7543 | 0.5499 | 0.8567 |
| task3_hemolysis_cv | `hiflow_super` | 78.38% [76.25%, 80.36%] | 0.7657 | 0.5649 | 0.8560 |
| task3_hemolysis_independent_test | `gbdt` | 79.53% [75.23%, 83.26%] | 0.7736 | 0.5877 | 0.8703 |
| task3_hemolysis_independent_test | `hiflow` | 82.12% [77.99%, 85.62%] | 0.8034 | 0.6401 | 0.8968 |

## Table 6: Stage 7 Generative Benchmark (N = 4,500 Peptides / Method, 95% Wilson CIs)

| Method | ACP Pass (95% CI) | S2 Top-1 (95% CI) | S2 Top-3 | Hemolysis (95% CI) | Safe Active Yield (95% CI) | PPL ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `uacd_diffusion` | 4.13% [3.59%, 4.75%] | 14.16% [13.17%, 15.21%] | 38.71% | 32.31% [30.96%, 33.69%] | 2.71% [2.27%, 3.23%] | 987.11 |
| `cond_wgan_gp` | 62.29% [60.86%, 63.70%] | 31.11% [29.77%, 32.48%] | 68.31% | 56.89% [55.44%, 58.33%] | 26.69% [25.42%, 28.00%] | 678.73 |
| `cond_vae` | 77.56% [76.32%, 78.76%] | 31.13% [29.79%, 32.50%] | 68.33% | 44.51% [43.06%, 45.97%] | 43.89% [42.45%, 45.34%] | 688.33 |
| `unguided_dfm` | 86.24% [85.20%, 87.22%] | 24.29% [23.06%, 25.56%] | 58.56% | 39.67% [38.25%, 41.11%] | 51.84% [50.38%, 53.30%] | 723.29 |
| `hiflow_dfm_modpo` | 97.16% [96.63%, 97.61%] | 64.18% [62.77%, 65.57%] | 88.00% | 7.96% [7.20%, 8.79%] | 89.56% [88.63%, 90.42%] | 414.01 |

## Table 7: Stage 8 Rank-1 De Novo Candidates & ESMFold 3D Confidence

| Cancer Class | Rank-1 Sequence | Len | p_ACP | p_Target(ML) | p_Hemo | μH | ESMFold pLDDT |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Gastric Adenocarcinoma | `MAAALPASVLLLWCLATTAVAALPVEENHV` | 30 | 0.979 | 0.978 | 0.099 | 0.188 | **74.37** |
| Breast Adenocarcinoma | `KLLKKILKKIL` | 11 | 0.967 | 0.983 | 0.028 | 0.826 | **87.36** |
| Cervical Carcinoma | `KAKKKKKKKKKKKKKKKKKKKKKKKKKKKKK` | 31 | 0.946 | 0.880 | 0.054 | 0.217 | **93.84** |
| Colon Adenocarcinoma | `GMWSKLLKKILK` | 12 | 0.988 | 0.977 | 0.040 | 0.761 | **85.75** |
| Hepatocellular Carcinoma | `FKKKLKNFKKTLWNW` | 15 | 0.958 | 0.941 | 0.176 | 0.627 | **82.40** |
| Histiocytic Lymphoma | `KKKKKKKKKKKKKIKKKKKKKKKKKKKKKKK` | 31 | 0.974 | 0.981 | 0.037 | 0.293 | **94.06** |
| Leukemia | `RRWWRIKWW` | 9 | 0.960 | 0.980 | 0.056 | 0.498 | **68.56** |
| Lung Adenocarcinoma | `MSGRGGAASGSGRPPAAGPAAAGPAAPSLP` | 30 | 0.950 | 0.966 | 0.078 | 0.248 | **81.17** |
| Prostate Adenocarcinoma | `KKLKKAFKKAKKAKKKLKKAL` | 21 | 0.961 | 0.952 | 0.092 | 0.749 | **93.76** |

## Statistical Significance Tests (Two-Proportion Z-Tests)

| Comparison | Metric | Baseline | Ours | Δ | z-statistic | p-value |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Stage 1 Clean-40% Stack vs UACD (Orig Split A) | Accuracy | 83.24% | 94.65% | +11.41% | 14.06 | **< 1e-16** |
| Stage 1 Original Split A Stack vs UACD | Accuracy | 83.24% | 90.99% | +7.74% | 9.40 | **< 1e-16** |
| Stage 1 Clean-40% Split B Stack vs UACD | Accuracy | 81.00% | 92.33% | +11.32% | 12.91 | **< 1e-16** |
| Stage 2b Unambig Split A XGB-PLM vs UACD | Accuracy | 59.53% | 69.64% | +10.12% | 4.13 | **3.68e-05** |
| Stage 2b Unambig Split B XGB-PLM vs UACD | Accuracy | 42.97% | 57.95% | +14.98% | 5.84 | **5.08e-09** |
| Stage 7 HiFlow DFM+MO-DPO vs UACD-Diffusion | ACP Pass | 4.13% | 97.16% | +93.03% | 88.26 | **< 1e-16** |
| Stage 7 HiFlow DFM+MO-DPO vs Unguided DFM | Safe Yield | 51.84% | 89.56% | +37.72% | 39.31 | **< 1e-16** |
| Stage 7 HiFlow DFM+MO-DPO vs Unguided DFM | Hemolysis | 39.67% | 7.96% | -31.71% | -35.31 | **< 1e-16** |