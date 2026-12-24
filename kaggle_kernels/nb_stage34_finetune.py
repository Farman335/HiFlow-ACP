"""Generator for Kernel 5 (Fine-Tune + Stack): End-to-End Fine-Tuned PLMs (ESM-2 650M LoRA, ESM-2 150M, ProtBERT) + Pure-577 & PLM GBDTs."""

from __future__ import annotations

from pathlib import Path

from .nb_utils import write_kaggle_notebook


def build_stage34_finetune_notebook(project_root: Path) -> None:
    cells = [
        (
            "markdown",
            "# HiFlow-ACP v3: End-to-End Fine-Tuned PLMs + Multi-Modal Stacking\n"
            "Fine-tunes `esm2_t33_650M` (LoRA), `esm2_t30_150M` (full/top-layers), and `prot_bert_bfd` (top-layers) "
            "with biophysical `g577` gated fusion, and stacks them with pure-`g577` & PLM-pooled GBDTs (XGB, LGB, CatBoost, HGB).",
        ),
        (
            "code",
            r'''
import copy
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset

def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

log("=== HiFlow-ACP v3 End-to-End PLM Fine-Tuning Starting ===")
subprocess.run(["nvidia-smi"], check=False)
assert torch.cuda.is_available(), "CUDA GPU is required!"
DEVICE = torch.device("cuda")
torch.manual_seed(42)
np.random.seed(42)

for pkg, mod in [("peft", "peft"), ("xgboost", "xgboost"), ("lightgbm", "lightgbm"), ("catboost", "catboost")]:
    try:
        __import__(mod)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModel, AutoTokenizer

input_root = Path("/kaggle/input")
ws_hits = list(input_root.rglob("unique_sequences.csv"))
plm_hits = list(input_root.rglob("plm_manifest.json"))
assert ws_hits and plm_hits, "Required datasets not found under /kaggle/input"

PROC_DIR = ws_hits[0].parent
PLM_DIR = plm_hits[0].parent
SRC_PARENT = PROC_DIR.parent
for p in [PROC_DIR, SRC_PARENT, SRC_PARENT / "src"]:
    if (p / "hiflow_acp").exists() or (p / "src" / "hiflow_acp").exists():
        sys_p = str(p / "src") if (p / "src" / "hiflow_acp").exists() else str(p)
        if sys_p not in sys.path:
            sys.path.insert(0, sys_p)

from hiflow_acp.metrics import compute_binary_metrics
from hiflow_acp.models import ModelEMA

OUT_DIR = Path("/kaggle/working")
s1_df = pd.read_csv(PROC_DIR / "stage1_splits.csv")
BIO_G577 = np.load(PROC_DIR / "bio_global_577.npy")
SEQ_MASK = np.load(PROC_DIR / "seq_mask.npy")
log(f"Loaded Stage 1: N={len(s1_df)}, Pos={(s1_df['Binary_Label']==1).sum()}, Neg={(s1_df['Binary_Label']==0).sum()}")
''',
        ),
        (
            "code",
            r'''
# Preload 5 frozen PLMs for fast SVD + GBDT_PLM features
manifest = json.loads((PLM_DIR / "plm_manifest.json").read_text(encoding="utf-8"))
PLM_ORDER = ["protbert", "esm2", "prott5", "esmc", "progen2"]
mask_t = torch.from_numpy(SEQ_MASK).float().unsqueeze(-1)
denom = mask_t.sum(dim=1).clamp(min=1.0)

PLM_POOLS = []
for name in PLM_ORDER:
    arr = torch.from_numpy(np.load(PLM_DIR / manifest["models"][name]["file"])).float()
    mean_p = (arr * mask_t).sum(dim=1) / denom
    max_p = arr.masked_fill(mask_t < 0.5, -1e4).max(dim=1).values
    PLM_POOLS.append(torch.cat([mean_p, max_p], dim=1).numpy().astype(np.float32))
    del arr
log("Precomputed 5-PLM [mean, max] pools.")


def fit_g577_scaler(tr_sidx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    g = BIO_G577[tr_sidx]
    return g.mean(axis=0).astype(np.float32), np.maximum(g.std(axis=0), 1e-5).astype(np.float32)


def get_g577(sidx: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((BIO_G577[sidx] - mean) / std).astype(np.float32)
''',
        ),
        (
            "code",
            r'''
# End-to-End Fine-Tuned PLM + G577 Gated Fusion Classifier
class FineTunedPLMFusion(nn.Module):
    def __init__(self, backbone: nn.Module, hidden_dim: int, g577_dim: int = 577, dropout: float = 0.25) -> None:
        super().__init__()
        self.backbone = backbone
        self.attn_pool = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.Tanh(),
            nn.Linear(hidden_dim // 4, 1),
        )
        self.bio_proj = nn.Sequential(
            nn.LayerNorm(g577_dim),
            nn.Dropout(dropout),
            nn.Linear(g577_dim, 128),
            nn.GELU(),
        )
        in_d = hidden_dim * 2 + 128
        self.head = nn.Sequential(
            nn.LayerNorm(in_d),
            nn.Dropout(dropout),
            nn.Linear(in_d, 256),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, 1),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, g577: torch.Tensor) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        # Exclude [CLS]/[BOS] & padding via attention_mask
        m = attention_mask.float().unsqueeze(-1)
        mean_p = (out * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        w = self.attn_pool(out).masked_fill(m < 0.5, -1e4)
        alpha = torch.softmax(w, dim=1)
        attn_p = (out * alpha).sum(dim=1)
        bio_h = self.bio_proj(g577)
        joint = torch.cat([mean_p, attn_p, bio_h], dim=-1)
        return self.head(joint).squeeze(-1)


def tokenize_sequences(seqs: list[str], model_id: str, is_protbert: bool = False, max_len: int = 60) -> tuple[torch.Tensor, torch.Tensor]:
    tok = AutoTokenizer.from_pretrained(model_id)
    proc_seqs = [" ".join(list(s)) for s in seqs] if is_protbert else seqs
    enc = tok(proc_seqs, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"]


def train_finetuned_plm_cv(
    model_name: str,
    model_id: str,
    df: pd.DataFrame,
    split_col: str,
    group_col: str | None,
    use_lora: bool = False,
    unfreeze_last_n: int = 6,
    is_protbert: bool = False,
    epochs: int = 8,
    batch_size: int = 16,
    lr_backbone: float = 3e-5,
    lr_head: float = 3e-4,
) -> np.ndarray:
    log(f"--- Fine-tuning {model_name} ({model_id}) on {split_col} ---")
    seqs = df["Sequence"].tolist()
    all_ids, all_mask = tokenize_sequences(seqs, model_id, is_protbert=is_protbert, max_len=60)
    y_all = df["Binary_Label"].to_numpy().astype(np.float32)
    sidx_all = df["seq_idx"].to_numpy()
    folds = df[split_col].to_numpy()

    oof = np.zeros(len(df), dtype=np.float32)

    for f in range(5):
        t0 = time.perf_counter()
        te_mask = folds == f
        tr_all_idx = np.where(~te_mask)[0]
        te_idx = np.where(te_mask)[0]

        # Internal 15% val split for early stopping
        df_tr_sub = df.iloc[tr_all_idx].reset_index(drop=True)
        if group_col is not None:
            sp = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=42 + f)
            tr_sub, va_sub = next(sp.split(df_tr_sub, df_tr_sub["Binary_Label"], df_tr_sub[group_col]))
        else:
            sp = StratifiedKFold(n_splits=6, shuffle=True, random_state=42 + f)
            tr_sub, va_sub = next(sp.split(df_tr_sub, df_tr_sub["Binary_Label"]))

        tr_idx = tr_all_idx[tr_sub]
        va_idx = tr_all_idx[va_sub]

        mean_g, std_g = fit_g577_scaler(sidx_all[tr_idx])
        g_tr = torch.from_numpy(get_g577(sidx_all[tr_idx], mean_g, std_g))
        g_va = torch.from_numpy(get_g577(sidx_all[va_idx], mean_g, std_g))
        g_te = torch.from_numpy(get_g577(sidx_all[te_idx], mean_g, std_g))

        backbone = AutoModel.from_pretrained(model_id)
        hidden_dim = backbone.config.hidden_size
        if use_lora:
            lcfg = LoraConfig(
                r=16, lora_alpha=32, lora_dropout=0.1,
                target_modules=["query", "key", "value", "dense"],
                bias="none",
            )
            backbone = get_peft_model(backbone, lcfg)
        else:
            # Freeze bottom layers, unfreeze last N transformer layers
            for p in backbone.parameters():
                p.requires_grad = False
            enc_layers = backbone.encoder.layer
            for layer in enc_layers[-unfreeze_last_n:]:
                for p in layer.parameters():
                    p.requires_grad = True
            if hasattr(backbone, "pooler") and backbone.pooler is not None:
                for p in backbone.pooler.parameters():
                    p.requires_grad = True

        model = FineTunedPLMFusion(backbone, hidden_dim, g577_dim=577, dropout=0.25).to(DEVICE)
        ema = ModelEMA(model, decay=0.99)

        bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
        hd_params = list(model.attn_pool.parameters()) + list(model.bio_proj.parameters()) + list(model.head.parameters())
        opt = torch.optim.AdamW([
            {"params": bb_params, "lr": lr_backbone},
            {"params": hd_params, "lr": lr_head},
        ], weight_decay=1e-2)

        tr_ds = TensorDataset(all_ids[tr_idx], all_mask[tr_idx], g_tr, torch.from_numpy(y_all[tr_idx]))
        tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
        total_steps = epochs * len(tr_dl)
        warmup = max(1, int(0.1 * total_steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda st: float(st + 1) / warmup if st < warmup else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(1, total_steps - warmup)))),
        )
        scaler = torch.amp.GradScaler("cuda")
        crit = nn.BCEWithLogitsLoss()

        best_auc, best_st = -1.0, copy.deepcopy(ema.shadow.state_dict())
        for ep in range(epochs):
            model.train()
            for b_ids, b_m, b_g, b_y in tr_dl:
                b_ids, b_m, b_g, b_y = b_ids.to(DEVICE), b_m.to(DEVICE), b_g.to(DEVICE), b_y.to(DEVICE)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(b_ids, b_m, b_g)
                    loss = crit(logits.float(), b_y * 0.94 + 0.03)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                ema.update(model)

            ema.shadow.eval()
            va_preds = []
            with torch.no_grad():
                for s in range(0, len(va_idx), 64):
                    b_ids = all_ids[va_idx[s:s+64]].to(DEVICE)
                    b_m = all_mask[va_idx[s:s+64]].to(DEVICE)
                    b_g = g_va[s:s+64].to(DEVICE)
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        va_preds.append(torch.sigmoid(ema.shadow(b_ids, b_m, b_g)).float().cpu().numpy())
            vp = np.concatenate(va_preds)
            auc = roc_auc_score(y_all[va_idx], vp)
            if auc > best_auc:
                best_auc = auc
                best_st = copy.deepcopy(ema.shadow.state_dict())

        ema.shadow.load_state_dict(best_st)
        ema.shadow.eval()
        te_preds = []
        with torch.no_grad():
            for s in range(0, len(te_idx), 64):
                b_ids = all_ids[te_idx[s:s+64]].to(DEVICE)
                b_m = all_mask[te_idx[s:s+64]].to(DEVICE)
                b_g = g_te[s:s+64].to(DEVICE)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    te_preds.append(torch.sigmoid(ema.shadow(b_ids, b_m, b_g)).float().cpu().numpy())
        oof[te_idx] = np.concatenate(te_preds)
        f_acc = accuracy_score(y_all[te_idx], (oof[te_idx] >= 0.5).astype(int))
        f_auc = roc_auc_score(y_all[te_idx], oof[te_idx])
        log(f"  [{model_name} | Fold {f+1}/5] Acc={f_acc:.4f} | AUROC={f_auc:.4f} ({time.perf_counter()-t0:.1f}s)")
        del model, backbone, ema, opt
        torch.cuda.empty_cache()

    m_all = compute_binary_metrics(y_all, oof)
    log(f"=== {model_name} OOF: Acc={m_all['accuracy']:.5f} | AUROC={m_all['auroc']:.5f} | MCC={m_all['mcc']:.5f} ===")
    return oof
''',
        ),
        (
            "code",
            r'''
# Pure-577 & PLM-SVD GBDT Suite (XGB + LGB + CatBoost + HGB) with 5-fold inner bagging per outer fold
def run_gbdt_suite_cv(df: pd.DataFrame, split_col: str, group_col: str | None) -> dict[str, np.ndarray]:
    log(f"--- Running GBDT Suite on {split_col} ---")
    y_all = df["Binary_Label"].to_numpy()
    sidx_all = df["seq_idx"].to_numpy()
    folds = df[split_col].to_numpy()
    names = ["xgb_577", "lgb_577", "cat_577", "hgb_577", "xgb_plm", "lgb_plm", "cat_plm"]
    oofs = {n: np.zeros(len(df), dtype=np.float32) for n in names}

    for f in range(5):
        te_mask = folds == f
        tr_all_idx = np.where(~te_mask)[0]
        te_idx = np.where(te_mask)[0]
        df_tr = df.iloc[tr_all_idx].reset_index(drop=True)

        if group_col is not None:
            sp = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42 + f)
            inner = list(sp.split(df_tr, df_tr["Binary_Label"], df_tr[group_col]))
        else:
            sp = StratifiedKFold(n_splits=5, shuffle=True, random_state=42 + f)
            inner = list(sp.split(df_tr, df_tr["Binary_Label"]))

        for tr_sub, va_sub in inner:
            tr_i, va_i = tr_all_idx[tr_sub], tr_all_idx[va_sub]
            tr_s, va_s, te_s = sidx_all[tr_i], sidx_all[va_i], sidx_all[te_idx]
            mg, sg = fit_g577_scaler(tr_s)
            x577_tr, x577_va, x577_te = get_g577(tr_s, mg, sg), get_g577(va_s, mg, sg), get_g577(te_s, mg, sg)
            y_tr, y_va = y_all[tr_i], y_all[va_i]

            # Pure 577 models
            xm = xgb.XGBClassifier(n_estimators=1000, max_depth=5, learning_rate=0.03, subsample=0.8, colsample_bytree=0.7, reg_alpha=0.3, reg_lambda=1.5, tree_method="hist", device="cuda", eval_metric="logloss", early_stopping_rounds=60, random_state=42)
            xm.fit(x577_tr, y_tr, eval_set=[(x577_va, y_va)], verbose=False)
            oofs["xgb_577"][te_idx] += xm.predict_proba(x577_te)[:, 1] / 5.0

            lm = lgb.LGBMClassifier(n_estimators=1000, num_leaves=31, learning_rate=0.03, subsample=0.8, colsample_bytree=0.7, reg_alpha=0.3, reg_lambda=1.5, n_jobs=-1, random_state=42, verbose=-1)
            lm.fit(x577_tr, y_tr, eval_set=[(x577_va, y_va)], callbacks=[lgb.early_stopping(60, verbose=False)])
            oofs["lgb_577"][te_idx] += lm.predict_proba(x577_te)[:, 1] / 5.0

            cm = CatBoostClassifier(iterations=1200, depth=6, learning_rate=0.04, l2_leaf_reg=4.0, task_type="GPU", random_seed=42, verbose=0)
            cm.fit(x577_tr, y_tr, eval_set=(x577_va, y_va), early_stopping_rounds=60, verbose=False)
            oofs["cat_577"][te_idx] += cm.predict_proba(x577_te)[:, 1] / 5.0

            hm = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.03, max_leaf_nodes=31, early_stopping=True, random_state=42)
            hm.fit(x577_tr, y_tr)
            oofs["hgb_577"][te_idx] += hm.predict_proba(x577_te)[:, 1] / 5.0

            # PLM-SVD + 577 models
            tr_p, va_p, te_p = [x577_tr], [x577_va], [x577_te]
            for pool in PLM_POOLS:
                svd = TruncatedSVD(n_components=48, random_state=42)
                tr_p.append(svd.fit_transform(pool[tr_s]))
                va_p.append(svd.transform(pool[va_s]))
                te_p.append(svd.transform(pool[te_s]))
            xp_tr, xp_va, xp_te = np.concatenate(tr_p, axis=1), np.concatenate(va_p, axis=1), np.concatenate(te_p, axis=1)

            xm2 = xgb.XGBClassifier(n_estimators=1000, max_depth=5, learning_rate=0.03, subsample=0.8, colsample_bytree=0.5, reg_alpha=0.5, reg_lambda=2.0, tree_method="hist", device="cuda", eval_metric="logloss", early_stopping_rounds=60, random_state=42)
            xm2.fit(xp_tr, y_tr, eval_set=[(xp_va, y_va)], verbose=False)
            oofs["xgb_plm"][te_idx] += xm2.predict_proba(xp_te)[:, 1] / 5.0

            lm2 = lgb.LGBMClassifier(n_estimators=1000, num_leaves=31, learning_rate=0.03, subsample=0.8, colsample_bytree=0.5, reg_alpha=0.5, reg_lambda=2.0, n_jobs=-1, random_state=42, verbose=-1)
            lm2.fit(xp_tr, y_tr, eval_set=[(xp_va, y_va)], callbacks=[lgb.early_stopping(60, verbose=False)])
            oofs["lgb_plm"][te_idx] += lm2.predict_proba(xp_te)[:, 1] / 5.0

            cm2 = CatBoostClassifier(iterations=1200, depth=6, learning_rate=0.04, l2_leaf_reg=5.0, task_type="GPU", random_seed=42, verbose=0)
            cm2.fit(xp_tr, y_tr, eval_set=(xp_va, y_va), early_stopping_rounds=60, verbose=False)
            oofs["cat_plm"][te_idx] += cm2.predict_proba(xp_te)[:, 1] / 5.0

    for n in names:
        m = compute_binary_metrics(y_all, oofs[n])
        log(f"  [{n}] Acc={m['accuracy']:.5f} | AUROC={m['auroc']:.5f}")
    return oofs
''',
        ),
        (
            "code",
            r'''
# Run Split A (primary) and Split B (40%-identity OOD)
results_ft = {}
for split_name, split_col, group_col in [
    ("task1_stage1_splitA", "split_a_fold", None),
    ("task1_stage1_splitB", "split_b_fold", "cluster_id"),
]:
    y_all = s1_df["Binary_Label"].to_numpy()
    folds = s1_df[split_col].to_numpy()
    all_oofs = run_gbdt_suite_cv(s1_df, split_col, group_col)

    all_oofs["esm2_150m_ft"] = train_finetuned_plm_cv(
        "esm2_150m_ft", "facebook/esm2_t30_150M_UR50D", s1_df, split_col, group_col,
        use_lora=False, unfreeze_last_n=10, epochs=10, batch_size=16, lr_backbone=3e-5, lr_head=3e-4,
    )
    all_oofs["protbert_ft"] = train_finetuned_plm_cv(
        "protbert_ft", "Rostlab/prot_bert_bfd", s1_df, split_col, group_col,
        use_lora=False, unfreeze_last_n=8, is_protbert=True, epochs=10, batch_size=16, lr_backbone=2e-5, lr_head=3e-4,
    )
    all_oofs["esm2_650m_lora"] = train_finetuned_plm_cv(
        "esm2_650m_lora", "facebook/esm2_t33_650M_UR50D", s1_df, split_col, group_col,
        use_lora=True, epochs=10, batch_size=16, lr_backbone=2e-4, lr_head=3e-4,
    )

    # Leak-free out-of-fold LogisticRegression stacker on logit-transformed probabilities
    keys = sorted(all_oofs.keys())
    X_stack = np.column_stack([np.log(np.clip(all_oofs[k], 1e-4, 1 - 1e-4) / (1 - np.clip(all_oofs[k], 1e-4, 1 - 1e-4))) for k in keys])
    oof_stack = np.zeros(len(s1_df), dtype=np.float32)
    for f in range(5):
        te, tr = folds == f, folds != f
        meta = LogisticRegression(C=0.2, max_iter=1000)
        meta.fit(X_stack[tr], y_all[tr])
        oof_stack[te] = meta.predict_proba(X_stack[te])[:, 1]
    all_oofs["hiflow_v3_stack"] = oof_stack

    # Also simple top-diverse average (best GBDT + best PLM_FT)
    all_oofs["hiflow_v3_blend"] = 0.5 * (0.5 * all_oofs["lgb_577"] + 0.5 * all_oofs["cat_577"]) + 0.5 * (0.4 * all_oofs["esm2_650m_lora"] + 0.3 * all_oofs["esm2_150m_ft"] + 0.3 * all_oofs["protbert_ft"])

    np.savez(OUT_DIR / f"{split_name}_oofs.npz", **{k: v for k, v in all_oofs.items()})
    results_ft[split_name] = {k: compute_binary_metrics(y_all, v) for k, v in all_oofs.items()}
    log(f"=== {split_name} FINAL TABLE ===")
    for k, m in results_ft[split_name].items():
        log(f"  {k:18s} | Acc={m['accuracy']:.5f} | F1={m['f1']:.5f} | AUROC={m['auroc']:.5f} | MCC={m['mcc']:.5f}")

(OUT_DIR / "finetune_results.json").write_text(json.dumps(results_ft, indent=2), encoding="utf-8")
log("=== HiFlow-ACP v3 Fine-Tuning Pipeline Complete ===")
''',
        ),
    ]

    write_kaggle_notebook(
        out_dir=project_root / "kaggle_kernels" / "stage34_finetune",
        slug="hiflow-acp-stage34-finetune",
        title="HiFlow ACP Stage34 Finetune",
        nb_filename="hiflow_stage34_finetune.ipynb",
        cells=cells,
        dataset_sources=["zahrrrrreee/hiflow-acp-workspace"],
        kernel_sources=["zahrrrrreee/hiflow-acp-stage2-plm"],
        enable_gpu=True,
        enable_internet=True,
    )


if __name__ == "__main__":
    build_stage34_finetune_notebook(Path(__file__).resolve().parents[1])
