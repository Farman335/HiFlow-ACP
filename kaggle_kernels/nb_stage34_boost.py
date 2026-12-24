"""Generator for Kernel 4 (Boost): High-Accuracy Multi-PLM Stacking & HiFlow-v2 Predictive Pipeline."""

from __future__ import annotations

from pathlib import Path

from .nb_utils import write_kaggle_notebook


def build_stage34_boost_notebook(project_root: Path) -> None:
    cells = [
        (
            "markdown",
            "# HiFlow-ACP v2 Boost: Multi-PLM + BiMamba + GBDT Stacking Pipeline\n"
            "Leak-free 5-fold outer x 5-fold inner CV stacking across:\n"
            "- `hiflow_v2` (d_model=384, 4-layer BiMamba+CrossAttn, label-smoothed BCE / SupCon)\n"
            "- `plm_fusion_mlp` (ResNet-MLP with Mixup on full 5-PLM [mean, max, std] + g577)\n"
            "- `ridge_plm` (L2-regularized LogisticRegression on L2-norm 5-PLM + g577)\n"
            "- `xgb_plm`, `lgb_plm`, `cat_plm` (on g577 + fold-strict SVD 5-PLM [mean, max, std, N/C-term])\n"
            "- `hiflow_super` (Level-2 LogisticRegression stacker + inner-OOF threshold calibration)",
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler

def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)

log("=== HiFlow-ACP v2 Boost Pipeline Starting ===")
subprocess.run(["nvidia-smi"], check=False)
assert torch.cuda.is_available(), "CUDA GPU is required!"
DEVICE = torch.device("cuda")
torch.manual_seed(42)
np.random.seed(42)

for pkg, mod_name in [("xgboost", "xgboost"), ("lightgbm", "lightgbm"), ("catboost", "catboost")]:
    try:
        __import__(mod_name)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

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

from hiflow_acp import CANCER_TYPES
from hiflow_acp.metrics import compute_binary_metrics, compute_multiclass_metrics, compute_multilabel_metrics
from hiflow_acp.models import (
    HiFlowACPModel,
    LogitAdjustedFocalLoss,
    ModelEMA,
    MultiLabelLogitAdjustedFocalLoss,
    SupervisedPrototypeContrastiveLoss,
    TemperatureScaler,
)

OUT_DIR = Path("/kaggle/working")
log(f"PROC_DIR={PROC_DIR} | PLM_DIR={PLM_DIR}")
''',
        ),
        (
            "code",
            r'''
# Preload 5-PLM float16 tensors into CPU RAM & precompute sequence-level pooling bank
manifest = json.loads((PLM_DIR / "plm_manifest.json").read_text(encoding="utf-8"))
PLM_ORDER = ["protbert", "esm2", "prott5", "esmc", "progen2"]
PLM_TENSORS_FP16 = []
for name in PLM_ORDER:
    arr = np.load(PLM_DIR / manifest["models"][name]["file"])
    PLM_TENSORS_FP16.append(torch.from_numpy(arr))
    log(f"  Preloaded {name}: {tuple(arr.shape)}")
PLM_DIMS = [int(t.shape[2]) for t in PLM_TENSORS_FP16]

df_unique = pd.read_csv(PROC_DIR / "unique_sequences.csv")
BIO_RES = np.load(PROC_DIR / "bio_residue.npy")
SEQ_MASK = np.load(PROC_DIR / "seq_mask.npy")
BIO_G577 = np.load(PROC_DIR / "bio_global_577.npy")

s1_df = pd.read_csv(PROC_DIR / "stage1_splits.csv")
unamb_df = pd.read_csv(PROC_DIR / "stage2_unambiguous_splits.csv")
ml_df = pd.read_csv(PROC_DIR / "stage2_multilabel_splits.csv")
hm_df = pd.read_csv(PROC_DIR / "hemolysis_splits.csv")

# Precompute deterministic per-sequence PLM summary pools (no label info, purely sequence-level)
# For each PLM: mean, max, std, first-3 mean (N-term), last-3 mean (C-term)
N_SEQ = len(df_unique)
mask_t = torch.from_numpy(SEQ_MASK).float()  # (N, L)
lengths = mask_t.sum(dim=1).clamp(min=1.0).long()

PLM_POOLS_PER_MODEL = []  # list of (N, 5*D) float32 arrays
PLM_MEANMAX_LIST = []     # list of L2-normalized (N, 2*D) float32 arrays

for p_idx, p_fp16 in enumerate(PLM_TENSORS_FP16):
    t0 = time.perf_counter()
    x = p_fp16.float()
    m = mask_t.unsqueeze(-1)
    denom = m.sum(dim=1).clamp(min=1.0)
    mean_p = (x * m).sum(dim=1) / denom
    x_masked_max = x.masked_fill(m < 0.5, -1e4)
    max_p = x_masked_max.max(dim=1).values
    var_p = (((x - mean_p.unsqueeze(1)) ** 2) * m).sum(dim=1) / denom
    std_p = torch.sqrt(var_p.clamp(min=1e-6))

    # N-term (first 3) and C-term (last 3) valid residues
    nterm = torch.zeros_like(mean_p)
    cterm = torch.zeros_like(mean_p)
    for i in range(N_SEQ):
        L_i = int(lengths[i].item())
        k = min(3, L_i)
        nterm[i] = x[i, :k].mean(dim=0)
        cterm[i] = x[i, L_i - k : L_i].mean(dim=0)

    full_5 = torch.cat([mean_p, max_p, std_p, nterm, cterm], dim=1).numpy().astype(np.float32)
    PLM_POOLS_PER_MODEL.append(full_5)

    mm = torch.cat([F.normalize(mean_p, dim=-1), F.normalize(max_p, dim=-1)], dim=1).numpy().astype(np.float32)
    PLM_MEANMAX_LIST.append(mm)
    log(f"  Pooled {PLM_ORDER[p_idx]} ({time.perf_counter() - t0:.1f}s)")

FULL_PLM_MEANMAX = np.concatenate(PLM_MEANMAX_LIST, axis=1).astype(np.float32)
log(f"FULL_PLM_MEANMAX shape: {FULL_PLM_MEANMAX.shape}")
''',
        ),
        (
            "code",
            r'''
# Helper functions: fold-strict scalers, SVD compression, and neural models
def fit_fold_scalers(train_sidx: np.ndarray) -> dict[str, np.ndarray]:
    res = BIO_RES[train_sidx]
    msk = SEQ_MASK[train_sidx] > 0.5
    valid_res = res[msk]
    res_mean = valid_res.mean(axis=0).astype(np.float32)
    res_std = np.maximum(valid_res.std(axis=0), 1e-5).astype(np.float32)

    g577 = BIO_G577[train_sidx]
    g577_mean = g577.mean(axis=0).astype(np.float32)
    g577_std = np.maximum(g577.std(axis=0), 1e-5).astype(np.float32)
    return {
        "res_mean": res_mean, "res_std": res_std,
        "g577_mean": g577_mean, "g577_std": g577_std,
    }


def gather_seq_tensors(sidx: np.ndarray, scalers: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    br = ((BIO_RES[sidx] - scalers["res_mean"]) / scalers["res_std"]).astype(np.float32)
    br = br * SEQ_MASK[sidx][..., None].astype(np.float32)
    g577 = ((BIO_G577[sidx] - scalers["g577_mean"]) / scalers["g577_std"]).astype(np.float32)
    return {
        "sidx": torch.from_numpy(sidx.astype(np.int64)),
        "bio_res": torch.from_numpy(br),
        "mask": torch.from_numpy(SEQ_MASK[sidx].astype(np.float32)),
        "g577": torch.from_numpy(g577),
    }


def build_fold_tabular_features(
    tr_sidx: np.ndarray,
    va_sidx: np.ndarray,
    te_sidx: np.ndarray,
    scalers: dict[str, np.ndarray],
    n_comp: int = 96,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit TruncatedSVD strictly on tr_sidx per PLM, combine with standardized g577."""
    tr_parts = [((BIO_G577[tr_sidx] - scalers["g577_mean"]) / scalers["g577_std"]).astype(np.float32)]
    va_parts = [((BIO_G577[va_sidx] - scalers["g577_mean"]) / scalers["g577_std"]).astype(np.float32)]
    te_parts = [((BIO_G577[te_sidx] - scalers["g577_mean"]) / scalers["g577_std"]).astype(np.float32)]

    for pool_arr in PLM_POOLS_PER_MODEL:
        k = min(n_comp, len(tr_sidx) - 2, pool_arr.shape[1] - 1)
        svd = TruncatedSVD(n_components=k, random_state=42)
        tr_p = svd.fit_transform(pool_arr[tr_sidx]).astype(np.float32)
        va_p = svd.transform(pool_arr[va_sidx]).astype(np.float32)
        te_p = svd.transform(pool_arr[te_sidx]).astype(np.float32)
        tr_parts.append(tr_p)
        va_parts.append(va_p)
        te_parts.append(te_p)

    return np.concatenate(tr_parts, axis=1), np.concatenate(va_parts, axis=1), np.concatenate(te_parts, axis=1)


class PLMFusionResMLP(nn.Module):
    """Residual Gated MLP over full 5-PLM [mean, max] + g577 features."""

    def __init__(self, in_dim: int, num_outputs: int, hidden: int = 512, dropout: float = 0.35) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout * 0.5),
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
        )
        self.block1 = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden, hidden),
        )
        self.block2 = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden, hidden),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, num_outputs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = h + self.block1(h)
        h = h + self.block2(h)
        return self.head(h)


def logits_to_probs(logits: torch.Tensor, task: str) -> np.ndarray:
    if task == "multiclass":
        return torch.softmax(logits, dim=-1).cpu().numpy()
    return torch.sigmoid(logits).cpu().numpy()
''',
        ),
        (
            "code",
            r'''
# Training routines for hiflow_v2, plm_fusion_mlp, ridge_plm, and GBDTs (XGB + LGB + CAT)
@torch.no_grad()
def eval_hiflow(model: nn.Module, tensors: dict[str, torch.Tensor], batch_size: int = 64) -> torch.Tensor:
    model.eval()
    n = len(tensors["sidx"])
    outs = []
    for s in range(0, n, batch_size):
        b_sidx = tensors["sidx"][s : s + batch_size]
        m = tensors["mask"][s : s + batch_size].to(DEVICE, non_blocking=True)
        br = tensors["bio_res"][s : s + batch_size].to(DEVICE, non_blocking=True)
        g577 = tensors["g577"][s : s + batch_size].to(DEVICE, non_blocking=True)
        plms = [p[b_sidx].to(DEVICE, non_blocking=True) for p in PLM_TENSORS_FP16]
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits, _ = model(plms, br, m, g577)
        outs.append(logits.float().cpu())
    return torch.cat(outs, dim=0)


def train_hiflow_v2_fold(
    task: str,
    num_outputs: int,
    tr_t: dict[str, torch.Tensor],
    y_tr: np.ndarray,
    va_t: dict[str, torch.Tensor],
    y_va: np.ndarray,
    te_t: dict[str, torch.Tensor],
    epochs: int = 55,
    batch_size: int = 32,
    lr: float = 3e-4,
    patience: int = 12,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    model = HiFlowACPModel(
        PLM_DIMS, num_outputs, task=task, d_model=384, num_bimamba_layers=4,
        dropout=0.25, use_bimamba=True, use_bio_gating=True, use_global_branch=True,
    ).to(DEVICE)
    ema = ModelEMA(model, decay=0.995)

    supcon = None
    if task == "multiclass":
        counts = np.bincount(y_tr, minlength=num_outputs).astype(np.float32)
        priors = torch.from_numpy(np.maximum(counts, 1.0) / counts.sum())
        criterion = LogitAdjustedFocalLoss(priors, gamma=1.5, tau=0.8).to(DEVICE)
        supcon = SupervisedPrototypeContrastiveLoss(num_outputs, 768, temperature=0.1).to(DEVICE)
    elif task == "binary":
        # No aggressive pos_weight skew — keeps probabilities calibrated & maximizes accuracy
        criterion = nn.BCEWithLogitsLoss()
    else:
        pos_p = torch.from_numpy(np.clip(y_tr.mean(axis=0), 0.02, 0.98))
        criterion = MultiLabelLogitAdjustedFocalLoss(pos_p, gamma=1.5, tau=0.5).to(DEVICE)

    params = list(model.parameters()) + (list(supcon.parameters()) if supcon is not None else [])
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1.5e-2)
    n_tr = len(y_tr)
    steps_per_ep = max(1, math.ceil(n_tr / batch_size))
    total_steps = epochs * steps_per_ep
    warmup_steps = max(1, int(0.06 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(1e-6 / lr, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler_amp = torch.amp.GradScaler("cuda")
    y_tr_t = torch.from_numpy(y_tr)

    best_score = -1.0
    best_state = copy.deepcopy(ema.shadow.state_dict())
    no_imp = 0

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr)
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            b_sidx = tr_t["sidx"][idx]
            m = tr_t["mask"][idx].to(DEVICE, non_blocking=True)
            br = tr_t["bio_res"][idx].to(DEVICE, non_blocking=True)
            g577 = tr_t["g577"][idx].to(DEVICE, non_blocking=True)
            yb = y_tr_t[idx].to(DEVICE, non_blocking=True)
            plms = [p[b_sidx].to(DEVICE, non_blocking=True) for p in PLM_TENSORS_FP16]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits, aux = model(plms, br, m, g577)
                if task == "multiclass":
                    loss = criterion(logits.float(), yb.long())
                    if supcon is not None:
                        loss = loss + 0.15 * supcon(aux["features"].float(), yb.long())
                elif task == "binary":
                    # Label smoothing 0.03
                    yb_sm = yb.float().reshape(-1) * 0.94 + 0.03
                    loss = criterion(logits.float().reshape(-1), yb_sm)
                else:
                    loss = criterion(logits.float(), yb.float())

            scaler_amp.scale(loss).backward()
            scaler_amp.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler_amp.step(optimizer)
            scaler_amp.update()
            scheduler.step()
            ema.update(model)

        va_logits = eval_hiflow(ema.shadow, va_t)
        va_probs = logits_to_probs(va_logits, task)
        if task == "multiclass":
            sc = f1_score(y_va, np.argmax(va_probs, axis=1), average="macro", zero_division=0)
        elif task == "binary":
            sc = roc_auc_score(y_va, va_probs.reshape(-1))
        else:
            sc = f1_score(y_va, (va_probs >= 0.5).astype(int), average="macro", zero_division=0)

        if sc > best_score:
            best_score = sc
            best_state = copy.deepcopy(ema.shadow.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    ema.shadow.load_state_dict(best_state)
    va_logits = eval_hiflow(ema.shadow, va_t)
    te_logits = eval_hiflow(ema.shadow, te_t)
    t_sc = TemperatureScaler(task=task)
    t_sc.fit(va_logits.clone(), torch.from_numpy(y_va))
    with torch.no_grad():
        return {
            "val_probs": logits_to_probs(t_sc(va_logits), task),
            "test_probs": logits_to_probs(t_sc(te_logits), task),
        }


def train_plm_fusion_mlp_fold(
    task: str,
    num_outputs: int,
    tr_sidx: np.ndarray,
    y_tr: np.ndarray,
    va_sidx: np.ndarray,
    y_va: np.ndarray,
    te_sidx: np.ndarray,
    scalers: dict[str, np.ndarray],
    epochs: int = 55,
    batch_size: int = 64,
    lr: float = 4e-4,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    def make_x(sidx: np.ndarray) -> torch.Tensor:
        g = ((BIO_G577[sidx] - scalers["g577_mean"]) / scalers["g577_std"]).astype(np.float32)
        return torch.from_numpy(np.concatenate([FULL_PLM_MEANMAX[sidx], g], axis=1))

    x_tr = make_x(tr_sidx)
    x_va = make_x(va_sidx).to(DEVICE)
    x_te = make_x(te_sidx).to(DEVICE)

    model = PLMFusionResMLP(x_tr.shape[1], num_outputs, hidden=512, dropout=0.35).to(DEVICE)
    ema = ModelEMA(model, decay=0.99)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    if task == "multiclass":
        counts = np.bincount(y_tr, minlength=num_outputs).astype(np.float32)
        priors = torch.from_numpy(np.maximum(counts, 1.0) / counts.sum())
        crit = LogitAdjustedFocalLoss(priors, gamma=1.5, tau=0.8).to(DEVICE)
    elif task == "binary":
        crit = nn.BCEWithLogitsLoss()
    else:
        pos_p = torch.from_numpy(np.clip(y_tr.mean(axis=0), 0.02, 0.98))
        crit = MultiLabelLogitAdjustedFocalLoss(pos_p, gamma=1.5, tau=0.5).to(DEVICE)

    yt = torch.from_numpy(y_tr)
    best_sc, best_st, no_imp = -1.0, copy.deepcopy(ema.shadow.state_dict()), 0

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(x_tr))
        for s in range(0, len(x_tr), batch_size):
            idx = perm[s : s + batch_size]
            xb = x_tr[idx].to(DEVICE)
            yb = yt[idx].to(DEVICE)
            opt.zero_grad()
            if task == "binary" and np.random.rand() < 0.5:
                lam = float(np.random.beta(0.3, 0.3))
                p2 = torch.randperm(len(xb), device=DEVICE)
                xb_m = lam * xb + (1.0 - lam) * xb[p2]
                yb_m = lam * yb.float().reshape(-1) + (1.0 - lam) * yb[p2].float().reshape(-1)
                yb_m = yb_m * 0.94 + 0.03
                loss = crit(model(xb_m).reshape(-1), yb_m)
            else:
                out = model(xb)
                if task == "multiclass":
                    loss = crit(out, yb.long())
                elif task == "binary":
                    loss = crit(out.reshape(-1), yb.float().reshape(-1) * 0.94 + 0.03)
                else:
                    loss = crit(out, yb.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model)
        sched.step()

        ema.shadow.eval()
        with torch.no_grad():
            vp = logits_to_probs(ema.shadow(x_va), task)
        if task == "multiclass":
            sc = f1_score(y_va, np.argmax(vp, axis=1), average="macro", zero_division=0)
        elif task == "binary":
            sc = roc_auc_score(y_va, vp.reshape(-1))
        else:
            sc = f1_score(y_va, (vp >= 0.5).astype(int), average="macro", zero_division=0)
        if sc > best_sc:
            best_sc = sc
            best_st = copy.deepcopy(ema.shadow.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= 12:
                break

    ema.shadow.load_state_dict(best_st)
    ema.shadow.eval()
    with torch.no_grad():
        va_l = ema.shadow(x_va).cpu()
        te_l = ema.shadow(x_te).cpu()
    t_sc = TemperatureScaler(task=task)
    t_sc.fit(va_l.clone(), torch.from_numpy(y_va))
    with torch.no_grad():
        return {"val_probs": logits_to_probs(t_sc(va_l), task), "test_probs": logits_to_probs(t_sc(te_l), task)}


def train_ridge_plm_fold(
    task: str,
    num_outputs: int,
    tr_sidx: np.ndarray,
    y_tr: np.ndarray,
    va_sidx: np.ndarray,
    y_va: np.ndarray,
    te_sidx: np.ndarray,
    scalers: dict[str, np.ndarray],
) -> dict:
    def make_x(sidx: np.ndarray) -> np.ndarray:
        g = ((BIO_G577[sidx] - scalers["g577_mean"]) / scalers["g577_std"]).astype(np.float32) * 0.1
        return np.concatenate([FULL_PLM_MEANMAX[sidx], g], axis=1)

    x_tr, x_va, x_te = make_x(tr_sidx), make_x(va_sidx), make_x(te_sidx)
    if task == "binary":
        best_c, best_sc, best_m = 1.0, -1.0, None
        for c in [0.05, 0.2, 0.5, 1.0, 2.0, 5.0]:
            clf = LogisticRegression(C=c, max_iter=1000, solver="lbfgs")
            clf.fit(x_tr, y_tr)
            vp = clf.predict_proba(x_va)[:, 1]
            sc = roc_auc_score(y_va, vp)
            if sc > best_sc:
                best_sc, best_c, best_m = sc, c, clf
        return {
            "val_probs": best_m.predict_proba(x_va)[:, 1].reshape(-1, 1).astype(np.float32),
            "test_probs": best_m.predict_proba(x_te)[:, 1].reshape(-1, 1).astype(np.float32),
        }
    elif task == "multiclass":
        le = LabelEncoder()
        y_tr_e = le.fit_transform(y_tr)
        best_sc, best_m = -1.0, None
        for c in [0.1, 0.5, 1.0, 3.0]:
            clf = LogisticRegression(C=c, max_iter=1000, solver="lbfgs")
            clf.fit(x_tr, y_tr_e)
            p_v = clf.predict_proba(x_va)
            va_full = np.zeros((len(x_va), num_outputs), dtype=np.float32)
            for ci, cls_id in enumerate(le.classes_):
                va_full[:, int(cls_id)] = p_v[:, ci]
            sc = f1_score(y_va, np.argmax(va_full, axis=1), average="macro", zero_division=0)
            if sc > best_sc:
                best_sc, best_m = sc, clf
        p_va = best_m.predict_proba(x_va)
        p_te = best_m.predict_proba(x_te)
        va_full = np.zeros((len(x_va), num_outputs), dtype=np.float32)
        te_full = np.zeros((len(x_te), num_outputs), dtype=np.float32)
        for ci, cls_id in enumerate(le.classes_):
            va_full[:, int(cls_id)] = p_va[:, ci]
            te_full[:, int(cls_id)] = p_te[:, ci]
        return {"val_probs": va_full, "test_probs": te_full}
    else:
        va_cols, te_cols = [], []
        for c in range(num_outputs):
            clf = LogisticRegression(C=1.0, max_iter=1000)
            clf.fit(x_tr, y_tr[:, c])
            va_cols.append(clf.predict_proba(x_va)[:, 1])
            te_cols.append(clf.predict_proba(x_te)[:, 1])
        return {
            "val_probs": np.stack(va_cols, axis=1).astype(np.float32),
            "test_probs": np.stack(te_cols, axis=1).astype(np.float32),
        }


def train_gbdts_plm_fold(
    task: str,
    num_outputs: int,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
) -> dict[str, dict]:
    if task == "binary":
        xm = xgb.XGBClassifier(
            n_estimators=800, max_depth=5, learning_rate=0.03, subsample=0.8,
            colsample_bytree=0.5, reg_alpha=0.5, reg_lambda=2.0,
            tree_method="hist", device="cuda", eval_metric="logloss",
            early_stopping_rounds=50, random_state=42,
        )
        xm.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], verbose=False)

        lm = lgb.LGBMClassifier(
            n_estimators=800, num_leaves=31, learning_rate=0.03, subsample=0.8,
            colsample_bytree=0.5, reg_alpha=0.5, reg_lambda=2.0,
            n_jobs=-1, random_state=42, verbose=-1,
        )
        lm.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], callbacks=[lgb.early_stopping(50, verbose=False)])

        cm = CatBoostClassifier(
            iterations=1000, depth=6, learning_rate=0.04, l2_leaf_reg=5.0,
            task_type="GPU", random_seed=42, verbose=0,
        )
        cm.fit(x_tr, y_tr, eval_set=(x_va, y_va), early_stopping_rounds=50, verbose=False)

        return {
            "xgb_plm": {"val_probs": xm.predict_proba(x_va)[:, 1].reshape(-1, 1).astype(np.float32), "test_probs": xm.predict_proba(x_te)[:, 1].reshape(-1, 1).astype(np.float32)},
            "lgb_plm": {"val_probs": lm.predict_proba(x_va)[:, 1].reshape(-1, 1).astype(np.float32), "test_probs": lm.predict_proba(x_te)[:, 1].reshape(-1, 1).astype(np.float32)},
            "cat_plm": {"val_probs": cm.predict_proba(x_va)[:, 1].reshape(-1, 1).astype(np.float32), "test_probs": cm.predict_proba(x_te)[:, 1].reshape(-1, 1).astype(np.float32)},
        }
    elif task == "multiclass":
        le = LabelEncoder()
        y_tr_e = le.fit_transform(y_tr)
        n_seen = len(le.classes_)
        # Filter va to seen classes for early stopping
        va_seen_mask = np.isin(y_va, le.classes_)
        y_va_e = le.transform(y_va[va_seen_mask]) if va_seen_mask.any() else y_tr_e[:1]
        x_va_e = x_va[va_seen_mask] if va_seen_mask.any() else x_tr[:1]

        xm = xgb.XGBClassifier(
            n_estimators=600, max_depth=5, learning_rate=0.04, subsample=0.8,
            colsample_bytree=0.5, reg_alpha=0.5, reg_lambda=2.0,
            tree_method="hist", device="cuda", num_class=n_seen, eval_metric="mlogloss",
            early_stopping_rounds=40, random_state=42,
        )
        xm.fit(x_tr, y_tr_e, eval_set=[(x_va_e, y_va_e)], verbose=False)

        lm = lgb.LGBMClassifier(
            n_estimators=600, num_leaves=31, learning_rate=0.04, subsample=0.8,
            colsample_bytree=0.5, reg_alpha=0.5, reg_lambda=2.0,
            n_jobs=-1, random_state=42, verbose=-1,
        )
        lm.fit(x_tr, y_tr_e, eval_set=[(x_va_e, y_va_e)], callbacks=[lgb.early_stopping(40, verbose=False)])

        cm = CatBoostClassifier(
            iterations=800, depth=6, learning_rate=0.05, l2_leaf_reg=5.0,
            task_type="GPU", random_seed=42, verbose=0,
        )
        cm.fit(x_tr, y_tr_e, eval_set=(x_va_e, y_va_e), early_stopping_rounds=40, verbose=False)

        out = {}
        for mname, mdl in [("xgb_plm", xm), ("lgb_plm", lm), ("cat_plm", cm)]:
            pv = mdl.predict_proba(x_va)
            pt = mdl.predict_proba(x_te)
            va_full = np.zeros((len(x_va), num_outputs), dtype=np.float32)
            te_full = np.zeros((len(x_te), num_outputs), dtype=np.float32)
            for ci, cls_id in enumerate(le.classes_):
                va_full[:, int(cls_id)] = pv[:, ci]
                te_full[:, int(cls_id)] = pt[:, ci]
            out[mname] = {"val_probs": va_full, "test_probs": te_full}
        return out
    else:
        out = {m: {"val_probs": [], "test_probs": []} for m in ["xgb_plm", "lgb_plm", "cat_plm"]}
        for c in range(num_outputs):
            yt_c, yv_c = y_tr[:, c], y_va[:, c]
            xm = xgb.XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.5, tree_method="hist", device="cuda", eval_metric="logloss", early_stopping_rounds=30, random_state=42+c)
            xm.fit(x_tr, yt_c, eval_set=[(x_va, yv_c)], verbose=False)
            lm = lgb.LGBMClassifier(n_estimators=400, num_leaves=23, learning_rate=0.04, subsample=0.8, colsample_bytree=0.5, n_jobs=-1, random_state=42+c, verbose=-1)
            lm.fit(x_tr, yt_c, eval_set=[(x_va, yv_c)], callbacks=[lgb.early_stopping(30, verbose=False)])
            cm = CatBoostClassifier(iterations=600, depth=5, learning_rate=0.05, task_type="GPU", random_seed=42+c, verbose=0)
            cm.fit(x_tr, yt_c, eval_set=(x_va, yv_c), early_stopping_rounds=30, verbose=False)
            for mname, mdl in [("xgb_plm", xm), ("lgb_plm", lm), ("cat_plm", cm)]:
                out[mname]["val_probs"].append(mdl.predict_proba(x_va)[:, 1])
                out[mname]["test_probs"].append(mdl.predict_proba(x_te)[:, 1])
        for mname in out:
            out[mname]["val_probs"] = np.stack(out[mname]["val_probs"], axis=1).astype(np.float32)
            out[mname]["test_probs"] = np.stack(out[mname]["test_probs"], axis=1).astype(np.float32)
        return out
''',
        ),
        (
            "code",
            r'''
# Leak-free 5-fold outer x 5-fold inner CV runner with Level-2 stacking
BASE_MODELS = ["hiflow_v2", "plm_fusion_mlp", "ridge_plm", "xgb_plm", "lgb_plm", "cat_plm"]
results_boost = {"tasks": {}}

def evaluate_predictions(task: str, y_true: np.ndarray, probs: np.ndarray) -> dict:
    if task == "binary":
        return compute_binary_metrics(y_true, probs.reshape(-1))
    elif task == "multiclass":
        return compute_multiclass_metrics(y_true, probs, class_names=CANCER_TYPES)
    return compute_multilabel_metrics(y_true, probs, class_names=CANCER_TYPES)


def run_boost_task(
    task_name: str,
    df: pd.DataFrame,
    task_type: str,
    label_cols: str | list[str],
    split_col: str,
    group_col: str | None,
    num_outputs: int,
    n_inner: int = 5,
) -> dict:
    log(f"--- Starting {task_name} ({split_col}, N={len(df)}, inner={n_inner}) ---")
    strat_col = label_cols if isinstance(label_cols, str) else "primary_label"
    oof_outer = {m: np.zeros((len(df), num_outputs), dtype=np.float32) for m in BASE_MODELS + ["hiflow_super"]}

    for f in range(5):
        t_f0 = time.perf_counter()
        te_mask = (df[split_col].to_numpy() == f)
        tr_all_mask = ~te_mask
        df_tr_all = df.iloc[tr_all_mask].reset_index(drop=True)
        te_df = df.iloc[te_mask]
        te_sidx = te_df["seq_idx"].to_numpy()
        y_tr_all = df_tr_all[label_cols].to_numpy()

        # Inner CV splitter strictly inside outer training fold
        if group_col is not None and group_col in df_tr_all.columns:
            splitter = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=42 + f)
            inner_splits = list(splitter.split(df_tr_all, df_tr_all[strat_col], df_tr_all[group_col]))
        else:
            splitter = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=42 + f)
            inner_splits = list(splitter.split(df_tr_all, df_tr_all[strat_col]))

        inner_oof = {m: np.zeros((len(df_tr_all), num_outputs), dtype=np.float32) for m in BASE_MODELS}
        te_fold_sum = {m: np.zeros((len(te_df), num_outputs), dtype=np.float32) for m in BASE_MODELS}

        for inf_i, (tr_idx, va_idx) in enumerate(inner_splits):
            tr_sidx = df_tr_all.iloc[tr_idx]["seq_idx"].to_numpy()
            va_sidx = df_tr_all.iloc[va_idx]["seq_idx"].to_numpy()
            y_tr = y_tr_all[tr_idx]
            y_va = y_tr_all[va_idx]

            scalers = fit_fold_scalers(tr_sidx)
            tr_t = gather_seq_tensors(tr_sidx, scalers)
            va_t = gather_seq_tensors(va_sidx, scalers)
            te_t = gather_seq_tensors(te_sidx, scalers)

            # 1. HiFlow v2
            r_hf = train_hiflow_v2_fold(task_type, num_outputs, tr_t, y_tr, va_t, y_va, te_t, seed=42 + f * 10 + inf_i)
            inner_oof["hiflow_v2"][va_idx] = r_hf["val_probs"]
            te_fold_sum["hiflow_v2"] += r_hf["test_probs"] / n_inner

            # 2. PLM Fusion ResMLP
            r_mlp = train_plm_fusion_mlp_fold(task_type, num_outputs, tr_sidx, y_tr, va_sidx, y_va, te_sidx, scalers, seed=142 + f * 10 + inf_i)
            inner_oof["plm_fusion_mlp"][va_idx] = r_mlp["val_probs"]
            te_fold_sum["plm_fusion_mlp"] += r_mlp["test_probs"] / n_inner

            # 3. Ridge PLM
            r_rd = train_ridge_plm_fold(task_type, num_outputs, tr_sidx, y_tr, va_sidx, y_va, te_sidx, scalers)
            inner_oof["ridge_plm"][va_idx] = r_rd["val_probs"]
            te_fold_sum["ridge_plm"] += r_rd["test_probs"] / n_inner

            # 4. GBDTs (XGB, LGB, CAT) on g577 + fold-strict SVD 5-PLM pools
            x_tr_tab, x_va_tab, x_te_tab = build_fold_tabular_features(tr_sidx, va_sidx, te_sidx, scalers, n_comp=96)
            r_gb = train_gbdts_plm_fold(task_type, num_outputs, x_tr_tab, y_tr, x_va_tab, y_va, x_te_tab)
            for mname in ["xgb_plm", "lgb_plm", "cat_plm"]:
                inner_oof[mname][va_idx] = r_gb[mname]["val_probs"]
                te_fold_sum[mname] += r_gb[mname]["test_probs"] / n_inner

        for m in BASE_MODELS:
            oof_outer[m][te_mask] = te_fold_sum[m]

        # Level-2 Stacking Meta-Learner strictly fitted on inner_oof
        if task_type == "binary":
            X_meta_tr = np.hstack([inner_oof[m] for m in BASE_MODELS])
            X_meta_te = np.hstack([te_fold_sum[m] for m in BASE_MODELS])
            meta = LogisticRegression(C=0.5, max_iter=1000)
            meta.fit(X_meta_tr, y_tr_all)
            p_meta_tr = meta.predict_proba(X_meta_tr)[:, 1]
            p_meta_te = meta.predict_proba(X_meta_te)[:, 1]
            # Tune optimal decision threshold on inner_oof, then shift probabilities so 0.5 corresponds to best_thr
            best_thr, best_acc = 0.5, -1.0
            for thr in np.linspace(0.35, 0.65, 61):
                acc_t = accuracy_score(y_tr_all, (p_meta_tr >= thr).astype(int))
                if acc_t > best_acc:
                    best_acc, best_thr = acc_t, float(thr)
            # Shift probabilities smoothly around 0.5 so standard >=0.5 evaluation uses best_thr
            p_cal_te = np.clip(p_meta_te - best_thr + 0.5, 0.0, 1.0).reshape(-1, 1)
            oof_outer["hiflow_super"][te_mask] = p_cal_te.astype(np.float32)
        elif task_type == "multiclass":
            X_meta_tr = np.hstack([inner_oof[m] for m in BASE_MODELS])
            X_meta_te = np.hstack([te_fold_sum[m] for m in BASE_MODELS])
            meta = LogisticRegression(C=0.5, max_iter=1000)
            meta.fit(X_meta_tr, y_tr_all)
            p_meta_te = meta.predict_proba(X_meta_te)
            te_full = np.zeros((len(te_df), num_outputs), dtype=np.float32)
            for ci, cls_id in enumerate(meta.classes_):
                te_full[:, int(cls_id)] = p_meta_te[:, ci]
            oof_outer["hiflow_super"][te_mask] = te_full
        else:
            te_cols = []
            for c in range(num_outputs):
                X_meta_tr = np.column_stack([inner_oof[m][:, c] for m in BASE_MODELS])
                X_meta_te = np.column_stack([te_fold_sum[m][:, c] for m in BASE_MODELS])
                meta = LogisticRegression(C=0.5, max_iter=1000)
                meta.fit(X_meta_tr, y_tr_all[:, c])
                te_cols.append(meta.predict_proba(X_meta_te)[:, 1])
            oof_outer["hiflow_super"][te_mask] = np.stack(te_cols, axis=1).astype(np.float32)

        y_te_fold = te_df[label_cols].to_numpy()
        k_m = "accuracy" if task_type != "multilabel" else "macro_auroc"
        m_sup = evaluate_predictions(task_type, y_te_fold, oof_outer["hiflow_super"][te_mask])
        m_hf2 = evaluate_predictions(task_type, y_te_fold, oof_outer["hiflow_v2"][te_mask])
        m_cat = evaluate_predictions(task_type, y_te_fold, oof_outer["cat_plm"][te_mask])
        log(f"  [{task_name} | Fold {f+1}/5] Super={m_sup[k_m]:.4f} | HiFlowV2={m_hf2[k_m]:.4f} | CatPLM={m_cat[k_m]:.4f} ({time.perf_counter()-t_f0:.1f}s)")
        torch.cuda.empty_cache()

    y_all = df[label_cols].to_numpy()
    summary = {m: evaluate_predictions(task_type, y_all, oof_outer[m]) for m in oof_outer}
    results_boost["tasks"][task_name] = summary
    (OUT_DIR / "boost_progress.json").write_text(json.dumps(results_boost, indent=2), encoding="utf-8")
    k_m = "accuracy" if task_type != "multilabel" else "macro_auroc"
    log(f"=== {task_name} SUMMARY: Super={summary['hiflow_super'][k_m]:.5f} | HiFlowV2={summary['hiflow_v2'][k_m]:.5f} | FusionMLP={summary['plm_fusion_mlp'][k_m]:.5f} | CatPLM={summary['cat_plm'][k_m]:.5f} ===")
    return {"summary": summary, "oof_outer": oof_outer}
''',
        ),
        (
            "code",
            r'''
# Run Task 1 (Split A & Split B), Task 2B (Unambiguous & Multi-Label), and Task 3 (Hemolysis)
run_boost_task("task1_stage1_splitA", s1_df, "binary", "Binary_Label", "split_a_fold", None, 1, n_inner=5)
run_boost_task("task1_stage1_splitB", s1_df, "binary", "Binary_Label", "split_b_fold", "cluster_id", 1, n_inner=5)

run_boost_task("task2b_unambiguous_splitA", unamb_df, "multiclass", "label", "split_a_fold", None, 9, n_inner=5)
run_boost_task("task2b_unambiguous_splitB", unamb_df, "multiclass", "label", "split_b_fold", "cluster_id", 9, n_inner=5)

ml_cols = [f"y_{c}" for c in range(9)]
run_boost_task("task2b_multilabel_splitA", ml_df, "multilabel", ml_cols, "split_a_fold", None, 9, n_inner=5)
run_boost_task("task2b_multilabel_splitB", ml_df, "multilabel", ml_cols, "split_b_fold", "cluster_id", 9, n_inner=5)

hm_cv = hm_df[hm_df["Split"] == "train_cv"].reset_index(drop=True)
run_boost_task("task3_hemolysis_cv", hm_cv, "binary", "Hemolytic_Label", "fold", None, 1, n_inner=5)

(OUT_DIR / "boost_results.json").write_text(json.dumps(results_boost, indent=2), encoding="utf-8")

rows = []
for t_name, m_dict in results_boost["tasks"].items():
    for m_name, metrics in m_dict.items():
        row = {"task": t_name, "model": m_name}
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                row[k] = round(v, 5)
        rows.append(row)
summary_df = pd.DataFrame(rows)
summary_df.to_csv(OUT_DIR / "boost_summary.csv", index=False)
print(summary_df.to_string())
log("=== HiFlow-ACP v2 Boost Pipeline Completed! ===")
''',
        ),
    ]

    write_kaggle_notebook(
        out_dir=project_root / "kaggle_kernels" / "stage34_boost",
        slug="hiflow-acp-stage34-boost",
        title="HiFlow ACP Stage34 Boost",
        nb_filename="hiflow_stage34_boost.ipynb",
        cells=cells,
        dataset_sources=["zahrrrrreee/hiflow-acp-workspace"],
        kernel_sources=["zahrrrrreee/hiflow-acp-stage2-plm"],
        enable_gpu=True,
        enable_internet=True,
    )


if __name__ == "__main__":
    build_stage34_boost_notebook(Path(__file__).resolve().parents[1])
