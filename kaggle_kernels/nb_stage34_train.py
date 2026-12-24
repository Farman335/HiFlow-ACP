"""Generator for Kernel 2: Stages 3, 4 & 7 Predictive Training, Baselines, Ablations, and Calibration."""

from __future__ import annotations

from pathlib import Path

from .nb_utils import write_kaggle_notebook


def build_stage34_train_notebook(project_root: Path) -> None:
    cells = [
        (
            "markdown",
            "# HiFlow-ACP Stages 3, 4 & 7: Multi-PLM MoE-BiMamba Predictive Benchmarks\n"
            "Trains and evaluates HiFlow-ACP, HiFlow-ACP+, ablations, and all baselines across:\n"
            "- Task 1: Stage 1 Binary ACP vs non-ACP (Split A & Split B 40%-identity 5-fold CV)\n"
            "- Task 2A: Stage 2 Single-Label 9-Class Parity (Split A & Split B)\n"
            "- Task 2B: Stage 2 Multi-Label 9-Cancer (1,122 unique ACPs) + Unambiguous Single-Cancer (761 ACPs)\n"
            "- Task 3: Hemolysis Toxicity Oracle (HemoPI-2 5-fold CV + official 386 independent test)\n"
            "- Task 4: Base Paper Table 3 Generalization Check (10 new anti-lung ACPs)",
        ),
        (
            "code",
            r'''
import copy
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset

def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)

log("=== HiFlow-ACP Predictive Benchmark Training Starting ===")
subprocess.run(["nvidia-smi"], check=False)
assert torch.cuda.is_available(), "CUDA GPU is required!"
DEVICE = torch.device("cuda")
torch.manual_seed(42)
np.random.seed(42)

# Install xgboost/lightgbm/imbalanced-learn silently if needed
for pkg in ["xgboost", "lightgbm", "imbalanced-learn", "biopython"]:
    mod_name = "imblearn" if pkg == "imbalanced-learn" else ("Bio" if pkg == "biopython" else pkg)
    try:
        __import__(mod_name)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)

import lightgbm as lgb
import xgboost as xgb
from imblearn.over_sampling import SMOTE

# Locate workspace and Stage 2 PLM outputs under /kaggle/input
input_root = Path("/kaggle/input")
ws_hits = list(input_root.rglob("unique_sequences.csv"))
plm_hits = list(input_root.rglob("plm_manifest.json"))
assert ws_hits, f"Workspace dataset not found under {input_root}"
assert plm_hits, f"Stage 2 PLM outputs not found under {input_root}"

PROC_DIR = ws_hits[0].parent
PLM_DIR = plm_hits[0].parent
SRC_PARENT = PROC_DIR.parent
for p in [PROC_DIR, SRC_PARENT, SRC_PARENT / "src"]:
    if (p / "hiflow_acp").exists() or (p / "src" / "hiflow_acp").exists():
        sys_p = str(p / "src") if (p / "src" / "hiflow_acp").exists() else str(p)
        if sys_p not in sys.path:
            sys.path.insert(0, sys_p)

from hiflow_acp import AA_TO_IDX, CANCER_TYPES, L_MAX, PAD_TOKEN_IDX
from hiflow_acp.metrics import compute_binary_metrics, compute_multiclass_metrics, compute_multilabel_metrics
from hiflow_acp.models import (
    DeepACPBiLSTMCNN,
    FastDistilledACPModel,
    HiFlowACPModel,
    LogitAdjustedFocalLoss,
    ModelEMA,
    MultiLabelLogitAdjustedFocalLoss,
    SinglePLMMLP,
    SupervisedPrototypeContrastiveLoss,
    TemperatureScaler,
    UACDACPsLeakageFree,
)
from hiflow_acp.smoke_test import run_syntax_checks, run_torch_smoke_tests

OUT_DIR = Path("/kaggle/working")
log(f"PROC_DIR={PROC_DIR} | PLM_DIR={PLM_DIR}")
run_syntax_checks()
run_torch_smoke_tests()
''',
        ),
        (
            "code",
            r'''
# Preload 5-PLM float16 tensors sequentially into CPU RAM once (~2.8 GB) to avoid FUSE mmap overhead
manifest = json.loads((PLM_DIR / "plm_manifest.json").read_text(encoding="utf-8"))
PLM_ORDER = ["protbert", "esm2", "prott5", "esmc", "progen2"]
PLM_TENSORS_FP16 = []
for name in PLM_ORDER:
    arr = np.load(PLM_DIR / manifest["models"][name]["file"])
    PLM_TENSORS_FP16.append(torch.from_numpy(arr))
    log(f"  Preloaded {name} into CPU RAM: {tuple(arr.shape)} float16")
PLM_DIMS = [int(t.shape[2]) for t in PLM_TENSORS_FP16]
log(f"Loaded 5 PLMs {PLM_ORDER} with dims {PLM_DIMS}")

df_unique = pd.read_csv(PROC_DIR / "unique_sequences.csv")
BIO_RES = np.load(PROC_DIR / "bio_residue.npy")
SEQ_MASK = np.load(PROC_DIR / "seq_mask.npy")
BIO_G577 = np.load(PROC_DIR / "bio_global_577.npy")
BIO_G430 = np.load(PROC_DIR / "bio_global_430.npy")

# Encode canonical residue token matrix (N_unique, L_MAX) for FastDistilledACPModel & DeepACP
SEQ_TOKENS = np.full((len(df_unique), L_MAX), PAD_TOKEN_IDX, dtype=np.int64)
for idx, seq in enumerate(df_unique["Sequence"].tolist()):
    for pos, ch in enumerate(seq[:L_MAX]):
        SEQ_TOKENS[idx, pos] = AA_TO_IDX[ch]

s1_df = pd.read_csv(PROC_DIR / "stage1_splits.csv")
s2_df = pd.read_csv(PROC_DIR / "stage2_single_splits.csv")
ml_df = pd.read_csv(PROC_DIR / "stage2_multilabel_splits.csv")
unamb_df = pd.read_csv(PROC_DIR / "stage2_unambiguous_splits.csv")
hm_df = pd.read_csv(PROC_DIR / "hemolysis_splits.csv")
t3_df = pd.read_csv(PROC_DIR / "table3_new_lung.csv")

log(f"Datasets loaded: S1={len(s1_df)}, S2_single={len(s2_df)}, S2_ml={len(ml_df)}, S2_unamb={len(unamb_df)}, Hemo={len(hm_df)}")
''',
        ),
        (
            "code",
            r'''
# Fold-strict feature standardization & batch extraction helpers
def fit_fold_scalers(train_sidx: np.ndarray) -> dict[str, np.ndarray]:
    res = BIO_RES[train_sidx]
    msk = SEQ_MASK[train_sidx] > 0.5
    valid_res = res[msk]
    res_mean = valid_res.mean(axis=0).astype(np.float32)
    res_std = np.maximum(valid_res.std(axis=0), 1e-5).astype(np.float32)

    g577 = BIO_G577[train_sidx]
    g577_mean = g577.mean(axis=0).astype(np.float32)
    g577_std = np.maximum(g577.std(axis=0), 1e-5).astype(np.float32)

    g430 = BIO_G430[train_sidx]
    g430_mean = g430.mean(axis=0).astype(np.float32)
    g430_std = np.maximum(g430.std(axis=0), 1e-5).astype(np.float32)

    return {
        "res_mean": res_mean, "res_std": res_std,
        "g577_mean": g577_mean, "g577_std": g577_std,
        "g430_mean": g430_mean, "g430_std": g430_std,
    }

def gather_tensors(sidx: np.ndarray, scalers: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    mask = torch.from_numpy(SEQ_MASK[sidx].astype(np.float32))
    res = ((BIO_RES[sidx] - scalers["res_mean"]) / scalers["res_std"]) * SEQ_MASK[sidx][:, :, None]
    g577 = (BIO_G577[sidx] - scalers["g577_mean"]) / scalers["g577_std"]
    g430 = (BIO_G430[sidx] - scalers["g430_mean"]) / scalers["g430_std"]
    toks = torch.from_numpy(SEQ_TOKENS[sidx])
    return {
        "sidx": torch.from_numpy(sidx.astype(np.int64)),
        "bio_res": torch.from_numpy(res.astype(np.float32)),
        "mask": mask,
        "g577": torch.from_numpy(g577.astype(np.float32)),
        "g430": torch.from_numpy(g430.astype(np.float32)),
        "tokens": toks,
    }

def make_internal_val_mask(df_tr: pd.DataFrame, stratify_col: str, group_col: str | None = None, seed: int = 42) -> np.ndarray:
    min_cls = int(df_tr[stratify_col].value_counts().min())
    n_sp = max(2, min(6, min_cls))
    if min_cls >= 2:
        if group_col is not None and df_tr[group_col].nunique() >= n_sp:
            splitter = StratifiedGroupKFold(n_splits=n_sp, shuffle=True, random_state=seed)
            _, val_pos = next(splitter.split(df_tr, df_tr[stratify_col], df_tr[group_col]))
        else:
            splitter = StratifiedKFold(n_splits=n_sp, shuffle=True, random_state=seed)
            _, val_pos = next(splitter.split(df_tr, df_tr[stratify_col]))
    else:
        rng = np.random.default_rng(seed)
        val_pos = rng.choice(len(df_tr), size=max(1, int(0.15 * len(df_tr))), replace=False)
    is_val = np.zeros(len(df_tr), dtype=bool)
    is_val[val_pos] = True
    # Ensure every class present in df_tr has at least 1 training example in ~is_val
    labels_arr = df_tr[stratify_col].to_numpy()
    for cls_val in np.unique(labels_arr):
        cls_idx = np.where(labels_arr == cls_val)[0]
        if np.all(is_val[cls_idx]):
            is_val[cls_idx[0]] = False
    return is_val

def logits_to_probs(logits: torch.Tensor, task: str) -> np.ndarray:
    if task == "multiclass":
        return F.softmax(logits, dim=-1).cpu().numpy()
    return torch.sigmoid(logits).cpu().numpy()

def tune_multilabel_thresholds(y_val: np.ndarray, val_probs: np.ndarray) -> np.ndarray:
    best_th = np.full(y_val.shape[1], 0.5, dtype=np.float32)
    grid = np.linspace(0.20, 0.75, 23)
    for c in range(y_val.shape[1]):
        best_f1, best_t = -1.0, 0.5
        for th in grid:
            score = f1_score(y_val[:, c], (val_probs[:, c] >= th).astype(int), zero_division=0)
            if score > best_f1:
                best_f1, best_t = score, float(th)
        best_th[c] = best_t
    return best_th
''',
        ),
        (
            "code",
            r'''
# Unified PyTorch training & evaluation loop with AMP FP16 + AdamW + warmup/cosine + EMA + Temperature Scaling
def eval_model_logits(model: nn.Module, tensors: dict[str, torch.Tensor], model_kind: str, plm_idx: int = 0, batch_size: int = 128) -> tuple[torch.Tensor, torch.Tensor | None]:
    model.eval()
    n = tensors["mask"].shape[0]
    logits_list = []
    gates_list = []
    need_all_plms = model_kind.startswith("hiflow")
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            b_sidx = tensors["sidx"][start:end]
            m = tensors["mask"][start:end].to(DEVICE, non_blocking=True)
            br = tensors["bio_res"][start:end].to(DEVICE, non_blocking=True)
            g577 = tensors["g577"][start:end].to(DEVICE, non_blocking=True)
            g430 = tensors["g430"][start:end].to(DEVICE, non_blocking=True)
            toks = tensors["tokens"][start:end].to(DEVICE, non_blocking=True)

            if need_all_plms:
                plms = [p[b_sidx].to(DEVICE, non_blocking=True) for p in PLM_TENSORS_FP16]
                out, aux = model(plms, br, m, g577)
                gates_list.append(aux["gate_weights"].float().cpu())
            elif model_kind == "uacd":
                pb = PLM_TENSORS_FP16[0][b_sidx].to(DEVICE, non_blocking=True)
                m_u = m.unsqueeze(-1)
                pb_pool = (pb * m_u).sum(dim=1) / m_u.sum(dim=1).clamp(min=1.0)
                out = model(pb_pool, g430)
            elif model_kind == "deepacp":
                out = model(toks, br, m)
            elif model_kind == "single_plm":
                plm_t = PLM_TENSORS_FP16[plm_idx][b_sidx].to(DEVICE, non_blocking=True)
                out = model(plm_t, m)
            elif model_kind == "fast":
                out = model(toks, br, m, g577)
            else:
                raise ValueError(model_kind)
            logits_list.append(out.float().cpu())
    all_logits = torch.cat(logits_list, dim=0)
    all_gates = torch.cat(gates_list, dim=0) if gates_list else None
    return all_logits, all_gates


def run_torch_fold(
    model_kind: str,
    task: str,
    num_outputs: int,
    tr_tensors: dict[str, torch.Tensor],
    y_tr: np.ndarray,
    va_tensors: dict[str, torch.Tensor],
    y_va: np.ndarray,
    te_tensors: dict[str, torch.Tensor],
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 3e-4,
    patience: int = 10,
    plm_idx: int = 0,
    use_bimamba: bool = True,
    use_bio_gating: bool = True,
    use_supcon: bool = True,
) -> dict:
    if model_kind == "hiflow":
        model = HiFlowACPModel(
            PLM_DIMS, num_outputs, task=task, dropout=0.3,
            use_bimamba=use_bimamba, use_bio_gating=use_bio_gating, use_global_branch=True,
        )
    elif model_kind == "uacd":
        model = UACDACPsLeakageFree(in_dim=PLM_DIMS[0] + 430, num_outputs=num_outputs, dropout=0.3)
    elif model_kind == "deepacp":
        model = DeepACPBiLSTMCNN(num_outputs=num_outputs, dropout=0.3)
    elif model_kind == "single_plm":
        model = SinglePLMMLP(plm_dim=PLM_DIMS[plm_idx], num_outputs=num_outputs, dropout=0.3)
    else:
        raise ValueError(model_kind)

    model.to(DEVICE)
    ema = ModelEMA(model, decay=0.995)

    supcon = None
    if task == "multiclass":
        counts = np.bincount(y_tr, minlength=num_outputs).astype(np.float32)
        priors = torch.from_numpy(np.maximum(counts, 1.0) / counts.sum())
        criterion = LogitAdjustedFocalLoss(priors, gamma=2.0, tau=1.0).to(DEVICE)
        if model_kind == "hiflow" and use_supcon:
            supcon = SupervisedPrototypeContrastiveLoss(num_outputs, 512, temperature=0.1).to(DEVICE)
    elif task == "binary":
        pos_rate = float(np.clip(y_tr.mean(), 0.05, 0.95))
        pos_w = torch.tensor([(1.0 - pos_rate) / pos_rate], device=DEVICE)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    elif task == "multilabel":
        pos_p = torch.from_numpy(np.clip(y_va.mean(axis=0) * 0 + y_tr.mean(axis=0), 0.02, 0.98))
        criterion = MultiLabelLogitAdjustedFocalLoss(pos_p, gamma=2.0, tau=0.5).to(DEVICE)
    else:
        raise ValueError(task)

    params = list(model.parameters()) + (list(supcon.parameters()) if supcon is not None else [])
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    n_tr = len(y_tr)
    steps_per_ep = max(1, math.ceil(n_tr / batch_size))
    total_steps = epochs * steps_per_ep
    warmup_steps = max(1, int(0.05 * total_steps))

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
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            b_sidx = tr_tensors["sidx"][idx]
            m = tr_tensors["mask"][idx].to(DEVICE, non_blocking=True)
            br = tr_tensors["bio_res"][idx].to(DEVICE, non_blocking=True)
            g577 = tr_tensors["g577"][idx].to(DEVICE, non_blocking=True)
            g430 = tr_tensors["g430"][idx].to(DEVICE, non_blocking=True)
            toks = tr_tensors["tokens"][idx].to(DEVICE, non_blocking=True)
            yb = y_tr_t[idx].to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                if model_kind == "hiflow":
                    plms = [p[b_sidx].to(DEVICE, non_blocking=True) for p in PLM_TENSORS_FP16]
                    logits, aux = model(plms, br, m, g577)
                    if task == "multiclass":
                        loss = criterion(logits.float(), yb.long())
                        if supcon is not None:
                            loss = loss + 0.2 * supcon(aux["features"].float(), yb.long())
                    elif task == "binary":
                        loss = criterion(logits.float().reshape(-1), yb.float().reshape(-1))
                    else:
                        loss = criterion(logits.float(), yb.float())
                elif model_kind == "uacd":
                    pb = PLM_TENSORS_FP16[0][b_sidx].to(DEVICE, non_blocking=True)
                    m_u = m.unsqueeze(-1)
                    pb_pool = (pb * m_u).sum(dim=1) / m_u.sum(dim=1).clamp(min=1.0)
                    logits = model(pb_pool, g430)
                    loss = criterion(logits.float(), yb.long()) if task == "multiclass" else (
                        criterion(logits.float().reshape(-1), yb.float().reshape(-1)) if task == "binary" else criterion(logits.float(), yb.float())
                    )
                elif model_kind == "deepacp":
                    logits = model(toks, br, m)
                    loss = criterion(logits.float(), yb.long()) if task == "multiclass" else (
                        criterion(logits.float().reshape(-1), yb.float().reshape(-1)) if task == "binary" else criterion(logits.float(), yb.float())
                    )
                elif model_kind == "single_plm":
                    plm_t = PLM_TENSORS_FP16[plm_idx][b_sidx].to(DEVICE, non_blocking=True)
                    logits = model(plm_t, m)
                    loss = criterion(logits.float(), yb.long()) if task == "multiclass" else (
                        criterion(logits.float().reshape(-1), yb.float().reshape(-1)) if task == "binary" else criterion(logits.float(), yb.float())
                    )

            scaler_amp.scale(loss).backward()
            scaler_amp.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler_amp.step(optimizer)
            scaler_amp.update()
            scheduler.step()
            ema.update(model)

        # Validation score using EMA model
        va_logits, _ = eval_model_logits(ema.shadow, va_tensors, model_kind, plm_idx=plm_idx)
        va_probs = logits_to_probs(va_logits, task)
        if task == "multiclass":
            score = f1_score(y_va, np.argmax(va_probs, axis=1), average="macro", zero_division=0)
        elif task == "binary":
            score = roc_auc_score(y_va, va_probs.reshape(-1)) if len(np.unique(y_va)) == 2 else accuracy_score(y_va, (va_probs.reshape(-1) >= 0.5).astype(int))
        else:
            score = f1_score(y_va, (va_probs >= 0.5).astype(int), average="macro", zero_division=0)

        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(ema.shadow.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if model_kind == "hiflow" and (ep + 1) in (15, 30):
                log(f"      ep {ep+1}/{epochs}: val={score:.4f} (best={best_score:.4f})")
            if no_imp >= patience:
                break
        if model_kind == "hiflow" and no_imp == 0 and (ep + 1) in (15, 30):
            log(f"      ep {ep+1}/{epochs}: val={score:.4f} (best={best_score:.4f})")

    ema.shadow.load_state_dict(best_state)
    va_logits, _ = eval_model_logits(ema.shadow, va_tensors, model_kind, plm_idx=plm_idx)
    te_logits, te_gates = eval_model_logits(ema.shadow, te_tensors, model_kind, plm_idx=plm_idx)

    # Post-hoc temperature scaling fitted strictly on validation logits
    scaler = TemperatureScaler(task=task)
    temp = scaler.fit(va_logits.clone(), torch.from_numpy(y_va))
    with torch.no_grad():
        cal_va_probs = logits_to_probs(scaler(va_logits), task)
        cal_te_probs = logits_to_probs(scaler(te_logits), task)

    return {
        "val_probs": cal_va_probs,
        "test_probs": cal_te_probs,
        "test_logits": te_logits.numpy(),
        "state_dict": {k: v.cpu() for k, v in best_state.items()},
        "temperature": float(temp),
        "test_gates": te_gates.numpy() if te_gates is not None else None,
    }


def run_smote_ce_ablation(
    task: str,
    num_outputs: int,
    tr_tensors: dict[str, torch.Tensor],
    y_tr: np.ndarray,
    va_tensors: dict[str, torch.Tensor],
    y_va: np.ndarray,
    te_tensors: dict[str, torch.Tensor],
    epochs: int = 45,
) -> dict:
    """Ablation: SMOTE oversampling in pooled 5-PLM + 577-D space with standard CrossEntropy."""
    def make_pooled(t: dict[str, torch.Tensor]) -> np.ndarray:
        m = t["mask"].unsqueeze(-1)
        denom = m.sum(dim=1).clamp(min=1.0)
        sidx = t["sidx"]
        parts = [((p[sidx].float() * m).sum(dim=1) / denom).numpy() for p in PLM_TENSORS_FP16]
        parts.append(t["g577"].numpy())
        return np.concatenate(parts, axis=1).astype(np.float32)

    x_tr = make_pooled(tr_tensors)
    x_va = make_pooled(va_tensors)
    x_te = make_pooled(te_tensors)

    if task in ("binary", "multiclass"):
        min_count = int(np.bincount(y_tr).min())
        if min_count >= 2:
            sm = SMOTE(random_state=42, k_neighbors=min(5, min_count - 1))
            x_tr, y_tr_fit = sm.fit_resample(x_tr, y_tr)
        else:
            y_tr_fit = y_tr
    else:
        y_tr_fit = y_tr

    mlp = nn.Sequential(
        nn.LayerNorm(x_tr.shape[1]),
        nn.Dropout(0.3),
        nn.Linear(x_tr.shape[1], 512),
        nn.GELU(),
        nn.Dropout(0.3),
        nn.Linear(512, num_outputs),
    ).to(DEVICE)
    opt = torch.optim.AdamW(mlp.parameters(), lr=3e-4, weight_decay=1e-2)
    xt_tr = torch.from_numpy(x_tr)
    yt_tr = torch.from_numpy(y_tr_fit)
    xt_va = torch.from_numpy(x_va).to(DEVICE)
    xt_te = torch.from_numpy(x_te).to(DEVICE)

    best_s, best_st = -1.0, copy.deepcopy(mlp.state_dict())
    for _ in range(epochs):
        mlp.train()
        perm = torch.randperm(len(xt_tr))
        for s in range(0, len(xt_tr), 64):
            idx = perm[s : s + 64]
            opt.zero_grad()
            out = mlp(xt_tr[idx].to(DEVICE))
            yb = yt_tr[idx].to(DEVICE)
            loss = F.cross_entropy(out, yb.long()) if task == "multiclass" else F.binary_cross_entropy_with_logits(out.reshape(-1), yb.float().reshape(-1))
            loss.backward()
            opt.step()
        mlp.eval()
        with torch.no_grad():
            vp = logits_to_probs(mlp(xt_va), task)
        sc = f1_score(y_va, np.argmax(vp, axis=1), average="macro", zero_division=0) if task == "multiclass" else roc_auc_score(y_va, vp.reshape(-1))
        if sc > best_s:
            best_s = sc
            best_st = copy.deepcopy(mlp.state_dict())
    mlp.load_state_dict(best_st)
    mlp.eval()
    with torch.no_grad():
        va_p = logits_to_probs(mlp(xt_va), task)
        te_p = logits_to_probs(mlp(xt_te), task)
    return {"val_probs": va_p, "test_probs": te_p}


def run_gbdt_baseline(
    task: str,
    num_outputs: int,
    tr_tensors: dict[str, torch.Tensor],
    y_tr: np.ndarray,
    va_tensors: dict[str, torch.Tensor],
    y_va: np.ndarray,
    te_tensors: dict[str, torch.Tensor],
) -> dict:
    """ACPScanner-style XGBoost + LightGBM ensemble on fold-standardized 577-D global descriptors."""
    x_tr = tr_tensors["g577"].numpy()
    x_va = va_tensors["g577"].numpy()
    x_te = te_tensors["g577"].numpy()

    if task == "multiclass":
        le = LabelEncoder()
        y_tr_enc = le.fit_transform(y_tr)
        n_seen = len(le.classes_)
        xm = xgb.XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.85, colsample_bytree=0.7, tree_method="hist", device="cuda", num_class=n_seen, eval_metric="mlogloss", random_state=42)
        lm = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.85, colsample_bytree=0.7, class_weight="balanced", n_jobs=-1, random_state=42, verbose=-1)
        xm.fit(x_tr, y_tr_enc)
        lm.fit(x_tr, y_tr_enc)
        p_va_seen = 0.5 * xm.predict_proba(x_va) + 0.5 * lm.predict_proba(x_va)
        p_te_seen = 0.5 * xm.predict_proba(x_te) + 0.5 * lm.predict_proba(x_te)
        va_p = np.zeros((len(x_va), num_outputs), dtype=np.float32)
        te_p = np.zeros((len(x_te), num_outputs), dtype=np.float32)
        for col_i, cls_id in enumerate(le.classes_):
            va_p[:, int(cls_id)] = p_va_seen[:, col_i]
            te_p[:, int(cls_id)] = p_te_seen[:, col_i]
    elif task == "binary":
        pos_w = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
        xm = xgb.XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.85, colsample_bytree=0.7, scale_pos_weight=pos_w, tree_method="hist", device="cuda", eval_metric="logloss", random_state=42)
        lm = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.85, colsample_bytree=0.7, class_weight="balanced", n_jobs=-1, random_state=42, verbose=-1)
        xm.fit(x_tr, y_tr)
        lm.fit(x_tr, y_tr)
        va_p = (0.5 * xm.predict_proba(x_va)[:, 1] + 0.5 * lm.predict_proba(x_va)[:, 1]).reshape(-1, 1)
        te_p = (0.5 * xm.predict_proba(x_te)[:, 1] + 0.5 * lm.predict_proba(x_te)[:, 1]).reshape(-1, 1)
    else:
        va_cols, te_cols = [], []
        for c in range(num_outputs):
            yt_c = y_tr[:, c]
            pos_w = float((yt_c == 0).sum() / max((yt_c == 1).sum(), 1))
            xm = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.85, colsample_bytree=0.7, scale_pos_weight=pos_w, tree_method="hist", device="cuda", eval_metric="logloss", random_state=42 + c)
            lm = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=23, subsample=0.85, colsample_bytree=0.7, class_weight="balanced", n_jobs=-1, random_state=42 + c, verbose=-1)
            xm.fit(x_tr, yt_c)
            lm.fit(x_tr, yt_c)
            va_cols.append(0.5 * xm.predict_proba(x_va)[:, 1] + 0.5 * lm.predict_proba(x_va)[:, 1])
            te_cols.append(0.5 * xm.predict_proba(x_te)[:, 1] + 0.5 * lm.predict_proba(x_te)[:, 1])
        va_p = np.stack(va_cols, axis=1)
        te_p = np.stack(te_cols, axis=1)
    return {"val_probs": va_p, "test_probs": te_p}


def blend_with_val_weight(va_nn: np.ndarray, va_gb: np.ndarray, te_nn: np.ndarray, te_gb: np.ndarray, y_va: np.ndarray, task: str) -> tuple[np.ndarray, float]:
    best_w, best_sc = 1.0, -1.0
    for w in np.linspace(0.5, 1.0, 11):
        vp = w * va_nn + (1.0 - w) * va_gb
        if task == "multiclass":
            sc = f1_score(y_va, np.argmax(vp, axis=1), average="macro", zero_division=0)
        elif task == "binary":
            sc = roc_auc_score(y_va, vp.reshape(-1)) if len(np.unique(y_va)) == 2 else accuracy_score(y_va, (vp.reshape(-1) >= 0.5).astype(int))
        else:
            sc = f1_score(y_va, (vp >= 0.5).astype(int), average="macro", zero_division=0)
        if sc > best_sc:
            best_sc, best_w = float(sc), float(w)
    return best_w * te_nn + (1.0 - best_w) * te_gb, best_w
''',
        ),
        (
            "code",
            r'''
# Benchmark runner over 5-fold CV for any task & split
results_all = {"tasks": {}}
progress_path = OUT_DIR / "predictive_progress.json"

def evaluate_predictions(task: str, y_true: np.ndarray, probs: np.ndarray, val_probs_list: list | None = None, y_va_list: list | None = None) -> dict:
    if task == "binary":
        return compute_binary_metrics(y_true, probs.reshape(-1))
    elif task == "multiclass":
        return compute_multiclass_metrics(y_true, probs, class_names=CANCER_TYPES)
    else:
        return compute_multilabel_metrics(y_true, probs, class_names=CANCER_TYPES)

def run_benchmark_task(
    task_name: str,
    df: pd.DataFrame,
    task_type: str,
    label_cols: str | list[str],
    split_col: str,
    group_col: str | None,
    models_to_run: list[str],
    num_outputs: int,
    save_oracle_prefix: str | None = None,
    epochs: int = 45,
    batch_size: int = 32,
    patience: int = 8,
) -> dict:
    log(f"--- Starting {task_name} ({split_col}, N={len(df)}) ---")
    strat_col = label_cols if isinstance(label_cols, str) else "primary_label"
    oof_preds = {m: np.zeros((len(df), num_outputs), dtype=np.float32) for m in models_to_run}
    if "hiflow" in models_to_run and "gbdt" in models_to_run:
        oof_preds["hiflow_plus"] = np.zeros((len(df), num_outputs), dtype=np.float32)

    oracle_folds = []
    gate_weights_all = []

    for f in range(5):
        te_mask = (df[split_col].to_numpy() == f)
        tr_all_mask = ~te_mask
        df_tr_all = df.iloc[tr_all_mask].reset_index(drop=True)
        is_va = make_internal_val_mask(df_tr_all, strat_col, group_col=group_col, seed=42 + f)

        tr_df = df_tr_all.iloc[~is_va]
        va_df = df_tr_all.iloc[is_va]
        te_df = df.iloc[te_mask]

        tr_sidx = tr_df["seq_idx"].to_numpy()
        va_sidx = va_df["seq_idx"].to_numpy()
        te_sidx = te_df["seq_idx"].to_numpy()

        scalers = fit_fold_scalers(tr_sidx)
        tr_t = gather_tensors(tr_sidx, scalers)
        va_t = gather_tensors(va_sidx, scalers)
        te_t = gather_tensors(te_sidx, scalers)

        y_tr = tr_df[label_cols].to_numpy()
        y_va = va_df[label_cols].to_numpy()

        fold_res = {}
        y_te_fold = df.iloc[te_mask][label_cols].to_numpy()
        k_main = "accuracy" if task_type != "multilabel" else "macro_auroc"
        k_f1 = "macro_f1"
        for mname in models_to_run:
            t_m0 = time.perf_counter()
            if mname == "hiflow":
                res = run_torch_fold("hiflow", task_type, num_outputs, tr_t, y_tr, va_t, y_va, te_t, epochs=epochs, batch_size=batch_size, patience=patience)
                if save_oracle_prefix:
                    oracle_folds.append({"state_dict": res["state_dict"], "scalers": scalers, "temperature": res["temperature"]})
                if res["test_gates"] is not None:
                    gate_weights_all.append((res["test_gates"], te_t["mask"].numpy(), te_df[strat_col].to_numpy()))
            elif mname == "hiflow_no_bimamba":
                res = run_torch_fold("hiflow", task_type, num_outputs, tr_t, y_tr, va_t, y_va, te_t, epochs=epochs, batch_size=batch_size, patience=patience, use_bimamba=False)
            elif mname == "hiflow_no_biogate":
                res = run_torch_fold("hiflow", task_type, num_outputs, tr_t, y_tr, va_t, y_va, te_t, epochs=epochs, batch_size=batch_size, patience=patience, use_bio_gating=False)
            elif mname == "hiflow_smote_ce":
                res = run_smote_ce_ablation(task_type, num_outputs, tr_t, y_tr, va_t, y_va, te_t, epochs=epochs)
            elif mname == "uacd":
                res = run_torch_fold("uacd", task_type, num_outputs, tr_t, y_tr, va_t, y_va, te_t, epochs=epochs, batch_size=batch_size, patience=patience)
            elif mname == "deepacp":
                res = run_torch_fold("deepacp", task_type, num_outputs, tr_t, y_tr, va_t, y_va, te_t, epochs=epochs, batch_size=batch_size, patience=patience)
            elif mname == "gbdt":
                res = run_gbdt_baseline(task_type, num_outputs, tr_t, y_tr, va_t, y_va, te_t)
            elif mname.startswith("plm_"):
                p_idx = PLM_ORDER.index(mname.replace("plm_", ""))
                res = run_torch_fold("single_plm", task_type, num_outputs, tr_t, y_tr, va_t, y_va, te_t, epochs=epochs, batch_size=batch_size, patience=patience, plm_idx=p_idx)
            else:
                raise ValueError(mname)

            fold_res[mname] = res
            oof_preds[mname][te_mask] = res["test_probs"]
            m_metrics = evaluate_predictions(task_type, y_te_fold, res["test_probs"])
            log(f"    [{task_name} | Fold {f+1}/5 | {mname}] {k_main}={m_metrics[k_main]:.4f}, {k_f1}={m_metrics[k_f1]:.4f} ({time.perf_counter() - t_m0:.1f}s)")

        if "hiflow_plus" in oof_preds:
            blended_te, w_nn = blend_with_val_weight(
                fold_res["hiflow"]["val_probs"],
                fold_res["gbdt"]["val_probs"],
                fold_res["hiflow"]["test_probs"],
                fold_res["gbdt"]["test_probs"],
                y_va,
                task_type,
            )
            oof_preds["hiflow_plus"][te_mask] = blended_te

        # Log fold progress immediately so user can see live metrics
        hf_m = evaluate_predictions(task_type, df.iloc[te_mask][label_cols].to_numpy(), oof_preds["hiflow"][te_mask])
        ua_str = ""
        if "uacd" in oof_preds:
            ua_m = evaluate_predictions(task_type, df.iloc[te_mask][label_cols].to_numpy(), oof_preds["uacd"][te_mask])
            k_acc = "accuracy" if task_type != "multilabel" else "macro_auroc"
            ua_str = f" | UACD={ua_m[k_acc]:.4f}"
        k_main = "accuracy" if task_type != "multilabel" else "macro_auroc"
        k_f1 = "macro_f1"
        log(f"  [{task_name} | Fold {f+1}/5] HiFlow {k_main}={hf_m[k_main]:.4f}, {k_f1}={hf_m[k_f1]:.4f}{ua_str}")
        torch.cuda.empty_cache()

    y_all = df[label_cols].to_numpy()
    summary = {}
    for mname, probs in oof_preds.items():
        summary[mname] = evaluate_predictions(task_type, y_all, probs)

    if save_oracle_prefix:
        torch.save(
            {
                "task": task_type,
                "num_outputs": num_outputs,
                "plm_dims": PLM_DIMS,
                "folds": oracle_folds,
            },
            OUT_DIR / f"{save_oracle_prefix}_oracle.pt",
        )
        log(f"  Saved 5-fold ensemble checkpoint: {save_oracle_prefix}_oracle.pt")

    if gate_weights_all:
        np.savez(
            OUT_DIR / f"{task_name}_gates.npz",
            gates=np.concatenate([g[0] for g in gate_weights_all], axis=0),
            masks=np.concatenate([g[1] for g in gate_weights_all], axis=0),
            labels=np.concatenate([g[2] for g in gate_weights_all], axis=0),
        )

    results_all["tasks"][task_name] = summary
    progress_path.write_text(json.dumps(results_all, indent=2), encoding="utf-8")
    return {"summary": summary, "oof_preds": oof_preds}
''',
        ),
        (
            "code",
            r'''
# Run Task 1, Task 2A, Task 2B, and Task 3
FULL_MODELS = [
    "hiflow", "hiflow_no_bimamba", "hiflow_no_biogate", "hiflow_smote_ce",
    "uacd", "gbdt", "deepacp",
    "plm_protbert", "plm_esm2", "plm_prott5", "plm_esmc", "plm_progen2",
]
CORE_MODELS = ["hiflow", "uacd", "gbdt", "deepacp", "plm_esm2", "plm_esmc"]

# Task 1: Stage 1 Binary (Split A & Split B)
t1_a = run_benchmark_task("task1_stage1_splitA", s1_df, "binary", "Binary_Label", "split_a_fold", None, FULL_MODELS, 1, save_oracle_prefix="stage1", epochs=45, batch_size=32, patience=10)
t1_b = run_benchmark_task("task1_stage1_splitB", s1_df, "binary", "Binary_Label", "split_b_fold", "cluster_id", FULL_MODELS, 1, epochs=45, batch_size=32, patience=10)

# Task 2A: Stage 2 Single-Label 9-Class (1,680 rows, Split A & Split B)
t2a_a = run_benchmark_task("task2a_9class_splitA", s2_df, "multiclass", "label", "split_a_fold", None, FULL_MODELS, 9, save_oracle_prefix="stage2_single", epochs=50, batch_size=32, patience=10)
t2a_b = run_benchmark_task("task2a_9class_splitB", s2_df, "multiclass", "label", "split_b_fold", "cluster_id", FULL_MODELS, 9, epochs=50, batch_size=32, patience=10)

# Task 2B: Multi-Label 9-Cancer (1,122 unique ACPs) & Unambiguous Single-Cancer (761 seqs)
ml_cols = [f"y_{c}" for c in range(9)]
t2b_ml_a = run_benchmark_task("task2b_multilabel_splitA", ml_df, "multilabel", ml_cols, "split_a_fold", None, CORE_MODELS, 9, save_oracle_prefix="stage2_multilabel", epochs=50, batch_size=32, patience=10)
t2b_ml_b = run_benchmark_task("task2b_multilabel_splitB", ml_df, "multilabel", ml_cols, "split_b_fold", "cluster_id", CORE_MODELS, 9, epochs=50, batch_size=32, patience=10)

t2b_un_a = run_benchmark_task("task2b_unambiguous_splitA", unamb_df, "multiclass", "label", "split_a_fold", None, CORE_MODELS, 9, epochs=50, batch_size=32, patience=10)
t2b_un_b = run_benchmark_task("task2b_unambiguous_splitB", unamb_df, "multiclass", "label", "split_b_fold", "cluster_id", CORE_MODELS, 9, epochs=50, batch_size=32, patience=10)
''',
        ),
        (
            "code",
            r'''
# Task 3: Hemolysis Oracle (HemoPI-2 5-fold CV on train_cv + official independent_test)
log("--- Starting Task 3: Hemolysis Toxicity Oracle (HemoPI-2) ---")
hm_cv = hm_df[hm_df["Split"] == "train_cv"].reset_index(drop=True)
hm_te = hm_df[hm_df["Split"] == "independent_test"].reset_index(drop=True)

hm_cv_res = run_benchmark_task("task3_hemolysis_cv", hm_cv, "binary", "Hemolytic_Label", "fold", None, CORE_MODELS, 1, save_oracle_prefix="hemo", epochs=50, batch_size=32, patience=10)

# Evaluate 5-fold CV ensemble on official held-out independent_test (386 sequences)
hemo_ckpt = torch.load(OUT_DIR / "hemo_oracle.pt", map_location="cpu", weights_only=False)
te_sidx = hm_te["seq_idx"].to_numpy()
ensemble_probs = np.zeros(len(hm_te), dtype=np.float64)
for fold_info in hemo_ckpt["folds"]:
    te_t = gather_tensors(te_sidx, fold_info["scalers"])
    m = HiFlowACPModel(PLM_DIMS, 1, task="binary", dropout=0.3).to(DEVICE)
    m.load_state_dict(fold_info["state_dict"])
    logits, _ = eval_model_logits(m, te_t, "hiflow")
    probs = torch.sigmoid(logits / fold_info["temperature"]).numpy().reshape(-1)
    ensemble_probs += probs / len(hemo_ckpt["folds"])

# GBDT baseline on HemoPI-2 independent_test
sc_all = fit_fold_scalers(hm_cv["seq_idx"].to_numpy())
cv_t = gather_tensors(hm_cv["seq_idx"].to_numpy(), sc_all)
te_t_all = gather_tensors(te_sidx, sc_all)
gb_hemo_te = run_gbdt_baseline("binary", 1, cv_t, hm_cv["Hemolytic_Label"].to_numpy(), te_t_all, hm_te["Hemolytic_Label"].to_numpy(), te_t_all)["test_probs"].reshape(-1)

results_all["tasks"]["task3_hemolysis_independent_test"] = {
    "hiflow": compute_binary_metrics(hm_te["Hemolytic_Label"].to_numpy(), ensemble_probs),
    "gbdt": compute_binary_metrics(hm_te["Hemolytic_Label"].to_numpy(), gb_hemo_te),
}
log(f"  [HemoPI-2 Independent Test (N=386)] HiFlow={results_all['tasks']['task3_hemolysis_independent_test']['hiflow']} | GBDT={results_all['tasks']['task3_hemolysis_independent_test']['gbdt']}")
''',
        ),
        (
            "code",
            r'''
# Task 4: Base Paper Table 3 Generalization Check (10 newly discovered anti-lung ACPs)
log("--- Starting Task 4: Base Paper Table 3 Generalization Check ---")
def predict_ensemble(ckpt_path: Path, sidx: np.ndarray) -> np.ndarray:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    task_t = ckpt["task"]
    n_out = ckpt["num_outputs"]
    probs_sum = np.zeros((len(sidx), n_out), dtype=np.float64)
    for fold_info in ckpt["folds"]:
        t_dict = gather_tensors(sidx, fold_info["scalers"])
        m = HiFlowACPModel(ckpt["plm_dims"], n_out, task=task_t, dropout=0.3).to(DEVICE)
        m.load_state_dict(fold_info["state_dict"])
        logits, _ = eval_model_logits(m, t_dict, "hiflow")
        probs = logits_to_probs(logits / fold_info["temperature"], task_t)
        probs_sum += probs / len(ckpt["folds"])
    return probs_sum

t3_sidx = t3_df["seq_idx"].to_numpy()
t3_s1_prob = predict_ensemble(OUT_DIR / "stage1_oracle.pt", t3_sidx).reshape(-1)
t3_s2_sc = predict_ensemble(OUT_DIR / "stage2_single_oracle.pt", t3_sidx)
t3_s2_ml = predict_ensemble(OUT_DIR / "stage2_multilabel_oracle.pt", t3_sidx)
t3_hemo = predict_ensemble(OUT_DIR / "hemo_oracle.pt", t3_sidx).reshape(-1)

t3_out = t3_df.copy()
t3_out["p_acp_stage1"] = np.round(t3_s1_prob, 4)
t3_out["pred_acp"] = (t3_s1_prob >= 0.5).astype(int)
t3_out["p_lung_single9"] = np.round(t3_s2_sc[:, 7], 4)
t3_out["p_lung_multilabel"] = np.round(t3_s2_ml[:, 7], 4)
t3_out["top1_cancer_single9"] = [CANCER_TYPES[i] for i in np.argmax(t3_s2_sc, axis=1)]
t3_out["top3_includes_lung"] = [int(7 in np.argsort(row)[-3:]) for row in t3_s2_sc]
t3_out["p_hemolysis"] = np.round(t3_hemo, 4)
t3_out.to_csv(OUT_DIR / "table3_predictions.csv", index=False)

results_all["table3_generalization"] = {
    "stage1_acp_pass_count": int(t3_out["pred_acp"].sum()),
    "stage1_acp_pass_rate": float(t3_out["pred_acp"].mean()),
    "top3_includes_lung_count": int(t3_out["top3_includes_lung"].sum()),
    "mean_p_lung_multilabel": float(t3_out["p_lung_multilabel"].mean()),
    "mean_p_hemolysis": float(t3_out["p_hemolysis"].mean()),
}
log(f"Table 3 Stage-1 ACP pass: {results_all['table3_generalization']['stage1_acp_pass_count']}/10 | Top-3 lung hit: {results_all['table3_generalization']['top3_includes_lung_count']}/10")
''',
        ),
        (
            "code",
            r'''
# Train FastDistilledACPModel surrogates for rapid MO-DPO scoring in Kernel 3
log("--- Training Fast Distilled Surrogate Oracles for MO-DPO ---")
def train_fast_surrogate(
    name: str,
    df: pd.DataFrame,
    task_type: str,
    num_outputs: int,
    teacher_probs: np.ndarray,
    hard_labels: np.ndarray,
    epochs: int = 35,
) -> None:
    sidx = df["seq_idx"].to_numpy()
    sc = fit_fold_scalers(sidx)
    ten = gather_tensors(sidx, sc)
    model = FastDistilledACPModel(num_outputs=num_outputs, task=task_type, d_model=192, dropout=0.2).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-2)
    tp_t = torch.from_numpy(teacher_probs.astype(np.float32))
    hl_t = torch.from_numpy(hard_labels.astype(np.float32))
    n = len(df)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for s in range(0, n, 64):
            idx = perm[s : s + 64]
            opt.zero_grad()
            logits = model(ten["tokens"][idx].to(DEVICE), ten["bio_res"][idx].to(DEVICE), ten["mask"][idx].to(DEVICE), ten["g577"][idx].to(DEVICE))
            t_soft = tp_t[idx].to(DEVICE)
            y_hard = hl_t[idx].to(DEVICE)
            if task_type == "multiclass":
                kl = F.kl_div(F.log_softmax(logits, dim=-1), t_soft.clamp(min=1e-6), reduction="batchmean")
                ce = F.cross_entropy(logits, y_hard.long())
                loss = 0.5 * kl + 0.5 * ce
            else:
                bce_s = F.binary_cross_entropy_with_logits(logits.reshape(-1), t_soft.reshape(-1))
                bce_h = F.binary_cross_entropy_with_logits(logits.reshape(-1), y_hard.reshape(-1))
                loss = 0.5 * bce_s + 0.5 * bce_h
            loss.backward()
            opt.step()
    logits_all, _ = eval_model_logits(model, ten, "fast")
    p_all = logits_to_probs(logits_all, task_type)
    m_check = evaluate_predictions(task_type, hard_labels, p_all)
    log(f"  Saved {name}: OOF/fit alignment metric = { {k: round(v, 4) for k, v in m_check.items() if isinstance(v, (int, float))} }")
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "scalers": sc, "task": task_type, "num_outputs": num_outputs}, OUT_DIR / f"{name}.pt")

train_fast_surrogate("fast_stage1", s1_df, "binary", 1, t1_a["oof_preds"]["hiflow"], s1_df["Binary_Label"].to_numpy())
train_fast_surrogate("fast_stage2_single", s2_df, "multiclass", 9, t2a_a["oof_preds"]["hiflow"], s2_df["label"].to_numpy())
train_fast_surrogate("fast_stage2_ml", ml_df, "multilabel", 9, t2b_ml_a["oof_preds"]["hiflow"], ml_df[ml_cols].to_numpy())
train_fast_surrogate("fast_hemo", hm_cv, "binary", 1, hm_cv_res["oof_preds"]["hiflow"], hm_cv["Hemolytic_Label"].to_numpy())
''',
        ),
        (
            "code",
            r'''
# Export summary CSV, JSON, and publication visualizations
summary_rows = []
for task_name, m_dict in results_all["tasks"].items():
    for model_name, metrics in m_dict.items():
        row = {"task": task_name, "model": model_name}
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                row[k] = round(float(v), 5)
        if "per_class_f1" in metrics:
            row["f1_histiocytic_lymphoma"] = round(float(metrics["per_class_f1"].get("Histiocytic Lymphoma", 0.0)), 5)
            row["f1_hepatocellular"] = round(float(metrics["per_class_f1"].get("Hepatocellular Carcinoma", 0.0)), 5)
        summary_rows.append(row)

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(OUT_DIR / "predictive_summary.csv", index=False)
(OUT_DIR / "predictive_results.json").write_text(json.dumps(results_all, indent=2), encoding="utf-8")

# Plot 1: Predictive Comparison across key benchmarks
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
plot_specs = [
    ("task1_stage1_splitB", "Stage 1 ACP vs Non-ACP (Split B)", "auroc"),
    ("task2a_9class_splitA", "Stage 2 9-Class Single (Split A)", "macro_f1"),
    ("task2b_multilabel_splitB", "Stage 2 9-Cancer Multi-Label (Split B)", "macro_auroc"),
]
for ax, (tname, ttl, met) in zip(axes, plot_specs):
    d = results_all["tasks"][tname]
    names = list(d.keys())
    vals = [d[n][met] for n in names]
    colors = ["#2563EB" if n.startswith("hiflow") else "#94A3B8" for n in names]
    ax.barh(names, vals, color=colors)
    ax.set_title(ttl, fontsize=10, fontweight="bold")
    ax.set_xlabel(met.upper())
    ax.invert_yaxis()
fig.tight_layout()
fig.savefig(OUT_DIR / "predictive_comparison.png", dpi=200)
plt.close(fig)

# Plot 2: Normalized confusion matrix for Task 2A Split A HiFlow-ACP
cm = np.array(results_all["tasks"]["task2a_9class_splitA"]["hiflow"]["confusion_matrix"], dtype=np.float64)
cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
ax.set_xticks(range(9)); ax.set_yticks(range(9))
short_names = [c.split()[0] for c in CANCER_TYPES]
ax.set_xticklabels(short_names, rotation=45, ha="right"); ax.set_yticklabels(short_names)
for i in range(9):
    for j in range(9):
        ax.text(j, i, f"{cm_norm[i,j]:.2f}", ha="center", va="center", color="white" if cm_norm[i,j] > 0.5 else "black", fontsize=8)
ax.set_title("Stage 2 9-Class Normalized Confusion Matrix (HiFlow-ACP, Split A)", fontweight="bold")
fig.colorbar(im, ax=ax)
fig.tight_layout()
fig.savefig(OUT_DIR / "confusion_matrices.png", dpi=200)
plt.close(fig)

# Plot 3: Residue MoE Expert Gating Heatmap across cancer types
gfile = OUT_DIR / "task2a_9class_splitA_gates.npz"
if gfile.exists():
    gz = np.load(gfile)
    gates, masks, labels = gz["gates"], gz["masks"], gz["labels"]
    mean_g = np.zeros((9, len(PLM_ORDER)))
    for c in range(9):
        sel = labels == c
        m_c = masks[sel][:, :, None]
        mean_g[c] = (gates[sel] * m_c).sum(axis=(0, 1)) / np.maximum(m_c.sum(), 1.0)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    im = ax.imshow(mean_g, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(PLM_ORDER))); ax.set_xticklabels(PLM_ORDER)
    ax.set_yticks(range(9)); ax.set_yticklabels(CANCER_TYPES)
    for i in range(9):
        for j in range(len(PLM_ORDER)):
            ax.text(j, i, f"{mean_g[i,j]:.2f}", ha="center", va="center", color="white" if mean_g[i,j] < 0.25 else "black", fontsize=8)
    ax.set_title("MoE Expert Gating Weights by Cancer Type", fontweight="bold")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "moe_gating_heatmap.png", dpi=200)
    plt.close(fig)

log("=== ALL PREDICTIVE BENCHMARKS COMPLETED SUCCESSFULLY! ===")
print(summary_df.to_string(), flush=True)
''',
        ),
    ]

    write_kaggle_notebook(
        out_dir=project_root / "kaggle_kernels" / "stage34_train",
        slug="hiflow-acp-stage34-train",
        title="HiFlow ACP Stage34 Train",
        nb_filename="hiflow_stage34_train.ipynb",
        cells=cells,
        dataset_sources=["zahrrrrreee/hiflow-acp-workspace"],
        kernel_sources=["zahrrrrreee/hiflow-acp-stage2-plm"],
        enable_gpu=True,
        enable_internet=True,
    )
