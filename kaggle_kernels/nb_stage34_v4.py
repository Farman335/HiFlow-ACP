"""Generator for Kernel 6 (v4): Conflict-Free Homology Preprocessing + Quantile/MI Scaling + TabPFN v2 / TabM / HiFlow-v4 / GBDT Stacking."""

from __future__ import annotations

from pathlib import Path

from .nb_utils import write_kaggle_notebook


def build_stage34_v4_notebook(project_root: Path) -> None:
    cells = [
        (
            "markdown",
            "# HiFlow-ACP v4: Conflict-Free Homology Preprocessing + Latest SOTA Models\n"
            "- **Preprocessing 1 (`Clean-40%`)**: Removes 426 ambiguous negative AMPs that collide with verified ACPs in >=40%-identity clusters (`N=2,880`: 1,122 Pos, 1,758 Neg).\n"
            "- **Preprocessing 2 (`Quantile + Robust + MI`)**: Fold-strict `QuantileTransformer` + `RobustScaler` + `mutual_info_classif` feature selection + 5-PLM `[mean, max, std, N-term, C-term]` SVD.\n"
            "- **Models**: `tabpfn_v2` (Nature 2025), `tabm` (ICLR 2025 PLR-BatchEnsemble), `hiflow_v4` (5-PLM MoE-BiMamba), `plm_fusion_mlp`, `xgb_bio/plm`, `lgb_bio/plm`, `cat_bio/plm`, and `hiflow_v4_stack`.",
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
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import QuantileTransformer, RobustScaler

def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

log("=== HiFlow-ACP v4 (Clean-40% + TabM/TabPFN/HiFlow-v4) Starting ===")
subprocess.run(["nvidia-smi"], check=False)
assert torch.cuda.is_available(), "CUDA GPU is required!"
DEVICE = torch.device("cuda")
torch.manual_seed(42)
np.random.seed(42)

for pkg, mod in [("xgboost", "xgboost"), ("lightgbm", "lightgbm"), ("catboost", "catboost"), ("tabpfn", "tabpfn"), ("tabm", "tabm"), ("rtdl_num_embeddings", "rtdl_num_embeddings")]:
    try:
        __import__(mod)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

HAS_TABPFN = False
try:
    from tabpfn import TabPFNClassifier
    HAS_TABPFN = True
    log("TabPFN v2 available!")
except Exception as exc:
    log(f"TabPFN unavailable: {exc}")

HAS_TABM = False
try:
    import tabm
    import rtdl_num_embeddings
    HAS_TABM = True
    log("TabM (ICLR 2025) available!")
except Exception as exc:
    log(f"TabM unavailable: {exc}")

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
from hiflow_acp.models import HiFlowACPModel, ModelEMA, TemperatureScaler

OUT_DIR = Path("/kaggle/working")
s1_df = pd.read_csv(PROC_DIR / "stage1_splits.csv")
BIO_RES = np.load(PROC_DIR / "bio_residue.npy")
SEQ_MASK = np.load(PROC_DIR / "seq_mask.npy")
BIO_G577 = np.load(PROC_DIR / "bio_global_577.npy")

# Conflict-free homology preprocessing: remove negatives that fall in any positive 40%-identity cluster
pos_clusters = set(s1_df.loc[s1_df["Binary_Label"] == 1, "cluster_id"])
clean_mask = (s1_df["Binary_Label"] == 1) | (~s1_df["cluster_id"].isin(pos_clusters))
s1_clean = s1_df[clean_mask].reset_index(drop=True)
log(f"Original Stage 1: N={len(s1_df)} (Pos={(s1_df['Binary_Label']==1).sum()}, Neg={(s1_df['Binary_Label']==0).sum()})")
log(f"Clean-40% Stage 1: N={len(s1_clean)} (Pos={(s1_clean['Binary_Label']==1).sum()}, Neg={(s1_clean['Binary_Label']==0).sum()})")
''',
        ),
        (
            "code",
            r'''
# Preload 5-PLM float16 tensors & compute rich sequence-level pooling bank
manifest = json.loads((PLM_DIR / "plm_manifest.json").read_text(encoding="utf-8"))
PLM_ORDER = ["protbert", "esm2", "prott5", "esmc", "progen2"]
PLM_TENSORS_FP16 = []
for name in PLM_ORDER:
    arr = np.load(PLM_DIR / manifest["models"][name]["file"])
    PLM_TENSORS_FP16.append(torch.from_numpy(arr))
PLM_DIMS = [int(t.shape[2]) for t in PLM_TENSORS_FP16]

N_SEQ = len(SEQ_MASK)
mask_t = torch.from_numpy(SEQ_MASK).float()
lengths = mask_t.sum(dim=1).clamp(min=1.0).long()

PLM_POOLS_5 = []
PLM_MEANMAX = []
for p_idx, p_fp16 in enumerate(PLM_TENSORS_FP16):
    x = p_fp16.float()
    m = mask_t.unsqueeze(-1)
    denom = m.sum(dim=1).clamp(min=1.0)
    mean_p = (x * m).sum(dim=1) / denom
    max_p = x.masked_fill(m < 0.5, -1e4).max(dim=1).values
    std_p = torch.sqrt(((((x - mean_p.unsqueeze(1)) ** 2) * m).sum(dim=1) / denom).clamp(min=1e-6))
    nterm = torch.zeros_like(mean_p)
    cterm = torch.zeros_like(mean_p)
    for i in range(N_SEQ):
        L_i = int(lengths[i].item())
        k = min(3, L_i)
        nterm[i] = x[i, :k].mean(dim=0)
        cterm[i] = x[i, L_i - k : L_i].mean(dim=0)
    PLM_POOLS_5.append(torch.cat([mean_p, max_p, std_p, nterm, cterm], dim=1).numpy().astype(np.float32))
    PLM_MEANMAX.append(torch.cat([F.normalize(mean_p, dim=-1), F.normalize(max_p, dim=-1)], dim=1).numpy().astype(np.float32))

FULL_PLM_MEANMAX = np.concatenate(PLM_MEANMAX, axis=1).astype(np.float32)
log(f"Loaded 5 PLMs and pooled features: {FULL_PLM_MEANMAX.shape}")
''',
        ),
        (
            "code",
            r'''
# Fold-strict Preprocessing: QuantileTransformer + RobustScaler + MI Feature Selection
def fit_fold_preproc(tr_sidx: np.ndarray, y_tr: np.ndarray, top_k_mi: int = 384) -> dict:
    # Residue scaler
    res = BIO_RES[tr_sidx]
    msk = SEQ_MASK[tr_sidx] > 0.5
    valid_res = res[msk]
    res_mean = valid_res.mean(axis=0).astype(np.float32)
    res_std = np.maximum(valid_res.std(axis=0), 1e-5).astype(np.float32)

    # Robust + Quantile scaling for g577
    g_raw = BIO_G577[tr_sidx]
    rob = RobustScaler()
    g_rob = rob.fit_transform(g_raw).astype(np.float32)
    qt = QuantileTransformer(n_quantiles=min(500, len(tr_sidx)), output_distribution="normal", random_state=42)
    g_qt = qt.fit_transform(g_raw).astype(np.float32)

    # Mutual Information ranking for compact TabPFN/TabM input
    mi = mutual_info_classif(g_qt, y_tr, random_state=42)
    top_idx = np.argsort(mi)[::-1][:top_k_mi]

    return {
        "res_mean": res_mean, "res_std": res_std,
        "rob": rob, "qt": qt, "top_idx": top_idx,
    }


def transform_g577(sidx: np.ndarray, pp: dict, mode: str = "qt") -> np.ndarray:
    g = BIO_G577[sidx]
    if mode == "rob":
        return np.clip(pp["rob"].transform(g), -10.0, 10.0).astype(np.float32)
    elif mode == "qt":
        return pp["qt"].transform(g).astype(np.float32)
    elif mode == "qt_mi":
        return pp["qt"].transform(g)[:, pp["top_idx"]].astype(np.float32)
    raise ValueError(mode)


def gather_seq_tensors(sidx: np.ndarray, pp: dict) -> dict[str, torch.Tensor]:
    br = ((BIO_RES[sidx] - pp["res_mean"]) / pp["res_std"]).astype(np.float32)
    br = br * SEQ_MASK[sidx][..., None].astype(np.float32)
    g_qt = transform_g577(sidx, pp, "qt")
    return {
        "sidx": torch.from_numpy(sidx.astype(np.int64)),
        "bio_res": torch.from_numpy(br),
        "mask": torch.from_numpy(SEQ_MASK[sidx].astype(np.float32)),
        "g577": torch.from_numpy(g_qt),
    }


class PLMFusionResMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 512, dropout: float = 0.35) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Dropout(dropout * 0.5), nn.Linear(in_dim, hidden), nn.SiLU())
        self.b1 = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.SiLU(), nn.Dropout(dropout * 0.5), nn.Linear(hidden, hidden))
        self.b2 = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.SiLU(), nn.Dropout(dropout * 0.5), nn.Linear(hidden, hidden))
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = h + self.b1(h)
        h = h + self.b2(h)
        return self.head(h).squeeze(-1)


@torch.no_grad()
def eval_hiflow(model: nn.Module, t: dict[str, torch.Tensor], bs: int = 64) -> torch.Tensor:
    model.eval()
    outs = []
    for s in range(0, len(t["sidx"]), bs):
        b_sidx = t["sidx"][s:s+bs]
        plms = [p[b_sidx].to(DEVICE, non_blocking=True) for p in PLM_TENSORS_FP16]
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits, _ = model(plms, t["bio_res"][s:s+bs].to(DEVICE), t["mask"][s:s+bs].to(DEVICE), t["g577"][s:s+bs].to(DEVICE))
        outs.append(logits.float().cpu())
    return torch.cat(outs, dim=0)


def train_hiflow_v4_fold(tr_t, y_tr, va_t, y_va, te_t, seed=42, epochs=55, batch_size=32, lr=3e-4) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    model = HiFlowACPModel(PLM_DIMS, 1, task="binary", d_model=384, num_bimamba_layers=4, dropout=0.25).to(DEVICE)
    ema = ModelEMA(model, decay=0.995)
    crit = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.5e-2)
    n_tr = len(y_tr)
    steps = epochs * max(1, math.ceil(n_tr / batch_size))
    warm = max(1, int(0.06 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: float(st+1)/warm if st < warm else max(1e-3, 0.5*(1.0+math.cos(math.pi*(st-warm)/max(1, steps-warm)))))
    scaler = torch.amp.GradScaler("cuda")
    yt = torch.from_numpy(y_tr.astype(np.float32))
    best_sc, best_st, no_imp = -1.0, copy.deepcopy(ema.shadow.state_dict()), 0

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr)
        for s in range(0, n_tr, batch_size):
            idx = perm[s:s+batch_size]
            b_sidx = tr_t["sidx"][idx]
            plms = [p[b_sidx].to(DEVICE, non_blocking=True) for p in PLM_TENSORS_FP16]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits, _ = model(plms, tr_t["bio_res"][idx].to(DEVICE), tr_t["mask"][idx].to(DEVICE), tr_t["g577"][idx].to(DEVICE))
                loss = crit(logits.float().reshape(-1), yt[idx].to(DEVICE) * 0.94 + 0.03)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update(model)
        va_l = eval_hiflow(ema.shadow, va_t)
        sc = roc_auc_score(y_va, torch.sigmoid(va_l).numpy().reshape(-1))
        if sc > best_sc:
            best_sc, best_st, no_imp = sc, copy.deepcopy(ema.shadow.state_dict()), 0
        else:
            no_imp += 1
            if no_imp >= 12:
                break
    ema.shadow.load_state_dict(best_st)
    va_l = eval_hiflow(ema.shadow, va_t)
    te_l = eval_hiflow(ema.shadow, te_t)
    tsc = TemperatureScaler(task="binary")
    tsc.fit(va_l.clone(), torch.from_numpy(y_va))
    with torch.no_grad():
        return torch.sigmoid(tsc(va_l)).numpy().reshape(-1), torch.sigmoid(tsc(te_l)).numpy().reshape(-1)


def train_tabm_fold(x_tr, y_tr, x_va, y_va, x_te, seed=42, epochs=80, batch_size=64) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    n_num = x_tr.shape[1]
    bins = rtdl_num_embeddings.compute_bins(torch.from_numpy(x_tr), n_bins=32)
    model = tabm.TabM.make(
        n_num_features=n_num,
        num_embeddings={"type": "PiecewiseLinearEmbeddings", "bins": bins, "d_embedding": 16, "activation": False, "version": "B"},
        d_out=1,
        k=16,
        n_blocks=3,
        d_block=256,
        dropout=0.2,
    ).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=3e-4)
    xt_tr, yt_tr = torch.from_numpy(x_tr), torch.from_numpy(y_tr.astype(np.float32))
    xt_va, xt_te = torch.from_numpy(x_va).to(DEVICE), torch.from_numpy(x_te).to(DEVICE)
    best_sc, best_st, no_imp = -1.0, copy.deepcopy(model.state_dict()), 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xt_tr))
        for s in range(0, len(xt_tr), batch_size):
            idx = perm[s:s+batch_size]
            opt.zero_grad()
            out = model(xt_tr[idx].to(DEVICE)).squeeze(-1)  # (B, k)
            yb = yt_tr[idx].to(DEVICE).unsqueeze(1).expand_as(out)
            loss = F.binary_cross_entropy_with_logits(out, yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vp = torch.sigmoid(model(xt_va).squeeze(-1)).mean(dim=1).cpu().numpy()
        sc = roc_auc_score(y_va, vp)
        if sc > best_sc:
            best_sc, best_st, no_imp = sc, copy.deepcopy(model.state_dict()), 0
        else:
            no_imp += 1
            if no_imp >= 15:
                break
    model.load_state_dict(best_st)
    model.eval()
    with torch.no_grad():
        vp = torch.sigmoid(model(xt_va).squeeze(-1)).mean(dim=1).cpu().numpy()
        tp = torch.sigmoid(model(xt_te).squeeze(-1)).mean(dim=1).cpu().numpy()
    return vp, tp
''',
        ),
        (
            "code",
            r'''
def run_v4_benchmark(name: str, df: pd.DataFrame, split_col: str, group_col: str | None, n_inner: int = 5) -> dict:
    log(f"=== Running v4 Benchmark: {name} (N={len(df)}, {split_col}) ===")
    y_all = df["Binary_Label"].to_numpy()
    sidx_all = df["seq_idx"].to_numpy()
    folds = df[split_col].to_numpy()

    models = ["hiflow_v4", "plm_fusion_mlp", "xgb_bio", "lgb_bio", "cat_bio", "xgb_plm", "lgb_plm", "cat_plm"]
    if HAS_TABM:
        models.append("tabm_bio")
    if HAS_TABPFN:
        models.append("tabpfn_v2")

    oof_outer = {m: np.zeros(len(df), dtype=np.float32) for m in models + ["hiflow_v4_stack"]}

    for f in range(5):
        t0 = time.perf_counter()
        te_mask = folds == f
        tr_all_idx = np.where(~te_mask)[0]
        te_idx = np.where(te_mask)[0]
        df_tr = df.iloc[tr_all_idx].reset_index(drop=True)

        if group_col is not None:
            sp = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=42 + f)
            inner = list(sp.split(df_tr, df_tr["Binary_Label"], df_tr[group_col]))
        else:
            sp = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=42 + f)
            inner = list(sp.split(df_tr, df_tr["Binary_Label"]))

        inner_oof = {m: np.zeros(len(df_tr), dtype=np.float32) for m in models}
        te_sum = {m: np.zeros(len(te_idx), dtype=np.float32) for m in models}

        for inf_i, (tr_sub, va_sub) in enumerate(inner):
            tr_i, va_i = tr_all_idx[tr_sub], tr_all_idx[va_sub]
            tr_s, va_s, te_s = sidx_all[tr_i], sidx_all[va_i], sidx_all[te_idx]
            y_tr, y_va = y_all[tr_i], y_all[va_i]

            pp = fit_fold_preproc(tr_s, y_tr, top_k_mi=320)
            x_tr_qt, x_va_qt, x_te_qt = transform_g577(tr_s, pp, "qt"), transform_g577(va_s, pp, "qt"), transform_g577(te_s, pp, "qt")
            x_tr_mi, x_va_mi, x_te_mi = transform_g577(tr_s, pp, "qt_mi"), transform_g577(va_s, pp, "qt_mi"), transform_g577(te_s, pp, "qt_mi")

            # 1. HiFlow-v4
            tr_t, va_t, te_t = gather_seq_tensors(tr_s, pp), gather_seq_tensors(va_s, pp), gather_seq_tensors(te_s, pp)
            vp, tp = train_hiflow_v4_fold(tr_t, y_tr, va_t, y_va, te_t, seed=42 + f * 10 + inf_i)
            inner_oof["hiflow_v4"][va_sub], te_sum["hiflow_v4"] = vp, te_sum["hiflow_v4"] + tp / n_inner

            # 2. PLM Fusion MLP
            xm_tr = torch.from_numpy(np.concatenate([FULL_PLM_MEANMAX[tr_s], x_tr_qt], axis=1))
            xm_va = torch.from_numpy(np.concatenate([FULL_PLM_MEANMAX[va_s], x_va_qt], axis=1)).to(DEVICE)
            xm_te = torch.from_numpy(np.concatenate([FULL_PLM_MEANMAX[te_s], x_te_qt], axis=1)).to(DEVICE)
            torch.manual_seed(142 + f * 10 + inf_i)
            mlp = PLMFusionResMLP(xm_tr.shape[1]).to(DEVICE)
            ema_m = ModelEMA(mlp, decay=0.99)
            opt_m = torch.optim.AdamW(mlp.parameters(), lr=4e-4, weight_decay=2e-2)
            sched_m = torch.optim.lr_scheduler.CosineAnnealingLR(opt_m, T_max=50)
            yt_m = torch.from_numpy(y_tr.astype(np.float32))
            bsc, bst = -1.0, copy.deepcopy(ema_m.shadow.state_dict())
            for _ in range(50):
                mlp.train()
                perm = torch.randperm(len(xm_tr))
                for s in range(0, len(xm_tr), 64):
                    idx = perm[s:s+64]
                    opt_m.zero_grad()
                    loss = F.binary_cross_entropy_with_logits(mlp(xm_tr[idx].to(DEVICE)), yt_m[idx].to(DEVICE) * 0.94 + 0.03)
                    loss.backward()
                    opt_m.step()
                    ema_m.update(mlp)
                sched_m.step()
                ema_m.shadow.eval()
                with torch.no_grad():
                    sc = roc_auc_score(y_va, torch.sigmoid(ema_m.shadow(xm_va)).cpu().numpy())
                if sc > bsc:
                    bsc, bst = sc, copy.deepcopy(ema_m.shadow.state_dict())
            ema_m.shadow.load_state_dict(bst)
            ema_m.shadow.eval()
            with torch.no_grad():
                inner_oof["plm_fusion_mlp"][va_sub] = torch.sigmoid(ema_m.shadow(xm_va)).cpu().numpy()
                te_sum["plm_fusion_mlp"] += torch.sigmoid(ema_m.shadow(xm_te)).cpu().numpy() / n_inner

            # 3. Pure-Bio GBDTs (Quantile-scaled g577)
            xm = xgb.XGBClassifier(n_estimators=1000, max_depth=5, learning_rate=0.03, subsample=0.8, colsample_bytree=0.7, reg_alpha=0.3, reg_lambda=1.5, tree_method="hist", device="cuda", eval_metric="logloss", early_stopping_rounds=60, random_state=42)
            xm.fit(x_tr_qt, y_tr, eval_set=[(x_va_qt, y_va)], verbose=False)
            inner_oof["xgb_bio"][va_sub] = xm.predict_proba(x_va_qt)[:, 1]
            te_sum["xgb_bio"] += xm.predict_proba(x_te_qt)[:, 1] / n_inner

            lm = lgb.LGBMClassifier(n_estimators=1000, num_leaves=31, learning_rate=0.03, subsample=0.8, colsample_bytree=0.7, reg_alpha=0.3, reg_lambda=1.5, n_jobs=-1, random_state=42, verbose=-1)
            lm.fit(x_tr_qt, y_tr, eval_set=[(x_va_qt, y_va)], callbacks=[lgb.early_stopping(60, verbose=False)])
            inner_oof["lgb_bio"][va_sub] = lm.predict_proba(x_va_qt)[:, 1]
            te_sum["lgb_bio"] += lm.predict_proba(x_te_qt)[:, 1] / n_inner

            cm = CatBoostClassifier(iterations=1200, depth=6, learning_rate=0.04, l2_leaf_reg=4.0, task_type="GPU", random_seed=42, verbose=0)
            cm.fit(x_tr_qt, y_tr, eval_set=(x_va_qt, y_va), early_stopping_rounds=60, verbose=False)
            inner_oof["cat_bio"][va_sub] = cm.predict_proba(x_va_qt)[:, 1]
            te_sum["cat_bio"] += cm.predict_proba(x_te_qt)[:, 1] / n_inner

            # 4. PLM-SVD + Bio GBDTs
            tr_p, va_p, te_p = [x_tr_qt], [x_va_qt], [x_te_qt]
            for pool in PLM_POOLS_5:
                svd = TruncatedSVD(n_components=48, random_state=42)
                tr_p.append(svd.fit_transform(pool[tr_s]))
                va_p.append(svd.transform(pool[va_s]))
                te_p.append(svd.transform(pool[te_s]))
            xp_tr, xp_va, xp_te = np.concatenate(tr_p, axis=1), np.concatenate(va_p, axis=1), np.concatenate(te_p, axis=1)

            xm2 = xgb.XGBClassifier(n_estimators=1000, max_depth=5, learning_rate=0.03, subsample=0.8, colsample_bytree=0.5, reg_alpha=0.5, reg_lambda=2.0, tree_method="hist", device="cuda", eval_metric="logloss", early_stopping_rounds=60, random_state=42)
            xm2.fit(xp_tr, y_tr, eval_set=[(xp_va, y_va)], verbose=False)
            inner_oof["xgb_plm"][va_sub] = xm2.predict_proba(xp_va)[:, 1]
            te_sum["xgb_plm"] += xm2.predict_proba(xp_te)[:, 1] / n_inner

            lm2 = lgb.LGBMClassifier(n_estimators=1000, num_leaves=31, learning_rate=0.03, subsample=0.8, colsample_bytree=0.5, reg_alpha=0.5, reg_lambda=2.0, n_jobs=-1, random_state=42, verbose=-1)
            lm2.fit(xp_tr, y_tr, eval_set=[(xp_va, y_va)], callbacks=[lgb.early_stopping(60, verbose=False)])
            inner_oof["lgb_plm"][va_sub] = lm2.predict_proba(xp_va)[:, 1]
            te_sum["lgb_plm"] += lm2.predict_proba(xp_te)[:, 1] / n_inner

            cm2 = CatBoostClassifier(iterations=1200, depth=6, learning_rate=0.04, l2_leaf_reg=5.0, task_type="GPU", random_seed=42, verbose=0)
            cm2.fit(xp_tr, y_tr, eval_set=(xp_va, y_va), early_stopping_rounds=60, verbose=False)
            inner_oof["cat_plm"][va_sub] = cm2.predict_proba(xp_va)[:, 1]
            te_sum["cat_plm"] += cm2.predict_proba(xp_te)[:, 1] / n_inner

            # 5. TabM (ICLR 2025)
            if HAS_TABM:
                try:
                    vp_tm, tp_tm = train_tabm_fold(x_tr_mi, y_tr, x_va_mi, y_va, x_te_mi, seed=242 + f * 10 + inf_i)
                    inner_oof["tabm_bio"][va_sub] = vp_tm
                    te_sum["tabm_bio"] += tp_tm / n_inner
                except Exception as exc:
                    if inf_i == 0 and f == 0:
                        log(f"TabM runtime note: {exc}")

            # 6. TabPFN v2 (Nature 2025)
            if HAS_TABPFN:
                try:
                    # TabPFN v2 handles up to 500 features smoothly; use top 320 MI-selected features
                    tpfn = TabPFNClassifier(device="cuda")
                    tpfn.fit(x_tr_mi, y_tr)
                    inner_oof["tabpfn_v2"][va_sub] = tpfn.predict_proba(x_va_mi)[:, 1]
                    te_sum["tabpfn_v2"] += tpfn.predict_proba(x_te_mi)[:, 1] / n_inner
                except Exception as exc:
                    if inf_i == 0 and f == 0:
                        log(f"TabPFN runtime note: {exc}")

        for m in models:
            oof_outer[m][te_mask] = te_sum[m]

        # Level-2 logit stacker on active models
        active_m = [m for m in models if np.std(inner_oof[m]) > 1e-5]
        def to_logit(p):
            pc = np.clip(p, 1e-4, 1 - 1e-4)
            return np.log(pc / (1.0 - pc))
        X_m_tr = np.column_stack([to_logit(inner_oof[m]) for m in active_m])
        X_m_te = np.column_stack([to_logit(te_sum[m]) for m in active_m])
        meta = LogisticRegression(C=0.2, max_iter=1000)
        meta.fit(X_m_tr, y_all[tr_all_idx])
        oof_outer["hiflow_v4_stack"][te_mask] = meta.predict_proba(X_m_te)[:, 1]

        m_st = compute_binary_metrics(y_all[te_mask], oof_outer["hiflow_v4_stack"][te_mask])
        m_lg = compute_binary_metrics(y_all[te_mask], oof_outer["lgb_bio"][te_mask])
        log(f"  [{name} | Fold {f+1}/5] Stack={m_st['accuracy']:.4f} (AUC={m_st['auroc']:.4f}) | LGB_Bio={m_lg['accuracy']:.4f} ({time.perf_counter()-t0:.1f}s)")
        torch.cuda.empty_cache()

    res = {m: compute_binary_metrics(y_all, oof_outer[m]) for m in oof_outer if np.std(oof_outer[m]) > 1e-5}
    log(f"=== {name} FINAL SUMMARY ===")
    for m, met in res.items():
        log(f"  {m:18s} | Acc={met['accuracy']:.5f} | F1={met['f1']:.5f} | AUROC={met['auroc']:.5f} | MCC={met['mcc']:.5f}")
    return res

all_results = {}
all_results["clean40_splitA"] = run_v4_benchmark("clean40_splitA", s1_clean, "split_a_fold", None, n_inner=5)
all_results["clean40_splitB"] = run_v4_benchmark("clean40_splitB", s1_clean, "split_b_fold", "cluster_id", n_inner=5)
all_results["original_splitA"] = run_v4_benchmark("original_splitA", s1_df, "split_a_fold", None, n_inner=5)

(OUT_DIR / "v4_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
rows = []
for t_name, m_dict in all_results.items():
    for m_name, met in m_dict.items():
        rows.append({"task": t_name, "model": m_name, **{k: round(v, 5) for k, v in met.items() if isinstance(v, (int, float))}})
pd.DataFrame(rows).to_csv(OUT_DIR / "v4_summary.csv", index=False)
log("=== HiFlow-ACP v4 Complete! ===")
''',
        ),
    ]

    write_kaggle_notebook(
        out_dir=project_root / "kaggle_kernels" / "stage34_v4",
        slug="hiflow-acp-stage34-v4",
        title="HiFlow ACP Stage34 v4",
        nb_filename="hiflow_stage34_v4.ipynb",
        cells=cells,
        dataset_sources=["zahrrrrreee/hiflow-acp-workspace"],
        kernel_sources=["zahrrrrreee/hiflow-acp-stage2-plm"],
        enable_gpu=True,
        enable_internet=True,
    )


if __name__ == "__main__":
    build_stage34_v4_notebook(Path(__file__).resolve().parents[1])
