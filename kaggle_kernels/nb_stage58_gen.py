"""Generator for Kernel 3: Stages 5-8 Guided DFM, MO-DPO, Generative Baselines, and Biophysical/3D Validation."""

from __future__ import annotations

from pathlib import Path

from .nb_utils import write_kaggle_notebook


def build_stage58_gen_notebook(project_root: Path) -> None:
    cells = [
        (
            "markdown",
            "# HiFlow-ACP Stages 5-8: Guided Discrete Flow Matching, MO-DPO, Baselines & 3D Validation\n"
            "Trains Guided DFM (6-layer DiT/BiMamba + RoPE + AdaLN-Zero), fine-tunes via Multi-Objective DPO, "
            "benchmarks against UACD-ACPs Diffusion, Conditional WGAN-GP, Conditional VAE, and Unguided DFM "
            "(500 peptides per cancer type each), and validates top candidates via helical wheels & ESMFold 3D folding.",
        ),
        (
            "code",
            r'''
import copy
import gc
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
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ["TOKENIZERS_PARALLELISM"] = "false"

def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)

log("=== HiFlow-ACP Stages 5-8 Generation & Validation Starting ===")
subprocess.run(["nvidia-smi"], check=False)
assert torch.cuda.is_available(), "CUDA GPU is required!"
DEVICE = torch.device("cuda")
torch.manual_seed(42)
np.random.seed(42)

for pkg in ["biopython", "sentencepiece"]:
    mod = "Bio" if pkg == "biopython" else pkg
    try:
        __import__(mod)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)

input_root = Path("/kaggle/input")
ws_hits = list(input_root.rglob("unique_sequences.csv"))
plm_hits = list(input_root.rglob("plm_manifest.json"))
st34_hits = list(input_root.rglob("fast_stage1.pt"))
assert ws_hits and plm_hits and st34_hits, "Missing required upstream datasets/kernels!"

PROC_DIR = ws_hits[0].parent
PLM_DIR = plm_hits[0].parent
ST34_DIR = st34_hits[0].parent
SRC_PARENT = PROC_DIR.parent
for p in [PROC_DIR, SRC_PARENT, SRC_PARENT / "src"]:
    if (p / "hiflow_acp").exists() or (p / "src" / "hiflow_acp").exists():
        sys_p = str(p / "src") if (p / "src" / "hiflow_acp").exists() else str(p)
        if sys_p not in sys.path:
            sys.path.insert(0, sys_p)

from hiflow_acp import AA_TO_IDX, CANCER_TYPES, GEN_L_MAX, GEN_L_MIN, L_MAX, PAD_TOKEN_IDX
from hiflow_acp.biophysics import compute_global_descriptors, compute_residue_features, summarize_peptide_biophysics
from hiflow_acp.dfm_generator import (
    ConditionalVAE,
    ConditionalWGANGP,
    DFMDenoiser,
    UACDACPsFeatureDiffusion,
    compute_generation_diversity_novelty,
    decode_tokens,
    dfm_training_loss,
    encode_sequences,
    modpo_step_loss,
    normalized_levenshtein,
    plot_helical_wheels,
    sample_ctmc_euler,
)
from hiflow_acp.models import FastDistilledACPModel, ModelEMA

OUT_DIR = Path("/kaggle/working")
log(f"PROC_DIR={PROC_DIR} | ST34_DIR={ST34_DIR}")
''',
        ),
        (
            "code",
            r'''
# Load training ACPs (L in [8, 50]) and fast surrogate scoring oracles
s2_df = pd.read_csv(PROC_DIR / "stage2_single_splits.csv")
s2_df["len"] = s2_df["Sequence"].str.len()
train_gen_df = s2_df[(s2_df["len"] >= GEN_L_MIN) & (s2_df["len"] <= GEN_L_MAX)].reset_index(drop=True)
train_seqs = train_gen_df["Sequence"].tolist()
train_labels = train_gen_df["label"].to_numpy(dtype=np.int64)
x1_all, len_all = encode_sequences(train_seqs, max_len=GEN_L_MAX)
y_all = torch.from_numpy(train_labels)

# Store empirical length pool per cancer type for realistic conditional sampling
LEN_POOL = {c: train_gen_df[train_gen_df["label"] == c]["len"].to_numpy() for c in range(9)}
TRAIN_UNIQUE_ACPS = sorted(set(train_seqs))
log(f"Loaded {len(train_gen_df)} positive ACP training pairs ({len(TRAIN_UNIQUE_ACPS)} unique) in length [{GEN_L_MIN}, {GEN_L_MAX}]")

def load_fast_oracle(fname: str) -> tuple[FastDistilledACPModel, dict]:
    ckpt = torch.load(ST34_DIR / fname, map_location="cpu", weights_only=False)
    m = FastDistilledACPModel(num_outputs=ckpt["num_outputs"], task=ckpt["task"], d_model=192, dropout=0.2).to(DEVICE)
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    return m, ckpt["scalers"]

fast_s1, sc_s1 = load_fast_oracle("fast_stage1.pt")
fast_s2, sc_s2 = load_fast_oracle("fast_stage2_single.pt")
fast_s2ml, sc_s2ml = load_fast_oracle("fast_stage2_ml.pt")
fast_hemo, sc_hemo = load_fast_oracle("fast_hemo.pt")

manifest = json.loads((PLM_DIR / "plm_manifest.json").read_text(encoding="utf-8"))
CAUSAL_LM_ID = manifest["models"]["progen2"]["model_id"]
log(f"Loaded fast surrogate oracles + causal PPL scorer: {CAUSAL_LM_ID}")

def score_fast_oracles(seqs: list[str]) -> dict[str, np.ndarray]:
    if not seqs:
        return {}
    bio_res, mask, _ = compute_residue_features(seqs, max_len=L_MAX)
    g577, _ = compute_global_descriptors(seqs)
    toks = np.full((len(seqs), L_MAX), PAD_TOKEN_IDX, dtype=np.int64)
    for i, s in enumerate(seqs):
        for j, ch in enumerate(s[:L_MAX]):
            toks[i, j] = AA_TO_IDX[ch]

    def _run(mod, sc, task):
        r = ((bio_res - sc["res_mean"]) / sc["res_std"]) * mask[:, :, None]
        g = (g577 - sc["g577_mean"]) / sc["g577_std"]
        outs = []
        with torch.no_grad():
            for st in range(0, len(seqs), 256):
                ed = min(st + 256, len(seqs))
                lo = mod(
                    torch.from_numpy(toks[st:ed]).to(DEVICE),
                    torch.from_numpy(r[st:ed].astype(np.float32)).to(DEVICE),
                    torch.from_numpy(mask[st:ed]).to(DEVICE),
                    torch.from_numpy(g[st:ed].astype(np.float32)).to(DEVICE),
                )
                outs.append(F.softmax(lo, dim=-1).cpu().numpy() if task == "multiclass" else torch.sigmoid(lo).cpu().numpy())
        return np.concatenate(outs, axis=0)

    return {
        "p_acp": _run(fast_s1, sc_s1, "binary").reshape(-1),
        "p_c9": _run(fast_s2, sc_s2, "multiclass"),
        "p_ml": _run(fast_s2ml, sc_s2ml, "multilabel"),
        "p_hemo": _run(fast_hemo, sc_hemo, "binary").reshape(-1),
    }

# Load causal LM (ProGen2/ProtGPT2) once for perplexity scoring
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2LMHeadModel, GPT2Tokenizer
from transformers.modeling_utils import PreTrainedModel
if not hasattr(PreTrainedModel, "get_head_mask"):
    PreTrainedModel.get_head_mask = lambda self, head_mask, num_hidden_layers, is_attention_chunked=False: [None] * num_hidden_layers
IS_PROGEN = "progen2" in CAUSAL_LM_ID.lower()
if IS_PROGEN:
    pg_tok = AutoTokenizer.from_pretrained(CAUSAL_LM_ID, trust_remote_code=True)
    pg_mod = AutoModelForCausalLM.from_pretrained(CAUSAL_LM_ID, trust_remote_code=True, torch_dtype=torch.float16).to(DEVICE).eval()
else:
    pg_tok = GPT2Tokenizer.from_pretrained(CAUSAL_LM_ID)
    pg_mod = GPT2LMHeadModel.from_pretrained(CAUSAL_LM_ID, torch_dtype=torch.float16).to(DEVICE).eval()
if pg_tok.pad_token is None:
    pg_tok.pad_token = pg_tok.eos_token or "<|endoftext|>"
pg_tok.padding_side = "right"

@torch.no_grad()
def score_perplexity(seqs: list[str], batch_size: int = 64) -> np.ndarray:
    ppls = np.zeros(len(seqs), dtype=np.float32)
    txts = [f"1{s}2" if IS_PROGEN else f"<|endoftext|>\n{s}\n<|endoftext|>" for s in seqs]
    for st in range(0, len(txts), batch_size):
        ed = min(st + batch_size, len(txts))
        enc = pg_tok(txts[st:ed], return_tensors="pt", padding=True).to(DEVICE)
        ids = enc["input_ids"]
        attn = enc["attention_mask"]
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = pg_mod(input_ids=ids, attention_mask=attn).logits.float()
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = ids[:, 1:].contiguous()
        shift_mask = attn[:, 1:].float().contiguous()
        loss_tok = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="none",
        ).view_as(shift_labels)
        seq_loss = (loss_tok * shift_mask).sum(dim=1) / shift_mask.sum(dim=1).clamp(min=1.0)
        ppls[st:ed] = torch.exp(seq_loss.clamp(max=15.0)).cpu().numpy()
    return ppls
''',
        ),
        (
            "code",
            r'''
# Stage 5: Train Guided Discrete Flow Matching (6-layer DiT/BiMamba, 300 epochs, EMA 0.999)
log("--- Stage 5: Training 6-layer DiT/BiMamba DFM (300 epochs) ---")
dfm = DFMDenoiser(num_classes=9, d_model=256, num_layers=6, num_heads=8, max_len=GEN_L_MAX, dropout=0.1).to(DEVICE)
dfm_ema = ModelEMA(dfm, decay=0.999)
opt_dfm = torch.optim.AdamW(dfm.parameters(), lr=1e-4, weight_decay=1e-2)

N_TR = len(x1_all)
EPOCHS_DFM = 300
BS_DFM = 64
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt_dfm, T_max=EPOCHS_DFM * max(1, math.ceil(N_TR / BS_DFM)), eta_min=1e-6)

scaler_dfm = torch.amp.GradScaler("cuda")
t0 = time.perf_counter()
for ep in range(1, EPOCHS_DFM + 1):
    dfm.train()
    perm = torch.randperm(N_TR)
    ep_losses = []
    for st in range(0, N_TR, BS_DFM):
        idx = perm[st : st + BS_DFM]
        opt_dfm.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = dfm_training_loss(dfm, x1_all[idx].to(DEVICE), y_all[idx].to(DEVICE), len_all[idx].to(DEVICE), cfg_drop_prob=0.15)
        scaler_dfm.scale(loss).backward()
        scaler_dfm.unscale_(opt_dfm)
        torch.nn.utils.clip_grad_norm_(dfm.parameters(), 1.0)
        scaler_dfm.step(opt_dfm)
        scaler_dfm.update()
        scheduler.step()
        dfm_ema.update(dfm)
        ep_losses.append(float(loss.item()))
    if ep % 50 == 0 or ep == 1:
        log(f"  [DFM Epoch {ep}/{EPOCHS_DFM}] loss={np.mean(ep_losses):.4f} | elapsed={time.perf_counter()-t0:.1f}s")

unguided_dfm = copy.deepcopy(dfm_ema.shadow).eval()
torch.save(unguided_dfm.state_dict(), OUT_DIR / "dfm_pre_dpo.pt")
log("Saved pre-DPO DFM checkpoint: dfm_pre_dpo.pt")
''',
        ),
        (
            "code",
            r'''
# Stage 6: Multi-Objective Direct Preference Optimization (MO-DPO)
log("--- Stage 6: Sampling Candidates & Running MO-DPO Fine-Tuning ---")
rng = np.random.default_rng(42)

def sample_target_lengths(cancer_idx: int, count: int) -> torch.Tensor:
    pool = LEN_POOL[cancer_idx]
    return torch.from_numpy(rng.choice(pool, size=count, replace=True).astype(np.int64))

CAND_PER_CLASS = 1200  # 10,800 candidates across 9 cancer types
pref_pos_x, pref_pos_l, pref_neg_x, pref_neg_l, pref_y = [], [], [], [], []

for c in range(9):
    lens_c = sample_target_lengths(c, CAND_PER_CLASS)
    toks_c = []
    for st in range(0, CAND_PER_CLASS, 200):
        ed = min(st + 200, CAND_PER_CLASS)
        toks_c.append(sample_ctmc_euler(unguided_dfm, ed - st, c, lens_c[st:ed], steps=25, cfg_scale=2.0, temperature=0.9))
    toks_cat = torch.cat(toks_c, dim=0)
    seqs_c = decode_tokens(toks_cat, lens_c)

    sc_dict = score_fast_oracles(seqs_c)
    ppls_c = score_perplexity(seqs_c)
    novs_c = np.array([min(normalized_levenshtein(s, tr) for tr in TRAIN_UNIQUE_ACPS) if s not in TRAIN_UNIQUE_ACPS else 0.0 for s in seqs_c], dtype=np.float32)

    p1 = np.clip(sc_dict["p_acp"], 1e-5, 1.0)
    p2 = np.clip(0.5 * sc_dict["p_c9"][:, c] + 0.5 * sc_dict["p_ml"][:, c], 1e-5, 1.0)
    phe = sc_dict["p_hemo"]
    reward = 1.0 * np.log(p1) + 1.5 * np.log(p2) - 1.5 * phe - 0.3 * np.log(np.clip(ppls_c, 1.0, 1e5)) + 0.5 * novs_c

    # Pair top 20% (x+) and bottom 20% (x-) within class c
    k_top = max(1, int(0.20 * CAND_PER_CLASS))
    order = np.argsort(reward)
    neg_idx = order[:k_top].copy()
    pos_idx = order[-k_top:][::-1].copy()
    pref_pos_x.append(toks_cat[pos_idx].cpu())
    pref_pos_l.append(lens_c[pos_idx].cpu())
    pref_neg_x.append(toks_cat[neg_idx].cpu())
    pref_neg_l.append(lens_c[neg_idx].cpu())
    pref_y.append(torch.full((k_top,), c, dtype=torch.long))
    log(f"  [MO-DPO Scoring | Class {c} {CANCER_TYPES[c]}] mean_R={reward.mean():.3f}, top20%_R={reward[pos_idx].mean():.3f}, p_acp={p1[pos_idx].mean():.3f}, p_hemo={phe[pos_idx].mean():.3f}")

px_t = torch.cat(pref_pos_x, dim=0)
pl_t = torch.cat(pref_pos_l, dim=0)
nx_t = torch.cat(pref_neg_x, dim=0)
nl_t = torch.cat(pref_neg_l, dim=0)
py_t = torch.cat(pref_y, dim=0)

policy_dfm = copy.deepcopy(unguided_dfm).to(DEVICE)
for p in policy_dfm.parameters():
    p.requires_grad_(True)
ref_dfm = copy.deepcopy(unguided_dfm).to(DEVICE).eval()
for p in ref_dfm.parameters():
    p.requires_grad_(False)

opt_dpo = torch.optim.AdamW(policy_dfm.parameters(), lr=2e-5, weight_decay=1e-2)
scaler_dpo = torch.amp.GradScaler("cuda")
N_PAIRS = len(px_t)
for ep in range(1, 21):
    policy_dfm.train()
    perm = torch.randperm(N_PAIRS)
    ep_l = []
    for st in range(0, N_PAIRS, 32):
        idx = perm[st : st + 32]
        opt_dpo.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = modpo_step_loss(
                policy_dfm, ref_dfm,
                px_t[idx].to(DEVICE), pl_t[idx].to(DEVICE),
                nx_t[idx].to(DEVICE), nl_t[idx].to(DEVICE),
                py_t[idx].to(DEVICE),
                beta=0.1, n_mc=4, sft_weight=0.05,
            )
        scaler_dpo.scale(loss).backward()
        scaler_dpo.unscale_(opt_dpo)
        torch.nn.utils.clip_grad_norm_(policy_dfm.parameters(), 1.0)
        scaler_dpo.step(opt_dpo)
        scaler_dpo.update()
        ep_l.append(float(loss.item()))
    if ep % 5 == 0 or ep == 1:
        log(f"  [MO-DPO Epoch {ep}/20] loss={np.mean(ep_l):.4f}")

policy_dfm.eval()
torch.save(policy_dfm.state_dict(), OUT_DIR / "dfm_modpo.pt")
log("Saved MO-DPO fine-tuned policy: dfm_modpo.pt")
''',
        ),
        (
            "code",
            r'''
# Stage 7: Train Generative Baselines (UACD-ACPs DDPM, Conditional VAE, Conditional WGAN-GP)
log("--- Stage 7: Training Generative Baselines ---")

# 1. UACD-ACPs continuous feature diffusion (normalized AA index projection + modulo-20 decoding)
x_cont = torch.zeros((N_TR, GEN_L_MAX), dtype=torch.float32)
for i in range(N_TR):
    L = int(len_all[i])
    x_cont[i, :L] = (x1_all[i, :L].float() + 0.5) / 20.0
x_cont = (x_cont - x_cont.mean()) / x_cont.std().clamp(min=1e-5)

uacd_diff = UACDACPsFeatureDiffusion(feat_dim=GEN_L_MAX, timesteps=100, hidden_dim=256).to(DEVICE)
opt_ud = torch.optim.Adam(uacd_diff.parameters(), lr=3e-4)
for ep in range(1, 201):
    uacd_diff.train()
    perm = torch.randperm(N_TR)
    for st in range(0, N_TR, 64):
        idx = perm[st : st + 64]
        opt_ud.zero_grad()
        l_ud = uacd_diff.training_loss(x_cont[idx].to(DEVICE))
        l_ud.backward()
        opt_ud.step()
log("  Trained UACD-ACPs Continuous DDPM baseline.")

# 2. Conditional VAE
cvae = ConditionalVAE(num_classes=9, max_len=GEN_L_MAX, latent_dim=64, hidden_dim=192).to(DEVICE)
opt_vae = torch.optim.AdamW(cvae.parameters(), lr=3e-4, weight_decay=1e-2)
for ep in range(1, 181):
    cvae.train()
    perm = torch.randperm(N_TR)
    kl_w = min(0.05, 0.05 * ep / 40.0)
    for st in range(0, N_TR, 64):
        idx = perm[st : st + 64]
        opt_vae.zero_grad()
        l_v = cvae.training_loss(x1_all[idx].to(DEVICE), y_all[idx].to(DEVICE), len_all[idx].to(DEVICE), kl_weight=kl_w)
        l_v.backward()
        opt_vae.step()
log("  Trained Conditional VAE baseline.")

# 3. Conditional WGAN-GP
wgan = ConditionalWGANGP(num_classes=9, max_len=GEN_L_MAX, z_dim=64).to(DEVICE)
opt_g = torch.optim.Adam(list(wgan.gen.parameters()) + list(wgan.gen_conv.parameters()) + list(wgan.y_emb.parameters()) + list(wgan.l_emb.parameters()), lr=1e-4, betas=(0.0, 0.9))
opt_c = torch.optim.Adam(list(wgan.critic_conv.parameters()) + list(wgan.critic_head.parameters()), lr=1e-4, betas=(0.0, 0.9))
one_hot_real = F.one_hot(x1_all.clamp(0, 19), num_classes=20).float()

for ep in range(1, 151):
    wgan.train()
    perm = torch.randperm(N_TR)
    for st in range(0, N_TR, 64):
        idx = perm[st : st + 64]
        xb = one_hot_real[idx].to(DEVICE)
        yb = y_all[idx].to(DEVICE)
        lb = len_all[idx].to(DEVICE)
        for _ in range(3):
            z = torch.randn(len(idx), 64, device=DEVICE)
            fake = wgan.generate_relaxed(z, yb, lb).detach()
            c_real = wgan.critique(xb, yb, lb).mean()
            c_fake = wgan.critique(fake, yb, lb).mean()
            gp = wgan.gradient_penalty(xb, fake, yb, lb)
            c_loss = c_fake - c_real + 10.0 * gp
            opt_c.zero_grad()
            c_loss.backward()
            opt_c.step()
        z = torch.randn(len(idx), 64, device=DEVICE)
        fake = wgan.generate_relaxed(z, yb, lb)
        g_loss = -wgan.critique(fake, yb, lb).mean()
        opt_g.zero_grad()
        g_loss.backward()
        opt_g.step()
log("  Trained Conditional WGAN-GP baseline.")
''',
        ),
        (
            "code",
            r'''
# Generate 500 peptides per cancer type (4,500 per method) & run full comparative evaluation
log("--- Evaluating All 5 Generative Methods (500 peptides/cancer type each = 4,500 each) ---")
N_PER_CANCER = 500
generated_records = {}

def generate_for_method(method_name: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    seqs_all, labels_all, lens_all = [], [], []
    for c in range(9):
        lc = sample_target_lengths(c, N_PER_CANCER)
        if method_name == "uacd_diffusion":
            sc_list = uacd_diff.sample_sequences(lc)
        elif method_name == "cond_wgan_gp":
            sc_list = wgan.sample_sequences(c, lc)
        elif method_name == "cond_vae":
            sc_list = cvae.sample_sequences(c, lc)
        elif method_name == "unguided_dfm":
            toks = torch.cat([sample_ctmc_euler(unguided_dfm, 250, c, lc[:250], steps=25, cfg_scale=0.0, temperature=0.95),
                              sample_ctmc_euler(unguided_dfm, 250, c, lc[250:], steps=25, cfg_scale=0.0, temperature=0.95)], dim=0)
            sc_list = decode_tokens(toks, lc)
        elif method_name == "hiflow_dfm_modpo":
            toks = torch.cat([sample_ctmc_euler(policy_dfm, 250, c, lc[:250], steps=25, cfg_scale=2.0, temperature=0.85),
                              sample_ctmc_euler(policy_dfm, 250, c, lc[250:], steps=25, cfg_scale=2.0, temperature=0.85)], dim=0)
            sc_list = decode_tokens(toks, lc)
        else:
            raise ValueError(method_name)
        seqs_all.extend(sc_list)
        labels_all.extend([c] * N_PER_CANCER)
        lens_all.extend(lc.tolist())
    return seqs_all, np.array(labels_all), np.array(lens_all)

METHODS = ["uacd_diffusion", "cond_wgan_gp", "cond_vae", "unguided_dfm", "hiflow_dfm_modpo"]
gen_summary = {}
hiflow_full_df = None

for mname in METHODS:
    seqs_m, lbls_m, lens_m = generate_for_method(mname)
    div_nov = compute_generation_diversity_novelty(seqs_m, TRAIN_UNIQUE_ACPS, lens_m.tolist())
    sc_m = score_fast_oracles(seqs_m)
    ppl_m = score_perplexity(seqs_m)

    p_acp = sc_m["p_acp"]
    p_c9 = sc_m["p_c9"]
    p_ml = sc_m["p_ml"]
    p_he = sc_m["p_hemo"]

    pred_c9 = np.argmax(p_c9, axis=1)
    target_ml_prob = np.array([p_ml[i, lbls_m[i]] for i in range(len(seqs_m))])
    target_c9_prob = np.array([p_c9[i, lbls_m[i]] for i in range(len(seqs_m))])
    top3_acc = float(np.mean([lbls_m[i] in np.argsort(p_c9[i])[-3:] for i in range(len(seqs_m))]))

    metrics_m = {
        **div_nov,
        "progen2_ppl_mean": round(float(np.mean(ppl_m)), 3),
        "progen2_ppl_median": round(float(np.median(ppl_m)), 3),
        "stage1_acp_pass_rate": round(float(np.mean(p_acp >= 0.5)), 4),
        "stage1_p_acp_mean": round(float(np.mean(p_acp)), 4),
        "stage2_target_acc_top1": round(float(np.mean(pred_c9 == lbls_m)), 4),
        "stage2_target_acc_top3": round(top3_acc, 4),
        "stage2_target_multilabel_prob_mean": round(float(np.mean(target_ml_prob)), 4),
        "predicted_hemolysis_rate": round(float(np.mean(p_he >= 0.5)), 4),
        "predicted_hemolysis_prob_mean": round(float(np.mean(p_he)), 4),
        "safe_active_yield": round(float(np.mean((p_acp >= 0.5) & (p_he < 0.5))), 4),
    }
    gen_summary[mname] = metrics_m
    log(f"  [{mname}] ACP_pass={metrics_m['stage1_acp_pass_rate']:.3f} | S2_Top1={metrics_m['stage2_target_acc_top1']:.3f} | S2_ML={metrics_m['stage2_target_multilabel_prob_mean']:.3f} | Hemo={metrics_m['predicted_hemolysis_rate']:.3f} | PPL={metrics_m['progen2_ppl_mean']:.2f} | Nov={metrics_m['novelty_mean']:.3f}")

    if mname == "hiflow_dfm_modpo":
        novs = np.array([min(normalized_levenshtein(s, tr) for tr in TRAIN_UNIQUE_ACPS) if s not in TRAIN_UNIQUE_ACPS else 0.0 for s in seqs_m])
        hiflow_full_df = pd.DataFrame({
            "Sequence": seqs_m,
            "target_label": lbls_m,
            "target_cancer": [CANCER_TYPES[i] for i in lbls_m],
            "length": lens_m,
            "p_acp": p_acp,
            "p_target_c9": target_c9_prob,
            "p_target_ml": target_ml_prob,
            "p_hemo": p_he,
            "progen2_ppl": ppl_m,
            "novelty": novs,
        })
        hiflow_full_df["composite_reward"] = (
            1.0 * np.log(np.clip(p_acp, 1e-5, 1.0))
            + 1.5 * np.log(np.clip(0.5 * target_c9_prob + 0.5 * target_ml_prob, 1e-5, 1.0))
            - 1.5 * p_he
            - 0.3 * np.log(np.clip(ppl_m, 1.0, 1e5))
            + 0.5 * novs
        )
        hiflow_full_df.to_csv(OUT_DIR / "hiflow_generated_4500.csv", index=False)

gen_df = pd.DataFrame.from_dict(gen_summary, orient="index")
gen_df.to_csv(OUT_DIR / "generative_comparison.csv")
(OUT_DIR / "generative_results.json").write_text(json.dumps(gen_summary, indent=2), encoding="utf-8")
''',
        ),
        (
            "code",
            r'''
# Stage 8: Top-3 Candidate Selection per Cancer Type, Helical Wheels, and ESMFold 3D Validation
log("--- Stage 8: Biophysical Profiling, Helical Wheels, and ESMFold 3D Structure Prediction ---")
del pg_mod
gc.collect()
torch.cuda.empty_cache()

top_rows = []
for c in range(9):
    sub = hiflow_full_df[
        (hiflow_full_df["target_label"] == c)
        & (hiflow_full_df["p_acp"] >= 0.80)
        & (hiflow_full_df["p_hemo"] < 0.35)
        & (hiflow_full_df["novelty"] >= 0.25)
    ].sort_values("composite_reward", ascending=False)
    if len(sub) < 3:
        sub = hiflow_full_df[(hiflow_full_df["target_label"] == c) & (hiflow_full_df["novelty"] > 0)].sort_values("composite_reward", ascending=False)
    sub = sub.drop_duplicates("Sequence").head(3)
    for rank, (_, r) in enumerate(sub.iterrows(), 1):
        bio_sum = summarize_peptide_biophysics(r["Sequence"])
        row_d = {**r.to_dict(), "rank": rank, **bio_sum}
        top_rows.append(row_d)

top27_df = pd.DataFrame(top_rows).reset_index(drop=True)

# Plot helical wheels for the #1 candidate of each of the 9 cancer types
top9 = top27_df[top27_df["rank"] == 1].reset_index(drop=True)
wheel_titles = [f"{r['target_cancer'].split()[0]} (L={int(r['length'])}, μH={r['mu_h_alpha']:.2f})" for _, r in top9.iterrows()]
plot_helical_wheels(top9["Sequence"].tolist(), wheel_titles, OUT_DIR / "helical_wheels_top9.png")
log("Saved helical_wheels_top9.png")

# Fold top candidates using ESMFold (ESM Atlas API) and parse per-residue pLDDT
pdb_dir = OUT_DIR / "pdb_structures"
pdb_dir.mkdir(exist_ok=True)

def fold_with_esmatlas(seq: str) -> tuple[float | None, str | None]:
    url = "https://api.esmatlas.com/foldSequence/v1/pdb/"
    for attempt in range(2):
        try:
            resp = requests.post(url, data=seq, timeout=45)
            if resp.status_code == 200 and "ATOM" in resp.text:
                ca_bfactors = []
                for line in resp.text.splitlines():
                    if line.startswith("ATOM") and line[12:16].strip() == "CA":
                        bf = float(line[60:66].strip())
                        ca_bfactors.append(bf)
                if ca_bfactors:
                    # ESM Atlas returns pLDDT in [0, 1] or [0, 100]; normalize to 0-100 scale
                    mean_p = float(np.mean(ca_bfactors))
                    if mean_p <= 1.0:
                        mean_p *= 100.0
                    return round(mean_p, 2), resp.text
        except Exception as exc:
            log(f"  ESMFold API attempt {attempt+1} error for len={len(seq)}: {exc}")
        time.sleep(1.5)
    return None, None

plddts = []
pdb_files = []
for idx, r in top27_df.iterrows():
    if r["rank"] <= 2:  # Fold top 2 per cancer type = 18 structures
        plddt, pdb_txt = fold_with_esmatlas(r["Sequence"])
        if pdb_txt:
            cname_short = r["target_cancer"].split()[0].lower()
            pfile = pdb_dir / f"c{int(r['target_label'])}_{cname_short}_rank{int(r['rank'])}.pdb"
            pfile.write_text(pdb_txt, encoding="utf-8")
            pdb_files.append(pfile.name)
        else:
            pdb_files.append("")
        plddts.append(plddt)
        log(f"  [ESMFold {idx+1}/{len(top27_df)}] {r['target_cancer']} rank={int(r['rank'])} len={int(r['length'])} -> pLDDT={plddt}")
    else:
        plddts.append(None)
        pdb_files.append("")

top27_df["esmfold_plddt"] = plddts
top27_df["pdb_file"] = pdb_files
top27_df.to_csv(OUT_DIR / "stage8_top_candidates.csv", index=False)

# Generative comparison bar plot
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
m_names = list(gen_summary.keys())
for ax, (met, ttl) in zip(axes, [
    ("stage1_acp_pass_rate", "Stage-1 ACP Pass Rate (Higher Better)"),
    ("stage2_target_acc_top1", "Stage-2 Target Cancer Acc (Higher Better)"),
    ("predicted_hemolysis_rate", "Predicted Hemolysis Rate (Lower Better)"),
]):
    vals = [gen_summary[m][met] for m in m_names]
    cols = ["#16A34A" if m == "hiflow_dfm_modpo" else "#94A3B8" for m in m_names]
    ax.barh(m_names, vals, color=cols)
    ax.set_title(ttl, fontsize=10, fontweight="bold")
    ax.invert_yaxis()
fig.tight_layout()
fig.savefig(OUT_DIR / "generative_comparison.png", dpi=200)
plt.close(fig)

log("=== STAGES 5-8 GENERATION & VALIDATION COMPLETED SUCCESSFULLY! ===")
print(gen_df.to_string(), flush=True)
''',
        ),
    ]

    write_kaggle_notebook(
        out_dir=project_root / "kaggle_kernels" / "stage58_gen",
        slug="hiflow-acp-stage58-gen",
        title="HiFlow ACP Stage58 Gen",
        nb_filename="hiflow_stage58_gen.ipynb",
        cells=cells,
        dataset_sources=["zahrrrrreee/hiflow-acp-workspace"],
        kernel_sources=["zahrrrrreee/hiflow-acp-stage2-plm", "zahrrrrreee/hiflow-acp-stage34-train"],
        enable_gpu=True,
        enable_internet=True,
    )
