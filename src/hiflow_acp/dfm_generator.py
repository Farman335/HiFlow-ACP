"""Stages 5-8: Guided Discrete Flow Matching (DFM), MO-DPO, Generative Baselines, and Biophysical/3D Plots."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import (
    AA_TO_IDX,
    CANONICAL_AAS,
    DFM_VOCAB_SIZE,
    GEN_L_MAX,
    GEN_L_MIN,
    MASK_TOKEN_IDX,
    PAD_TOKEN_IDX,
)
from .models import BiMambaBlock, RMSNorm


def encode_sequences(seqs: Sequence[str], max_len: int = GEN_L_MAX) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode canonical sequences into (N, max_len) token IDs and integer lengths."""
    n = len(seqs)
    tokens = torch.full((n, max_len), PAD_TOKEN_IDX, dtype=torch.long)
    lengths = torch.zeros(n, dtype=torch.long)
    for i, s in enumerate(seqs):
        s_clean = "".join(ch for ch in str(s).strip().upper() if ch in AA_TO_IDX)[:max_len]
        L = len(s_clean)
        lengths[i] = L
        for j, ch in enumerate(s_clean):
            tokens[i, j] = AA_TO_IDX[ch]
    return tokens, lengths


def decode_tokens(tokens: torch.Tensor, lengths: torch.Tensor | None = None) -> list[str]:
    """Decode token tensor (N, max_len) back into canonical amino acid strings."""
    seqs: list[str] = []
    arr = tokens.detach().cpu().numpy()
    lens = lengths.detach().cpu().numpy() if lengths is not None else None
    for i, row in enumerate(arr):
        limit = int(lens[i]) if lens is not None else len(row)
        chars = []
        for idx in row[:limit]:
            if 0 <= idx < 20:
                chars.append(CANONICAL_AAS[int(idx)])
            elif idx == PAD_TOKEN_IDX:
                break
        seqs.append("".join(chars))
    return seqs


def sample_dfm_xt(x1: torch.Tensor, lengths: torch.Tensor, t: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample intermediate discrete flow state x_t in CTMC masking path."""
    bsz, seq_len = x1.shape
    device = x1.device
    if t is None:
        t = torch.rand(bsz, device=device).clamp(0.01, 0.99)
    pos = torch.arange(seq_len, device=device).unsqueeze(0)
    valid_mask = pos < lengths.unsqueeze(1)

    keep_prob = t.unsqueeze(1).expand(bsz, seq_len)
    keep = torch.rand((bsz, seq_len), device=device) < keep_prob
    xt = torch.where(valid_mask, torch.where(keep, x1, torch.full_like(x1, MASK_TOKEN_IDX)), torch.full_like(x1, PAD_TOKEN_IDX))
    masked_pos = valid_mask & (xt == MASK_TOKEN_IDX)
    return xt, t, masked_pos


def _build_rope_cache(seq_len: int, head_dim: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    pos = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, L, D)
    half = x.size(-1) // 2
    x1, x2 = x[..., :half], x[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos.unsqueeze(0).unsqueeze(0) + rotated * sin.unsqueeze(0).unsqueeze(0)


class DiTBiMambaBlock(nn.Module):
    """Hybrid DiT Self-Attention (RoPE) + BiMamba block with AdaLN-Zero conditioning."""

    def __init__(self, d_model: int = 256, num_heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.attn_out = nn.Linear(d_model, d_model, bias=False)

        self.bimamba = BiMambaBlock(d_model=d_model, d_state=16, d_conv=4, expand=2, dropout=dropout)

        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        # 6 modulation vectors: shift1, scale1, gate1, shift2, scale2, gate2
        self.ada_ln = nn.Sequential(nn.SiLU(), nn.Linear(d_model, d_model * 6))
        nn.init.zeros_(self.ada_ln[1].weight)
        nn.init.zeros_(self.ada_ln[1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        valid_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada_ln(cond).unsqueeze(1).chunk(6, dim=-1)
        bsz, seq_len, _ = x.shape

        # 1. RoPE Self-Attention with AdaLN-Zero
        h = self.norm1(x) * (1.0 + scale1) + shift1
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        attn_scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        pad_mask = (valid_mask < 0.5).unsqueeze(1).unsqueeze(2)
        attn_scores = attn_scores.masked_fill(pad_mask, -1e4)
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_ctx = (attn_probs @ v).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        x = x + gate1 * self.attn_out(attn_ctx) * valid_mask.unsqueeze(-1)

        # 2. BiMamba local/long-range scan
        x = self.bimamba(x, valid_mask)

        # 3. AdaLN-Zero Feed-Forward MLP
        h2 = self.norm2(x) * (1.0 + scale2) + shift2
        x = x + gate2 * self.mlp(h2) * valid_mask.unsqueeze(-1)
        return x


class DFMDenoiser(nn.Module):
    """6-layer DiT/BiMamba Discrete Flow Matching denoiser with CFG conditioning."""

    def __init__(
        self,
        num_classes: int = 9,
        d_model: int = 256,
        num_layers: int = 6,
        num_heads: int = 8,
        max_len: int = GEN_L_MAX,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.null_class_idx = num_classes
        self.d_model = d_model
        self.num_heads = num_heads
        self.max_len = max_len

        self.tok_emb = nn.Embedding(DFM_VOCAB_SIZE, d_model, padding_idx=PAD_TOKEN_IDX)
        self.class_emb = nn.Embedding(num_classes + 1, d_model)
        self.len_emb = nn.Embedding(max_len + 2, d_model)
        self.time_mlp = nn.Sequential(
            nn.Linear(64, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.cond_proj = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        self.blocks = nn.ModuleList(
            [DiTBiMambaBlock(d_model=d_model, num_heads=num_heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, d_model * 2))
        self.out_head = nn.Linear(d_model, 20)

    def _sinusoidal_time(self, t: torch.Tensor) -> torch.Tensor:
        half = 32
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device).float() / half)
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * 100.0
        return torch.cat([args.sin(), args.cos()], dim=-1)

    def forward(
        self,
        xt: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Predict clean canonical AA logits (B, L, 20) given noisy tokens x_t, time t, label y, length L."""
        valid_mask = (xt != PAD_TOKEN_IDX).float()
        t_emb = self.time_mlp(self._sinusoidal_time(t))
        y_emb = self.class_emb(y.long().clamp(0, self.num_classes))
        l_emb = self.len_emb(lengths.long().clamp(0, self.max_len))
        cond = self.cond_proj(torch.cat([t_emb, y_emb, l_emb], dim=-1))

        x = self.tok_emb(xt) * valid_mask.unsqueeze(-1)
        cos, sin = _build_rope_cache(xt.size(1), self.d_model // self.num_heads, xt.device)
        for blk in self.blocks:
            x = blk(x, cond, valid_mask, cos, sin)

        shift, scale = self.final_ada(cond).unsqueeze(1).chunk(2, dim=-1)
        h = self.final_norm(x) * (1.0 + scale) + shift
        return self.out_head(h)


def dfm_training_loss(
    model: DFMDenoiser,
    x1: torch.Tensor,
    y: torch.Tensor,
    lengths: torch.Tensor,
    cfg_drop_prob: float = 0.15,
) -> torch.Tensor:
    """Compute weighted CTMC cross-entropy loss over masked positions with CFG label dropout."""
    xt, t, masked_pos = sample_dfm_xt(x1, lengths)
    if cfg_drop_prob > 0.0:
        drop = torch.rand(y.size(0), device=y.device) < cfg_drop_prob
        y_in = torch.where(drop, torch.full_like(y, model.null_class_idx), y)
    else:
        y_in = y

    logits = model(xt, t, y_in, lengths)  # (B, L, 20)
    weights = (1.0 / (1.0 - t + 1e-2)).clamp(max=20.0).unsqueeze(1)
    safe_targets = torch.where(masked_pos, x1, torch.zeros_like(x1))
    ce = F.cross_entropy(logits.view(-1, 20), safe_targets.view(-1), reduction="none").view_as(x1)
    mask_f = masked_pos.float()
    return (ce * weights * mask_f).sum() / mask_f.sum().clamp(min=1.0)


@torch.no_grad()
def sample_ctmc_euler(
    model: DFMDenoiser,
    num_samples: int,
    cancer_label: int,
    lengths: torch.Tensor,
    steps: int = 25,
    cfg_scale: float = 2.0,
    temperature: float = 0.9,
) -> torch.Tensor:
    """25-step CTMC Euler sampler with Classifier-Free Guidance (CFG)."""
    model.eval()
    device = next(model.parameters()).device
    max_len = model.max_len
    lengths = lengths.to(device).long()

    pos = torch.arange(max_len, device=device).unsqueeze(0)
    valid = pos < lengths.unsqueeze(1)
    xt = torch.where(valid, torch.full((num_samples, max_len), MASK_TOKEN_IDX, device=device), torch.full((num_samples, max_len), PAD_TOKEN_IDX, device=device))

    y_cond = torch.full((num_samples,), int(cancer_label), dtype=torch.long, device=device)
    y_null = torch.full((num_samples,), model.null_class_idx, dtype=torch.long, device=device)

    dt = 1.0 / steps
    for step in range(steps):
        t_val = step * dt
        t = torch.full((num_samples,), max(t_val, 1e-3), device=device)
        if cfg_scale == 0.0:
            logits = model(xt, t, y_null, lengths)
        elif cfg_scale == 1.0:
            logits = model(xt, t, y_cond, lengths)
        else:
            logits_cond = model(xt, t, y_cond, lengths)
            logits_null = model(xt, t, y_null, lengths)
            logits = logits_null + cfg_scale * (logits_cond - logits_null)

        probs = F.softmax(logits / max(temperature, 1e-3), dim=-1)
        sampled_aa = torch.multinomial(probs.view(-1, 20), 1).view(num_samples, max_len)

        is_masked = xt == MASK_TOKEN_IDX
        if step == steps - 1:
            unmask = is_masked
        else:
            p_unmask = min(1.0, dt / max(1.0 - t_val, 1e-4))
            unmask = is_masked & (torch.rand_like(xt.float()) < p_unmask)
        xt = torch.where(unmask, sampled_aa, xt)

    return xt


def compute_mc_elbo_loglik(
    model: DFMDenoiser,
    x1: torch.Tensor,
    y: torch.Tensor,
    lengths: torch.Tensor,
    n_mc: int = 4,
) -> torch.Tensor:
    """Monte Carlo ELBO log-likelihood estimate per sequence for MO-DPO."""
    bsz = x1.size(0)
    total_elbo = torch.zeros(bsz, device=x1.device, dtype=torch.float32)
    # Stratified time grid for lower-variance MC ELBO estimates
    for k in range(n_mc):
        t = ((k + torch.rand(bsz, device=x1.device)) / n_mc).clamp(0.05, 0.95)
        xt, _, masked_pos = sample_dfm_xt(x1, lengths, t=t)
        logits = model(xt, t, y, lengths)
        log_probs = F.log_softmax(logits, dim=-1)
        safe_targets = torch.where(masked_pos, x1, torch.zeros_like(x1))
        tok_logp = log_probs.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
        mask_f = masked_pos.float()
        w = (1.0 / (1.0 - t + 1e-2)).clamp(max=15.0)
        seq_elbo = (tok_logp * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        total_elbo = total_elbo + w * seq_elbo
    return total_elbo / n_mc


def modpo_step_loss(
    policy_model: DFMDenoiser,
    ref_model: DFMDenoiser,
    x_pos: torch.Tensor,
    len_pos: torch.Tensor,
    x_neg: torch.Tensor,
    len_neg: torch.Tensor,
    y: torch.Tensor,
    beta: float = 0.1,
    n_mc: int = 4,
    sft_weight: float = 0.05,
) -> torch.Tensor:
    """Compute Multi-Objective DPO preference loss + light SFT regularization on winners."""
    pol_pos = compute_mc_elbo_loglik(policy_model, x_pos, y, len_pos, n_mc=n_mc)
    pol_neg = compute_mc_elbo_loglik(policy_model, x_neg, y, len_neg, n_mc=n_mc)
    with torch.no_grad():
        ref_pos = compute_mc_elbo_loglik(ref_model, x_pos, y, len_pos, n_mc=n_mc)
        ref_neg = compute_mc_elbo_loglik(ref_model, x_neg, y, len_neg, n_mc=n_mc)

    adv = beta * ((pol_pos - ref_pos) - (pol_neg - ref_neg))
    dpo_loss = -F.logsigmoid(adv).mean()
    if sft_weight > 0.0:
        dpo_loss = dpo_loss + sft_weight * dfm_training_loss(policy_model, x_pos, y, len_pos, cfg_drop_prob=0.15)
    return dpo_loss


# ---------------------------------------------------------------------------
# Generative Baselines (Stage 7)
# ---------------------------------------------------------------------------

class UACDACPsFeatureDiffusion(nn.Module):
    """Continuous feature DDPM baseline mirroring UACD-ACPs modulo-20 hash decoding."""

    def __init__(self, feat_dim: int = 50, timesteps: int = 100, hidden_dim: int = 256) -> None:
        super().__init__()
        self.feat_dim = feat_dim
        self.timesteps = timesteps
        betas = torch.linspace(1e-4, 0.02, timesteps)
        alphas = 1.0 - betas
        alphas_bar = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_bar", alphas_bar)

        self.net = nn.Sequential(
            nn.Linear(feat_dim + 64, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, feat_dim),
        )
        self.t_emb = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64))

    def training_loss(self, x0: torch.Tensor) -> torch.Tensor:
        bsz = x0.size(0)
        t = torch.randint(0, self.timesteps, (bsz,), device=x0.device)
        noise = torch.randn_like(x0)
        ab = self.alphas_bar[t].unsqueeze(-1)
        xt = torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * noise
        pred = self.net(torch.cat([xt, self.t_emb((t.float() / self.timesteps).unsqueeze(-1))], dim=-1))
        return F.mse_loss(pred, noise)

    @torch.no_grad()
    def sample_sequences(self, lengths: torch.Tensor) -> list[str]:
        device = self.betas.device
        n = len(lengths)
        x = torch.randn((n, self.feat_dim), device=device)
        for step in reversed(range(self.timesteps)):
            t = torch.full((n,), step, device=device, dtype=torch.long)
            pred_noise = self.net(torch.cat([x, self.t_emb((t.float() / self.timesteps).unsqueeze(-1))], dim=-1))
            alpha = self.alphas[step]
            ab = self.alphas_bar[step]
            x = (1.0 / torch.sqrt(alpha)) * (x - ((1.0 - alpha) / torch.sqrt(1.0 - ab)) * pred_noise)
            if step > 0:
                x = x + torch.sqrt(self.betas[step]) * torch.randn_like(x)
        arr = x.cpu().numpy()
        out = []
        for i, L in enumerate(lengths.cpu().tolist()):
            seq = "".join(CANONICAL_AAS[int(abs(float(arr[i, j])) * 20) % 20] for j in range(int(L)))
            out.append(seq)
        return out


class ConditionalVAE(nn.Module):
    """Conditional sequence VAE baseline over 22-token peptide vocabulary."""

    def __init__(self, num_classes: int = 9, max_len: int = GEN_L_MAX, latent_dim: int = 64, hidden_dim: int = 192) -> None:
        super().__init__()
        self.max_len = max_len
        self.latent_dim = latent_dim
        self.tok_emb = nn.Embedding(DFM_VOCAB_SIZE, 64, padding_idx=PAD_TOKEN_IDX)
        self.cond_emb = nn.Embedding(num_classes, 32)
        self.len_emb = nn.Embedding(max_len + 2, 16)
        self.enc = nn.GRU(64, hidden_dim, batch_first=True, bidirectional=True)
        self.mu_proj = nn.Linear(hidden_dim * 2 + 48, latent_dim)
        self.logvar_proj = nn.Linear(hidden_dim * 2 + 48, latent_dim)
        self.dec_proj = nn.Linear(latent_dim + 48, hidden_dim)
        self.pos_emb = nn.Embedding(max_len, hidden_dim)
        self.dec = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.out_head = nn.Linear(hidden_dim, 20)

    def forward(self, x1: torch.Tensor, y: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cond = torch.cat([self.cond_emb(y), self.len_emb(lengths.clamp(0, self.max_len))], dim=-1)
        _, h_n = self.enc(self.tok_emb(x1))
        enc_h = torch.cat([h_n[0], h_n[1], cond], dim=-1)
        mu = self.mu_proj(enc_h)
        logvar = self.logvar_proj(enc_h).clamp(-10.0, 10.0)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        logits = self.decode(z, y, lengths)
        return logits, mu, logvar

    def decode(self, z: torch.Tensor, y: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        cond = torch.cat([self.cond_emb(y), self.len_emb(lengths.clamp(0, self.max_len))], dim=-1)
        h0 = torch.tanh(self.dec_proj(torch.cat([z, cond], dim=-1))).unsqueeze(0)
        pos_ids = torch.arange(self.max_len, device=z.device).unsqueeze(0).expand(z.size(0), self.max_len)
        dec_in = self.pos_emb(pos_ids)
        out, _ = self.dec(dec_in, h0)
        return self.out_head(out)

    def training_loss(self, x1: torch.Tensor, y: torch.Tensor, lengths: torch.Tensor, kl_weight: float = 0.05) -> torch.Tensor:
        logits, mu, logvar = self.forward(x1, y, lengths)
        valid = (x1 != PAD_TOKEN_IDX) & (x1 < 20)
        targets = torch.where(valid, x1, torch.zeros_like(x1))
        ce = F.cross_entropy(logits.view(-1, 20), targets.view(-1), reduction="none").view_as(x1)
        recon = (ce * valid.float()).sum() / valid.float().sum().clamp(min=1.0)
        kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
        return recon + kl_weight * kl

    @torch.no_grad()
    def sample_sequences(self, cancer_label: int, lengths: torch.Tensor) -> list[str]:
        device = self.cond_emb.weight.device
        n = len(lengths)
        z = torch.randn((n, self.latent_dim), device=device)
        y = torch.full((n,), int(cancer_label), dtype=torch.long, device=device)
        logits = self.decode(z, y, lengths.to(device))
        probs = F.softmax(logits, dim=-1)
        toks = torch.multinomial(probs.view(-1, 20), 1).view(n, self.max_len)
        return decode_tokens(toks, lengths)


class ConditionalWGANGP(nn.Module):
    """Conditional WGAN-GP 1D sequence generator + critic over 20-AA simplex."""

    def __init__(self, num_classes: int = 9, max_len: int = GEN_L_MAX, z_dim: int = 64) -> None:
        super().__init__()
        self.max_len = max_len
        self.z_dim = z_dim
        self.y_emb = nn.Embedding(num_classes, 32)
        self.l_emb = nn.Embedding(max_len + 2, 16)
        self.gen = nn.Sequential(
            nn.Linear(z_dim + 48, 256),
            nn.GELU(),
            nn.Linear(256, max_len * 64),
            nn.GELU(),
        )
        self.gen_conv = nn.Sequential(
            nn.Conv1d(64, 64, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(64, 20, kernel_size=3, padding=1),
        )
        self.critic_conv = nn.Sequential(
            nn.Conv1d(20 + 48, 128, kernel_size=5, padding=2),
            nn.LeakyReLU(0.2),
            nn.Conv1d(128, 128, kernel_size=5, padding=2),
            nn.LeakyReLU(0.2),
        )
        self.critic_head = nn.Linear(128, 1)

    def generate_relaxed(self, z: torch.Tensor, y: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        cond = torch.cat([self.y_emb(y), self.l_emb(lengths.clamp(0, self.max_len))], dim=-1)
        h = self.gen(torch.cat([z, cond], dim=-1)).view(-1, self.max_len, 64).transpose(1, 2)
        logits = self.gen_conv(h).transpose(1, 2)
        return F.softmax(logits, dim=-1)

    def critique(self, probs: torch.Tensor, y: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        cond = torch.cat([self.y_emb(y), self.l_emb(lengths.clamp(0, self.max_len))], dim=-1)
        cond_seq = cond.unsqueeze(1).expand(-1, self.max_len, -1)
        x = torch.cat([probs, cond_seq], dim=-1).transpose(1, 2)
        h = self.critic_conv(x).mean(dim=-1)
        return self.critic_head(h).squeeze(-1)

    def gradient_penalty(self, real_probs: torch.Tensor, fake_probs: torch.Tensor, y: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        eps = torch.rand(real_probs.size(0), 1, 1, device=real_probs.device)
        interp = (eps * real_probs + (1.0 - eps) * fake_probs).requires_grad_(True)
        score = self.critique(interp, y, lengths)
        grads = torch.autograd.grad(outputs=score.sum(), inputs=interp, create_graph=True)[0]
        return ((grads.flatten(1).norm(2, dim=1) - 1.0) ** 2).mean()

    @torch.no_grad()
    def sample_sequences(self, cancer_label: int, lengths: torch.Tensor) -> list[str]:
        device = self.y_emb.weight.device
        n = len(lengths)
        z = torch.randn((n, self.z_dim), device=device)
        y = torch.full((n,), int(cancer_label), dtype=torch.long, device=device)
        probs = self.generate_relaxed(z, y, lengths.to(device))
        toks = torch.argmax(probs, dim=-1)
        return decode_tokens(toks, lengths)


# ---------------------------------------------------------------------------
# Generative Evaluation & Stage 8 Visualization Helpers
# ---------------------------------------------------------------------------

def levenshtein_distance(s1: str, s2: str) -> int:
    """Compute exact Levenshtein edit distance between two short peptide strings."""
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    if not s2:
        return len(s1)
    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr = [i + 1]
        for j, c2 in enumerate(s2):
            curr.append(min(prev[j + 1] + 1, curr[j] + 1, prev[j] + (0 if c1 == c2 else 1)))
        prev = curr
    return prev[-1]


def normalized_levenshtein(s1: str, s2: str) -> float:
    return levenshtein_distance(s1, s2) / max(len(s1), len(s2), 1)


def compute_generation_diversity_novelty(
    gen_seqs: Sequence[str],
    train_seqs: Sequence[str],
    target_lengths: Sequence[int] | None = None,
    max_div_pairs: int = 500,
    rng_seed: int = 42,
) -> dict[str, Any]:
    """Compute Uniqueness, Internal Diversity, Novelty vs training ACPs, and Length Accuracy."""
    n = len(gen_seqs)
    unique_rate = len(set(gen_seqs)) / max(n, 1)

    rng = np.random.default_rng(rng_seed)
    if n >= 2:
        sample_idx = rng.choice(n, size=min(n, 200), replace=False)
        sample_seqs = [gen_seqs[i] for i in sample_idx]
        dists = []
        for i in range(len(sample_seqs)):
            for j in range(i + 1, len(sample_seqs)):
                dists.append(normalized_levenshtein(sample_seqs[i], sample_seqs[j]))
                if len(dists) >= max_div_pairs:
                    break
            if len(dists) >= max_div_pairs:
                break
        internal_div = float(np.mean(dists)) if dists else 0.0
    else:
        internal_div = 0.0

    train_list = list(set(train_seqs))
    novelties = []
    exact_mem = 0
    for s in gen_seqs:
        if s in train_list:
            novelties.append(0.0)
            exact_mem += 1
        else:
            min_d = min(normalized_levenshtein(s, tr) for tr in train_list)
            novelties.append(min_d)

    len_acc = (
        float(np.mean([len(s) == int(L) for s, L in zip(gen_seqs, target_lengths)]))
        if target_lengths is not None
        else 1.0
    )
    return {
        "uniqueness": float(unique_rate),
        "internal_diversity": float(internal_div),
        "novelty_mean": float(np.mean(novelties)) if novelties else 0.0,
        "novelty_min": float(np.min(novelties)) if novelties else 0.0,
        "exact_memorization_rate": float(exact_mem / max(n, 1)),
        "length_accuracy": float(len_acc),
    }


def plot_helical_wheels(
    seqs: Sequence[str],
    titles: Sequence[str],
    out_path: Path,
) -> None:
    """Plot Schiffer-Edmundson alpha-helical wheel projections (100 deg/residue) for top candidates."""
    k = len(seqs)
    cols = min(3, k)
    rows = math.ceil(k / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.5 * rows))
    axes_arr = np.atleast_1d(axes).ravel()

    hydro_set = set("AILMFWVPGC")
    pos_set = set("KRH")
    neg_set = set("DE")

    for ax_idx, ax in enumerate(axes_arr):
        if ax_idx >= k:
            ax.axis("off")
            continue
        seq = seqs[ax_idx][:18]  # Standard 18-residue single helical turn wheel clarity
        ax.set_aspect("equal")
        ax.set_xlim(-1.45, 1.45)
        ax.set_ylim(-1.45, 1.45)
        ax.axis("off")
        ax.set_title(titles[ax_idx], fontsize=10, fontweight="bold")

        xs, ys = [], []
        for r_idx, aa in enumerate(seq):
            angle = math.radians(90.0 - r_idx * 100.0)
            radius = 0.65 + 0.35 * (r_idx // 18)
            x, y = radius * math.cos(angle), radius * math.sin(angle)
            xs.append(x)
            ys.append(y)

        ax.plot(xs, ys, color="#888888", linewidth=1.0, zorder=1)
        for r_idx, aa in enumerate(seq):
            if aa in pos_set:
                color, txt_color = "#2563EB", "white"
            elif aa in neg_set:
                color, txt_color = "#DC2626", "white"
            elif aa in hydro_set:
                color, txt_color = "#FACC15", "black"
            else:
                color, txt_color = "#A855F7", "white"
            circ = plt.Circle((xs[r_idx], ys[r_idx]), 0.13, facecolor=color, edgecolor="black", linewidth=0.8, zorder=2)
            ax.add_patch(circ)
            ax.text(xs[r_idx], ys[r_idx], f"{aa}{r_idx+1}", ha="center", va="center", fontsize=6.5, color=txt_color, fontweight="bold", zorder=3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
