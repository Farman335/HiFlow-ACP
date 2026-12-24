"""HiFlow-ACP predictive architectures, baselines, losses, EMA, and temperature calibration."""

from __future__ import annotations

import copy
import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

from . import CANONICAL_AAS


def ssm_backend_name(device: torch.device | str = "cuda") -> str:
    """Return active SelectiveSSM1D execution backend ('TRITON' or 'PYTORCH')."""
    dev = torch.device(device)
    if _HAS_TRITON and dev.type == "cuda":
        return "TRITON"
    return "PYTORCH"


if _HAS_TRITON:

    @triton.jit
    def _ssm_fwd_kernel(
        U_ptr,
        DT_ptr,
        B_ptr,
        C_ptr,
        A_ptr,
        M_ptr,
        Y_ptr,
        H_ptr,
        L,
        D,
        S,
        BLOCK_D: tl.constexpr,
        BLOCK_S: tl.constexpr,
        SAVE_H: tl.constexpr,
    ):
        pid_b = tl.program_id(0).to(tl.int64)
        pid_db = tl.program_id(1).to(tl.int64)

        d_offs = pid_db * BLOCK_D + tl.arange(0, BLOCK_D)
        s_offs = tl.arange(0, BLOCK_S)
        d_mask = d_offs < D
        s_mask = s_offs < S
        ds_mask = d_mask[:, None] & s_mask[None, :]

        a_val = tl.load(A_ptr + d_offs[:, None] * S + s_offs[None, :], mask=ds_mask, other=0.0)
        h = tl.zeros((BLOCK_D, BLOCK_S), dtype=tl.float32)

        b_u_base = pid_b * L * D
        b_bc_base = pid_b * L * S
        b_h_base = pid_b * (L + 1) * D * S
        b_m_base = pid_b * L

        if SAVE_H:
            tl.store(H_ptr + b_h_base + d_offs[:, None] * S + s_offs[None, :], h, mask=ds_mask)

        for t in range(0, L):
            m_f = tl.load(M_ptr + b_m_base + t)
            u_off = b_u_base + t * D + d_offs
            u_t = tl.load(U_ptr + u_off, mask=d_mask, other=0.0)
            dt_t = tl.load(DT_ptr + u_off, mask=d_mask, other=0.0)
            bc_off = b_bc_base + t * S + s_offs
            b_t = tl.load(B_ptr + bc_off, mask=s_mask, other=0.0)
            c_t = tl.load(C_ptr + bc_off, mask=s_mask, other=0.0)

            dA_t = m_f * tl.exp(dt_t[:, None] * a_val) + (1.0 - m_f)
            dBu_t = m_f * ((dt_t * u_t)[:, None] * b_t[None, :])
            h = dA_t * h + dBu_t

            if SAVE_H:
                h_off = b_h_base + (t + 1) * D * S + d_offs[:, None] * S + s_offs[None, :]
                tl.store(H_ptr + h_off, h, mask=ds_mask)

            y_t = tl.sum(h * c_t[None, :], axis=1)
            tl.store(Y_ptr + u_off, y_t, mask=d_mask)

    @triton.jit
    def _ssm_bwd_kernel(
        U_ptr,
        DT_ptr,
        B_ptr,
        C_ptr,
        A_ptr,
        M_ptr,
        H_ptr,
        DY_ptr,
        DU_ptr,
        DDT_ptr,
        DB_ptr,
        DC_ptr,
        DA_ptr,
        L,
        D,
        S,
        BLOCK_D: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        pid_b = tl.program_id(0).to(tl.int64)
        pid_db = tl.program_id(1).to(tl.int64)

        d_offs = pid_db * BLOCK_D + tl.arange(0, BLOCK_D)
        s_offs = tl.arange(0, BLOCK_S)
        d_mask = d_offs < D
        s_mask = s_offs < S
        ds_mask = d_mask[:, None] & s_mask[None, :]

        a_val = tl.load(A_ptr + d_offs[:, None] * S + s_offs[None, :], mask=ds_mask, other=0.0)
        dh = tl.zeros((BLOCK_D, BLOCK_S), dtype=tl.float32)
        dA_acc = tl.zeros((BLOCK_D, BLOCK_S), dtype=tl.float32)

        b_u_base = pid_b * L * D
        b_bc_base = pid_b * L * S
        b_h_base = pid_b * (L + 1) * D * S
        b_m_base = pid_b * L

        h_cur = tl.load(H_ptr + b_h_base + L * D * S + d_offs[:, None] * S + s_offs[None, :], mask=ds_mask, other=0.0)

        for rev_t in range(0, L):
            t = L - 1 - rev_t
            m_f = tl.load(M_ptr + b_m_base + t)
            u_off = b_u_base + t * D + d_offs
            dy_t = tl.load(DY_ptr + u_off, mask=d_mask, other=0.0)
            u_t = tl.load(U_ptr + u_off, mask=d_mask, other=0.0)
            dt_t = tl.load(DT_ptr + u_off, mask=d_mask, other=0.0)
            bc_off = b_bc_base + t * S + s_offs
            b_t = tl.load(B_ptr + bc_off, mask=s_mask, other=0.0)
            c_t = tl.load(C_ptr + bc_off, mask=s_mask, other=0.0)
            h_prev = tl.load(H_ptr + b_h_base + t * D * S + d_offs[:, None] * S + s_offs[None, :], mask=ds_mask, other=0.0)

            dC_block = tl.sum(dy_t[:, None] * h_cur, axis=0)
            tl.atomic_add(DC_ptr + bc_off, dC_block, mask=s_mask)

            dh = dh + dy_t[:, None] * c_t[None, :]
            exp_dt_a = tl.exp(dt_t[:, None] * a_val)
            dA_t = m_f * exp_dt_a + (1.0 - m_f)

            g_exp = m_f * dh * exp_dt_a * h_prev
            dA_acc = dA_acc + g_exp * dt_t[:, None]
            ddt_t = tl.sum(g_exp * a_val + m_f * dh * (u_t[:, None] * b_t[None, :]), axis=1)
            du_t = tl.sum(m_f * dh * (dt_t[:, None] * b_t[None, :]), axis=1)
            dB_block = tl.sum(m_f * dh * (dt_t * u_t)[:, None], axis=0)

            tl.store(DDT_ptr + u_off, ddt_t, mask=d_mask)
            tl.store(DU_ptr + u_off, du_t, mask=d_mask)
            tl.atomic_add(DB_ptr + bc_off, dB_block, mask=s_mask)

            dh = dh * dA_t
            h_cur = h_prev

        tl.atomic_add(DA_ptr + d_offs[:, None] * S + s_offs[None, :], dA_acc, mask=ds_mask)


class _SelectiveSSMScanFn(torch.autograd.Function):
    """Autograd bridge invoking fused forward and backward Triton SSM kernels."""

    @staticmethod
    def forward(
        ctx,
        u: torch.Tensor,
        dt: torch.Tensor,
        b_mat: torch.Tensor,
        c_mat: torch.Tensor,
        a: torch.Tensor,
        mask_f: torch.Tensor,
    ) -> torch.Tensor:
        u = u.contiguous()
        dt = dt.contiguous()
        b_mat = b_mat.contiguous()
        c_mat = c_mat.contiguous()
        a = a.contiguous()
        mask_f = mask_f.contiguous()

        bsz, seq_len, d_inner = u.shape
        d_state = a.shape[1]
        y = torch.empty_like(u)
        save_h = any(ctx.needs_input_grad[:5])
        h_buf = (
            torch.empty((bsz, seq_len + 1, d_inner, d_state), device=u.device, dtype=torch.float32)
            if save_h
            else y
        )

        block_d = 32
        block_s = triton.next_power_of_2(d_state)
        grid = (bsz, triton.cdiv(d_inner, block_d))
        _ssm_fwd_kernel[grid](
            u,
            dt,
            b_mat,
            c_mat,
            a,
            mask_f,
            y,
            h_buf,
            seq_len,
            d_inner,
            d_state,
            BLOCK_D=block_d,
            BLOCK_S=block_s,
            SAVE_H=save_h,
            num_warps=4,
        )
        if save_h:
            ctx.save_for_backward(u, dt, b_mat, c_mat, a, mask_f, h_buf)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        u, dt, b_mat, c_mat, a, mask_f, h_buf = ctx.saved_tensors
        dy = dy.contiguous()
        bsz, seq_len, d_inner = u.shape
        d_state = a.shape[1]

        du = torch.empty_like(u)
        ddt = torch.empty_like(dt)
        dB = torch.zeros_like(b_mat)
        dC = torch.zeros_like(c_mat)
        dA = torch.zeros_like(a)

        block_d = 32
        block_s = triton.next_power_of_2(d_state)
        grid = (bsz, triton.cdiv(d_inner, block_d))
        _ssm_bwd_kernel[grid](
            u,
            dt,
            b_mat,
            c_mat,
            a,
            mask_f,
            h_buf,
            dy,
            du,
            ddt,
            dB,
            dC,
            dA,
            seq_len,
            d_inner,
            d_state,
            BLOCK_D=block_d,
            BLOCK_S=block_s,
            num_warps=4,
        )
        return du, ddt, dB, dC, dA, None


def _selective_ssm_scan_pytorch(
    u_f: torch.Tensor,
    dt: torch.Tensor,
    b_mat: torch.Tensor,
    c_mat: torch.Tensor,
    a: torch.Tensor,
    mask_f: torch.Tensor,
) -> torch.Tensor:
    """Clean pure-PyTorch sequential SSM scan fallback for CPU execution."""
    bsz, seq_len, d_inner = u_f.shape
    d_state = a.shape[1]
    dA = torch.exp(dt.unsqueeze(-1) * a.unsqueeze(0).unsqueeze(0))
    dBu = dt.unsqueeze(-1) * b_mat.unsqueeze(2) * u_f.unsqueeze(-1)
    m = mask_f.unsqueeze(-1).unsqueeze(-1)
    dA = torch.where(m > 0.5, dA, torch.ones_like(dA))
    dBu = dBu * m

    h = torch.zeros((bsz, d_inner, d_state), device=u_f.device, dtype=torch.float32)
    ys = []
    for t in range(seq_len):
        h = dA[:, t] * h + dBu[:, t]
        ys.append((h * c_mat[:, t].unsqueeze(1)).sum(dim=-1))
    return torch.stack(ys, dim=1)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class SelectiveSSM1D(nn.Module):
    """1D selective state-space scan (Mamba-style) with fused Triton CUDA kernels."""

    def __init__(self, d_inner: int, d_state: int = 16) -> None:
        super().__init__()
        self.d_inner = d_inner
        self.d_state = d_state
        self.dt_rank = max(8, d_inner // 16)

        self.x_proj = nn.Linear(d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, d_inner, bias=True)

        # Official Mamba dt_proj initialization: uniform weights + log-uniform dt in [0.001, 0.1]
        dt_init_std = self.dt_rank ** -0.5
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        dt_init = torch.exp(
            torch.rand(d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        ).clamp(min=1e-4)
        inv_dt = dt_init + torch.log(-torch.expm1(-dt_init))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

        a_init = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_inner, 1)
        self.A_log = nn.Parameter(torch.log(a_init))
        self.D = nn.Parameter(torch.ones(d_inner))

    def forward(self, u: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Run selective state-space recurrence via fused Triton kernel (GPU) or PyTorch fallback (CPU)."""
        bsz, seq_len, _ = u.shape
        with torch.amp.autocast(device_type=u.device.type, enabled=False):
            u_f = u.float()
            proj = self.x_proj(u_f)
            dt_in, b_mat, c_mat = torch.split(proj, [self.dt_rank, self.d_state, self.d_state], dim=-1)
            dt = F.softplus(self.dt_proj(dt_in)).clamp(max=10.0)
            a = -torch.exp(self.A_log.float())

            if mask is not None:
                mask_f = (mask > 0.5).to(torch.float32)
            else:
                mask_f = torch.ones((bsz, seq_len), device=u_f.device, dtype=torch.float32)

            if _HAS_TRITON and u_f.is_cuda:
                y_scan = _SelectiveSSMScanFn.apply(u_f, dt, b_mat, c_mat, a, mask_f)
            else:
                y_scan = _selective_ssm_scan_pytorch(u_f, dt, b_mat, c_mat, a, mask_f)

            y_f = y_scan + u_f * self.D.float().unsqueeze(0).unsqueeze(0)
            y = y_f.to(u.dtype)
        if mask is not None:
            y = y * mask.unsqueeze(-1).to(y.dtype)
        return y


class BiMambaBlock(nn.Module):
    """Bidirectional Mamba block with RMSNorm, depthwise conv, and residual connection."""

    def __init__(
        self,
        d_model: int = 256,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_model * expand
        self.norm = RMSNorm(d_model)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv_fwd = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            kernel_size=d_conv,
            padding=d_conv // 2,
            groups=self.d_inner,
        )
        self.ssm_fwd = SelectiveSSM1D(self.d_inner, d_state=d_state)
        self.ssm_bwd = SelectiveSSM1D(self.d_inner, d_state=d_state)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02 / math.sqrt(6.0))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.norm(x)
        xz = self.in_proj(h)
        u, z = xz.chunk(2, dim=-1)

        # Symmetric padding conv trimmed cleanly to L
        seq_len = u.size(1)
        u_c = self.conv_fwd(u.transpose(1, 2))[:, :, :seq_len].transpose(1, 2)
        u_c = F.silu(u_c) * mask.unsqueeze(-1).to(u.dtype)

        y_fwd = self.ssm_fwd(u_c, mask=mask)
        u_rev = torch.flip(u_c, dims=[1])
        m_rev = torch.flip(mask, dims=[1])
        y_bwd = torch.flip(self.ssm_bwd(u_rev, mask=m_rev), dims=[1])

        y = 0.5 * (y_fwd + y_bwd) * F.silu(z)
        out = self.out_proj(self.drop(y)) * mask.unsqueeze(-1).to(x.dtype)
        return residual + out


class ResidueMoEGate(nn.Module):
    """Residue-wise Mixture-of-Experts fusion across M PLMs conditioned on local biophysics."""

    def __init__(
        self,
        plm_dims: Sequence[int],
        bio_dim: int = 16,
        d_model: int = 256,
        bio_proj_dim: int = 64,
        dropout: float = 0.2,
        use_bio_gating: bool = True,
        modality_dropout_p: float = 0.10,
    ) -> None:
        super().__init__()
        self.num_experts = len(plm_dims)
        self.use_bio_gating = use_bio_gating
        self.modality_dropout_p = modality_dropout_p

        self.plm_projs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(dim, d_model),
                    nn.LayerNorm(d_model),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for dim in plm_dims
            ]
        )
        self.bio_proj = nn.Sequential(
            nn.Linear(bio_dim, bio_proj_dim),
            nn.LayerNorm(bio_proj_dim),
            nn.GELU(),
        )
        if use_bio_gating and self.num_experts > 1:
            gate_in_dim = self.num_experts * d_model + bio_proj_dim
            self.gate_net = nn.Sequential(
                nn.Linear(gate_in_dim, d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, self.num_experts),
            )
        else:
            self.gate_net = None

    def forward(
        self,
        plm_tensors: Sequence[torch.Tensor],
        bio_res: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        proj_list = [proj(t) for proj, t in zip(self.plm_projs, plm_tensors)]
        stacked = torch.stack(proj_list, dim=2)  # (B, L, M, d_model)
        bio_h = self.bio_proj(bio_res)  # (B, L, 64)

        if self.gate_net is not None:
            gate_in = torch.cat([torch.cat(proj_list, dim=-1), bio_h], dim=-1)
            logits = self.gate_net(gate_in)  # (B, L, M)
            if self.training and self.modality_dropout_p > 0.0 and self.num_experts > 1:
                keep = (torch.rand((logits.size(0), 1, self.num_experts), device=logits.device) > self.modality_dropout_p)
                # Ensure at least one expert remains active per sample
                all_dropped = keep.sum(dim=-1, keepdim=True) == 0
                if all_dropped.any():
                    rand_idx = torch.randint(0, self.num_experts, (logits.size(0), 1, 1), device=logits.device)
                    fallback = torch.zeros_like(keep).scatter_(-1, rand_idx, True)
                    keep = torch.where(all_dropped, fallback, keep)
                logits = logits.masked_fill(~keep, -1e4)
            alpha = F.softmax(logits, dim=-1)
        else:
            alpha = stacked.new_full((stacked.size(0), stacked.size(1), self.num_experts), 1.0 / self.num_experts)

        fused = (stacked * alpha.unsqueeze(-1)).sum(dim=2)
        fused = fused * mask.unsqueeze(-1).to(fused.dtype)
        return fused, bio_h, alpha


class GatedCrossModalAttention(nn.Module):
    """Refine residue PLM fusion via Gated Cross-Attention over biophysical features."""

    def __init__(self, d_model: int = 256, bio_proj_dim: int = 64, num_heads: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        self.norm_q = RMSNorm(d_model)
        self.kv_proj = nn.Linear(bio_proj_dim, d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, bio_h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        q = self.norm_q(x)
        kv = self.kv_proj(bio_h)
        key_pad_mask = mask < 0.5
        attn_out, _ = self.attn(q, kv, kv, key_padding_mask=key_pad_mask, need_weights=False)
        g = self.gate(torch.cat([x, attn_out], dim=-1))
        out = x + g * self.drop(attn_out)
        return out * mask.unsqueeze(-1).to(out.dtype)


class MultiScaleDepthwiseStem(nn.Module):
    """Multi-scale depthwise 1D convolution stem (kernels 3, 5, 7) with residual."""

    def __init__(self, d_model: int = 256, dropout: float = 0.2) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(d_model, d_model, kernel_size=k, padding=k // 2, groups=d_model)
                for k in (3, 5, 7)
            ]
        )
        self.pw = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).to(x.dtype)
        h = (self.norm(x) * m).transpose(1, 2)
        branches = [F.gelu(conv(h)).transpose(1, 2) for conv in self.convs]
        out = x + self.pw(torch.cat(branches, dim=-1))
        return out * m


class MaskedMHAPooling(nn.Module):
    """Masked Multi-Head Attention Pooling concatenated with Masked Max Pooling (2*d_model)."""

    def __init__(self, d_model: int = 256, num_heads: int = 4) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        assert d_model % num_heads == 0
        self.attn_scores = nn.Linear(d_model, num_heads)
        self.val_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        scores = self.attn_scores(x)  # (B, L, H)
        scores = scores.masked_fill(mask.unsqueeze(-1) < 0.5, -1e4)
        weights = F.softmax(scores, dim=1)  # (B, L, H)

        vals = self.val_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)
        mha_pool = (weights.unsqueeze(-1) * vals).sum(dim=1).reshape(bsz, d_model)

        x_masked = x.masked_fill(mask.unsqueeze(-1) < 0.5, -1e4)
        max_pool = x_masked.max(dim=1).values
        return torch.cat([mha_pool, max_pool], dim=-1)


class CosineClassifierHead(nn.Module):
    """Cosine-normalized classifier head with learnable temperature scale for long-tail tasks."""

    def __init__(self, in_dim: int, num_classes: int, init_scale: float = 16.0) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_classes, in_dim) * 0.02)
        self.scale = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        f_norm = F.normalize(feat, p=2, dim=-1)
        w_norm = F.normalize(self.weight, p=2, dim=-1)
        return self.scale.clamp(min=1.0, max=64.0) * (f_norm @ w_norm.t())


class HiFlowACPModel(nn.Module):
    """Hierarchical Residue-Level Multi-PLM MoE + Gated Cross-Attention + BiMamba classifier."""

    def __init__(
        self,
        plm_dims: Sequence[int],
        num_outputs: int,
        task: str = "multiclass",
        bio_res_dim: int = 16,
        bio_global_dim: int = 577,
        d_model: int = 256,
        num_bimamba_layers: int = 3,
        dropout: float = 0.3,
        use_bimamba: bool = True,
        use_bio_gating: bool = True,
        use_global_branch: bool = True,
        use_cosine_head: bool = True,
    ) -> None:
        super().__init__()
        self.task = task
        self.use_bimamba = use_bimamba
        self.use_bio_gating = use_bio_gating
        self.use_global_branch = use_global_branch

        self.moe_gate = ResidueMoEGate(
            plm_dims=plm_dims,
            bio_dim=bio_res_dim,
            d_model=d_model,
            bio_proj_dim=64,
            dropout=dropout * 0.67,
            use_bio_gating=use_bio_gating,
        )
        self.cross_attn = (
            GatedCrossModalAttention(d_model=d_model, bio_proj_dim=64, num_heads=4, dropout=dropout * 0.67)
            if use_bio_gating
            else None
        )
        self.conv_stem = MultiScaleDepthwiseStem(d_model=d_model, dropout=dropout * 0.67)

        if use_bimamba:
            self.seq_blocks = nn.ModuleList(
                [BiMambaBlock(d_model=d_model, d_state=16, d_conv=4, expand=2, dropout=dropout * 0.5) for _ in range(num_bimamba_layers)]
            )
        else:
            self.seq_blocks = nn.ModuleList(
                [
                    nn.Sequential(
                        RMSNorm(d_model),
                        nn.Linear(d_model, d_model),
                        nn.GELU(),
                        nn.Dropout(dropout * 0.5),
                    )
                    for _ in range(num_bimamba_layers)
                ]
            )

        self.pool = MaskedMHAPooling(d_model=d_model, num_heads=4)
        seq_feat_dim = d_model * 2  # 512

        if use_global_branch and bio_global_dim > 0:
            self.global_branch = nn.Sequential(
                nn.Linear(bio_global_dim, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, 64),
                nn.LayerNorm(64),
                nn.GELU(),
            )
            head_in_dim = seq_feat_dim + 64
        else:
            self.global_branch = None
            head_in_dim = seq_feat_dim

        self.feat_proj = nn.Sequential(
            nn.LayerNorm(head_in_dim),
            nn.Dropout(dropout),
            nn.Linear(head_in_dim, seq_feat_dim),
            nn.GELU(),
        )
        if task == "multiclass" and use_cosine_head:
            self.head: nn.Module = CosineClassifierHead(seq_feat_dim, num_outputs)
        else:
            self.head = nn.Linear(seq_feat_dim, num_outputs)

    def forward(
        self,
        plm_tensors: Sequence[torch.Tensor],
        bio_res: torch.Tensor,
        mask: torch.Tensor,
        bio_global: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Leakage-free forward pass (never accepts ground-truth labels)."""
        fused, bio_h, alpha = self.moe_gate(plm_tensors, bio_res, mask)
        if self.cross_attn is not None:
            fused = self.cross_attn(fused, bio_h, mask)
        h = self.conv_stem(fused, mask)

        for block in self.seq_blocks:
            if self.use_bimamba:
                h = block(h, mask)
            else:
                h = h + block(h) * mask.unsqueeze(-1).to(h.dtype)

        seq_feat = self.pool(h, mask)
        if self.global_branch is not None and bio_global is not None:
            g_feat = self.global_branch(bio_global)
            joint = torch.cat([seq_feat, g_feat], dim=-1)
        else:
            joint = seq_feat

        emb = self.feat_proj(joint)
        logits = self.head(emb)
        return logits, {"features": emb, "gate_weights": alpha}


class FastDistilledACPModel(nn.Module):
    """Lightweight residue-level BiMamba+AA+Bio oracle for rapid MO-DPO scoring on thousands of sequences."""

    def __init__(
        self,
        num_outputs: int,
        task: str = "multiclass",
        bio_res_dim: int = 16,
        bio_global_dim: int = 577,
        d_model: int = 192,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.aa_emb = nn.Embedding(len(CANONICAL_AAS) + 2, 128, padding_idx=21)
        self.res_proj = nn.Sequential(
            nn.Linear(128 + bio_res_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.conv_stem = MultiScaleDepthwiseStem(d_model=d_model, dropout=dropout)
        self.blocks = nn.ModuleList([BiMambaBlock(d_model=d_model, d_state=16, d_conv=4, expand=2, dropout=dropout * 0.5) for _ in range(2)])
        self.pool = MaskedMHAPooling(d_model=d_model, num_heads=4)
        self.global_branch = nn.Sequential(
            nn.Linear(bio_global_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2 + 96),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2 + 96, 256),
            nn.GELU(),
            nn.Linear(256, num_outputs),
        )
        self.task = task

    def forward(self, tokens: torch.Tensor, bio_res: torch.Tensor, mask: torch.Tensor, bio_global: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.aa_emb(tokens), bio_res], dim=-1)
        h = self.res_proj(x) * mask.unsqueeze(-1).to(x.dtype)
        h = self.conv_stem(h, mask)
        for blk in self.blocks:
            h = blk(h, mask)
        seq_f = self.pool(h, mask)
        g_f = self.global_branch(bio_global)
        return self.head(torch.cat([seq_f, g_f], dim=-1))


class MECS2D(nn.Module):
    """MECS channel + spatial attention block from UACD-ACPs (Li et al., 2026) Eqs. (1)-(6)."""

    def __init__(self, channels: int = 32) -> None:
        super().__init__()
        self.global_pw = nn.Conv2d(channels, channels, kernel_size=1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, max(4, channels // 4), kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(4, channels // 4), channels, kernel_size=1),
        )
        self.dw5 = nn.Conv2d(channels, channels, kernel_size=5, padding=2, groups=channels)
        self.asym_convs = nn.ModuleList(
            [
                nn.Conv2d(channels, channels, kernel_size=(1, 7), padding=(0, 3), groups=channels),
                nn.Conv2d(channels, channels, kernel_size=(7, 1), padding=(3, 0), groups=channels),
                nn.Conv2d(channels, channels, kernel_size=(1, 11), padding=(0, 5), groups=channels),
                nn.Conv2d(channels, channels, kernel_size=(11, 1), padding=(5, 0), groups=channels),
            ]
        )
        self.spatial_pw = nn.Conv2d(channels, channels, kernel_size=1)
        self.out_pw = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_p = F.gelu(self.global_pw(x))
        avg_p = x_p.mean(dim=(2, 3), keepdim=True)
        max_p = x_p.amax(dim=(2, 3), keepdim=True)
        med_p = x_p.flatten(2).median(dim=-1).values.unsqueeze(-1).unsqueeze(-1)
        ac = torch.sigmoid(self.mlp(avg_p)) + torch.sigmoid(self.mlp(max_p)) + torch.sigmoid(self.mlp(med_p))
        xc = ac * x_p

        xs_base = self.dw5(xc)
        xs = sum(conv(xs_base) for conv in self.asym_convs)
        return self.out_pw(torch.sigmoid(self.spatial_pw(xs)) * xc)


class UACDACPsLeakageFree(nn.Module):
    """Leakage-free re-implementation of UACD-ACPs (ProtBERT pooled + 430-D + MECS + MultiScaleResidualNet)."""

    def __init__(self, in_dim: int = 1454, num_outputs: int = 9, dropout: float = 0.3) -> None:
        super().__init__()
        # Map 1454-D (1024 ProtBERT + 430 global descriptors) to 32 x 7 x 7 feature grid for MECS.
        self.proj_grid = nn.Sequential(
            nn.Linear(in_dim, 32 * 7 * 7),
            nn.LayerNorm(32 * 7 * 7),
            nn.GELU(),
        )
        self.mecs = MECS2D(channels=32)
        self.ms_conv3 = nn.Conv1d(32 * 49, 256, kernel_size=1)
        self.ms_conv5 = nn.Conv1d(32 * 49, 256, kernel_size=1)
        self.w = nn.Parameter(torch.ones(2) / 2.0)
        self.head = nn.Sequential(
            nn.LayerNorm(256),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_outputs),
        )

    def forward(self, protbert_pooled: torch.Tensor, global_430: torch.Tensor) -> torch.Tensor:
        # Strictly leakage-free: NO ground-truth label input.
        x = torch.cat([protbert_pooled, global_430], dim=-1)
        grid = self.proj_grid(x).view(-1, 32, 7, 7)
        feat = self.mecs(grid).flatten(1).unsqueeze(-1)  # (B, C, 1)
        w = F.softmax(self.w, dim=0)
        ms = w[0] * F.gelu(self.ms_conv3(feat)) + w[1] * F.gelu(self.ms_conv5(feat))
        return self.head(ms.squeeze(-1))


class DeepACPBiLSTMCNN(nn.Module):
    """DeepACP / MLACP 2.0 style BiLSTM + multi-kernel 1D CNN sequence baseline."""

    def __init__(self, num_outputs: int, bio_res_dim: int = 16, dropout: float = 0.3) -> None:
        super().__init__()
        self.aa_emb = nn.Embedding(len(CANONICAL_AAS) + 2, 64, padding_idx=21)
        in_dim = 64 + bio_res_dim
        self.bilstm = nn.LSTM(in_dim, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.convs = nn.ModuleList([nn.Conv1d(256, 128, kernel_size=k, padding=k // 2) for k in (3, 5, 7)])
        self.head = nn.Sequential(
            nn.LayerNorm(384 * 2),
            nn.Dropout(dropout),
            nn.Linear(384 * 2, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_outputs),
        )

    def forward(self, tokens: torch.Tensor, bio_res: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.aa_emb(tokens), bio_res], dim=-1) * mask.unsqueeze(-1).to(bio_res.dtype)
        seq_out, _ = self.bilstm(x)
        seq_t = (seq_out * mask.unsqueeze(-1).to(seq_out.dtype)).transpose(1, 2)
        conv_cat = torch.cat([F.gelu(conv(seq_t)).transpose(1, 2) for conv in self.convs], dim=-1)
        m = mask.unsqueeze(-1).to(conv_cat.dtype)
        mean_pool = (conv_cat * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        max_pool = conv_cat.masked_fill(m < 0.5, -1e4).max(dim=1).values
        return self.head(torch.cat([mean_pool, max_pool], dim=-1))


class SinglePLMMLP(nn.Module):
    """Pooled single-PLM baseline MLP (masked mean + max pooling)."""

    def __init__(self, plm_dim: int, num_outputs: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(plm_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(plm_dim * 2, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_outputs),
        )

    def forward(self, plm: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).to(plm.dtype)
        mean_p = (plm * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        max_p = plm.masked_fill(m < 0.5, -1e4).max(dim=1).values
        return self.net(torch.cat([mean_p, max_p], dim=-1))


class LogitAdjustedFocalLoss(nn.Module):
    """Logit-Adjusted Focal Loss (Menon et al. + Lin et al.) for long-tail multi-class classification."""

    def __init__(self, class_priors: torch.Tensor, gamma: float = 2.0, tau: float = 1.0) -> None:
        super().__init__()
        priors = class_priors.float().clamp(min=1e-6)
        priors = priors / priors.sum()
        self.register_buffer("logit_adj", tau * torch.log(priors))
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        adj_logits = logits + self.logit_adj.to(logits.device).unsqueeze(0)
        log_probs = F.log_softmax(adj_logits, dim=-1)
        probs = torch.exp(log_probs)
        target_logp = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        target_p = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        loss = -((1.0 - target_p) ** self.gamma) * target_logp
        return loss.mean()


class MultiLabelLogitAdjustedFocalLoss(nn.Module):
    """Binary asymmetric/logit-adjusted focal loss for imbalanced multi-label cancer profiling."""

    def __init__(self, pos_priors: torch.Tensor, gamma: float = 2.0, tau: float = 0.5) -> None:
        super().__init__()
        p = pos_priors.float().clamp(min=1e-4, max=1.0 - 1e-4)
        self.register_buffer("logit_adj", tau * torch.log(p / (1.0 - p)))
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        adj = logits + self.logit_adj.to(logits.device).unsqueeze(0)
        bce = F.binary_cross_entropy_with_logits(adj, targets.float(), reduction="none")
        prob = torch.sigmoid(adj)
        pt = torch.where(targets > 0.5, prob, 1.0 - prob)
        focal_w = (1.0 - pt) ** self.gamma
        return (focal_w * bce).mean()


class SupervisedPrototypeContrastiveLoss(nn.Module):
    """Supervised Prototype Contrastive Loss to stabilize minority cancer-type representations."""

    def __init__(self, num_classes: int, feat_dim: int = 512, temperature: float = 0.1) -> None:
        super().__init__()
        self.prototypes = nn.Parameter(torch.randn(num_classes, feat_dim) * 0.02)
        self.temperature = temperature

    def forward(self, features: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        f = F.normalize(features, p=2, dim=-1)
        p = F.normalize(self.prototypes, p=2, dim=-1)
        sim = (f @ p.t()) / self.temperature
        return F.cross_entropy(sim, targets)


class ModelEMA:
    """Exponential Moving Average (EMA) parameter shadow tracker with step warmup."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = decay
        self.num_updates = 0
        self.shadow = copy.deepcopy(model).eval()
        for param in self.shadow.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for s_param, m_param in zip(self.shadow.parameters(), model.parameters()):
            s_param.mul_(d).add_(m_param.data, alpha=1.0 - d)
        for s_buf, m_buf in zip(self.shadow.buffers(), model.buffers()):
            s_buf.copy_(m_buf)


class TemperatureScaler(nn.Module):
    """Post-hoc temperature scaling fitted on validation logits to minimize NLL / ECE."""

    def __init__(self, task: str = "multiclass") -> None:
        super().__init__()
        self.task = task
        self.log_temp = nn.Parameter(torch.zeros(1))

    @property
    def temperature(self) -> float:
        return float(torch.exp(self.log_temp).item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        temp = torch.exp(self.log_temp).clamp(min=0.05, max=20.0)
        return logits / temp

    def fit(self, val_logits: torch.Tensor, val_targets: torch.Tensor, max_iter: int = 100) -> float:
        device = val_logits.device
        self.to(device)
        optimizer = torch.optim.LBFGS([self.log_temp], lr=0.05, max_iter=max_iter)

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            scaled = self.forward(val_logits)
            if self.task == "multiclass":
                loss = F.cross_entropy(scaled, val_targets.long())
            else:
                loss = F.binary_cross_entropy_with_logits(scaled.reshape(-1), val_targets.float().reshape(-1))
            loss.backward()
            return loss

        optimizer.step(closure)
        return self.temperature
