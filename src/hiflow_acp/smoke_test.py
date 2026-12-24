"""Unit and tensor-shape smoke tests for HiFlow-ACP modules."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import numpy as np

from .biophysics import compute_global_descriptors, compute_residue_features, summarize_peptide_biophysics
from .metrics import compute_binary_metrics, compute_multiclass_metrics, compute_multilabel_metrics


def run_numpy_smoke_tests() -> None:
    """Verify deterministic biophysics and metrics calculations on sample peptides."""
    seqs = ["KKLFKKILKYL", "RWRWRW", "KWKLFKKIGAVLKVL", "FLPLGLAANFLPQICKIARKC"]
    bio_res, mask, lengths = compute_residue_features(seqs, max_len=54)
    assert bio_res.shape == (4, 54, 16), f"Unexpected bio_res shape: {bio_res.shape}"
    assert mask.shape == (4, 54)
    assert lengths.tolist() == [11, 6, 15, 21]
    assert not np.isnan(bio_res).any(), "NaNs found in bio_res"
    assert np.all(bio_res[0, 11:, :] == 0.0), "Padding positions must remain zero"

    x577, x430 = compute_global_descriptors(seqs)
    assert x577.shape == (4, 577)
    assert x430.shape == (4, 430)
    assert np.allclose(x577[:, :430], x430)
    assert not np.isnan(x577).any()

    summary = summarize_peptide_biophysics(seqs[0])
    assert summary["length"] == 11.0

    # Metrics checks
    bin_m = compute_binary_metrics(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.8]))
    assert bin_m["accuracy"] == 1.0 and bin_m["auroc"] == 1.0

    mc_probs = np.eye(9, dtype=np.float64)[np.array([0, 1, 2, 3, 4, 5, 6, 7, 8])]
    mc_m = compute_multiclass_metrics(np.arange(9), mc_probs)
    assert mc_m["accuracy"] == 1.0 and mc_m["macro_f1"] == 1.0

    ml_true = np.eye(9, dtype=int)
    ml_m = compute_multilabel_metrics(ml_true, mc_probs)
    assert ml_m["exact_match_accuracy"] == 1.0
    print("[smoke_test] NumPy / Biopython / Metrics checks PASSED.", flush=True)


def run_syntax_checks() -> None:
    """Parse all Python source files to catch any syntax issues before Kaggle push."""
    pkg_dir = Path(__file__).resolve().parent
    for py_file in sorted(pkg_dir.glob("*.py")):
        ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    print("[smoke_test] AST syntax checks PASSED for all package modules.", flush=True)


def run_torch_smoke_tests() -> None:
    """Run forward/backward PyTorch shape, gradient parity, and GPU speed checks."""
    if importlib.util.find_spec("torch") is None:
        print("[smoke_test] torch not installed locally; skipping local PyTorch tensor test (will run on Kaggle).", flush=True)
        return

    import copy
    import time
    import torch
    import torch.nn.functional as F
    from .dfm_generator import (
        ConditionalVAE,
        ConditionalWGANGP,
        DFMDenoiser,
        UACDACPsFeatureDiffusion,
        compute_generation_diversity_novelty,
        decode_tokens,
        dfm_training_loss,
        encode_sequences,
        modpo_step_loss,
        sample_ctmc_euler,
    )
    from .models import (
        DeepACPBiLSTMCNN,
        FastDistilledACPModel,
        HiFlowACPModel,
        LogitAdjustedFocalLoss,
        ModelEMA,
        MultiLabelLogitAdjustedFocalLoss,
        SelectiveSSM1D,
        SinglePLMMLP,
        SupervisedPrototypeContrastiveLoss,
        TemperatureScaler,
        UACDACPsLeakageFree,
        _selective_ssm_scan_pytorch,
        ssm_backend_name,
    )

    torch.manual_seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend = ssm_backend_name(dev)

    # 1. Exact forward & backward gradient parity between SelectiveSSM1D (Triton/PyTorch) and FP32 sequential ref
    ssm = SelectiveSSM1D(d_inner=64, d_state=16).to(dev)
    ssm_ref = copy.deepcopy(ssm).to(dev)

    u_base = torch.randn(4, 54, 64, device=dev)
    u_test = u_base.clone().detach().requires_grad_(True)
    u_ref = u_base.clone().detach().requires_grad_(True)

    m_test = torch.zeros(4, 54, device=dev)
    for b_idx, seq_l in enumerate([10, 25, 40, 54]):
        m_test[b_idx, :seq_l] = 1.0
    w_out = torch.randn(4, 54, 64, device=dev)

    y_fast = ssm(u_test, m_test)
    (y_fast * w_out).sum().backward()

    proj_r = ssm_ref.x_proj(u_ref.float())
    dt_in_r, b_r, c_r = torch.split(proj_r, [ssm_ref.dt_rank, ssm_ref.d_state, ssm_ref.d_state], dim=-1)
    dt_r = F.softplus(ssm_ref.dt_proj(dt_in_r)).clamp(max=10.0)
    a_r = -torch.exp(ssm_ref.A_log.float())
    mask_f_r = (m_test > 0.5).to(torch.float32)
    y_scan_r = _selective_ssm_scan_pytorch(u_ref.float(), dt_r, b_r, c_r, a_r, mask_f_r)
    y_ref = (y_scan_r + u_ref.float() * ssm_ref.D.float().unsqueeze(0).unsqueeze(0)) * mask_f_r.unsqueeze(-1)
    (y_ref * w_out).sum().backward()

    fwd_diff = (y_fast - y_ref).abs().max().item()
    grad_diffs = {
        "u": (u_test.grad - u_ref.grad).abs().max().item(),
        "x_proj": (ssm.x_proj.weight.grad - ssm_ref.x_proj.weight.grad).abs().max().item(),
        "dt_w": (ssm.dt_proj.weight.grad - ssm_ref.dt_proj.weight.grad).abs().max().item(),
        "dt_b": (ssm.dt_proj.bias.grad - ssm_ref.dt_proj.bias.grad).abs().max().item(),
        "A_log": (ssm.A_log.grad - ssm_ref.A_log.grad).abs().max().item(),
        "D": (ssm.D.grad - ssm_ref.D.grad).abs().max().item(),
    }
    max_grad_diff = max(grad_diffs.values())
    assert fwd_diff < 1e-5, f"SelectiveSSM1D forward mismatch: {fwd_diff}"
    assert max_grad_diff < 1e-4, f"SelectiveSSM1D grad mismatch: {grad_diffs}"
    print(f"[smoke_test] SelectiveSSM1D ({backend}) fwd max_diff={fwd_diff:.2e} | max grad_diff={max_grad_diff:.2e} PASSED.", flush=True)
    del ssm, ssm_ref, u_base, u_test, u_ref, m_test, w_out, y_fast, y_ref

    # 2. Functional & shape checks for all models, losses, and generative baselines
    bsz, seq_len = 4, 54
    plm_dims = [1024, 1280, 1024, 1152, 1280]
    plms = [torch.randn(bsz, seq_len, d) for d in plm_dims]
    bio_res = torch.randn(bsz, seq_len, 16)
    mask = torch.zeros(bsz, seq_len)
    mask[:, :20] = 1.0
    bio_global = torch.randn(bsz, 577)
    tokens = torch.randint(0, 20, (bsz, seq_len))

    for task, n_out in [("binary", 1), ("multiclass", 9), ("multilabel", 9)]:
        for use_bm, use_bg in [(True, True), (False, True), (True, False)]:
            model = HiFlowACPModel(plm_dims, n_out, task=task, use_bimamba=use_bm, use_bio_gating=use_bg)
            logits, aux = model(plms, bio_res, mask, bio_global)
            assert logits.shape == (bsz, n_out)
            assert aux["gate_weights"].shape == (bsz, seq_len, len(plm_dims))
            logits.sum().backward()
            model.zero_grad()

    la_loss = LogitAdjustedFocalLoss(torch.ones(9) / 9.0)
    supcon = SupervisedPrototypeContrastiveLoss(9, 512)
    y_mc = torch.tensor([0, 1, 2, 3])
    m_mc = HiFlowACPModel(plm_dims, 9, task="multiclass")
    l_mc, a_mc = m_mc(plms, bio_res, mask, bio_global)
    total_l = la_loss(l_mc, y_mc) + 0.2 * supcon(a_mc["features"], y_mc)
    total_l.backward()
    ema = ModelEMA(m_mc)
    ema.update(m_mc)
    scaler = TemperatureScaler("multiclass")
    scaler.fit(l_mc.detach(), y_mc, max_iter=10)

    ml_loss = MultiLabelLogitAdjustedFocalLoss(torch.full((9,), 0.2))
    assert ml_loss(torch.randn(bsz, 9), torch.randint(0, 2, (bsz, 9))).item() > 0

    assert UACDACPsLeakageFree(1454, 9)(plms[0][:, :1, :].squeeze(1), bio_global[:, :430]).shape == (bsz, 9)
    assert DeepACPBiLSTMCNN(9)(tokens, bio_res, mask).shape == (bsz, 9)
    assert SinglePLMMLP(1280, 9)(plms[1], mask).shape == (bsz, 9)
    assert FastDistilledACPModel(9)(tokens, bio_res, mask, bio_global).shape == (bsz, 9)

    seqs = ["KKLFKKILKYL", "KWKLFKKIGAVLKVL", "FLPLGLAANFLPQICKIARKC", "RKKRQRRRRCWTKSIPPKPC"]
    x1, lens = encode_sequences(seqs, max_len=50)
    y_gen = torch.tensor([1, 1, 7, 7])
    dfm = DFMDenoiser(num_classes=9, d_model=64, num_layers=2, num_heads=4, max_len=50)
    ref = DFMDenoiser(num_classes=9, d_model=64, num_layers=2, num_heads=4, max_len=50)
    loss_dfm = dfm_training_loss(dfm, x1, y_gen, lens)
    loss_dfm.backward()
    sampled = sample_ctmc_euler(dfm, 4, 1, lens, steps=5, cfg_scale=2.0)
    dec = decode_tokens(sampled, lens)
    assert len(dec) == 4 and all(len(s) == int(L) for s, L in zip(dec, lens))
    loss_dpo = modpo_step_loss(dfm, ref, x1[:2], lens[:2], x1[2:], lens[2:], y_gen[:2], n_mc=2)
    loss_dpo.backward()

    ddpm = UACDACPsFeatureDiffusion(feat_dim=50, timesteps=10, hidden_dim=64)
    assert ddpm.training_loss(torch.randn(4, 50)).item() > 0
    assert len(ddpm.sample_sequences(lens)) == 4
    cvae = ConditionalVAE(9, max_len=50, latent_dim=16, hidden_dim=64)
    assert cvae.training_loss(x1, y_gen, lens).item() > 0
    assert len(cvae.sample_sequences(1, lens)) == 4
    wgan = ConditionalWGANGP(9, max_len=50, z_dim=16)
    assert len(wgan.sample_sequences(1, lens)) == 4

    div = compute_generation_diversity_novelty(dec, seqs, lens.tolist())
    assert 0.0 <= div["uniqueness"] <= 1.0

    # 3. GPU Throughput & VRAM benchmark on full HiFlowACPModel (B=32, L=54, 5 PLMs)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        bm_model = HiFlowACPModel(plm_dims, 9, task="multiclass").to(dev)
        bm_opt = torch.optim.AdamW(bm_model.parameters(), lr=3e-4)
        bm_scaler = torch.amp.GradScaler("cuda")
        bm_plms = [torch.randn(32, seq_len, d, device=dev, dtype=torch.float16) for d in plm_dims]
        bm_res = torch.randn(32, seq_len, 16, device=dev)
        bm_mask = torch.ones(32, seq_len, device=dev)
        bm_g577 = torch.randn(32, 577, device=dev)
        bm_y = torch.randint(0, 9, (32,), device=dev)

        for step_i in range(30):
            if step_i == 5:
                torch.cuda.synchronize()
                t_bm0 = time.perf_counter()
            bm_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                bm_logits, _ = bm_model(bm_plms, bm_res, bm_mask, bm_g577)
                bm_loss = F.cross_entropy(bm_logits.float(), bm_y)
            bm_scaler.scale(bm_loss).backward()
            bm_scaler.step(bm_opt)
            bm_scaler.update()

        torch.cuda.synchronize()
        ms_per_batch = (time.perf_counter() - t_bm0) * 1000.0 / 25.0
        est_sec_ep = ms_per_batch * 70.0 / 1000.0
        peak_vram_mb = torch.cuda.max_memory_allocated() / 1e6
        print(
            f"[smoke_test] GPU Benchmark ({backend}, B=32, L=54): {ms_per_batch:.1f} ms/batch "
            f"(~{est_sec_ep:.2f} s/epoch @ 70 batches) | peak VRAM={peak_vram_mb:.1f} MB",
            flush=True,
        )
        assert ms_per_batch < 150.0, f"HiFlowACPModel too slow on GPU: {ms_per_batch:.1f} ms/batch"
        del bm_model, bm_opt, bm_scaler, bm_plms, bm_res, bm_mask, bm_g577, bm_y, bm_logits, bm_loss
        torch.cuda.empty_cache()

    print("[smoke_test] Full PyTorch models + DFM + MO-DPO + Baselines PASSED.", flush=True)


if __name__ == "__main__":
    run_syntax_checks()
    run_numpy_smoke_tests()
    run_torch_smoke_tests()
