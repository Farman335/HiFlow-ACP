"""Generator for Kernel 1: Stage 2 Multi-PLM Per-Residue Feature Extraction."""

from __future__ import annotations

from pathlib import Path

from .nb_utils import write_kaggle_notebook


def build_stage2_plm_notebook(project_root: Path) -> None:
    cells = [
        (
            "markdown",
            "# HiFlow-ACP Stage 2: Per-Residue Multi-PLM Feature Extraction\n"
            "Extracts float16 `(N_unique, 54, D)` per-residue representations across 5 diverse PLMs "
            "(ProtBERT-BFD, ESM-2 650M, ProtT5-XL-UniRef50, ESM-C 600M, ProGen2-small + PPL).",
        ),
        (
            "code",
            r'''
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

os.environ["TOKENIZERS_PARALLELISM"] = "false"

def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)

log("=== HiFlow-ACP Stage 2 Multi-PLM Extraction Starting ===")
subprocess.run(["nvidia-smi"], check=False)
assert torch.cuda.is_available(), "CUDA GPU is required for Stage 2 PLM extraction!"
log(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# Locate workspace dataset folder under /kaggle/input
input_root = Path("/kaggle/input")
ws_candidates = list(input_root.rglob("unique_sequences.csv"))
assert ws_candidates, f"Could not find unique_sequences.csv under {input_root}"
PROC_DIR = ws_candidates[0].parent
SRC_PARENT = PROC_DIR.parent
for p in [PROC_DIR, SRC_PARENT, SRC_PARENT / "src"]:
    if (p / "hiflow_acp").exists() or (p / "src" / "hiflow_acp").exists():
        sys_p = str(p / "src") if (p / "src" / "hiflow_acp").exists() else str(p)
        if sys_p not in sys.path:
            sys.path.insert(0, sys_p)

log(f"PROC_DIR={PROC_DIR} | sys.path[0]={sys.path[0]}")

# Install sentencepiece + biopython + tiktoken BEFORE importing hiflow_acp (never touch Kaggle torch)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentencepiece", "biopython", "tiktoken", "protobuf"], check=False)

# Run full PyTorch unit & shape smoke tests on Kaggle GPU environment
from hiflow_acp.smoke_test import run_syntax_checks, run_torch_smoke_tests
run_syntax_checks()
run_torch_smoke_tests()
''',
        ),
        (
            "code",
            r'''
import transformers
log(f"torch={torch.__version__} | transformers={transformers.__version__}")

OUT_DIR = Path("/kaggle/working")
df_unique = pd.read_csv(PROC_DIR / "unique_sequences.csv")
seqs = df_unique["Sequence"].tolist()
lengths = df_unique["length"].to_numpy(dtype=np.int32)
seq_mask = np.load(PROC_DIR / "seq_mask.npy")
N_SEQ = len(seqs)
L_MAX = seq_mask.shape[1]
log(f"Loaded {N_SEQ} unique sequences | L_MAX={L_MAX} | min_len={lengths.min()} | max_len={lengths.max()}")
''',
        ),
        (
            "code",
            r'''
from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    AutoTokenizer,
    BertModel,
    BertTokenizer,
    EsmModel,
    EsmTokenizer,
    GPT2LMHeadModel,
    GPT2Tokenizer,
    T5EncoderModel,
    T5Tokenizer,
)

def free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def verify_and_save(name: str, arr: np.ndarray) -> dict:
    assert arr.shape[0] == N_SEQ and arr.shape[1] == L_MAX, f"{name} bad shape {arr.shape}"
    assert not np.isnan(arr).any(), f"NaNs found in {name}"
    assert not np.isinf(arr).any(), f"Infs found in {name}"
    # Strictly zero out padding positions
    arr = arr * seq_mask[:, :, None].astype(arr.dtype)
    path = OUT_DIR / f"plm_{name}.npy"
    np.save(path, arr.astype(np.float16))
    mb = path.stat().st_size / (1024 ** 2)
    log(f"Saved {path.name}: shape={arr.shape}, dtype=float16, size={mb:.1f} MB")
    return {"file": path.name, "shape": list(arr.shape), "dim": int(arr.shape[2]), "size_mb": round(mb, 2)}

manifest = {"n_sequences": N_SEQ, "l_max": L_MAX, "models": {}}
device = torch.device("cuda")
''',
        ),
        (
            "code",
            r'''
# 1. ProtBERT-BFD (1024-D) - use explicit BertTokenizer for transformers v5 compatibility
t0 = time.perf_counter()
log("[1/5] Loading Rostlab/prot_bert_bfd ...")
pb_tok = BertTokenizer.from_pretrained("Rostlab/prot_bert_bfd", do_lower_case=False)
pb_mod = BertModel.from_pretrained("Rostlab/prot_bert_bfd", torch_dtype=torch.float16).to(device).eval()
pb_arr = np.zeros((N_SEQ, L_MAX, 1024), dtype=np.float16)

bs = 128
with torch.no_grad():
    for start in range(0, N_SEQ, bs):
        end = min(start + bs, N_SEQ)
        spaced = [" ".join(list(s[:L_MAX])) for s in seqs[start:end]]
        enc = pb_tok(spaced, return_tensors="pt", padding=True, truncation=True, max_length=L_MAX + 2).to(device)
        out = pb_mod(**enc).last_hidden_state  # (B, L+2, 1024)
        for i in range(end - start):
            L = min(int(lengths[start + i]), L_MAX)
            pb_arr[start + i, :L] = out[i, 1 : 1 + L].cpu().numpy().astype(np.float16)
        if end % 1024 == 0 or end == N_SEQ:
            log(f"  ProtBERT-BFD: {end}/{N_SEQ}")

manifest["models"]["protbert"] = verify_and_save("protbert", pb_arr)
manifest["models"]["protbert"]["model_id"] = "Rostlab/prot_bert_bfd"
manifest["models"]["protbert"]["elapsed_s"] = round(time.perf_counter() - t0, 1)
del pb_mod, pb_tok, pb_arr
free_cuda()
''',
        ),
        (
            "code",
            r'''
# 2. ESM-2 650M (1280-D) - explicit EsmTokenizer/EsmModel
t0 = time.perf_counter()
log("[2/5] Loading facebook/esm2_t33_650M_UR50D ...")
esm2_tok = EsmTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
esm2_mod = EsmModel.from_pretrained("facebook/esm2_t33_650M_UR50D", torch_dtype=torch.float16).to(device).eval()
esm2_arr = np.zeros((N_SEQ, L_MAX, 1280), dtype=np.float16)

bs = 64
with torch.no_grad():
    for start in range(0, N_SEQ, bs):
        end = min(start + bs, N_SEQ)
        batch_seqs = [s[:L_MAX] for s in seqs[start:end]]
        enc = esm2_tok(batch_seqs, return_tensors="pt", padding=True, truncation=True, max_length=L_MAX + 2).to(device)
        out = esm2_mod(**enc).last_hidden_state
        for i in range(end - start):
            L = min(int(lengths[start + i]), L_MAX)
            esm2_arr[start + i, :L] = out[i, 1 : 1 + L].cpu().numpy().astype(np.float16)
        if end % 1024 == 0 or end == N_SEQ:
            log(f"  ESM-2 650M: {end}/{N_SEQ}")

manifest["models"]["esm2"] = verify_and_save("esm2", esm2_arr)
manifest["models"]["esm2"]["model_id"] = "facebook/esm2_t33_650M_UR50D"
manifest["models"]["esm2"]["elapsed_s"] = round(time.perf_counter() - t0, 1)
del esm2_mod, esm2_tok, esm2_arr
free_cuda()
''',
        ),
        (
            "code",
            r'''
# 3. ProtT5-XL-UniRef50 Encoder (1024-D)
t0 = time.perf_counter()
log("[3/5] Loading Rostlab/prot_t5_xl_half_uniref50-enc ...")
t5_tok = T5Tokenizer.from_pretrained("Rostlab/prot_t5_xl_half_uniref50-enc", do_lower_case=False, legacy=True)
t5_mod = T5EncoderModel.from_pretrained("Rostlab/prot_t5_xl_half_uniref50-enc", torch_dtype=torch.float16).to(device).eval()
t5_arr = np.zeros((N_SEQ, L_MAX, 1024), dtype=np.float16)

# Sanity verify T5 tokenizer offset (no leading CLS, trailing </s>)
test_ids = t5_tok("A C D")["input_ids"]
log(f"  ProtT5 sample token count for 'A C D': {len(test_ids)} -> {t5_tok.convert_ids_to_tokens(test_ids)}")

bs = 64
with torch.no_grad():
    for start in range(0, N_SEQ, bs):
        end = min(start + bs, N_SEQ)
        spaced = [" ".join(list(s[:L_MAX])) for s in seqs[start:end]]
        enc = t5_tok(spaced, return_tensors="pt", padding=True, truncation=True, max_length=L_MAX + 2).to(device)
        out = t5_mod(**enc).last_hidden_state
        for i in range(end - start):
            L = min(int(lengths[start + i]), L_MAX)
            t5_arr[start + i, :L] = out[i, :L].cpu().numpy().astype(np.float16)
        if end % 1024 == 0 or end == N_SEQ:
            log(f"  ProtT5-XL: {end}/{N_SEQ}")

manifest["models"]["prott5"] = verify_and_save("prott5", t5_arr)
manifest["models"]["prott5"]["model_id"] = "Rostlab/prot_t5_xl_half_uniref50-enc"
manifest["models"]["prott5"]["elapsed_s"] = round(time.perf_counter() - t0, 1)
del t5_mod, t5_tok, t5_arr
free_cuda()
''',
        ),
        (
            "code",
            r'''
# 4. ESM-C via HuggingFace Transformers (Synthyra/ESMplusplus_large 1152-D -> small 960-D -> Ankh fallback)
t0 = time.perf_counter()
esmc_id = None
esmc_arr = None

for cand_name in ["Synthyra/ESMplusplus_large", "Synthyra/ESMplusplus_small"]:
    try:
        log(f"[4/5] Loading ESM-C HF model: {cand_name} ...")
        esmc_mod = AutoModelForMaskedLM.from_pretrained(
            cand_name, trust_remote_code=True, torch_dtype=torch.float16
        ).to(device).eval()
        esmc_tok = getattr(esmc_mod, "tokenizer", None) or AutoTokenizer.from_pretrained(cand_name, trust_remote_code=True)
        probe_enc = esmc_tok(["ACDEF"], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            probe_out = esmc_mod(**probe_enc, output_hidden_states=True)
        probe_hs = probe_out.hidden_states[-1]
        d_esmc = int(probe_hs.shape[-1])
        start_off = 1 if probe_enc["input_ids"].shape[1] >= 7 else 0
        log(f"  Loaded {cand_name}: probe_toks={tuple(probe_enc['input_ids'].shape)}, start_off={start_off}, dim={d_esmc}")
        esmc_arr = np.zeros((N_SEQ, L_MAX, d_esmc), dtype=np.float16)
        bs = 64
        with torch.no_grad():
            for start in range(0, N_SEQ, bs):
                end = min(start + bs, N_SEQ)
                batch_seqs = [s[:L_MAX] for s in seqs[start:end]]
                enc = esmc_tok(batch_seqs, return_tensors="pt", padding=True, truncation=True, max_length=L_MAX + 2).to(device)
                out = esmc_mod(**enc, output_hidden_states=True).hidden_states[-1]
                for i in range(end - start):
                    L = min(int(lengths[start + i]), L_MAX)
                    esmc_arr[start + i, :L] = out[i, start_off : start_off + L].cpu().numpy().astype(np.float16)
                if end % 1024 == 0 or end == N_SEQ:
                    log(f"  {cand_name}: {end}/{N_SEQ}")
        esmc_id = cand_name
        del esmc_mod, esmc_tok
        free_cuda()
        break
    except Exception as exc:
        log(f"  ESM-C {cand_name} failed ({type(exc).__name__}: {exc})")
        esmc_arr = None
        free_cuda()

if esmc_arr is None:
    for fallback_id in ["ElnaggarLab/ankh-large", "ElnaggarLab/ankh-base"]:
        try:
            log(f"  Falling back to {fallback_id} ...")
            ak_tok = AutoTokenizer.from_pretrained(fallback_id)
            ak_mod = T5EncoderModel.from_pretrained(fallback_id, torch_dtype=torch.float16).to(device).eval()
            d_ak = int(ak_mod.config.d_model)
            esmc_arr = np.zeros((N_SEQ, L_MAX, d_ak), dtype=np.float16)
            bs = 64
            with torch.no_grad():
                for start in range(0, N_SEQ, bs):
                    end = min(start + bs, N_SEQ)
                    batch_seqs = [list(s[:L_MAX]) for s in seqs[start:end]]
                    enc = ak_tok(batch_seqs, is_split_into_words=True, return_tensors="pt", padding=True, truncation=True, max_length=L_MAX + 2).to(device)
                    out = ak_mod(**enc).last_hidden_state
                    for i in range(end - start):
                        L = min(int(lengths[start + i]), L_MAX)
                        esmc_arr[start + i, :L] = out[i, :L].cpu().numpy().astype(np.float16)
            esmc_id = fallback_id
            del ak_mod, ak_tok
            free_cuda()
            break
        except Exception as exc:
            log(f"  Fallback {fallback_id} failed ({type(exc).__name__}: {exc})")
            esmc_arr = None
            free_cuda()
assert esmc_arr is not None, "All ESM-C / Ankh fallbacks failed!"

manifest["models"]["esmc"] = verify_and_save("esmc", esmc_arr)
manifest["models"]["esmc"]["model_id"] = esmc_id
manifest["models"]["esmc"]["elapsed_s"] = round(time.perf_counter() - t0, 1)
del esmc_arr
free_cuda()
''',
        ),
        (
            "code",
            r'''
# 5. ProGen2 Autoregressive Causal LM (hidden states + exact perplexity PPL)
t0 = time.perf_counter()
pg_id = None
pg_arr = None
pg_ppl = np.zeros(N_SEQ, dtype=np.float32)

for cand_pg in ["hugohrban/progen2-small", "nferruz/ProtGPT2"]:
    try:
        log(f"[5/5] Loading causal protein LM: {cand_pg} ...")
        is_progen = "progen2" in cand_pg.lower()
        if is_progen:
            from transformers.modeling_utils import PreTrainedModel
            if not hasattr(PreTrainedModel, "get_head_mask"):
                PreTrainedModel.get_head_mask = lambda self, head_mask, num_hidden_layers, is_attention_chunked=False: [None] * num_hidden_layers
            pg_tok = AutoTokenizer.from_pretrained(cand_pg, trust_remote_code=True)
            pg_mod = AutoModelForCausalLM.from_pretrained(cand_pg, trust_remote_code=True, torch_dtype=torch.float16).to(device).eval()
        else:
            pg_tok = GPT2Tokenizer.from_pretrained(cand_pg)
            pg_mod = GPT2LMHeadModel.from_pretrained(cand_pg, torch_dtype=torch.float16).to(device).eval()
        if pg_tok.pad_token is None:
            pg_tok.pad_token = pg_tok.eos_token or "<|endoftext|>"
        d_pg = int(pg_mod.config.hidden_size if hasattr(pg_mod.config, "hidden_size") else pg_mod.config.n_embd)
        # Smoke probe on 1 sequence before allocating/looping
        probe_txt = "1ACDEF2" if is_progen else "<|endoftext|>\nACDEF\n<|endoftext|>"
        probe_enc = pg_tok(probe_txt, return_tensors="pt").to(device)
        with torch.no_grad():
            probe_out = pg_mod(input_ids=probe_enc["input_ids"], labels=probe_enc["input_ids"], output_hidden_states=True)
        log(f"  Verified {cand_pg}: probe_hs={tuple(probe_out.hidden_states[-1].shape)}, ppl={float(torch.exp(probe_out.loss.float())):.2f}")
        pg_arr = np.zeros((N_SEQ, L_MAX, d_pg), dtype=np.float16)

        bs = 64
        with torch.no_grad():
            for start in range(0, N_SEQ, bs):
                end = min(start + bs, N_SEQ)
                for i in range(end - start):
                    raw_s = seqs[start + i][:L_MAX]
                    L = len(raw_s)
                    text = f"1{raw_s}2" if is_progen else f"<|endoftext|>\n{raw_s}\n<|endoftext|>"
                    enc = pg_tok(text, return_tensors="pt").to(device)
                    input_ids = enc["input_ids"]
                    out = pg_mod(input_ids=input_ids, labels=input_ids, output_hidden_states=True)
                    pg_ppl[start + i] = float(torch.exp(out.loss.float().clamp(max=20.0)).item())
                    # Align causal token hidden states to L residues via linear interpolation if BPE merged
                    hs = out.hidden_states[-1][0]  # (T, D)
                    if is_progen and hs.size(0) >= L + 2:
                        res_hs = hs[1 : 1 + L]
                    elif hs.size(0) > 2:
                        core = hs[1:-1] if hs.size(0) > 3 else hs
                        res_hs = torch.nn.functional.interpolate(
                            core.float().unsqueeze(0).transpose(1, 2),
                            size=L,
                            mode="linear",
                            align_corners=False,
                        ).transpose(1, 2).squeeze(0).to(torch.float16)
                    else:
                        res_hs = hs[:1].expand(L, d_pg)
                    pg_arr[start + i, :L] = res_hs.cpu().numpy().astype(np.float16)
                if end % 1024 == 0 or end == N_SEQ:
                    log(f"  {cand_pg}: {end}/{N_SEQ} | mean_ppl={pg_ppl[max(0, end-bs):end].mean():.2f}")
        pg_id = cand_pg
        del pg_mod, pg_tok
        free_cuda()
        break
    except Exception as exc:
        log(f"  Causal LM {cand_pg} failed ({type(exc).__name__}: {exc})")
        pg_arr = None
        free_cuda()

assert pg_arr is not None, "Both ProGen2 and ProtGPT2 extraction failed!"
manifest["models"]["progen2"] = verify_and_save("progen2", pg_arr)
manifest["models"]["progen2"]["model_id"] = pg_id
manifest["models"]["progen2"]["elapsed_s"] = round(time.perf_counter() - t0, 1)
np.save(OUT_DIR / "progen2_ppl.npy", pg_ppl)
manifest["progen2_ppl_summary"] = {
    "mean": round(float(pg_ppl.mean()), 3),
    "median": round(float(np.median(pg_ppl)), 3),
    "min": round(float(pg_ppl.min()), 3),
    "max": round(float(pg_ppl.max()), 3),
}
del pg_arr
free_cuda()

(OUT_DIR / "plm_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
log("ALL 5 PLMs EXTRACTED AND VERIFIED SUCCESSFULLY!")
print(json.dumps(manifest, indent=2), flush=True)
''',
        ),
    ]

    write_kaggle_notebook(
        out_dir=project_root / "kaggle_kernels" / "stage2_plm",
        slug="hiflow-acp-stage2-plm",
        title="HiFlow ACP Stage2 PLM",
        nb_filename="hiflow_stage2_plm.ipynb",
        cells=cells,
        dataset_sources=["zahrrrrreee/hiflow-acp-workspace"],
        enable_gpu=True,
        enable_internet=True,
    )
