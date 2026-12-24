"""Kaggle GPU environment and PyTorch CUDA verification script for HiFlow-ACP."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def get_disk_info(target_dir: Path) -> dict[str, Any]:
    """Return total, used, and free disk space in GB for the target directory."""
    check_path = target_dir if target_dir.exists() else Path.cwd()
    usage = shutil.disk_usage(check_path)
    gb = 1024 ** 3
    return {
        "path": str(check_path),
        "total_gb": round(usage.total / gb, 2),
        "used_gb": round(usage.used / gb, 2),
        "free_gb": round(usage.free / gb, 2),
    }


def get_nvidia_smi() -> dict[str, Any]:
    """Run nvidia-smi and capture exit status and output without raising."""
    try:
        proc = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        return {
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except FileNotFoundError as exc:
        return {"returncode": -1, "stdout": "", "stderr": f"nvidia-smi not found: {exc}"}
    except Exception as exc:  # pragma: no cover - defensive fallback
        return {"returncode": -1, "stdout": "", "stderr": f"nvidia-smi error: {exc}"}


def run_torch_cuda_check() -> dict[str, Any]:
    """Inspect PyTorch CUDA availability and execute a 1024x1024 GPU matmul benchmark."""
    try:
        import torch
    except Exception as exc:
        return {
            "torch_installed": False,
            "torch_version": None,
            "cuda_version": None,
            "cuda_available": False,
            "device_count": 0,
            "devices": [],
            "error": str(exc),
        }

    cuda_available = bool(torch.cuda.is_available())
    device_count = int(torch.cuda.device_count()) if cuda_available else 0
    devices: list[dict[str, Any]] = []

    for idx in range(device_count):
        props = torch.cuda.get_device_properties(idx)
        devices.append(
            {
                "index": idx,
                "name": props.name,
                "total_memory_gb": round(props.total_memory / (1024 ** 3), 2),
                "multi_processor_count": props.multi_processor_count,
                "compute_capability": f"{props.major}.{props.minor}",
            }
        )

    result: dict[str, Any] = {
        "torch_installed": True,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": cuda_available,
        "device_count": device_count,
        "devices": devices,
    }

    if cuda_available and device_count > 0:
        # Run a small synchronization-guarded matmul to verify live CUDA kernel execution.
        torch.manual_seed(42)
        a = torch.randn(1024, 1024, device="cuda")
        torch.cuda.synchronize()
        start = time.perf_counter()
        c = a @ a
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        result["matmul_benchmark"] = {
            "shape": [1024, 1024],
            "elapsed_ms": round(elapsed_ms, 3),
            "checksum": round(float(c.sum().item()), 6),
        }

    return result


def main() -> int:
    """Collect system, GPU, and CUDA benchmark diagnostics and write gpu_status.json."""
    working_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
    output_path = working_dir / "gpu_status.json"

    status: dict[str, Any] = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "disk": get_disk_info(working_dir),
        "nvidia_smi": get_nvidia_smi(),
        "pytorch": run_torch_cuda_check(),
    }
    status["cuda_available"] = status["pytorch"].get("cuda_available", False)

    print("=== HiFlow-ACP Kaggle GPU Verification ===")
    print(f"Python: {status['python_version'].splitlines()[0]}")
    print(f"Platform: {status['platform']} | CPUs: {status['cpu_count']}")
    print(f"Disk ({status['disk']['path']}): {status['disk']['free_gb']} GB free / {status['disk']['total_gb']} GB total")
    print("--- nvidia-smi ---")
    print(status["nvidia_smi"]["stdout"] or status["nvidia_smi"]["stderr"] or "No output")
    print("--- PyTorch CUDA ---")
    print(json.dumps(status["pytorch"], indent=2))

    output_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(f"Wrote GPU diagnostics to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
