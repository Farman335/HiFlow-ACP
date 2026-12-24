"""Download only lightweight (.json, .csv, .png, .pdb, .txt) Kaggle kernel outputs."""

from __future__ import annotations

import sys
from pathlib import Path

import kaggle


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: python -m kaggle_kernels.download_light_outputs <owner/slug> <out_dir>")
    slug = sys.argv[1]
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    files, _ = kaggle.api.kernels_output(
        slug,
        path=str(out_dir),
        file_pattern=r"\.(json|csv|png|pdb|txt)$",
        force=True,
        quiet=False,
    )
    print(f"[download_light_outputs] Retrieved {len(files)} files into {out_dir}")
    for f in files:
        print(" ", f)


if __name__ == "__main__":
    main()
