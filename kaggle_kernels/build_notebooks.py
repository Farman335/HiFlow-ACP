"""Build all three Kaggle GPU notebooks and verify Python syntax of every cell."""

from __future__ import annotations

import ast
from pathlib import Path

import nbformat

from .nb_stage2_plm import build_stage2_plm_notebook
from .nb_stage34_train import build_stage34_train_notebook
from .nb_stage58_gen import build_stage58_gen_notebook


def build_all() -> None:
    root = Path(__file__).resolve().parents[1]
    build_stage2_plm_notebook(root)
    build_stage34_train_notebook(root)
    build_stage58_gen_notebook(root)

    nb_paths = [
        root / "kaggle_kernels" / "stage2_plm" / "hiflow_stage2_plm.ipynb",
        root / "kaggle_kernels" / "stage34_train" / "hiflow_stage34_train.ipynb",
        root / "kaggle_kernels" / "stage58_gen" / "hiflow_stage58_gen.ipynb",
    ]
    for nb_path in nb_paths:
        nb = nbformat.read(nb_path, as_version=4)
        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        for i, cell in enumerate(code_cells):
            ast.parse(cell.source, filename=f"{nb_path.name}#cell{i}")
        print(f"[build_notebooks] Verified {nb_path.name} ({len(code_cells)} code cells, AST valid)", flush=True)


if __name__ == "__main__":
    build_all()
