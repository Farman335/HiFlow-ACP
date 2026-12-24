"""Utilities to build Kaggle .ipynb notebooks and kernel-metadata.json files cleanly."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook


def write_kaggle_notebook(
    out_dir: Path,
    slug: str,
    title: str,
    nb_filename: str,
    cells: Sequence[tuple[str, str]],
    dataset_sources: Sequence[str] = (),
    kernel_sources: Sequence[str] = (),
    enable_gpu: bool = True,
    enable_internet: bool = True,
    is_private: bool = True,
    username: str = "zahrrrrreee",
) -> None:
    """Write a Jupyter notebook and matching Kaggle kernel-metadata.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    nb = new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python"}

    for kind, source in cells:
        src = source.strip("\n")
        if kind == "markdown":
            nb.cells.append(new_markdown_cell(src))
        elif kind == "code":
            nb.cells.append(new_code_cell(src))
        else:
            raise ValueError(f"Unsupported cell kind: {kind!r}")

    nb_path = out_dir / nb_filename
    with open(nb_path, "w", encoding="utf-8", newline="\n") as f:
        nbformat.write(nb, f)

    meta: dict[str, Any] = {
        "id": f"{username}/{slug}",
        "title": title,
        "code_file": nb_filename,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": bool(is_private),
        "enable_gpu": bool(enable_gpu),
        "enable_tpu": False,
        "enable_internet": bool(enable_internet),
        "dataset_sources": list(dataset_sources),
        "competition_sources": [],
        "kernel_sources": list(kernel_sources),
        "model_sources": [],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
