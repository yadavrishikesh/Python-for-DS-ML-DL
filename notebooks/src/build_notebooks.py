#!/usr/bin/env python3
"""Turn the lab scripts in notebooks/src/*.py into Colab notebooks in notebooks/.

Each script is written in the "percent" format:
    # %% [markdown]
    # # A heading
    # Some text
    # %%
    x = 1   # a code cell

Every notebook gets an "Open in Colab" badge as its first cell.
Usage:  python3 notebooks/src/build_notebooks.py
"""
import json
import pathlib

REPO = "yadavrishikesh/Python-for-DS-ML-DL"
SRC = pathlib.Path(__file__).resolve().parent
OUT = SRC.parent
COLAB = f"https://colab.research.google.com/github/{REPO}/blob/main/notebooks/"


def cells_from(text):
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        lines = buf[:]
        while lines and not lines[-1].strip():
            lines.pop()
        while lines and not lines[0].strip():
            lines.pop(0)
        if not lines:
            return
        if kind == "markdown":
            lines = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in lines]
            cells.append({"cell_type": "markdown", "metadata": {},
                          "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]})
        else:
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                          "outputs": [], "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]})

    for line in text.splitlines():
        if line.startswith("# %%"):
            flush()
            kind, buf = ("markdown" if "[markdown]" in line else "code"), []
        else:
            buf.append(line)
    flush()
    return cells


def build(path):
    meta = {
        "colab": {"provenance": [], "toc_visible": True},
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"},
    }
    out = OUT / (path.stem + ".ipynb")
    badge = {"cell_type": "markdown", "metadata": {"id": "colab-badge"},
             "source": [f'<a href="{COLAB}{out.name}" target="_parent">'
                        '<img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>']}
    nb = {"nbformat": 4, "nbformat_minor": 0, "metadata": meta, "cells": [badge] + cells_from(path.read_text())}
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print(f"{out.name:50s} {len(nb['cells']):3d} cells")


if __name__ == "__main__":
    for p in sorted(SRC.glob("[0-9]*.py")):
        build(p)
