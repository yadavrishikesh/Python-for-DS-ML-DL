#!/usr/bin/env python3
"""Turn the lab scripts in notebooks/src/*.py into ONE Colab notebook, notebooks/Python_Course_All_Labs.ipynb.

Each script is written in the "percent" format:
    # %% [markdown]
    # # A heading
    # Some text
    # %%
    x = 1   # a code cell

Each lab script becomes one part of the notebook, introduced by a large coloured banner.
(build() can still write a single lab as its own notebook if ever needed.)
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


# ---------------------------------------------------------------------------
# One combined notebook with all four labs, separated by large banners.
# ---------------------------------------------------------------------------
COMBINED = "Python_Course_All_Labs.ipynb"
PART_COLOURS = ["#1f4e79", "#2e7d32", "#b45f06", "#6a1b9a"]


def md(lines, cell_id=None):
    meta = {"id": cell_id} if cell_id else {}
    return {"cell_type": "markdown", "metadata": meta,
            "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]}


def banner(k, n, title, minutes, colour):
    """A big, coloured part banner. The H1 heading also drives Colab's table of contents."""
    return md([
        f'<div style="background:{colour};color:white;padding:22px 26px;border-radius:10px;margin:28px 0 8px 0">',
        f'<div style="font-size:15px;letter-spacing:3px;opacity:0.85">PART {k} OF {n} &nbsp;·&nbsp; ≈ {minutes} MIN</div>',
        f'<div style="font-size:30px;font-weight:bold;margin-top:6px">{title}</div>',
        '</div>',
        '',
        f'# Part {k} · {title}',
    ], f"part-{k}")


def end_banner(k, n, next_title, colour):
    nxt = f"Next: **Part {k + 1} · {next_title}** ↓" if next_title else "This is the end of the hands-on session. Thank you!"
    return md([
        f'<div style="border-top:4px solid {colour};border-bottom:4px solid {colour};padding:10px 4px;margin:24px 0;text-align:center">',
        f'<span style="font-size:18px;font-weight:bold;color:{colour}">✅ End of Part {k} of {n}</span>',
        '</div>',
        '',
        nxt,
    ], f"end-part-{k}")


def build_combined(paths):
    import re
    labs = []
    for p in paths:
        cells = cells_from(p.read_text())
        first = "".join(cells[0]["source"]).splitlines()
        m = re.match(r"#\s*Lab\s*\d+\s*·\s*(.*)", first[0])
        title = m.group(1).strip() if m else p.stem
        mins = re.search(r"(\d+)\s*min", "".join(cells[0]["source"]))
        # drop the lab's own title and course line; keep the rest of its introduction
        rest = [l for l in first[1:] if not l.startswith("**Short course")]
        if p.stem.startswith("01"):   # its 'four notebooks' table is replaced by the overview at the top
            rest = [l for l in rest if not l.startswith("|") and "first of four" not in l]
        while rest and not rest[0].strip():
            rest.pop(0)
        body = ([md(rest)] if rest else []) + cells[1:]
        for c in body:
            if c["cell_type"] == "markdown":
                c["source"] = [re.sub(r"[Nn]otebook 0(\d)", r"Part \1", l) for l in c["source"]]
        labs.append((title, int(mins.group(1)) if mins else None, body))

    n = len(labs)
    rows = [f"| [Part {k} · {t}](#part-{k}) | {m} min |" for k, (t, m, _) in enumerate(labs, 1)]
    intro = md([
        '<div style="background:#0b2545;color:white;padding:26px 28px;border-radius:12px">',
        '<div style="font-size:15px;letter-spacing:3px;opacity:0.85">HANDS-ON SESSION · ALL LABS IN ONE NOTEBOOK</div>',
        '<div style="font-size:32px;font-weight:bold;margin-top:6px">Introduction to Python for Data Science, Machine &amp; Deep Learning</div>',
        '<div style="font-size:16px;margin-top:8px">Rishikesh Yadav, Assistant Professor, IIT Mandi &nbsp;·&nbsp; Teaching assistant: Vedant Vibhor, PhD student</div>',
        '</div>',
        '',
        '# Hands-on session: all four labs',
        '',
        f'This notebook contains all {n} labs of the course, one after the other (about one hour in total).',
        'Each part starts with a large coloured banner and ends with an "End of Part" line, so you always know where you are.',
        'Open the **table of contents** (the ☰ icon on the left in Colab) to jump between parts.',
        '',
        '| Part | Time |',
        '|---|---|',
        *rows,
        '',
        '**How to use a notebook.** A notebook is a list of *cells*. Text cells (like this one) explain; code cells run Python.',
        'Click a code cell and press **Shift + Enter** to run it and move to the next one. Run the cells *in order*:',
        'a cell can use anything that an earlier cell created. Each part loads its own libraries and data, so you can also',
        'start at any part: click its first code cell and run from there.',
        '',
        '**Exercises** are marked ✍️. Type your answer in the empty cell under each one; a worked solution hides under',
        '*"Show solution"*. Everything else runs as it is, so *Runtime → Run all* works from top to bottom.',
    ], "course-intro")

    cells = [intro]
    for k, (title, mins, body) in enumerate(labs, 1):
        colour = PART_COLOURS[(k - 1) % len(PART_COLOURS)]
        cells.append(banner(k, n, title, mins, colour))
        cells.extend(body)
        cells.append(end_banner(k, n, labs[k][0] if k < n else None, colour))

    meta = {
        "colab": {"provenance": [], "toc_visible": True},
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"},
    }
    badge = {"cell_type": "markdown", "metadata": {"id": "colab-badge"},
             "source": [f'<a href="{COLAB}{COMBINED}" target="_parent">'
                        '<img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>']}
    nb = {"nbformat": 4, "nbformat_minor": 0, "metadata": meta, "cells": [badge] + cells}
    out = OUT / COMBINED
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print(f"{out.name:50s} {len(nb['cells']):3d} cells")


if __name__ == "__main__":
    # Only the single combined notebook is published (one notebook is easier to teach from).
    build_combined(sorted(SRC.glob("[0-9]*.py")))
