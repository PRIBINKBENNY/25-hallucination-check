"""Figures:  python -m halucheck.viz"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .data import ROOT
from .evaluate import auroc

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})
COL = {"lexical": "#adb5bd", "nli-whole": "#f4a261", "nli-sentence": "#2a9d8f", "nli-sentence-base": "#264653",
       "nli-sentence+lexical": "#e76f51"}


def load_scores(labels):
    S = {lab: json.loads((ROOT / "docs" / f"scores_{lab}.json").read_text()) for lab in labels}
    common = set.intersection(*[{r["id"] + r["model"] for r in s["rows"]} for s in S.values()])
    return {lab: [r for r in s["rows"] if r["id"] + r["model"] in common] for lab, s in S.items()}, len(common)


def task_bars(labels, out="auroc.png", title=None):
    R, n = load_scores(labels)
    tasks = ["QA", "Summary", "Data2txt"]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    x = np.arange(len(tasks) + 1)
    w = 0.8 / len(labels)
    for i, lab in enumerate(labels):
        rows = R[lab]
        vals = [auroc([r["label"] for r in rows if r["task"] == t], [r["score"] for r in rows if r["task"] == t]) for t in tasks]
        vals.append(np.mean(vals))
        bars = ax.bar(x + (i - (len(labels) - 1) / 2) * w, vals, w, color=COL.get(lab), label=lab)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.2f}", ha="center", fontsize=8)
    ax.axhline(0.5, color="#333", ls="--", lw=1)
    ax.text(len(tasks) + 0.45, 0.505, "chance", fontsize=8)
    ax.set_xticks(x, tasks + ["macro avg"])
    ax.set(ylabel="AUROC: is this answer hallucinated?", ylim=(0.3, 1.0))
    ax.legend(frameon=False, ncol=len(labels), loc="upper left")
    ax.set_title(title or f"RAGTruth, {n} answers from 6 LLMs", loc="left", weight="bold")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / out, dpi=110, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    import sys

    task_bars(sys.argv[1:] or ["lexical", "nli-whole"])
