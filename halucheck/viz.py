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


def sentence_hist(out="sentences.png"):
    R, n = load_scores(["lexical", "nli-sentence"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=False)
    for ax, lab, xl in zip(axes, ["lexical", "nli-sentence"], ["share of content words not in the context",
                                                               "1 − P(entailed by best context chunk)"]):
        rows = R[lab]
        ok = [v for r in rows for v, l in zip(r["sent_scores"], r["sent_labels"]) if not l]
        bad = [v for r in rows for v, l in zip(r["sent_scores"], r["sent_labels"]) if l]
        bins = np.linspace(0, 1, 21)
        ax.hist(ok, bins, density=True, alpha=0.6, color="#2a9d8f", label=f"supported sentences ({len(ok)})")
        ax.hist(bad, bins, density=True, alpha=0.6, color="#e76f51", label=f"hallucinated sentences ({len(bad)})")
        sy = [l for r in rows for l in r["sent_labels"]]
        ss = [v for r in rows for v in r["sent_scores"]]
        ax.set(xlabel=xl, ylabel="density")
        ax.set_title(f"{lab}: sentence AUROC {auroc(sy, ss):.2f}", loc="left", weight="bold")
        ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / out, dpi=110, facecolor="white")
    plt.close(fig)


def halubench_bars(out="halubench.png"):
    labs = [l for l in ["lexical", "nli-whole", "nli-whole+q"] if (ROOT / "docs" / f"scores_{l}@halubench.json").exists()]
    S = {l: json.loads((ROOT / "docs" / f"scores_{l}@halubench.json").read_text())["rows"] for l in labs}
    srcs = ["DROP", "FinanceBench", "covidQA", "pubmedQA"]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(srcs) + 1)
    w = 0.8 / len(labs)
    cols = {"lexical": "#adb5bd", "nli-whole": "#f4a261", "nli-whole+q": "#e76f51"}
    for i, l in enumerate(labs):
        v = [auroc([r["label"] for r in S[l] if r["source"] == s], [r["score"] for r in S[l] if r["source"] == s]) for s in srcs]
        v.append(np.mean(v))
        bars = ax.bar(x + (i - (len(labs) - 1) / 2) * w, v, w, color=cols[l], label=l)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.2f}", ha="center", fontsize=8)
    ax.axhline(0.5, color="#333", ls="--", lw=1)
    ax.set_xticks(x, srcs + ["macro avg"])
    ax.set(ylabel="AUROC", ylim=(0.3, 0.9))
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.set_title("Cross-domain: HaluBench (600 answers, 150 per source), no re-tuning", loc="left", weight="bold")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / out, dpi=110, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    import sys

    args = sys.argv[1:] or ["lexical", "nli-whole"]
    task_bars(args)
    if "nli-sentence" in args:
        sentence_hist()
    halubench_bars()
