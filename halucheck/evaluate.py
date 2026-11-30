"""Score detectors on the RAGTruth test subset:  python -m halucheck.evaluate lexical nli-whole [nli-sentence] [--model M]

Writes docs/scores_<detector>.json (per-example scores, so metrics can be recomputed without rerunning models) and prints
answer-level AUROC overall and per task, plus sentence-level AUROC where the detector scores sentences.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from .data import ROOT, halubench, sentence_labels, subset


def auroc(y, s):
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def build(name, model):
    from .detectors import NLI, Lexical, NLISentence, NLIWhole

    if name == "lexical":
        return Lexical()
    nli = NLI(model)
    if name == "nli-whole+q":
        return NLIWhole(nli, with_question=True)
    return {"nli-whole": NLIWhole, "nli-sentence": NLISentence}[name](nli)


def run(name, model="cross-encoder/nli-deberta-v3-small", data="ragtruth", tag="", per_cell=50):
    det = build(name, model)
    exs = subset(per_cell=per_cell) if data == "ragtruth" else list(halubench())
    rows, t = [], time.time()
    for i, ex in enumerate(exs):
        s, ss = det.score(ex)
        rows.append({"id": ex.id, "task": ex.task, "model": ex.model, "source": ex.source, "label": int(ex.hallucinated),
                     "score": s, "sent_scores": ss, "sent_labels": sentence_labels(ex) if ss is not None else None})
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(exs)}  {time.time() - t:.0f}s", flush=True)
    label = f"{name}{tag}" + ("" if data == "ragtruth" else f"@{data}")
    out = {"detector": name, "model": model if name != "lexical" else None, "data": data, "seconds": round(time.time() - t, 1),
           "nli_calls": getattr(getattr(det, "nli", None), "calls", 0), "rows": rows}
    (ROOT / "docs" / f"scores_{label}.json").write_text(json.dumps(out))
    report(label, out)
    return out


def report(label, out):
    rows = out["rows"]
    y, s = [r["label"] for r in rows], [r["score"] for r in rows]
    line = f"{label:28s} answer AUROC {auroc(y, s):.3f}"
    groups = sorted({r["task"] if out["data"] == "ragtruth" else r["source"] for r in rows})
    macro = np.nanmean([auroc([r["label"] for r in rows if (r["task"] if out["data"] == "ragtruth" else r["source"]) == g],
                              [r["score"] for r in rows if (r["task"] if out["data"] == "ragtruth" else r["source"]) == g])
                        for g in groups])
    line += f" (macro {macro:.3f}):"
    for g in sorted({r["task"] if out["data"] == "ragtruth" else r["source"] for r in rows}):
        sub = [r for r in rows if (r["task"] if out["data"] == "ragtruth" else r["source"]) == g]
        line += f"  {g} {auroc([r['label'] for r in sub], [r['score'] for r in sub]):.3f}"
    if rows[0]["sent_scores"] is not None and out["data"] == "ragtruth":
        sy = [l for r in rows for l in r["sent_labels"]]
        ss = [v for r in rows for v in r["sent_scores"]]
        line += f"   | sentence AUROC {auroc(sy, ss):.3f} ({len(sy)} sentences)"
    print(line + f"   [{out['seconds']:.0f}s]", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("detectors", nargs="+")
    ap.add_argument("--model", default="cross-encoder/nli-deberta-v3-small")
    ap.add_argument("--data", default="ragtruth")
    ap.add_argument("--tag", default="")
    ap.add_argument("--per-cell", type=int, default=50, help="RAGTruth examples per task x generator (50 -> 900)")
    a = ap.parse_args()
    for d in a.detectors:
        run(d, a.model, a.data, a.tag, a.per_cell)
