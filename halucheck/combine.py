"""Do the detectors add up?  python -m halucheck.combine  ->  docs/combine.json

Logistic regression on [lexical, nli-whole, nli-sentence] answer scores, trained and scored with 5-fold cross-validation
stratified by task, on the 360 answers that all three detectors scored. Out-of-fold predictions only: no answer is scored by a
model that saw it. Also fits lexical + nli-whole on the larger 900-answer set.
"""
from __future__ import annotations

import json

import numpy as np

from .data import ROOT
from .evaluate import auroc
from .viz import load_scores

TASKS = ["QA", "Summary", "Data2txt"]


def oof(X, y, groups, seed=0, folds=5):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    strat = np.array([f"{g}-{t}" for g, t in zip(groups, y)])
    pred = np.zeros(len(y))
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, strat):
        sc = StandardScaler().fit(X[tr])
        m = LogisticRegression(C=1.0, max_iter=1000).fit(sc.transform(X[tr]), y[tr])
        pred[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
    return pred


def per_task(y, s, task):
    v = {t: auroc(y[task == t], s[task == t]) for t in TASKS}
    v["macro"] = float(np.mean([v[t] for t in TASKS]))
    return v


def run(labels):
    R, n = load_scores(labels)
    rows0 = R[labels[0]]
    y = np.array([r["label"] for r in rows0])
    task = np.array([r["task"] for r in rows0])
    X = np.column_stack([[r["score"] for r in R[lab]] for lab in labels])
    out = {lab: per_task(y, X[:, i], task) for i, lab in enumerate(labels)}
    out["combined (5-fold LR)"] = per_task(y, oof(X, y, task), task)
    return n, out


def main():
    res = {}
    for labels in (["lexical", "nli-whole"], ["lexical", "nli-whole", "nli-sentence"]):
        n, out = run(labels)
        res[f"{' + '.join(labels)} (n={n})"] = out
        print(f"--- {' + '.join(labels)}  on {n} answers")
        for k, v in out.items():
            print(f"  {k:24s} " + "  ".join(f"{t} {v[t]:.3f}" for t in TASKS + ["macro"]))
    (ROOT / "docs" / "combine.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
