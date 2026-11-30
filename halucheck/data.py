"""RAGTruth (span-labelled hallucinations in RAG outputs) and HaluBench (cross-domain answer-level labels).

RAGTruth test: 2,700 responses = 3 tasks (QA, Summary, Data2txt) x 6 generators (GPT-4, GPT-3.5, Mistral-7B, Llama-2 7/13/70B).
Every hallucinated span is marked with character offsets in the output, so we can grade both "is this answer hallucinated?" and
"which sentence is?".

We evaluate on a fixed, stratified subset (default 50 responses per task x model = 900) to keep CPU runtimes reasonable.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Example:
    id: str
    task: str
    model: str
    context: str
    question: str
    answer: str
    spans: list[tuple[int, int]] = field(default_factory=list)  # hallucinated character spans in `answer`
    source: str = "ragtruth"

    @property
    def hallucinated(self) -> bool:
        return bool(self.spans)


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\n+")


def sentences(text: str) -> list[tuple[int, int]]:
    """Character spans of sentences (also splitting on newlines, which Data2txt outputs use a lot)."""
    out, start = [], 0
    for m in _SENT.finditer(text):
        if text[start:m.start()].strip():
            out.append((start, m.start()))
        start = m.end()
    if text[start:].strip():
        out.append((start, len(text)))
    return out


def sentence_labels(ex: Example) -> list[int]:
    """A sentence is hallucinated if it overlaps any gold span."""
    return [int(any(a < e and s < b for a, b in ex.spans)) for s, e in sentences(ex.answer)]


@lru_cache
def ragtruth(split: str = "test") -> list[Example]:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    df = pd.read_parquet(hf_hub_download("wandb/RAGTruth-processed", f"data/{split}-00000-of-00001.parquet", repo_type="dataset"))
    out = []
    for r in df.itertuples():
        spans = [(int(s["start"]), int(s["end"])) for s in json.loads(r.hallucination_labels)]
        out.append(Example(str(r.id), r.task_type, r.model, r.context, r.query, r.output, spans))
    return out


def subset(split: str = "test", per_cell: int = 50, seed: int = 0) -> list[Example]:
    rng = random.Random(seed)
    cells: dict[tuple[str, str], list[Example]] = {}
    for ex in ragtruth(split):
        cells.setdefault((ex.task, ex.model), []).append(ex)
    out = []
    for key in sorted(cells):
        xs = cells[key][:]
        rng.shuffle(xs)
        out += xs[:per_cell]
    return out


@lru_cache
def halubench(per_source: int = 150, seed: int = 0) -> list[Example]:
    """Cross-domain check: answer-level PASS/FAIL labels from HaluBench (no spans). RAGTruth and HaluEval rows are skipped:
    RAGTruth is our main benchmark and HaluEval is synthetic."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    df = pd.read_parquet(hf_hub_download("PatronusAI/HaluBench", "data/test-00000-of-00001.parquet", repo_type="dataset"))
    rng = random.Random(seed)
    out = []
    for src in ["DROP", "pubmedQA", "covidQA", "FinanceBench"]:
        rows = [r for r in df[df.source_ds == src].itertuples()]
        rng.shuffle(rows)
        for r in rows[:per_source]:
            fail = r.label == "FAIL"
            out.append(Example(str(r.id), "QA", "-", r.passage, r.question, str(r.answer),
                               [(0, len(str(r.answer)))] if fail else [], source=src))
    return out
