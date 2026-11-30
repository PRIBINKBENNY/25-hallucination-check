"""Hallucination detectors. Each returns, for an Example, an answer-level score (higher = more likely hallucinated) and,
where it can, one score per answer sentence.

* lexical        : share of the answer's content words (and numbers) that never appear in the context
* nli-whole      : one NLI call, premise = context (truncated to fit), hypothesis = whole answer; score = 1 - P(entailment)
* nli-sentence   : every answer sentence against every context chunk; a sentence is supported by its best chunk;
                   answer score = its least-supported sentence
"""
from __future__ import annotations

import re

import numpy as np

from .data import Example, sentences

_TOK = re.compile(r"[A-Za-z]+|\d+(?:[.,]\d+)*")
STOP = set("""a an the and or but if of to in on at by for with from as is are was were be been being it its this that these those
which who whom what when where why how not no so than then there their they them he she his her we our you your i me my do does did
has have had will would can could should may might must also into about over after before more most such only very just up out
s t""".split())


def content_words(text: str) -> list[str]:
    return [w.lower() for w in _TOK.findall(text) if w.lower() not in STOP]


class Lexical:
    name = "lexical"

    def score(self, ex: Example):
        ctx = set(content_words(ex.context + " " + ex.question))
        sent_scores = []
        for s, e in sentences(ex.answer):
            ws = content_words(ex.answer[s:e])
            sent_scores.append(sum(w not in ctx for w in ws) / len(ws) if ws else 0.0)
        ws = content_words(ex.answer)
        whole = sum(w not in ctx for w in ws) / len(ws) if ws else 0.0
        return whole, sent_scores


class NLI:
    """Cross-encoder NLI. `entail_idx` comes from the model config."""

    def __init__(self, model="cross-encoder/nli-deberta-v3-small", max_len=512, chunk_tokens=320, stride=200, batch=16):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        self.m = AutoModelForSequenceClassification.from_pretrained(model).eval()
        self.entail = {v.lower(): k for k, v in self.m.config.id2label.items()}["entailment"]
        self.max_len, self.chunk_tokens, self.stride, self.batch = max_len, chunk_tokens, stride, batch
        self.calls = 0

    def entail_prob(self, premises: list[str], hyps: list[str]) -> np.ndarray:
        out = []
        with self.torch.inference_mode():
            for i in range(0, len(premises), self.batch):
                x = self.tok(premises[i:i + self.batch], hyps[i:i + self.batch], truncation="only_first",
                             max_length=self.max_len, padding=True, return_tensors="pt")
                out.append(self.m(**x).logits.softmax(-1)[:, self.entail].numpy())
        self.calls += len(premises)
        return np.concatenate(out) if out else np.zeros(0)

    def chunks(self, context: str) -> list[str]:
        ids = self.tok(context, add_special_tokens=False).input_ids
        if len(ids) <= self.chunk_tokens:
            return [context]
        return [self.tok.decode(ids[i:i + self.chunk_tokens]) for i in range(0, max(1, len(ids) - self.chunk_tokens + self.stride),
                                                                              self.stride)]


class NLIWhole:
    name = "nli-whole"

    def __init__(self, nli: NLI, with_question: bool = False):
        self.nli, self.with_question = nli, with_question

    def score(self, ex: Example):
        # A bare short answer ("8.97", "49ers") isn't a proposition; "question + answer" is closer to one.
        hyp = f"{ex.question} {ex.answer}" if self.with_question else ex.answer
        p = self.nli.entail_prob([ex.context], [hyp])[0]
        return 1 - float(p), None


class NLISentence:
    name = "nli-sentence"

    def __init__(self, nli: NLI):
        self.nli = nli

    def score(self, ex: Example):
        sents = [ex.answer[s:e] for s, e in sentences(ex.answer)]
        if not sents:
            return 0.0, []
        chunks = self.nli.chunks(ex.context)
        prem = [c for _ in sents for c in chunks]
        hyp = [s for s in sents for _ in chunks]
        p = self.nli.entail_prob(prem, hyp).reshape(len(sents), len(chunks)).max(1)
        sent_scores = [float(v) for v in 1 - p]  # plain floats: np.float32 isn't JSON-serialisable
        return float(max(sent_scores)), sent_scores
