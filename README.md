# 25 · hallucination-check

**Can you automatically tell when a RAG answer makes things up? Detectors from word overlap to sentence-level NLI, graded on
RAGTruth, where human annotators marked every hallucinated span in answers from GPT-4, GPT-3.5, Llama-2 and Mistral.**

![auroc](docs/auroc.png)

**Status: v0.2, sentence-level NLI (a negative result).**

## Benchmark

[RAGTruth](https://huggingface.co/datasets/wandb/RAGTruth-processed) test set: answers generated *with* retrieved context for three
tasks (question answering, news summarisation, and writing a description from structured business data, "Data2txt"), by six
models. Annotators marked hallucinated character spans. We use a fixed stratified subset: 50 answers per task × model = **900
answers** ([`data.py`](halucheck/data.py)). How often each generator hallucinates on that subset:

| GPT-4 | GPT-3.5 | Llama-2-70B | Llama-2-13B | Llama-2-7B | Mistral-7B |
|---|---|---|---|---|---|
| 7% | 13% | 39% | 47% | 49% | 62% |

Metric: **AUROC** for "is this answer hallucinated?", reported per task and as the **macro average over tasks**. The pooled AUROC is
misleading here: Data2txt has the most hallucinations (65% of answers) *and* the least overlap with its JSON context, so a detector
can score well pooled just by recognising the task.

## v0.1: two baselines

* **lexical**: share of the answer's content words and numbers that never appear in the context or question.
* **nli-whole**: one call to an NLI cross-encoder (`cross-encoder/nli-deberta-v3-small`), premise = context, hypothesis = whole answer;
  score = 1 − P(entailment).

| detector | QA | Summary | Data2txt | **macro** | pooled |
|---|---|---|---|---|---|
| lexical | 0.691 | 0.717 | 0.632 | **0.680** | 0.771 |
| nli-whole | 0.608 | 0.613 | **0.424** | 0.548 | 0.584 |

* **Word overlap beats a neural NLI model.** Counting unsupported words is free and gets 0.68 macro AUROC; whole-answer NLI gets 0.55.
* **NLI below chance on Data2txt (0.42) comes from truncation, not the model.** A 512-token cross-encoder has to fit context *and*
  answer. Data2txt contexts (business JSON plus reviews) are always truncated, and the model sees **44%** of them on average (Summary
  72%, QA 95%). Answers that correctly describe the unseen part look "not entailed", and longer, more thorough answers lose more
  context, so the score ends up anti-correlated with the truth.
* **Pooled numbers flatter both detectors** (0.771 vs 0.680 macro for lexical), for the base-rate reason above.

```bash
pip install -e ".[dev]"
python -m halucheck.evaluate lexical nli-whole    # nli-whole: ~15 min on 2 CPU threads
python -m halucheck.viz lexical nli-whole
```

## v0.2: check every sentence against every chunk

The standard fix for truncation: split the answer into sentences and the context into overlapping 320-token chunks, score every
(chunk, sentence) pair with the NLI model, call a sentence supported if *any* chunk entails it, and score the answer by its
least-supported sentence. This also localises the hallucination, and RAGTruth's span labels let us grade that per sentence. It costs
~25× the NLI calls of v0.1, so it runs on a 360-answer stratified subset (20 per task × generator, nested inside v0.1's 900); all
rows below are on those same 360 answers.

| detector | QA | Summary | Data2txt | **macro** | **sentence-level AUROC** (2,576 sentences) |
|---|---|---|---|---|---|
| lexical | 0.690 | 0.748 | 0.679 | **0.706** | **0.693** |
| nli-whole | 0.590 | 0.559 | 0.428 | 0.526 | — |
| nli-sentence | 0.635 | 0.571 | 0.463 | 0.556 | **0.499** |

![sentences](docs/sentences.png)

* **Sentence-level NLI is at chance for finding the hallucinated sentence (AUROC 0.499).** The NLI model calls **79% of supported
  sentences** "not entailed by any chunk", the same rate as for hallucinated ones.
* **Why: most answer sentences aren't claims an NLI model can check.** A sample of supported QA sentences scored 1 − P(entail) > 0.95:
  `3.` · `5.` · `Preheat your oven to 400°F (205° C).` · `* Increases levels of vitamin D`. List numbers split off by the sentence
  splitter, instructions, bullet fragments: MNLI-style models were trained on declarative sentence pairs and answer "neutral" to
  everything else. Summaries also merge facts from several chunks into one sentence, which no single chunk entails.
* **Chunking fixed the truncation but not the score.** Data2txt rises from 0.428 to 0.463, still below chance.
* **Counting words still wins, at the sentence level too (0.693).** It's crude, but it degrades gracefully on fragments and
  instructions, where NLI falls apart.

```bash
python -m halucheck.evaluate nli-sentence --per-cell 20     # ~40 min on 2 CPU threads
python -m halucheck.viz lexical nli-whole nli-sentence
```
