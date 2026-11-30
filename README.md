# 25 · hallucination-check

**Can you automatically tell when a RAG answer makes things up? Detectors from word overlap to sentence-level NLI, graded on
RAGTruth, where human annotators marked every hallucinated span in answers from GPT-4, GPT-3.5, Llama-2 and Mistral.**

![auroc](docs/auroc.png)

**Status: v0.1, baselines.**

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
