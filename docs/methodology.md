# Methodology

This page defines exactly what RetrievalBench measures, so any number in a report can be checked by hand.

## Canonical text and offsets

Every document is read once, decoded as UTF-8 (a leading BOM is dropped), converted to Unicode NFC, and has `\r\n` and lone `\r` replaced by `\n`. The result is the document's **canonical text**. All offsets in the system (chunks, gold spans, retrieved results) are Unicode code-point offsets into this text, and nothing downstream normalizes again.

The reason is that the same visible word can be stored in different ways. "Canción" can be seven code points (NFC) or eight (NFD, with a combining accent). If a question's quote and a document disagree, exact matching fails, and every offset after the accent shifts by one.

Every chunk satisfies `document.text[chunk.start:chunk.end] == chunk.text`. This is checked by property tests over generated text that includes emoji, combining accents and Spanish punctuation.

## Gold labels are spans, not chunk IDs

A gold label is `(doc_id, start, end)` in canonical text. Chunk IDs change every time the chunker changes, so labels written as chunk IDs cannot compare a 128-token chunker with a 512-token one. Span labels stay valid for every chunker.

### Evidence groups

A question has one or more gold spans. Each span carries an `evidence` id:

- **Spans with the same evidence id are copies of the same evidence.** The same paragraph can appear in two files, for example a policy template pasted into both. Retrieving either copy is enough.
- **Spans with different evidence ids are separate pieces of evidence.** A multi-sentence question can need a definition from one section and an exception from another. Full recall needs both.

All metrics below count **pieces of evidence**, not spans. By default every span has evidence id 0, so a question with several spans and no explicit ids is treated as one piece of evidence with several acceptable locations.

## When a retrieved chunk is a hit

A chunk matches a gold span when both are in the same document and their character overlap is large enough in at least one direction:

```
overlap = max(0, min(chunk.end, gold.end) - max(chunk.start, gold.start))

match if overlap > 0 and (
    overlap >= min_overlap * (gold.end - gold.start)     # chunk holds most of the answer
 or overlap >= min_overlap * (chunk.end - chunk.start)   # chunk is mostly answer
)
```

`min_overlap` defaults to 0.5. Each direction alone is biased toward one chunk size. If only "chunk holds most of the gold span" counted, a 40-token chunk cut from the middle of a 300-character answer would always miss. If only "chunk is mostly gold" counted, a 512-token chunk containing a one-sentence answer would always miss.

**Worked example.** The gold span is characters 20 to 60 (length 40). `min_overlap` is 0.5.

| Chunk | Overlap | Share of gold | Share of chunk | Match |
|---|---:|---:|---:|---|
| 0–100 | 40 | 1.000 | 0.400 | yes (holds the whole answer) |
| 30–60 | 30 | 0.750 | 1.000 | yes |
| 25–35 | 10 | 0.250 | 1.000 | yes (small chunk inside the answer) |
| 45–200 | 15 | 0.375 | 0.097 | no |
| 60–90 | 0 | 0.000 | 0.000 | no (touching is not overlapping) |

## Metrics

Notation for one question:

- `k` is the cutoff.
- `n` is the number of pieces of evidence.
- The retriever returns a ranked list, which can be shorter than `k`.
- `rank(e)` is the 1-based rank of the first chunk that matches evidence `e`.
- A position is **credited** if it matches at least one piece of evidence that no higher-ranked position matched.

| Metric | Definition |
|---|---|
| Hit@k | 1 if any position in the top k matches any evidence, else 0 |
| Recall@k | (pieces of evidence matched in the top k) / n |
| Precision@k | (credited positions in the top k) / k |
| MRR@k | 1 / (rank of the first matching position), or 0 if none |
| nDCG@k | DCG / IDCG, capped at 1, where DCG = Σ over matched evidence of 1 / log2(rank(e) + 1) and IDCG = Σ for i = 1 … min(n, k) of 1 / log2(i + 1). Defined as 0 when IDCG is 0. |

### Choices that are easy to get wrong

- **Short lists (E7).** If the retriever returns fewer than `k` results, the metrics use the list as it is. They never pad it or read past its end. Precision still divides by `k`, because the caller asked for `k` slots.
- **Overlapping chunks (E9).** With overlapping chunks, several of the top results can contain the same answer. Only the first one is credited for precision, so heavy overlap cannot make a configuration look more precise. MRR uses the first matching position.
- **nDCG relevance unit.** The relevant items are pieces of evidence, not chunks, because the set of chunks differs per chunker while the evidence does not. One chunk can contain two pieces of evidence at once. That beats the ideal ordering (one piece per rank), so the score is capped at 1.
- **Zero handling (E8).** A question with no evidence is rejected when it is created. nDCG still guards against an ideal DCG of 0 and returns 0 instead of dividing.

### Worked example

The question has one piece of evidence and `k = 5`. The first match is at rank 3.

- Hit@5 = 1
- Recall@5 = 1 / 1 = 1.000
- Precision@5 = 1 / 5 = 0.200
- MRR@5 = 1 / 3 = 0.333
- nDCG@5 = (1 / log2(4)) / (1 / log2(2)) = 0.5 / 1 = 0.500

Now a question with two pieces of evidence, `k = 3`. Evidence 1 is matched at rank 1 and evidence 0 is never matched.

- Recall@3 = 1 / 2 = 0.500
- DCG = 1 / log2(2) = 1
- IDCG = 1 + 1 / log2(3) = 1.631
- nDCG@3 = 0.613

### Other reported numbers

- **Median rank of the first hit**, over all questions, with a miss counted as worse than any rank. When at least half the questions miss, it is reported as "beyond k" rather than as a number.
- **Latency per query (p50 and p95), index build time, index size, chunks per document**, and the estimated cost of any paid API.

## Aggregation

Headline numbers are **macro-averages**: the metric is computed per question and then averaged, so every question counts the same.

With `--micro`, recall and precision are pooled instead:

- micro recall = Σ evidence matched / Σ evidence
- micro precision = Σ credited positions / Σ k

Questions with more evidence then weigh more. Hit, MRR and nDCG have no separate micro form, because each is one number per question.

Results are always broken down by question type and by document (E11). An overall Hit@5 of 0.85 can hide a question type that scores 0.30.

## Uncertainty

- **Confidence intervals** are 95% percentile bootstrap intervals: 10,000 resamples of questions with replacement and a fixed seed. Micro-averages bootstrap the pooled ratio, so the interval always belongs to the number shown.
- **Comparing two configurations** uses a paired bootstrap. Questions are resampled together, and the mean of the per-question differences (B minus A) is reported with its 95% interval. Pairing removes the variation that comes from some questions simply being harder than others. The share of resamples in which B was not better is shown next to the interval as a one-sided bootstrap p-value, never in place of it.
- **Small samples (E6).** With fewer than 200 test questions, a warning is shown. With 100 questions and a hit rate near 0.6, the 95% interval is about ±0.10 wide, so a difference of a few points between configurations is mostly noise.

## Evaluation sets

**Imported questions** (`evalset import`) are rows of question, document and answer quote. The quote is located in the document: exact match first, then a whitespace- and quote-insensitive match, then a fuzzy match at 0.9 similarity. Every exact copy of the quote becomes a gold span with the same evidence id. Rows that cannot be located are reported and skipped.

**Synthetic questions** (`evalset build`) are written by an LLM from sampled paragraphs. A candidate is kept only if all of these hold:

1. Its JSON matches the schema. Invalid replies are retried twice, each time with the validation error appended.
2. Its answer quote is found in the passage. The quote becomes the gold span.
3. At most 60% of the question's content words appear in the gold span. Questions that copy the passage would flatter BM25.
4. A second call, shown only the gold span, can answer it.
5. Its word set overlaps no kept question by 70% or more (Jaccard).

Every rejection is counted by reason. Passages are passed as delimited data with an instruction to ignore anything inside them, and replies are only ever parsed as JSON, never executed.

Each synthetic question stores its lexical overlap, and reports break Hit down by overlap bucket. A configuration that only wins on high-overlap questions is mostly matching words.

**Split.** Questions are split into dev and test by document, using a seeded hash of the document id. Questions about the same paragraph therefore never land on both sides. Headline numbers use test only.

## Reproducibility

- Every random choice takes the run's seed: passage sampling, the dev/test split and the bootstrap.
- Score ties are broken by chunk id.
- Search is exact.
- Embedding models are pinned to a commit.

The run manifest records:

- the git commit
- package versions
- model ids and revisions
- the config hash
- hashes of the corpus and the question set

Two runs of the same config on the same machine give identical metrics. The test suite checks this on every change.
