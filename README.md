# RetrievalBench

RetrievalBench measures how often the retrieval step of a RAG system finds the right evidence in your own documents, so you can choose chunking, embedding model and retriever from data instead of guesses.

![The RetrievalBench app: results for 20 search setups, best first, with the share of questions answered and its range](docs/images/dashboard-run-light.png)

A 20-second tour of the app (results, a missed question with its correct passage, a comparison, the dataset): [docs/images/dashboard-demo.gif](docs/images/dashboard-demo.gif).

## Download the app

RetrievalBench is a desktop app for macOS and Windows. Download the zip for your computer from the [latest release](https://github.com/ianjacobo2009-hub/retrievalbench/releases/latest), unzip it and open RetrievalBench:

| Computer | File |
|---|---|
| Mac with Apple Silicon (M1 and later) | `RetrievalBench-macOS-AppleSilicon.zip` |
| Mac with an Intel processor | `RetrievalBench-macOS-Intel.zip` |
| Windows 10 or 11 | `RetrievalBench-Windows.zip` (open `RetrievalBench.exe` inside the folder) |

The app is not signed with a paid Apple or Microsoft certificate, so the first time you open it:

- **macOS:** right-click the app, choose **Open**, then **Open** again.
- **Windows:** if SmartScreen appears, choose **More info**, then **Run anyway**.

Open **the demo** on the Home screen to see results right away, or open a project folder of your own. **Run the benchmark** compares every setup; the AI models are downloaded once (about 0.7 GB) if you allow it.

## Command line

For scripting and CI, the same tool runs from a terminal. Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/):

```sh
git clone https://github.com/ianjacobo2009-hub/retrievalbench && cd retrievalbench
uv sync --all-extras                             # `local` (torch) is only needed for the AI models
uv run retrievalbench init                      # writes config.yaml; point `corpus` at your documents
uv run retrievalbench evalset import questions.csv --corpus docs/   # rows of question, doc, answer_quote
uv run retrievalbench run && uv run retrievalbench app            # opens the results in the app window
```

No questions yet? `retrievalbench evalset build --corpus docs/ --n 300 --budget-usd 5` writes them with Claude (`uv sync --extra llm`, `ANTHROPIC_API_KEY` set). It validates every question, filters out the weak ones and never spends past the budget. Add `--dry-run` to see the cost estimate first. `retrievalbench doctor` checks models, keys, disk and memory.

## Results on the demo corpus

The demo corpus is 16 Wikipedia articles with 2,428 human-written questions from SQuAD v1.1 (CC BY-SA 4.0, see [examples/DATA-ATTRIBUTION.md](examples/DATA-ATTRIBUTION.md)). The numbers below are on the test split: 1,062 questions from the 8 articles the seeded split assigns to test. Reproduce them with:

```sh
uv sync --extra local --extra dashboard
uv run retrievalbench doctor --download          # pinned model revisions, ~0.7 GB
uv run retrievalbench run --config examples/configs/demo.yaml     # seed 13, set in the config
uv run retrievalbench report latest --config examples/configs/demo.yaml --out report
```

**Hit@5**, the share of questions with a relevant chunk among the top 5. The 95% bootstrap intervals are 0.022 to 0.039 wide.

| Chunker | BM25 | MiniLM | BGE small | mE5 small | Hybrid (BM25 + BGE) |
|---|---:|---:|---:|---:|---:|
| fixed 128 tokens, overlap 16 | 0.938 | 0.893 | 0.895 | 0.935 | 0.957 |
| fixed 256 tokens, overlap 32 | 0.956 | 0.890 | 0.904 | 0.942 | 0.954 |
| sentences, up to 128 tokens | 0.937 | 0.888 | 0.900 | 0.947 | 0.951 |
| recursive, up to 256 tokens | 0.961 | 0.902 | 0.901 | 0.963 | **0.966** |

**MRR@5**, the reciprocal rank of the first relevant chunk:

| Chunker | BM25 | MiniLM | BGE small | mE5 small | Hybrid (BM25 + BGE) |
|---|---:|---:|---:|---:|---:|
| fixed 128 tokens, overlap 16 | 0.836 | 0.719 | 0.736 | 0.789 | 0.843 |
| fixed 256 tokens, overlap 32 | 0.874 | 0.723 | 0.737 | 0.822 | 0.853 |
| sentences, up to 128 tokens | 0.840 | 0.729 | 0.772 | 0.828 | 0.841 |
| recursive, up to 256 tokens | **0.888** | 0.762 | 0.789 | 0.860 | 0.868 |

Paired comparisons (`retrievalbench compare`) on the recursive chunker:

| Comparison | Difference | 95% interval |
|---|---:|---|
| Hybrid minus BM25, Hit@5 | +0.005 | [-0.007, +0.016]: cannot be told apart |
| Hybrid minus BM25, MRR@5 | -0.020 | [-0.034, -0.006]: BM25 ranks better |
| BM25 minus mE5, MRR@5 | +0.028 | [+0.009, +0.047]: BM25 ranks better |
| mE5 minus BGE small, Hit@5 | +0.062 | [+0.046, +0.078]: mE5 finds more |

Two runs with seed 13 give identical metrics for all 84,960 per-question rows. Embedding everything took about 20 minutes of CPU time on a 2017 13-inch MacBook Pro (Intel Core i5, 8 GB of RAM). Reruns reuse the cached vectors and finish in about 2 minutes.

### What surprised me

Plain BM25 ranks evidence better than every dense model and better than the hybrid, which I expected to win. I think the reason is the question set. SQuAD annotators wrote their questions while looking at the paragraph: on average 57% of a question's content words appear in its own paragraph, and 46% of questions reach the 0.6 overlap that `evalset build` rejects as too easy (failure mode E3). On questions like these, word matching is hard to beat. On real user questions it may be very different, which is exactly why you should run this on your own data.

The other surprise was the fixed 256-token chunker with MiniLM. RetrievalBench measures chunks in tiktoken tokens, but MiniLM's tokenizer splits the same text into more pieces, so 158 of the 344 chunks are longer than MiniLM's 254-token limit and their tails are cut off silently. The run report warns about this (C6); without that warning, the low score would look like a weakness of the model.

## How it works

```
documents ──► ingest ──► chunk ──► embed ──► index ──► retrieve ──► score ──► report
                │                                                     ▲
                └──► evaluation set (questions + gold spans) ─────────┘
```

- **Ingest:** reads txt, md, html and optionally pdf. Each file becomes one canonical text (UTF-8, NFC, LF line endings). Every offset refers to that text.
- **Chunk:** fixed tokens, sentences, recursive (paragraph, then sentence, then word) and Markdown-structure chunkers. Every chunk satisfies `text[start:end] == chunk.text`, and a property test checks that.
- **Embed:** pinned models with their query and passage prefixes, normalized vectors, and a SQLite cache keyed by model revision, prefix and text hash.
- **Retrieve:** exact cosine search with faiss, BM25 with per-language analyzers, and hybrid retrieval by Reciprocal Rank Fusion. Score ties are broken by chunk id, so runs repeat exactly.
- **Score:** a chunk is a hit when it covers at least half of a gold span or is at least half gold. Metrics are Hit, Recall, Precision, MRR and nDCG at each k, with bootstrap intervals and breakdowns by question type and document.
- **Report:** a self-contained HTML report, CSV and JSON exports, and a local dashboard that only listens on 127.0.0.1.

Each stage checkpoints to SQLite, so `run --resume` picks up after a crash. Each run also writes a manifest with the git commit, package versions, model revisions and dataset hashes.

## Limitations

- **Results are specific to your documents and questions.** The demo shows what one Wikipedia sample with SQuAD-style questions rewards. It is not a general ranking of embedding models.
- **The demo labels are incomplete.** SQuAD marks the answer only where the annotators found it. When the same fact appears in another paragraph, a chunk with that paragraph counts as a miss, so the demo scores are a lower bound.
- **Synthetic questions are not real users.** The filters in `evalset build` remove copied wording, unanswerable questions and duplicates. Questions written by an LLM still differ from what people actually ask, so review a sample (`evalset review`) and mix in real questions where you have them.
- **Language support is limited.** Language detection, stopwords and sentence splitting cover English and Spanish only. Other languages fall back to simpler rules.
- **The question types in the demo are approximate.** SQuAD has no types, so they were assigned by a keyword rule.

## Documentation

- [docs/methodology.md](docs/methodology.md) has every metric formula with worked examples, the hit rule and the statistics.
- [docs/failure-modes.md](docs/failure-modes.md) lists 51 ways a retrieval benchmark can mislead you, with the prevention and the named test for each.
- [CONTRIBUTING.md](CONTRIBUTING.md) covers setup, checks and the rules for changes.

MIT licensed. The demo data is CC BY-SA 4.0. IBM Plex fonts are under the SIL Open Font License.
