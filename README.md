# rag-knowledge-assistant

![CI](https://github.com/usmanali-hub/rag-knowledge-assistant/actions/workflows/ci.yml/badge.svg)

A small, fully tested retrieval-augmented generation (RAG) toolkit in Python: chunking, BM25 keyword
search, vector search, hybrid fusion, grounded prompts with citations, and an evaluation harness that
measures retrieval quality. It runs offline with only NumPy, and each piece sits behind a small
interface so a real embedding model or LLM can be plugged in.

## Quick start

```bash
pip install -e ".[dev]"
python -m rag_assistant ask "Why normalise vectors to unit length?"
python -m rag_assistant eval                      # LSA embeddings (default)
python -m rag_assistant --embedder hashing eval   # compare
pytest
```

```
$ python -m rag_assistant ask "Why normalise vectors?"
Normalising vectors to unit length turns cosine similarity into a plain dot product, which is fast
to compute for thousands of chunks. [embeddings.md#0]
```

## See it work (one command)

```bash
make install   # once
make demo      # one cited answer, the retrieval evaluation, and a latency benchmark: a few seconds, no network, no API keys
```

### Data flow

```mermaid
flowchart LR
    docs[(data/corpus: 20 documents)] --> chunk[chunk_words: overlapping word windows]
    chunk --> bm25[BM25 index]
    chunk --> emb[embedder: LSA / hashing / pluggable]
    emb --> vec[vector index]
    q([question]) --> bm25
    q --> vec
    bm25 --> rrf[reciprocal rank fusion]
    vec --> rrf
    rrf --> prompt[grounded prompt with citations]
    prompt --> llm[Answerer: extractive or any complete function]
    llm --> ans([answer + chunk ids])
    cases[(evals/questions.json: 50 labelled questions)] --> ev[evaluate: recall at k, MRR]
    rrf --> ev
```

### Retrieval latency (measured, not claimed)

`python scripts/latency_benchmark.py` times every one of the 50 labelled questions through each mode (in-process, LSA embedder,
2-core cloud container). To see how cost grows, it also repeats the corpus 10 and 100 times (40, 400 and 4,000 chunks; the content
repeats, so this measures speed, not retrieval quality):

| chunks | index build (ms, once) | mode | p50 (ms) | p95 (ms) |
|---|---|---|---|---|
| 40 | 11 | bm25 | 0.10 | 0.13 |
| 40 | 11 | dense | 0.10 | 0.14 |
| 40 | 11 | hybrid | 0.14 | 0.19 |
| 400 | 134 | bm25 | 0.49 | 0.70 |
| 400 | 134 | dense | 0.49 | 0.69 |
| 400 | 134 | hybrid | 0.87 | 1.07 |
| 4,000 | 1,017 | bm25 | 3.00 | 4.11 |
| 4,000 | 1,017 | dense | 3.33 | 5.87 |
| 4,000 | 1,017 | hybrid | 5.44 | 7.31 |

* Search time grows roughly in proportion to the number of chunks (both retrievers score every chunk), and hybrid costs about the sum of
  the two. That is fine up to thousands of chunks and would need an approximate index beyond that.
* This times retrieval only. It includes no language model and no network, so it says nothing about the latency of a full answer
  from a hosted model.
* The numbers move with the machine and its load; re-run the script before quoting them.

## Corpus, use case and questions

The use case this toolkit targets is a small internal knowledge base: a team's own engineering
notes, answered with citations instead of a web search. `data/corpus/` is 20 short markdown
documents written for that purpose - one topic per file (BM25, chunking, Kubernetes, rate limits,
and so on), long enough to need retrieval but small enough to read end to end while checking an
answer by hand.

`evals/questions.json` is 50 hand-written questions against that corpus, deliberately split into
two kinds (see Evaluation below): questions that reuse the answer passage's own words, and
questions phrased to avoid them. A retrieval evaluation that only ever asks lexical questions
can't tell a keyword matcher from a system that understands the text, so both kinds exist from
the start rather than being added later to patch a blind spot.

## How it works

| Stage | Module | Notes |
|---|---|---|
| Load & clean | `loaders.iter_documents` | `.md`/`.txt`/`.html` readers; strips front matter, HTML (incl. script/style bodies), control chars, normalises whitespace |
| Vector store | `vector_store.NumpyVectorStore`, `FaissVectorStore` (optional), `ChromaVectorStore` (optional) | One small interface behind brute-force NumPy, FAISS IndexFlatIP, and ChromaDB ephemeral collections |
| Chunk | `text.chunk_words`, `chunk_characters`, `chunk_paragraphs`, `chunk_markdown_sections` | Word sliding windows, character windows, paragraph-aware blocks, and header-preserving markdown chunking |
| Keyword search | `bm25.BM25` | Written from the formula: IDF, saturating term frequency, length normalisation |
| Vector search | `embeddings.LSAEmbedder`, `HashingEmbedder` | Offline LSA (TF-IDF + SVD) and signed feature hashing; `Embedder` protocol for real models |
| Hybrid | `retriever.reciprocal_rank_fusion` | Merges ranks, so BM25 and cosine scores need no calibration |
| Generate | `generate.LLMAnswerer`, `ExtractiveAnswerer` | Grounded prompt with `[source#chunk]` citations; wraps any `complete(prompt) -> str` |
| Evaluate | `evaluate.evaluate` | recall@k and MRR over labelled questions |
| Metadata | `categories.category_for`, `Chunk.metadata` | Every chunk is tagged `category`/`source_type`; `Retriever.search(..., metadata_filter=...)` narrows results to matching chunks |

## Evaluation

`python -m rag_assistant eval` compares retrieval modes on 50 labelled questions over 20 short
documents (40 chunks) in `data/corpus/`. Questions come in two kinds:

- **lexical** (18): they reuse words from the answer passage
- **paraphrase** (32): written to avoid the passage's key terms, e.g. "How do I stop an autonomous
  assistant from running forever?" for a passage about a *maximum number of steps*

Results at k=3 (recall@3 / MRR):

| questions | embedder | BM25 | dense | hybrid (RRF) |
|---|---|---|---|---|
| lexical | LSA | 1.000 / 0.972 | 1.000 / 0.944 | 1.000 / 0.972 |
| paraphrase | LSA | 0.875 / 0.740 | 0.875 / 0.688 | 0.875 / 0.708 |
| paraphrase | hashing | 0.875 / 0.740 | 0.344 / 0.328 | 0.688 / 0.516 |
| paraphrase | pretrained word vectors | 0.875 / 0.740 | 0.812 / 0.714 | 0.812 / 0.740 |

What this shows:

- **Paraphrased questions are much harder** than lexical ones: top-1 accuracy on them is about 0.6 for the best mode, against 0.94 for lexical.
- **The hashing embedder is nearly useless on paraphrases** (recall@3 0.344), because it only sees shared words. Fusing it with BM25 makes results *worse* than BM25 alone (0.688 vs 0.875), so a weak ranker can hurt a hybrid.
- **LSA** (TF-IDF plus SVD fitted on the corpus, so it learns which words co-occur) lifts dense search to BM25's level on paraphrases, but hybrid does not beat BM25 here. I did not tune fusion weights to the eval set, because that would overfit 50 questions.
- **Limits:** the corpus is small and I wrote both documents and questions, so treat these numbers as a comparison between methods on one dataset. The standard-library benchmark below reduces that bias. A trained embedding model and a cross-encoder reranker are the next step; the model weights could not be downloaded in my build environment, so that comparison is still open.

CI runs `test_retrieval_regression_guards` and a check that LSA clearly beats hashing on paraphrases,
so a change to chunking, embeddings or fusion cannot quietly make retrieval worse.

### Chunk size vs. answer quality

`python scripts/chunk_size_experiment.py` holds the retrieval mode fixed (hybrid) and instead sweeps the
chunk window itself, to separate "which retrieval mode is best" from "how should the corpus be cut up"
- two different questions this project had been answering only the first of:

| size | overlap | chunks | recall@3 | mrr |
|---|---|---|---|---|
| 20 | 5 | 133 | 0.840 | 0.733 |
| 40 | 10 | 66 | 0.820 | 0.780 |
| 80 | 20 | 40 | 0.920 | 0.803 |
| 160 | 40 | 20 | 0.900 | 0.813 |
| 320 | 80 | 20 | 0.900 | 0.813 |

What this shows:

- **Too small is worse than the default.** 20-word chunks score lowest on both metrics: a window that
  small often splits a question's answer across two chunks, so neither one scores as clearly relevant.
- **Quality plateaus, it does not keep improving, once chunks are large enough to hold a whole
  passage.** 80 words (this repo's default) is close to the best recall@3 in this sweep; doubling and
  quadrupling it past that buys no further recall and a slightly higher MRR, while quietly throwing away
  what chunk-level citations are for - a 320-word "chunk" citing one source number is a much vaguer
  pointer back to the source than an 80-word one.
- **More chunks is not automatically better.** The smallest setting has over 6x the chunks of the
  largest, yet scores lowest - chunk count alone says nothing about retrieval quality; what a chunk
  actually contains does.
- **Limits:** swept on this project's own small, self-written corpus and questions, same caveat as the
  mode comparison above - treat the shape of the curve (worse at the extremes, flat once chunks are
  passage-sized) as the finding, not the exact numbers.

### Chunking strategies compared

`python scripts/chunking_strategy_comparison.py` compares distinct segmentation strategies on the corpus:

| strategy | chunks | avg words | recall@3 | mrr | build (ms) |
|---|---|---|---|---|---|
| Word window (80w, 20o) | 40 | 59.1 | 0.920 | 0.803 | 40.5 |
| Word window (40w, 10o) | 66 | 36.7 | 0.820 | 0.780 | 28.5 |
| Character window (400c, 80o) | 40 | 56.1 | 0.880 | 0.773 | 21.7 |
| Paragraph-aware (120w max) | 20 | 98.2 | 0.900 | 0.813 | 15.3 |
| Markdown header-aware (150w max) | 20 | 98.2 | 0.900 | 0.813 | 17.7 |

- **Paragraph and Header Chunking Preserve Coherence**: Splitting along natural document boundaries (paragraphs and markdown headers) avoids chopping phrases mid-sentence and achieves the highest MRR (0.813).
- **Word vs Character Windows**: Sliding word windows yield higher recall than fixed character windows because character boundaries can cut tokens unevenly.

### Held-out check on text I did not write

The 50 questions above were written by me, which is a weakness. `python -m rag_assistant eval-stdlib`
builds a second benchmark from the Python standard library docs: for each documented function, the
first sentence of its docstring (with the function's name removed) is the query and the rest of the
docstring is the passage to find. It is synthetic, but the text comes from the library authors.
85 passages from Python 3.13, recall@3 / MRR:

| embedder | BM25 | dense | hybrid |
|---|---|---|---|
| hashing | 0.682 / 0.573 | 0.400 / 0.333 | 0.576 / 0.443 |
| LSA | 0.682 / 0.573 | 0.694 / 0.567 | 0.694 / 0.565 |
| pretrained word vectors | 0.682 / 0.573 | 0.471 / 0.376 | 0.588 / 0.459 |

The ordering matches my own questions: BM25 is a strong baseline, hashing vectors are weak, LSA
matches BM25, and hybrid does not clearly win. Passages differ between Python versions, so numbers
will vary slightly with the interpreter.

### Pretrained vectors (and why they did not win)

`--embedder wordvec` averages real pretrained GloVe word vectors (300-d, the vectors shipped in
spaCy's `en_core_web_lg` package, read straight from the package files), weighted by IDF. These are
trained on a huge external corpus, so "car" and "automobile" are close (cosine 0.75) even though
they never co-occur in my documents. I expected them to beat LSA. They did not: averaging word vectors
blurs short technical passages, so on the paraphrase questions they reach 0.812 recall@3 against 0.875
for LSA and BM25, and on the standard-library benchmark 0.471 against 0.694 for LSA. (The smaller
`en_core_web_md` package keeps only 20,000 vectors, which made things worse, so I use `lg`.) A
sentence-transformer model would likely do better; its weights are not reachable from my build
environment, so that comparison is still open. This mode is not run in CI because the model is
~400 MB.

```bash
pip install spacy
pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_lg-3.8.0/en_core_web_lg-3.8.0-py3-none-any.whl
python -m rag_assistant --embedder wordvec eval
```

### Tuning the fusion weight without fooling myself

`python -m rag_assistant eval-tuned` picks the BM25 weight in rank fusion on half of the 50 questions
(dev) and reports on the other half (held-out). It also gives a paired bootstrap 95% interval for the
change in MRR, so a gain that is inside the noise is labelled as such:

| embedder | tuned weight | MRR change on held-out questions | 95% interval | verdict |
|---|---|---|---|---|
| hashing | 3.0 | +0.127 | [+0.013, +0.260] | unlikely to be chance |
| LSA | 0.5 | -0.047 | [-0.107, +0.000] | could be chance |
| pretrained vectors | 0.5 | -0.080 | [-0.160, -0.013] | tuning made it worse |

Tuning helps when one ranker is much weaker (hashing: trust BM25 more). For the stronger embedders the
weight picked on 25 dev questions did not transfer, and for pretrained vectors it overfit and hurt the
held-out half. The default weight of 1.0 is the safer choice at this sample size.

## Vector store: brute force vs. FAISS

Dense search has always been one in-memory matrix multiply against every chunk vector. That is
named here as `NumpyVectorStore`, one implementation of a small `VectorStore` interface, alongside
an optional `FaissVectorStore` (`pip install rag-knowledge-assistant[vectorstores]`) backed by
FAISS's `IndexFlatIP`. Both do *exact* search today - FAISS's real advantage, an approximate index
(IVF/HNSW), only pays off past a scale this project's corpus does not reach - but this is the
groundwork a growing corpus would actually need, with a real vector library's API already in place
behind an interface the retriever does not have to know about.

`python scripts/vector_store_benchmark.py` scales this project's own 40-chunk corpus up by
repeating it, same as `latency_benchmark.py`, and checks that both stores' top-5 results agree:

| chunks | numpy (ms) | faiss (ms) | top-5 agree |
|---|---|---|---|
| 40 | 0.009 | 0.011 | True |
| 400 | 0.019 | 0.020 | False |
| 4000 | 0.075 | 0.035 | False |

What this shows:

- **At the corpus's real size (40 chunks, no repetition) the two stores agree exactly** and run at
  effectively the same speed - there is no benefit yet to the extra dependency.
- **"top-5 agree" turns `False` once the corpus is a repeated copy of itself**, and the cause is
  not a bug in either store: the repeated texts produce many chunks with *identical* vectors, so
  several chunks are genuinely tied for 5th place by score. The two stores pick different (equally
  correct) chunks among that tie, because FAISS's internal tie-breaking order has nothing to do
  with NumPy's index order. Printing the actual scores alongside the ids confirms this - every
  score the two stores return agrees to float32 precision; only *which* tied id comes back differs.
  This is why `latency_benchmark.py`'s scaling trick (repeat the corpus to test speed at scale) is
  a bad fit for testing agreement between two rankers: real growth adds new, distinct chunks,
  duplicating the existing ones instead manufactures ties that would not occur in a real larger
  corpus.
- **FAISS does not win on speed until 4,000 chunks** here (0.035ms vs 0.075ms), and loses slightly
  at smaller sizes - call overhead into a C++ library costs more than Python finishing a tiny
  matrix multiply does, until there is enough work to amortise it. Re-run the script before
  quoting these numbers; like the retrieval latency benchmark, they move with the machine.

## Metadata filtering

`load_corpus` tags every chunk with `category` (`retrieval`/`llm`/`infra`, from `categories.py`'s
explicit, hand-written mapping of this corpus's 20 documents) and `source_type` (the file
extension). `Retriever.search` takes an optional `metadata_filter` dict and narrows its ranked
results to chunks matching every key/value pair given - filtering happens after scoring, against
the one index built over the whole corpus, so a filtered search costs the same as an unfiltered
one; see the docstring on `search` for why that tradeoff was chosen over indexing per metadata
value.

`python scripts/metadata_filter_demo.py` picks a query that genuinely has relevant passages in two
different categories ("how does caching reduce cost" matches both an HTTP/application cache
article tagged `infra` and a prompt-caching article tagged `llm`) to show filtering actually change
which chunks come back, not just restrict an already-narrow result set to itself:

```
Query: "how does caching reduce cost"

Unfiltered (top 5):
  caching.md#1                   category=infra
  fine-tuning.md#1               category=llm
  caching.md#0                   category=infra
  sql-indexes.md#0               category=infra
  ci-cd.md#0                     category=infra

Filtered to category=infra:
  caching.md#1                   category=infra
  caching.md#0                   category=infra
  sql-indexes.md#0               category=infra
  ci-cd.md#0                     category=infra
  monitoring.md#0                category=infra

Filtered to category=llm:
  fine-tuning.md#1               category=llm
  agents.md#0                    category=llm
  agents.md#1                    category=llm
  evaluation.md#0                category=llm
  evaluation.md#1                category=llm
```

## RAG eval: retrieval hit rate and faithfulness

Two additions tying retrieval and generation metrics together, run as one combined report:

**Retrieval hit rate at several k.** `evaluate.hit_rate_sweep(search, cases, ks)` is the same
"relevant source somewhere in the top k" definition `evaluate.evaluate`'s `recall@k` already uses,
swept across several k values (1/3/5/10 by default) in one pass instead of one fixed k, so a report
shows how coverage improves (or plateaus) as k grows, per mode.

**Faithfulness.** Day 44's citation checking only confirms a `[source#index]` marker resolves to a
chunk that was genuinely retrieved - it can't catch a citation that points at a real chunk while
misrepresenting what that chunk says. `faithfulness.answer_faithfulness(answer_text, hits)` checks
the content: it splits the answer into cited sentences and scores how much of each sentence's own
vocabulary actually appears in the chunk it cites (a lexical stand-in for a trained NLI/entailment
model, the same "name and document the substitute" approach as `rerank.OverlapReranker`, since this
sandbox has no model access for a real entailment classifier either).

`python scripts/rag_eval_report.py` runs both over the real eval set, plus a scripted
hallucinating answer shown for contrast:

```
Retrieval hit rate (n=50 questions):
  mode     hit@1   hit@3   hit@5   hit@10
  bm25     0.740   0.920   0.920   0.920
  dense    0.660   0.920   0.920   0.940
  hybrid   0.700   0.920   0.920   0.940

ExtractiveAnswerer faithfulness over 50 eval questions: 1.000
(for contrast) a scripted hallucinating answer against a real chunk scores: 0.000
```

`ExtractiveAnswerer` scoring a perfect 1.000 is a sanity check, not a surprising result: it
literally copies a retrieved sentence verbatim, so it can only ever cite text that supports
itself. The real value of the metric shows up for anything that *isn't* pure extraction - an
`LLMAnswerer`'s paraphrased or synthesized text, where "cited the right chunk" and "faithfully
represented what it says" can genuinely come apart, as the scripted example demonstrates.

## Query rewriting

`query_rewrite.py` turns one query into several, deterministically and offline (no LLM call - a
real rewriter would normally ask a model to paraphrase, but this sandbox has no provider API key,
and this corpus's gap is specific enough that explicit rules cover it): **abbreviation expansion**
(`ABBREVIATIONS`, a small hand-written dictionary specific to this corpus's own vocabulary - "RAG"
vs. "retrieval augmented generation", "LLM" vs. "large language model", and similarly for CI/CD,
k8s, API - since BM25 and the hashing embedder both match on exact tokens and a query using one
form can miss a passage using the other) and **decomposition** (splitting a query joining two
questions with "and"/"vs"/"versus" into separate sub-questions, each searched on its own).
`Retriever.search_rewritten(query, k, mode)` runs every variant and fuses the rankings with the
same `reciprocal_rank_fusion` hybrid search already uses for BM25/dense - multiple query rewrites
merged the same way multiple retrieval modes already are. `python -m rag_assistant ask "..."
--rewrite` exposes it from the CLI.

`evals/golden_questions.json` is a 30-question set built specifically to measure this: 10
abbreviation-style questions, 10 decomposed ("X and Y") questions, and 10 plain questions as a
control. `python scripts/query_rewrite_experiment.py` runs plain `search` against
`search_rewritten` on each group:

```
abbreviation (10 questions):
  plain      recall@3=0.900  mrr=0.850
  rewritten  recall@3=0.900  mrr=0.850
decomposition (10 questions):
  plain      recall@3=1.000  mrr=0.950
  rewritten  recall@3=0.800  mrr=0.750
plain (10 questions):
  plain      recall@3=1.000  mrr=1.000
  rewritten  recall@3=1.000  mrr=1.000
```

Measured, not assumed - and the honest result is mixed, not a clean win. Abbreviation expansion
makes no difference here: this corpus's own documents spell out both forms close together (e.g.
rag-basics.md's first sentence contains both "RAG" and "retrieval-augmented generation"), so plain
hybrid search already has direct term overlap with either phrasing. Decomposition is actively
worse on this eval set: plain hybrid search already finds both halves of a two-part question
within the top 3 on this small, low-ambiguity 20-document corpus, and splitting the query into two
separately-scored searches then fusing dilutes rank compared to one search that naturally surfaces
both topics together. Rewriting would likely help more on a larger or more ambiguous corpus where a
single query's term overlap is weaker to begin with; on this one, it's a feature worth having for
corpora where its premise holds, not a universal improvement, and `--rewrite` isn't the default.

## Reranking

`rerank.py`'s `OverlapReranker` is a second, more careful pass over a first-stage retriever's
candidates - the usual retrieve-then-rerank split, except standing in for a trained cross-encoder
with an offline lexical scorer (this sandbox's network proxy blocks huggingface.co, confirmed
repeatedly across earlier days of this project, so a real cross-encoder model isn't reachable
here). It scores a query/chunk pair jointly - rewarding an exact bigram phrase match much more than
scattered individual words, and a coverage bonus for touching more of the question's distinct
terms - which a first-stage bag-of-words score like BM25 can't see, since BM25 scores each term
independently. `rerank(query, hits, OverlapReranker())` rescores and reorders an already-retrieved
candidate list; `python -m rag_assistant ask "..." --rerank` fetches a wider candidate pool first
and reranks it down to `-k`. `python scripts/reranking_demo.py` shows a real corpus query whose
first-stage BM25 order and reranked order genuinely differ:

```
First-stage (BM25) order:
   10.306  embeddings.md#0
    8.008  vector-databases.md#0
    7.918  vector-databases.md#1
    4.233  hybrid-search.md#0
    2.414  docker-basics.md#1

After reranking (OverlapReranker, rewards exact phrase matches):
    6.750  vector-databases.md#0
    3.750  embeddings.md#0
    3.750  vector-databases.md#1
    2.500  hybrid-search.md#0
    1.250  docker-basics.md#1

order changed: True
```

## MMR / diversity retrieval

Plain top-k retrieval can return several near-duplicate chunks - different windows of the same
document, all scoring well because they all genuinely match - which spends an answer's limited
context budget on redundant text. `mmr.py`'s `maximal_marginal_relevance` greedily builds a result
set that trades off relevance against similarity to picks already made, so a near-duplicate of an
already-selected chunk is penalised even when its own relevance score is high.
`Retriever.search_diverse(query, k, candidate_k, lambda_param)` wraps a normal search with it:
fetch a wider candidate pool, then select the final `k` by MMR instead of by score alone.
`lambda_param=1.0` reduces to plain top-k (no diversity pressure); lower values favor spreading
results across more distinct source documents. `python -m rag_assistant ask "..." --diverse`
exposes it from the CLI. `python scripts/mmr_diversity_demo.py` shows a query whose plain top-4
includes two chunks of the same document, and how MMR trades a little relevance for full source
coverage:

```
Plain top-4 (by relevance alone):
  0.0325  embeddings.md#0           source=embeddings.md
  0.0325  vector-databases.md#0     source=vector-databases.md
  0.0317  vector-databases.md#1     source=vector-databases.md
  0.0312  hybrid-search.md#0        source=hybrid-search.md
  distinct source documents: 3/4

MMR-selected top-4 (lambda_param=0.3, favors diversity):
  0.0325  embeddings.md#0           source=embeddings.md
  0.0308  docker-basics.md#1        source=docker-basics.md
  0.0312  hybrid-search.md#0        source=hybrid-search.md
  0.0325  vector-databases.md#0     source=vector-databases.md
  distinct source documents: 4/4
```

## Hybrid search's vector store

The dense leg of search (and so hybrid's fusion input) now goes through a pluggable
`VectorStore` instead of an inline matrix multiply: `NumpyVectorStore` (the default, exact
brute-force search this project always did) or the optional `FaissVectorStore`/`ChromaVectorStore`
from the vector-store comparison above. `VectorStore` existed as a standalone interface before
this, but `Retriever` never actually used it for real search - only `scripts/vector_store_benchmark.py`
exercised it directly. `Retriever(chunks, embedder, vector_store=FaissVectorStore(dim))` now
changes what `search(mode="dense")` and `search(mode="hybrid")` actually do, not just how fast a
separate benchmark runs.

## Handling "I don't know" cases

A retriever always returns its k best-scoring chunks, even for a question the corpus has nothing
to do with - "best" is only relative to the rest of the corpus, so a weak match still looks like an
ordinary result. `rag_assistant.refusal.should_answer(hits)` checks the top hit's **dense**
(cosine) score against a measured threshold before answering at all; `guarded_answer` wraps an
`Answerer` call and returns a fixed "I don't know" response without calling the model when the
check fails - which also means an `LLMAnswerer` never spends an API call on a question the
retriever had nothing for. `python -m rag_assistant ask "..."` runs this automatically now.

Hybrid's own score isn't used for the gate: it comes from reciprocal rank fusion, which scores by
*rank position* (something is always rank 1), so it stayed almost identical between genuinely
answerable and completely unrelated questions in testing. Dense cosine similarity, bounded and
reflecting actual closeness of match, is what the threshold is measured against instead -
`python scripts/refusal_threshold_experiment.py` runs the real eval questions against ten
out-of-corpus questions and reports where each lands:

```
in-corpus top-1 dense scores:      min=0.4266 max=0.9628
out-of-corpus top-1 dense scores:  min=0.0000 max=0.9078
(for contrast) hybrid top-1 scores: in-corpus [0.0325, 0.0328] vs out-of-corpus [0.0325, 0.0328]
dense distributions separate cleanly: False
chosen threshold (favors recall): 0.3839
-> refuses 6/10 out-of-corpus questions, 0/50 genuine questions wrongly refused
```

The two distributions overlap (a handful of short, generic out-of-corpus questions score
unusually high against an LSA space fit on this corpus's ~20 small documents), so no threshold
separates them perfectly. The measured threshold favors recall: it sits below the weakest score
any genuine question got, so a real question is never wrongly refused, at the cost of still
answering some out-of-corpus questions that happen to score high. A larger or more topically
diverse corpus would widen that gap.

## Citations in answers

Both prompt templates ask the model to cite which chunk each claim came from, as `[source#index]`
markers. The citation syntax alone doesn't prove anything - a model can emit a perfectly formatted
citation for a chunk it was never actually given. `extract_citations(answer, hits)` closes that
gap: it pulls every marker out of the answer and checks it against the chunks that were actually
retrieved, marking any citation that doesn't resolve as hallucinated. `answer_with_citations`
wraps an `Answerer` call and returns a `CitedAnswer` with the text, the checked citations, and a
`fully_grounded` property (true only when there's at least one citation *and* every citation
resolves - an answer with no citations at all isn't vacuously grounded, it's unchecked). `python -m
rag_assistant ask "..."` prints a `grounded: True/False` line, or the offending ids if any citation
is unsupported.

`PROMPT` asks for *a* citation; `GROUNDED_PROMPT` (`build_grounded_prompt`) is a stricter template
for when every sentence needs to be individually checkable - it asks for a citation after every
factual sentence and says to drop a claim rather than state it uncited. Both share the same
`[source#index]` syntax and context block, so `extract_citations` works against either one
unchanged; only the completeness of what's asked for differs. `python
scripts/grounded_prompt_demo.py` runs a correctly-cited answer and a hallucinating one through the
same check, and prints the two prompts' instructions side by side:

```
1) Correctly cited answer:
   text: Cosine similarity needs unit vectors. [embeddings.md#0]
   fully_grounded: True

2) Answer that cites a chunk that was never retrieved:
   text: Cosine similarity needs unit vectors. [made-up-doc.md#99]
   fully_grounded: False
   hallucinated: ['made-up-doc.md#99']
```

## Using a real model

```python
from rag_assistant.generate import LLMAnswerer
from rag_assistant.retriever import Retriever, load_corpus

retriever = Retriever(load_corpus("data/corpus"))        # pass embedder=YourEmbedder() for real vectors
answerer = LLMAnswerer(lambda prompt: call_your_llm(prompt))

question = "What does a cross-encoder reranker do?"
print(answerer.answer(question, retriever.search(question, k=3)))
```

The prompt tells the model to answer only from the context, say when it doesn't know, and cite sources.
Retrieved text is treated as untrusted data (see `data/corpus/prompt-safety.md`).

## Streamlit UI

`streamlit run src/rag_assistant/app.py` (needs `pip install -e ".[ui]"`) gives a small browser UI over the
same pipeline the CLI drives: pick a search mode and an optional retrieval strategy (reranking, MMR
diversity, query rewriting), ask a question, and see the cited sources with their scores. It runs
`guarded_answer` the same way `cli.py ask` does, so an out-of-corpus question gets "I don't know" in the
UI too rather than a confident-looking wrong answer.

There's no way to click through a live browser from this environment, so the app is tested with
Streamlit's own `AppTest` harness (`tests/test_app.py`), which runs the script headlessly and inspects the
resulting widgets, plus direct tests of `run_pipeline()` - the function that actually does retrieval and
answering, independent of anything Streamlit-specific.

## Latency of the newer retrieval strategies

`scripts/latency_benchmark.py` times plain `Retriever.search` across bm25/dense/hybrid and corpus scale.
It says nothing about the retrieval strategies added since (reranking, MMR diversity, query rewriting),
each of which wraps or replaces that same `search()` call with extra work. `scripts/pipeline_latency_profile.py`
times each strategy end to end - retrieval plus the `guarded_answer` refusal check every one of them also
pays for - against plain hybrid search as a baseline, on this corpus (lsa embedder, k=3, candidate_k=10,
5 repeats of the 50 labelled questions, this machine):

| strategy | p50 (ms) | p95 (ms) | vs. plain hybrid (p50) |
|---|---|---|---|
| plain | 0.19 | 0.27 | baseline |
| rerank | 0.51 | 0.65 | 2.6x |
| diverse | 0.30 | 0.46 | 1.5x |
| rewrite | 0.35 | 0.59 | 1.8x |

Reranking costs the most relative to plain search (it fetches a wider candidate pool, then rescores every
candidate against the query) but all four are still sub-millisecond on a corpus this size - the fixed cost
of the refusal gate's dense search dominates more than any one strategy's own overhead here, so none of
these differences would be worth optimizing before growing the corpus.

## Caching and cost control

`cache.py`'s `CachedAnswerer` wraps any `Answerer` with an LRU cache keyed on `(question, retrieved
chunk ids)` - not the question alone, since the same question retrieving different chunks (a
different mode, strategy, or a corpus update) deserves a different cached answer. `ExtractiveAnswerer`
is free, so caching it saves nothing; the real target is `LLMAnswerer`, where a cache hit skips a
paid API call entirely. `scripts/cost_control_demo.py` runs a small batch of FAQ-style traffic (some
questions repeated, as real usage looks) through a cached, call-counting stand-in for a paid LLM:

```
questions asked: 7
actual LLM calls made: 3
cache hits: 4, misses: 3, hit rate: 57%
estimated cost avoided at $0.002/call: $0.0080
```

The Streamlit UI (below) wraps its answerer in the same cache per browser session and shows the
live hit rate and an estimated dollar savings in the sidebar - session-scoped, not shared across
everyone using the app, since a cache shared between people would answer one person's question from
another person's cached entry.

## History-aware retrieval

A follow-up question in conversation ("What about that?", "How does it handle that?") often carries
almost no retrievable vocabulary of its own - a person following the conversation knows what "that"
refers to, but the retriever only ever sees individual words against the corpus. `history.py`'s
`contextualize_query` is a lexical stand-in for what a real multi-turn system does with an LLM call
(rewrite the follow-up as a standalone question): when a question opens with a pronoun/demonstrative/
connective ("it", "that", "and", ...) or is short, it splices in the previous question's words before
retrieval. Named plainly as an approximation (same category as `OverlapReranker` for a cross-encoder
and `sentence_faithfulness` for an entailment model) - it will miss a follow-up referencing something
several turns back or phrased as a rephrasing rather than a reference, which only a real model would
catch.

Question words ("what", "how", "why", ...) are deliberately *not* treated as a follow-up signal,
since they open plenty of genuinely standalone questions ("Why normalise vectors to unit length?")
and would misfire constantly if they were. `scripts/history_aware_demo.py` shows the effect on this
corpus: the literal follow-up "What about that?" after "What is BM25?" retrieves unrelated chunks on
its own, but once expanded with the prior question's words it retrieves the right ones:

```
Turn 2 (as typed): "What about that?"
Turn 2 (contextualized): "What about that? What is BM25?"

Retrieved from the literal follow-up:
    0.033  agents.md#0
    0.032  agents.md#1
    0.032  api-design.md#0

Retrieved from the contextualized follow-up:
    0.033  bm25.md#0
    0.032  bm25.md#1
    0.031  caching.md#0

retrieval changed: True
```

The Streamlit UI keeps a per-session conversation history and applies this automatically (toggle in
the sidebar), showing the expanded query it actually searched for when one is used.

## Design decisions

- **Retrieval is measured before generation is tuned.** If the right chunk never reaches the prompt, no prompt can fix it.
- **Offline by default.** Tests and CI are deterministic and need no API keys or model downloads.
- **Ranks, not scores, for fusion.** Reciprocal rank fusion avoids comparing unrelated score scales.
- **Strict typing.** `mypy --strict`, ruff and pytest all run in CI.

## Roadmap

- Trained sentence-transformer embedder behind the existing `Embedder` protocol, evaluated on the same questions
- Cross-encoder reranking of the top candidates
- Answer-level evaluation (faithfulness, citation accuracy)
- FastAPI service and Docker image
