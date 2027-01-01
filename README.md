# docqa-rag

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Ask questions about a folder of PDFs, Word, Markdown and text files and get short answers
from Claude that cite the file and page they came from. If nothing in the documents
is close to the question, or the retrieved passages don't contain the answer, it says
so instead of guessing.

I built this to understand each piece of a retrieval-augmented generation pipeline
without hiding it behind a framework: chunking, local embeddings, a vector index
you can open in a text editor, keyword search, rank fusion, optional cross-encoder
reranking, a relevance threshold, structured output from the model, and a small
evaluation harness to check whether retrieval and the threshold are any good.

## How it works

```mermaid
flowchart LR
    subgraph ingest
        F[folder: .pdf .docx .md .txt] --> L[loaders<br/>file + page] --> C[chunker] --> E[fastembed<br/>bge-small-en-v1.5]
        E --> I[(.docqa_index<br/>vectors + chunks.json)]
    end
    subgraph ask
        Q[question] --> G{"best cosine<br/>>= 0.65?"}
        G -- no --> N[not in the documents]
        G -- yes --> D[dense: cosine top 50]
        G -- yes --> B[BM25 top 50]
        D --> R[reciprocal rank fusion]
        B --> R
        R --> P[top k passages] --> M[Claude<br/>structured JSON] --> A[answer + citations<br/>file, page]
        R -. rerank mode .-> X[cross-encoder<br/>rescores top 20] -.-> P
    end
    I -.-> G
    I -.-> D
    I -.-> B
```

| Module | Responsibility |
| --- | --- |
| `loaders.py` | Walk a folder; one `Page` per PDF page (1-based) or per other file |
| `word.py` | Paragraphs and tables of a `.docx` file, read with the standard library |
| `chunking.py` | Sentence-aware packing up to `chunk_size` chars with sentence overlap |
| `embeddings.py` | `Embedder` protocol and the fastembed implementation |
| `index.py` | Normalised numpy matrix + JSON metadata, BM25, reciprocal rank fusion, rerank mode |
| `rerank.py` | `Reranker` protocol and the fastembed cross-encoder implementation |
| `llm.py` | The only module that talks to the Anthropic API |
| `qa.py` | Similarity threshold, prompt construction, citation mapping, the "can't answer" path |
| `evaluate.py` | hit@1, hit@5 and MRR for a labelled question set; caught/refused counts for the threshold |
| `cli.py`, `api.py` | Typer CLI and FastAPI app on top of the above |

## Quickstart

Requires Python 3.12+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env               # then set ANTHROPIC_API_KEY
```

Index the sample handbook (seven short Markdown documents for a fictional company)
and try retrieval, which runs locally and needs no API key:

```bash
docqa ingest examples/docs
docqa search "how fast do I need to respond to a SEV1?" --k 3
```

```
Indexed 7 files as 29 chunks into .docqa_index
1. on-call.md  (score 0.0328)
   ## Severity levels - SEV1: the product is down or customer data is at risk. Acknowledge
   within 5 minutes, start an incident channel, and post a status page update within 15
   minutes. - SEV2: a major feature is broken or badly degraded ...
...
```

(Only the first result is shown. In hybrid mode the score is the fused RRF score,
not a similarity; `--mode dense` shows cosine similarities.)

The first run downloads the embedding model (about 67 MB) into fastembed's cache.
Set `FASTEMBED_CACHE_PATH` if you want it somewhere specific. `python -m docqa`
works the same as the `docqa` command.

Then ask a question (this calls the Anthropic API):

```bash
docqa ask "Can I expense a parking ticket from a client visit?"
```

## Usage

### CLI

```
docqa ingest FOLDER [--index-dir DIR] [--chunk-size 800] [--overlap 150] [--rebuild]
docqa search QUERY  [--k 5] [--mode dense|bm25|hybrid|rerank]
docqa ask QUESTION  [--k 5] [--mode dense|bm25|hybrid|rerank] [--json]
docqa eval          [--questions eval/questions.jsonl] [--show-misses] [--min-similarity 0.65]
docqa serve         [--host 127.0.0.1] [--port 8000]
```

Run `ingest` again after changing the documents. Chunks whose text is already in the
index keep their vectors, and only new text is embedded. Use `--rebuild` to embed
everything again, for example after upgrading fastembed: the index records the
embedding model's name but not the library's version.

Files and folders whose name starts with a dot, `node_modules` and Python virtual
environments inside `FOLDER` are left out, so `docqa ingest .` in a project reads its
documents and not the readmes of its packages.

`--mode rerank` takes the top 20 hybrid results and reorders them with a cross-encoder
(`Xenova/ms-marco-MiniLM-L-6-v2` via fastembed). The first use downloads the model,
about 90 MB. `search` shows passages regardless of the similarity threshold; `ask`
applies it.

When the folder holds copies of a document, a passage that is in several files takes one
place in the results, under the first file, and `search` lists the others. Only exact
copies count: two versions that differ by a word are two passages.

`docqa ask --json` prints the full answer object. This is the shape of the response,
not captured output:

```json
{
  "question": "Can I expense a parking ticket from a client visit?",
  "answer": "No. Fines such as parking or speeding tickets can't be claimed.",
  "supported": true,
  "citations": [
    {
      "passage": 1,
      "source": "expenses.md",
      "page": null,
      "chunk_id": "expenses.md#1",
      "snippet": "You cannot claim your normal commute, alcohol, fines such as ..."
    }
  ]
}
```

When the passages don't support an answer, `supported` is `false`, `citations` is
empty and `answer` is a fixed "I couldn't find an answer..." message. The same reply
comes back without a model call when no chunk reaches the similarity threshold.

### HTTP API

```bash
docqa serve            # or: uvicorn docqa.api:create_app --factory
```

| Method | Path | Body | Notes |
| --- | --- | --- | --- |
| GET | `/health` | | Index status; works without an API key |
| POST | `/ingest` | `{"path": "examples/docs"}` | Path is relative to `DOCQA_DOCS_ROOT`; replaces the index |
| POST | `/ask` | `{"question": "...", "k": 5, "mode": "hybrid"}` | Returns the answer object above; `mode` can also be `dense`, `bm25` or `rerank` |

```bash
curl -s localhost:8000/ingest -H 'content-type: application/json' -d '{"path": "examples/docs"}'
curl -s localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "How much is the home office allowance?"}'
```

### Docker

```bash
docker build -t docqa .
docker run -p 8000:8000 --env-file .env -v "$PWD/examples/docs:/data/docs/handbook:ro" docqa
curl -s localhost:8000/ingest -H 'content-type: application/json' -d '{"path": "handbook"}'
```

The image downloads the embedding model at build time so the container doesn't
need to reach Hugging Face when it starts. The reranker isn't baked in: the first
request with `"mode": "rerank"` downloads it.

### Configuration

| Variable | Default | |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | | Needed for `ask` and `/ask` |
| `LLM_MODEL` | `claude-opus-5-5` | Any Claude model that supports structured outputs |
| `DOCQA_INDEX_DIR` | `.docqa_index` | |
| `DOCQA_EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Any fastembed text model; re-ingest after changing |
| `DOCQA_MIN_SIMILARITY` | `0.65` | Refuse questions whose best chunk is less similar than this; `0` turns it off. Defaults to `0` for any other embedding model |
| `DOCQA_RERANK_MODEL` | `Xenova/ms-marco-MiniLM-L-6-v2` | Any fastembed cross-encoder; used by `--mode rerank` |
| `DOCQA_DOCS_ROOT` | `.` | The API refuses to ingest outside this folder |
| `FASTEMBED_CACHE_PATH` | fastembed default | Where model files are downloaded |

## Evaluation

`eval/questions.jsonl` has 40 questions about the sample handbook. 30 are answerable,
each labelled with the file that answers it. Several are deliberately phrased
without the document's wording ("Can I work from Portugal for a month?" vs. "working
from another country"). The other 10, at the end of the file and marked
`"answerable": false`, ask about things the handbook doesn't cover: a pension match,
a dress code, health insurance, stock options and so on. Most share words with the
documents ("office", "Leeds", "car", "does the company pay for"), so they are near
misses rather than easy rejections. I wrote them before looking at any scores.

`docqa eval` reports two things:

- Retrieval, on the 30 answerable questions, for each mode. hit@1 / hit@5 is the
  fraction of questions where the right file is in the top 1 / top 5 chunks; MRR@10
  is the mean of 1/rank of the first chunk from the right file (0 if not in the top
  10); ms/query is the mean search time, not counting model loading.
- The answerability gate, on all 40: how many unanswerable questions it refuses
  ("caught") and how many answerable ones it refuses by mistake. The gate looks at
  the best dense similarity, which is the same whatever the retrieval mode, so it
  has a single result.

To score your own documents, write a question file like this one and pass it with
`--questions`. A label that names a file the index doesn't have stops the run, because
counting it as a miss would blame retrieval for a typing mistake.

```bash
docqa ingest examples/docs
docqa eval --show-misses
```

Output from a run on my machine (Intel Core i5-4300M laptop, CPU only, with other
programs running; 7 Markdown files, 29 chunks at the default 800-character chunk
size and 150-character overlap, fastembed 0.10.0):

```
40 questions (30 answerable, 10 unanswerable) | 7 files, 29 chunks
embeddings: BAAI/bge-small-en-v1.5 | reranker: Xenova/ms-marco-MiniLM-L-6-v2 on the hybrid top 20

mode       hit@1   hit@5   MRR@10  ms/query
dense      0.900   1.000    0.936      20.3
bm25       0.933   0.967    0.954       0.3
hybrid     0.900   1.000    0.940      19.8
rerank     0.933   1.000    0.961    2233.7

answerability gate: refuse when the best chunk's cosine similarity is below 0.65
  unanswerable caught         8/10
  answerable wrongly refused  1/30
  best similarity, answerable    min 0.634  median 0.720  max 0.836
  best similarity, unanswerable  min 0.561  median 0.624  max 0.697
[bm25] missed: Do I get time off after being woken up by an alert in the middle of the night?
[gate] refused answerable (0.634): Do I get time off after being woken up by an alert in the middle of the night?
[gate] let through (0.660): Does the company match contributions to my pension?
[gate] let through (0.697): Does Larkspur offer private health insurance?
```

### Retrieval

Reranking has the best MRR, ties BM25 on hit@1 and keeps hit@5 at 1.000. Among the
three first-stage modes, hybrid is not the winner: BM25 has the better hit@1 and MRR,
and hybrid sits between dense and BM25 on MRR. What hybrid buys is the same hit@5 as
dense, which is what matters for answering, since the model sees all five passages.

The questions that trip things up are informative. Ranks of the right file, from a
separate run that printed them for each mode:

| Question | Answer in | dense | BM25 | hybrid | rerank |
| --- | --- | ---: | ---: | ---: | ---: |
| Do I get time off after being woken up by an alert in the middle of the night? | `on-call.md` | 4 | 8 | 5 | 3 |
| When do new engineers start taking on-call shifts? | `onboarding.md` | 2 | 1 | 1 | 2 |
| Do I need to file expenses for travel to the annual company offsite? | `remote-work.md` | 3 | 1 | 2 | 1 |
| How much extra pay do I get for a week as primary on call? | `on-call.md` | 1 | 2 | 2 | 1 |

The night-time alert question is the hardest. The answer is in `on-call.md` ("paged
between 22:00 and 07:00"), but "time off" pulls every method towards
`leave-policy.md`, and the cross-encoder still ranks a leave-policy chunk first.
Reranking fixes the offsite question and the on-call pay question, and gets the
on-call shifts question wrong in the same way dense does.

The cost is speed: about 2.2 s per query to score 20 passages on this laptop,
against roughly 20 ms for dense or hybrid. The timings were taken with other programs
using the CPU, so treat them as rough. Compared with hybrid, the gain is one more
question with the right file at rank 1. That's why hybrid stays the default and
reranking is an option.

With 30 questions, one question is 0.033, so every gap in the table is one or two
questions. The corpus is small and written with consistent vocabulary, which is
the easy case for BM25. I'd want a larger, messier document set before drawing
general conclusions about which mode to default to.

### Answerability gate

Without a threshold, every question gets k passages back, and the model is the only
thing standing between an unanswerable question and an answer built from loosely
related text. With it, a question whose best chunk has a cosine similarity below
0.65 gets the "couldn't find an answer" reply without a model call.

How 0.65 was chosen: I ran all 40 questions and looked at each one's best-chunk
similarity. The groups overlap (answerable 0.634 to 0.836, unanswerable 0.561 to
0.697), so no threshold separates them. I took the highest two-decimal value that
wrongly refuses at most one answerable question. Anything between 0.634 and 0.655
refuses only the night-time alert question, which is also the hardest retrieval
question. The margins are thin on both sides: the referral-bonus question (0.642) is
caught and "Can I carry unused holiday over into next year?" (0.655) is kept.

Because the threshold was picked on the same 40 questions it is scored on, 8/10
caught and 1/30 wrongly refused are optimistic. New questions or a different set of
documents need re-checking with `docqa eval --min-similarity`. The two unanswerable
questions that get through still go to the model, which is told to answer only from
the passages and to set `supported` to false otherwise; that second check needs an
API key and isn't measured here.

I also tried the cross-encoder's top score as the gate, in a one-off check outside
`docqa eval`. It separated the groups worse: "Who is the CEO of Larkspur Systems?"
scored -0.51, higher than five answerable questions, and at one wrong refusal the
best cut on that score caught 6 of 10, against 8 for dense similarity.

Neither part measures whether Claude's answers are correct; that would need either
labelled answers or a model-graded eval, and an API key.

## Design decisions

**A numpy matrix instead of a vector database.** Embeddings are L2-normalised at
write time, so cosine similarity is one matrix-vector product. The index is two
files: a `vectors-<id>.npy` and a `chunks.json` you can read. `chunks.json` names its
vectors file and is replaced last, in one step, so an interrupted ingest leaves the
previous index as it was. Two ingests into the same folder at once are safe too: the one
that finishes last wins, and a search running at the same time reads one index or the
other, never a mix. For a few thousand chunks this is fast enough and much
easier to debug than a FAISS index or a hosted database. The cost is that search is O(n) and the whole index lives in memory;
past a few hundred thousand chunks you'd want an approximate nearest-neighbour index.

**Hybrid retrieval with reciprocal rank fusion.** Dense embeddings handle
paraphrases; BM25 handles exact tokens like "SEV1", product names and numbers that
small embedding models blur together. Before words are compared, ligatures, separate
accents, full-width letters and optional Arabic vowel marks are evened out, so "office"
still matches when a PDF stores its "ffi" as one character. A word that a PDF cuts at the
end of a line ("reimburse-" and "ment") is indexed whole as well as in halves. RRF merges the two ranked lists using ranks
only (`1 / (60 + rank)`), so there's no need to calibrate cosine similarities against
BM25 scores. The trade-off is that it ignores how confident each retriever is. On
the sample handbook it doesn't beat BM25 alone (see the eval above). It's still the
default because, like dense, it got the right file into the top 5 for every
question, and it doesn't depend on the question using the document's exact words.

**A similarity threshold before the model call.** RRF and BM25 scores have no fixed
scale, so they can't say whether a question is covered at all. The best cosine
similarity between the question and any chunk can, for a given embedding model, so
that is what the gate checks, in every retrieval mode. The query embedding is
cached, so the search that follows doesn't embed the question a second time. The
two kinds of mistake don't cost the same: a wrongly refused question loses the user
an answer that was in the documents, while an unanswerable one that gets through
still has to pass the model's own `supported` check. That's why the threshold was
set to allow at most one wrong refusal rather than to catch as many unanswerable
questions as possible. Cosine scales differ between embedding models, so the gate
turns itself off when `DOCQA_EMBED_MODEL` is changed, unless `DOCQA_MIN_SIMILARITY`
is set explicitly.

**Reranking as an option, not the default.** A cross-encoder reads the question and
a passage together, which is usually more accurate than comparing two separately
computed vectors and much slower. `--mode rerank` runs fastembed's ONNX
`TextCrossEncoder` with `ms-marco-MiniLM-L-6-v2` over the top 20 hybrid results, so
it can only reorder what hybrid already found. On the handbook it gave the best MRR
but cost about 2.2 s per query on a laptop CPU, for one extra question at rank 1. The
model loads on first use, so nothing is downloaded unless rerank mode is used.

**Local embeddings via fastembed.** `bge-small-en-v1.5` runs on ONNX Runtime on a
CPU, with no PyTorch install and no per-query cost, and documents never leave the
machine during indexing. A bigger hosted embedding model would likely retrieve
better on hard queries. The `Embedder` protocol keeps that swap to one class. The
index stores the model name and refuses to load with a different one, because
mixing embedding spaces fails silently otherwise.

**Character-based, sentence-aware chunks.** Chunks are packed from whole sentences
up to 800 characters, with ~150 characters of trailing sentences repeated at the
start of the next chunk. The full stops and question marks of Urdu, Hindi, Chinese and
Japanese count as sentence ends too. Characters are a cheap, model-independent proxy for
tokens; the cost is that chunk sizes in tokens vary a bit with the text.

**Structured output instead of parsing prose.** Claude is asked for
`{supported, answer, citations: [passage numbers]}` using structured outputs, with
the JSON schema generated from a Pydantic model, and the reply is validated against
that same model. Citations are passage numbers rather than
file names, so the model can't invent a source; the code maps numbers back to
file, page and chunk, and drops any number that wasn't in the prompt.

**Fail closed on unsupported answers.** If the model says the passages don't
support an answer, or it gives no valid citation, the response is a fixed "I
couldn't find an answer" message with `supported: false`. If retrieval returns
nothing, or no chunk reaches the similarity threshold, the model isn't called at all. A less strict system could show partial
answers; I preferred never showing an answer the user can't trace to a source.

**One module owns the LLM call.** `llm.py` is the only place that imports the
Anthropic SDK's request API. It checks `stop_reason` before reading content (a
refusal or a `max_tokens` cut-off becomes a clear error), maps SDK exceptions to
one `LLMError` type, and opts into server-side refusal fallback. It calls
`beta.messages.create` with `output_config.format` rather than the SDK's `parse`
helper, because `parse` validates the JSON while building the response object, so
a refusal or truncated reply would surface as a validation error before
`stop_reason` can be checked. The SDK already retries rate limits and 5xx
responses, so there's no retry loop here. Tests inject a fake client and assert on
the exact request that would have been sent.

## Development

```bash
pytest                 # offline: hashing embedder + fake Anthropic client
ruff check . && ruff format --check .
```

Tests never download a model or call the API: they use a deterministic
bag-of-words `HashingEmbedder`, a term-overlap reranker and a fake client that
records request arguments.
CI runs the same on Python 3.12 and 3.13.

## Limitations and next steps

- Ingest reads and chunks every file each time; only the embedding of unchanged text
  is skipped. An edit near the top of a long file can shift the chunks after it, and
  those are embedded again.
- PDFs are read with `pypdf` text extraction only: no OCR for scanned pages, and
  tables come out as loose text. A PDF that `pypdf` can't read, or that has no text
  in it, is skipped with a warning. That includes AES-encrypted files unless
  `cryptography` is installed.
- Word documents are cited by file only, because a `.docx` has no fixed pages. Headers,
  footers, footnotes, comments and tracked deletions are left out. A password-protected
  or damaged one is skipped with a warning. The older `.doc` format isn't read.
- Spreadsheets, slides, web pages, e-mails and other document types aren't read either.
  `ingest` prints how many of each it left out, and names every file it couldn't open.
- The similarity threshold is one number, picked on the same 40 questions it's scored
  on, and the two groups overlap: 2 of 10 unanswerable questions get through and 1 of
  30 answerable ones is refused. It's tuned for bge-small-en-v1.5 on this handbook; a
  different corpus needs its own unanswerable questions and a re-check.
- The default embedding model is for English. For documents in other languages set
  `DOCQA_EMBED_MODEL` to a multilingual one, such as
  `sentence-transformers/paraphrase-multilingual-mpnet-base-v2`; keyword search works
  either way. The eval is in English only.
- Reranking takes about 2.2 s per query on a laptop CPU and only reorders the hybrid
  top 20, so it can't recover a passage that hybrid missed. On 30 questions it beat
  hybrid by one question at rank 1, which isn't enough to say it's better in general.
- The eval covers retrieval and the threshold on a small, tidy corpus written for
  this repo. Answer quality isn't measured yet, including how often the model
  declines the unanswerable questions the threshold lets through.
- The API has no authentication and ingests from the server's disk rather than
  accepting uploads. It's meant to run next to the documents, not on the open internet.
- On Windows, if the repo sits in a very deeply nested folder, onnxruntime or Pillow
  can fail to import with "The filename or extension is too long". Enable long path
  support in Windows or clone to a shorter path.
