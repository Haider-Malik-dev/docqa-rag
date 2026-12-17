# docqa-rag

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Ask questions about a folder of PDFs, Markdown and text files and get short answers
from Claude that cite the file and page they came from. If the retrieved passages
don't contain the answer, it says so instead of guessing.

I built this to understand each piece of a retrieval-augmented generation pipeline
without hiding it behind a framework: chunking, local embeddings, a vector index
you can open in a text editor, keyword search, rank fusion, structured output from
the model, and a small evaluation harness to check whether retrieval is any good.

## How it works

```mermaid
flowchart LR
    subgraph ingest
        F[folder: .pdf .md .txt] --> L[loaders<br/>file + page] --> C[chunker] --> E[fastembed<br/>bge-small-en-v1.5]
        E --> I[(.docqa_index<br/>vectors.npy + chunks.json)]
    end
    subgraph ask
        Q[question] --> D[dense: cosine top 50]
        Q --> B[BM25 top 50]
        D --> R[reciprocal rank fusion]
        B --> R
        R --> P[top k passages] --> M[Claude<br/>structured JSON] --> A[answer + citations<br/>file, page]
    end
    I -.-> D
    I -.-> B
```

| Module | Responsibility |
| --- | --- |
| `loaders.py` | Walk a folder; one `Page` per PDF page (1-based) or per text file |
| `chunking.py` | Sentence-aware packing up to `chunk_size` chars with sentence overlap |
| `embeddings.py` | `Embedder` protocol and the fastembed implementation |
| `index.py` | Normalised numpy matrix + JSON metadata, BM25, reciprocal rank fusion |
| `llm.py` | The only module that talks to the Anthropic API |
| `qa.py` | Prompt construction, citation mapping, the "can't answer" path |
| `evaluate.py` | hit@1, hit@5 and MRR for a labelled question set |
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
docqa ingest FOLDER [--index-dir DIR] [--chunk-size 800] [--overlap 150]
docqa search QUERY  [--k 5] [--mode dense|bm25|hybrid]
docqa ask QUESTION  [--k 5] [--mode dense|bm25|hybrid] [--json]
docqa eval          [--questions eval/questions.jsonl] [--show-misses]
docqa serve         [--host 127.0.0.1] [--port 8000]
```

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
empty and `answer` is a fixed "I couldn't find an answer..." message.

### HTTP API

```bash
docqa serve            # or: uvicorn docqa.api:create_app --factory
```

| Method | Path | Body | Notes |
| --- | --- | --- | --- |
| GET | `/health` | | Index status; works without an API key |
| POST | `/ingest` | `{"path": "examples/docs"}` | Path is relative to `DOCQA_DOCS_ROOT`; replaces the index |
| POST | `/ask` | `{"question": "...", "k": 5, "mode": "hybrid"}` | Returns the answer object above |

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
need to reach Hugging Face when it starts.

### Configuration

| Variable | Default | |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | | Needed for `ask` and `/ask` |
| `LLM_MODEL` | `claude-opus-5-5` | Any Claude model that supports structured outputs |
| `DOCQA_INDEX_DIR` | `.docqa_index` | |
| `DOCQA_EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Any fastembed text model; re-ingest after changing |
| `DOCQA_DOCS_ROOT` | `.` | The API refuses to ingest outside this folder |
| `FASTEMBED_CACHE_PATH` | fastembed default | Where model files are downloaded |

## Retrieval evaluation

`eval/questions.jsonl` has 30 questions about the sample handbook, each labelled
with the file that answers it. Several are deliberately phrased without the
document's wording ("Can I work from Portugal for a month?" vs. "working from
another country"). `docqa eval` runs every question through each retrieval mode
and scores whether a chunk from the right file comes back:

- hit@1 / hit@5: fraction of questions where the right file is in the top 1 / top 5 chunks
- MRR@10: mean of 1/rank of the first chunk from the right file (0 if not in the top 10)

```bash
docqa ingest examples/docs
docqa eval --show-misses
```

Output from a run on my machine (7 Markdown files, 29 chunks at the default
800-character chunk size and 150-character overlap, `BAAI/bge-small-en-v1.5`
via fastembed 0.10.0):

```
30 questions | 7 files, 29 chunks | embeddings: BAAI/bge-small-en-v1.5

mode       hit@1   hit@5   MRR@10
dense      0.900   1.000    0.936
bm25       0.933   0.967    0.954
hybrid     0.900   1.000    0.940
[bm25] missed: Do I get time off after being woken up by an alert in the middle of the night?
```

Hybrid is not the winner here. BM25 has the best hit@1 and MRR, and hybrid sits
between dense and BM25 on MRR. What hybrid buys is the same hit@5 as dense: every
question has the right file somewhere in the top 5, which is what matters for
answering, since the model sees all five passages.

The questions that trip things up are informative:

- "Do I get time off after being woken up by an alert in the middle of the night?"
  is the hardest. The answer is in `on-call.md` ("paged between 22:00 and 07:00"),
  but "time off" pulls every method towards `leave-policy.md`. Ranks: dense 4,
  hybrid 5, BM25 8.
- "When do new engineers start taking on-call shifts?" is answered in
  `onboarding.md`; dense ranks `on-call.md` first, BM25 gets it right.
- "Do I need to file expenses for travel to the annual company offsite?" is
  answered in `remote-work.md`; dense prefers `expenses.md`.

With 30 questions, one question is 0.033, so every gap in the table is one or two
questions. The corpus is small and written with consistent vocabulary, which is
the easy case for BM25. I'd want a larger, messier document set before drawing
general conclusions about which mode to default to.

This is retrieval only. It doesn't measure whether Claude's answers are correct;
that would need either labelled answers or a model-graded eval, and an API key.

## Design decisions

**A numpy matrix instead of a vector database.** Embeddings are L2-normalised at
write time, so cosine similarity is one matrix-vector product. The index is two
files: `vectors.npy` and a `chunks.json` you can read. For a few thousand chunks
this is fast enough and much easier to debug than a FAISS index or a hosted
database. The cost is that search is O(n) and the whole index lives in memory;
past a few hundred thousand chunks you'd want an approximate nearest-neighbour index.

**Hybrid retrieval with reciprocal rank fusion.** Dense embeddings handle
paraphrases; BM25 handles exact tokens like "SEV1", product names and numbers that
small embedding models blur together. RRF merges the two ranked lists using ranks
only (`1 / (60 + rank)`), so there's no need to calibrate cosine similarities against
BM25 scores. The trade-off is that it ignores how confident each retriever is. On
the sample handbook it doesn't beat BM25 alone (see the eval above). It's still the
default because, like dense, it got the right file into the top 5 for every
question, and it doesn't depend on the question using the document's exact words.

**Local embeddings via fastembed.** `bge-small-en-v1.5` runs on ONNX Runtime on a
CPU, with no PyTorch install and no per-query cost, and documents never leave the
machine during indexing. A bigger hosted embedding model would likely retrieve
better on hard queries. The `Embedder` protocol keeps that swap to one class. The
index stores the model name and refuses to load with a different one, because
mixing embedding spaces fails silently otherwise.

**Character-based, sentence-aware chunks.** Chunks are packed from whole sentences
up to 800 characters, with ~150 characters of trailing sentences repeated at the
start of the next chunk. Characters are a cheap, model-independent proxy for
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
nothing, the model isn't called at all. A less strict system could show partial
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
bag-of-words `HashingEmbedder` and a fake client that records request arguments.
CI runs the same on Python 3.12 and 3.13.

## Limitations and next steps

- Ingest rebuilds the whole index. Incremental updates would need per-file content
  hashes and deleting stale chunks.
- PDFs are read with `pypdf` text extraction only: no OCR for scanned pages, and
  tables come out as loose text.
- There's no relevance threshold, so a question about something absent from the
  corpus still retrieves the k "least bad" passages and relies on the model to say
  they don't answer it.
- No re-ranking stage. A cross-encoder over the top 20 would likely help more than
  further tuning of the fusion.
- The eval covers retrieval on a small, tidy corpus written for this repo. Answer
  quality isn't measured yet.
- The API has no authentication and ingests from the server's disk rather than
  accepting uploads. It's meant to run next to the documents, not on the open internet.
- On Windows, if the repo sits in a very deeply nested folder, onnxruntime or Pillow
  can fail to import with "The filename or extension is too long". Enable long path
  support in Windows or clone to a shorter path.
