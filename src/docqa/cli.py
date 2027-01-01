from __future__ import annotations

import contextlib
import logging
import statistics
import sys
import textwrap
from enum import StrEnum
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from docqa.config import Settings
from docqa.embeddings import Embedder, FastEmbedEmbedder
from docqa.evaluate import (
    GateReport,
    QuestionFileError,
    check_questions,
    evaluate,
    evaluate_gate,
    load_questions,
)
from docqa.index import (
    RERANK_CANDIDATES,
    DocumentIndex,
    IndexDamagedError,
    IndexMismatchError,
    index_directory,
)
from docqa.llm import LLM, LLMError
from docqa.qa import answer_question
from docqa.rerank import FastEmbedReranker, Reranker

app = typer.Typer(
    help="Ask questions about a folder of PDFs, Word, Markdown and text files.",
    no_args_is_help=True,
    add_completion=False,
)


class Mode(StrEnum):
    dense = "dense"
    bm25 = "bm25"
    hybrid = "hybrid"
    rerank = "rerank"


IndexDirOption = Annotated[
    Path | None, typer.Option("--index-dir", help="Defaults to $DOCQA_INDEX_DIR or .docqa_index")
]
ModeOption = Annotated[Mode, typer.Option(help="Retrieval method.")]
TopKOption = Annotated[int, typer.Option("--k", "-k", min=1, help="Passages to retrieve.")]


def make_embedder(settings: Settings) -> Embedder:
    return FastEmbedEmbedder(settings.embed_model, settings.embed_cache_dir)


def make_reranker(settings: Settings) -> Reranker:
    # Loads lazily, so commands that never use --mode rerank don't download it.
    return FastEmbedReranker(settings.rerank_model, settings.embed_cache_dir)


@app.callback()
def main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    # A redirected stdout on Windows uses a legacy code page that can't hold every character
    # a document may contain, and the JSON output should be UTF-8 anyway.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )


@app.command()
def ingest(
    folder: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    index_dir: IndexDirOption = None,
    chunk_size: Annotated[int, typer.Option(min=100)] = 800,
    overlap: Annotated[int, typer.Option(min=0)] = 150,
    rebuild: Annotated[
        bool, typer.Option("--rebuild", help="Embed every chunk again, even unchanged ones.")
    ] = False,
) -> None:
    """Load, chunk and embed every supported file in FOLDER, then save the index."""
    if overlap >= chunk_size:
        _fail(f"--overlap ({overlap}) must be smaller than --chunk-size ({chunk_size}).")
    settings = Settings.from_env()
    target = index_dir or settings.index_dir
    embedder = make_embedder(settings)
    previous = None
    if not rebuild:
        # No index yet, or one that can't be used: embed everything.
        with contextlib.suppress(FileNotFoundError, IndexDamagedError, IndexMismatchError):
            previous = DocumentIndex.load(target, embedder)
    index = index_directory(folder, embedder, chunk_size, overlap, previous=previous)
    if len(index) == 0:
        _fail(f"No .pdf, .docx, .md or .txt files with text found in {folder}")
    index.save(target)
    typer.echo(f"Indexed {len(index.sources)} files as {len(index)} chunks into {target}")
    if index.reused:
        typer.echo(f"{index.reused} chunks were unchanged and not embedded again")


@app.command()
def search(
    query: str,
    k: TopKOption = 5,
    mode: ModeOption = Mode.hybrid,
    index_dir: IndexDirOption = None,
) -> None:
    """Show the passages retrieval returns for QUERY. Needs no API key."""
    index = _load_index(index_dir)
    for rank, result in enumerate(index.search(query, k=k, mode=mode.value), start=1):
        typer.echo(f"{rank}. {result.chunk.location}  (score {result.score:.4f})")
        if result.also_in:
            typer.echo(f"   same text in {', '.join(result.also_in)}")
        preview = textwrap.shorten(result.chunk.text, width=240, placeholder=" ...")
        typer.echo(textwrap.indent(textwrap.fill(preview, width=88), "   "))


@app.command()
def ask(
    question: str,
    k: TopKOption = 5,
    mode: ModeOption = Mode.hybrid,
    index_dir: IndexDirOption = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the raw answer object.")] = False,
) -> None:
    """Answer QUESTION from the indexed documents, with citations."""
    settings = Settings.from_env()
    index = _load_index(index_dir)
    try:
        answer = answer_question(
            question,
            index,
            LLM(),
            k=k,
            mode=mode.value,
            min_similarity=settings.min_similarity,
        )
    except LLMError as exc:
        _fail(str(exc))

    if as_json:
        typer.echo(answer.model_dump_json(indent=2))
        return
    typer.echo(answer.answer)
    if answer.citations:
        typer.echo("\nSources:")
        for c in answer.citations:
            where = c.source if c.page is None else f"{c.source}, page {c.page}"
            typer.echo(f"  [{c.passage}] {where}")


@app.command(name="eval")
def eval_command(
    questions: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(
        "eval/questions.jsonl"
    ),
    index_dir: IndexDirOption = None,
    show_misses: Annotated[
        bool, typer.Option(help="List questions missed at 5 and the gate's mistakes.")
    ] = False,
    min_similarity: Annotated[
        float | None,
        typer.Option(help="Gate threshold to try. Default: the configured one."),
    ] = None,
) -> None:
    """Score each retrieval mode and the answerability gate against a labelled question set."""
    settings = Settings.from_env()
    threshold = settings.min_similarity if min_similarity is None else min_similarity
    index = _load_index(index_dir)
    try:
        items = load_questions(questions)
        check_questions(items, index)
    except QuestionFileError as exc:
        _fail(str(exc))
    n_answerable = sum(q.answerable for q in items)
    typer.echo(
        f"{len(items)} questions ({n_answerable} answerable, {len(items) - n_answerable} "
        f"unanswerable) | {len(index.sources)} files, {len(index)} chunks\n"
        f"embeddings: {index.embedder.model_name} | "
        f"reranker: {_reranker_name(index)} on the hybrid top {RERANK_CANDIDATES}\n"
    )
    typer.echo(f"{'mode':<8}{'hit@1':>8}{'hit@5':>8}{'MRR@10':>9}{'ms/query':>10}")
    reports = [evaluate(index, items, mode.value) for mode in Mode]
    for r in reports:
        typer.echo(
            f"{r.mode:<8}{r.hit_at_1:>8.3f}{r.hit_at_5:>8.3f}{r.mrr:>9.3f}{r.ms_per_query:>10.1f}"
        )
    gate = evaluate_gate(index, items, threshold) if n_answerable < len(items) else None
    if gate is not None:
        _print_gate(gate)
    if show_misses:
        for r in reports:
            for question in r.misses:
                typer.echo(f"[{r.mode}] missed: {question}")
        if gate is not None:
            for question, score in gate.refused:
                typer.echo(f"[gate] refused answerable ({score:.3f}): {question}")
            for question, score in gate.let_through:
                typer.echo(f"[gate] let through ({score:.3f}): {question}")


@app.command()
def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:
    """Run the HTTP API."""
    import uvicorn

    uvicorn.run("docqa.api:create_app", factory=True, host=host, port=port)


def _print_gate(gate: GateReport) -> None:
    typer.echo(
        f"\nanswerability gate: refuse when the best chunk's cosine similarity is "
        f"below {gate.min_similarity:.2f}"
    )
    typer.echo(f"  unanswerable caught         {gate.caught}/{gate.unanswerable}")
    typer.echo(f"  answerable wrongly refused  {gate.wrongly_refused}/{gate.answerable}")
    for label, scores in (
        ("answerable", gate.answerable_scores),
        ("unanswerable", gate.unanswerable_scores),
    ):
        typer.echo(
            f"  best similarity, {label:<12}  min {min(scores):.3f}  "
            f"median {statistics.median(scores):.3f}  max {max(scores):.3f}"
        )


def _reranker_name(index: DocumentIndex) -> str:
    return index.reranker.model_name if index.reranker else "none"


def _load_index(index_dir: Path | None) -> DocumentIndex:
    settings = Settings.from_env()
    try:
        return DocumentIndex.load(
            index_dir or settings.index_dir, make_embedder(settings), make_reranker(settings)
        )
    except (FileNotFoundError, IndexDamagedError, IndexMismatchError) as exc:
        _fail(str(exc))


def _fail(message: str) -> NoReturn:
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(code=1)
