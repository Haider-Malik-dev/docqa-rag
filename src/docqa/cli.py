from __future__ import annotations

import logging
import textwrap
from enum import StrEnum
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from docqa.config import Settings
from docqa.embeddings import Embedder, FastEmbedEmbedder
from docqa.evaluate import evaluate, load_questions
from docqa.index import DocumentIndex, IndexMismatchError, index_directory
from docqa.llm import LLM, LLMError
from docqa.qa import answer_question

app = typer.Typer(
    help="Ask questions about a folder of PDFs, Markdown and text files.",
    no_args_is_help=True,
    add_completion=False,
)


class Mode(StrEnum):
    dense = "dense"
    bm25 = "bm25"
    hybrid = "hybrid"


IndexDirOption = Annotated[
    Path | None, typer.Option("--index-dir", help="Defaults to $DOCQA_INDEX_DIR or .docqa_index")
]
ModeOption = Annotated[Mode, typer.Option(help="Retrieval method.")]
TopKOption = Annotated[int, typer.Option("--k", "-k", min=1, help="Passages to retrieve.")]


def make_embedder(settings: Settings) -> Embedder:
    return FastEmbedEmbedder(settings.embed_model, settings.embed_cache_dir)


@app.callback()
def main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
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
) -> None:
    """Load, chunk and embed every supported file in FOLDER, then save the index."""
    settings = Settings.from_env()
    target = index_dir or settings.index_dir
    index = index_directory(folder, make_embedder(settings), chunk_size, overlap)
    if len(index) == 0:
        _fail(f"No .pdf, .md or .txt files with text found in {folder}")
    index.save(target)
    typer.echo(f"Indexed {len(index.sources)} files as {len(index)} chunks into {target}")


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
    index = _load_index(index_dir)
    try:
        answer = answer_question(question, index, LLM(), k=k, mode=mode.value)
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
    show_misses: Annotated[bool, typer.Option(help="List questions missed at 5.")] = False,
) -> None:
    """Score dense, BM25 and hybrid retrieval against a labelled question set."""
    index = _load_index(index_dir)
    items = load_questions(questions)
    typer.echo(
        f"{len(items)} questions | {len(index.sources)} files, {len(index)} chunks | "
        f"embeddings: {index.embedder.model_name}\n"
    )
    typer.echo(f"{'mode':<8}{'hit@1':>8}{'hit@5':>8}{'MRR@10':>9}")
    reports = [evaluate(index, items, mode.value) for mode in Mode]
    for r in reports:
        typer.echo(f"{r.mode:<8}{r.hit_at_1:>8.3f}{r.hit_at_5:>8.3f}{r.mrr:>9.3f}")
    if show_misses:
        for r in reports:
            for question in r.misses:
                typer.echo(f"[{r.mode}] missed: {question}")


@app.command()
def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:
    """Run the HTTP API."""
    import uvicorn

    uvicorn.run("docqa.api:create_app", factory=True, host=host, port=port)


def _load_index(index_dir: Path | None) -> DocumentIndex:
    settings = Settings.from_env()
    try:
        return DocumentIndex.load(index_dir or settings.index_dir, make_embedder(settings))
    except (FileNotFoundError, IndexMismatchError) as exc:
        _fail(str(exc))


def _fail(message: str) -> NoReturn:
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(code=1)
