from __future__ import annotations

"""Command line interface for the Borroughs Cut Up tool."""

from argparse import ArgumentParser
from pathlib import Path
from typing import Iterable

from .text import (
    CorpusIndex,
    NounVerbResult,
    extract_nouns_and_verbs_from_index,
    generate_markov_sentences_from_index,
    load_corpus_index,
    query_sentences_from_index,
    save_corpus_index,
    scan_corpus,
)


def main(argv: Iterable[str] | None = None) -> int:
    parser = ArgumentParser(prog="bcup", description="Borroughs Cut Up text helper")
    parser.add_argument(
        "folder",
        help="Folder containing .txt files to analyze",
    )
    parser.add_argument(
        "--query",
        help=(
            "Optional text query; when provided, bcup returns matching "
            "sentences instead of noun/verb statistics."
        ),
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=None,
        help="Maximum number of sentences to return for a query.",
    )
    parser.add_argument(
        "--generate",
        type=int,
        default=0,
        help=(
            "Generate this many Markov-style cut-up sentences instead of "
            "listing nouns/verbs."
        ),
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=30,
        help="Maximum number of tokens per generated sentence.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for deterministic generation.",
    )
    parser.add_argument(
        "--base-words",
        type=str,
        default="",
        help=(
            "Comma-separated list of extra words that may be injected "
            "into generated sentences."
        ),
    )
    parser.add_argument(
        "--scan",
        action="store_true",
        help=(
            "Scan the corpus and write a cache file in the folder; "
            "this happens automatically on first run but can be forced."
        ),
    )

    args = parser.parse_args(list(argv) if argv is not None else None)


    cache_path = Path(args.folder) / ".bcup_index.json"
    base_words: list[str] = []
    if args.base_words:
        base_words = [w.strip() for w in args.base_words.split(",") if w.strip()]
    index: CorpusIndex | None = None

    if cache_path.exists() and not args.scan:
        index = load_corpus_index(cache_path)
    else:
        index = scan_corpus(args.folder)
        save_corpus_index(index, cache_path)

    if args.query:
        sentences = query_sentences_from_index(index, args.query, args.max_results)
        for sentence in sentences:
            print(sentence)
        return 0

    if args.generate > 0:
        sentences = generate_markov_sentences_from_index(
            index,
            count=args.generate,
            max_tokens=args.max_tokens,
            seed=args.seed,
            base_words=base_words,
        )
        for sentence in sentences:
            print(sentence)
        return 0

    result = extract_nouns_and_verbs_from_index(index)
    _print_result(result)
    return 0



def _print_result(result: NounVerbResult) -> None:
    print("NOUNS:")
    for noun in sorted(result.nouns):
        print(noun)

    print("\nVERBS:")
    for verb in sorted(result.verbs):
        print(verb)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
