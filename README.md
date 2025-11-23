# bcup

The Burroughs Cut-Up method as a small Python tool.

This project currently focuses on a simple text helper that walks a folder of
`.txt` files, extracts word tokens, and classifies them heuristically as nouns
or verbs, alongside a spaCy-backed path for more accurate noun/verb
extraction. The logic is packaged as a library and exposed via a
command-line interface.

## Installation

From the repository root:

```bash
pip install -e .[dev]
```

This installs `bcup` in editable mode along with the development dependency
`pytest`.

## Command-line usage

After installation, you can run the CLI either via the installed console
script or the module entry point:

```bash
# Using the console script
bcup /path/to/folder

# Or explicitly via Python
python -m bcup.cli /path/to/folder
```

- `folder` must be an existing directory.
- The tool walks the directory recursively, reading all `*.txt` files as
  UTF-8 text.
- By default, it prints two sections listing the discovered words:

  ```text
  NOUNS:
  cat
  dog
  ...

  VERBS:
  running
  jumps
  ...
  ```

- When called with a query, it instead returns matching sentences:

  ```bash
  bcup /path/to/folder --query "strange days" --max-results 5
  ```

  This prints up to five sentences from the corpus that contain all of the
  words "strange" and "days" (case-insensitive).

- When called with `--generate`, it produces cut-up style sentences using a
  simple Markov chain over the corpus:

  ```bash
  bcup /path/to/folder --generate 5 --max-tokens 30 --seed 0 --base-words "however,also"
  ```

  This prints five recombined sentences built only from the words found in the
  `.txt` files under `folder`, plus any extra base words you provide.

- On first run (or when called with `--scan`), `bcup` scans the folder and
  writes a `.bcup_index.json` file alongside the text files. This cache stores
  token frequencies and simple sentence-shape statistics that can be reused in
  future runs.

Return codes:

- `0` on success.
- Non-zero exit codes will generally come from Python exceptions (for example,
  if the folder does not exist).

## Library API

You can also import and use the text-analysis logic directly from Python.

### `bcup.text`

- `NounVerbResult`
  - A frozen dataclass with two attributes:
    - `nouns: set[str]`
    - `verbs: set[str]`
  - Represents the result of analyzing a collection of text files.

- `extract_nouns_and_verbs(folder: str | pathlib.Path) -> NounVerbResult`
  - Walks `folder` recursively, reading all `*.txt` files as UTF-8.
  - Tokenizes the text into simple word-like tokens.
  - Classifies each non-stopword token as either a noun or a verb using a
    small built-in verb list and suffix heuristics (e.g. words ending in
    `-ing` or `-ed`).
  - Returns a `NounVerbResult` containing the sets of discovered nouns and
    verbs.

- `extract_nouns_and_verbs_spacy(folder: str | pathlib.Path, *, model: str = "en_core_web_sm") -> NounVerbResult`
  - Variant that uses spaCy's part-of-speech tags instead of heuristics.
  - Requires an installed English model such as `en_core_web_sm`.
  - Returns nouns and verbs based on spaCy's POS tagging (nouns and proper
    nouns, verbs and auxiliaries).

- `extract_sentences(folder: str | pathlib.Path) -> list[str]`
  - Walks `folder` recursively, reading all `*.txt` files as UTF-8.
  - Splits text into sentences using a lightweight punctuation-based heuristic
    (on `.`, `!`, and `?`).
  - Returns a list of sentence strings.

- `query_sentences(folder: str | pathlib.Path, query: str, max_results: int | None = None) -> list[str]`
  - Tokenizes `query` into words using the same regex as the rest of the
    module.
  - Returns sentences from the corpus that contain all of the query words
    (case-insensitive), up to `max_results` if provided.

- `generate_markov_sentences(folder: str | pathlib.Path, *, count: int = 5, max_tokens: int = 30, order: int = 2, seed: int | None = None, base_words: Iterable[str] | None = None) -> list[str]`
  - Walks `folder` recursively, reading all `*.txt` files as UTF-8, and builds a
    simple Markov chain over word tokens.
  - Generates `count` new sentences using only words from the corpus (plus any
    optional `base_words` you provide), with each sentence capped at
    `max_tokens` tokens.
  - If `seed` is provided, generation is deterministic.

- `scan_corpus(folder: str | pathlib.Path) -> bcup.text.CorpusIndex`
  - Scans all `*.txt` files under `folder` and returns a summary index containing
    token frequencies, sentence counts, sentence lengths, common sentence
    endings, the most frequent sentence-starting words, the list of sentences
    seen in the corpus, spaCy-derived nouns/verbs, and simple subject–verb–
    object triples.

Internal helpers (implementation details, not part of the public API, but
present in the codebase):

- `_tokenize(text: str) -> list[str]`
  - Uses a regular expression to extract word-like tokens from a text string.

- `_looks_like_verb(word: str) -> bool`
  - Returns `True` if the word is in a small built-in verb list or looks like
    a verb based on simple suffix rules.

### `bcup.cli`

- `main(argv: Iterable[str] | None = None) -> int`
  - Pure entry point for the CLI.
  - Parses a positional argument `folder` using `argparse`.
  - On each run, scans the folder into a `.bcup_index.json` cache file if one
    does not already exist, or when `--scan` is explicitly passed.
  - When called without `--query` or `--generate`, calls
    `extract_nouns_and_verbs(folder)` by default and prints the results.
    When passed `--spacy`, it instead uses the spaCy-backed
    `extract_nouns_and_verbs_spacy(folder)` helper (if spaCy and an English
    model are installed).
  - When called with `--query`, calls `query_sentences(folder, query,
    max_results)` and prints each matching sentence on its own line.
  - When called with `--generate`, calls
    `generate_markov_sentences(folder, count, max_tokens, seed)` and prints
    each generated sentence on its own line.
  - Returns an integer exit code (0 on success).

- `_print_result(result: NounVerbResult) -> None`
  - Internal helper used by `main` to print the `NOUNS:` and `VERBS:` sections
    in sorted order.

## Running tests

With the development dependencies installed, run the test suite from the
repository root:

```bash
pytest
```

Individual test modules can be run as well:

```bash
pytest tests/test_text.py
pytest tests/test_cli.py
```

These tests cover both the library function `extract_nouns_and_verbs` and the
CLI behavior when invoked as `python -m bcup.cli <folder>`.