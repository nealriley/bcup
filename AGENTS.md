# Agent Instructions for bcup

- Project: Borroughs Cut Up tool (Python, package `bcup`).
- Build/install: `pip install -e .[dev]` from repo root.
- Test suite: `pytest` (configured via `pyproject.toml`).
- Single test file: `pytest tests/test_text.py` or `pytest tests/test_cli.py`.
- Single test node: `pytest tests/test_text.py::test_extract_nouns_and_verbs`.
- Lint/format: prefer `ruff` and `black` style; keep imports grouped (stdlib, third-party, local) and sorted.
- Python version: target `>=3.10`, use `from __future__ import annotations` and standard typing (`Path`, `Iterable`, `set[str]`).
- Modules should be small, focused (`text.py` for text logic, `cli.py` for CLI wiring).
- Prefer dataclasses for simple structured data (see `NounVerbResult` in `bcup/text.py`).
- Error handling: raise `ValueError` for bad user input, `RuntimeError` for unexpected I/O issues; avoid bare `except`.
- CLI: implement entrypoints in `bcup/cli.py`, keep `main(argv)` pure and return exit codes; register console scripts in `pyproject.toml`.
- Naming: snake_case for functions/variables, PascalCase for classes, UPPER_SNAKE_CASE for constants; keep names descriptive but concise.
- Side effects (I/O, printing) should live near the CLI layer; keep core logic pure and reusable for tests.
- Tests: place under `tests/`, use `tmp_path` for filesystem work, and assert on behavior/output rather than implementation details.
- No Cursor or Copilot instruction files currently exist; if added later, treat them as additional constraints.
- Before large refactors, run `pytest` and ensure the `bcup` CLI (`python -m bcup.cli <folder>`) still lists nouns/verbs correctly.
