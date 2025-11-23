from pathlib import Path
from subprocess import run, PIPE
import sys

import pytest


def test_cli_lists_nouns_and_verbs(tmp_path: Path) -> None:
    sample = tmp_path / "sample.txt"
    sample.write_text("The dog runs and barks.")

    proc = run(
        [sys.executable, "-m", "bcup.cli", str(tmp_path)],
        stdout=PIPE,
        stderr=PIPE,
        text=True,
        check=True,
    )

    out = proc.stdout
    assert "NOUNS:" in out
    assert "dog" in out
    assert "VERBS:" in out


def test_cli_query_sentences(tmp_path: Path) -> None:
    sample = tmp_path / "sample.txt"
    sample.write_text("The cat sleeps. The dog runs fast.")

    proc = run(
        [
            sys.executable,
            "-m",
            "bcup.cli",
            str(tmp_path),
            "--query",
            "dog runs",
            "--max-results",
            "1",
        ],
        stdout=PIPE,
        stderr=PIPE,
        text=True,
        check=True,
    )

    out = proc.stdout.strip().splitlines()
    assert len(out) == 1
    assert out[0] == "The dog runs fast."


def test_cli_generate_markov_sentences(tmp_path: Path) -> None:
    sample = tmp_path / "sample.txt"
    sample.write_text("The cat sleeps. The dog runs fast.")

    proc = run(
        [
            sys.executable,
            "-m",
            "bcup.cli",
            str(tmp_path),
            "--generate",
            "2",
            "--max-tokens",
            "5",
            "--seed",
            "0",
        ],
        stdout=PIPE,
        stderr=PIPE,
        text=True,
        check=True,
    )

    lines = [line for line in proc.stdout.strip().splitlines() if line]
    assert len(lines) == 2
    for line in lines:
        assert line[0].isupper()
        assert line.endswith(".") or line.endswith("!") or line.endswith("?")


def test_cli_generate_markov_sentences_with_base_words(tmp_path: Path) -> None:
    sample = tmp_path / "sample.txt"
    sample.write_text("The cat sleeps. The dog runs fast.")

    proc = run(
        [
            sys.executable,
            "-m",
            "bcup.cli",
            str(tmp_path),
            "--generate",
            "1",
            "--max-tokens",
            "10",
            "--seed",
            "1",
            "--base-words",
            "however,also",
        ],
        stdout=PIPE,
        stderr=PIPE,
        text=True,
        check=True,
    )

    out = proc.stdout
    assert "however" in out or "also" in out


def test_cli_lists_nouns_and_verbs_spacy(tmp_path: Path) -> None:
    spacy = pytest.importorskip("spacy", reason="spaCy not installed")
    try:
        spacy.load("en_core_web_sm")
    except OSError:
        pytest.skip("spaCy 'en_core_web_sm' model not installed")

    sample = tmp_path / "sample.txt"
    sample.write_text("The dog runs and barks.")

    proc = run(
        [sys.executable, "-m", "bcup.cli", str(tmp_path)],
        stdout=PIPE,
        stderr=PIPE,
        text=True,
        check=True,
    )

    out = proc.stdout
    assert "NOUNS:" in out
    assert "dog" in out
    assert "VERBS:" in out


def test_cli_scans_and_creates_index(tmp_path: Path) -> None:
    sample = tmp_path / "sample.txt"
    sample.write_text("The cat sleeps. The dog runs fast.")
    index_path = tmp_path / ".bcup_index.json"

    assert not index_path.exists()

    run(
        [sys.executable, "-m", "bcup.cli", str(tmp_path)],
        stdout=PIPE,
        stderr=PIPE,
        text=True,
        check=True,
    )

    assert index_path.exists()

    first_mtime = index_path.stat().st_mtime

    run(
        [sys.executable, "-m", "bcup.cli", str(tmp_path), "--scan"],
        stdout=PIPE,
        stderr=PIPE,
        text=True,
        check=True,
    )

    second_mtime = index_path.stat().st_mtime
    assert second_mtime >= first_mtime
