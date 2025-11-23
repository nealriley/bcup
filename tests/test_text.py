from pathlib import Path

import pytest

from bcup.text import (
    extract_nouns_and_verbs,
    extract_sentences,
    generate_markov_sentences,
    query_sentences,
    scan_corpus,
    extract_nouns_and_verbs_from_index,
    query_sentences_from_index,
    generate_markov_sentences_from_index,
)


def test_extract_nouns_and_verbs(tmp_path: Path) -> None:
    sample = tmp_path / "sample.txt"
    sample.write_text("The cat is running and jumps.")

    result = extract_nouns_and_verbs(tmp_path)

    assert "cat" in result.nouns
    assert "running" in result.verbs or "jumps" in result.verbs


def test_extract_sentences(tmp_path: Path) -> None:
    sample = tmp_path / "sample.txt"
    sample.write_text("The cat sleeps. The dog runs!")

    sentences = extract_sentences(tmp_path)

    assert "The cat sleeps." in sentences
    assert "The dog runs!" in sentences


def test_query_sentences(tmp_path: Path) -> None:
    sample = tmp_path / "sample.txt"
    sample.write_text("The cat sleeps. The dog runs fast. Another line.")

    results = query_sentences(tmp_path, "dog runs", max_results=5)

    assert len(results) == 1
    assert "The dog runs fast." in results


def test_generate_markov_sentences(tmp_path: Path) -> None:
    sample = tmp_path / "sample.txt"
    sample.write_text("The cat sleeps. The dog runs fast.")

    generated = generate_markov_sentences(tmp_path, count=2, max_tokens=5, seed=0)

    assert len(generated) == 2
    for sentence in generated:
        assert sentence  # non-empty
        assert sentence[0].isupper()
        assert sentence.endswith(".") or sentence.endswith("!") or sentence.endswith("?")


def test_generate_markov_sentences_with_base_words(tmp_path: Path) -> None:
    sample = tmp_path / "sample.txt"
    sample.write_text("The cat sleeps. The dog runs fast.")

    base_words = ["however", "also"]
    generated = generate_markov_sentences(
        tmp_path,
        count=1,
        max_tokens=10,
        seed=1,
        base_words=base_words,
    )

    (sentence,) = generated
    tokens = sentence.strip(".?!").split()

    allowed = {"The", "cat", "sleeps", "dog", "runs", "fast"} | set(base_words)
    for token in tokens:
        assert token in allowed


def test_scan_corpus(tmp_path: Path) -> None:
    sample = tmp_path / "sample.txt"
    sample.write_text("The cat sleeps. The dog runs fast.")

    index = scan_corpus(tmp_path)

    assert index.total_sentences == 2
    assert index.total_tokens >= 6
    assert "cat" in index.token_frequencies
    assert index.sentence_lengths == [3, 4]
    assert len(index.sentences) == 2


def test_index_based_helpers(tmp_path: Path) -> None:
    sample = tmp_path / "sample.txt"
    sample.write_text("The cat sleeps. The dog runs fast.")

    index = scan_corpus(tmp_path)

    nv = extract_nouns_and_verbs_from_index(index)
    assert "cat" in nv.nouns

    results = query_sentences_from_index(index, "dog runs", max_results=5)
    assert len(results) == 1
    assert "The dog runs fast." in results

    generated = generate_markov_sentences_from_index(index, count=2, max_tokens=5, seed=0)
    assert len(generated) == 2
    for sentence in generated:
        assert sentence


def test_extract_nouns_and_verbs_spacy(tmp_path: Path) -> None:
    spacy = pytest.importorskip("spacy", reason="spaCy not installed")
    try:
        spacy.load("en_core_web_sm")
    except OSError:
        pytest.skip("spaCy 'en_core_web_sm' model not installed")

    from bcup.text import extract_nouns_and_verbs_spacy

    sample = tmp_path / "sample.txt"
    sample.write_text("The cat is running and jumps.")

    result = extract_nouns_and_verbs_spacy(tmp_path)

    assert "cat" in result.nouns
    assert result.verbs
