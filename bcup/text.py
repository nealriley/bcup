from __future__ import annotations

"""Text analysis utilities for the Borroughs Cut Up tool.

This module intentionally uses a very lightweight and heuristic approach
for identifying nouns and verbs to avoid heavyweight NLP dependencies.
It can be swapped for a real POS-tagger later without changing the CLI.
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path
import json
import random
import re
from collections import defaultdict
from typing import Iterable, Sequence



WORD_RE = re.compile(r"[A-Za-z']+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class NounVerbResult:
    nouns: set[str]
    verbs: set[str]


def _load_spacy_model(model: str):  # pragma: no cover - thin wrapper around spaCy
    """Return a loaded spaCy language model or raise a helpful error.

    This keeps spaCy as an optional dependency: importing this module does
    not require spaCy, only calling the spaCy-backed helpers does.
    """

    try:
        import spacy  # type: ignore[import]
    except ImportError as exc:  # pragma: no cover - exercised in integration tests
        raise RuntimeError(
            "spaCy is not installed. Install bcup[spacy] and a language model, "
            "for example: 'python -m spacy download en_core_web_sm'."
        ) from exc

    try:
        return spacy.load(model)
    except OSError as exc:
        raise RuntimeError(
            f"spaCy model '{model}' is not installed. Install it with: "
            f"python -m spacy download {model}"
        ) from exc


def extract_nouns_and_verbs_spacy(
    folder: str | Path, *, model: str = "en_core_web_sm"
) -> NounVerbResult:
    """Extract nouns and verbs using spaCy's part-of-speech tags.

    This is an optional, more accurate variant of :func:`extract_nouns_and_verbs`.
    It requires spaCy and an English model such as ``en_core_web_sm`` to be
    installed in the environment.
    """

    base = Path(folder)
    if not base.exists() or not base.is_dir():
        raise ValueError(f"Folder does not exist or is not a directory: {folder}")

    nlp = _load_spacy_model(model)

    nouns: set[str] = set()
    verbs: set[str] = set()

    for path in sorted(base.rglob("*.txt")):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError as exc:  # pragma: no cover - unlikely FS errors
            raise RuntimeError(f"Failed to read {path}: {exc}") from exc

        doc = nlp(text)
        for token in doc:
            if not token.is_alpha or token.is_stop:
                continue

            lemma = token.lemma_.lower()
            if not lemma:
                continue

            if token.pos_ in {"NOUN", "PROPN"}:
                nouns.add(lemma)
            elif token.pos_ in {"VERB", "AUX"}:
                verbs.add(lemma)

    return NounVerbResult(nouns=nouns, verbs=verbs)


@dataclass(frozen=True)
class CorpusIndex:
    folder: str
    token_frequencies: dict[str, int]
    total_tokens: int
    total_sentences: int
    sentence_lengths: list[int]
    sentence_endings: dict[str, int]
    start_words: dict[str, int]
    sentences: list[str] = field(default_factory=list)
    nouns: list[str] = field(default_factory=list)
    verbs: list[str] = field(default_factory=list)
    svo_triples: list[tuple[str, str, str]] = field(default_factory=list)


_BASIC_VERBS: set[str] = {
    "be",
    "is",
    "are",
    "was",
    "were",
    "been",
    "being",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
    "go",
    "goes",
    "went",
    "gone",
    "make",
    "makes",
    "made",
    "say",
    "says",
    "said",
    "get",
    "gets",
    "got",
    "see",
    "sees",
    "saw",
    "seen",
    "come",
    "comes",
    "came",
    "think",
    "thinks",
    "thought",
}

_STOPWORDS: set[str] = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "but",
    "if",
    "in",
    "on",
    "for",
    "to",
    "of",
    "with",
    "as",
    "at",
    "by",
    "from",
}


def extract_nouns_and_verbs(folder: str | Path) -> NounVerbResult:
    """Extract a heuristic set of nouns and verbs from text files.

    This walks ``folder`` recursively, reading ``.txt`` files as UTF-8.
    Words that match a small built-in verb list or look like English
    verbs (ending in ``-ed``/``-ing``) are treated as verbs. Other
    non-stopword tokens are treated as nouns.
    """

    base = Path(folder)
    if not base.exists() or not base.is_dir():
        raise ValueError(f"Folder does not exist or is not a directory: {folder}")

    tokens: list[str] = []
    for path in sorted(base.rglob("*.txt")):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError as exc:  # pragma: no cover - unlikely FS errors
            raise RuntimeError(f"Failed to read {path}: {exc}") from exc
        tokens.extend(_tokenize(text))

    nouns: set[str] = set()
    verbs: set[str] = set()

    for word in tokens:
        lower = word.lower()
        if not lower or lower in _STOPWORDS:
            continue

        if _looks_like_verb(lower):
            verbs.add(lower)
        else:
            nouns.add(lower)

    return NounVerbResult(nouns=nouns, verbs=verbs)


def _tokenize(text: str) -> list[str]:
    return WORD_RE.findall(text)


def _looks_like_verb(word: str) -> bool:
    if word in _BASIC_VERBS:
        return True
    if len(word) > 3 and (word.endswith("ing") or word.endswith("ed")):
        return True
    return False


def extract_sentences(folder: str | Path) -> list[str]:
    """Extract sentences from all ``.txt`` files under ``folder``.

    This uses a very lightweight heuristic based on punctuation (``.?!``)
    to split text into sentences. Empty sentences are discarded.
    """

    base = Path(folder)
    if not base.exists() or not base.is_dir():
        raise ValueError(f"Folder does not exist or is not a directory: {folder}")

    sentences: list[str] = []
    for path in sorted(base.rglob("*.txt")):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError as exc:  # pragma: no cover - unlikely FS errors
            raise RuntimeError(f"Failed to read {path}: {exc}") from exc

        sentences.extend(_split_sentences(text))

    return sentences


def query_sentences(folder: str | Path, query: str, max_results: int | None = None) -> list[str]:
    """Return sentences that contain all words from ``query``.

    ``query`` is tokenized using the same word regex as the rest of the
    module. Matching is case-insensitive and based on full tokens.
    """

    query_tokens = {token.lower() for token in _tokenize(query) if token}
    if not query_tokens:
        return []

    results: list[str] = []
    for sentence in extract_sentences(folder):
        words = {token.lower() for token in _tokenize(sentence) if token}
        if not words:
            continue

        if query_tokens.issubset(words):
            results.append(sentence.strip())
            if max_results is not None and len(results) >= max_results:
                break

    return results


def _split_sentences(text: str) -> list[str]:
    # Simple punctuation-based sentence splitter.
    parts = _SENTENCE_SPLIT_RE.split(text)
    return [part.strip() for part in parts if part.strip()]


def generate_markov_sentences(
    folder: str | Path,
    *,
    count: int = 5,
    max_tokens: int = 30,
    order: int = 2,
    seed: int | None = None,
    base_words: Iterable[str] | None = None,
) -> list[str]:
    """Generate cut-up style sentences from a corpus.

    This builds a simple Markov chain over word tokens taken from all
    ``.txt`` files under ``folder``. The generated sentences use only words
    from the source corpus and are intended to be suggestive/creative rather
    than grammatically perfect.
    """

    if count <= 0 or max_tokens <= 0 or order < 1:
        return []

    base = Path(folder)
    if not base.exists() or not base.is_dir():
        raise ValueError(f"Folder does not exist or is not a directory: {folder}")

    if seed is not None:
        random.seed(seed)

    extra_words: list[str] = []
    if base_words is not None:
        extra_words = [w for w in base_words if w]

    sentences: list[list[str]] = []
    for path in sorted(base.rglob("*.txt")):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError as exc:  # pragma: no cover - unlikely FS errors
            raise RuntimeError(f"Failed to read {path}: {exc}") from exc

        for sentence in _split_sentences(text):
            tokens = _tokenize(sentence)
            if tokens:
                sentences.append(tokens)

    if not sentences:
        return []

    # Build transitions for an n-gram Markov chain with <END> markers.
    transitions: dict[tuple[str, ...], list[str]] = defaultdict(list)
    starts: list[tuple[str, ...]] = []

    for tokens in sentences:
        if len(tokens) >= order:
            starts.append(tuple(tokens[:order]))
        seq = tokens + ["<END>"]
        if len(seq) <= order:
            continue
        for i in range(len(seq) - order):
            key = tuple(seq[i : i + order])
            nxt = seq[i + order]
            transitions[key].append(nxt)

    if not transitions or not starts:
        return []

    results: list[str] = []
    for _ in range(count):
        current = list(random.choice(starts))
        generated = current.copy()

        for _ in range(max_tokens - len(current)):
            # Optionally inject a base word as a lightweight connector.
            if extra_words and random.random() < 0.1:
                nxt = random.choice(extra_words)
            else:
                key = tuple(current[-order:])
                options = transitions.get(key)
                if not options:
                    break
                nxt = random.choice(options)
                if nxt == "<END>":
                    break

            generated.append(nxt)
            current.append(nxt)

        if extra_words and not any(token in extra_words for token in generated):
            if len(generated) < max_tokens:
                generated.append(random.choice(extra_words))

        sentence = " ".join(generated)
        if sentence and sentence[-1] not in ".!?":
            sentence += "."
        results.append(sentence)

    return results


def scan_corpus(folder: str | Path) -> CorpusIndex:
    """Scan a folder of text files and return an index.

    The index captures keyword frequencies, sentence-shape statistics, and
    basic grammatical structure that can be reused across runs.
    """

    base = Path(folder)
    if not base.exists() or not base.is_dir():
        raise ValueError(f"Folder does not exist or is not a directory: {folder}")

    token_frequencies: dict[str, int] = defaultdict(int)
    total_tokens = 0
    total_sentences = 0
    sentence_lengths: list[int] = []
    sentence_endings: dict[str, int] = defaultdict(int)
    start_words: dict[str, int] = defaultdict(int)
    sentences: list[str] = []
    nouns: set[str] = set()
    verbs: set[str] = set()
    svo_triples: list[tuple[str, str, str]] = []

    try:
        nlp = _load_spacy_model("en_core_web_sm")
    except RuntimeError:
        nlp = None

    for path in sorted(base.rglob("*.txt")):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError as exc:  # pragma: no cover - unlikely FS errors
            raise RuntimeError(f"Failed to read {path}: {exc}") from exc

        if nlp is not None:
            doc = nlp(text)
            for sent in doc.sents:
                sent_text = sent.text.strip()
                if not sent_text:
                    continue

                sentences.append(sent_text)

                alpha_tokens = [t for t in sent if t.is_alpha]
                if not alpha_tokens:
                    continue

                total_sentences += 1
                sentence_lengths.append(len(alpha_tokens))

                first_token = alpha_tokens[0]
                start_words[first_token.text] += 1

                last_char = sent_text[-1]
                sentence_endings[last_char] += 1

                for token in alpha_tokens:
                    lemma = token.lemma_.lower() or token.text.lower()
                    token_frequencies[lemma] += 1
                    total_tokens += 1

                    if token.pos_ in {"NOUN", "PROPN"}:
                        nouns.add(lemma)
                    elif token.pos_ in {"VERB", "AUX"}:
                        verbs.add(lemma)

                for token in sent:
                    if token.pos_ not in {"VERB", "AUX"}:
                        continue

                    subj: str | None = None
                    obj: str | None = None
                    for child in token.children:
                        if child.dep_ in {"nsubj", "nsubjpass"} and child.pos_ in {"NOUN", "PROPN", "PRON"}:
                            subj = (child.lemma_.lower() or child.text.lower())
                        elif child.dep_ in {"dobj", "obj"} and child.pos_ in {"NOUN", "PROPN", "PRON"}:
                            obj = (child.lemma_.lower() or child.text.lower())

                    if subj and obj:
                        verb_lemma = token.lemma_.lower() or token.text.lower()
                        svo_triples.append((subj, verb_lemma, obj))
        else:
            for sentence in _split_sentences(text):
                tokens = _tokenize(sentence)
                if not tokens:
                    continue

                sentences.append(sentence.strip())

                length = len(tokens)
                total_sentences += 1
                sentence_lengths.append(length)

                first = tokens[0]
                start_words[first] += 1

                last_char = sentence.strip()[-1] if sentence.strip() else ""
                if last_char:
                    sentence_endings[last_char] += 1

                for token in tokens:
                    lower = token.lower()
                    token_frequencies[lower] += 1
                    total_tokens += 1

    if not nouns and not verbs:
        # Fall back to the lightweight heuristic extractor when spaCy is not
        # available. This avoids losing noun/verb information entirely.
        nv = extract_nouns_and_verbs(base)
        nouns = set(nv.nouns)
        verbs = set(nv.verbs)

    return CorpusIndex(
        folder=str(base),
        token_frequencies=dict(token_frequencies),
        total_tokens=total_tokens,
        total_sentences=total_sentences,
        sentence_lengths=sentence_lengths,
        sentence_endings=dict(sentence_endings),
        start_words=dict(start_words),
        sentences=sentences,
        nouns=sorted(nouns),
        verbs=sorted(verbs),
        svo_triples=svo_triples,
    )


def save_corpus_index(index: CorpusIndex, path: str | Path) -> None:
    """Persist a corpus index to JSON on disk."""

    dest = Path(path)
    dest.write_text(json.dumps(asdict(index)), encoding="utf-8")


def load_corpus_index(path: str | Path) -> CorpusIndex:
    """Load a corpus index from JSON on disk."""

    src = Path(path)
    data = json.loads(src.read_text(encoding="utf-8"))

    triples = data.get("svo_triples")
    if triples is not None:
        data["svo_triples"] = [tuple(triple) for triple in triples]

    return CorpusIndex(**data)


def extract_nouns_and_verbs_from_index(index: CorpusIndex) -> NounVerbResult:
    """Return nouns and verbs derived from a :class:`CorpusIndex`.

    When the index does not contain noun/verb information (for example, if it
    was created before spaCy was integrated), this falls back to running the
    heuristic extractor over ``index.folder``.
    """

    if index.nouns or index.verbs:
        return NounVerbResult(nouns=set(index.nouns), verbs=set(index.verbs))

    return extract_nouns_and_verbs(Path(index.folder))


def query_sentences_from_index(
    index: CorpusIndex, query: str, max_results: int | None = None
) -> list[str]:
    """Return sentences from an index that contain all words from ``query``."""

    query_tokens = {token.lower() for token in _tokenize(query) if token}
    if not query_tokens:
        return []

    results: list[str] = []
    for sentence in index.sentences:
        words = {token.lower() for token in _tokenize(sentence) if token}
        if not words:
            continue

        if query_tokens.issubset(words):
            results.append(sentence.strip())
            if max_results is not None and len(results) >= max_results:
                break

    if not results and not index.sentences:
        return query_sentences(Path(index.folder), query, max_results)

    return results


def generate_markov_sentences_from_index(
    index: CorpusIndex,
    *,
    count: int = 5,
    max_tokens: int = 30,
    order: int = 2,
    seed: int | None = None,
    base_words: Iterable[str] | None = None,
) -> list[str]:
    """Generate cut-up style sentences using an existing index.

    This reuses the sentences stored on the index instead of re-reading the
    filesystem, while preserving the behavior of
    :func:`generate_markov_sentences`.
    """

    if count <= 0 or max_tokens <= 0 or order < 1:
        return []

    if seed is not None:
        random.seed(seed)

    extra_words: list[str] = []
    if base_words is not None:
        extra_words = [w for w in base_words if w]

    sentences_tokens: list[list[str]] = []
    for sentence in index.sentences:
        tokens = _tokenize(sentence)
        if tokens:
            sentences_tokens.append(tokens)

    if not sentences_tokens:
        return generate_markov_sentences(
            Path(index.folder),
            count=count,
            max_tokens=max_tokens,
            order=order,
            seed=seed,
            base_words=base_words,
        )

    transitions: dict[tuple[str, ...], list[str]] = defaultdict(list)
    starts: list[tuple[str, ...]] = []

    for tokens in sentences_tokens:
        if len(tokens) >= order:
            starts.append(tuple(tokens[:order]))
        seq = tokens + ["<END>"]
        if len(seq) <= order:
            continue
        for i in range(len(seq) - order):
            key = tuple(seq[i : i + order])
            nxt = seq[i + order]
            transitions[key].append(nxt)

    if not transitions or not starts:
        return []

    results: list[str] = []
    for _ in range(count):
        current = list(random.choice(starts))
        generated = current.copy()

        for _ in range(max_tokens - len(current)):
            if extra_words and random.random() < 0.1:
                nxt = random.choice(extra_words)
            else:
                key = tuple(current[-order:])
                options = transitions.get(key)
                if not options:
                    break
                nxt = random.choice(options)
                if nxt == "<END>":
                    break

            generated.append(nxt)
            current.append(nxt)

        if extra_words and not any(token in extra_words for token in generated):
            if len(generated) < max_tokens:
                generated.append(random.choice(extra_words))

        sentence = " ".join(generated)
        if sentence and sentence[-1] not in ".!?":
            sentence += "."
        results.append(sentence)

    return results



