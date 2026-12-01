"""Tests for parsing, ingestion and retrieval (MOCK embeddings, temp ChromaDB)."""

from pathlib import Path

import pytest

from src.config import load_settings
from src.rag import AnswerKeyStore, build_question_keys, parse_answer_key, parse_questions


@pytest.fixture()
def store(tmp_path: Path) -> AnswerKeyStore:
    s = load_settings()
    st = AnswerKeyStore(s, chroma_dir=tmp_path / "chroma")
    st.ingest(build_question_keys(s))
    return st


def test_parse_dataset_files() -> None:
    s = load_settings()
    q = parse_questions(s.resolve(s.paths.data_dir) / "Question.txt")
    k = parse_answer_key(s.resolve(s.paths.data_dir) / "answerkey.txt")
    assert len(q) == 35 and len(k) == 35
    assert q[17][1] == {"A": "True", "B": "False"}
    assert len(q[1][1]) == 4 and q[21][1] == {}


def test_question_keys_marks_total_50() -> None:
    keys = build_question_keys(load_settings())
    assert sum(k.max_marks for k in keys) == 50
    assert keys[0].answer_key.startswith("B")
    assert "LABELED" in keys[20].rubric  # rubric notes merged for Q21


def test_mcq_override() -> None:
    keys = build_question_keys(load_settings(), mcq_overrides={1: "D"})
    assert keys[0].answer_key.startswith("D")


def test_filter_retrieval(store: AnswerKeyStore) -> None:
    assert store.count() == 35
    hit = store.retrieve(26, "anything")
    assert hit is not None and hit.method == "filter" and hit.key.question_no == 26
    assert hit.key.max_marks == 2


def test_semantic_fallback(store: AnswerKeyStore) -> None:
    hit = store.retrieve(None, "K represents the number of clusters in K-Means clustering")
    assert hit is not None and hit.method == "semantic" and hit.key.question_no == 31
    hit = store.retrieve(99, "Gradient descent is an optimization algorithm that minimizes the cost function")
    assert hit is not None and hit.method == "semantic" and hit.key.question_no == 33


def test_ingest_is_idempotent(store: AnswerKeyStore) -> None:
    store.ingest(build_question_keys(load_settings()))
    assert store.count() == 35
    assert [k.question_no for k in store.all_keys()] == list(range(1, 36))
