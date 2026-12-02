"""RAG layer: parse questions + answer key, embed, store in ChromaDB, retrieve.

One chunk = one question (question text, options, answer key, rubric, max marks).
Questions are short, so per-question chunks keep retrieval exact and let us filter by
`question_no`. Semantic search is the fallback when the question number is unknown.
"""

from __future__ import annotations

import csv
import hashlib
import logging
import math
import re
from pathlib import Path
from typing import Protocol

import yaml

from src.config import Settings
from src.schemas import QuestionKey, RetrievedContext

log = logging.getLogger(__name__)

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


# ------------------------------------------------------------------ parsing
def parse_questions(path: Path) -> dict[int, tuple[str, dict[str, str]]]:
    """Parse Question.txt into {question_no: (question_text, {option: text})}."""
    if not path.exists():
        raise FileNotFoundError(f"Questions file not found: {path}")
    questions: dict[int, tuple[str, dict[str, str]]] = {}
    current: int | None = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if m := re.match(r"^(\d{1,2})\.\s+(.+)$", line):
            current = int(m.group(1))
            questions[current] = (m.group(2).strip(), {})
        elif (m := re.match(r"^([A-D])\.\s+(.+)$", line)) and current is not None:
            questions[current][1][m.group(1)] = m.group(2).strip()
    if not questions:
        raise ValueError(f"No questions parsed from {path}")
    return questions


def parse_answer_key(path: Path) -> dict[int, tuple[str, str]]:
    """Parse answerkey.txt (CSV) into {question_no: (type, correct_answer)}."""
    if not path.exists():
        raise FileNotFoundError(f"Answer key file not found: {path}")
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return {int(r["Question_Number"]): (r["Type"].strip(), r["Correct_Answer"].strip()) for r in rows}


def build_question_keys(settings: Settings, mcq_overrides: dict[int, str] | None = None) -> list[QuestionKey]:
    """Join questions, answer key and rubric notes into `QuestionKey` chunks.

    Args:
        settings: Loaded settings.
        mcq_overrides: Optional {question_no: option} replacing the official MCQ key
            (used by the benchmark to mirror the teacher's marking).
    """
    data_dir = settings.resolve(settings.paths.data_dir)
    questions = parse_questions(data_dir / settings.dataset.questions_file)
    answers = parse_answer_key(data_dir / settings.dataset.answer_key_file)
    notes_path = data_dir / "rubric_notes.yaml"
    notes = yaml.safe_load(notes_path.read_text(encoding="utf-8")) if notes_path.exists() else {}
    default_rubric = (notes or {}).get("default", "Grade against the answer key.")
    per_q = {int(k): v for k, v in ((notes or {}).get("notes") or {}).items()}

    keys: list[QuestionKey] = []
    for qno, (qtype_raw, answer) in sorted(answers.items()):
        if qno not in questions:
            raise ValueError(f"Question {qno} is in the answer key but not in the questions file")
        text, options = questions[qno]
        if qtype_raw.upper() == "MCQ":
            answer = (mcq_overrides or {}).get(qno, answer).upper()
            opt_text = options.get(answer, "")
            keys.append(QuestionKey(
                question_no=qno, qtype="mcq", question=text, options=options,
                answer_key=f"{answer}" + (f" ({opt_text})" if opt_text else ""),
                rubric=f"Award {settings.dataset.mcq_marks:g} mark only if the chosen option is {answer}; otherwise 0.",
                max_marks=settings.dataset.mcq_marks,
            ))
        else:
            rubric = default_rubric + (f"\nQuestion-specific: {per_q[qno]}" if qno in per_q else "")
            keys.append(QuestionKey(
                question_no=qno, qtype="short", question=text, answer_key=answer,
                rubric=rubric, max_marks=settings.dataset.short_marks,
            ))
    log.info("Built %d question chunks (%d MCQ, %d short)", len(keys),
             sum(k.qtype == "mcq" for k in keys), sum(k.qtype == "short" for k in keys))
    return keys


# ---------------------------------------------------------------- embedders
class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class MockEmbedder:
    """Deterministic hashed bag-of-words embedder (no downloads, CPU, for MOCK mode)."""

    name = "mock"

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        feats = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        v = [0.0] * self.dim
        for t in feats:
            h = int(hashlib.md5(t.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 8) % 2 else -1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class BgeEmbedder:
    """BAAI/bge-small-en-v1.5 via sentence-transformers (normalised embeddings)."""

    name = "bge"

    def __init__(self, model_id: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError("sentence-transformers is required in real mode: pip install -r requirements.txt") from exc
        self.model = SentenceTransformer(model_id, device="cpu")  # small model: CPU keeps the GPUs free
        log.info("Loaded embedding model %s", model_id)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode([BGE_QUERY_PREFIX + text], normalize_embeddings=True)[0].tolist()


def get_embedder(settings: Settings) -> Embedder:
    """Return the mock or real embedder depending on MOCK mode."""
    return MockEmbedder() if settings.mock_models else BgeEmbedder(settings.rag.embedding_model)


# --------------------------------------------------------------- vector store
class AnswerKeyStore:
    """Persistent ChromaDB collection of question chunks with retrieval helpers."""

    def __init__(self, settings: Settings, embedder: Embedder | None = None, chroma_dir: Path | None = None,
                 *, client: object | None = None, collection_name: str | None = None) -> None:
        import chromadb

        self.settings = settings
        self.embedder = embedder or get_embedder(settings)
        if client is None:
            path = chroma_dir or settings.resolve(settings.paths.chroma_dir)
            path.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(path))
        self.client = client
        # Suffix by embedder so mock and real vectors (different spaces) never mix.
        self.collection_name = collection_name or f"{settings.rag.collection}_{self.embedder.name}"
        self.collection = self.client.get_or_create_collection(  # type: ignore[attr-defined]
            self.collection_name, embedding_function=None, metadata={"hnsw:space": "cosine"}
        )
        self._cache: dict[int, QuestionKey] = {}

    @classmethod
    def temporary(cls, settings: Settings, keys: list[QuestionKey], embedder: Embedder | None = None) -> "AnswerKeyStore":
        """In-memory collection for ONE request (a user-supplied question paper / answer key).

        Call `close()` when done; nothing is written to disk.
        """
        import uuid

        import chromadb

        store = cls(settings, embedder, client=chromadb.EphemeralClient(),
                    collection_name=f"custom_{uuid.uuid4().hex[:12]}")
        store.ingest(keys)
        return store

    def close(self) -> None:
        """Drop a temporary collection."""
        try:
            self.client.delete_collection(self.collection_name)  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 - already gone
            pass

    # -- ingest
    def ingest(self, keys: list[QuestionKey], reset: bool = False) -> int:
        """Embed and upsert question chunks. Returns the collection size."""
        if reset:
            self.client.delete_collection(self.collection_name)
            self.collection = self.client.get_or_create_collection(
                self.collection_name, embedding_function=None, metadata={"hnsw:space": "cosine"}
            )
        docs = [k.to_document() for k in keys]
        self.collection.upsert(
            ids=[f"q{k.question_no}" for k in keys],
            documents=docs,
            embeddings=self.embedder.embed_documents([k.embedding_text() for k in keys]),
            metadatas=[{"question_no": k.question_no, "max_marks": k.max_marks, "qtype": k.qtype,
                        "key_json": k.model_dump_json()} for k in keys],
        )
        self._cache.clear()
        log.info("Upserted %d chunks into '%s'", len(keys), self.collection_name)
        return self.collection.count()

    def count(self) -> int:
        return self.collection.count()

    def ensure_ingested(self) -> None:
        """Build the collection from data/ if it is empty (first run)."""
        if self.count() == 0:
            log.info("Collection '%s' is empty - ingesting from data/", self.collection_name)
            self.ingest(build_question_keys(self.settings))

    # -- retrieval
    def all_keys(self) -> list[QuestionKey]:
        """All question chunks ordered by question number."""
        if not self._cache:
            res = self.collection.get(include=["metadatas"])
            for md in res["metadatas"] or []:
                k = QuestionKey.model_validate_json(md["key_json"])
                self._cache[k.question_no] = k
        return [self._cache[q] for q in sorted(self._cache)]

    def retrieve(self, question_no: int | None, answer_text: str = "") -> RetrievedContext | None:
        """Get the answer key + rubric for a student answer.

        1) exact metadata filter on `question_no`; 2) fallback: semantic search with the
        answer text (e.g. when the student did not write a readable question number).
        """
        if question_no is not None:
            res = self.collection.get(where={"question_no": int(question_no)}, include=["metadatas"])
            if res["metadatas"]:
                return RetrievedContext(key=QuestionKey.model_validate_json(res["metadatas"][0]["key_json"]),
                                        method="filter")
            log.warning("No chunk for question %s - falling back to semantic search", question_no)
        if not answer_text.strip():
            return None
        res = self.collection.query(query_embeddings=[self.embedder.embed_query(answer_text)],
                                    n_results=min(self.settings.rag.top_k, max(self.count(), 1)),
                                    include=["metadatas", "distances"])
        if not res["metadatas"] or not res["metadatas"][0]:
            return None
        md, dist = res["metadatas"][0][0], res["distances"][0][0]
        return RetrievedContext(key=QuestionKey.model_validate_json(md["key_json"]), method="semantic",
                                score=float(dist))

    def distance(self, question_no: int, text: str) -> float | None:
        """Cosine distance between `text` and the chunk of `question_no` (None if no such chunk)."""
        if not text.strip():
            return None
        res = self.collection.query(query_embeddings=[self.embedder.embed_query(text)], n_results=1,
                                    where={"question_no": int(question_no)}, include=["distances"])
        dists = res.get("distances") or [[]]
        return float(dists[0][0]) if dists and dists[0] else None
