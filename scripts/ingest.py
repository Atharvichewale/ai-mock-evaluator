"""Build the ChromaDB answer-key collection from data/.

Usage:
    python scripts/ingest.py            # upsert
    python scripts/ingest.py --reset    # drop and rebuild
    MOCK_MODELS=1 python scripts/ingest.py   # hashed embeddings, no download
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import get_settings, setup_logging  # noqa: E402
from src.rag import AnswerKeyStore, build_question_keys  # noqa: E402

log = logging.getLogger("ingest")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest questions + answer key into ChromaDB.")
    parser.add_argument("--reset", action="store_true", help="Delete and rebuild the collection")
    args = parser.parse_args()

    setup_logging()
    settings = get_settings()
    keys = build_question_keys(settings)
    store = AnswerKeyStore(settings)
    n = store.ingest(keys, reset=args.reset)
    log.info("Collection '%s' now holds %d chunks at %s", store.collection_name, n,
             settings.resolve(settings.paths.chroma_dir))

    # Smoke test: one filtered and one semantic lookup.
    hit = store.retrieve(22)
    log.info("Filter lookup Q22 -> key: %s", hit.key.answer_key if hit else None)
    hit = store.retrieve(None, "the model memorised the training data and does not generalise")
    log.info("Semantic lookup -> Q%s (%s, distance=%.3f)", hit.key.question_no if hit else None,
             hit.method if hit else "-", hit.score if hit and hit.score is not None else float("nan"))


if __name__ == "__main__":
    main()
