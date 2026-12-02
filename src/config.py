"""Configuration loading and logging setup.

`config.yaml` is the single source of truth. A few environment variables override it
so the same code runs on a laptop (MOCK_MODELS=1) and on Kaggle without edits.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT_DIR / "config.yaml"


class PathsConfig(BaseModel):
    data_dir: Path = Path("data")
    pdf_dir: Path = Path("data")
    samples_dir: Path = Path("data/samples")
    chroma_dir: Path = Path("chroma_db")
    results_dir: Path = Path("results")
    prompts_dir: Path = Path("prompts")


class DatasetConfig(BaseModel):
    questions_file: str = "Question.txt"
    answer_key_file: str = "answerkey.txt"
    teacher_marks_file: str = "teacher_marks.csv"
    mcq_count: int = 20
    mcq_marks: float = 1.0
    short_marks: float = 2.0


class PdfConfig(BaseModel):
    max_side: int = 2339


class PreprocessConfig(BaseModel):
    deskew: bool = True
    denoise: bool = True
    contrast: bool = True
    blank_page_ink_ratio: float = 0.0015
    perspective: bool = True        # flatten phone photos (page-edge detection + warp)
    shadow_removal: bool = True     # only applied when lighting is uneven
    shadow_threshold: float = 0.25  # background brightness spread that triggers shadow removal
    rotation: bool = True           # fix sideways / upside-down pages


class RagConfig(BaseModel):
    collection: str = "answer_keys"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    top_k: int = 3
    # Max cosine distance between an answer and the numbered built-in key for the sheet to count
    # as the built-in exam (per embedder: bge is calibrated, mock is a hashed bag-of-words).
    match_max_distance: dict[str, float] = Field(default_factory=lambda: {"bge": 0.38, "mock": 0.85})


class OcrConfig(BaseModel):
    backend: Literal["paddle", "none"] = "paddle"
    lang: str = "en"
    orientation_classifier: bool = True
    det_model: str | None = "PP-OCRv5_mobile_det"  # None = PaddleOCR default (server, slower)
    rec_model: str | None = None                    # None = en_PP-OCRv5_mobile_rec for English
    whiten_above: int | None = 215                  # grey level above which pixels are set to white before OCR  # PaddleOCR page-orientation model (0/90/180/270) in real mode


class FallbackConfig(BaseModel):
    """Grading without an answer key (model's own knowledge, flagged as lower confidence)."""

    enabled: bool = True
    default_max_marks: float = 5.0  # used when neither the user nor the sheet gives max marks


class ModelProfile(BaseModel):
    backend: Literal["transformers", "mock"] = "transformers"
    model_id: str = "Qwen/Qwen3-VL-4B-Instruct"
    dtype: Literal["float16", "float32"] = "float16"
    device_map: str = "cuda:0"
    max_memory: dict[str, str] | None = None
    load_in_4bit: bool = False
    devices: list[str] | None = None  # one replica per device, e.g. ["cuda:0", "cuda:1"] (parallel calls)


class ModelConfig(BaseModel):
    profile: str = "qwen3vl-4b"
    # False (default, stable): ONE replica on the profile's device_map, pages processed sequentially.
    # True: one replica per entry in the profile's `devices` (e.g. both T4s), pages/batches in threads.
    parallel: bool = False
    profiles: dict[str, ModelProfile] = Field(default_factory=dict)


class GenerationConfig(BaseModel):
    page_max_pixels: int = 1_400_000        # full page sent to the VLM (3.9 MP caused CUDA OOM on a T4)
    mcq_max_pixels: int = 2_000_000         # cropped MCQ tiles: small region, so letters stay large
    oom_retry_scale: float = 0.6            # on CUDA OOM: retry once with images at 60% of the pixels
    transcribe_max_new_tokens: int = 1024
    grade_max_new_tokens: int = 300         # single-question grading (fallback)
    grade_tokens_per_item: int = 110        # batch grading budget per answer
    grade_batch_size: int = 8               # short answers per grading call
    overall_max_new_tokens: int = 160
    max_retries: int = 2


class McqConfig(BaseModel):
    """Dedicated multiple-choice reading (see src/mcq.py)."""

    enabled: bool = True
    strategy: Literal["priority", "vote"] = "vote"  # vote = majority; ties -> first source in `sources`
    sources: list[str] = Field(default_factory=lambda: ["ocr", "page"])  # "crop" disabled: 0% + CUDA crash (run #3)
    max_new_tokens: int = 220
    tile_height: int = 900


class AppConfig(BaseModel):
    share: bool = True
    server_port: int = 7860


class Settings(BaseModel):
    """Root settings object (validated contents of config.yaml + env overrides)."""

    mock_models: bool = False
    paths: PathsConfig = Field(default_factory=PathsConfig)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    pdf: PdfConfig = Field(default_factory=PdfConfig)
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    rag: RagConfig = Field(default_factory=RagConfig)
    ocr: OcrConfig = Field(default_factory=OcrConfig)
    fallback: FallbackConfig = Field(default_factory=FallbackConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    mcq: McqConfig = Field(default_factory=McqConfig)
    app: AppConfig = Field(default_factory=AppConfig)

    @property
    def active_profile(self) -> ModelProfile:
        """The model profile in use. MOCK mode always returns the mock profile."""
        if self.mock_models:
            return ModelProfile(backend="mock", model_id="mock")
        try:
            profile = self.model.profiles[self.model.profile]
        except KeyError as exc:
            raise ValueError(
                f"Model profile '{self.model.profile}' not found in config.yaml. "
                f"Available: {sorted(self.model.profiles)}"
            ) from exc
        if not self.model.parallel and profile.devices:
            return profile.model_copy(update={"devices": None})  # single replica on device_map
        return profile

    def resolve(self, path: Path) -> Path:
        """Resolve a config path relative to the project root."""
        return path if path.is_absolute() else ROOT_DIR / path


def _env_flag(name: str) -> bool | None:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return None
    return value.strip().lower() in {"1", "true", "yes", "on"}


def load_settings(config_path: Path | str | None = None) -> Settings:
    """Load config.yaml, apply environment overrides and validate.

    Args:
        config_path: Optional path to a YAML file (defaults to the repo's config.yaml).

    Returns:
        A validated `Settings` object.
    """
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT_DIR / ".env", override=False)
    except ImportError:  # python-dotenv is optional
        pass

    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    settings = Settings.model_validate(raw)

    mock = _env_flag("MOCK_MODELS")
    if mock is not None:
        settings.mock_models = mock
    if profile := os.getenv("MODEL_PROFILE"):
        settings.model.profile = profile.strip()
    if pdf_dir := os.getenv("DATA_PDF_DIR"):
        settings.paths.pdf_dir = Path(pdf_dir.strip())
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide cached settings."""
    return load_settings()


def setup_logging(level: str | None = None) -> None:
    """Configure root logging once (level from arg, LOG_LEVEL env, or INFO)."""
    lvl = (level or os.getenv("LOG_LEVEL") or "INFO").upper()
    logging.basicConfig(
        level=lvl,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
    for noisy in ("httpx", "urllib3", "chromadb", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
