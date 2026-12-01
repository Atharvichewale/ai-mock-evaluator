"""Pluggable vision-language model layer + JSON-validated generation helpers.

One interface (`VisionLanguageModel.generate`) with two backends:
- `TransformersVLM`: Qwen3-VL via Hugging Face transformers (fp16 / 4-bit, 1 or 2 GPUs).
- `MockVLM`: deterministic fake responses for laptop CPU runs and tests.

The backend is chosen by the active profile in config.yaml (or MOCK_MODELS=1), so models can
be swapped without code changes. The same model reads the handwriting AND grades.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Protocol, TypeVar

from PIL import Image
from pydantic import BaseModel, ValidationError

from src.config import ModelProfile, Settings
from src.schemas import PageTranscription

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)
MOCK_DATA = Path(__file__).parent / "mock_data" / "sample_transcriptions.json"


class InvalidModelOutput(RuntimeError):
    """Raised when the model keeps returning output that fails JSON/schema validation."""


class VisionLanguageModel(Protocol):
    model_id: str

    def generate(self, prompt: str, images: list[Image.Image] | None = None,
                 max_new_tokens: int = 512, meta: dict[str, Any] | None = None) -> str:
        """Return the raw text completion. `meta` is only used by the mock backend."""
        ...


# ------------------------------------------------------------------ backends
class TransformersVLM:
    """Qwen3-VL through transformers. Greedy decoding for reproducible grading."""

    def __init__(self, profile: ModelProfile) -> None:
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise ImportError("Real mode needs torch + transformers (pip install -r requirements.txt)") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA GPU found. Run on Kaggle (GPU T4 x2) or set MOCK_MODELS=1.")

        self.torch = torch
        self.model_id = profile.model_id
        kwargs: dict[str, Any] = {
            "dtype": getattr(torch, profile.dtype),
            "device_map": profile.device_map,
            "attn_implementation": "sdpa",
        }
        if profile.max_memory:
            kwargs["max_memory"] = {int(k) if str(k).isdigit() else k: v for k, v in profile.max_memory.items()}
        if profile.load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
            )
        log.info("Loading %s (%s, device_map=%s, 4bit=%s) ...", profile.model_id, profile.dtype,
                 profile.device_map, profile.load_in_4bit)
        self.processor = AutoProcessor.from_pretrained(profile.model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(profile.model_id, **kwargs).eval()
        log.info("Model loaded. GPU memory: %s", ", ".join(
            f"cuda:{i} {torch.cuda.memory_allocated(i) / 2**30:.1f} GiB" for i in range(torch.cuda.device_count())))

    def generate(self, prompt: str, images: list[Image.Image] | None = None,
                 max_new_tokens: int = 512, meta: dict[str, Any] | None = None) -> str:
        content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in images or []]
        content.append({"type": "text", "text": prompt})
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new_tokens = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0]


class MockVLM:
    """Fake model with realistic outputs; dispatches on `meta['task']`."""

    model_id = "mock"

    def __init__(self) -> None:
        data = json.loads(MOCK_DATA.read_text(encoding="utf-8"))
        self.fixtures: dict[str, dict[str, list[dict[str, Any]]]] = {k: v for k, v in data.items() if not k.startswith("_")}

    def generate(self, prompt: str, images: list[Image.Image] | None = None,
                 max_new_tokens: int = 512, meta: dict[str, Any] | None = None) -> str:
        meta = meta or {}
        task = meta.get("task")
        if task == "transcribe":
            payload: dict[str, Any] = {"answers": self._transcribe(meta)}
        elif task == "grade":
            payload = mock_grade(meta)
        elif task == "overall":
            payload = mock_overall(meta)
        elif task == "teacher_marks":  # reading marks off a corrected sheet (benchmark fallback)
            rng = random.Random(_seed(meta.get("sheet"), meta.get("page"), "marks"))
            qs = rng.sample(range(21, 36), 5)
            payload = {"marks": [{"question_no": q, "marks": rng.choice([0, 1, 1.5, 2])} for q in qs],
                       "total": rng.randint(15, 40) if meta.get("page") == 0 else None}
        else:
            raise ValueError(f"MockVLM: unknown task {task!r}")
        # Wrap in a code fence like real chat models often do (exercises JSON extraction).
        return "```json\n" + json.dumps(payload, ensure_ascii=False) + "\n```"

    def _transcribe(self, meta: dict[str, Any]) -> list[dict[str, Any]]:
        """Fake transcription, in priority order:
        1) a sidecar file `<sheet file>.mock.json` ({"<page>": [answers]}) next to the uploaded file,
        2) the built-in fixtures for the two sample sheets,
        3) synthetic answers (built from the custom key if one was given).
        """
        sheet, page = str(meta.get("sheet", "")), int(meta.get("page", 0))
        source = meta.get("source")
        if source and (side := Path(str(source) + ".mock.json")).exists():
            return json.loads(side.read_text(encoding="utf-8")).get(str(page), [])
        if sheet in self.fixtures:
            return self.fixtures[sheet].get(str(page), [])
        if meta.get("custom"):
            return synthetic_custom_page(sheet, page, meta.get("keys") or {})
        return synthetic_page(sheet, page, meta.get("keys") or {})


def _seed(*parts: Any) -> int:
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def synthetic_page(sheet: str, page: int, keys: dict[int, str]) -> list[dict[str, Any]]:
    """Plausible fake answers for sheets without a fixture (deterministic per sheet/page)."""
    rng = random.Random(_seed(sheet, page))
    if page == 0:
        out = [{"question_no": q, "answer": rng.choice("ABCD")} for q in range(1, 21)]
        return out + [{"question_no": 21, "answer": "Supervised learning means the model learns from labeled data."}]
    short = [q for q in range(22, 36) if (q - 22) % 3 == (page - 1) % 3]
    out = []
    for q in short:
        words = (keys.get(q) or "I am not sure about this answer").split()
        keep = max(3, int(len(words) * rng.uniform(0.3, 1.0)))
        out.append({"question_no": q, "answer": " ".join(words[:keep]).lower()})
    return out


def synthetic_custom_page(sheet: str, page: int, keys: dict[int, str]) -> list[dict[str, Any]]:
    """Fake answers for a user-supplied answer key: page 1 answers every question, partially."""
    if page != 0:
        return []
    rng = random.Random(_seed(sheet, "custom"))
    out = []
    for q, key in sorted(keys.items()):
        if len(key.strip()) == 1:  # MCQ letter
            out.append({"question_no": q, "answer": rng.choice([key.strip().upper(), "A", "B", "C", "D"])})
            continue
        words = (key or "I think the answer is something about this topic").split()
        out.append({"question_no": q, "answer": " ".join(words[: max(3, int(len(words) * rng.uniform(0.4, 1.0)))])})
    return out


# ----------------------------------------------------------- mock grading
_STOP = set("the a an and or of to in is are be by for with on as it its that this into from which can will was "
            "were their there but not any two three one e.g eg".split())


def _keywords(text: str) -> set[str]:
    return {w[:6] for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 3 and w not in _STOP}


def mock_grade(meta: dict[str, Any]) -> dict[str, Any]:
    """Keyword-overlap grading that produces schema-valid, realistic feedback."""
    answer, key, max_marks = str(meta.get("answer", "")), str(meta.get("key", "")), float(meta.get("max_marks", 2))
    if meta.get("no_key"):  # no answer key: fake "own knowledge" grade from answer length
        words = len(answer.split())
        marks = 0.0 if words == 0 else min(max_marks, round(max_marks * min(1.0, words / 25) * 2) / 2) or 0.5
        status = "correct" if marks >= max_marks else "wrong" if marks == 0 else "partially correct"
        return {"status": status, "marks_awarded": marks,
                "summary": "Graded from general subject knowledge (no answer key was provided).",
                "teacher_comment": "Add more detail and a concrete example to strengthen your answer.",
                "mistakes": [] if status == "correct" else [
                    {"mistake": "Answer lacks detail", "correction": "Explain the key idea fully with an example."}]}
    kw = _keywords(key)
    hit = kw & _keywords(answer)
    recall = len(hit) / len(kw) if kw else 0.0
    marks = 0.0 if not answer.strip() else min(max_marks, round(max_marks * min(1.0, recall * 1.8) * 2) / 2)
    status = "correct" if marks >= max_marks else "wrong" if marks == 0 else "partially correct"
    full_words = {w[:6]: w for w in re.findall(r"[a-z]+", key.lower())}
    missing = [full_words.get(k, k) for k in sorted(kw - hit)][:3]
    mistakes = [] if status == "correct" else [{
        "mistake": "Answer is missing key points" if answer.strip() else "Question not attempted",
        "correction": f"Expected: {key}",
    }]
    summary = {
        "correct": "The answer covers the key idea of the answer key clearly.",
        "partially correct": f"The answer is on the right track but misses some key points ({', '.join(missing) or 'detail'}).",
        "wrong": "The answer does not match the expected key points." if answer.strip() else "Not attempted.",
    }[status]
    comment = {
        "correct": "Well done. Keep answers this precise.",
        "partially correct": "Good start. Add the missing key terms and one concrete example to get full marks.",
        "wrong": "Revise this topic and practise writing a one-line definition followed by an example.",
    }[status]
    return {"status": status, "marks_awarded": marks, "summary": summary,
            "teacher_comment": comment, "mistakes": mistakes}


def mock_overall(meta: dict[str, Any]) -> dict[str, Any]:
    total, max_total = float(meta.get("total", 0)), float(meta.get("max_total", 1)) or 1.0
    pct = 100 * total / max_total
    weak = meta.get("weak_questions") or []
    level = ("an excellent" if pct >= 80 else "a good" if pct >= 60 else "an average" if pct >= 40 else "a weak")
    return {
        "overall_summary": f"The student scored {total:g}/{max_total:g} ({pct:.0f}%), {level} result overall.",
        "overall_comment": "Focus on revising: " + ", ".join(f"Q{q}" for q in weak[:6]) + ". Write precise definitions "
        "with the key technical terms and add a short example." if weak else "Great work - keep it up.",
    }


# ----------------------------------------------------------------- factory
@lru_cache(maxsize=2)
def _load_model(profile_json: str) -> VisionLanguageModel:
    profile = ModelProfile.model_validate_json(profile_json)
    if profile.backend == "mock":
        return MockVLM()
    return TransformersVLM(profile)


def get_model(settings: Settings) -> VisionLanguageModel:
    """Return the (cached) model for the active profile."""
    return _load_model(settings.active_profile.model_dump_json())


def load_prompt(settings: Settings, name: str) -> str:
    """Read a prompt template from prompts/<name>.txt."""
    path = settings.resolve(settings.paths.prompts_dir) / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path.read_text(encoding="utf-8")


# ------------------------------------------------------ JSON + validation
def extract_json(text: str) -> Any:
    """Pull the first JSON object out of a model response (handles fences / <think> blocks)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if m := re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL):
        text = m.group(1)
    start = text.find("{")
    if start == -1:
        raise ValueError("no JSON object found in model output")
    depth, in_str, esc = 0, False, False
    for i, ch in enumerate(text[start:], start):
        if in_str:
            esc = (ch == "\\") and not esc
            if ch == '"' and not esc:
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : i + 1])
    raise ValueError("unterminated JSON object in model output")


def generate_json(model: VisionLanguageModel, prompt: str, schema: type[T], *,
                  images: list[Image.Image] | None = None, max_new_tokens: int = 512, retries: int = 2,
                  validate: Callable[[T], T] | None = None, meta: dict[str, Any] | None = None) -> T:
    """Generate, parse and validate JSON; on failure retry up to `retries` times with feedback.

    Raises:
        InvalidModelOutput: if every attempt fails.
    """
    current, last_err = prompt, ""
    for attempt in range(retries + 1):
        raw = model.generate(current, images=images, max_new_tokens=max_new_tokens,
                             meta={**(meta or {}), "attempt": attempt})
        try:
            obj = schema.model_validate(extract_json(raw))
            return validate(obj) if validate else obj
        except (ValueError, ValidationError, json.JSONDecodeError) as exc:
            last_err = str(exc).splitlines()[0][:300]
            log.warning("Invalid model output (attempt %d/%d): %s", attempt + 1, retries + 1, last_err)
            current = (f"{prompt}\n\nYour previous answer was invalid: {last_err}\n"
                       "Return ONLY one valid JSON object that follows the required format exactly.")
    raise InvalidModelOutput(f"Model output still invalid after {retries + 1} attempts: {last_err}")


# --------------------------------------------------------------- reading
def fit_image(image: Image.Image, max_pixels: int) -> Image.Image:
    """Downscale so width*height <= max_pixels (keeps aspect ratio)."""
    w, h = image.size
    if w * h <= max_pixels:
        return image
    scale = (max_pixels / (w * h)) ** 0.5
    return image.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)


def transcribe_page(model: VisionLanguageModel, image: Image.Image, settings: Settings, *,
                    sheet: str = "", page: int = 0, keys: dict[int, str] | None = None,
                    custom: bool = False, source: str | None = None) -> PageTranscription:
    """Transcribe one page into per-question answers (strict JSON, retried). Works for any subject.

    Args:
        keys: {question_no: answer key} of the active key set (used for the exam hint / mock).
        custom: True when the teacher supplied the question paper (the hint lists its numbers).
        source: path of the uploaded file (mock sidecar lookup only).
    """
    hint = ""
    if custom and keys:
        hint = f" The question paper has question number(s): {', '.join(map(str, sorted(keys)))}."
    prompt = load_prompt(settings, "transcribe").format(exam_hint=hint)
    result = generate_json(
        model, prompt, PageTranscription,
        images=[fit_image(image, settings.generation.max_image_pixels)],
        max_new_tokens=settings.generation.transcribe_max_new_tokens,
        retries=settings.generation.max_retries,
        meta={"task": "transcribe", "sheet": sheet, "page": page, "keys": keys or {}, "custom": custom,
              "source": source},
    )
    log.info("Page %d: transcribed %d answer(s)", page, len(result.answers))
    return result
