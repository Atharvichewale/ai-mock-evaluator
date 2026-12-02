"""Pluggable vision-language model layer + JSON-validated generation helpers.

One interface (`VisionLanguageModel.generate`) with two backends:
- `TransformersVLM`: Qwen3-VL via Hugging Face transformers (fp16 / 4-bit, 1 or 2 GPUs).
- `MockVLM`: deterministic fake responses for laptop CPU runs and tests.

The backend is chosen by the active profile in config.yaml (or MOCK_MODELS=1), so models can
be swapped without code changes. The same model reads the handwriting AND grades.
"""

from __future__ import annotations

import hashlib
import ast
import json
import logging
import queue
import random
import re
import threading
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


class CudaFatalError(RuntimeError):
    """The CUDA context is broken (e.g. "an illegal memory access was encountered").

    After such an error every later GPU call fails too, so the sheet (and the benchmark run) must
    stop immediately; only a fresh process (Kaggle: restart the session) can use the GPU again.
    """


_FATAL_MARKERS = ("illegal memory access", "device-side assert", "unspecified launch failure",
                  "misaligned address", "an illegal instruction", "cudaerrorlaunchfailure",
                  "cuda error: unknown error", "cublas_status_execution_failed")


def is_cuda_fatal(exc: BaseException) -> bool:
    """True for CUDA errors that leave the context unusable (not for out-of-memory)."""
    if isinstance(exc, CudaFatalError):
        return True
    msg = str(exc).lower()
    if "out of memory" in msg:
        return False
    return any(m in msg for m in _FATAL_MARKERS)


CUDA_FATAL_HELP = ("The GPU's CUDA context is broken and every further GPU call would fail. Stopped this sheet. "
                   "Restart the Kaggle session (Run > Restart & clear outputs), keep model.parallel: false, and for "
                   "the exact failing kernel re-run with CUDA_LAUNCH_BLOCKING=1 (notebook cell 4: DEBUG_CUDA = True).")


class VisionLanguageModel(Protocol):
    model_id: str

    def generate(self, prompt: str, images: list[Image.Image] | None = None,
                 max_new_tokens: int = 512, meta: dict[str, Any] | None = None) -> str:
        """Return the raw text completion. `meta` is only used by the mock backend."""
        ...


# ------------------------------------------------------------------ backends
class TransformersVLM:
    """Qwen3-VL through transformers. Greedy decoding for reproducible grading.

    With `profile.devices` (e.g. ["cuda:0", "cuda:1"]) one replica is loaded per GPU. Each replica
    has its own lock, so a GPU runs exactly ONE generation at a time; the calling thread pins that
    GPU as its current CUDA device for the whole call. After every call the CUDA cache is emptied
    and the peak memory is logged. On CUDA OOM the call is retried once with smaller images.
    """

    def __init__(self, profile: ModelProfile, image_cap: int | None = None, oom_retry_scale: float = 0.6) -> None:
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise ImportError(f"Real mode needs torch + transformers ({type(exc).__name__}: {exc})") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA GPU found. Run on Kaggle (GPU T4 x2) or set MOCK_MODELS=1.")

        self.torch = torch
        self.model_id = profile.model_id
        self.oom_retry_scale = oom_retry_scale
        self.dead: str | None = None  # set after a fatal CUDA error; every later call fails fast
        base: dict[str, Any] = {"dtype": getattr(torch, profile.dtype), "attn_implementation": "sdpa"}
        if profile.max_memory:
            base["max_memory"] = {int(k) if str(k).isdigit() else k: v for k, v in profile.max_memory.items()}
        if profile.load_in_4bit:
            from transformers import BitsAndBytesConfig

            base["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        n_gpu = torch.cuda.device_count()
        devices = [d for d in (profile.devices or []) if int(d.split(":")[-1]) < n_gpu] or [profile.device_map]
        self.processor = AutoProcessor.from_pretrained(profile.model_id)
        if image_cap:  # safety net: the processor itself never makes more patches than this
            ip = getattr(self.processor, "image_processor", None)
            try:
                ip.size = {**dict(getattr(ip, "size", {}) or {}), "longest_edge": int(image_cap)}
                if hasattr(ip, "max_pixels"):
                    ip.max_pixels = int(image_cap)
                log.info("Processor image cap: %.1f MP", image_cap / 1e6)
            except Exception as exc:  # noqa: BLE001 - images are also resized before they get here
                log.warning("Could not set processor max_pixels (%s); relying on fit_image", exc)
        self.replicas: list[dict[str, Any]] = []
        for dev in devices:
            log.info("Loading %s (%s) on %s (4bit=%s) ...", profile.model_id, profile.dtype, dev, profile.load_in_4bit)
            model = AutoModelForImageTextToText.from_pretrained(profile.model_id, device_map=dev, **base).eval()
            gpu = model.device if model.device.type == "cuda" else torch.device("cuda:0")
            self.replicas.append({"model": model, "device": gpu, "lock": threading.Lock()})
        self.parallelism = len(self.replicas)
        self._free: queue.Queue = queue.Queue()
        for i in range(self.parallelism):
            self._free.put(i)
        log.info("Model ready: %d replica(s) on %s. Weights: %s", self.parallelism,
                 [str(r["device"]) for r in self.replicas],
                 ", ".join(f"cuda:{i} {torch.cuda.memory_allocated(i) / 2**30:.1f} GiB" for i in range(n_gpu)))

    def _run(self, replica: dict[str, Any], prompt: str, images: list[Image.Image],
             max_new_tokens: int) -> str:
        content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in images]
        content.append({"type": "text", "text": prompt})
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to(replica["device"])
        with self.torch.inference_mode():
            out = replica["model"].generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new_tokens = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0]

    def _empty_cache(self) -> None:
        try:
            self.torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - after a fatal CUDA error even this can fail
            pass

    def generate(self, prompt: str, images: list[Image.Image] | None = None,
                 max_new_tokens: int = 512, meta: dict[str, Any] | None = None) -> str:
        torch = self.torch
        if self.dead:  # do NOT touch a broken CUDA context again
            raise CudaFatalError(f"{self.dead}. {CUDA_FATAL_HELP}")
        images = list(images or [])
        idx = self._free.get()  # blocks until a GPU replica is free
        replica = self.replicas[idx]
        dev = replica["device"]
        what = f"{(meta or {}).get('task', '?')} page={(meta or {}).get('page', '-')}"
        try:
            with replica["lock"], torch.cuda.device(dev):  # one generation per GPU, pinned to that GPU
                for attempt in range(2):
                    torch.cuda.reset_peak_memory_stats(dev)
                    pixels = sum(im.width * im.height for im in images)
                    try:
                        text = self._run(replica, prompt, images, max_new_tokens)
                        log.info("GPU %s %s: %.2f MP, peak %.2f GiB", dev, what, pixels / 1e6,
                                 torch.cuda.max_memory_allocated(dev) / 2**30)
                        self._empty_cache()
                        return text
                    except torch.cuda.OutOfMemoryError:
                        peak = torch.cuda.max_memory_allocated(dev) / 2**30
                        self._empty_cache()
                        if attempt == 1 or not images:
                            log.error("GPU %s %s: CUDA OOM at %.2f MP (peak %.2f GiB) - giving up", dev, what,
                                      pixels / 1e6, peak)
                            raise
                        images = [fit_image(im, int(im.width * im.height * self.oom_retry_scale)) for im in images]
                        log.warning("GPU %s %s: CUDA OOM at %.2f MP (peak %.2f GiB) - retrying at %.2f MP",
                                    dev, what, pixels / 1e6, peak, sum(i.width * i.height for i in images) / 1e6)
                    except Exception as exc:
                        if is_cuda_fatal(exc):
                            self.dead = f"CUDA failure on {dev} during {what}: {type(exc).__name__}: {str(exc)[:200]}"
                            log.critical("%s. %s", self.dead, CUDA_FATAL_HELP)
                            raise CudaFatalError(f"{self.dead}. {CUDA_FATAL_HELP}") from exc
                        raise
        finally:
            self._free.put(idx)
        raise RuntimeError("unreachable")


class MockVLM:
    """Fake model with realistic outputs; dispatches on `meta['task']`."""

    model_id = "mock"

    def __init__(self, parallelism: int = 1) -> None:
        self.parallelism = parallelism  # 2 mimics model.parallel: true (2 GPU replicas, threaded)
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
        elif task == "grade_batch":
            payload = {"results": [{"question_no": it["question_no"], **(mock_grade(it))} for it in meta.get("items", [])]}
        elif task == "read_mcq":
            payload = {"answers": self._read_mcq(meta)}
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

    def _read_mcq(self, meta: dict[str, Any]) -> dict[str, str]:
        """Fake MCQ-crop reading: the letters of the page transcription (tile 0 answers all)."""
        if meta.get("tile", 0) != 0:
            return {}
        numbers = set(meta.get("numbers") or [])
        answers = self._transcribe({**meta, "task": "transcribe"})
        return {str(a["question_no"]): a["answer"].strip()[:1].upper() for a in answers
                if a.get("question_no") in numbers and a.get("answer")}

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


def map_tasks(fn, items: list, model: Any) -> list:  # noqa: ANN001
    """Apply `fn` to every item: sequentially in THIS thread when the model has one replica
    (default, stable), or in a thread pool with one worker per GPU replica (model.parallel: true)."""
    workers = max(1, getattr(model, "parallelism", 1))
    if workers == 1 or len(items) <= 1:
        return [fn(x) for x in items]
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))


# ----------------------------------------------------------------- factory
@lru_cache(maxsize=2)
def _load_model(profile_json: str, image_cap: int, oom_retry_scale: float, parallel: bool = False) -> VisionLanguageModel:
    profile = ModelProfile.model_validate_json(profile_json)
    if profile.backend == "mock":
        return MockVLM(parallelism=2 if parallel else 1)
    return TransformersVLM(profile, image_cap=image_cap, oom_retry_scale=oom_retry_scale)


def get_model(settings: Settings) -> VisionLanguageModel:
    """Return the (cached) model for the active profile."""
    g = settings.generation
    return _load_model(settings.active_profile.model_dump_json(), max(g.page_max_pixels, g.mcq_max_pixels),
                       g.oom_retry_scale, settings.model.parallel)


def load_prompt(settings: Settings, name: str) -> str:
    """Read a prompt template from prompts/<name>.txt."""
    path = settings.resolve(settings.paths.prompts_dir) / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path.read_text(encoding="utf-8")


# ------------------------------------------------------ JSON + validation
_SMART = str.maketrans({"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'"})


def _balanced_candidate(text: str) -> str:
    """Return the first {...} block; if it is truncated, close open strings/brackets.

    Raw newlines inside strings are escaped on the way (a common model mistake).
    """
    start = text.find("{")
    if start == -1:
        raise ValueError("no JSON object found in model output")
    out: list[str] = []
    stack: list[str] = []
    in_str = esc = False
    for ch in text[start:]:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            elif ch == "\n":
                out.append("\\n")
                continue
            out.append(ch)
            continue
        out.append(ch)
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if stack:
                stack.pop()
            if not stack:
                return "".join(out)
    # Truncated (e.g. max_new_tokens reached): close what is open.
    if in_str:
        out.append('"')
    candidate = re.sub(r",\s*$", "", "".join(out).rstrip())
    candidate = re.sub(r'"[^"]*"\s*:\s*$', "", candidate).rstrip().rstrip(",")  # dangling "key":
    return candidate + "".join(reversed(stack))


def extract_json(text: str) -> Any:
    """Pull the first JSON object out of a model response, repairing common problems.

    Handles <think> blocks, code fences, prose around the JSON, smart quotes, trailing commas,
    Python literals (True/False/None, single quotes), raw newlines in strings and truncated output.

    Raises:
        ValueError: if no object can be recovered.
    """
    text = re.sub(r"<think>.*?(</think>|$)", "", text, flags=re.DOTALL)
    if m := re.search(r"```(?:json)?\s*(.*?)(```|$)", text, flags=re.DOTALL):
        text = m.group(1)
    candidate = _balanced_candidate(text.translate(_SMART))
    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)  # trailing commas
    try:
        return json.loads(candidate)
    except json.JSONDecodeError as exc:
        pyish = re.sub(r"\btrue\b", "True", re.sub(r"\bfalse\b", "False", re.sub(r"\bnull\b", "None", candidate)))
        try:
            value = ast.literal_eval(pyish)  # single-quoted / Python-style dicts
        except (ValueError, SyntaxError):
            raise ValueError(f"unparseable JSON ({exc.msg} at char {exc.pos})") from exc
        if not isinstance(value, dict):
            raise ValueError("model output is not a JSON object") from exc
        return value


def generate_json(model: VisionLanguageModel, prompt: str, schema: type[T], *,
                  images: list[Image.Image] | None = None, max_new_tokens: int = 512, retries: int = 2,
                  validate: Callable[[T], T] | None = None, meta: dict[str, Any] | None = None,
                  trace: list[dict[str, Any]] | None = None) -> T:
    """Generate, parse (leniently) and validate JSON; retry up to `retries` times with feedback.

    Every raw output is logged when invalid and appended to `trace` (if given) for debugging.

    Raises:
        InvalidModelOutput: if every attempt fails (the message contains the last raw output).
    """
    current, last_err, raw = prompt, "", ""
    task = (meta or {}).get("task", "?")
    for attempt in range(retries + 1):
        raw = model.generate(current, images=images, max_new_tokens=max_new_tokens,
                             meta={**(meta or {}), "attempt": attempt})
        try:
            obj = schema.model_validate(extract_json(raw))
            obj = validate(obj) if validate else obj
            if trace is not None:
                trace.append({"task": task, "attempt": attempt, "ok": True, "raw": raw[:4000]})
            return obj
        except (ValueError, ValidationError) as exc:
            last_err = str(exc).splitlines()[0][:300]
            log.warning("Invalid %s output (attempt %d/%d): %s | raw: %r", task, attempt + 1, retries + 1,
                        last_err, raw[:600])
            if trace is not None:
                trace.append({"task": task, "attempt": attempt, "ok": False, "error": last_err, "raw": raw[:4000]})
            current = (f"{prompt}\n\nYour previous answer was invalid: {last_err}\n"
                       "Return ONLY one valid JSON object that follows the required format exactly, nothing else.")
    raise InvalidModelOutput(f"{task}: output still invalid after {retries + 1} attempts: {last_err}. "
                             f"Last raw output: {raw[:300]!r}")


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
                    custom: bool = False, source: str | None = None,
                    trace: list[dict[str, Any]] | None = None) -> PageTranscription:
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
        images=[fit_image(image, settings.generation.page_max_pixels)],
        max_new_tokens=settings.generation.transcribe_max_new_tokens,
        retries=settings.generation.max_retries,
        meta={"task": "transcribe", "sheet": sheet, "page": page, "keys": keys or {}, "custom": custom,
              "source": source},
        trace=trace,
    )
    log.info("Page %d: transcribed %d answer(s)", page, len(result.answers))
    return result
