"""Gradio web app: answer images + test context -> grades, feedback and annotated pages.

Flow: upload the student's answer sheet (images / PDF) and give the test context (questions,
answer key / model answer, max marks - typed or uploaded as .txt/.pdf). The context is indexed in a
temporary vector collection (RAG), every answer is graded against it, and the app returns a summary,
a teacher comment and the annotated sheet. The built-in Data Science exam is only a demo/benchmark.

Run:
    python app.py              # public share link (config: app.share)
    python app.py --no-share   # local only
    MOCK_MODELS=1 python app.py   # laptop demo without models
"""

from __future__ import annotations

import argparse
import logging
import shutil
import tempfile
from pathlib import Path

import gradio as gr
import pandas as pd

from src.config import get_settings, setup_logging
from src.custom_key import CustomKeyError, build_custom_keys, read_context_file, split_questions_and_key
from src.pipeline import Evaluator
from src.preprocess import IMAGE_EXTS
from src.schemas import NO_KEY_LABEL, SheetReport
from src.vlm import CudaFatalError

log = logging.getLogger("app")

STATUS_ICON = {"correct": "✅ correct", "partially correct": "🟠 partially correct", "wrong": "❌ wrong",
               "needs review": "⏳ needs review"}
KEY_SOURCE = {"dataset": "built-in demo key", "custom": "your answer key", "model_knowledge": f"⚠️ {NO_KEY_LABEL}"}
MODE_TEXT = {"dataset": "the built-in demo exam (Data Science dataset)",
             "custom": "your questions / answer key (indexed for this request, RAG)",
             "open": "⚠️ no answer key given – answers graded from the model's own knowledge (lower confidence)"}
SHEET_TYPES = [".pdf", *sorted(IMAGE_EXTS)]
CONTEXT_TYPES = [".txt", ".md", ".pdf"]
_evaluator: Evaluator | None = None


def get_evaluator() -> Evaluator:
    """Create the evaluator once (loads models)."""
    global _evaluator
    if _evaluator is None:
        _evaluator = Evaluator()
    return _evaluator


# ------------------------------------------------------------------ results
def report_table(report: SheetReport) -> pd.DataFrame:
    rows = [{
        "Q": r.question_no,
        "Type": r.qtype.upper(),
        "Student answer": r.student_answer or "-",
        "Status": STATUS_ICON[r.status],
        "Key source": KEY_SOURCE[r.key_source],
        "Marks": "pending" if r.needs_review else f"{r.marks_awarded:g}/{r.max_marks:g}",
        "Summary": r.summary,
        "Teacher comment": r.teacher_comment,
        "Mistakes → corrections": "\n".join(f"• {m.mistake} → {m.correction}" for m in r.mistakes) or "-",
    } for r in report.questions]
    return pd.DataFrame(rows)


def score_markdown(report: SheetReport) -> str:
    mcq = [q for q in report.questions if q.qtype == "mcq"]
    short = [q for q in report.questions if q.qtype == "short"]
    counts = {k: sum(q.status == k for q in report.questions) for k in STATUS_ICON}
    parts = [f"## {report.sheet_name}: **{report.score_text}** ({report.percentage:.0f}%)"]
    split = []
    if mcq:
        split.append(f"MCQ **{sum(q.marks_awarded for q in mcq):g}/{sum(q.max_marks for q in mcq):g}**")
    if short:
        split.append(f"Written answers **{sum(q.marks_awarded for q in short):g}/{sum(q.max_marks for q in short):g}**")
    split.append(f"✅ {counts['correct']}  🟠 {counts['partially correct']}  ❌ {counts['wrong']}  "
                 f"⏳ {counts['needs review']}")
    split.append(f"{report.seconds:.1f}s · model `{report.model_id}`")
    parts.append(" · ".join(split))
    parts.append(f"**Graded against:** {MODE_TEXT[report.key_mode]}")
    parts += [f"⚠️ {w}" for w in report.warnings]
    return "\n\n".join(parts)


# ---------------------------------------------------------------- callbacks
def load_question_file(path: str | None, current_key: str) -> tuple[str, str]:
    """Fill the Questions box from an uploaded file (and the key box if the file has an 'Answer key:' part)."""
    if not path:
        return gr.update(), gr.update()
    try:
        questions, key = split_questions_and_key(read_context_file(path))
    except CustomKeyError as exc:
        raise gr.Error(str(exc)) from exc
    if key and current_key.strip():
        gr.Info("The file also contains an answer key; it replaced the text in the Answer key box.")
    return questions, (key or gr.update())


def load_key_file(path: str | None) -> str:
    if not path:
        return gr.update()
    try:
        return read_context_file(path)
    except CustomKeyError as exc:
        raise gr.Error(str(exc)) from exc


def evaluate(files: list[str] | str | None, questions: str = "", answer_key: str = "", max_marks: str = "",
             use_demo: bool = False, progress: gr.Progress = gr.Progress()) -> tuple:
    """Gradio callback: grade the uploaded sheet against the given context."""
    paths = [files] if isinstance(files, str) else list(files or [])
    if not paths:
        raise gr.Error("Upload the student's answer sheet (one or more images, or a PDF) first.")
    progress(0.05, desc="Loading models")
    ev = get_evaluator()
    custom, default_marks = None, None
    if not use_demo:
        try:
            custom = build_custom_keys(questions, answer_key, max_marks,
                                       ev.settings.fallback.default_max_marks) or None
            if not custom and max_marks.strip():
                default_marks = float(max_marks)
        except (CustomKeyError, ValueError) as exc:
            raise gr.Error(f"Test context: {exc}") from exc
        if not custom:
            gr.Warning(f"No questions / answer key given: answers will be graded from the model's own knowledge "
                       f"({NO_KEY_LABEL}).")
    progress(0.2, desc="Reading and grading (about 1-3 minutes per sheet on a T4)")
    out_dir = Path(tempfile.mkdtemp(prefix="evaluation_"))
    try:
        report = ev.evaluate(paths, sheet_name=Path(paths[0]).stem, out_dir=out_dir, custom_keys=custom,
                             default_max_marks=default_marks, mode="dataset" if use_demo else "context")
    except (FileNotFoundError, ValueError) as exc:
        raise gr.Error(str(exc)) from exc
    except CudaFatalError as exc:
        log.critical("CUDA context is broken: %s", exc)
        raise gr.Error(f"GPU failure - the app must be restarted. {exc}") from exc
    except Exception as exc:  # noqa: BLE001
        log.exception("Evaluation failed")
        raise gr.Error(f"Evaluation failed: {exc}") from exc
    pages, combined = report.annotated_images[:-1], report.annotated_images[-1]
    json_path = out_dir / f"{report.sheet_name}_report.json"
    overall = f"### Overall summary\n{report.overall_summary}\n\n### Teacher comment\n{report.overall_comment}"
    return score_markdown(report), report_table(report), pages, overall, [str(json_path), combined]


# ----------------------------------------------------------------------- UI
def build_ui() -> gr.Blocks:
    s = get_settings()
    samples_dir = s.resolve(s.paths.samples_dir)
    demo_sheets = sorted(str(p) for p in samples_dir.glob("Student_*.pdf"))
    photo, paper = samples_dir / "biology_phone_photo.jpg", samples_dir / "biology_question_paper.txt"
    mode = "MOCK mode (fake models)" if s.mock_models else f"model: {s.active_profile.model_id}"

    with gr.Blocks(title="AI Mock Test Evaluator", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# 📝 AI Mock Test Evaluator\n"
            "**1.** Upload the student's handwritten answers · **2.** give the test context (questions, answer key, "
            "max marks) · **3.** Evaluate. The context is indexed for retrieval (RAG); open-source models read the "
            "handwriting and grade every answer against it, then return a summary, a teacher comment and the "
            f"annotated sheet. <small>({mode})</small>")
        with gr.Row(equal_height=False):
            with gr.Column(scale=1):
                sheet_in = gr.File(label="1. Answer sheet: images (one per page) or a PDF", file_count="multiple",
                                   file_types=SHEET_TYPES, type="filepath")
                gr.Markdown("Phone photos are fine: they are flattened, de-shadowed and rotated automatically. "
                            "Several images = the pages of one sheet, in upload order.")
            with gr.Column(scale=1):
                q_in = gr.Textbox(label="2a. Questions", lines=5,
                                  placeholder="1. What is photosynthesis?\n2. Which gas do plants absorb? "
                                              "A. O2  B. CO2\n3. Define osmosis.")
                q_file = gr.File(label="…or upload the question paper (.txt / .pdf)", file_types=CONTEXT_TYPES,
                                 type="filepath", height=90)
            with gr.Column(scale=1):
                k_in = gr.Textbox(label="2b. Answer key / model answer", lines=5,
                                  placeholder="1. Green plants make glucose from CO2 and water using light...\n"
                                              "2. B\n3. Movement of water across a membrane ...")
                k_file = gr.File(label="…or upload the answer key (.txt / .pdf)", file_types=CONTEXT_TYPES,
                                 type="filepath", height=90)
                m_in = gr.Textbox(label="2c. Max marks", placeholder="5   or   4, 1, 3   or   1: 4, 2: 1")
        run = gr.Button("3. Evaluate", variant="primary", size="lg")

        with gr.Accordion("Examples and the built-in demo exam", open=False):
            use_demo = gr.Checkbox(label="Use the built-in demo exam (Data Science dataset, 35 questions) instead of "
                                         "the context above", value=False)
            with gr.Row():
                ex_custom = gr.Button("Example: biology photo + question paper", size="sm")
                demo_buttons = [gr.Button(f"Demo exam: {Path(p).stem}", size="sm") for p in demo_sheets]

        with gr.Row():
            with gr.Column(scale=2):
                score = gr.Markdown()
                overall = gr.Markdown()
            with gr.Column(scale=1):
                downloads = gr.File(label="Download: JSON report + annotated image", file_count="multiple")
        gallery = gr.Gallery(label="Annotated sheet", columns=2, height="auto", object_fit="contain")
        table = gr.Dataframe(label="Per-question results", wrap=True, interactive=False)

        # events
        q_file.upload(load_question_file, inputs=[q_file, k_in], outputs=[q_in, k_in])
        k_file.upload(load_key_file, inputs=k_file, outputs=k_in)
        run.click(evaluate, inputs=[sheet_in, q_in, k_in, m_in, use_demo],
                  outputs=[score, table, gallery, overall, downloads])

        def fill_custom_example() -> tuple:
            questions, key = split_questions_and_key(read_context_file(paper))
            return [str(photo)], questions, key, "4, 1, 3, 2", False

        if photo.exists() and paper.exists():
            ex_custom.click(fill_custom_example, outputs=[sheet_in, q_in, k_in, m_in, use_demo])
        for btn, sheet in zip(demo_buttons, demo_sheets):
            btn.click(lambda p=sheet: ([p], "", "", "", True), outputs=[sheet_in, q_in, k_in, m_in, use_demo])
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Mock Test Evaluator web app")
    parser.add_argument("--no-share", action="store_true", help="Do not create a public Gradio link")
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()

    setup_logging()
    s = get_settings()
    get_evaluator()  # load models before the first request
    if shutil.which("nvidia-smi") is None and not s.mock_models:
        log.warning("No GPU tools found; real models will be slow or fail. Set MOCK_MODELS=1 for a demo.")
    build_ui().queue(default_concurrency_limit=1).launch(
        share=s.app.share and not args.no_share, server_port=args.port or s.app.server_port,
        server_name="0.0.0.0",
    )


if __name__ == "__main__":
    main()
