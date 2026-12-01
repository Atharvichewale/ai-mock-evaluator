"""Gradio web app: upload an answer sheet -> grades, feedback and annotated pages.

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
from src.pipeline import Evaluator
from src.schemas import SheetReport

log = logging.getLogger("app")

STATUS_ICON = {"correct": "✅ correct", "partially correct": "🟠 partially correct", "wrong": "❌ wrong"}
_evaluator: Evaluator | None = None


def get_evaluator() -> Evaluator:
    """Create the evaluator once (loads models)."""
    global _evaluator
    if _evaluator is None:
        _evaluator = Evaluator()
    return _evaluator


def report_table(report: SheetReport) -> pd.DataFrame:
    rows = [{
        "Q": r.question_no,
        "Type": r.qtype.upper(),
        "Student answer": r.student_answer or "-",
        "Status": STATUS_ICON[r.status] + (" (review)" if r.needs_review else ""),
        "Marks": f"{r.marks_awarded:g}/{r.max_marks:g}",
        "Summary": r.summary,
        "Teacher comment": r.teacher_comment,
        "Mistakes → corrections": "\n".join(f"• {m.mistake} → {m.correction}" for m in r.mistakes) or "-",
    } for r in report.questions]
    return pd.DataFrame(rows)


def score_markdown(report: SheetReport) -> str:
    mcq = [q for q in report.questions if q.qtype == "mcq"]
    short = [q for q in report.questions if q.qtype == "short"]
    counts = {k: sum(q.status == k for q in report.questions) for k in STATUS_ICON}
    return (
        f"## {report.sheet_name}: **{report.total_awarded:g} / {report.total_max:g}** ({report.percentage:.0f}%)\n"
        f"MCQ **{sum(q.marks_awarded for q in mcq):g}/{sum(q.max_marks for q in mcq):g}** · "
        f"Short answers **{sum(q.marks_awarded for q in short):g}/{sum(q.max_marks for q in short):g}** · "
        f"✅ {counts['correct']}  🟠 {counts['partially correct']}  ❌ {counts['wrong']} · "
        f"{report.seconds:.1f}s · model `{report.model_id}`"
    )


def evaluate(file_path: str | None, progress: gr.Progress = gr.Progress()) -> tuple:
    """Gradio callback."""
    if not file_path:
        raise gr.Error("Please upload an answer sheet (PDF or image) or click an example.")
    progress(0.05, desc="Loading models")
    ev = get_evaluator()
    progress(0.2, desc="Reading and grading (this takes a while on real models)")
    out_dir = Path(tempfile.mkdtemp(prefix="evaluation_"))
    try:
        report = ev.evaluate(file_path, sheet_name=Path(file_path).stem, out_dir=out_dir)
    except (FileNotFoundError, ValueError) as exc:
        raise gr.Error(str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        log.exception("Evaluation failed")
        raise gr.Error(f"Evaluation failed: {exc}") from exc
    pages, combined = report.annotated_images[:-1], report.annotated_images[-1]
    json_path = out_dir / f"{report.sheet_name}_report.json"
    overall = f"### Overall summary\n{report.overall_summary}\n\n### Teacher comment\n{report.overall_comment}"
    return score_markdown(report), report_table(report), pages, overall, [str(json_path), combined]


def build_ui() -> gr.Blocks:
    s = get_settings()
    samples = sorted(str(p) for p in s.resolve(s.paths.samples_dir).glob("*.pdf"))
    mode = "MOCK mode (fake models)" if s.mock_models else f"model: {s.active_profile.model_id}"
    with gr.Blocks(title="AI Mock Test Evaluator", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# 📝 AI Mock Test Evaluator\n"
            "Upload a handwritten answer sheet (PDF or image). Open-source models read the handwriting, "
            "retrieve the answer key + rubric from a vector database (RAG) and grade every question. "
            f"<small>({mode})</small>"
        )
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.File(label="Answer sheet", file_types=[".pdf", ".png", ".jpg", ".jpeg", ".webp"],
                              type="filepath")
                run = gr.Button("Evaluate", variant="primary")
                if samples:
                    gr.Examples(examples=[[p] for p in samples], inputs=inp, label="Example sheets")
                downloads = gr.File(label="Download: JSON report + annotated image", file_count="multiple")
            with gr.Column(scale=2):
                score = gr.Markdown()
                overall = gr.Markdown()
        gallery = gr.Gallery(label="Annotated sheet", columns=2, height="auto", object_fit="contain")
        table = gr.Dataframe(label="Per-question results", wrap=True, interactive=False)
        run.click(evaluate, inputs=inp, outputs=[score, table, gallery, overall, downloads])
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
