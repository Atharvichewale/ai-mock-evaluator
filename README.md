# AI Mock Test Evaluator

Grades **handwritten mock-test answer sheets** with **open-weight models only**: no paid APIs.
A vision-language model reads the handwriting, a RAG layer retrieves the answer key and rubric for each
question, and the same model grades the answer against that retrieved context. The output is marks,
feedback and an annotated copy of the sheet.

| | |
|---|---|
| **Input** | Answer sheet as a PDF (multi-page) or an image |
| **Per question** | status (correct / partially correct / wrong), marks, summary, teacher comment, mistakes + corrections |
| **Per sheet** | annotated PNG (ticks/crosses, notes, marks, total score box), overall summary + teacher comment, JSON report |
| **Models** | Qwen3-VL-4B-Instruct (fp16), BAAI/bge-small-en-v1.5, PaddleOCR PP-OCRv5 |

---

## 1. Problem statement

Grading handwritten mock tests by hand is slow, and paid LLM APIs are too expensive at scale. The goal is to
build the same capability with open-source models: take a photo or scan of a student's handwritten answers
and produce a fair, explainable evaluation that a teacher can review.

## 2. Architecture

```mermaid
flowchart LR
    subgraph Ingest["Ingest (once): scripts/ingest.py"]
        Q[Question.txt] --> P[parse + join]
        K[answerkey.txt] --> P
        R[rubric_notes.yaml] --> P
        P --> C["1 chunk / question<br/>question, options, key, rubric, max marks"]
        C --> E1[bge-small-en-v1.5] --> DB[(ChromaDB<br/>metadata: question_no, max_marks, qtype)]
    end

    subgraph Pipeline["Evaluate a sheet: src/pipeline.py"]
        U[PDF / image] --> PP["Preprocess (OpenCV)<br/>deskew, denoise, CLAHE, skip blank pages"]
        PP --> V["Qwen3-VL: transcribe page<br/>JSON per question number"]
        PP --> O["PaddleOCR: text-line boxes"]
        V --> M["Match answers to regions"]
        O --> M
        V --> RET{"Retrieve<br/>filter question_no,<br/>fallback semantic"}
        DB --> RET
        RET -->|MCQ| G1[Exact match vs key]
        RET -->|short answer| G2["Qwen3-VL grades from retrieved<br/>key + rubric only (Pydantic JSON, 2 retries)"]
        G1 --> OV[Overall summary + comment]
        G2 --> OV
        OV --> A["Annotate (Pillow)"]
        M --> A
        A --> OUT[Annotated PNG + JSON report]
    end
```

## 3. Tech stack

| Layer | Choice | Why |
|---|---|---|
| Handwriting reading + grading | **Qwen3-VL-4B-Instruct**, fp16 (transformers) | Strong open-weight VLM for OCR/document reading; 4B in fp16 fits on one T4 |
| Embeddings | **BAAI/bge-small-en-v1.5** (sentence-transformers) | Small (33M params, CPU-fast) and strong for retrieval |
| Vector DB | **ChromaDB** (persistent) | Zero-ops, metadata filters (`question_no`) + cosine search |
| Text-line boxes | **PaddleOCR 3.x** (PP-OCRv5, CPU) with an OpenCV fallback | Accurate line boxes so marks land next to the right answer |
| Preprocessing | **OpenCV** | Deskew (Hough), median denoise, CLAHE contrast, blank-page detection |
| PDF rendering | **PyMuPDF** | Pure-pip (no poppler install), fast |
| Validation | **Pydantic v2** | Strict JSON contracts for every model output |
| Annotation | **Pillow** | Ticks/crosses, notes panel, score box |
| UI | **Gradio 5** | Upload → results in one page, `share=True` public link on Kaggle |
| Runtime | Kaggle GPU **T4 x2** | Free GPUs; no paid inference |

### Why these models

- **Qwen3-VL-4B-Instruct in fp16 (default).** The weights take about 9 GB, which leaves about 6 GB on a 15 GB T4 for
  activations of a roughly 2 MP page image. It runs on **one** GPU with no quantisation loss. fp16 is used because the
  **T4 has no bf16 support**. The same model handles both reading and grading, so only one model is held in memory.
- **Qwen3-VL-8B options** (`config.yaml`, no code changes):
  - `qwen3vl-8b-2gpu`: 8B in fp16 (about 17.5 GB) split across **both T4s** with `device_map="auto"`. Larger models
    usually read messy handwriting better; the cost is slower generation, because layers run sequentially across 2 GPUs.
  - `qwen3vl-8b-4bit`: 8B in NF4 via bitsandbytes on a single T4. It fits, but 4-bit dequantisation is slow on T4s
    and can lose fine OCR detail, which is why it is not the default.
  - `qwen3vl-4b-fp32-2gpu`: safety net if fp16 ever overflows (Qwen was trained in bf16), producing NaN or garbage text.
- **Which gave better results:** *to be filled after the Kaggle run*. Run notebook step 9 and compare
  `results/summary.md` with `results/8b/summary.md` (see [Benchmark](#8-benchmark-results)).
- **bge-small** is enough here: the corpus has 35 short chunks, and most lookups are exact metadata filters.
- **PaddleOCR** is used only for *where* the text is. Qwen3-VL reads handwriting far better than a line OCR, so
  its transcription is the one that gets graded.

## 4. How RAG is used

1. **Chunking:** each question becomes one chunk containing the question text, options (MCQ), the answer key,
   a rubric and the max marks. Questions are short, so one chunk per question keeps retrieval exact. The
   rubric merges a generic marking scheme with per-question marking notes from
   [data/rubric_notes.yaml](data/rubric_notes.yaml) (e.g. *"two applications, 1 mark each; naming an algorithm is not an
   application"*). The one-line answer key alone is too thin to grade partial credit fairly.
2. **Storage:** chunks are embedded with bge-small and stored in a persistent ChromaDB collection with metadata
   `question_no`, `max_marks`, `qtype` and the full chunk as JSON.
3. **Retrieval:** for each transcribed answer, the system first does an **exact metadata filter** on `question_no`.
   If the number is missing or invalid (e.g. the student wrote "Q99" or the VLM misread it), it falls back to
   **semantic search** with the answer text, and the answer is re-assigned to the closest unanswered question.
4. **Grounded grading:** the grading prompt ([prompts/grade.txt](prompts/grade.txt)) contains **only** the retrieved key,
   rubric and max marks, plus the student answer, and the model is told not to use outside knowledge. Output must
   validate against a Pydantic schema, and marks must be in 0.5 steps, ≤ max and consistent with the status. Invalid
   output is retried up to 2 times with the validation error fed back. If it still fails, the question is flagged
   `needs_review`.

MCQs are graded by **exact match** against the retrieved key: no LLM is involved, so they are deterministic.

## 5. Dataset notes (findings and decisions)

Public dataset (Mendeley): *A Dataset of Digitized Student Examination Papers, Answer Keys, and Manual Evaluations*.
It contains a 35-question Data Science exam: **Q1-20 MCQ (1 mark), Q21-35 short answers (2 marks), 50 marks total**,
50 students, scanned `Student_Pdf/` and teacher-marked `Corrected_Pdf/`. Sheets have 2-6 pages (most have 4; 200 pages in total).

- **Privacy:** the raw CSVs contain real student names. Only `data/teacher_marks.csv` is committed. It is built
  by `scripts/prepare_data.py`, which drops every name column and refuses to write anything other than `Student_N` ids.
  The full PDFs are not in git; they live in a private Kaggle Dataset.
- **MCQ key mismatch:** the teacher's MCQ totals do not match `answerkey.txt`. On the corrected sheets the teacher
  ticked **D for Q1** where the key says B. Fitting the teacher totals confirms Q1 = D (32/50 sheets then match exactly).
  The **app uses the official key** (B is the correct answer: multicollinearity and heteroscedasticity are violations,
  not assumptions). The **benchmark uses the teacher key by default** so it measures agreement with the actual marking
  (`--official-key` to switch). The remaining MCQ-total differences come from inconsistencies in the CSV itself.
- **Label cleaning:** a blank short-answer cell means not attempted (0). `NC` / `NM` (not corrected) and one
  impossible `4.0` on a 2-mark question are excluded from the per-question comparison.
- **Scans:** the student PDFs place 300-dpi scans on oversized 24.8-inch pages, so pages are rendered by pixel size
  (long side 2339 px), not by DPI. Many sheets have ink bleeding through from the back, and some pages are blank;
  near-blank pages are skipped using a dark-ink ratio.
- **Answer order:** students answer in any order and continue answers across pages. The VLM keeps the written
  question numbers, and text without a number at the top of a page is appended to the previous answer.

## 6. Run locally (MOCK mode, laptop CPU, no downloads)

MOCK mode (`MOCK_MODELS=1`) swaps in fake models: hand-made transcriptions of the 2 sample sheets
(synthetic answers for any other sheet), keyword-overlap grading, hashed embeddings and OpenCV line boxes.
The **real** preprocessing, RAG/ChromaDB, grading logic, validation, annotation, app and benchmark all run.

```powershell
git clone https://github.com/Atharvichewale/ai-mock-evaluator.git
cd ai-mock-evaluator
python -m venv .venv
.venv\Scripts\activate                 # macOS/Linux: source .venv/bin/activate
pip install -r requirements-mock.txt
$env:MOCK_MODELS="1"                   # bash: export MOCK_MODELS=1

pytest                                 # 46 tests
python scripts/ingest.py --reset       # build ChromaDB (mock embeddings)
python app.py --no-share               # http://localhost:7860, click an example sheet
python scripts/benchmark.py --limit 3  # needs data/Student_Pdf locally; writes results/mock/
```

To rebuild the anonymised labels from the raw dataset: put `Teacher_manual_marks_Anonymized.csv`, `Student_Pdf/` and
`Corrected_Pdf/` in `data/` and run `python scripts/prepare_data.py`.

## 7. Run on Kaggle (real models, GPU T4 x2)

**Upload the dataset to Kaggle (once).** The PDFs are not in the repo.
1. On your laptop, zip the two PDF folders (PowerShell, from the repo root):
   ```powershell
   Compress-Archive -Path data\Student_Pdf, data\Corrected_Pdf -DestinationPath answer-sheets.zip
   ```
   (about 170 MB. Do **not** include the raw CSVs: they contain names, and the anonymised labels are already in the repo.)
2. Go to <https://www.kaggle.com/datasets> → **+ New Dataset** → drag in `answer-sheets.zip`. Kaggle unpacks it.
3. Title: `answer-sheets`. Leave visibility on **Private** → **Create**.

**Run the notebook.**
1. Download `notebooks/kaggle_run.ipynb` from GitHub (open the file → **Download raw file**), then on Kaggle go to
   **Create → New Notebook → File → Import Notebook** and upload it.
2. Right sidebar: **Session options → Accelerator: GPU T4 x2**, **Internet: On** (requires a phone-verified account).
3. **Input → + Add Input → Datasets → Your Work →** `answer-sheets`. It is mounted under `/kaggle/input/`, and the
   notebook finds `Student_Pdf/` automatically.
4. **Run All.** The notebook:
   1. checks the GPUs
   2. clones this repo
   3. installs `requirements.txt` (Kaggle's torch is kept)
   4. sets `MOCK_MODELS=0` and the model profile
   5. downloads Qwen3-VL-4B, bge-small and the PaddleOCR models
   6. ingests into ChromaDB
   7. runs a 2-sheet smoke test that prints **seconds/sheet and an ETA**
   8. runs the **full benchmark**
   9. (optional) runs the 8B comparison on both GPUs
   10. exports the results
   11. launches the **Gradio app with a public `*.gradio.live` link**
5. Download `/kaggle/working/export/summary.md` and `benchmark.csv`, copy them into `results/`, commit and push.

Useful commands (in a notebook cell):

```bash
!python scripts/benchmark.py --limit 3                       # quick check
!python scripts/benchmark.py --sheets Student_1,Student_7    # specific sheets
!MODEL_PROFILE=qwen3vl-8b-2gpu python scripts/benchmark.py --limit 10 --out results/8b
```

### Configuration

[config.yaml](config.yaml) holds all settings. Environment variables override it ([.env.example](.env.example)):

| Variable | Meaning |
|---|---|
| `MOCK_MODELS` | `1` = fake models (CPU), `0` = real models |
| `MODEL_PROFILE` | `qwen3vl-4b` (default) · `qwen3vl-8b-2gpu` · `qwen3vl-8b-4bit` · `qwen3vl-4b-fp32-2gpu` |
| `DATA_PDF_DIR` | Folder containing `Student_Pdf/` (auto-set in the notebook) |
| `LOG_LEVEL` | `INFO` (default), `DEBUG`, ... |

To add another model, add a profile (any `AutoModelForImageTextToText` checkpoint), or implement the one-method
`VisionLanguageModel` interface in [src/vlm.py](src/vlm.py) (e.g. a vLLM client).

## 8. Benchmark results

`scripts/benchmark.py` runs the full pipeline on every sheet and compares against the teacher's marks
(`data/teacher_marks.csv`). It reports status accuracy, the MAE of marks, % within ±1 mark and the average seconds per sheet,
and writes [results/benchmark.csv](results/) and [results/summary.md](results/).

> **Not run yet with real models.** Fill this table from `results/summary.md` after the Kaggle run.

| Metric | Qwen3-VL-4B fp16 (1×T4) | Qwen3-VL-8B fp16 (2×T4) |
|---|---|---|
| Correct/wrong accuracy, all questions (binary) | – | – |
| Status accuracy, 3-class | – | – |
| MCQ: option read correctly | – | – |
| Short answers: MAE of marks (/2) | – | – |
| Short answers: within ±1 mark | – | – |
| Sheet total: MAE (/50) | – | – |
| Avg. seconds per sheet | – | – |

**Better model:** – *(to be decided from the table above)*

Definitions: *correct* = full marks, *wrong* = 0, otherwise *partially correct*. *Binary* accuracy compares full marks
against anything less. MCQ ground truth = the option recorded in the CSV, checked against the teacher key.

## 9. Sample output

Annotated pages from a **MOCK-mode** run on `data/samples/Student_1.pdf`: real annotation code on the real scan,
but fake grades. The side panel keeps notes off the handwriting; page 1 carries the boxed total.

| Page 1 (MCQs + Q21) | Page 2 (short answers) |
|---|---|
| ![annotated page 1](docs/images/annotated_page1_mock.png) | ![annotated page 2](docs/images/annotated_page2_mock.png) |

*Screenshot placeholder: Gradio app with real-model results (add `docs/images/app.png` after the Kaggle run).*

## 10. Project structure

```
app.py                     Gradio app (share=True)
config.yaml                all settings + model profiles
src/
  config.py                settings loading (YAML + env), logging
  schemas.py               Pydantic v2 models (chunks, transcription, grade JSON, report)
  preprocess.py            PDF/image loading, deskew, denoise, contrast, blank pages
  ocr.py                   PaddleOCR / OpenCV line boxes + answer-region matching
  vlm.py                   pluggable model layer (transformers / mock), JSON + retries
  reader.py                per-page transcription -> answers per question
  rag.py                   parsing, embeddings, ChromaDB ingest + retrieval
  grader.py                MCQ exact match, LLM short-answer grading, overall feedback
  annotate.py              annotated PNGs
  pipeline.py              Evaluator: end-to-end orchestration
  mock_data/               transcriptions of the 2 sample sheets (MOCK mode)
prompts/                   transcribe / grade / overall / read_teacher_marks templates
scripts/                   prepare_data.py, ingest.py, benchmark.py
tests/                     46 pytest tests (MOCK mode)
notebooks/kaggle_run.ipynb end-to-end Kaggle run
data/                      questions, answer key, rubric notes, anonymised marks, 2 sample sheets
results/                   benchmark.csv, summary.md (real runs only; mock runs go to results/mock/)
```

## 11. Limitations

- **Real-model paths are untested locally**: the laptop has no GPU. Everything is tested in MOCK mode, and the
  Qwen3-VL / PaddleOCR / bge code paths are exercised for the first time on Kaggle.
- Handwriting transcription errors carry through to grading. Very messy writing, crossed-out text and
  answers squeezed into margins are the hardest cases.
- Answer-region matching relies on OCR recognising the written question number. When it can't, regions are
  estimated from indentation and answer length, so a mark can land a line too high or low.
- The short-answer answer keys are one sentence long. The added rubric notes are my interpretation and may differ
  from how this teacher marked. Teacher marking is itself noisy (see the dataset notes).
- Speed: one VLM call per page plus one per attempted short answer, run sequentially (expect tens of seconds per sheet on a T4).
- English only; tuned for this exam's format (numbered answers, MCQs 1-20).

## 12. Future work

- **FastAPI backend** with async jobs, so a frontend or LMS can submit sheets.
- **Docker** image (CUDA base) for one-command deployment.
- **vLLM serving** (batched, paged attention) to cut seconds per sheet; it plugs in as another `VisionLanguageModel` backend.
- **Fine-tuning** Qwen3-VL (LoRA) on more labelled answer sheets for both transcription and grading calibration.
- **Multi-language** support (PaddleOCR + Qwen3-VL are multilingual; prompts and rubrics would need translations).
- Teacher-in-the-loop review UI: edit a mark, then store the correction as new few-shot / training data.
