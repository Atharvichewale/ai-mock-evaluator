# AI Mock Test Evaluator

Grades **handwritten mock-test answers** against the **test context the teacher provides** (questions, answer key,
max marks), using **open-weight models only** (no paid APIs). It returns marks and feedback per question, an
overall summary and teacher comment, and the answer sheet annotated with ticks, crosses, corrections and the score.

---

## 1. How the app works

```mermaid
flowchart LR
    A["1. Upload the student's answers<br/>(photos / scans / PDF)"] --> P["Preprocess<br/>flatten photo, de-shadow,<br/>rotate, deskew"]
    B["2. Give the test context<br/>questions · answer key · max marks<br/>(typed or .txt/.pdf)"] --> R[("RAG: context indexed<br/>in a vector DB<br/>(ChromaDB + bge-small)")]
    P --> V["Read the handwriting<br/>(Qwen3-VL, per page)"]
    V --> E{"3. Evaluate each answer<br/>against the retrieved<br/>key + marking rules"}
    R --> E
    E --> S["Summary + teacher comment<br/>per question and overall"]
    E --> I["Annotated answer sheet<br/>✓ ✗ ? notes · total score"]
```

1. **Upload** the student's handwritten answer sheet: one or more images (one per page, phone photos are fine) or a PDF.
2. **Give the context** of the test: the questions, the answer key / model answer and the max marks. Type them in,
   or upload the question paper / answer key as a `.txt` or `.pdf` file.
3. **RAG:** every question becomes a chunk (question, options, answer key, marking rules, max marks), embedded with
   bge-small and stored in a temporary ChromaDB collection for this request. Each answer retrieves its chunk by
   question number (semantic search if the number is missing), and the model grades **only against that retrieved context**.
4. **Evaluate:** Qwen3-VL reads the handwriting; multiple-choice answers are checked by exact match, written answers
   are graded by the LLM like a teacher would (full marks for the right idea in any wording, generous partial credit).
5. **Output:**
   - per question: status (correct / partially correct / wrong / needs review), marks, summary, teacher comment,
     mistakes with corrections;
   - per sheet: overall summary, overall teacher comment, total score, the **annotated sheet** (PNG) and a JSON report.

No answer key? The app still grades: the question is read from the sheet and the model uses its own knowledge, and
every such result is clearly marked **"No answer key – lower confidence"**.

The 50-sheet Data Science dataset is **not part of the app**. It is only used to [evaluate](#7-evaluation-benchmark) it,
and is available in the app as an optional *built-in demo exam*.

## 2. Using the app

| Input | Example | Notes |
|---|---|---|
| **1. Answer sheet** | `page1.jpg`, `page2.jpg` or `sheet.pdf` | Several images = the pages of one sheet, in upload order. JPG, PNG, WebP, HEIC, TIFF, PDF |
| **2a. Questions** | `1. What is photosynthesis?`<br>`2. Which gas do plants absorb? A. O2 B. CO2` | Numbered `1.`, `1)`, `Q1:`; one unnumbered question = question 1. Or upload a `.txt` / `.pdf` |
| **2b. Answer key / model answer** | `1. Plants make glucose from CO2 and water using light.`<br>`2. B` | A single letter A-D = multiple choice (exact match). A question paper file that also contains an `Answer key:` section fills both boxes |
| **2c. Max marks** | `5` · `4, 1` · `1: 4, 2: 1` | One value for all, one per question, or by number. Default: 1 for MCQ, 5 otherwise |

- **Examples** (under *Examples and the built-in demo exam*): *biology photo + question paper* fills everything with a
  phone photo of a biology answer sheet and its question paper ([data/samples/](data/samples/)); *Demo exam: Student_1 /
  Student_2* load a scanned sheet of the built-in Data Science exam and tick **Use the built-in demo exam**.
- **Phone photos** are flattened automatically: EXIF rotation, page-edge detection and perspective warp, shadow /
  uneven-light removal, a trained page-orientation classifier (sideways / upside-down), downscaling. Tips: photograph
  the page flat on a darker background, in even light, with the question numbers visible.
- **Questions not in the key**, or no key at all: graded from the model's own knowledge and flagged *lower confidence*
  (table *Key source*, JSON `low_confidence: true`, `*` on the image). If even the question text is unknown, the answer
  is not guessed: it is shown as **needs review**.
- **Needs review** (could not be graded automatically): amber **?** and "Qn review" on the image, not a red ✗, and
  **excluded from the total**, which reads e.g. **"12/50 + 3 pending review"**.

| Phone photo (input) | Annotated result (your key; Q4 is not in the key) |
|---|---|
| ![phone photo](docs/images/phone_photo_input.png) | ![annotated](docs/images/custom_key_phone_photo_mock.png) |

*(MOCK-mode demo: the transcription is faked, but preprocessing, RAG, the grading flow and annotation are real.)*

## 3. Architecture and tech stack

```mermaid
flowchart LR
    subgraph Context["Test context (per request)"]
        UQ[Questions + answer key + max marks] --> C1["1 chunk / question<br/>question, options, key, rubric, max marks"]
        C1 --> TMP[("Temporary ChromaDB collection<br/>metadata: question_no, max_marks, qtype")]
    end
    subgraph Pipeline["Evaluate a sheet: src/pipeline.py"]
        U[Images / PDF] --> PP["Preprocess (OpenCV)"]
        PP --> V["Qwen3-VL: transcribe page<br/>JSON per question number"]
        PP --> O["PaddleOCR (CPU): text lines"]
        O --> MCQ["MCQ letters: OCR + page vote"]
        V --> MCQ
        V --> RET{"Retrieve: filter question_no,<br/>fallback semantic"}
        TMP --> RET
        RET -->|MCQ| G1[Exact match]
        RET -->|written answer| G2["Qwen3-VL grades from the retrieved<br/>key + rubric (one batched call, Pydantic JSON)"]
        RET -->|no key| G3["Own knowledge<br/>⚠ lower confidence"]
        G1 & G2 & G3 --> OV[Overall summary + comment]
        OV --> A["Annotate (Pillow)"]
        O --> A
        A --> OUT[Annotated PNG + JSON report]
    end
```

| Layer | Choice | Why |
|---|---|---|
| Handwriting reading + grading | **Qwen3-VL-4B-Instruct**, fp16 (transformers) | Strong open-weight VLM for handwriting / documents; fits on one T4 |
| Embeddings | **BAAI/bge-small-en-v1.5** (sentence-transformers) | Small (33M params, CPU-fast), strong for retrieval |
| Vector DB | **ChromaDB** | Zero-ops; metadata filter on `question_no` + cosine search; in-memory collections per request |
| Text lines, MCQ OCR, page orientation | **PaddleOCR 3.x** (PP-OCRv5 mobile det/rec, PP-LCNet doc orientation), **CPU only** | Marks land next to the right answer; MCQ letters (92.5% in run #3); fixes rotated photos |
| Preprocessing | **OpenCV** + Pillow (+ pillow-heif) | Perspective warp, shadow removal, deskew, denoise, CLAHE, blank pages |
| PDF / text files | **PyMuPDF** | Render scanned PDFs; extract text from question-paper PDFs |
| Validation | **Pydantic v2** | JSON contracts for every model output |
| UI | **Gradio 5** | Upload → results in one page; public `share=True` link on Kaggle |
| Runtime | Kaggle GPU **T4** | Free GPU; no paid inference |

**Why these models.** Qwen3-VL-4B in fp16 takes ~8.3 GiB, which fits one 15 GB T4 with room for a 1.4 MP page (fp16
because the T4 has no bf16); the same model reads and grades, so only one model is in memory. Alternatives are
profiles in [config.yaml](config.yaml): `qwen3vl-8b-2gpu` (8B fp16 split over both T4s), `qwen3vl-8b-4bit`,
`qwen3vl-4b-fp32-2gpu` (safety net for fp16 overflow). The 8B comparison has not been run yet. bge-small is enough
for a few dozen short chunks. PaddleOCR gives positions and MCQ letters; Qwen3-VL's transcription is what gets graded.

## 4. How RAG is used

1. **Chunking:** one chunk per question (question text, MCQ options, answer key, rubric, max marks). The rubric is a
   generic teacher-like marking scheme plus question-specific notes when available (for the demo exam:
   [data/rubric_notes.yaml](data/rubric_notes.yaml)).
2. **Embedding:** what identifies a question (question, options, key, its own note) is embedded with bge-small; the
   generic marking scheme, identical in every chunk, is stored but not embedded, so it does not blur retrieval.
3. **Storage:** a temporary in-memory ChromaDB collection per request (the demo exam uses a persistent one), with
   metadata `question_no`, `max_marks`, `qtype` and the full chunk.
4. **Retrieval:** exact metadata filter on the question number; if the number is missing or unknown, semantic search
   with the answer text maps it to the closest unanswered question.
5. **Grounded grading:** the prompt contains only the retrieved key, rubric and max marks plus the student's answer.
   Output is validated (Pydantic), marks are clamped and rounded to 0.5, the status is derived from the marks.

**Marking like a teacher.** The first real runs were stricter than the teacher (Student_1: **24 vs 33**). The
grading prompts ([prompts/grade_batch.txt](prompts/grade_batch.txt), [prompts/grade.txt](prompts/grade.txt)) now say:
full marks when the key idea is right in any wording, even without secondary detail or exact terms; generous partial
credit when relevant but incomplete or vague; zero only for blank, unfinished, irrelevant or wrong answers; proportional
credit per valid item for "name two…" questions; the higher mark when in doubt. The demo exam's rubric notes were
aligned with the teacher's actual marks (e.g. Q33 "an optimisation algorithm" → full marks; Q35 a vague answer about
distance → full marks; Q28 data cleaning alone → full marks).

> **Calibration scope:** these rules were checked **only against Student_1 and Student_2** (the teacher's per-question
> marks vs what the students wrote). They were **not tuned on more sheets**, so treat benchmark numbers on other sheets
> as the honest test.

## 5. Reliability and performance

Every problem from the Kaggle runs is logged in [PROGRESS_TRACKER.md](PROGRESS_TRACKER.md) (E1-E8).

- **MCQ reading** ([src/mcq.py](src/mcq.py)): two readers vote per question: PaddleOCR lines parsed as `number letter`
  (numbered by line order, since handwritten numbers are often misread) and the letters from the full-page transcription.
  Letter rules handle `D, All of the mentioned`, corrections (`6. B C` → C), circled numbers / boxed letters (`② [A]`) and
  MCQs on any page. **Run #3: OCR 92.5%, vote 95%** (was 45% in run #1). A third reader (VLM on a crop of the MCQ block)
  scored 0% and coincided with a CUDA crash; it was removed.
- **Stability:** one model on cuda:0, pages processed one after another (2-GPU mode is optional, `model.parallel: true`,
  off); PaddlePaddle forced to CPU; pages capped at 1.4 MP (3.9 MP caused CUDA OOM); one retry at 60% pixels on OOM;
  a fatal CUDA error (illegal memory access, ...) stops the sheet at once with a clear message instead of failing every
  later call; JSON repair for code fences, truncated output, trailing commas, etc.; failures are isolated per page /
  per batch and never silently dropped.
- **Speed** (target ≈ **150 s per sheet** on one T4): all written answers of a sheet graded in **one** call (up to 16),
  terse grading output (≤ 12-word summary and comment), smaller token budgets, blank pages skipped, OCR modules called
  directly (~2-3 s/page on CPU). Each report and the benchmark summary show the time per stage (reading, grading,
  overall comment, annotation).

## 6. Run it

### Locally (MOCK mode, laptop CPU, no model downloads)

MOCK mode swaps in fake models (hand-made transcriptions of the sample sheets, keyword grading, hashed embeddings);
preprocessing, RAG, grading logic, annotation, app and benchmark all run for real.

```powershell
git clone https://github.com/Atharvichewale/ai-mock-evaluator.git
cd ai-mock-evaluator
python -m venv .venv
.venv\Scripts\activate                 # macOS/Linux: source .venv/bin/activate
pip install -r requirements-mock.txt
$env:MOCK_MODELS="1"                   # bash: export MOCK_MODELS=1

pytest                                 # 105 tests
python app.py --no-share               # http://localhost:7860 -> click "Example: biology photo + question paper"
```

### On Kaggle (real models, GPU T4)

1. Import [notebooks/kaggle_run.ipynb](notebooks/kaggle_run.ipynb) (GitHub → *Download raw file*; Kaggle → *File →
   Import Notebook*). Session options: **GPU T4 x2**, **Internet on**.
2. **Demo:** run cells **1-6**, then **cell 11** and open the `*.gradio.live` link.
3. **Benchmark** (needs the private dataset, see [Evaluation](#7-evaluation-benchmark)): cells 7 (2-sheet smoke test),
   7b (MCQ reading), 8 (4 sample sheets).

Configuration lives in [config.yaml](config.yaml); environment variables override it ([.env.example](.env.example)):
`MOCK_MODELS` (1 = fake models), `MODEL_PROFILE` (`qwen3vl-4b` default), `DATA_PDF_DIR`, `LOG_LEVEL`. Notebook cell 4
has `DEBUG_CUDA = True` (`CUDA_LAUNCH_BLOCKING=1`) for locating CUDA errors; cell 7c runs one sheet that way.

## 7. Evaluation (benchmark)

### Dataset

Public dataset (Mendeley): *A Dataset of Digitized Student Examination Papers, Answer Keys, and Manual Evaluations*.
A 35-question Data Science exam: **Q1-20 MCQ (1 mark), Q21-35 short answers (2 marks), 50 marks**, 50 students,
scanned `Student_Pdf/` and teacher-marked `Corrected_Pdf/`, 2-6 pages per sheet, teacher marks per question.

- **Privacy:** the raw CSVs contain real names. Only `data/teacher_marks.csv` (`Student_N` ids, no names) is committed,
  built by `scripts/prepare_data.py`. The PDFs are not in git; they are uploaded to a private Kaggle Dataset:
  `Compress-Archive -Path data\Student_Pdf, data\Corrected_Pdf -DestinationPath answer-sheets.zip` → kaggle.com/datasets
  → *New Dataset* → **Private** → in the notebook *Add Input → Your Work → answer-sheets*.
- **MCQ key mismatch:** the teacher marked **Q1 = D** where `answerkey.txt` says B (fitting the teacher totals confirms
  it). The demo exam uses the official key (B is correct); the benchmark uses the teacher's key (`--official-key` to switch).
- **Label cleaning:** blank short-answer cell = not attempted (0); `NC` / `NM` and one impossible `4.0` are excluded.
- **Scans:** 300-dpi scans on oversized PDF pages (rendered by pixel size), bleed-through from the back, blank pages,
  answers in any order and continued across pages.

### How to run

`scripts/benchmark.py` runs the whole pipeline on dataset sheets **as the built-in demo exam** and compares with the
teacher's marks. It writes `results/benchmark.csv`, `results/summary.md` and `results/errors.json`.

```bash
python scripts/benchmark.py --limit 4                       # 4 sample sheets (notebook cell 8)
python scripts/benchmark.py --mcq-only --limit 10 --debug   # MCQ reading per source, no grading
python scripts/benchmark.py --sheets Student_1,Student_2 --debug   # + per-sheet "read vs expected" files
```

Metrics: status accuracy (correct / partially correct / wrong) and binary correct-vs-not, MCQ letters read correctly
(per source and final), MAE of marks per short answer, % within ±1 mark, sheet-total MAE, seconds per sheet (and per
stage). Questions pending review are excluded from per-question metrics and counted per sheet.

### Results

| Metric | Qwen3-VL-4B fp16, 1×T4 | Source |
|---|---|---|
| MCQ letters read correctly, final vote | **95%** | run #3, cell 7b |
| MCQ letters read correctly, OCR only | **92.5%** | run #3, cell 7b |
| MCQ letters read correctly, before the fixes | 45% | run #1 |
| Student_1 total (teacher 33) | 24 (before the teacher-like marking change) | run #4 |
| Short answers: MAE of marks (/2), within ±1 | – | run #5 (4 sheets) |
| Status accuracy, 3-class / binary | – | run #5 |
| Sheet total MAE (/50) | – | run #5 |
| Seconds per sheet | – | run #5 |

Locally (CPU, real PaddleOCR, **all 50 sheets**), the OCR MCQ reader alone scored 54.4% with the Kaggle-default settings
used then; on Kaggle it reached 92.5% on its sample, so OCR accuracy varies a lot between sheets and handwriting styles.

## 8. Deployment & cost

The app needs one NVIDIA GPU with 16 GB of memory (T4 or L4), 16-32 GB of RAM, 4-8 vCPUs and about 50 GB of SSD. It
runs Qwen3-VL-4B fp16, which peaks at ~14 GB on the GPU. A 24 GB GPU (L4 / A10G) is only needed for the 8B model.
Measured on a Kaggle T4: **46 s** for a 1-page sheet with 3 questions, and **~235 s** for the 4-page, 35-question exam.
All models are open-weight, so the only cost is the GPU machine. The cost figures below are **estimates** (AWS
us-east-1 on-demand, Dec 2026, 1 USD = ₹88). For other volumes, run `python scripts/estimate_cost.py --sheets-per-day N`.

| Instance | GPU | Price/hr | Full exam: sheets/hr, cost/sheet | 1,000 exam sheets/day |
|---|---|---|---|---|
| g4dn.xlarge | T4 16 GB | $0.526 | ~15, ~$0.034 (₹3) | 3 instances, ~$38/day (₹3,333) |
| g4dn.2xlarge (recommended T4) | T4 16 GB | $0.752 | ~15, ~$0.049 (₹4.3) | 3 instances, ~$54/day |

Full requirements, other instance types, scaling plan and limitations: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## 9. Project structure

```
app.py                     Gradio app: answer images + test context -> evaluation
config.yaml                all settings + model profiles
src/
  pipeline.py              Evaluator: end-to-end orchestration (context / demo exam / no key)
  custom_key.py            parse the questions / answer key / max marks (text or .txt/.pdf files)
  rag.py                   chunking, embeddings, ChromaDB ingest + retrieval (persistent + per-request)
  preprocess.py            PDF / photo loading, flatten, de-shadow, orientation, deskew, contrast
  reader.py                per-page transcription -> answers per question
  ocr.py                   PaddleOCR (CPU) / OpenCV line boxes + answer-region matching
  mcq.py                   MCQ letter reading: OCR parser + page letters, vote
  grader.py                MCQ exact match, batched teacher-like grading, no-key fallback, overall feedback
  vlm.py                   pluggable model layer (transformers / mock), JSON repair, CUDA safety
  annotate.py              annotated PNGs (✓ ✗ ?, notes, total box)
  schemas.py, config.py    Pydantic models, settings
prompts/                   transcribe / grade_batch / grade / grade_no_key / overall / read_teacher_marks
scripts/                   prepare_data.py, ingest.py, benchmark.py, estimate_cost.py (instances + cost/day)
docs/DEPLOYMENT.md         hardware requirements, cloud instances, measured speed, cost estimates
data/                      demo exam (questions, key, rubric notes, anonymised marks) + samples/ (2 scans,
                           biology photo + question paper)
tests/                     109 pytest tests (MOCK mode)
notebooks/kaggle_run.ipynb Kaggle: demo (cells 1-6 + 11) and benchmark
PROGRESS_TRACKER.md        Kaggle runs and errors E1-E8
```

## 10. Limitations

- Qwen3-VL runs only on Kaggle (no local GPU); PaddleOCR and bge-small were also verified locally on CPU; the rest is
  covered by MOCK-mode tests.
- Handwriting transcription errors carry into grading; very messy writing and crossed-out text are the hardest cases.
- The teacher-like marking rules were calibrated on **two** sheets only (see section 4).
- Grades without an answer key depend on the model's own knowledge and on reading the question from the sheet; they
  are always flagged and should be reviewed.
- Answer regions on the image rely on OCR finding the question numbers; otherwise a mark can land a line off.
- Perspective correction needs the page edges visible against a darker background.
- Speed (~150 s/sheet target) is limited by generating tokens on one T4; the 2-GPU mode is faster but less stable.
- English prompts and OCR.

## 11. Future work

- FastAPI backend with async jobs; Docker image; vLLM serving for faster generation.
- Fine-tuning Qwen3-VL (LoRA) on more labelled sheets for transcription and grading calibration.
- Multi-language support; a teacher review screen whose corrections become new calibration data.
