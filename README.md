# AI Mock Test Evaluator

Grades **handwritten mock-test answer sheets** with **open-weight models only**: no paid APIs.
A vision-language model reads the handwriting, a RAG layer retrieves the answer key and rubric for each
question, and the same model grades the answer against that retrieved context. The output is marks,
feedback and an annotated copy of the sheet.

| | |
|---|---|
| **Input** | Any handwritten answer sheet: multi-page PDF, scan or **phone photo** (JPG/PNG/WebP/HEIC), any subject |
| **Answer key** | Built-in Data Science exam, **your own question paper + key typed in the app**, or none (lower-confidence fallback) |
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

    subgraph Custom["Per request (optional): your question paper"]
        UQ[Questions + answer key + max marks<br/>typed in the app] --> TMP[(Temporary ChromaDB<br/>collection)]
    end

    subgraph Pipeline["Evaluate a sheet: src/pipeline.py"]
        U[PDF / scan / phone photo] --> PP["Preprocess (OpenCV)<br/>EXIF + orientation, flatten photo,<br/>shadow removal, deskew, denoise, CLAHE"]
        PP --> V["Qwen3-VL: transcribe page<br/>JSON per question number"]
        PP --> O["PaddleOCR: text-line boxes"]
        V --> M["Match answers to regions"]
        O --> M
        V --> RET{"Retrieve<br/>filter question_no,<br/>fallback semantic"}
        DB --> RET
        TMP --> RET
        RET -->|MCQ| G1[Exact match vs key]
        RET -->|short answer| G2["Qwen3-VL grades from retrieved<br/>key + rubric only (Pydantic JSON, 2 retries)"]
        RET -->|no key found| G3["Qwen3-VL grades from the question read<br/>off the sheet + own knowledge<br/>⚠ No answer key – lower confidence"]
        G1 --> OV[Overall summary + comment]
        G2 --> OV
        G3 --> OV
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
| Text-line boxes + page orientation | **PaddleOCR 3.x** (PP-OCRv5 mobile det/rec + PP-LCNet doc orientation, CPU), OpenCV fallback | Line boxes so marks land next to the right answer (~2-3 s/page on CPU); fixes sideways/upside-down photos |
| Preprocessing | **OpenCV** + Pillow (+ pillow-heif) | EXIF rotation, page-edge detection + perspective warp, shadow removal, deskew, median denoise, CLAHE, blank pages |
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
  `results/summary.md` with `results/8b/summary.md` (see [Benchmark](#9-benchmark-results)).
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

### Reading multiple-choice answers (fix after the first Kaggle run)

On the first real run only **45%** of MCQ letters were read correctly. A full A4 page was downscaled to ~2 MP, and a
long column of `n. X` lines is easy for a VLM to misread or shift by a row. Looking at the dataset also showed
layouts the first version did not handle:

| Layout (sheet) | Example | Handling |
|---|---|---|
| Plain list (Student_1) | `7. B` | – |
| Letter + option text (Student_9) | `D, All of the mentioned`, `B. regression` | letter before the option text |
| Corrections (Student_2, 9) | `6. B C` (B crossed out), `B,8. C, Margin points` | the **last** standalone letter wins |
| Circled numbers, boxed letters (Student_16, 19) | `② [A]` | ①–⑳ mapped to numbers, brackets ignored |
| MCQs on the last page, numbers in the margin (Student_5) | | all pages are searched |

MCQs are now read by three independent readers ([src/mcq.py](src/mcq.py)), combined per question:

1. **crop**: the MCQ block is cropped from the page at **full resolution**, cut into tiles of ≤900 px height
   (≤2.0 MP each, `mcq_max_pixels`), and read by the VLM with a dedicated prompt that only asks for
   `question number -> letter` ([prompts/read_mcq.txt](prompts/read_mcq.txt)). High resolution goes where it matters.
2. **page**: the letters from the full-page transcription (the old method). Full pages are capped at
   `page_max_pixels` = 1.4 MP (see "GPU memory" below).
3. **ocr**: PaddleOCR lines parsed as `number letter`. The number comes from the line order, because handwritten
   numbers are often misread (`S.`=5, `IS`=15) while the letter is fine.

**Default since Kaggle run #3: `mcq.sources: [ocr, page]`, `strategy: vote`** (on a tie, OCR wins). Run #3 measured
`ocr` **92.5%** and the combined `final` **95%**, while the `crop` reader scored **0%**, and the CUDA crash (E8 in
[PROGRESS_TRACKER.md](PROGRESS_TRACKER.md)) started at the crop step. The crop reader is therefore **disabled**; add
`crop` back to `mcq.sources` to re-enable it. `benchmark.py --mcq-only` reports the accuracy of **each source
separately**, so the "before" (`page`) and "after" (`final`) numbers come from one run.

**Measured locally (CPU, real PaddleOCR, all 50 sheets, vs the teacher CSV letters)** for the OCR reader alone:

| OCR reader version | MCQ letters correct |
|---|---|
| letter-at-end parser, first 2 pages | 51.0% |
| + all pages, whiten > 170 | 45.4% |
| + circled digits / boxed letters, whiten > 215 (final) | **54.4%** (letter found for 71%) |

On an 8-sheet mixed subset the bleed-through whitening threshold mattered most: none 25.6%, 170 46.9%, 200 33.8%,
**215 62.5%**. OCR alone stays erratic on this handwriting (some sheets 0/20, others 19/20), so it is the
last-resort source. The VLM `crop` and `page` numbers need a GPU and are measured by notebook cell 7b.

### Speed

The first run took ~260 s per sheet. Changes:
- **Optional 2-GPU mode** (`model.parallel: true`, **off by default since run #3**): the 4B model is loaded once per GPU
  (`devices: [cuda:0, cuda:1]`) and pages / grading batches run in threads. The default is ONE model on cuda:0 with pages
  processed one after another, because run #3 hit a CUDA illegal-memory-access error in the parallel setup.
- **Batch grading**: all short answers of a sheet are graded in one call per 8 answers
  ([prompts/grade_batch.txt](prompts/grade_batch.txt)) instead of one call each, with terse output (≤15-word summary and comment).
- **Fewer tokens**: transcription omits empty fields; lower `max_new_tokens`.
- **Blank pages skipped early**: no orientation, OCR or model work.
- **OCR on the CPU in parallel**: PaddleOCR runs while the GPU transcribes; the det/rec modules are used directly
  (~2-3 s/page instead of ~50 s with the all-in-one pipeline).

Target: **< 90 s per sheet**. The benchmark prints seconds/sheet and the reading/grading split for every sheet.

### GPU memory (fix for "CUDA OOM on GPU 1")

The second Kaggle run sent full pages at 3.9 MP and ran out of memory on a T4 (14.5 GiB, of which the 4B fp16
weights use 8.3 GiB). Qwen3-VL's vision encoder attends over every 16×16 patch (~15k patches at 3.9 MP), and the T4
has no flash attention, so that attention costs several GiB. Fixes in [src/vlm.py](src/vlm.py):

- **Image caps**: full pages ≤ **1.4 MP** (`page_max_pixels`), MCQ crop tiles ≤ 2.0 MP (`mcq_max_pixels`). The images are
  resized before the processor sees them, and the processor's own `max_pixels` / `size.longest_edge` is set as a safety net.
- **One generation per GPU**: each replica has its own lock, and a call runs entirely on that replica's GPU
  (`torch.cuda.device(...)` is pinned for the whole call), so two pages can never share one GPU.
- **Cache freed after every call** (`torch.cuda.empty_cache()`); the **peak GPU memory** is logged per call
  (e.g. `GPU cuda:1 transcribe page=2: 1.40 MP, peak 10.9 GiB`).
- **OOM → retry once at 60% of the pixels** (`oom_retry_scale`). If it still fails, only that page is skipped: the sheet
  is still graded, the page is listed in the report's `warnings` and in `summary.md`, and its questions count as not
  answered. MCQ crops, grading batches and the overall comment fail the same way, one piece at a time.

### Robust JSON (fix for "Q27 failed 3 times")

- [src/vlm.py](src/vlm.py) `extract_json` repairs: code fences, `<think>` blocks, prose around the JSON, smart quotes,
  trailing commas, Python literals / single quotes, raw newlines inside strings, and **truncated output** (closes
  open strings and brackets).
- Grades are **normalised instead of rejected**: marks like `"1.5/2"` are parsed, clamped to the range and rounded to 0.5,
  and the status is derived from the marks. Only output without any marks is invalid and retried.
- Every invalid output is logged with its **raw text** and stored in the debug trace.
- Answers missing from a batch reply are re-graded one by one. If that also fails, the question gets the status
  **"needs review"**: an amber **"?"** and "Qn review" on the image, "⏳ needs review / pending" in the table. It is
  **not** shown as a red ✗ with 0 marks and is **excluded from the total**, which reads e.g. **"12/50 + 3 pending review"**.
  The benchmark excludes these questions from the per-question metrics. Nothing is silently dropped.

### CUDA stability (fix for E8 "an illegal memory access was encountered")

After this error the GPU's CUDA context is unusable for the rest of the process, so retrying only produces more errors.
- **Fail fast**: [src/vlm.py](src/vlm.py) recognises fatal CUDA errors (illegal memory access, device-side assert,
  launch failure; *not* out-of-memory), marks the model as dead and raises `CudaFatalError` with a clear message. Later
  calls fail immediately without touching the GPU, the sheet stops at once, and `benchmark.py` stops the run and lists
  the remaining sheets as skipped in `summary.md`. The app shows "GPU failure - the app must be restarted".
- **Stable defaults**: one model on cuda:0, sequential pages (no threads), MCQ crop reader off.
- **PaddlePaddle on CPU only**: the CPU wheel is installed, `paddle.set_device("cpu")` is called after import, and every
  PaddleOCR model gets `device="cpu"`, so Paddle never initialises CUDA next to torch.
- **Debugging**: notebook cell 4 has `DEBUG_CUDA = True` (sets `CUDA_LAUNCH_BLOCKING=1`); cell 7c runs one sheet that way
  so the traceback points at the failing operation.

**Which key is used for a sheet** (reported as `key_mode` in the JSON and shown in the app):

| Mode | When | Grading reference |
|---|---|---|
| `custom` | You typed questions / an answer key in the app | A **temporary ChromaDB collection** built for that request (same chunking, embedding and retrieval as the built-in exam), deleted afterwards |
| `dataset` | No key typed **and** the sheet's answers match the built-in exam | The persistent built-in collection |
| `open` | No key typed and the sheet is something else | No key: the question is read off the sheet, the model grades from its own knowledge, every result is flagged **"No answer key – lower confidence"** |

To decide `dataset` vs `open`, each short answer is compared with the **same-numbered** built-in chunk by cosine
distance, and a majority must be closer than `rag.match_max_distance`. This stops a different exam's "Q21" from being
graded against the Data Science key. The threshold was **calibrated locally with the real bge-small model**: real
dataset answers were 0.12–0.29 from their key, answers from other subjects 0.47–0.70, so the threshold is **0.38**.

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

pytest                                 # 101 tests
python scripts/ingest.py --reset       # build ChromaDB (mock embeddings)
python app.py --no-share               # http://localhost:7860, click an example sheet
python scripts/benchmark.py --limit 3  # needs data/Student_Pdf locally; writes results/mock/
```

To rebuild the anonymised labels from the raw dataset: put `Teacher_manual_marks_Anonymized.csv`, `Student_Pdf/` and
`Corrected_Pdf/` in `data/` and run `python scripts/prepare_data.py`.

## 7. Using your own question paper

The app is not limited to the built-in exam. Upload **any** handwritten answer sheet (PDF, scan or phone photo,
any subject), then optionally open **"Your own question paper"**:

| Field | Example | Notes |
|---|---|---|
| **Question(s)** | `1. What is photosynthesis?`<br>`2. Which gas do plants absorb? A. O2 B. CO2` | Numbered `1.`, `1)`, `Q1:`; one unnumbered question = question 1 |
| **Answer key / model answer** | `1. Plants make glucose from CO2 and water using sunlight.`<br>`2. B` | A single letter A-D = multiple choice (exact match) |
| **Max marks** | `5` · `4, 1` · `1: 4, 2: 1` | One value for all, one per question, or by number. Default: 1 for MCQ, 5 otherwise |

What happens:

1. **With an answer key**, the questions and keys become RAG chunks in a **temporary ChromaDB collection** for that
   request only. Answers are retrieved and graded exactly like the built-in exam, then the collection is deleted.
   The table shows *Key source: your key*.
2. **A question with no model answer**, or an answer on the sheet whose number is not in your key, is graded with
   the model's own knowledge, using the question you typed or the one read from the sheet.
3. **With no fields filled**, the app checks whether the sheet is the built-in Data Science exam (see
   [How RAG is used](#4-how-rag-is-used)). If it isn't, the VLM reads each question (and any printed marks such as
   `[5 marks]`) from the image and the LLM grades with its own knowledge. Only **Max marks** is used in this mode,
   as the default for questions without printed marks.
4. Every result graded without a key is marked **"No answer key – lower confidence"**: in the table (*Key source*),
   in the JSON (`low_confidence: true`, `key_source: "model_knowledge"`), and on the annotated image (`*` next to
   the marks plus a header note). If neither a key nor the question text is available, the answer is **not guessed**:
   it is flagged `needs_review`.

**Phone photos** go through extra preprocessing:
- EXIF rotation
- page-edge detection and perspective warp (snapped to A4 proportions)
- shadow / uneven-lighting removal, applied only when the background brightness varies
- a trained orientation classifier for sideways or upside-down pages (PaddleOCR PP-LCNet, real mode)
- downscaling very large images to a 2339 px long side

HEIC/HEIF photos are supported through `pillow-heif`.

| Phone photo (input) | Annotated result (custom key, Q4 not in key) |
|---|---|
| ![phone photo](docs/images/phone_photo_input.png) | ![annotated](docs/images/custom_key_phone_photo_mock.png) |

*(MOCK-mode demo: the transcription is faked, but preprocessing, temporary RAG collection, grading flow and
annotation are real. Generated in `tests/test_own_paper.py`.)*

**Tips for good results:** photograph the page flat, filling most of the frame on a darker background, in even
light; keep question numbers visible; give a model answer with the key points you expect. Partial credit follows those points.

**MOCK mode with your own image:** put a `<file>.mock.json` next to the image (`{"0": [{"question_no": 1,
"question_text": "...", "answer": "..."}]}`) to fake the transcription; everything else runs for real.

## 8. Run on Kaggle (real models, GPU T4 x2)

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
!python scripts/benchmark.py --mcq-only --limit 10 --debug   # MCQ reading per source (before/after), no grading
!python scripts/benchmark.py --limit 3 --debug               # + results/debug/<sheet>_compare.csv and <sheet>.json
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

## 9. Benchmark results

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

## 10. Sample output

Annotated pages from a **MOCK-mode** run on `data/samples/Student_1.pdf`: real annotation code on the real scan,
but fake grades. The side panel keeps notes off the handwriting; page 1 carries the boxed total.

| Page 1 (MCQs + Q21) | Page 2 (short answers) |
|---|---|
| ![annotated page 1](docs/images/annotated_page1_mock.png) | ![annotated page 2](docs/images/annotated_page2_mock.png) |

*Screenshot placeholder: Gradio app with real-model results (add `docs/images/app.png` after the Kaggle run).*

## 11. Project structure

```
app.py                     Gradio app (share=True)
config.yaml                all settings + model profiles
src/
  config.py                settings loading (YAML + env), logging
  schemas.py               Pydantic v2 models (chunks, transcription, grade JSON, report)
  preprocess.py            PDF/photo loading, EXIF, perspective flatten, shadows, orientation, deskew, contrast
  ocr.py                   PaddleOCR / OpenCV line boxes + answer-region matching
  vlm.py                   pluggable model layer (transformers / mock), JSON + retries
  reader.py                per-page transcription -> answers per question
  rag.py                   parsing, embeddings, ChromaDB ingest + retrieval (+ temporary per-request collections)
  custom_key.py            parse a teacher-typed question paper / answer key / max marks
  grader.py                MCQ exact match, RAG-grounded grading, no-key fallback, overall feedback
  annotate.py              annotated PNGs
  pipeline.py              Evaluator: end-to-end orchestration
  mcq.py                   dedicated MCQ reading: crop + OCR + page readers, letter rules, combine
  mock_data/               transcriptions of the 2 sample sheets (MOCK mode)
prompts/                   transcribe / read_mcq / grade / grade_batch / grade_no_key / overall / read_teacher_marks
scripts/                   prepare_data.py, ingest.py, benchmark.py
tests/                     101 pytest tests (MOCK mode)
notebooks/kaggle_run.ipynb end-to-end Kaggle run
data/                      questions, answer key, rubric notes, anonymised marks, 2 sample sheets
results/                   benchmark.csv, summary.md (real runs only; mock runs go to results/mock/)
```

## 12. Limitations

- **Qwen3-VL is untested locally**: the laptop has no GPU, so the transformers path runs for the first time on Kaggle.
  PaddleOCR (line boxes, ~2-3 s/page on CPU, page orientation 22/24 rotations restored) and bge-small (threshold
  calibration) **were** run locally on CPU; everything else is covered by 61 MOCK-mode tests.
- Handwriting transcription errors carry through to grading. Very messy writing, crossed-out text and
  answers squeezed into margins are the hardest cases.
- Answer-region matching relies on OCR recognising the written question number. When it can't, regions are
  estimated from indentation and answer length, so a mark can land a line too high or low.
- The short-answer answer keys are one sentence long. The added rubric notes are my interpretation and may differ
  from how this teacher marked. Teacher marking is itself noisy (see the dataset notes).
- Speed: per sheet, one VLM call per non-blank page, 1-2 MCQ crop calls, one grading call per 8 short answers and one
  overall call, spread over 2 GPUs. The < 90 s/sheet target is untested until the next Kaggle run.
- MCQ OCR is erratic on this handwriting (see the table above); the VLM crop reader is expected to do most of the work.
- PaddleOCR on Kaggle failed with `ModuleNotFoundError: No module named 'langchain.docstore'`. PaddleX imports
  `langchain.docstore` / `langchain.text_splitter` whenever **any** langchain is installed (only for its RAG retriever,
  unused here), and Kaggle ships langchain 1.x, which removed them. Pinning langchain 0.3 would downgrade Kaggle's
  langchain-core, so instead `src/ocr.py` registers those names right before importing PaddleOCR, pointing at the
  real classes in `langchain_core` / `langchain_text_splitters` (or placeholders). Reproduced and verified locally with
  langchain 1.5.2 ± langchain-community 0.4.2: plain `import paddleocr` fails, the app's import works and OCR runs.
  The import also logs the real exception, runs before torch and is never retried. Without PaddleOCR the app falls
  back to OpenCV line boxes and the `ocr` MCQ reader is empty.
- **Grades without an answer key are less reliable**: they depend on the model's own subject knowledge and on reading
  the question correctly from the sheet. They are always flagged, and should be reviewed.
- Built-in-exam detection uses short answers (or a page of MCQ letters). A sheet with only one or two very short
  answers may be classed as "open" and graded without the built-in key; typing the key avoids this.
- Rotation: sideways/upside-down pages are fixed by EXIF or the PaddleOCR classifier (real mode). A hand-made
  ink-profile heuristic was tested on the dataset and rejected as unreliable, so MOCK mode only applies EXIF.
- Perspective correction needs the page edges to be visible against a darker background; a photo of a page on a white
  table is only de-shadowed and deskewed.
- English prompts and OCR (other languages need a different PaddleOCR recogniser and translated prompts).

## 13. Future work

- **FastAPI backend** with async jobs, so a frontend or LMS can submit sheets.
- **Docker** image (CUDA base) for one-command deployment.
- **vLLM serving** (batched, paged attention) to cut seconds per sheet; it plugs in as another `VisionLanguageModel` backend.
- **Fine-tuning** Qwen3-VL (LoRA) on more labelled answer sheets for both transcription and grading calibration.
- **Multi-language** support (PaddleOCR + Qwen3-VL are multilingual; prompts and rubrics would need translations).
- Teacher-in-the-loop review UI: edit a mark, then store the correction as new few-shot / training data.
