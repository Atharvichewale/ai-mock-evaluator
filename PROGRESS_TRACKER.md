# Progress tracker

Kaggle runs (GPU T4 x2, Qwen3-VL-4B-Instruct fp16) and the errors found, newest first.
Numbers are as reported from each run; "local" = measured on the laptop (CPU, mock VLM or real PaddleOCR).

Safe rollback point: git tag **`working-v1`** = commit `cb6487f`, the version that ran cleanly on Kaggle (run #4).
`git checkout working-v1` (or `git clone --branch working-v1 ...` in the notebook) to go back.

## Status after the run #4 changes (instructor's flow)

| Area | State |
|---|---|
| App flow | Answer images + test context (questions, answer key, max marks; typed or .txt/.pdf) are the main inputs; built-in exam is only a demo option |
| MCQ reading | OCR + full-page vote; crop reader **removed**. Run #3: **95%** final, OCR 92.5% |
| PaddleOCR + page orientation | Working on Kaggle since run #3; forced to CPU |
| Annotation | Good; ungraded questions shown as amber "?" / "review", excluded from the total |
| Model | ONE replica on cuda:0, sequential pages (2-GPU mode optional, off) |
| CUDA failures | Fatal CUDA error stops the sheet/benchmark at once (E8 did not recur in run #4) |
| Short-answer grading | Run #4: stricter than the teacher (Student_1 **24 vs 33**). Prompts + demo rubric notes changed to teacher-like marking, calibrated on Student_1/2 only - verify in run #5 |
| Speed | Target ~150 s/sheet: one grading call per sheet, smaller token budgets, per-stage timings - verify in run #5 |

## Client requests

- 2026-12-03: client asked for "estimations and requirements of instances we need to use for this setup". Added
  [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) with hardware requirements, AWS instances, the measured Kaggle T4 times
  (46 s for a 1-page sheet, ~235 s for the 4-page exam) and cost estimates per sheet and per day. Also added
  `scripts/estimate_cost.py` and a README section "Deployment & cost". Times on L4 / A10G are not measured yet.

## Runs

### Run #4 (2026-12-02, commit `cb6487f`, tagged `working-v1`)
- Ran cleanly: no CUDA error (E8 fixes held), PaddleOCR + orientation working.
- Grader **stricter than the teacher**: Student_1 total **24 vs 33** (as reported).
- Speed: asked to bring it under ~150 s/sheet (no per-stage timings were logged yet to see where time goes).
- Instructor clarified the flow: the user uploads answer images + the test context; the dataset is only a benchmark.

Changes after run #4 (this commit):
1. UI: answer images (several = one sheet) + Questions / Answer key / Max marks as main inputs; .txt/.pdf upload
   (a file with an "Answer key:" section fills both boxes); built-in demo exam and examples as secondary options.
   The app no longer auto-detects the built-in exam (`mode="context"`).
2. Grading: `prompts/grade_batch.txt` (the prompt actually used) and `prompts/grade.txt` rewritten for teacher-like
   marking; 4 demo-exam rubric notes that contradicted the teacher (Q22, Q28, Q33, Q35) and Q31 aligned. Calibrated
   by comparing the teacher's per-question marks on **Student_1 and Student_2 only** with what they wrote (the run #4
   debug files were not available locally). Chunks now embed only question-identifying text (separation improved:
   dataset answers 0.08-0.24 vs other subjects 0.48+ cosine distance; threshold 0.38 unchanged).
3. MCQ crop reader removed (code, prompt, config, report columns).
4. Speed: written answers graded in one call (batch 16), 90 tokens/answer, overall comment 120 tokens, per-stage timings.
5. Notebook: "Demo" section at the top (cells 1-6, then 11); cell 8 `--limit 4`.
6. README restructured: app flow first; dataset under "Evaluation (benchmark)" with the results table.

### Run #3 (2026-12-01/02, commit `51bab85`)
- MCQ reading: **final 95%**, `ocr` source **92.5%**, `crop` source **0%** (old `page` method: see the run's `mcq_summary.md`).
- PaddleOCR import and page orientation: **working** (E6/E7 fixes confirmed).
- Annotation: looks good.
- **E8**: `CUDA error: an illegal memory access was encountered`, first at the **MCQ crop** step. After it every GPU call
  failed: pages unread, Q21-34 ungraded, totals **12 vs teacher 33** and **12 vs teacher 23** (smoke test, 2 sheets).

### Run #2 (2026-12-01, commit `54878f0`)
- Cell 7 (smoke test) failed: **E6** CUDA OOM on GPU 1 during transcription; **E7** PaddleOCR import error.

### Run #1 (2026-12-01, commit `241e97a` + `0f5ea26`)
- Pipeline worked end to end, accuracy bad: **E1** MCQ reading 45% (Student_1 total 14 vs teacher 33),
  **E2** PaddleOCR "not installed", **E3** PDX re-initialisation, **E4** grader JSON failed 3x on Q27, **E5** 260 s/sheet.

## Errors

| # | Run | Error | Cause | Fix | Status |
|---|---|---|---|---|---|
| E1 | 1 | MCQ letters only 45% correct | Page downscaled to 2 MP; letter formats not handled (`D, All of the mentioned`, `6. B C` corrections, circled numbers / boxed letters, MCQs on the last page) | `src/mcq.py`: OCR line parser (sequence-based numbering, letter rules) + page vote; letter rules shared with the grader | **Fixed**: run #3 final 95% |
| E2 | 1 | PaddleOCR "not installed" | Real `ImportError` was hidden by my error message | Real exception + traceback logged; notebook cell 3b prints it | Fixed (revealed E7) |
| E3 | 1 | `PDX has already been initialized` (orientation) | Failed PaddleOCR import was retried by the orientation classifier | Import PaddleOCR once per process, cache module or error | **Fixed** (run #3) |
| E4 | 1 | Grader JSON invalid 3x on Q27 | Strict parsing / strict consistency checks | JSON repair (fences, truncation, trailing commas, ...), lenient grades normalised, raw output logged, never silently ungraded | Fixed (not re-measured) |
| E5 | 1 | 260 s per sheet | One call per short answer, verbose output | Batch grading, fewer tokens, blank pages skipped, OCR modules used directly (~2-3 s/page); after run #4: one grading call per sheet, smaller budgets, per-stage timings | Partly: 2-GPU parallelism off (E8); target ~150 s, verify in run #5 |
| E6 | 2 | CUDA OOM on GPU 1 during transcription | Pages sent at 3.9 MP: Qwen3-VL vision attention over ~15k patches, no flash attention on T4 | Pages capped at 1.4 MP, per-GPU lock, `empty_cache` per call, peak memory logged, OOM retry at 60% pixels | **Fixed** (no OOM in run #3) |
| E7 | 2 | `ModuleNotFoundError: langchain.docstore` (PaddleOCR import) | PaddleX imports old langchain modules whenever langchain is installed; Kaggle has langchain 1.x | Compatibility shim before importing PaddleOCR (no langchain pin) | **Fixed** (run #3) |
| E8 | 3 | `CUDA error: an illegal memory access was encountered` at the MCQ crop step; every later GPU call failed | Not pinned down yet (no `CUDA_LAUNCH_BLOCKING` trace). Started in the new MCQ crop call while two model replicas ran in threads; the context is unusable after this error | MCQ crop reader **disabled**; default **one replica on cuda:0, no threads**; Paddle forced to **CPU**; a fatal CUDA error now stops the sheet and the benchmark at once (`CudaFatalError`); `DEBUG_CUDA` / cell 7c to locate it | Mitigated - verify in run #4 |
| E9 | 4 | Grader stricter than the teacher (Student_1 24 vs 33) | Strict prompt wording + demo rubric notes stricter than the teacher's marking (e.g. Q33/Q35/Q28) | Teacher-like marking rules in both grading prompts; notes aligned to the teacher on Student_1/2 | Verify in run #5 |

## Next run (#5) checklist
1. Cell 6 (ingest `--reset`) must run: the demo exam's rubric notes and the embedded text changed.
2. Cell 7: Student_1 / Student_2 totals closer to the teacher (33 / 23); log line per sheet shows
   `reading .. grading .. overall .. annotate` seconds; total ~150 s/sheet or less.
3. Cell 7b: MCQ `final` still ~95% (sources `[ocr, page]`, no `crop` column).
4. Cell 8 (4 sheets): fill the README results table from `results/summary.md`.
5. Cell 11: try the app with the biology example and with an uploaded question paper.
6. If anything breaks: `git checkout working-v1` and send the log.
