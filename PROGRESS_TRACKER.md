# Progress tracker

Kaggle runs (GPU T4 x2, Qwen3-VL-4B-Instruct fp16) and the errors found, newest first.
Numbers are as reported from each run; "local" = measured on the laptop (CPU, mock VLM or real PaddleOCR).

## Status after the run #3 fixes (commit after `51bab85`)

| Area | State |
|---|---|
| MCQ reading | OCR + full-page vote (crop reader disabled). Run #3: **95%** final |
| PaddleOCR + page orientation | Working on Kaggle since run #3; forced to CPU |
| Annotation | Looks good (run #3); ungraded questions now shown as amber "?" / "review", excluded from the total |
| Model | ONE replica on cuda:0, pages processed sequentially (2-GPU mode optional: `model.parallel: true`) |
| CUDA failures | A fatal CUDA error now stops the sheet and the benchmark immediately with a clear message |
| Short-answer grading | Not yet measured on a clean run (run #3 lost Q21-34 to E8) |
| Speed | Not yet measured on a clean run; stability first (target < 90 s/sheet relaxed) |

## Runs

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
| E5 | 1 | 260 s per sheet | One call per short answer, verbose output | Batch grading, fewer tokens, blank pages skipped, OCR modules used directly (~2-3 s/page) | Partly: 2-GPU parallelism now off by default (E8) |
| E6 | 2 | CUDA OOM on GPU 1 during transcription | Pages sent at 3.9 MP: Qwen3-VL vision attention over ~15k patches, no flash attention on T4 | Pages capped at 1.4 MP, per-GPU lock, `empty_cache` per call, peak memory logged, OOM retry at 60% pixels | **Fixed** (no OOM in run #3) |
| E7 | 2 | `ModuleNotFoundError: langchain.docstore` (PaddleOCR import) | PaddleX imports old langchain modules whenever langchain is installed; Kaggle has langchain 1.x | Compatibility shim before importing PaddleOCR (no langchain pin) | **Fixed** (run #3) |
| E8 | 3 | `CUDA error: an illegal memory access was encountered` at the MCQ crop step; every later GPU call failed | Not pinned down yet (no `CUDA_LAUNCH_BLOCKING` trace). Started in the new MCQ crop call while two model replicas ran in threads; the context is unusable after this error | MCQ crop reader **disabled**; default **one replica on cuda:0, no threads**; Paddle forced to **CPU**; a fatal CUDA error now stops the sheet and the benchmark at once (`CudaFatalError`); `DEBUG_CUDA` / cell 7c to locate it | Mitigated - verify in run #4 |

## Next run (#4) checklist
1. Cell 3b: `paddleocr ... OK`, log shows `PaddlePaddle ... running on CPU`.
2. Cell 5/7 log: `Model ready: 1 replica(s) on ['cuda:0']`, no `CUDA failure` lines.
3. Cell 7: both sheets graded, Q21-35 graded or shown as "pending review" (not 0), totals close to 33 / 23.
4. Cell 7b: MCQ `final` still ~95% with sources `[ocr, page]`.
5. If E8 happens again: fresh session, `DEBUG_CUDA = True`, run cell 7c, send the traceback.
