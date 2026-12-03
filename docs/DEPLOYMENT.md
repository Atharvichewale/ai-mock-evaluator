# Deployment requirements and cost estimate

What the AI Mock Test Evaluator needs to run in production, which cloud instances fit, and what it is expected to
cost. Every number is labelled:

- **Measured**: observed on Kaggle (1× NVIDIA Tesla T4, Qwen3-VL-4B-Instruct fp16, pages processed one after another).
- **Estimate**: calculated from the measured numbers or from vendor specifications, and not yet tested at scale.

The whole stack is open-weight (Qwen3-VL, PaddleOCR, bge-small, ChromaDB), so there are no per-call API fees. The
only running cost is the machine.

## A) Hardware requirements

| Component | Minimum | Recommended | Why |
|---|---|---|---|
| GPU | NVIDIA, 16 GB VRAM (T4 or L4), CUDA | 24 GB (L4 or A10G) | Qwen3-VL-4B fp16 weights take **~8.3 GiB** (measured). Peak is **~14 GB** on full A4 pages (measured on Kaggle), with pages capped at 1.4 MP (`generation.page_max_pixels`). A T4 shows ~15 GiB usable, so it fits with little headroom. 24 GB is needed for **Qwen3-VL-8B fp16** (~17 GB weights, estimate) and leaves room for larger images. The T4 has no bf16, so the model runs in fp16. |
| System RAM | 16 GB | 32 GB | Model loading, PaddleOCR, bge-small embeddings, PDF/image preprocessing. Use 32 GB for the 8B model. |
| CPU | 4 vCPU | 8 vCPU | PaddleOCR is forced to run on the CPU for stability (E7/E8 in [PROGRESS_TRACKER.md](../PROGRESS_TRACKER.md)), at ~2–3 s per page. OpenCV preprocessing and PDF rendering are also on the CPU. |
| Disk | 50 GB SSD | 100 GB SSD if both models are kept | Qwen3-VL-4B ~9 GB; 8B ~17 GB; PaddleOCR models and bge-small < 1 GB; Python env with CUDA torch ~8–10 GB; ChromaDB and results are small. |
| Software | Linux (Ubuntu 22.04+), NVIDIA driver + CUDA 12.x, Python 3.11 | Same, packaged in a Docker image | [requirements.txt](../requirements.txt): transformers 4.57.1 (first release with Qwen3-VL), PaddleOCR 3.2 (CPU build), sentence-transformers, ChromaDB, Gradio 5. Python 3.11/3.12 has been used on Kaggle. The `torch` CUDA build comes from the platform and is not pinned. |

The default model profile is `qwen3vl-4b` in [config.yaml](../config.yaml): one copy of the model on `cuda:0`. A
second GPU is not needed. The 2-GPU mode is optional and turned off, because it was less stable (E8). Other profiles
in the same file:

- `qwen3vl-8b-4bit`: 8B in 4-bit on one 16 GB GPU, ~6 GB (estimate).
- `qwen3vl-8b-2gpu`: 8B fp16 split over two 16 GB GPUs.

## B) Recommended cloud instances

AWS, us-east-1, on-demand Linux, prices as of Dec 2026. Prices change by region and over time.

| Instance | GPU | vCPU / RAM | Price/hr (USD) | Use |
|---|---|---|---|---|
| g4dn.xlarge | 1× T4 16 GB | 4 / 16 GB | $0.526 | Cheapest; same GPU as our Kaggle tests |
| **g4dn.2xlarge** | 1× T4 16 GB | 8 / 32 GB | $0.752 | **Recommended T4 option** (more CPU for PaddleOCR, 32 GB RAM) |
| g6.xlarge | 1× L4 24 GB | 4 / 16 GB | $0.805 | Newer and faster GPU; room for larger images |
| g5.xlarge | 1× A10G 24 GB | 4 / 16 GB | $1.006 | For the 8B model (g5.2xlarge if 32 GB RAM is wanted) |

- **Spot instances** cost much less (g4dn.xlarge is often ~$0.23/hr) and suit batch evaluation that can be retried if
  AWS reclaims the machine. They are not a good fit for an interactive app.
- **Indian regions** (ap-south-1, Mumbai) cost somewhat more than us-east-1 for the same instance. They may still be
  preferred because student data stays in India and latency is lower.
- **Other providers:** the same GPUs are available on GCP (T4 / L4 on N1 / G2 machines), Azure (NCasT4_v3, NVadsA10
  v5), and RunPod or Lambda (L4 / A10 / A6000). Requirements are the same; only the price differs.

## C) Measured performance

Kaggle, 1× Tesla T4, Qwen3-VL-4B-Instruct fp16, one model copy, pages one after another. The numbers come from the
Kaggle run logs; the Kaggle output files are not stored in this repo.

| Workload | Time per sheet | Source |
|---|---|---|
| 1-page handwritten sheet, 3 short questions | **46 s** | App demo on Kaggle |
| 4-page exam sheet (35 questions: 20 MCQ + 15 written, 3 non-blank pages) | **~235 s** average (278 s and 192 s) | Benchmark, run #4 |

The time is mostly the vision-language model reading each page and generating the grades. The time per sheet grows
with the number of non-blank pages, how much is written, and how many questions there are. The changes made after
run #4 (one grading call per sheet, smaller token budgets) aim for about 150 s on the full exam; this has not been
measured yet. Each report now also records the seconds taken by each stage: reading, grading, overall comment and
annotation.

## D) Throughput and cost estimates

These are **estimates** built from the measured times in C and the prices in B.

```
sheets/hour  = 3600 / seconds_per_sheet
cost/sheet   = hourly_price / sheets_per_hour
GPU-hours    = sheets_per_day × seconds_per_sheet / 3600
instances    = ceil(GPU-hours / hours_window)
cost/day     = instances × hours_window × hourly_price        (machines kept on for the whole window)
```

Exchange rate used: **1 USD = ₹88** (an assumption; pass `--usd-inr` to change it).
[scripts/estimate_cost.py](../scripts/estimate_cost.py) reproduces every number below:

```
python scripts/estimate_cost.py --sheets-per-day 1000 --hours-window 8
```

**Per sheet on g4dn.xlarge ($0.526/hr), one GPU:**

| Workload | Seconds/sheet | Sheets/hour | Cost/sheet (USD) | Cost/sheet (INR) |
|---|---|---|---|---|
| Full exam (4 pages, 35 questions) | 235 | ~15 | ~$0.034 | ~₹3.0 |
| 1-page test (3 questions) | 46 | ~78 | ~$0.007 | ~₹0.6 |

**Daily scenarios: full exam sheets (235 s each) on g4dn.xlarge ($0.526/hr)**

| Sheets/day | GPU-hours/day | T4 instances, 24 h window | Cost/day, 24 h window | T4 instances, 8 h window | Cost/day, 8 h window |
|---|---|---|---|---|---|
| 100 | 6.5 | 1 | $12.62 (₹1,111) | 1 | $4.21 (₹370) |
| 1,000 | 65.3 | 3 | $37.87 (₹3,333) | 9 | $37.87 (₹3,333) |
| 10,000 | 652.8 | 28 | $353.47 (₹31,106) | 82 | $345.06 (₹30,365) |

- **How to read the table.** "Cost/day" assumes the instances stay on for the whole window.
- **Autoscaling.** If instances shut down when the queue is empty, the floor is GPU-hours × price. That is about
  $3.43 (₹302) a day for 100 sheets, $34 (₹3,022) for 1,000 and $343 (₹30,216) for 10,000.
- **Shorter window.** An 8 h window needs about 3× more instances than a 24 h window, but the daily cost is roughly
  the same, because the same amount of GPU time is bought.
- **Spot.** At ~$0.23/hr, costs fall by roughly 55%, to about $0.015 (₹1.3) per full exam sheet.
- **Not included:** headroom for peaks or retries (add ~20–30%), storage, data transfer, load balancer, and the
  instance hosting the web front end.

## E) Scaling plan

None of the following has been built or tested yet.

1. **Horizontal scaling.** Sheets are independent, so throughput grows almost linearly with the number of GPU
   workers. The plan is a FastAPI front end that puts jobs on a queue (Redis + Celery or RQ), with one worker process
   per GPU that keeps the model loaded.
2. **Faster GPUs.** L4 and A10G are expected to be around 2× faster than the T4 per sheet. This still has to be
   benchmarked: run `scripts/benchmark.py --limit 4` on each and compare seconds per sheet.
3. **vLLM serving.** Serving Qwen3-VL with continuous batching should raise throughput per GPU for many sheets at
   once. The model layer is already pluggable (`backend` in [config.yaml](../config.yaml)).
4. **Cost control.** Use spot instances for overnight batch jobs, and scale workers to zero when the queue is empty.
5. **Accuracy option.** Qwen3-VL-8B fp16 on 24 GB GPUs (g5 / g6), with the `qwen3vl-8b-*` profiles. It is slower and
   more expensive per sheet; its accuracy against the 4B model has not been measured yet.

## F) Limitations of these numbers

- The times were measured on Kaggle's T4 with a **small sample**: two benchmark sheets and one app demo sheet. The
  cost figures are estimates derived from them, not measurements on AWS.
- Times depend on the number of non-blank pages per sheet, how dense the handwriting is, and the number and length of
  the written answers. Re-measure with your own papers before committing to a budget.
- Kaggle T4s and AWS g4dn T4s are the same GPU model, but CPU, disk and driver versions differ, so AWS times can be
  somewhat different.
- Cloud prices change by region and over time; check the provider's price page before ordering.
