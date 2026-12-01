# AI Mock Test Evaluator

RAG-based grading of handwritten mock-test answer sheets with open-weight models
(Qwen3-VL + BAAI/bge-small-en-v1.5 + ChromaDB + PaddleOCR).

> Work in progress: full documentation is added in the final build step.

## Quick start (mock mode, CPU)

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows
pip install -r requirements-mock.txt
set MOCK_MODELS=1                                    # PowerShell: $env:MOCK_MODELS="1"
pytest
```
