"""Shared pytest setup: every test runs in MOCK mode (no GPU, no model downloads)."""

import os

os.environ["MOCK_MODELS"] = "1"
