from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    api_key: str | None
    model: str
    ollama_model: str
    workers: int


def load_settings(workers_override: int | None = None) -> Settings:
    load_dotenv()
    workers = workers_override or int(os.getenv("MAX_WORKERS", "3"))
    return Settings(
        api_key=os.getenv("OPENAI_API_KEY") or None,
        model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
        workers=max(1, workers),
    )


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def ensure_output_dirs(root: Path) -> None:
    for name in ("structured_data", "customer_emails", "case_summaries", "errors"):
        (root / name).mkdir(parents=True, exist_ok=True)
