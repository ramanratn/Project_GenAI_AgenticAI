from __future__ import annotations

import argparse
from pathlib import Path

from .config import configure_logging, load_settings
from .workflow import process_batch


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch process customer complaint documents.")
    parser.add_argument("--input", type=Path, default=Path("data"), help="Folder containing .txt, .pdf, and .docx files")
    parser.add_argument("--output", type=Path, default=Path("output"), help="Folder for generated artifacts")
    parser.add_argument("--workers", type=int, default=None, help="Worker limit for the independent email/summary tasks")
    parser.add_argument("--demo", action="store_true", help="Force deterministic offline demo mode")
    parser.add_argument("--provider", choices=["auto", "demo", "openai", "ollama"], default="auto",
                        help="Model backend; Ollama runs locally and does not need an API key")
    parser.add_argument("--model", default=None, help="Model name (defaults depend on the selected provider)")
    args = parser.parse_args()
    configure_logging()
    settings = load_settings(args.workers)
    provider = "demo" if args.demo else args.provider
    if provider == "auto":
        provider = "openai" if settings.api_key else "demo"
    model = args.model or (settings.ollama_model if provider == "ollama" else settings.model)
    api_key = settings.api_key if provider == "openai" else None
    ok, failed = process_batch(args.input, args.output, api_key, model, settings.workers, provider=provider)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
