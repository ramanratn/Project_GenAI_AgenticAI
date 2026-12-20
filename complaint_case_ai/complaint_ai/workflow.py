from __future__ import annotations

import csv
import logging
from pathlib import Path

from .config import ensure_output_dirs
from .ingestion import eligible_files, extract_text
from .llm import demo_extract, demo_outputs, extract_case, generate_outputs
from .models import ProcessedCase

log = logging.getLogger(__name__)


def _is_exhausted_api_quota(exc: Exception) -> bool:
    """Distinguish exhausted billing quota from a temporary HTTP 429 throttle."""
    code = getattr(exc, "code", None)
    if code in {"insufficient_quota", "credit_balance_exhausted"}:
        return True
    message = str(exc).lower()
    return any(marker in message for marker in (
        "no credits remaining",
        "exceeded your current quota",
        "insufficient_quota",
        "credit_balance_exhausted",
    ))


def process_batch(
    input_dir: Path,
    output_dir: Path,
    api_key: str | None,
    model: str,
    workers: int,
    max_document_chars: int | None = None,
    provider: str | None = None,
) -> tuple[int, int]:
    ensure_output_dirs(output_dir)
    files = eligible_files(input_dir)
    log.info("Found %d eligible document(s) in %s", len(files), input_dir)
    provider = provider or ("openai" if api_key else "demo")
    if provider not in {"demo", "openai", "ollama"}:
        raise ValueError(f"Unsupported provider: {provider}")
    if provider == "openai" and not api_key:
        raise ValueError("OpenAI mode requires OPENAI_API_KEY.")

    client = None
    if provider == "openai":
        from openai import OpenAI
        client = OpenAI(api_key=api_key)

    rows: list[dict] = []
    succeeded = failed = 0
    for index, path in enumerate(files):
        log.info("Processing %s", path.name)
        try:
            source = extract_text(path, max_chars=max_document_chars)
            if provider == "demo":
                extracted = demo_extract(source)
                email, summary = demo_outputs(extracted)
                mode = "demo (no LLM)"
            else:
                extracted = extract_case(client, model, source, provider)
                email, summary = generate_outputs(client, model, extracted, source, workers, provider)
                mode = f"{provider}:{model}"
            result = ProcessedCase(source_file=path.name, processing_mode=mode, extraction=extracted,
                                   customer_email=email, case_summary=summary)
            stem = path.stem
            (output_dir / "structured_data" / f"{stem}.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
            (output_dir / "customer_emails" / f"{stem}.md").write_text(email + "\n", encoding="utf-8")
            (output_dir / "case_summaries" / f"{stem}.md").write_text(summary + "\n", encoding="utf-8")
            rows.append({"source_file": path.name, "processing_mode": mode, "processing_status": "success", **extracted.model_dump()})
            succeeded += 1
            log.info("Completed %s", path.name)
        except Exception as exc:
            failed += 1
            error = f"{type(exc).__name__}: {exc}"
            quota_exhausted = _is_exhausted_api_quota(exc)
            ollama_unavailable = provider == "ollama" and isinstance(exc, (ConnectionError, RuntimeError))
            stop_batch = quota_exhausted or ollama_unavailable
            if quota_exhausted:
                log.error("API credits/quota are exhausted while processing %s; stopping the batch.", path.name)
            elif ollama_unavailable:
                log.error("Local Ollama is unavailable or the model is missing while processing %s; stopping the batch.", path.name)
            else:
                log.exception("Failed %s", path.name)
            (output_dir / "errors" / f"{path.stem}.txt").write_text(error + "\n", encoding="utf-8")
            rows.append({"source_file": path.name, "processing_mode": "n/a", "processing_status": "error", "error": error})
            if stop_batch:
                stop_message = (
                    "Not processed: batch stopped because the API reported exhausted credits/quota on a previous file."
                    if quota_exhausted else
                    "Not processed: batch stopped because local Ollama was unavailable or the selected model was missing."
                )
                for pending_path in files[index + 1:]:
                    rows.append({"source_file": pending_path.name, "processing_mode": "n/a",
                                 "processing_status": "not_processed", "error": stop_message})
                break

    fields = ["source_file", "processing_mode", "processing_status", "customer_name", "email", "phone_number",
              "complaint_category", "issue_description", "resolution_provided", "is_complaint", "escalation_required",
              "supporting_document_available", "overall_case_status", "error"]
    with (output_dir / "final_report.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    log.info("Batch complete: %d succeeded, %d failed. Report: %s", succeeded, failed, output_dir / "final_report.csv")
    return succeeded, failed
