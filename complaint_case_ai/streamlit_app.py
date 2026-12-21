from __future__ import annotations

import csv
import io
import logging
import os
import tempfile
import zipfile
from pathlib import Path

import streamlit as st

from complaint_ai.workflow import process_batch


APP_TITLE = "AI Complaint Case Processor"
MAX_FILES = 5
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_TOTAL_BYTES = 8 * 1024 * 1024
MAX_DOCUMENT_CHARS = 40_000
ALLOWED_EXTENSIONS = {".txt", ".pdf", ".docx"}
DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

logging.basicConfig(level=logging.WARNING)
st.set_page_config(page_title=APP_TITLE, page_icon="📄", layout="wide")


def clear_session() -> None:
    for key in ("uploads", "live_api_key", "run_requested", "results", "run_error"):
        st.session_state.pop(key, None)
    st.session_state["live_api_key_input"] = ""


def queue_live_run() -> None:
    submitted_key = st.session_state.get("live_api_key_input", "").strip()
    st.session_state["live_api_key_input"] = ""
    if not submitted_key:
        st.session_state["run_error"] = "Enter your API key to use live mode."
        st.session_state.pop("run_requested", None)
        return
    st.session_state["live_api_key"] = submitted_key
    st.session_state["run_requested"] = True


def validate_uploads(uploaded_files) -> tuple[list, str | None]:
    if not uploaded_files:
        return [], "Choose at least one document."
    if len(uploaded_files) > MAX_FILES:
        return [], f"Choose no more than {MAX_FILES} files per batch."

    accepted = []
    total_bytes = 0
    for item in uploaded_files:
        suffix = Path(item.name).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            return [], f"Unsupported file type for {Path(item.name).name}. Use TXT, PDF, or DOCX."
        content = item.getvalue()
        size = len(content)
        if size == 0:
            return [], f"{Path(item.name).name} is empty."
        if size > MAX_FILE_BYTES:
            return [], f"{Path(item.name).name} exceeds the {MAX_FILE_BYTES // (1024 * 1024)} MB per-file limit."
        if suffix == ".pdf" and b"%PDF-" not in content[:1024]:
            return [], f"{Path(item.name).name} does not look like a PDF file."
        if suffix == ".docx":
            try:
                with zipfile.ZipFile(io.BytesIO(content)) as docx_archive:
                    members = docx_archive.infolist()
                    names = {member.filename for member in members}
                    expanded_size = sum(member.file_size for member in members)
                    if "[Content_Types].xml" not in names or "word/document.xml" not in names:
                        return [], f"{Path(item.name).name} is not a valid DOCX document."
                    if len(members) > 500 or expanded_size > 20 * 1024 * 1024:
                        return [], f"{Path(item.name).name} contains too much compressed content."
                    if any(member.file_size > max(1, member.compress_size) * 200 for member in members):
                        return [], f"{Path(item.name).name} has an unsafe compression ratio."
            except (OSError, zipfile.BadZipFile):
                return [], f"{Path(item.name).name} is not a readable DOCX document."
        total_bytes += size
        if total_bytes > MAX_TOTAL_BYTES:
            return [], f"The selected files exceed the {MAX_TOTAL_BYTES // (1024 * 1024)} MB total limit."
        accepted.append((item, suffix))
    return accepted, None


def build_zip(output_dir: Path) -> bytes:
    memory_file = io.BytesIO()
    with zipfile.ZipFile(memory_file, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for folder in ("structured_data", "customer_emails", "case_summaries", "errors"):
            for path in sorted((output_dir / folder).glob("*")):
                if path.is_file():
                    archive.write(path, arcname=f"output/{folder}/{path.name}")
        report = output_dir / "final_report.csv"
        if report.exists():
            archive.write(report, arcname="output/final_report.csv")
    return memory_file.getvalue()


def run_batch(uploaded_files, mode: str, api_key: str | None, model: str) -> dict:
    accepted, validation_error = validate_uploads(uploaded_files)
    if validation_error:
        raise ValueError(validation_error)

    # Generated filenames avoid trusting client-provided paths or archive names.
    with tempfile.TemporaryDirectory(prefix="complaint_case_") as temp_root:
        temp_path = Path(temp_root)
        input_dir = temp_path / "data"
        output_dir = temp_path / "output"
        input_dir.mkdir()
        for index, (uploaded, suffix) in enumerate(accepted, start=1):
            safe_name = f"document_{index:03d}{suffix}"
            (input_dir / safe_name).write_bytes(uploaded.getvalue())

        provider = {"Demo mode": "demo", "Local Ollama": "ollama", "Live OpenAI": "openai"}[mode]
        used_key = api_key if provider == "openai" else None
        succeeded, failed = process_batch(
            input_dir, output_dir, used_key, model, workers=2,
            max_document_chars=MAX_DOCUMENT_CHARS,
            provider=provider,
        )
        report_path = output_dir / "final_report.csv"
        report_text = report_path.read_text(encoding="utf-8-sig") if report_path.exists() else ""
        rows = list(csv.DictReader(io.StringIO(report_text))) if report_text else []
        artifacts: dict[str, dict[str, str]] = {
            "Customer emails": {},
            "Case summaries": {},
            "Structured data": {},
            "File errors": {},
        }
        for folder, label in (
            ("customer_emails", "Customer emails"),
            ("case_summaries", "Case summaries"),
            ("structured_data", "Structured data"),
            ("errors", "File errors"),
        ):
            for path in sorted((output_dir / folder).glob("*")):
                if path.is_file():
                    artifacts[label][path.name] = path.read_text(encoding="utf-8")

        return {
            "mode": "demo (no LLM)" if mode == "Demo mode" else f"{provider}: {model}",
            "succeeded": succeeded,
            "failed": failed,
            "rows": rows,
            "artifacts": artifacts,
            "report": report_text,
            "zip": build_zip(output_dir),
        }


st.title("AI Customer Complaint & Case Processing")
st.write("Upload complaint files to create validated case records, customer email drafts, an internal summary, and a consolidated report.")

with st.expander("Privacy and API billing", expanded=True):
    st.markdown(
        "- **Demo mode:** Processes sample-style labeled fields locally; it does not call an LLM.\n"
        "- **Local Ollama:** Install Ollama and a model first. It uses an LLM running on local system; documents are not sent to OpenAI and there is no API charge.\n"
        "- **Live OpenAI:** Sends document text to OpenAI using the API key you enter. Your API account is billed for usage.\n"
        "- Uploaded files and generated artifacts are held temporarily in this app session in a temporary working directory; the app does not save them to a permanent database.\n"
        "- **Disclaimer:** Use fictional or approved data.\n"
    )

uploaded_files = st.file_uploader(
    "Complaint documents",
    type=["txt", "pdf", "docx"],
    accept_multiple_files=True,
    key="uploads",
    max_upload_size=MAX_FILE_BYTES // (1024 * 1024),
    help=f"Up to {MAX_FILES} documents; {MAX_FILE_BYTES // (1024 * 1024)} MB each and {MAX_TOTAL_BYTES // (1024 * 1024)} MB total.",
)

mode = st.radio("Processing mode", ["Demo mode", "Local Ollama", "Live OpenAI"], horizontal=True)
default_model = DEFAULT_OLLAMA_MODEL if mode == "Local Ollama" else DEFAULT_MODEL
model = st.text_input("Model name", value=default_model, disabled=(mode == "Demo mode"), key=f"model_{mode}")

if mode == "Local Ollama":
    st.info("Local Ollama works only when this Streamlit app is running on the same computer as Ollama. It cannot reach Ollama installed on a visitor's computer from a public cloud deployment.")
    submitted = st.button("Process batch with local Ollama", type="primary")
    if submitted:
        st.session_state["run_requested"] = True
elif mode == "Live OpenAI":
    st.warning("Live mode requires a funded API account. Your uploaded document text and the key you enter below are sent from this app server to OpenAI.")
    with st.form("live_run_form"):
        st.text_input("Your OpenAI API key", type="password", key="live_api_key_input", help="Never put the key in source code, a public repository, or the presentation.")
        consent = st.checkbox("I have permission to process these documents with OpenAI and understand my API account will be billed.")
        submitted = st.form_submit_button("Process batch with OpenAI", on_click=queue_live_run)
    if submitted and not consent:
        st.session_state.pop("run_requested", None)
        st.session_state.pop("live_api_key", None)
        st.error("Confirm the data and billing notice before starting live processing.")
else:
    submitted = st.button("Process batch in demo mode", type="primary")
    if submitted:
        st.session_state["run_requested"] = True

if st.button("Clear uploaded files and results", on_click=clear_session):
    pass

if st.session_state.get("run_requested"):
    key = st.session_state.get("live_api_key") if mode == "Live OpenAI" else None
    try:
        with st.spinner("Processing documents…"):
            result = run_batch(uploaded_files, mode, key, model.strip() or DEFAULT_MODEL)
        st.session_state["results"] = result
        st.session_state.pop("run_error", None)
    except Exception as exc:
        st.session_state["run_error"] = str(exc)
    finally:
        st.session_state.pop("live_api_key", None)
        st.session_state.pop("run_requested", None)

if st.session_state.get("run_error"):
    st.error(st.session_state.pop("run_error"))

result = st.session_state.get("results")
if result:
    st.divider()
    st.subheader("Batch results")
    st.caption(f"Mode: {result['mode']}")
    c1, c2 = st.columns(2)
    c1.metric("Processed successfully", result["succeeded"])
    c2.metric("Failed", result["failed"])

    if result["rows"]:
        st.dataframe(result["rows"], use_container_width=True, hide_index=True)
    if result["report"]:
        st.download_button("Download final_report.csv", result["report"].encode("utf-8-sig"), "final_report.csv", "text/csv")
    st.download_button("Download all outputs (.zip)", result["zip"], "complaint_case_outputs.zip", "application/zip")

    available = {label: files for label, files in result["artifacts"].items() if files}
    if available:
        tabs = st.tabs(list(available))
        for tab, (label, files) in zip(tabs, available.items()):
            with tab:
                filename = st.selectbox(f"Choose {label.lower()} file", list(files), key=f"select_{label}")
                content = files[filename]
                if filename.endswith(".json"):
                    st.code(content, language="json")
                elif filename.endswith(".txt"):
                    st.text(content)
                else:
                    st.markdown(content)
