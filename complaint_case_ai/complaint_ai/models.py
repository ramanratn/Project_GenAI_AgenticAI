from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class CaseExtraction(BaseModel):
    """Normalized business case fields; unknown information is represented as null."""

    model_config = ConfigDict(extra="forbid")

    customer_name: str | None = Field(description="Customer's name, if stated")
    email: str | None = Field(description="Customer email address, if stated")
    phone_number: str | None = Field(description="Customer phone number, if stated")
    complaint_category: str = Field(description="Short category, or 'Unknown' if unclear")
    issue_description: str = Field(description="Faithful concise description of the reported issue")
    resolution_provided: str | None = Field(description="Resolution already provided; null if none stated")
    is_complaint: bool = Field(description="Whether the document describes a customer complaint")
    escalation_required: bool = Field(description="True only when escalation is explicitly required or clearly indicated")
    supporting_document_available: bool = Field(description="Whether the source says a supporting document/attachment is available")
    overall_case_status: str = Field(description="Status stated or safely inferred from the source")


class ProcessedCase(BaseModel):
    source_file: str
    processing_mode: str
    extraction: CaseExtraction
    customer_email: str
    case_summary: str
