"""Amane Form Models - Structured representation of inspected browser form fields and proposed mappings."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class InspectedOption:
    """Represents an option in a select dropdown or datalist."""

    value: str
    text: str
    selected: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class InspectedField:
    """Represents a form input control, accessible label, and validation constraints.

    Strictly read-only: does NOT store entered values, passwords, or candidate PII.
    """

    field_id: str
    name: str | None
    element_tag: str  # 'input', 'select', 'textarea', 'button'
    input_type: str  # 'text', 'email', 'tel', 'file', 'select', 'textarea', 'radio', 'checkbox', etc.
    label: str
    accessible_name: str | None = None
    placeholder: str | None = None
    is_required: bool = False
    is_disabled: bool = False
    is_readonly: bool = False
    max_length: int | None = None
    min_length: int | None = None
    pattern: str | None = None
    min_value: str | None = None
    max_value: str | None = None
    accept: str | None = None  # For file uploads, e.g. '.pdf,.docx'
    options: list[InspectedOption] = field(default_factory=list)
    field_group: str | None = None  # e.g. fieldset legend or section heading
    form_id: str | None = None
    dom_selector: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class InspectedForm:
    """Represents an HTML form and its complete field inventory."""

    form_id: str
    name: str | None
    action_url: str
    http_method: str  # 'GET', 'POST', or unusual method
    fields: list[InspectedField] = field(default_factory=list)
    submit_controls: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FieldMappingProposal:
    """Represents a proposed association between an inspected form field and an application package field."""

    field_id: str
    field_label: str
    dom_selector: str
    proposed_package_field: str | None  # e.g. 'candidate_name', 'attachments.tailored_cv_pdf', etc.
    confidence: str  # 'EXACT', 'PROBABLE', 'AMBIGUOUS', 'UNMATCHED'
    matching_evidence: list[str] = field(default_factory=list)
    ambiguity_warnings: list[str] = field(default_factory=list)
    requires_user_review: bool = True
    proposed_value_type: str = "text"  # 'text', 'attachment_path', 'number', 'boolean', 'option'

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
