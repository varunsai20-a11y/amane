"""Permission model and boundary enforcement for Amane Agent tools (Milestones 6.1 & 6.2).

Classifies actions into:
- Category A: Read-only (safe, automatic within boundary)
- Category B: Reversible local modifications (creation of draft files, local folders)
- Category C: Consequential / external actions (deletions, submissions, external consent)
Strictly enforces confirmation gates for Category C.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import logging
from typing import Any, Callable

logger = logging.getLogger(__name__)


class ToolCategory(str, Enum):
    """Categorization of agent tools by risk and operational impact."""

    CATEGORY_A_READ_ONLY = "CATEGORY_A_READ_ONLY"
    CATEGORY_B_REVERSIBLE = "CATEGORY_B_REVERSIBLE"
    CATEGORY_C_CONSEQUENTIAL = "CATEGORY_C_CONSEQUENTIAL"


class PermissionError(Exception):
    """Base exception for agent permission violations."""


class PermissionDeniedError(PermissionError):
    """Raised when an action is rejected or confirmation is denied."""


class ConfirmationRequiredError(PermissionError):
    """Raised when an operation requires interactive confirmation that was not supplied."""


@dataclass
class AuditRecord:
    """Audit log entry for an executed tool or authorization event."""

    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    tool_name: str = ""
    category: ToolCategory = ToolCategory.CATEGORY_A_READ_ONLY
    arguments: dict[str, Any] = field(default_factory=dict)
    authorized: bool = False
    confirmed_by_user: bool = False
    details: str = ""


class PermissionManager:
    """Enforces central access control, safety policies, and confirmation gates."""

    def __init__(
        self,
        confirmation_callback: Callable[[str, dict[str, Any]], bool] | None = None,
        auto_approve_category_b: bool = True,
    ) -> None:
        """Initialize PermissionManager.

        Args:
            confirmation_callback: Optional callable(prompt_message, context) returning bool.
            auto_approve_category_b: If True, Category B reversible actions execute without prompting.
        """
        self.confirmation_callback = confirmation_callback
        self.auto_approve_category_b = auto_approve_category_b
        self._audit_log: list[AuditRecord] = []

    @property
    def audit_log(self) -> list[AuditRecord]:
        """Read-only access to audit trail."""
        return list(self._audit_log)

    def confirm_file_operation(self, tool: str, path: str) -> bool:
        """Request approval for one exact operation during this synchronous invocation."""
        category = ToolCategory.CATEGORY_B_REVERSIBLE if tool == "write_draft_file" else ToolCategory.CATEGORY_A_READ_ONLY
        arguments = {"file_path": path}
        approved = bool(self.confirmation_callback and self.confirmation_callback(
            f'Allow {tool} once for "{path}"? (yes/no)', {"tool": tool, "args": arguments}
        ))
        self._audit_log.append(AuditRecord(
            tool_name=tool, category=category, arguments=arguments,
            authorized=approved, confirmed_by_user=approved, details="One-off file access",
        ))
        return approved

    def check_authorization(
        self,
        tool_name: str,
        category: ToolCategory,
        arguments: dict[str, Any],
        description: str = "",
        *, private_audit_arguments: bool = False,
    ) -> bool:
        """Evaluate authorization and request confirmation if required.

        Args:
            tool_name: Name of tool being invoked.
            category: ToolCategory level.
            arguments: Tool invocation parameters.
            description: User-facing description of the intended operation.

        Returns:
            True if authorized to proceed.

        Raises:
            PermissionDeniedError: If authorization is denied by policy or user.
            ConfirmationRequiredError: If confirmation is required but no callback is available.
        """
        record = AuditRecord(
            tool_name=tool_name,
            category=category,
            arguments={} if private_audit_arguments else arguments,
            details=description,
        )

        # 1. Category A: Read-Only
        if category == ToolCategory.CATEGORY_A_READ_ONLY:
            record.authorized = True
            self._audit_log.append(record)
            return True

        # 2. Category B: Reversible local actions
        if category == ToolCategory.CATEGORY_B_REVERSIBLE:
            if self.auto_approve_category_b:
                record.authorized = True
                self._audit_log.append(record)
                return True

            # If Category B requires confirmation under strict policy
            if self.confirmation_callback is None:
                record.authorized = False
                self._audit_log.append(record)
                raise ConfirmationRequiredError(
                    f"Action '{tool_name}' ({category.value}) requires confirmation, but no interactive callback is configured."
                )

            prompt = description or f"Amane requests permission to execute '{tool_name}' with parameters {arguments}."
            confirmed = self.confirmation_callback(prompt, {"tool": tool_name, "args": arguments})
            record.confirmed_by_user = confirmed
            record.authorized = confirmed
            self._audit_log.append(record)
            if not confirmed:
                raise PermissionDeniedError(f"User denied permission for action '{tool_name}'.")
            return True

        # 3. Category C: Consequential actions (Mandatory Confirmation)
        if category == ToolCategory.CATEGORY_C_CONSEQUENTIAL:
            if self.confirmation_callback is None:
                record.authorized = False
                self._audit_log.append(record)
                raise ConfirmationRequiredError(
                    f"Consequential action '{tool_name}' strictly requires user confirmation, "
                    "but no interactive callback is available."
                )

            prompt = (
                f"[SECURITY CONFIRMATION REQUIRED]\n"
                f"Action: {tool_name}\n"
                f"Description: {description or 'Perform consequential action'}\n"
                f"Parameters: {arguments}\n"
                f"Do you authorize Amane to proceed? (yes/no)"
            )
            confirmed = self.confirmation_callback(prompt, {"tool": tool_name, "args": arguments})
            record.confirmed_by_user = confirmed
            record.authorized = confirmed
            self._audit_log.append(record)
            if not confirmed:
                raise PermissionDeniedError(
                    f"Consequential action '{tool_name}' was explicitly rejected by the user."
                )
            return True

        record.authorized = False
        self._audit_log.append(record)
        raise PermissionDeniedError(f"Unknown tool category '{category}'.")
