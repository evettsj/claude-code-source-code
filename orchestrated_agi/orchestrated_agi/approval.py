"""Human-in-the-Loop approval system.

RiskClassifier categorizes tool calls by risk level. ApprovalGate integrates
with the hooks system to pause and request confirmation before high-risk actions.
"""

from __future__ import annotations

import re
from enum import Enum


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


_HIGH_RISK_TOOLS = {"code_interpreter", "tool_creator"}
_MEDIUM_RISK_TOOLS = {"file_system", "browser", "git"}

_CRITICAL_PATTERNS = [
    r"\brm\s+-rf\b",
    r"\bdrop\s+table\b",
    r"\bdelete\s+from\b",
    r"\btruncate\s+table\b",
    r"\bformat\s+[a-z]:\b",
    r"\bshutdown\b",
    r"\breboot\b",
]
_HIGH_PATTERNS = [
    r"\bsudo\b",
    r"\bchmod\s+777\b",
    r"\bpasswd\b",
    r"\bimport\s+os\b",
    r"\bimport\s+subprocess\b",
    r"\bopen\s*\(.*['\"]w['\"]",
]

_CRITICAL_RE = re.compile("|".join(_CRITICAL_PATTERNS), re.IGNORECASE)
_HIGH_RE = re.compile("|".join(_HIGH_PATTERNS), re.IGNORECASE)

_WRITE_ACTIONS = {"write", "delete", "push", "commit", "create", "overwrite"}


class RiskClassifier:
    """Classify the risk level of a tool call based on name and params."""

    @staticmethod
    def classify(tool_name: str, params: dict) -> RiskLevel:
        params_str = str(params)

        if _CRITICAL_RE.search(params_str):
            return RiskLevel.CRITICAL

        if tool_name in _HIGH_RISK_TOOLS:
            return RiskLevel.HIGH

        if _HIGH_RE.search(params_str):
            return RiskLevel.HIGH

        if tool_name in _MEDIUM_RISK_TOOLS:
            action = str(params.get("action", "")).lower()
            if action in _WRITE_ACTIONS:
                return RiskLevel.HIGH
            return RiskLevel.MEDIUM

        return RiskLevel.LOW

    @staticmethod
    def risk_label(level: RiskLevel) -> str:
        return {
            RiskLevel.LOW: "LOW",
            RiskLevel.MEDIUM: "MEDIUM ⚠",
            RiskLevel.HIGH: "HIGH ⚠⚠",
            RiskLevel.CRITICAL: "CRITICAL ⚠⚠⚠",
        }[level]
