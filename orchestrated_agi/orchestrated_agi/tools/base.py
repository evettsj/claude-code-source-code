"""Abstract Tool interface and shared Pydantic models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

import jsonschema
from pydantic import BaseModel


class ToolSpec(BaseModel):
    name: str
    description: str
    parameters: dict  # JSON Schema object
    returns: str = "string"


class ToolResult(BaseModel):
    success: bool
    output: str
    error: Optional[str] = None
    metadata: dict = {}


class Tool(ABC):
    spec: ToolSpec  # subclasses set this as a class attribute

    def validate_params(self, params: dict) -> dict:
        """Validate params against spec.parameters JSON Schema."""
        try:
            jsonschema.validate(params, self.spec.parameters)
        except jsonschema.ValidationError as e:
            raise ValueError(f"Invalid params for tool '{self.spec.name}': {e.message}")
        return params

    @abstractmethod
    async def execute(self, params: dict) -> ToolResult:
        """Execute the tool with validated params."""
