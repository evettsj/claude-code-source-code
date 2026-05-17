"""Web search tool using DuckDuckGo (no API key required)."""

from __future__ import annotations

import asyncio

from .base import Tool, ToolResult, ToolSpec


class WebSearchTool(Tool):
    spec = ToolSpec(
        name="web_search",
        description="Search the web using DuckDuckGo. Returns titles, URLs, and snippets.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "max_results": {
                    "type": "integer",
                    "description": "Max results to return (default 5)",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
        returns="Markdown-formatted list of search results with title, URL, and snippet.",
    )

    def __init__(self, max_results: int = 5):
        self._default_max = max_results

    async def execute(self, params: dict) -> ToolResult:
        query = params["query"]
        max_results = params.get("max_results", self._default_max)

        def _search():
            try:
                from duckduckgo_search import DDGS
                with DDGS() as ddgs:
                    return list(ddgs.text(query, max_results=max_results))
            except Exception as e:
                return None, str(e)

        results = await asyncio.to_thread(_search)

        if not results:
            return ToolResult(success=True, output="No results found.", metadata={"query": query})

        lines = [f"Search results for: **{query}**\n"]
        for i, r in enumerate(results, 1):
            title = r.get("title", "Untitled")
            href = r.get("href", "")
            body = (r.get("body", "") or "")[:300]
            lines.append(f"{i}. **{title}**\n   URL: {href}\n   {body}\n")

        return ToolResult(
            success=True,
            output="\n".join(lines),
            metadata={"query": query, "result_count": len(results)},
        )
