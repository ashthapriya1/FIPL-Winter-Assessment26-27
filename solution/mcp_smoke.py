"""Discover and call the MCP search tool without Gemini or embedding downloads."""

import asyncio
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def _offline_server() -> None:
    from .mcp_server import create_server
    from .retriever import HybridRetriever

    # Use the same offline keyword path as the prompt-size benchmark.
    with TemporaryDirectory() as folder, patch(
        "solution.retriever._load_embedding_model", side_effect=ImportError,
    ):
        def retriever():
            return HybridRetriever(index_path=Path(folder) / "retrieval.npz")

        create_server(retriever_factory=retriever).run(transport="stdio")


async def _discover_and_search() -> None:
    server = StdioServerParameters(
        command=sys.executable,
        args=["-c", "from solution.mcp_smoke import _offline_server; _offline_server()"],
    )
    async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        tools = await session.list_tools()
        print("Tools:", ", ".join(sorted(tool.name for tool in tools.tools)))
        result = await session.call_tool("search_knowledge_base", {
            "query": "Cash book hides cancelled payments",
            "module_hint": "finance",
            "top_k": 2,
        })
        if result.isError or not result.structuredContent or not result.structuredContent["results"]:
            raise RuntimeError("The offline MCP knowledge search did not return guidance.")
        print(json.dumps(result.structuredContent, indent=2))


if __name__ == "__main__":
    asyncio.run(_discover_and_search())
