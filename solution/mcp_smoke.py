"""Discover MCP tools and call knowledge search with a synthetic query."""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client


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


async def _discover_and_search(read, write) -> None:
    async with ClientSession(read, write) as session:
        await session.initialize()
        tools = await session.list_tools()
        print("Tools:", ", ".join(sorted(tool.name for tool in tools.tools)))
        result = await session.call_tool("search_knowledge_base", {
            "query": "Cash book hides cancelled payments",
            "module_hint": "finance",
            "top_k": 2,
        })
        if result.isError or not result.structuredContent or not result.structuredContent["results"]:
            raise RuntimeError("The MCP knowledge search did not return guidance.")
        print(json.dumps(result.structuredContent, indent=2))


async def _run(http: bool) -> None:
    if http:
        # The first search can load the CPU model or initialize keyword fallback.
        timeout = httpx.Timeout(60.0, connect=5.0)
        async with httpx.AsyncClient(trust_env=False, timeout=timeout) as client:
            async with streamable_http_client(
                "http://127.0.0.1:8000/mcp", http_client=client,
            ) as (read, write, _):
                await _discover_and_search(read, write)
        return

    server = StdioServerParameters(
        command=sys.executable,
        args=["-c", "from solution.mcp_smoke import _offline_server; _offline_server()"],
    )
    async with stdio_client(server) as (read, write):
        await _discover_and_search(read, write)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--http", action="store_true", help="Use the local HTTP server on port 8000")
    asyncio.run(_run(http=parser.parse_args().http))
