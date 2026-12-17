"""Expose client-safe support tools over the official MCP SDK."""

import argparse
import asyncio
import logging
import sys
from collections.abc import Callable
from contextlib import redirect_stdout
from pathlib import Path
from typing import Annotated, Any, Literal

from anyio import CancelScope, to_thread
from jsonschema import ValidationError
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.server.stdio import stdio_server
from pydantic import BaseModel, ConfigDict, Field
from pydantic.json_schema import SkipJsonSchema

from .access_control import build_ticket_view
from .mcp_http import CONTAINER_BIND, LOOPBACK_HOST, http_application, transport_security
from .mcp_search import public_search
from .pipeline import PredictionPipeline
from .prediction_io import _build_pipeline, close_pipeline
from .prompts import TICKET_TEXT_LIMITS
from .retriever import HybridRetriever
from .schemas import is_ticket_id, validate_ticket_input

LOGGER = logging.getLogger(__name__)
MODULE_LIMIT = 80
MAX_RESULTS = 10
INVALID_ARGUMENTS = "Invalid tool arguments."
UNAVAILABLE = "The support tool is temporarily unavailable."


class TicketInput(BaseModel):
    """Describe the ticket at discovery time, with integration-specific size limits."""

    model_config = ConfigDict(extra="forbid", strict=True)

    ticket_id: str = Field(pattern=r"^T-[0-9]{4,6}$")
    created_at: str = Field(max_length=64, json_schema_extra={"format": "date-time"})
    client_id: str = Field(max_length=128)
    subject: str = Field(max_length=TICKET_TEXT_LIMITS["subject"])
    description: str = Field(max_length=TICKET_TEXT_LIMITS["description"])
    priority: Literal["P1", "P2", "P3", "P4"] | SkipJsonSchema[None] = None
    module: str | None = Field(default=None, max_length=MODULE_LIMIT)
    attachments_text: str | None = Field(default=None, max_length=TICKET_TEXT_LIMITS["attachments_text"])


class SupportServices:
    """Open services only when a tool needs them and serialize model access."""

    def __init__(self, retriever_factory, pipeline_factory):
        self._retriever_factory = retriever_factory
        self._pipeline_factory = pipeline_factory
        self._retriever = None
        self._pipeline = None
        self._lock = asyncio.Lock()

    def _get_retriever(self):
        if self._retriever is None:
            self._retriever = self._retriever_factory()
        return self._retriever

    async def search(self, query: str, module_hint: str | None, top_k: int) -> dict:
        async with self._lock:
            return await to_thread.run_sync(self._search, query, module_hint, top_k)

    def _search(self, query: str, module_hint: str | None, top_k: int) -> dict:
        return {"results": public_search(self._get_retriever(), query, module_hint, top_k)}

    async def analyze(self, ticket: dict) -> dict:
        async with self._lock:
            if self._pipeline is None:
                self._pipeline = await to_thread.run_sync(self._pipeline_factory, self._get_retriever)
            prediction = await self._pipeline.predict(ticket)
            return build_ticket_view(prediction, role="client")

    async def close(self) -> None:
        with CancelScope(shield=True):
            async with self._lock:
                if self._pipeline is not None:
                    await close_pipeline(self._pipeline)
                    self._pipeline = None


class _SafeToolError(ToolError):
    """An error message provided by this module for client consumption."""


class SupportMCP(FastMCP):
    """Apply the same tool argument and error boundary on both transports."""

    _arguments = {
        "search_knowledge_base": {"query", "module_hint", "top_k"},
        "analyze_ticket": {"ticket"},
    }

    def __init__(self, services: SupportServices, *, host: str, port: int):
        self.services = services
        super().__init__(
            "FIPL Support Ticket Assistant",
            log_level="WARNING",
            host=host,
            port=port,
            transport_security=transport_security(host, port),
            streamable_http_path="/mcp",
            stateless_http=True,
            json_response=True,
            max_request_body_size=64 * 1024,
        )

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        allowed = self._arguments.get(name)
        if allowed is None or not isinstance(arguments, dict) or arguments.keys() - allowed:
            raise ToolError(INVALID_ARGUMENTS)
        # FastMCP can otherwise decode a JSON-looking string into a nested object.
        if name == "analyze_ticket" and not isinstance(arguments.get("ticket"), dict):
            raise ToolError(INVALID_ARGUMENTS)
        try:
            return await super().call_tool(name, arguments)
        except ToolError as error:
            # FastMCP wraps callback/validation errors and may include input values.
            cause = error.__cause__
            message = str(cause) if isinstance(cause, _SafeToolError) else INVALID_ARGUMENTS
            raise ToolError(message) from None

    async def run_stdio_async(self) -> None:
        # The SDK captures the original UTF-8 protocol stream before we
        # divert incidental Python stdout from libraries to stderr.
        async with stdio_server() as (read_stream, write_stream):
            with redirect_stdout(sys.stderr):
                try:
                    await self._mcp_server.run(
                        read_stream, write_stream, self._mcp_server.create_initialization_options(),
                    )
                finally:
                    await self.services.close()


def _make_pipeline(retriever_factory: Callable[[], HybridRetriever]) -> PredictionPipeline:
    return _build_pipeline(retriever_factory=retriever_factory)


def create_server(
    *,
    host: str = LOOPBACK_HOST,
    port: int = 8000,
    retriever_factory: Callable[[], HybridRetriever] = HybridRetriever,
    pipeline_factory: Callable[[Callable[[], HybridRetriever]], PredictionPipeline] = _make_pipeline,
) -> SupportMCP:
    """Register tools once. Factories also allow offline clients to exercise them."""
    services = SupportServices(retriever_factory, pipeline_factory)
    server = SupportMCP(services, host=host, port=port)

    @server.tool()
    async def search_knowledge_base(
        query: Annotated[str, Field(strict=True, min_length=1, max_length=1000)],
        module_hint: Annotated[str | None, Field(strict=True, max_length=MODULE_LIMIT)] = None,
        top_k: Annotated[int, Field(strict=True, ge=1, le=MAX_RESULTS)] = 5,
    ) -> dict[str, Any]:
        """Find approved, client-safe guidance from module notes."""
        if not query.strip():
            raise _SafeToolError(INVALID_ARGUMENTS)
        try:
            return await services.search(query.strip(), module_hint, top_k)
        except Exception as error:
            LOGGER.warning("MCP search failed (%s)", type(error).__name__)
            raise _SafeToolError(UNAVAILABLE) from None

    @server.tool()
    async def analyze_ticket(ticket: TicketInput) -> dict[str, Any]:
        """Analyze one support ticket and return the client view."""
        record = ticket.model_dump(exclude_unset=True)
        try:
            validate_ticket_input(record)
            if not is_ticket_id(record["ticket_id"]):
                raise _SafeToolError(INVALID_ARGUMENTS)
        except ValidationError:
            raise _SafeToolError(INVALID_ARGUMENTS) from None
        try:
            return await services.analyze(record)
        except Exception as error:
            LOGGER.warning("MCP analysis failed (%s)", type(error).__name__)
            raise _SafeToolError(UNAVAILABLE) from None

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transport", choices=("stdio", "streamable-http"), default="stdio")
    parser.add_argument("--host", choices=(LOOPBACK_HOST,), default=LOOPBACK_HOST)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--container-http", action="store_true",
        help="Enable a Docker bridge listener for an explicitly loopback-published port",
    )
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.container_http and (
        args.transport != "streamable-http" or not Path("/.dockerenv").is_file()
    ):
        parser.error("--container-http requires Streamable HTTP inside Docker")

    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    # SDK protocol parse errors can contain raw user input in their log message.
    logging.getLogger("mcp.server.lowlevel.server").disabled = True
    logging.getLogger("mcp.server.transport_security").disabled = True
    server = create_server(host=args.host, port=args.port)
    if args.transport == "stdio":
        server.run(transport="stdio")
    else:
        import uvicorn

        with redirect_stdout(sys.stderr):
            uvicorn.run(
                http_application(server, container_http=args.container_http),
                host=CONTAINER_BIND if args.container_http else LOOPBACK_HOST, port=args.port,
                proxy_headers=False, access_log=False, ws="none",
            )


if __name__ == "__main__":
    main()
