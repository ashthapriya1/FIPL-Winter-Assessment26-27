# MCP integration

The local MCP server exposes two client-facing tools for the FIPL Support Ticket Assistant. Both transports use the same tool handlers. The official MCP Python SDK is pinned to version 1.29.1, which supports Python 3.10. [SDK documentation](https://py.sdk.modelcontextprotocol.io/v1/) · [PyPI release](https://pypi.org/project/mcp/1.29.1/)

## Install and start

From the repository root in Git Bash, use the existing project virtual environment.

```bash
source .venv/Scripts/activate
python -m pip install -r requirements.txt
```

**Stdio** is the default. Configure the MCP client to launch the command below. The client owns the process and exchanges protocol messages over stdin and stdout. Server diagnostics go to stderr.

```bash
python -m solution.mcp_server
```

Example stdio client configuration. Use absolute paths for your checkout and virtual environment and configure the client's working directory to the repository root where supported. Client configuration keys vary by application.

```json
{
  "mcpServers": {
    "fipl": {
      "command": "D:/AI-Projects/FIPL-Winter-Assessment26-27/.venv/Scripts/python.exe",
      "args": ["-m", "solution.mcp_server"],
      "cwd": "D:/AI-Projects/FIPL-Winter-Assessment26-27"
    }
  }
}
```

**Streamable HTTP** uses a local listener. Start the process yourself, then connect the client to `http://127.0.0.1:8000/mcp`. The host and port flags are optional and default to the values shown below.

```bash
python -m solution.mcp_server --transport streamable-http --host 127.0.0.1 --port 8000
```

Example URL-based configuration for clients that accept the `type` and `url` keys.

```json
{
  "mcpServers": {
    "fipl": {
      "type": "streamable-http",
      "url": "http://127.0.0.1:8000/mcp"
    }
  }
}
```

The host flag accepts only `127.0.0.1`. Configure the existing `MODEL_API_KEY` in the launched process's environment to enable Gemini analysis. Use your client's secret management or an inherited environment. Search and the offline smoke test need no API key.

## Tools

### `search_knowledge_base`

Takes a non-blank `query` of at most 1,000 characters, an optional `module_hint` of at most 80 characters, and an optional integer `top_k` from 1 to 10 (default 5). The module hint influences ranking without restricting results. The tool uses the existing hybrid retriever, with its keyword-only fallback. Gemini is never called.

```json
{"query":"Cash book hides cancelled payments","module_hint":"finance","top_k":2}
```

Example result from the offline index. A score describes relative retrieval relevance. The tool may return fewer results than requested, including an empty list, when it finds no approved guidance tied to a relevant module-note passage.

```json
{
  "results": [
    {
      "source_id":"MOD-FINANCE",
      "source_type":"module_note",
      "relevance":0.5604395604395604,
      "summary":"Turn on Show cancelled to review cancelled payments separately from paid amounts."
    }
  ]
}
```

### `analyze_ticket`

Takes one `ticket` object and validates it against the original ticket input schema. The MCP boundary limits subject, description and attachment text to 400, 3,000 and 1,500 characters. Module hints, client IDs and timestamps are limited to 80, 128 and 64 characters. Extra arguments and ticket fields are rejected. The existing prediction pipeline handles classification, grounding and manual fallback. The access-control renderer always returns the client view.

```json
{
  "ticket": {
    "ticket_id":"T-98001",
    "created_at":"2026-12-01T10:00:00Z",
    "client_id":"C-SYNTHETIC",
    "subject":"Inventory processing has stopped",
    "description":"The nightly valuation job is stalled and blocks stock posting.",
    "module":"inventory"
  }
}
```

Example client response when the pipeline routes a supported repair to the technical team.

```json
{
  "ticket_id":"T-98001",
  "visibility":"technical_restricted",
  "requires_technical_team":true,
  "solution":{"summary":"This issue has been escalated to the technical team.","steps":[],"audience":"client"}
}
```

Direct cases can contain approved troubleshooting steps. Manual cases can contain a safe clarification template. Technical repairs, historical record IDs, internal citations, raw source excerpts and prediction diagnostics stay internal. Server-side dependency failures outside the normal pipeline fallback return a generic tool error.

## Offline verification

```bash
python -m solution.mcp_smoke
python -m pytest -q
```

The smoke command launches an actual stdio server and lists both tools before calling search with a synthetic query. It uses a temporary index and forces keyword-only retrieval for repeatability. The degraded-retrieval warning is expected. Both transport tests use the official client SDK and run without Gemini requests.

## Local security boundary

- Both tools treat arguments and sources as untrusted. Search exposes only approved public wording supported by a relevant passage from a recognized module note. Ticket analysis exposes the existing client allowlist. Caller-supplied roles, users and developer assignments cannot grant access.
- The HTTP listener binds only to `127.0.0.1`, checks the connecting peer and exact Host, and checks exact same-server Origin whenever the header is present. Local native clients can omit Origin. Duplicate Host or Origin values are rejected, forwarded headers are ignored, and the SDK's DNS-rebinding protection is enabled. There is no permissive CORS policy.
- Services initialize on first use and share one retriever per process. A lock serializes tool access to the shared retriever and predictor, so concurrent calls can wait for earlier requests. HTTP limits request bodies to 64 KiB and uses stateless sessions. The process closes its prediction client at shutdown.
- Loopback and Host/Origin checks do not authenticate local programs. Anyone who can connect locally can use the client-safe tools, and analysis may spend the configured Gemini quota and send ticket data to Gemini. Keep standard input, the loopback listener, internal data and credentials restricted to the trusted local environment. Avoid exposing the endpoint through a reverse proxy, port forward or tunnel.

A remote deployment needs authenticated clients and server-side, per-request authorization for tenant, ticket and source access. Identities, roles and ticket assignments must come from verified claims and trusted records. It also needs HTTPS with certificate validation, controlled ingress, rate limits and quotas, safe audit logging, managed secrets and a reviewed data-handling policy for model calls. Review those controls before enabling any remote endpoint. [MCP transport security guidance](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports)
