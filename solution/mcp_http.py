"""Loopback transport and header policy for the local MCP endpoint."""

from contextlib import asynccontextmanager

from mcp.server.transport_security import TransportSecuritySettings
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send


LOOPBACK_HOST = "127.0.0.1"


def transport_security(host: str, port: int) -> TransportSecuritySettings:
    if host != LOOPBACK_HOST:
        raise ValueError(f"MCP HTTP requires {LOOPBACK_HOST}")
    if not 1 <= port <= 65535:
        raise ValueError("MCP HTTP port must be between 1 and 65535")
    hosts = [f"{LOOPBACK_HOST}:{port}"]
    if port == 80:
        hosts.append(LOOPBACK_HOST)
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=hosts,
        allowed_origins=[f"http://{name}" for name in hosts],
    )


class _LocalRequests:
    """Reject untrusted peers and ambiguous headers before SDK processing."""

    def __init__(self, app: ASGIApp, settings: TransportSecuritySettings):
        self.app = app
        self.hosts = {host.encode("ascii") for host in settings.allowed_hosts}
        self.origins = {origin.encode("ascii") for origin in settings.allowed_origins}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            peer = scope.get("client")
            headers = scope["headers"]
            hosts = [value for name, value in headers if name == b"host"]
            origins = [value for name, value in headers if name == b"origin"]
            if not peer or peer[0] != LOOPBACK_HOST:
                await PlainTextResponse("Local connections only.", status_code=403)(scope, receive, send)
                return
            if len(hosts) != 1 or hosts[0] not in self.hosts:
                await PlainTextResponse("Invalid Host header.", status_code=421)(scope, receive, send)
                return
            if origins and (len(origins) != 1 or origins[0] not in self.origins):
                await PlainTextResponse("Invalid Origin header.", status_code=403)(scope, receive, send)
                return
        await self.app(scope, receive, send)


def http_application(server) -> ASGIApp:
    """Keep SDK session startup/shutdown and close shared services on exit."""
    app = server.streamable_http_app()
    sdk_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(application):
        try:
            async with sdk_lifespan(application):
                yield
        finally:
            await server.services.close()

    app.router.lifespan_context = lifespan
    return _LocalRequests(app, transport_security(server.settings.host, server.settings.port))
