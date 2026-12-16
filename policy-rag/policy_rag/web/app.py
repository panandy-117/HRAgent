"""FastAPI web app for the HR policy assistant.

    uvicorn policy_rag.web.app:app --port 8000        (or: python -m policy_rag.web)

Endpoints
    GET  /          chat UI (static page, no external assets)
    POST /chat      {message, employee_id?, history?} -> answer, status, citations[], tool_calls[], backend, elapsed_ms
    GET  /health    app status + MCP connectivity (live MCP ping); HTTP 200 when ok, 503 when degraded
    GET  /employees demo identities for the UI's "signed in as" dropdown (MOCK data)
    GET  /tools     the tools discovered over MCP

Architecture: the app owns ONE long-lived MCP client session (a stdio subprocess running policy_rag.mcp_server, or a
Streamable HTTP URL). Each /chat request gets a scoped view of that session with its own trace, so concurrent requests
share the connection but never each other's tool-call records. Every tool call, including the ones in the UI's
trace, goes through MCP.
"""
from __future__ import annotations

import asyncio
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from .. import mock_hr
from ..agent import AgentResult, ClaudeAgent, MCPToolClient, OfflineAgent
from .present import extract_citations, trace_view

STATIC = Path(__file__).parent / "static"
CHAT_TIMEOUT_S = float(os.environ.get("CHAT_TIMEOUT_S", "60"))
PING_TIMEOUT_S = 3.0
# error text of a failed MCP call that means "the connection is gone" (as opposed to a tool-level validation error)
_TRANSPORT_ERR = re.compile(r"(Closed|Broken|EOF|Connection|Timeout|Disconnected|Transport)", re.I)


# ---------------------------------------------------------------------------------------------- MCP connection owner

class MCPHub:
    """Keeps one MCP session open for the life of the app.

    The session is opened and closed by a single background task (anyio-based transports must be exited by the task
    that entered them), which also lets request handlers ask for a reconnect without touching the session's scopes."""

    def __init__(self, server_url: Optional[str] = None, env: Optional[dict[str, str]] = None):
        self.server_url, self.env = server_url, env
        self.client: Optional[MCPToolClient] = None
        self.error: Optional[str] = None
        self.connected_at: Optional[float] = None
        self.reconnects = 0
        self._stop = False
        self._restart = False
        self._wake = asyncio.Event()
        self._ready = asyncio.Event()
        self._task: Optional[asyncio.Task] = None

    @property
    def transport(self) -> str:
        return "streamable-http" if self.server_url else "stdio"

    async def start(self, wait_s: float = 30) -> None:
        self._task = asyncio.create_task(self._run(), name="mcp-hub")
        try:
            await asyncio.wait_for(self._ready.wait(), wait_s)
        except asyncio.TimeoutError:
            self.error = self.error or f"MCP server did not become ready within {wait_s:.0f}s"

    async def stop(self) -> None:
        self._stop = True
        self._wake.set()
        if self._task:
            try:
                await asyncio.wait_for(self._task, 10)
            except (asyncio.TimeoutError, Exception):
                self._task.cancel()

    async def _run(self) -> None:
        while not self._stop:
            self._restart = False
            self._wake.clear()
            try:
                async with MCPToolClient(self.server_url, self.env) as c:
                    await c.discover()
                    self.client, self.error, self.connected_at = c, None, time.time()
                    self._ready.set()
                    while not (self._stop or self._restart):
                        await self._wake.wait()
                        self._wake.clear()
            except Exception as exc:                          # server missing, crashed, refused...
                self.error = f"{type(exc).__name__}: {exc}"[:300]
            finally:
                self.client = None
            if self._stop:
                self._ready.set()
                return
            if self._restart:                                 # reconnect requested: go round again; "ready" is signalled by the new attempt
                continue
            self._ready.set()                                 # the attempt failed on its own
            try:                                              # wait for a reconnect request, or retry in 15 s
                await asyncio.wait_for(self._wake.wait(), 15)
            except asyncio.TimeoutError:
                pass

    async def reconnect(self, wait_s: float = 20) -> bool:
        """Drop and re-open the MCP session. Returns True when it is usable again."""
        self.reconnects += 1
        self._ready.clear()
        self._restart = True
        self._wake.set()
        try:
            await asyncio.wait_for(self._ready.wait(), wait_s)
        except asyncio.TimeoutError:
            pass
        return self.client is not None

    async def ping(self) -> dict[str, Any]:
        c = self.client
        if c is None:
            return {"connected": False, "error": self.error or "not connected"}
        try:
            info = await asyncio.wait_for(c.ping(), PING_TIMEOUT_S)
            return {"connected": True, "transport": self.transport, "tools": len(c.tools), **info}
        except Exception as exc:
            return {"connected": False, "transport": self.transport, "error": f"{type(exc).__name__}: {exc}"[:200] or "ping failed"}


# ---------------------------------------------------------------------------------------------- models

class Turn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000, description="the user's question or request")
    employee_id: Optional[str] = Field(default=None, pattern=r"^[Ee]\d{4}$", description="signed-in employee (demo identity)")
    history: list[Turn] = Field(default_factory=list, max_length=20, description="earlier turns (used by the Claude backend)")


def _resolve_backend(requested: str) -> tuple[str, Optional[str]]:
    """('claude'|'offline', note). 'auto' uses Claude only when ANTHROPIC_API_KEY is set and the SDK is installed."""
    requested = (requested or "auto").lower()
    if requested == "offline":
        return "offline", None
    have_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    try:
        import anthropic  # noqa: F401
        have_sdk = True
    except ImportError:
        have_sdk = False
    if have_key and have_sdk:
        return "claude", None
    if requested == "claude":
        return "offline", "AGENT_BACKEND=claude requested but " + ("ANTHROPIC_API_KEY is not set" if not have_key else "the anthropic package is not installed") + "; using the offline planner"
    return "offline", None


# ---------------------------------------------------------------------------------------------- app factory

def create_app(server_url: Optional[str] = None, backend: Optional[str] = None, env: Optional[dict[str, str]] = None) -> FastAPI:
    server_url = server_url or os.environ.get("MCP_SERVER_URL") or None
    backend_name, backend_note = _resolve_backend(backend or os.environ.get("AGENT_BACKEND", "auto"))
    hub = MCPHub(server_url, env)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await hub.start()
        try:
            yield
        finally:
            await hub.stop()

    app = FastAPI(title="HR Policy Assistant", version="1.0.0", lifespan=lifespan,
                  description="Chat API over an HR policy manual (RAG) and mock HR systems, with every tool call made through MCP.")
    app.state.hub = hub
    started = time.time()

    async def run_once(req: ChatRequest) -> AgentResult:
        assert hub.client is not None
        view = hub.client.scoped()                          # own trace, shared MCP session
        agent: Any = ClaudeAgent(view) if backend_name == "claude" else OfflineAgent(view)
        history = [t.model_dump() for t in req.history]
        return await agent.run(req.message, req.employee_id.upper() if req.employee_id else None, history)

    @app.api_route("/health", methods=["GET", "HEAD"])
    async def health() -> JSONResponse:
        mcp = await hub.ping()
        ok = mcp["connected"]
        body = {
            "status": "ok" if ok else "degraded",
            "app": {"status": "ok", "uptime_s": round(time.time() - started, 1)},
            "mcp": {**mcp, "reconnects": hub.reconnects},
            "agent_backend": backend_name + (f" ({backend_note})" if backend_note else ""),
        }
        return JSONResponse(body, status_code=200 if ok else 503)

    @app.post("/chat")
    async def chat(req: ChatRequest) -> JSONResponse:
        t0 = time.perf_counter()
        if hub.client is None and not await hub.reconnect():
            return JSONResponse({"error": "mcp_unavailable", "detail": "The tool server (MCP) is not reachable. Check /health.",
                                 "mcp_error": hub.error}, status_code=503)
        try:
            res = await asyncio.wait_for(run_once(req), CHAT_TIMEOUT_S)
            # A transport failure on the very first call means the session died: reconnect and retry once.
            # (Only when nothing succeeded, so a retry can never repeat a side effect such as ticket creation.)
            first_bad = res.trace and not any(c.ok for c in res.trace) and all(c.result and c.result.get("mcp_error") and _TRANSPORT_ERR.search(c.error or "") for c in res.trace)
            if first_bad and await hub.reconnect():
                res = await asyncio.wait_for(run_once(req), CHAT_TIMEOUT_S)
        except asyncio.TimeoutError:
            return JSONResponse({"error": "timeout", "detail": f"No answer within {CHAT_TIMEOUT_S:.0f}s."}, status_code=504)
        except Exception as exc:                            # e.g. LLM API failure in the Claude backend
            return JSONResponse({"error": "agent_error", "detail": f"{type(exc).__name__}: {exc}"[:300]}, status_code=502)
        return JSONResponse({
            "answer": res.answer,
            "status": res.status,
            "citations": extract_citations(res.trace, res.answer),
            "tool_calls": trace_view(res.trace),
            "backend": res.backend,
            "employee_id": req.employee_id.upper() if req.employee_id else None,
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        })

    @app.get("/employees")
    async def employees() -> list[dict[str, str]]:
        """Demo identities (MOCK data). There is no real authentication: the chosen ID is just passed to the agent."""
        return [{"employee_id": k, "name": v["name"], "title": v["title"]} for k, v in mock_hr.EMPLOYEES.items()]

    @app.get("/tools")
    async def tools() -> list[dict[str, Any]]:
        c = hub.client
        return [{"name": t.name, "description": t.description.splitlines()[0] if t.description else "",
                 "parameters": list(t.input_schema.get("properties", {})), "required": t.input_schema.get("required", [])}
                for t in (c.tools if c else [])]

    @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    return app


app = create_app()
