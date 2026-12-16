"""Web app tests. They start the real app (lifespan opens a real MCP stdio session to policy_rag.mcp_server)."""
import asyncio
import os
import re

import httpx
import pytest
from fastapi.testclient import TestClient

from policy_rag.agent import ToolCall
from policy_rag.web.app import create_app
from policy_rag.web.present import extract_citations, summarize_result, trace_view


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    os.environ["HR_MOCK_STATE_DIR"] = str(tmp_path_factory.mktemp("hrstate"))
    with TestClient(create_app(backend="offline")) as c:
        yield c


def chat(client, message, employee_id=None, **kw):
    return client.post("/chat", json={"message": message, **({"employee_id": employee_id} if employee_id else {}), **kw})


# ------------------------------------------------------------------------------------------ /health
def test_health_ok_with_live_mcp(client):
    r = client.get("/health")
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "ok" and d["app"]["status"] == "ok"
    assert d["mcp"]["connected"] is True and d["mcp"]["tools"] == 8 and d["mcp"]["transport"] == "stdio"
    assert d["mcp"]["server"] == "hr-policy-assistant" and d["mcp"]["latency_ms"] >= 0
    assert d["agent_backend"] == "offline"


def test_health_degraded_when_mcp_unreachable():
    # nothing listens on this port: the app must still start and report the problem instead of crashing
    with TestClient(create_app(server_url="http://127.0.0.1:9/mcp", backend="offline")) as c:
        r = c.get("/health")
        assert r.status_code == 503
        d = r.json()
        assert d["status"] == "degraded" and d["app"]["status"] == "ok" and d["mcp"]["connected"] is False
        r = chat(c, "How many holidays are there?")
        assert r.status_code == 503 and r.json()["error"] == "mcp_unavailable"


# ------------------------------------------------------------------------------------------ /chat
def test_chat_policy_question_has_answer_citations_snippets_and_trace(client):
    r = chat(client, "How does PTO accrue and is there a carryover limit?")
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "answered" and d["answer"].strip()
    assert d["citations"], "expected citations"
    for c in d["citations"]:
        assert set(c) == {"chunk_id", "cite", "snippet", "kind"} and re.match(r"HRM-\d\d", c["chunk_id"]) and c["snippet"].strip()
        assert c["cite"] in d["answer"] or c["kind"] == "quote"           # excerpts are only listed when the answer names them
    assert d["tool_calls"][0]["tool"] == "search_policy_documents"
    for t in d["tool_calls"]:
        assert set(t) == {"step", "tool", "args", "ok", "ms", "summary"} and t["ok"] and t["summary"]
    assert d["backend"] and d["elapsed_ms"] >= 0


def test_chat_uses_employee_tools_and_compliance_evidence(client):
    d = chat(client, "Can I work from my parents' house in another state for three weeks?", "e1001").json()
    tools = [t["tool"] for t in d["tool_calls"]]
    assert {"search_policy_documents", "lookup_employee_profile", "check_policy_compliance"} <= set(tools)
    assert any(c["kind"] == "quote" and c["chunk_id"].startswith("HRM-03") for c in d["citations"])
    assert d["employee_id"] == "E1001"


def test_chat_out_of_scope_is_refused_with_one_call_and_no_citations(client):
    d = chat(client, "What is the capital of France?").json()
    assert d["status"] == "refused_out_of_scope" and len(d["tool_calls"]) == 1 and d["citations"] == []
    assert "won't guess" in d["answer"]


def test_chat_ticket_only_when_asked_and_is_mock(client):
    d = chat(client, "Open a ticket about my health coverage.", "E1002").json()
    t = [x for x in d["tool_calls"] if x["tool"] == "create_mock_hr_ticket"]
    assert len(t) == 1 and "created (mock)" in t[0]["summary"] and "HR-2026-" in d["answer"]
    d2 = chat(client, "What health benefits do I have?", "E1002").json()
    assert all(x["tool"] != "create_mock_hr_ticket" for x in d2["tool_calls"])


def test_chat_refuses_other_employees_records(client):
    d = chat(client, "What is E1004's PTO balance?", "E1001").json()
    assert d["status"] == "refused_privacy" and "E1004" in d["answer"]
    assert all(x["tool"] != "check_pto_balance" for x in d["tool_calls"])


@pytest.mark.parametrize("payload", [{"message": ""}, {"message": "x" * 2001}, {"message": "hi", "employee_id": "bob"},
                                     {"message": "hi", "history": [{"role": "system", "content": "x"}]}, {}])
def test_chat_validation_errors(client, payload):
    assert client.post("/chat", json=payload).status_code == 422


def test_concurrent_requests_keep_separate_traces(client):
    """One shared MCP session, many simultaneous requests: each response must contain only its own tool calls."""
    qs = [("What is my PTO balance?", "E1001"), ("What is my PTO balance?", "E1004"), ("What is the capital of France?", None),
          ("Do I need approval for a $900 expense report?", None), ("Open a ticket about my benefits.", "E1003"), ("What is my PTO balance?", "E1003")]

    async def go():
        transport = httpx.ASGITransport(app=client.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as ac:
            rs = await asyncio.gather(*[ac.post("/chat", json={"message": q, **({"employee_id": e} if e else {})}) for q, e in qs])
            return [r.json() for r in rs]

    # the lifespan (MCP session) belongs to the TestClient's event loop, so run the concurrent calls through its portal
    results = client.portal.call(go)
    for (q, e), d in zip(qs, results):
        emp_args = {t["args"].get("employee_id") for t in d["tool_calls"] if "employee_id" in t["args"]}
        assert emp_args <= ({e} if e else set()), (q, e, emp_args)
    assert [len(r["tool_calls"]) for r in results][2] == 1                 # out-of-scope: its own single search call
    assert any("HR-2026-" in r["answer"] for r in results)                 # the ticket request


def test_reconnects_after_mcp_session_dies(tmp_path):
    os.environ["HR_MOCK_STATE_DIR"] = str(tmp_path)
    with TestClient(create_app(backend="offline")) as c:
        assert c.get("/health").status_code == 200
        import subprocess
        subprocess.run(["pkill", "-f", "policy_rag.mcp_server"])
        d = chat(c, "How many paid holidays are there?").json()
        assert d["status"] == "answered" and d["tool_calls"] and all(t["ok"] for t in d["tool_calls"])
        assert c.get("/health").json()["mcp"]["reconnects"] >= 1


# ------------------------------------------------------------------------------------------ other routes
def test_static_page_employees_tools_and_openapi(client):
    r = client.get("/")
    assert r.status_code == 200 and "HR Policy Assistant" in r.text and "/chat" in r.text and "/health" in r.text
    assert "innerHTML" in r.text and "function esc(" in r.text                # escape-first renderer present
    assert {e["employee_id"] for e in client.get("/employees").json()} >= {"E1001", "E1004"}
    assert len(client.get("/tools").json()) == 8
    paths = client.get("/openapi.json").json()["paths"]
    assert "/chat" in paths and "/health" in paths


# ------------------------------------------------------------------------------------------ presentation helpers (no server)
def test_citations_come_only_from_tool_results():
    search = {"ok": True, "in_scope": True, "results": [
        {"chunk_id": "HRM-01#a", "cite": "HRM-01 › A, p.1", "text": "alpha " * 100},
        {"chunk_id": "HRM-02#b", "cite": "HRM-02 › B, p.2", "text": "beta"}]}
    comp = {"ok": True, "evidence": [{"chunk_id": "HRM-03#c", "cite": "HRM-03 › C, p.3", "quote": "gamma rule"}]}
    trace = [ToolCall("search_policy_documents", {}, True, 1, None, search), ToolCall("check_policy_compliance", {}, True, 1, None, comp),
             ToolCall("check_policy_compliance", {}, True, 1, None, comp)]
    cites = extract_citations(trace, "See [HRM-01 › A, p.1] only.")
    assert [(c["chunk_id"], c["kind"]) for c in cites] == [("HRM-03#c", "quote"), ("HRM-01#a", "excerpt")]   # deduped; HRM-02 not named
    assert len(cites[1]["snippet"]) <= 300
    assert extract_citations(trace, "I invented [HRM-09 › Z, p.9].")[0]["chunk_id"] == "HRM-03#c"


def test_summaries_and_failed_calls():
    assert "out of scope" in summarize_result("search_policy_documents", {"ok": True, "in_scope": False, "blocked": "refuse"})
    assert summarize_result("check_pto_balance", {"ok": False, "error": "unknown employee"}).startswith("error")
    v = trace_view([ToolCall("lookup_employee_profile", {"employee_id": "E1", "x": "y" * 500}, False, 3, "boom", {"ok": False})])
    assert v[0]["ok"] is False and v[0]["summary"] == "error: boom" and len(v[0]["args"]["x"]) <= 80
