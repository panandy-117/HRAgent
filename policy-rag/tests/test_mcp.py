"""MCP layer tests. These start the real server (stdio subprocess; Streamable HTTP on a local port) and talk to it
with an MCP client, so they exercise tool discovery, schema validation, tool calls and the agent loop end to end."""
import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from policy_rag.agent import ClaudeAgent, MCPToolClient, OfflineAgent, plan_intents, run_agent
from policy_rag.hr_tools import HRToolbox
from policy_rag.mock_hr import TicketStore

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_TOOLS = {"search_policy_documents", "get_policy_section", "lookup_employee_profile", "check_pto_balance",
                  "lookup_benefits_status", "create_mock_hr_ticket", "draft_hr_email", "check_policy_compliance"}


@pytest.fixture(autouse=True)
def state_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("HR_MOCK_STATE_DIR", str(tmp_path))      # inherited by the spawned server process
    return tmp_path


def run(coro):
    return asyncio.run(coro)


async def _with_client(fn, **kw):
    async with MCPToolClient(**kw) as c:
        await c.discover()
        return await fn(c)


# ------------------------------------------------------------------------------------------ discovery

def test_client_discovers_at_least_five_tools_over_stdio():
    async def go(c):
        return c.tools
    tools = run(_with_client(go))
    assert EXPECTED_TOOLS <= {t.name for t in tools} and len(tools) >= 5
    for t in tools:
        assert t.description and t.input_schema["type"] == "object" and "properties" in t.input_schema
    ticket = next(t for t in tools if t.name == "create_mock_hr_ticket")
    assert set(ticket.input_schema["required"]) == {"employee_id", "category", "summary"}
    assert ticket.input_schema["properties"]["priority"]["enum"] == ["low", "normal", "high"]


def test_tool_annotations_mark_the_write_tool():
    from mcp import Client, StdioServerParameters

    async def go():
        params = StdioServerParameters(command=sys.executable, args=["-m", "policy_rag.mcp_server"], cwd=str(ROOT),
                                       env={**os.environ, "PYTHONPATH": str(ROOT)})
        async with Client(params) as c:
            return {t.name: t.annotations for t in (await c.list_tools()).tools}
    ann = run(go())
    assert ann["create_mock_hr_ticket"].read_only_hint is False
    assert all(ann[n].read_only_hint for n in EXPECTED_TOOLS - {"create_mock_hr_ticket"})


# -------------------------------------------------------------------------------------------- calls

def test_rag_tool_returns_policy_evidence_through_mcp():
    async def go(c):
        hit = await c.call("search_policy_documents", {"query": "work from another state for two weeks"})
        miss = await c.call("search_policy_documents", {"query": "What is the policy on stock options and equity grants?"})
        scoped = await c.call("search_policy_documents", {"query": "what approvals are needed", "policy_id": "HRM-04"})
        sect = await c.call("get_policy_section", {"policy_id": "HRM-03", "section": "work location"})
        return hit, miss, scoped, sect
    hit, miss, scoped, sect = run(_with_client(go))
    assert hit["in_scope"] and "HRM-03#work-location" in [r["chunk_id"] for r in hit["results"]]
    assert all(r["cite"] and r["text"] for r in hit["results"])
    assert miss["in_scope"] is False and miss["results"] == [] and "won't guess" in miss["message"]
    assert {r["policy_id"] for r in scoped["results"]} == {"HRM-04"}
    assert sect["chunk_id"] == "HRM-03#work-location" and "10 consecutive business days" in sect["text"]


def test_mock_data_tools_through_mcp():
    async def go(c):
        return (await c.call("lookup_employee_profile", {"employee_id": "E1002"}),
                await c.call("check_pto_balance", {"employee_id": "E1004", "projection_date": "2027-01-31"}),
                await c.call("lookup_benefits_status", {"employee_id": "E1003"}),
                await c.call("lookup_benefits_status", {"employee_id": "E1005"}),
                await c.call("lookup_employee_profile", {"employee_id": "E9999"}))
    prof, pto, ben, new, missing = run(_with_client(go))
    assert prof["name"] == "Omar Haddad" and prof["mock_data"] and prof["manager"]["name"] == "Dana Brooks"
    assert pto["policy_rate"]["service_band"] == "6 or more" and pto["policy_rate"]["accrual_cap_hours"] == 300.0
    assert pto["projection"]["estimated_balance_hours"] == 300.0                      # capped
    assert ben["eligible_for"] == ["retirement (401(k)) only"]                         # part-time, 24 h/week < 30
    assert new["computed_by_policy"] == {"coverage_starts": "2027-02-01", "new_hire_enrollment_deadline": "2027-02-10"}
    assert missing["ok"] is False


def test_schema_validation_errors_come_back_as_errors_not_crashes():
    async def go(c):
        return (await c.call("check_pto_balance", {"employee_id": "bogus"}),
                await c.call("check_policy_compliance", {"request_type": "nonsense"}),
                await c.call("no_such_tool", {}))
    bad_id, bad_type, unknown = run(_with_client(go))
    assert bad_id["ok"] is False and bad_id["mcp_error"]
    assert bad_type["ok"] is False and bad_type["mcp_error"]
    assert unknown["ok"] is False


def test_ticket_and_email_are_mock_operations(state_dir):
    async def go(c):
        t1 = await c.call("create_mock_hr_ticket", {"employee_id": "E1001", "category": "benefits",
                          "summary": "Add newborn to coverage", "priority": "high", "policy_refs": ["HRM-05#enrollment", "bogus"]})
        t2 = await c.call("create_mock_hr_ticket", {"employee_id": "E1001", "category": "pto", "summary": "Question about carryover"})
        mail = await c.call("draft_hr_email", {"employee_id": "E1001", "recipient": "manager", "topic": "Remote work from another state",
                            "key_points": ["Two weeks in Oregon in January"], "policy_refs": ["HRM-03#work-location"]})
        return t1, t2, mail
    t1, t2, mail = run(_with_client(go))
    assert t1["ticket"]["ticket_id"] == "HR-2026-0001" and t2["ticket"]["ticket_id"] == "HR-2026-0002"
    assert t1["ignored_policy_refs"] == ["bogus"] and t1["mock_operation"]
    stored = json.loads((state_dir / "tickets.json").read_text())                    # persisted by the server process
    assert [t["ticket_id"] for t in stored] == ["HR-2026-0001", "HR-2026-0002"]
    assert mail["sent"] is False and mail["to"]["email"] == "dana.brooks@example.com"
    assert "HRM-03 Remote Work › Work location (p.3)" in mail["body"]


# ------------------------------------------------------------------------------------ compliance rules

@pytest.fixture(scope="module")
def box():
    return HRToolbox(TicketStore("/tmp/policy_rag_test_unused"))


def test_compliance_thresholds_are_read_from_the_manual(box):
    r10 = box.check_policy_compliance("remote_work_other_location", "E1001", consecutive_business_days=10)
    r11 = box.check_policy_compliance("remote_work_other_location", "E1001", consecutive_business_days=11)
    assert r10["verdict"] == "no_approval_trigger" and "exactly at the limit" in r10["interpretation"]
    assert r11["verdict"] == "approval_required" and r11["required_approvals"] == ["HR"]
    assert box.check_policy_compliance("expense_report", amount_usd=1000)["verdict"] == "manager_approval_only"
    big = box.check_policy_compliance("expense_report", amount_usd=1000.01)
    assert big["verdict"] == "approval_required" and big["required_approvals"] == ["manager", "department head"]
    assert box.check_policy_compliance("parental_leave", "E1002")["verdict"] == "eligible"
    assert box.check_policy_compliance("parental_leave", "E1005")["verdict"] == "not_yet_eligible"
    assert box.check_policy_compliance("parental_leave", "E1003")["verdict"] == "unclear"     # part-time: manual is silent
    assert box.check_policy_compliance("fmla", "E1002")["verdict"] == "not_eligible_yet"      # 9 months of service
    assert box.check_policy_compliance("fmla", "E1001")["verdict"] == "eligible_on_service_and_hours"
    short = box.check_policy_compliance("pto_request", "E1001", consecutive_days_off=5, notice_days=10)
    assert short["verdict"] == "notice_requirement_not_met" and short["pto_balance_check"]["sufficient"]
    assert box.check_policy_compliance("pto_request", "E1001", consecutive_days_off=2)["verdict"] == "no_advance_notice_rule"


def test_every_evidence_quote_is_verbatim_from_the_manual(box):
    results = [box.check_policy_compliance("remote_work_other_location", "E1001", consecutive_business_days=12),
               box.check_policy_compliance("parental_leave", "E1002"), box.check_policy_compliance("fmla", "E1001"),
               box.check_pto_balance("E1001"), box.lookup_benefits_status("E1001"), box.lookup_benefits_status("E1003")]
    n = 0
    for r in results:
        for ev in r["evidence"]:
            assert ev["quote"] in box.by_id[ev["chunk_id"]].text
            n += 1
    assert n >= 10


# ---------------------------------------------------------------------------------------------- agents

def test_offline_agent_calls_tools_only_through_mcp():
    r = run(run_agent("I'm planning to work from my parents' house in another state for two weeks. Do I need approval, "
                      "and how much PTO would I have left if I also take 5 days off with 3 weeks notice?", "E1001", backend="offline"))
    names = [c.name for c in r.trace]
    assert len(r.tools_discovered) == 8
    assert names[0] == "search_policy_documents" and "check_pto_balance" in names
    assert names.count("check_policy_compliance") == 2 and all(c.ok for c in r.trace)
    assert "[HRM-03 › Work location, p.3]" in r.answer and "72.5 h left" in r.answer
    assert "(suggestions, not company policy)" in r.answer and "MOCK" in r.answer
    assert "create_mock_hr_ticket" not in names and "draft_hr_email" not in names       # nobody asked for those


def test_agent_creates_ticket_and_email_only_when_asked(state_dir):
    r = run(run_agent("I'm expecting a baby. Please open a ticket and draft an email to HR about adding my newborn to my health coverage.",
                      "E1002", backend="offline"))
    names = [c.name for c in r.trace]
    assert {"create_mock_hr_ticket", "draft_hr_email", "lookup_benefits_status"} <= set(names)
    assert "HR-2026-0001" in r.answer and "email draft (not sent)" in r.answer
    ticket = json.loads((state_dir / "tickets.json").read_text())[0]
    assert ticket["category"] == "benefits" and ticket["summary"] == "Adding my newborn to my health coverage"
    assert "I'm writing about adding my newborn to my health coverage." in r.answer and "Please open a ticket" not in r.answer.split("Hello HR")[1]


def test_out_of_scope_question_stops_after_one_tool_call():
    r = run(run_agent("What is the policy on stock options and equity grants?", "E1001", backend="offline"))
    assert [c.name for c in r.trace] == ["search_policy_documents"]
    assert "won't guess" in r.answer


def test_agent_refuses_other_employees_records():
    r = run(run_agent("What is the PTO balance of E1004?", "E1001", backend="offline"))
    assert r.trace == [] and "only access the records of the signed-in employee" in r.answer


def test_intent_extraction():
    i = plan_intents("Can I work from Portugal for 3 weeks, and I have a $1,450.50 expense report?")
    assert i["remote"] == 15 and i["expense"] == 1450.5
    assert plan_intents("I want to take 5 days off, with 3 weeks notice")["notice_days"] == 21


class _StubLLM:
    """Stands in for the Anthropic client: asks for two tools, then answers from their results."""
    def __init__(self):
        self.calls, self.messages = 0, SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls += 1
        self.last = kw
        if self.calls == 1:
            return SimpleNamespace(stop_reason="tool_use", content=[
                SimpleNamespace(type="tool_use", id="t1", name="search_policy_documents", input={"query": "PTO accrual cap"}),
                SimpleNamespace(type="tool_use", id="t2", name="check_pto_balance", input={"employee_id": "E1004"})])
        results = kw["messages"][-1]["content"]
        assert [r["tool_use_id"] for r in results] == ["t1", "t2"] and "HRM-01#accrual-cap" in results[0]["content"]
        assert json.loads(results[1]["content"])["balance_hours"] == 296.0
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text="You are 4 h below the cap.")])


def test_claude_agent_loop_passes_mcp_schemas_and_routes_calls_through_mcp():
    stub = _StubLLM()

    async def go(c):
        return await ClaudeAgent(c, llm_client=stub).run("How close am I to the PTO cap?", "E1004")
    r = run(_with_client(go))
    assert r.answer == "You are 4 h below the cap." and [c.name for c in r.trace] == ["search_policy_documents", "check_pto_balance"]
    sent = {t["name"]: t for t in stub.last["tools"]}
    assert set(sent) == EXPECTED_TOOLS and sent["check_pto_balance"]["input_schema"]["required"] == ["employee_id"]
    assert "E1004" in stub.last["system"]


# ----------------------------------------------------------------------------- Streamable HTTP transport

def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_same_tools_over_streamable_http():
    port = _free_port()
    proc = subprocess.Popen([sys.executable, "-m", "policy_rag.mcp_server", "--transport", "streamable-http", "--port", str(port)],
                            cwd=str(ROOT), env={**os.environ, "PYTHONPATH": str(ROOT)}, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.25)
        else:
            pytest.skip("HTTP server did not start")
        r = run(run_agent("How many PTO hours do I have?", "E1001", server_url=f"http://127.0.0.1:{port}/mcp", backend="offline"))
        assert len(r.tools_discovered) == 8 and "112.5 h" in r.answer
        assert [c.name for c in r.trace][0] == "search_policy_documents"
    finally:
        proc.terminate()
        proc.wait(timeout=10)


# ------------------------------------------------------------------ docs stay consistent with the live server

def test_docs_mention_every_tool_and_parameter_and_schema_file_is_current():
    live = run(_with_client(lambda c: _ret(c.tools)))
    doc = (ROOT / "docs" / "MCP.md").read_text()
    for t in live:
        assert f"`{t.name}`" in doc, t.name
        for param in t.input_schema["properties"]:
            assert param in doc, (t.name, param)
    dumped = {d["name"]: d["inputSchema"] for d in json.loads((ROOT / "docs" / "tool_schemas.json").read_text())}
    assert dumped == {t.name: t.input_schema for t in live}, "run scripts/dump_tool_schemas.py"


async def _ret(x):
    return x
