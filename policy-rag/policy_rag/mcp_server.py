"""MCP server exposing the HR policy RAG index and mock HR systems as tools.

Run (default transport: stdio, launched by the agent client as a subprocess):
    python -m policy_rag.mcp_server
Run as a shared Streamable HTTP service instead:
    python -m policy_rag.mcp_server --transport streamable-http --host 127.0.0.1 --port 8765     # endpoint: /mcp

IMPORTANT for stdio: stdout carries the JSON-RPC stream, so this module must never print to stdout.
Logging goes to stderr.
"""
from __future__ import annotations

import argparse
import sys
from typing import Annotated, Any, Literal, Optional

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

from .hr_tools import HRToolbox

INSTRUCTIONS = """HR assistant tools. Two groups:
- Policy tools (search_policy_documents, get_policy_section) read the Employee HR Policy Manual. Policy facts must come
  from these tools and be cited by chunk_id / cite.
- Employee tools (lookup_employee_profile, check_pto_balance, lookup_benefits_status, create_mock_hr_ticket,
  draft_hr_email) use MOCK data and mock operations only. check_policy_compliance combines both.
Only call create_mock_hr_ticket or draft_hr_email when the user asked for a ticket / an email. If search_policy_documents
returns in_scope=false, do not answer the policy question from your own knowledge."""

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)
WRITES_MOCK = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)

EmployeeId = Annotated[str, Field(description="Employee ID in the mock HR system, e.g. 'E1001'", pattern=r"^[Ee]\d{4}$")]

_toolbox: Optional[HRToolbox] = None


def toolbox() -> HRToolbox:
    global _toolbox
    if _toolbox is None:                    # parse the PDF and build the index once per server process
        _toolbox = HRToolbox()
    return _toolbox


def build_server(**settings: Any) -> MCPServer:
    mcp = MCPServer("hr-policy-assistant", instructions=INSTRUCTIONS, version="1.0.0", **settings)

    @mcp.tool(annotations=READ_ONLY)
    def search_policy_documents(
        query: Annotated[str, Field(description="Natural-language question or keywords. Compound questions are split into sub-queries automatically.", min_length=3)],
        top_k: Annotated[int, Field(description="Number of policy sections to return (compound questions may return more, up to 12)", ge=1, le=10)] = 5,
        policy_id: Annotated[Optional[str], Field(description="Restrict to one policy, e.g. 'HRM-03' (Remote Work)")] = None,
        category: Annotated[Optional[Literal["Time off", "Work arrangements", "Finance", "Benefits", "Security", "Conduct", "Onboarding"]],
                            Field(description="Restrict to a policy category")] = None,
    ) -> dict[str, Any]:
        """Search the Employee HR Policy Manual (RAG index: query rewriting, BM25, reranking). Returns the best-matching
        sections with their full text, chunk_id and citation. Returns in_scope=false (and no results) for questions the
        manual does not cover, and blocks prompt-injection or legal-advice requests."""
        return toolbox().search_policy_documents(query, top_k, policy_id, category)

    @mcp.tool(annotations=READ_ONLY)
    def get_policy_section(
        chunk_id: Annotated[Optional[str], Field(description="Exact section id from a search result, e.g. 'HRM-03#work-location'")] = None,
        policy_id: Annotated[Optional[str], Field(description="Policy id such as 'HRM-09'. Without 'section', returns that policy's table of contents")] = None,
        section: Annotated[Optional[str], Field(description="Section label (or part of it) within policy_id, e.g. 'Work location'")] = None,
    ) -> dict[str, Any]:
        """Fetch the full text and metadata of one policy section by id, or list a policy's sections."""
        return toolbox().get_policy_section(chunk_id, policy_id, section)

    @mcp.tool(annotations=READ_ONLY)
    def lookup_employee_profile(employee_id: EmployeeId) -> dict[str, Any]:
        """MOCK DATA. Employee profile: title, department, manager, employment type, start date, work arrangement and state,
        completed years and days of service."""
        return toolbox().lookup_employee_profile(employee_id)

    @mcp.tool(annotations=READ_ONLY)
    def check_pto_balance(
        employee_id: EmployeeId,
        projection_date: Annotated[Optional[str], Field(description="Optional YYYY-MM-DD to estimate the balance on that date", pattern=r"^\d{4}-\d{2}-\d{2}$")] = None,
    ) -> dict[str, Any]:
        """MOCK DATA + POLICY. PTO balance from the mock HR system, with the accrual rate, annual hours and accrual cap read from
        the manual's PTO policy (with verbatim evidence). Optionally projects the balance to a date (an estimate)."""
        return toolbox().check_pto_balance(employee_id, projection_date)

    @mcp.tool(annotations=READ_ONLY)
    def lookup_benefits_status(employee_id: EmployeeId) -> dict[str, Any]:
        """MOCK DATA + POLICY. Benefit elections on file, which benefits the employee is eligible for under the manual
        (by employment type and scheduled hours), when coverage starts and the new-hire enrollment deadline."""
        return toolbox().lookup_benefits_status(employee_id)

    @mcp.tool(annotations=WRITES_MOCK)
    def create_mock_hr_ticket(
        employee_id: EmployeeId,
        category: Annotated[Literal["benefits", "pto", "leave", "remote_work", "expenses", "equipment", "conduct", "other"], Field(description="Ticket category")],
        summary: Annotated[str, Field(description="One-line summary", min_length=5, max_length=200)],
        details: Annotated[str, Field(description="Longer description", max_length=2000)] = "",
        priority: Annotated[Literal["low", "normal", "high"], Field(description="Priority")] = "normal",
        policy_refs: Annotated[Optional[list[str]], Field(description="chunk_ids of relevant policy sections, e.g. ['HRM-05#enrollment']")] = None,
    ) -> dict[str, Any]:
        """MOCK OPERATION (write). Create an HR ticket in a local mock ticket store (a JSON file). Only call when the user
        asks to open / file / raise a ticket. No real system is contacted."""
        return toolbox().create_mock_hr_ticket(employee_id, category, summary, details, priority, policy_refs)

    @mcp.tool(annotations=READ_ONLY)
    def draft_hr_email(
        employee_id: EmployeeId,
        recipient: Annotated[Literal["manager", "hr", "benefits"], Field(description="Who the email is to")],
        topic: Annotated[str, Field(description="Subject / topic of the email", min_length=5, max_length=120)],
        key_points: Annotated[list[str], Field(description="Facts and questions to include, one per bullet", min_length=1, max_length=10)],
        policy_refs: Annotated[Optional[list[str]], Field(description="chunk_ids to cite in the email, e.g. ['HRM-03#work-location']")] = None,
        tone: Annotated[Literal["professional", "friendly", "formal"], Field(description="Tone")] = "professional",
    ) -> dict[str, Any]:
        """MOCK OPERATION. Draft (never send) an email from the employee to their manager, HR or the benefits team,
        optionally citing policy sections. Only call when the user asks for an email draft."""
        return toolbox().draft_hr_email(employee_id, recipient, topic, key_points, policy_refs, tone)

    @mcp.tool(annotations=READ_ONLY)
    def check_policy_compliance(
        request_type: Annotated[Literal["remote_work_other_location", "expense_report", "pto_request", "parental_leave", "fmla"],
                                Field(description="Which rule set to check the request against")],
        employee_id: Annotated[Optional[str], Field(description="Employee ID (needed for parental_leave and fmla; enables the PTO balance cross-check)", pattern=r"^[Ee]\d{4}$")] = None,
        consecutive_business_days: Annotated[Optional[int], Field(description="remote_work_other_location: consecutive business days to work from a different state or country", ge=1, le=260)] = None,
        amount_usd: Annotated[Optional[float], Field(description="expense_report: report total in US dollars", gt=0)] = None,
        consecutive_days_off: Annotated[Optional[int], Field(description="pto_request: consecutive days requested", ge=1, le=60)] = None,
        notice_days: Annotated[Optional[int], Field(description="pto_request: calendar days between submitting the request and the first day off", ge=0, le=365)] = None,
    ) -> dict[str, Any]:
        """Check a concrete request against the manual. Thresholds are parsed from the manual text at call time and returned
        with the verbatim quote; the verdict, 'interpretation' and 'next_steps' are suggestions, not company policy.
        Verdicts: approval_required, no_approval_trigger, manager_approval_only, notice_requirement_met /
        notice_requirement_not_met, eligible, not_yet_eligible, unclear, insufficient_information."""
        return toolbox().check_policy_compliance(request_type, employee_id, consecutive_business_days, amount_usd,
                                                 consecutive_days_off, notice_days)

    return mcp


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args(argv)
    print(f"[hr-policy-assistant] starting ({args.transport})", file=sys.stderr)
    toolbox()                                       # fail fast if the PDF cannot be parsed
    server = build_server()
    if args.transport == "stdio":
        server.run("stdio")
    else:
        server.run("streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
