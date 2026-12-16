"""MOCK HR systems of record. Everything here is fictional demo data, not real people.

Employees, PTO balances and benefit elections are plain dicts; tickets are persisted to a JSON file so
that a ticket created through the MCP tool can be inspected afterwards. "Today" is fixed (AS_OF) so results
are reproducible. Nothing here talks to a real HR system, mail server or ticketing tool.
"""
from __future__ import annotations

import json
import os
import tempfile
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional

AS_OF = date(2026, 12, 14)          # the mock "today" used by every tool

EMPLOYEES: dict[str, dict[str, Any]] = {
    "E1001": dict(name="Maya Chen", title="Senior Software Engineer", department="Engineering",
                  manager_id="E1010", employment_type="Full-time", scheduled_hours_per_week=40,
                  start_date="2021-03-15", work_arrangement="Fully remote", work_state="WA",
                  hours_worked_last_12_months=2040),
    "E1002": dict(name="Omar Haddad", title="Product Designer", department="Design",
                  manager_id="E1010", employment_type="Full-time", scheduled_hours_per_week=40,
                  start_date="2026-03-02", work_arrangement="Hybrid", work_state="CA",
                  hours_worked_last_12_months=1620),
    "E1003": dict(name="Priya Nair", title="Support Specialist", department="Customer Support",
                  manager_id="E1010", employment_type="Part-time", scheduled_hours_per_week=24,
                  start_date="2024-06-03", work_arrangement="Office-based", work_state="TX",
                  hours_worked_last_12_months=1180),
    "E1004": dict(name="Jonas Weber", title="Operations Manager", department="Operations",
                  manager_id="E1010", employment_type="Full-time", scheduled_hours_per_week=40,
                  start_date="2015-09-01", work_arrangement="Office-based", work_state="TX",
                  hours_worked_last_12_months=2100),
    "E1005": dict(name="Lena Okafor", title="Product Manager", department="Product",
                  manager_id="E1010", employment_type="Full-time", scheduled_hours_per_week=40,
                  start_date="2027-01-11", work_arrangement="Fully remote", work_state="OR",
                  hours_worked_last_12_months=0),
    "E1010": dict(name="Dana Brooks", title="Director of Engineering", department="Engineering",
                  manager_id=None, employment_type="Full-time", scheduled_hours_per_week=40,
                  start_date="2018-01-08", work_arrangement="Hybrid", work_state="WA",
                  hours_worked_last_12_months=2120),
}
for _id, _e in EMPLOYEES.items():
    _e["employee_id"] = _id
    _e["email"] = _e["name"].lower().replace(" ", ".") + "@example.com"      # reserved example domain

PTO: dict[str, dict[str, Any]] = {
    "E1001": dict(balance_hours=112.5, used_ytd_hours=48.0, pending_requests=[]),
    "E1002": dict(balance_hours=31.67, used_ytd_hours=8.0, pending_requests=[]),
    "E1003": dict(balance_hours=40.0, used_ytd_hours=16.0, pending_requests=[]),
    "E1004": dict(balance_hours=296.0, used_ytd_hours=24.0,
                  pending_requests=[dict(start="2027-01-18", end="2027-01-22", hours=40.0, status="pending manager approval")]),
    "E1005": dict(balance_hours=0.0, used_ytd_hours=0.0, pending_requests=[]),
    "E1010": dict(balance_hours=180.0, used_ytd_hours=64.0, pending_requests=[]),
}

# Elections only. Company match rates, premiums and plan details are NOT in this mock (and the manual does not
# state the match rate), so tools never report them.
BENEFITS: dict[str, dict[str, Any]] = {
    "E1001": dict(health="PPO Gold", dental="Premium", vision="Enrolled", retirement_contribution_pct=6, coverage_effective="2021-04-01"),
    "E1002": dict(health="HDHP with HSA", dental="Standard", vision="Enrolled", retirement_contribution_pct=3, coverage_effective="2026-04-01"),
    "E1003": dict(health=None, dental=None, vision=None, retirement_contribution_pct=4, coverage_effective=None),
    "E1004": dict(health="PPO Silver", dental="Standard", vision="Waived", retirement_contribution_pct=10, coverage_effective="2015-10-01"),
    "E1005": dict(health=None, dental=None, vision=None, retirement_contribution_pct=None, coverage_effective=None),
    "E1010": dict(health="HMO", dental="Premium", vision="Enrolled", retirement_contribution_pct=8, coverage_effective="2018-02-01"),
}


def parse_date(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


def get_employee(employee_id: str) -> Optional[dict[str, Any]]:
    return EMPLOYEES.get(employee_id.strip().upper())


def completed_years(start: date, as_of: date = AS_OF) -> int:
    if as_of < start:
        return 0
    return as_of.year - start.year - ((as_of.month, as_of.day) < (start.month, start.day))


class TicketStore:
    """Mock ticketing system: a JSON file in HR_MOCK_STATE_DIR (default: a temp folder)."""

    def __init__(self, state_dir: Optional[str] = None):
        d = Path(state_dir or os.environ.get("HR_MOCK_STATE_DIR") or Path(tempfile.gettempdir()) / "policy_rag_mock")
        d.mkdir(parents=True, exist_ok=True)
        self.path = d / "tickets.json"

    def _read(self) -> list[dict]:
        return json.loads(self.path.read_text()) if self.path.exists() else []

    def create(self, **fields: Any) -> dict:
        tickets = self._read()
        ticket = {"ticket_id": f"HR-{AS_OF.year}-{len(tickets) + 1:04d}", "status": "open (mock)",
                  "created": AS_OF.isoformat(), **fields}
        tickets.append(ticket)
        self.path.write_text(json.dumps(tickets, indent=2))
        return ticket

    def all(self) -> list[dict]:
        return self._read()
