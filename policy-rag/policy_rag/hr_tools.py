"""Tool logic behind the MCP server, as plain functions (so it is unit-testable without MCP).

Two kinds of tools:
  * RAG tools      - search_policy_documents, get_policy_section: read the policy index built from the PDF.
  * Mock-data tools - lookup_employee_profile, check_pto_balance, lookup_benefits_status, create_mock_hr_ticket,
                      draft_hr_email: read/write the fictional systems in mock_hr.py.
  * Hybrid         - check_policy_compliance: rule thresholds are PARSED FROM THE MANUAL TEXT at call time (not
                      hard-coded), then applied to the request / the mock employee record, and returned with
                      the verbatim quote that the rule came from.

Every result carries `evidence` (chunk id + verbatim quote) where a policy rule was used, and keeps policy
facts apart from interpretation / next steps.
"""
from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any, Optional

from . import guardrails as g
from . import mock_hr as hr
from .corpus import Chunk, load_chunks
from .guardrails import _WORD_NUM
from .retrieval import Filters, Retriever


def _ev(chunk: Chunk, quote: str) -> dict:
    assert quote in chunk.text, f"quote not verbatim in {chunk.chunk_id}: {quote!r}"
    return {"chunk_id": chunk.chunk_id, "cite": chunk.cite, "quote": quote}


def _num(word: str) -> Optional[int]:
    word = word.lower()
    return int(word) if word.isdigit() else int(_WORD_NUM[word]) if word in _WORD_NUM else None


def _first_of_next_month(d: date) -> date:
    return date(d.year + (d.month == 12), d.month % 12 + 1, 1)


class HRToolbox:
    def __init__(self, tickets: Optional[hr.TicketStore] = None):
        self.chunks = load_chunks()
        self.by_id = {c.chunk_id: c for c in self.chunks}
        self.retriever = Retriever(self.chunks)
        self.tickets = tickets or hr.TicketStore()
        self.titles = list(dict.fromkeys(f"{c.title} ({c.doc_id})" for c in self.chunks))

    # ------------------------------------------------------------------ RAG tools

    def search_policy_documents(self, query: str, top_k: int = 5, policy_id: Optional[str] = None,
                                category: Optional[str] = None) -> dict[str, Any]:
        pre = g.pre_check(query)
        if not pre.allowed:
            return {"ok": True, "in_scope": False, "blocked": pre.status, "message": pre.message, "results": []}
        filters = Filters(doc_ids=frozenset({policy_id.upper()}) if policy_id else None,
                          categories=frozenset({category}) if category else None)
        r = self.retriever.retrieve(query, k=max(1, min(top_k, 10)), filters=filters if (policy_id or category) else None)
        gate = g.retrieval_gate(r, self.titles)
        if not gate.allowed:
            return {"ok": True, "in_scope": False, "blocked": gate.status, "message": gate.message,
                    "coverage": round(r.coverage, 2), "results": []}
        return {
            "ok": True, "in_scope": True,
            "answerability": "partial" if gate.status == "partial" else "full",
            "coverage": round(r.coverage, 2), "terms_not_found": r.uncovered_terms,
            "sub_queries": r.queries[1:],
            "results": [{"chunk_id": h.chunk.chunk_id, "policy_id": h.chunk.doc_id, "policy_title": h.chunk.title,
                         "section": h.chunk.section, "pages": h.chunk.pages, "cite": h.chunk.cite,
                         "category": h.chunk.category, "score": round(h.score, 3), "text": h.chunk.text}
                        for h in r.hits],
        }

    def get_policy_section(self, chunk_id: Optional[str] = None, policy_id: Optional[str] = None,
                           section: Optional[str] = None) -> dict[str, Any]:
        c = self.by_id.get((chunk_id or "").strip())
        if c is None and policy_id and section:
            pid, want = policy_id.strip().upper(), section.strip().lower()
            for cand in self.chunks:
                if cand.doc_id == pid and (want == cand.section.lower() or want in cand.chunk_id.lower() or want in cand.section.lower()):
                    c = cand
                    break
        if c is not None:
            return {"ok": True, "chunk_id": c.chunk_id, "policy_id": c.doc_id, "policy_title": c.title,
                    "section": c.section, "pages": c.pages, "cite": c.cite, "category": c.category,
                    "manual_date": c.as_of, "text": c.text}
        if policy_id:       # table of contents for the policy
            pid = policy_id.strip().upper()
            secs = [{"chunk_id": x.chunk_id, "section": x.section, "pages": x.pages} for x in self.chunks if x.doc_id == pid]
            if secs:
                return {"ok": True, "policy_id": pid, "policy_title": next(x.title for x in self.chunks if x.doc_id == pid),
                        "note": "section not found; table of contents returned", "sections": secs}
        return {"ok": False, "error": "unknown chunk_id / policy_id",
                "available_policies": self.titles}

    # ------------------------------------------------------------- mock data tools

    def _emp(self, employee_id: str) -> tuple[Optional[dict], Optional[dict]]:
        e = hr.get_employee(employee_id)
        if e is None:
            return None, {"ok": False, "error": f"employee {employee_id!r} not found in the mock HR system",
                          "known_ids_hint": "IDs look like E1001"}
        return e, None

    def lookup_employee_profile(self, employee_id: str) -> dict[str, Any]:
        e, err = self._emp(employee_id)
        if err:
            return err
        start = hr.parse_date(e["start_date"])
        mgr = hr.EMPLOYEES.get(e["manager_id"] or "")
        return {"ok": True, "mock_data": True, **{k: e[k] for k in (
            "employee_id", "name", "title", "department", "employment_type", "scheduled_hours_per_week",
            "start_date", "work_arrangement", "work_state", "email")},
            "manager": {"employee_id": mgr["employee_id"], "name": mgr["name"], "email": mgr["email"]} if mgr else None,
            "status": "pre-start (future start date)" if start > hr.AS_OF else "active",
            "completed_years_of_service": hr.completed_years(start),
            "days_of_service": max(0, (hr.AS_OF - start).days), "as_of": hr.AS_OF.isoformat()}

    def _pto_table(self) -> list[dict]:
        c = self.by_id["HRM-01#overview"]
        rows = []
        pat = re.compile(r"Years of service: (?P<band>[^|]+?) \| Annual PTO: (?P<hours>\d+) hours \((?P<days>\d+) days\) \| "
                         r"Accrual per semi-monthly pay period: (?P<per>[\d.]+) hours")
        for m in pat.finditer(c.text):
            band = m["band"].strip()
            lo = int(re.search(r"\d+", band)[0]) if not band.lower().startswith("less") else 0
            hi = (int(re.findall(r"\d+", band)[-1]) if " to " in band else 2 if band.lower().startswith("less") else 10**6)
            rows.append(dict(band=band, lo=lo, hi=hi, annual=float(m["hours"]), days=int(m["days"]),
                             per_period=float(m["per"]), row=m[0]))
        return rows

    def check_pto_balance(self, employee_id: str, projection_date: Optional[str] = None) -> dict[str, Any]:
        e, err = self._emp(employee_id)
        if err:
            return err
        start = hr.parse_date(e["start_date"])
        years = hr.completed_years(start)
        rows = self._pto_table()
        row = next((r for r in rows if r["lo"] <= years <= r["hi"]), None)
        cap_m = re.search(r"balance reaches ([\d.]+) times your annual PTO", self.by_id["HRM-01#accrual-cap"].text)
        if row is None or cap_m is None:
            return {"ok": False, "error": "could not read the PTO accrual table / cap from the manual"}
        bal = hr.PTO[e["employee_id"]]
        cap = float(cap_m[1]) * row["annual"]
        hours_per_day = row["annual"] / row["days"]
        evidence = [_ev(self.by_id["HRM-01#overview"], row["row"]), _ev(self.by_id["HRM-01#accrual-cap"], cap_m[0])]
        out: dict[str, Any] = {
            "ok": True, "mock_data": True, "employee_id": e["employee_id"], "name": e["name"], "as_of": hr.AS_OF.isoformat(),
            "balance_hours": bal["balance_hours"], "balance_days": round(bal["balance_hours"] / hours_per_day, 2),
            "hours_per_day": hours_per_day,
            "used_ytd_hours": bal["used_ytd_hours"], "pending_requests": bal["pending_requests"],
            "policy_rate": {"service_band": row["band"], "annual_hours": row["annual"],
                            "accrual_per_semi_monthly_period_hours": row["per_period"], "accrual_cap_hours": cap},
            "at_accrual_cap": bal["balance_hours"] >= cap, "hours_until_cap": round(max(0.0, cap - bal["balance_hours"]), 2),
            "evidence": evidence, "notes": [],
        }
        if e["employment_type"] != "Full-time":
            out["notes"].append("Part-time employees accrue PTO in proportion to their scheduled hours and interns at the part-time "
                                "rate (HRM-01 Eligibility); the manual does not give the proration formula, so the full-time rate "
                                "shown is an upper bound, not this employee's rate.")
        if start > hr.AS_OF:
            out["notes"].append("Employee has not started yet; PTO accrues from the first day of employment.")
        if projection_date:
            try:
                target = hr.parse_date(projection_date)
            except ValueError:
                return {"ok": False, "error": "projection_date must be YYYY-MM-DD"}
            # ESTIMATE: semi-monthly periods assumed to end on the 15th and the last day of each month (the manual says
            # semi-monthly but not the dates); ignores scheduled time off.
            periods, d = 0, max(hr.AS_OF, start - timedelta(days=1))
            while d < target:
                d += timedelta(days=1)
                if d <= target and (d.day == 15 or (d + timedelta(days=1)).day == 1):
                    periods += 1
            projected = min(cap, bal["balance_hours"] + periods * row["per_period"])
            out["projection"] = {"date": target.isoformat(), "pay_periods_assumed": periods,
                                 "estimated_balance_hours": round(projected, 2),
                                 "assumptions": "periods end on the 15th and last day of the month; no time off taken; cap applied"}
        return out

    def lookup_benefits_status(self, employee_id: str) -> dict[str, Any]:
        e, err = self._emp(employee_id)
        if err:
            return err
        start = hr.parse_date(e["start_date"])
        overview, elig, enroll = (self.by_id[k] for k in ("HRM-05#overview", "HRM-05#eligibility-by-employment-type", "HRM-05#enrollment"))
        evidence, notes = [], []
        etype = e["employment_type"]
        row = re.search(rf"Employment type: {etype} \| Eligibility: [^\n]+", elig.text)
        if not row:
            return {"ok": False, "error": f"the manual has no eligibility row for {etype!r}"}
        evidence.append(_ev(elig, row[0]))
        hours_m = re.search(r"scheduled for (\d+) or more hours per week", row[0])
        if etype == "Full-time":
            eligible = ["health", "dental", "vision", "retirement (401(k))", "other (life/disability/EAP)"]
        elif etype == "Part-time" and hours_m:
            full = e["scheduled_hours_per_week"] >= int(hours_m[1])
            eligible = ["health", "dental", "vision", "retirement (401(k))"] if full else ["retirement (401(k)) only"]
            notes.append(f"Scheduled {e['scheduled_hours_per_week']} h/week vs the {hours_m[1]}-hour threshold in the manual.")
        else:
            eligible = [row[0].split("Eligibility: ")[1]]
        cov_m = re.search(r"starting the first of the month after their start date", overview.text)
        if cov_m and etype == "Full-time":
            evidence.append(_ev(overview, cov_m[0]))
        new_m = re.search(r"New hires enroll within (\d+) days of their start date", enroll.text)
        evidence.append(_ev(enroll, new_m[0])) if new_m else None
        ope_m = re.search(r"Open enrollment runs each \w+ for coverage beginning [\w ]+\d+", enroll.text)
        evidence.append(_ev(enroll, ope_m[0])) if ope_m else None

        el = hr.BENEFITS[e["employee_id"]]
        coverage_start = _first_of_next_month(start) if etype == "Full-time" else None
        deadline = start + timedelta(days=int(new_m[1])) if new_m else None
        if start > hr.AS_OF:
            status = "not_started"
        elif not any(el[k] for k in ("health", "dental", "vision")) and el["retirement_contribution_pct"] is None:
            status = "no_elections_on_file"
        else:
            status = "enrolled"
        return {"ok": True, "mock_data": True, "employee_id": e["employee_id"], "name": e["name"],
                "employment_type": etype, "as_of": hr.AS_OF.isoformat(),
                "eligible_for": eligible, "enrollment_status": status,
                "elections_on_file": {k: v for k, v in el.items() if k != "coverage_effective"},
                "coverage_effective_on_file": el["coverage_effective"],
                "computed_by_policy": {"coverage_starts": coverage_start.isoformat() if coverage_start else None,
                                       "new_hire_enrollment_deadline": deadline.isoformat() if deadline else None},
                "company_match_rate": "not available (not in the manual or the mock data)",
                "notes": notes, "evidence": evidence}

    def create_mock_hr_ticket(self, employee_id: str, category: str, summary: str, details: str = "",
                              priority: str = "normal", policy_refs: Optional[list[str]] = None) -> dict[str, Any]:
        e, err = self._emp(employee_id)
        if err:
            return err
        refs = [r for r in (policy_refs or []) if r in self.by_id]
        t = self.tickets.create(employee_id=e["employee_id"], requester=e["name"], category=category,
                                summary=summary.strip()[:200], details=details.strip()[:2000], priority=priority,
                                policy_refs=refs, mock=True)
        return {"ok": True, "mock_operation": True, "ticket": t,
                "ignored_policy_refs": [r for r in (policy_refs or []) if r not in self.by_id],
                "note": "Mock ticket written to a local JSON file; no real HR system was contacted."}

    def draft_hr_email(self, employee_id: str, recipient: str, topic: str, key_points: list[str],
                       policy_refs: Optional[list[str]] = None, tone: str = "professional") -> dict[str, Any]:
        e, err = self._emp(employee_id)
        if err:
            return err
        mgr = hr.EMPLOYEES.get(e["manager_id"] or "")
        if recipient == "manager":
            if not mgr:
                return {"ok": False, "error": "this employee has no manager on file; use recipient='hr'"}
            to_name, to_addr = mgr["name"], mgr["email"]
        elif recipient == "hr":
            to_name, to_addr = "HR Team", "hr@example.com"
        else:
            to_name, to_addr = "Benefits Team", "benefits@example.com"
        cites, unknown = [], []
        for r in policy_refs or []:
            (cites if r in self.by_id else unknown).append(self.by_id[r].label if r in self.by_id else r)
        greet = {"professional": f"Hello {to_name.split()[0]},", "friendly": f"Hi {to_name.split()[0]},", "formal": f"Dear {to_name},"}.get(tone, f"Hello {to_name.split()[0]},")
        t = topic.strip().rstrip(".")
        t = t[0].lower() + t[1:] if len(t) > 1 and not t[1].isupper() else t       # "Adding my..." -> "adding my..."
        body = [greet, "", f"I'm writing about {t}.", ""]
        body += [f"- {p.strip()}" for p in key_points if p.strip()]
        if cites:
            body += ["", "Relevant policy sections (HR Policy Manual):"] + [f"- {c}" for c in cites]
        body += ["", "Could you please confirm the next steps or let me know if you need anything else from me?", "",
                 "Thank you," if tone != "formal" else "Sincerely,", e["name"]]
        return {"ok": True, "mock_operation": True, "sent": False,
                "to": {"name": to_name, "email": to_addr}, "from": {"name": e["name"], "email": e["email"]},
                "subject": topic.strip().rstrip(".")[:80], "body": "\n".join(body),
                "unknown_policy_refs": unknown,
                "note": "Draft only. Nothing was sent; the employee must review and send it."}

    # ------------------------------------------------------- compliance (hybrid)

    def check_policy_compliance(self, request_type: str, employee_id: Optional[str] = None,
                                consecutive_business_days: Optional[int] = None, amount_usd: Optional[float] = None,
                                consecutive_days_off: Optional[int] = None, notice_days: Optional[int] = None) -> dict[str, Any]:
        e = None
        if employee_id:
            e, err = self._emp(employee_id)
            if err:
                return err
        fn = {"remote_work_other_location": self._c_remote, "expense_report": self._c_expense, "pto_request": self._c_pto,
              "parental_leave": self._c_parental, "fmla": self._c_fmla}.get(request_type)
        if fn is None:
            return {"ok": False, "error": f"unsupported request_type {request_type!r}",
                    "supported": ["remote_work_other_location", "expense_report", "pto_request", "parental_leave", "fmla"]}
        res = fn(e, consecutive_business_days=consecutive_business_days, amount_usd=amount_usd,
                 consecutive_days_off=consecutive_days_off, notice_days=notice_days)
        return {"ok": True, "request_type": request_type, "employee_id": e["employee_id"] if e else None,
                "mock_data_used": bool(e), "disclaimer": "Rule thresholds come from the HR manual text; 'interpretation' and "
                "'next_steps' are suggestions, not company policy.", **res}

    def _c_remote(self, e, consecutive_business_days=None, **_):
        c = self.by_id["HRM-03#work-location"]
        m = re.search(r"more than (\d+) consecutive business days requires advance approval from (\w+)", c.text)
        if not m:
            return {"verdict": "insufficient_information", "interpretation": "Could not read the rule from the manual."}
        limit, who = int(m[1]), m[2]
        ev = [_ev(c, m[0])]
        if consecutive_business_days is None:
            return {"verdict": "insufficient_information", "rule": f"more than {limit} consecutive business days -> advance approval from {who}",
                    "evidence": ev, "interpretation": "Provide consecutive_business_days to evaluate."}
        if consecutive_business_days > limit:
            return {"verdict": "approval_required", "rule": f"more than {limit} consecutive business days -> advance approval from {who}",
                    "required_approvals": [who], "evidence": ev,
                    "interpretation": f"{consecutive_business_days} consecutive business days is more than {limit}.",
                    "next_steps": [f"Request {who} approval before the work period starts."]}
        return {"verdict": "no_approval_trigger", "rule": f"more than {limit} consecutive business days -> advance approval from {who}",
                "evidence": ev,
                "interpretation": f"{consecutive_business_days} consecutive business days is not more than {limit}, so by the wording of the rule "
                                  f"{who} approval is not triggered" + (" (it is exactly at the limit)." if consecutive_business_days == limit else "."),
                "next_steps": [f"Because this is my reading of the wording{' and it is exactly at the limit' if consecutive_business_days == limit else ''}, confirm with {who} "
                               "if the work location differs from the address on file."]}

    def _c_expense(self, e, amount_usd=None, **_):
        c = self.by_id["HRM-04#approval-limits"]
        m = re.search(r"Managers approve expenses up to \$([\d,]+) per report\. Reports above \$[\d,]+ also need approval from the ([\w ]+?)\.", c.text)
        if not m:
            return {"verdict": "insufficient_information", "interpretation": "Could not read the approval limits from the manual."}
        limit = float(m[1].replace(",", ""))
        ev = [_ev(c, m[0])]
        if amount_usd is None:
            return {"verdict": "insufficient_information", "evidence": ev, "interpretation": "Provide amount_usd (the report total)."}
        if amount_usd > limit:
            return {"verdict": "approval_required", "required_approvals": ["manager", m[2]], "evidence": ev,
                    "rule": f"manager up to ${limit:,.0f} per report; above that also the {m[2]}",
                    "interpretation": f"${amount_usd:,.2f} is above ${limit:,.0f}.",
                    "next_steps": [f"Route the report to your manager and the {m[2]}."]}
        return {"verdict": "manager_approval_only", "required_approvals": ["manager"], "evidence": ev,
                "rule": f"manager up to ${limit:,.0f} per report; above that also the {m[2]}",
                "interpretation": f"${amount_usd:,.2f} is within the manager limit of ${limit:,.0f}."}

    def _c_pto(self, e, consecutive_days_off=None, notice_days=None, **_):
        c = self.by_id["HRM-01#requesting-time-off"]
        m = re.search(r"at least (\w+) weeks ahead for absences of (\w+) or more consecutive days", c.text)
        if not m or _num(m[1]) is None or _num(m[2]) is None:
            return {"verdict": "insufficient_information", "interpretation": "Could not read the notice rule from the manual."}
        weeks, days_thr = _num(m[1]), _num(m[2])
        ev = [_ev(c, m[0])]
        rule = f"absences of {days_thr}+ consecutive days: submit at least {weeks} weeks ahead; approval depends on business needs"
        if consecutive_days_off is None:
            return {"verdict": "insufficient_information", "rule": rule, "evidence": ev, "interpretation": "Provide consecutive_days_off."}
        out: dict[str, Any] = {"rule": rule, "evidence": ev, "required_approvals": ["manager"], "next_steps": []}
        if consecutive_days_off >= days_thr:
            if notice_days is None:
                out.update(verdict="insufficient_information", interpretation=f"Needs at least {weeks} weeks' notice; notice_days not provided.")
            elif notice_days < weeks * 7:
                out.update(verdict="notice_requirement_not_met",
                           interpretation=f"{notice_days} days of notice is less than {weeks} weeks ({weeks * 7} days).",
                           next_steps=["Ask your manager whether an exception is possible; the manual sets the notice period but does not describe exceptions."])
            else:
                out.update(verdict="notice_requirement_met", interpretation=f"{notice_days} days of notice meets the {weeks}-week requirement. Manager approval still depends on business needs.")
        else:
            out.update(verdict="no_advance_notice_rule", interpretation=f"Fewer than {days_thr} consecutive days: the manual sets no minimum notice (manager approval still applies).")
        if e and e["employment_type"] == "Full-time":      # cross-check against the mock PTO balance
            pto = self.check_pto_balance(e["employee_id"])
            if pto.get("ok"):
                hpd = pto["hours_per_day"]
                need = consecutive_days_off * hpd
                out["pto_balance_check"] = {"hours_requested": need, "balance_hours": pto["balance_hours"], "sufficient": pto["balance_hours"] >= need, "remaining_hours": round(pto["balance_hours"] - need, 2),
                                            "assumes_hours_per_day": hpd, "mock_data": True}
        return out

    def _c_parental(self, e, **_):
        c = self.by_id["HRM-09#eligibility"]
        m = re.search(r"Full-time employees are eligible for parental leave after (\d+) days of service", c.text)
        amt = re.search(r"Parental leave \| Amount: [^|]+\| Paid\?: [^\n]+", self.by_id["HRM-09#overview"].text)
        notice = re.search(r"Give (\d+) days' notice for foreseeable leave", self.by_id["HRM-09#requesting-leave"].text)
        if not (m and amt):
            return {"verdict": "insufficient_information", "interpretation": "Could not read the parental leave rule from the manual."}
        ev = [_ev(c, m[0]), _ev(self.by_id["HRM-09#overview"], amt[0])] + ([_ev(self.by_id["HRM-09#requesting-leave"], notice[0])] if notice else [])
        thr = int(m[1])
        if e is None:
            return {"verdict": "insufficient_information", "evidence": ev, "interpretation": "Provide employee_id to check eligibility."}
        start = hr.parse_date(e["start_date"])
        days = (hr.AS_OF - start).days
        if e["employment_type"] != "Full-time":
            return {"verdict": "unclear", "evidence": ev, "rule": f"full-time employees eligible after {thr} days of service",
                    "interpretation": f"The manual states parental-leave eligibility only for full-time employees; for {e['employment_type']} employees it does not say.",
                    "next_steps": ["Ask HR whether parental leave applies to your employment type."]}
        if days >= thr:
            return {"verdict": "eligible", "evidence": ev, "rule": f"full-time employees eligible after {thr} days of service",
                    "days_of_service": days, "interpretation": f"{days} days of service is at least {thr}.",
                    "next_steps": ["Notify your manager and HR" + (f" with {notice[1]} days' notice if the leave is foreseeable." if notice else ".")]}
        return {"verdict": "not_yet_eligible", "evidence": ev, "rule": f"full-time employees eligible after {thr} days of service",
                "days_of_service": max(days, 0), "eligible_from": (start + timedelta(days=thr)).isoformat(),
                "interpretation": f"{max(days, 0)} days of service is fewer than {thr}."}

    def _c_fmla(self, e, **_):
        c = self.by_id["HRM-09#eligibility"]
        m = re.search(r"FMLA applies after (\d+) months of service and ([\d,]+) hours worked in the previous \d+ months, at locations with (\d+) or more employees within (\d+) miles", c.text)
        if not m:
            return {"verdict": "insufficient_information", "interpretation": "Could not read the FMLA rule from the manual."}
        ev = [_ev(c, m[0])]
        if e is None:
            return {"verdict": "insufficient_information", "evidence": ev, "interpretation": "Provide employee_id."}
        months_needed, hours_needed = int(m[1]), int(m[2].replace(",", ""))
        start = hr.parse_date(e["start_date"])
        months = (hr.AS_OF.year - start.year) * 12 + hr.AS_OF.month - start.month - (hr.AS_OF.day < start.day)
        hours = e["hours_worked_last_12_months"]
        ok_m, ok_h = months >= months_needed, hours >= hours_needed
        return {"verdict": "eligible_on_service_and_hours" if ok_m and ok_h else "not_eligible_yet", "evidence": ev,
                "rule": f"{months_needed} months of service, {hours_needed} hours in the previous 12 months, worksite with {m[3]}+ employees within {m[4]} miles",
                "checked": {"months_of_service": months, "hours_last_12_months": hours, "mock_data": True},
                "interpretation": f"Service {months} mo ({'meets' if ok_m else 'below'} {months_needed}); hours {hours} ({'meets' if ok_h else 'below'} {hours_needed}). "
                                  "The worksite-size condition is not in the mock data and was not checked.",
                "next_steps": ["HR confirms eligibility (HRM-09 Requesting leave)."]}
