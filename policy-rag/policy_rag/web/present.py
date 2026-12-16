"""Turns an agent run into what a browser needs: citations with snippets, and a concise tool-call trace.

Everything here is derived from the recorded MCP tool results (ToolCall.result), never from the answer text alone:
a citation is only listed when a tool actually returned that passage, so the UI cannot show a source that was not retrieved.
"""
from __future__ import annotations

import json
from typing import Any

from ..agent import ToolCall

MAX_CITATIONS = 8
EXCERPT_CHARS = 300


def _clip(text: str, n: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1].rsplit(" ", 1)[0] + "…"


def compact_args(args: dict) -> dict:
    """Arguments for display: long strings/lists are shortened (the full values stay in the MCP call itself)."""
    out = {}
    for k, v in args.items():
        if isinstance(v, str):
            out[k] = _clip(v, 80)
        elif isinstance(v, list):
            out[k] = [_clip(x, 40) if isinstance(x, str) else x for x in v[:4]] + (["…"] if len(v) > 4 else [])
        else:
            out[k] = v
    return out


def summarize_result(name: str, out: dict | None) -> str:
    """One short line describing what a tool returned."""
    if not out:
        return "no result"
    if not out.get("ok", True):
        return f"error: {_clip(out.get('error', 'unknown'), 120)}"
    try:
        if name == "search_policy_documents":
            if not out.get("in_scope", True):
                return f"out of scope ({out.get('blocked', 'blocked')}) - no passages returned"
            ids = [r["chunk_id"] for r in out.get("results", [])]
            return f"{len(ids)} passages ({out.get('answerability', 'full')} coverage {out.get('coverage')}): " + ", ".join(ids[:4]) + (" …" if len(ids) > 4 else "")
        if name == "get_policy_section":
            return out.get("cite") or f"table of contents for {out.get('policy_id')} ({len(out.get('sections', []))} sections)"
        if name == "lookup_employee_profile":
            return f"{out['name']} ({out['employee_id']}), {out['employment_type']}, {out['work_arrangement']}"
        if name == "check_pto_balance":
            return f"balance {out['balance_hours']} h ({out['balance_days']} days)" + ("; at accrual cap" if out.get("at_accrual_cap") else "")
        if name == "lookup_benefits_status":
            return f"status {out['enrollment_status']}; eligible for {len(out['eligible_for'])} benefit(s)"
        if name == "check_policy_compliance":
            return f"{out['request_type']} -> {out['verdict']}"
        if name == "create_mock_hr_ticket":
            return f"{out['ticket']['ticket_id']} created (mock)"
        if name == "draft_hr_email":
            return f"draft to {out['to']['name']}: {_clip(out['subject'], 60)} (not sent)"
    except (KeyError, TypeError):
        pass
    return _clip(json.dumps(out, default=str), 120)


def trace_view(trace: list[ToolCall]) -> list[dict[str, Any]]:
    return [{"step": i, "tool": c.name, "args": compact_args(c.arguments), "ok": c.ok, "ms": c.ms,
             "summary": summarize_result(c.name, c.result) if c.ok else f"error: {_clip(c.error or 'unknown', 120)}"}
            for i, c in enumerate(trace, 1)]


def extract_citations(trace: list[ToolCall], answer: str) -> list[dict[str, Any]]:
    """Citations backing the answer.

    kind "quote"   - a verbatim quote that a tool returned as evidence (compliance/PTO/benefits tools).
    kind "excerpt" - the opening of a retrieved passage, listed only when the answer names that passage's citation label
                     (the offline composer and the Claude prompt both print "[HRM-03 › Work location, p.3]").
    """
    cites: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def add(chunk_id: str, cite: str, snippet: str, kind: str) -> None:
        key = (chunk_id, " ".join(snippet.split())[:120])
        if key not in seen and len(cites) < MAX_CITATIONS:
            seen.add(key)
            cites.append({"chunk_id": chunk_id, "cite": cite, "snippet": snippet, "kind": kind})

    for c in trace:
        out = c.result or {}
        if not c.ok:
            continue
        for e in out.get("evidence", []) or []:
            add(e["chunk_id"], e["cite"], e["quote"], "quote")
    for c in trace:
        out = c.result or {}
        if not c.ok:
            continue
        passages = out.get("results", []) if c.name == "search_policy_documents" else [out] if c.name == "get_policy_section" and out.get("text") else []
        for r in passages:
            if r.get("cite") and r["cite"] in answer:
                add(r["chunk_id"], r["cite"], _clip(r["text"], EXCERPT_CHARS), "excerpt")
    return cites
