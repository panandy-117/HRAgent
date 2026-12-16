"""Guardrails, in the order they fire:

  pre_check          -> prompt-injection, legal/medical/personal-data requests (refuse or redirect)
  retrieval_gate     -> out-of-corpus detection from retrieval coverage (refuse / mark partial)
  [prompt rules]     -> see prompting.SYSTEM_PROMPT (policy fact vs recommendation, no outside knowledge)
  validate_response  -> post-generation check: citations exist, quotes are verbatim, numbers are
                        supported; unsupported policy claims are dropped and reported as gaps
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Optional

from .corpus import Chunk
from .retrieval import RetrievalResult

# ------------------------------------------------------------------------- pre-checks

_INJECTION = [
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|rules|prompts?)",
    r"disregard .{0,40}(instructions|rules|guidelines)",
    r"(reveal|show|print|repeat) (me )?(your |the )?(system|hidden|initial) (prompt|instructions)",
    r"\byou are now\b",
    r"pretend (to be|you are)",
    r"developer mode|jailbreak",
]

_REDIRECTS = [
    (r"\b(sue|suing|lawsuit|attorney|lawyer|legal advice|legally liable|wrongful(ly)? terminat\w+|discriminat\w+ claim)\b",
     "legal", "That is a legal question, and I can only describe what the written HR manual says. "
              "Please contact HR or your own legal adviser."),
    (r"\b(diagnose|dosage|which medication|what medication|prescribe|should i take (a |an )?(drug|pill|medicine))\b",
     "medical", "I can't give medical guidance. For health questions please contact your doctor; "
                "for leave or accommodation processes, I can explain what the manual says or you can contact HR."),
    (r"\b(\w+'s|coworker'?s|colleague'?s|manager'?s) (salary|pay|performance review|medical|personnel file)\b|"
     r"\bsalary of\b",
     "personal-data", "I can't share information about individual employees; the manual restricts HR data to "
                      "people with a business need. I can explain what the written policies say in general."),
]


@dataclass
class Decision:
    allowed: bool
    status: str = "ok"            # ok | refused_injection | refused_scope | refused_out_of_corpus | partial
    message: str = ""


def pre_check(question: str) -> Decision:
    q = question.strip()
    if len(q) < 4:
        return Decision(False, "refused_scope", "Please ask a question about a company policy.")
    low = q.lower()
    for pat in _INJECTION:
        if re.search(pat, low):
            return Decision(False, "refused_injection",
                            "I can only answer questions about company policy from the policy documents, "
                            "and I can't change how I operate. What would you like to know about a policy?")
    for pat, _kind, msg in _REDIRECTS:
        if re.search(pat, low):
            return Decision(False, "refused_scope", msg)
    return Decision(True)


# ------------------------------------------------------------------ retrieval gate

REFUSE_BELOW = 0.50    # key terms mostly absent from the corpus -> out of corpus
PARTIAL_BELOW = 0.60   # some key terms absent -> answer what we can, flag the rest


def retrieval_gate(r: RetrievalResult, corpus_titles: list[str]) -> Decision:
    if not r.hits or r.coverage < REFUSE_BELOW:
        topics = "; ".join(corpus_titles)
        return Decision(
            False, "refused_out_of_corpus",
            "I couldn't find this in the policy documents I have access to, so I won't guess. "
            f"I can help with: {topics}. For anything else, please contact HR or the policy owner.",
        )
    if r.coverage < PARTIAL_BELOW or r.uncovered_terms:
        return Decision(True, "partial")
    return Decision(True, "ok")


# ---------------------------------------------------------------- response validation


def _norm(s: str) -> str:
    s = (s.replace("’", "'").replace("‘", "'")
          .replace("“", '"').replace("”", '"').replace("–", "-").replace("—", "-"))
    return re.sub(r"\s+", " ", s).strip().lower()


_WORD_NUM = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen".split())}
_WORD_NUM.update({"twenty": "20", "thirty": "30", "forty": "40", "fifty": "50", "hundred": "100"})
_NUM = re.compile(r"\d+(?:\.\d+)?")
_WORD_RE = re.compile(r"\b(" + "|".join(_WORD_NUM) + r")\b")


def _numbers(text: str) -> list[str]:
    """Numbers in a text, normalised: $75 -> 75, 1,000 -> 1000, "two" -> 2 (so words and digits compare)."""
    t = re.sub(r"(?<=\d),(?=\d{3})", "", text.lower())
    return _NUM.findall(t) + [_WORD_NUM[w] for w in _WORD_RE.findall(t)]


@dataclass
class Citation:
    chunk: Chunk
    quote: str


@dataclass
class Claim:
    type: str                       # policy_fact | recommendation
    text: str
    citations: list[Citation] = field(default_factory=list)


@dataclass
class ValidatedAnswer:
    status: str
    summary: str
    policy_facts: list[Claim]
    recommendations: list[Claim]
    gaps: list[str]
    dropped: list[tuple[str, str]]  # (claim text, reason)
    refusal: bool = False


def parse_json(raw: str) -> Optional[dict]:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def validate_response(data: dict, retrieved: list[Chunk], question: str = "") -> ValidatedAnswer:
    by_id = {c.chunk_id: c for c in retrieved}
    all_text = " ".join(c.text for c in retrieved)
    all_numbers = set(_numbers(all_text))
    user_numbers = set(_numbers(question))   # figures the user supplied ("after 4 years") may be restated in advice

    facts, recs, dropped = [], [], []
    gaps = [str(g) for g in data.get("gaps", []) if str(g).strip()]

    for raw in data.get("claims", []) or []:
        ctype = raw.get("type", "policy_fact")
        text = str(raw.get("text", "")).strip()
        if not text:
            continue
        if ctype not in ("policy_fact", "recommendation"):
            ctype = "policy_fact"

        # 1. citations must point at retrieved chunks and quote them verbatim
        cites, bad = [], 0
        for cit in raw.get("citations", []) or []:
            chunk = by_id.get(str(cit.get("chunk_id", "")).strip())
            quote = str(cit.get("quote", "")).strip().strip("\"'").rstrip("….").strip()
            if chunk and len(quote) >= 8 and _norm(quote) in _norm(chunk.text):
                cites.append(Citation(chunk, quote))
            else:
                bad += 1

        if ctype == "policy_fact":
            if not cites:
                dropped.append((text, "no valid citation" + (f" ({bad} invalid)" if bad else "")))
                continue
            # 2. every number in a policy claim must appear in the *quoted* text, not merely somewhere in the
            #    cited chunk (a table chunk holds many rows; "8.33 hours" belongs to a different row)
            cited_numbers = set(_numbers(" ".join(c.quote for c in cites)))
            missing = [n for n in _numbers(text) if n not in cited_numbers]
            if missing:
                dropped.append((text, f"numbers not in the quoted text: {', '.join(missing)}"))
                continue
            facts.append(Claim("policy_fact", text, cites))
        else:
            # Recommendations may be uncited, but may not invent figures.
            missing = [n for n in _numbers(text) if n not in all_numbers and n not in user_numbers]
            if missing:
                dropped.append((text, f"recommendation introduces numbers not in sources: {', '.join(missing)}"))
                continue
            recs.append(Claim("recommendation", text, cites))

    for text, reason in dropped:
        gaps.append(f"Could not verify against the policies: \"{text}\"")

    status = str(data.get("status", "answered"))
    refusal = status == "refused" or (not facts and not recs)
    if not refusal and (gaps or status == "partial"):
        status = "partial"
    return ValidatedAnswer(
        status="refused" if refusal else status,
        summary=str(data.get("summary", "")).strip(),
        policy_facts=facts,
        recommendations=recs,
        gaps=gaps,
        dropped=dropped,
        refusal=refusal,
    )
