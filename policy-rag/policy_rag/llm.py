"""LLM backends.

AnthropicLLM   - real generation (set ANTHROPIC_API_KEY, `pip install anthropic`).
ExtractiveLLM  - offline fallback so the project runs with no key. It reads the *same prompt* the
                 real model would get and answers extractively: it quotes the most relevant
                 sentences verbatim. It is a stand-in for demos/tests, not a quality benchmark.
"""
from __future__ import annotations

import json
import os
import re
from typing import Protocol

from .prompting import QUERY_REWRITE_PROMPT
from .retrieval import content_words, term_alternatives, tokenize

DEFAULT_MODEL = os.environ.get("POLICY_RAG_MODEL", "claude-sonnet-5-5")


class LLM(Protocol):
    name: str

    def generate(self, system: str, user: str) -> str: ...
    def rewrite(self, question: str) -> list[str]: ...


class AnthropicLLM:
    def __init__(self, model: str = DEFAULT_MODEL):
        import anthropic  # imported lazily so the package works without it

        self.client = anthropic.Anthropic()
        self.model = model
        self.name = f"anthropic:{model}"

    def _call(self, system: str, user: str, max_tokens: int) -> str:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=0,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")

    def generate(self, system: str, user: str) -> str:
        return self._call(system, user, 1800)

    def rewrite(self, question: str) -> list[str]:
        try:
            raw = self._call("You rewrite search queries.", QUERY_REWRITE_PROMPT.format(question=question), 300)
            data = json.loads(raw[raw.find("[") : raw.rfind("]") + 1])
            return [str(q) for q in data][:3]
        except Exception:
            return []  # rewriting is best-effort; retrieval still works without it


_SOURCE = re.compile(r'<source chunk_id="([^"]+)" doc_id="([^"]+)"[^>]*>\n(.*?)\n</source>', re.DOTALL)
_QUESTION = re.compile(r"<question>\n(.*?)\n</question>", re.DOTALL)
_NOT_FOUND = re.compile(r"terms_not_found: (.*)")
_SENT = re.compile(r"(?<![ap]\.m)(?<=[.!?])\s+|\n+")


class ExtractiveLLM:
    name = "offline-extractive"

    def rewrite(self, question: str) -> list[str]:
        return []

    def generate(self, system: str, user: str) -> str:
        q = _QUESTION.search(user)
        question = q.group(1) if q else ""
        qterms = [term_alternatives(w) for w in content_words(question)]
        sources = _SOURCE.findall(user)

        # Weight each question term by how rare it is among the retrieved sentences (so "parental" counts
        # more than "paid" or "leave"), score every sentence by the weight of the terms it contains, and
        # keep a chunk's best sentence when it is clearly relevant compared with the best sentence overall.
        import math

        all_sents = [(cid, did, [t for t in _SENT.split(txt.strip()) if t.strip()]) for cid, did, txt in sources]
        sent_tokens = [set(tokenize(t)) for _c, _d, ts in all_sents for t in ts]
        n = max(1, len(sent_tokens))
        weights = [math.log(1 + n / (1 + sum(1 for st in sent_tokens if alts & st))) for alts in qterms]

        scored_by_source = []
        for chunk_id, doc_id, sents_ in all_sents:
            sents = []
            for pos, sent in enumerate(sents_):
                toks = set(tokenize(sent))
                matched = sum(1 for alts in qterms if alts & toks)
                sc = sum(w for alts, w in zip(qterms, weights) if alts & toks)
                if matched:
                    sents.append((sc, -pos, sent, matched))
            sents.sort(reverse=True)
            scored_by_source.append((chunk_id, doc_id, sents))
        best = max((s[0][0] for _c, _d, s in scored_by_source if s), default=0.0)
        floor = 0.35 * best

        picks = []   # (score, source_index, chunk_id, doc_id, sentence)
        for si, (chunk_id, doc_id, sents) in enumerate(scored_by_source):
            for rank, (sc, _p, sent, matched) in enumerate(sents[:2]):
                if sc >= floor and matched >= (1 if len(qterms) <= 2 else 2) and (rank == 0 or sc >= 0.75 * sents[0][0]):
                    picks.append((sc, si, chunk_id, doc_id, sent))
        picks = sorted(sorted(picks, key=lambda p: -p[0])[:8], key=lambda p: p[1])   # best 8, in retrieval order

        claims, docs = [], set()
        for _sc, _si, chunk_id, doc_id, sent in picks:
            claims.append({
                "type": "policy_fact",
                "text": sent.rstrip("."),
                "citations": [{"chunk_id": chunk_id, "quote": sent}],
            })
            docs.add(doc_id)

        if len(docs) >= 3:
            claims.append({
                "type": "recommendation",
                "text": "Several policies apply to this question; confirm how they combine for your situation "
                        "with your manager or HR before you act.",
                "citations": [],
            })
        nf = _NOT_FOUND.search(user)
        gaps = [f"The policies do not mention: {nf.group(1)}"] if nf else []
        return json.dumps({
            "status": "partial" if gaps else "answered",
            "summary": f"(Offline extractive mode: the most relevant manual sentences from {len(docs)} policy section(s), "
                       "quoted without interpretation. Use the Claude backend for a synthesized answer.)",
            "claims": claims,
            "gaps": gaps,
        })


class ReplayLLM:
    """Returns stored answers for known questions (examples/reference_answers.json) and falls back to the
    extractive backend for anything else. The stored answers are HAND-WRITTEN reference answers that show
    what a good model response looks like; they are still run through retrieval and validation, so a quote
    that is not in the retrieved context, or a wrong number, is dropped exactly as for a live model."""

    name = "replay:reference-answers"

    def __init__(self, path=None):
        from pathlib import Path

        path = Path(path or Path(__file__).resolve().parent.parent / "examples" / "reference_answers.json")
        self.answers = {a["question"]: a["answer"] for a in json.loads(path.read_text())["answers"]}
        self.fallback = ExtractiveLLM()

    def rewrite(self, question: str) -> list[str]:
        return []

    def generate(self, system: str, user: str) -> str:
        m = _QUESTION.search(user)
        q = (m.group(1) if m else "").replace("&lt;", "<").strip()
        if q in self.answers:
            return json.dumps(self.answers[q])
        return self.fallback.generate(system, user)


def build_llm() -> LLM:
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return AnthropicLLM()
        except ImportError:
            print("[policy_rag] anthropic package not installed; using offline extractive backend")
    return ExtractiveLLM()
