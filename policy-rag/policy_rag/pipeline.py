"""End-to-end orchestration: guardrails -> rewrite -> retrieve -> prompt -> generate -> validate -> render."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from . import guardrails as g
from .corpus import Chunk, load_chunks
from .llm import LLM, build_llm
from .prompting import build_messages
from .retrieval import Filters, RetrievalResult, Retriever


@dataclass
class RagAnswer:
    status: str                     # answered | partial | refused_* | unsupported
    text: str                       # rendered markdown for the user
    validated: Optional[g.ValidatedAnswer] = None
    retrieval: Optional[RetrievalResult] = None
    trace: dict = field(default_factory=dict)


class PolicyRAG:
    def __init__(self, llm: Optional[LLM] = None, chunks: Optional[list[Chunk]] = None):
        self.chunks = chunks or load_chunks()
        self.retriever = Retriever(self.chunks)
        self.llm = llm or build_llm()
        self.titles = list(dict.fromkeys(f"{c.title} ({c.doc_id})" for c in self.chunks))

    def answer(self, question: str, k: int = 6, filters: Optional[Filters] = None) -> RagAnswer:
        trace: dict = {"llm": self.llm.name}

        # 1. Input guardrails
        pre = g.pre_check(question)
        if not pre.allowed:
            return RagAnswer(pre.status, pre.message, trace={**trace, "stage": "pre_check"})

        # 2. Retrieval (rule-based rewrite inside; optional LLM rewrite added as extra queries)
        extra = self.llm.rewrite(question)
        r = self.retriever.retrieve(question, k=k, filters=filters, extra_queries=extra)
        trace.update(queries=r.queries, coverage=round(r.coverage, 2), uncovered=r.uncovered_terms,
                     retrieved=[(h.chunk.chunk_id, round(h.score, 2)) for h in r.hits])

        # 3. Out-of-corpus gate
        gate = g.retrieval_gate(r, self.titles)
        if not gate.allowed:
            return RagAnswer(gate.status, gate.message, retrieval=r, trace={**trace, "stage": "retrieval_gate"})

        # 4. Generate (retry once if the model does not return valid JSON)
        system, user = build_messages(question, r)
        data = g.parse_json(self.llm.generate(system, user))
        if data is None:
            data = g.parse_json(self.llm.generate(system, user + "\n\nYour previous reply was not valid JSON. Reply with the JSON object only."))
        if data is None:
            return RagAnswer("unsupported", "I couldn't produce a verifiable answer. Please contact HR.",
                             retrieval=r, trace={**trace, "stage": "parse"})

        # 5. Post-generation validation
        v = g.validate_response(data, r.chunks, question)
        trace["dropped"] = v.dropped
        if v.refusal:
            return RagAnswer("unsupported", "I couldn't find verifiable support for an answer in the policy "
                             "documents, so I won't guess. Please contact HR or the policy owner.",
                             validated=v, retrieval=r, trace={**trace, "stage": "validate"})

        status = "partial" if (gate.status == "partial" or v.status == "partial") else "answered"
        return RagAnswer(status, render(v, status), validated=v, retrieval=r, trace=trace)


def render(v: g.ValidatedAnswer, status: str) -> str:
    out = []
    if v.summary:
        out.append(v.summary)
    if v.policy_facts:
        out.append("\n**What the policies say**")
        for i, c in enumerate(v.policy_facts, 1):
            labels = "; ".join(dict.fromkeys(x.chunk.cite for x in c.citations))
            out.append(f"{i}. {c.text}  [{labels}]")
            for x in c.citations[:3]:
                out.append(f'   > "{x.quote}"')
    if v.recommendations:
        out.append("\n**Recommendations (suggestions, not company policy)**")
        for c in v.recommendations:
            out.append(f"- {c.text}")
    if v.gaps or status == "partial":
        out.append("\n**Not covered / needs follow-up**")
        for gap in v.gaps or ["Part of your question is not answered by the policy documents."]:
            out.append(f"- {gap}")
    seen = {}
    for c in v.policy_facts + v.recommendations:
        for x in c.citations:
            seen[x.chunk.chunk_id] = x.chunk.label
    if seen:
        out.append("\n**Sources**")
        out.extend(f"- {cid}: {label}" for cid, label in seen.items())
    return "\n".join(out)
