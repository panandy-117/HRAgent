# HR policy RAG assistant

Answers employee questions from the **Employee HR Policy Manual** (`data/Employee_HR_Policy_Manual.pdf`, 10 pages,
10 numbered policies) with citations, supporting quotes and guardrails.

```
pip install -r requirements.txt
python demo.py --trace          # showcase questions with retrieval / validation traces
python demo.py --reference      # replay hand-written reference answers (shows the target output, no API key needed)
python demo.py "Do interns get PTO?"
python -m pytest -q             # 79 tests
export ANTHROPIC_API_KEY=...    # real generation with Claude (POLICY_RAG_MODEL overrides the model)
```

**Generator backends.** With `ANTHROPIC_API_KEY` set the answer is written by Claude using the prompt in
`policy_rag/prompting.py`. Without a key the pipeline falls back to a crude *extractive* writer that only quotes
sentences (no synthesis, sometimes misses a part of a question). `--reference` replays answers I wrote by hand to show
what a good response looks like; they still pass through retrieval and validation. The Claude backend has not been run
in the environment this was built in.

## How the manual is turned into chunks (`policy_rag/corpus.py`)
Structure is read from the PDF's own formatting, not hard-coded:

| PDF element | Becomes |
|---|---|
| Heading `3. Remote Work` | policy `doc_id` **HRM-03**, title "Remote Work" (IDs are mine, from the section number) |
| Bold lead-in `Work location.` | one chunk, section "Work location" (opening paragraph = "Overview") |
| Table | rendered `Header: value \| Header: value`, attached to the paragraph it follows; tables that continue across a page break (e.g. Remote Work arrangements, p.2-3) are merged |
| Page footer `3 / 10` | page numbers on every chunk, so citations read `HRM-03 › Work location, p.3` |

60 chunks. A test checks every word in every chunk exists in the PDF text. `python -m policy_rag.corpus` dumps them.
`category` (Time off, Benefits, ...) is my own grouping, used only by the optional filter.

## Pipeline
| Stage | Where | What |
|---|---|---|
| Input guardrails | `guardrails.pre_check` | refuses prompt injection; redirects legal-advice and other-people's-pay questions |
| Query rewriting | `retrieval.py`, `llm.rewrite` | manual-specific synonyms (`baby`->parental leave, `abroad`/country names->"different state or country", `cover`->reimburse), decomposition of compound questions into sub-queries, optional LLM rewrites |
| Filtering | `retrieval.Filters` | by policy (`doc_ids`) or category, applied before scoring |
| Retrieval | `BM25Index` | BM25 per query variant |
| Fusion + rerank | `Retriever` | reciprocal rank fusion, then blend of fused rank, question coverage, best sub-question coverage, title/section match, phrase match |
| Sub-question quota | `Retriever.retrieve` | the best chunks for *each* clause are reserved, so generic words ("new", "days") cannot crowd out one part of a compound question; k grows with the number of clauses (max 12) |
| Out-of-corpus gate | `guardrails.retrieval_gate` | IDF-weighted share of the question's terms found in the retrieved chunks: < 0.50 refuse and list what the manual covers; < 0.60 or any unseen term -> answer marked partial |
| Prompt | `prompting.py` | `<source chunk_id doc_id title section pages category manual_date>` blocks + retrieval notes (coverage, terms not found) + strict JSON schema |
| Output validation | `guardrails.validate_response` | citation must be a retrieved chunk; quote must be verbatim in it; **every number in a policy fact must be in the quoted text** (words and digits compared: "two" = 2, `$1,000` = 1000); advice may not introduce numbers (except ones the user wrote); failures are dropped and reported as gaps |
| Rendering | `pipeline.render` | separate **What the policies say** (cited, with quotes) / **Recommendations (suggestions, not company policy)** / **Not covered** / **Sources** |

## Questions that need several policies
1. *New remote hire*: health benefits start (HRM-05), PTO in year one (HRM-01), equipment (HRM-08, HRM-07 remote hires),
   working from another state for two weeks (HRM-03: "more than 10 consecutive business days"). Two weeks is exactly
   10 business days, which the reference answer flags as its own *reading*, not policy.
2. *Expecting a baby*: parental leave 12 weeks each (HRM-09), eligibility after 90 days (HRM-09), coverage during leave
   (HRM-09), adding coverage after a qualifying life event within 30 days (HRM-05), FMLA running with PTO (HRM-09).

## Honest limits
- Retrieval is lexical (BM25 + hand-written synonyms). Thresholds and synonyms were tuned on this manual and 16 labelled
  questions in `tests/`; that is a sanity check, not a benchmark. Lexical neighbours sometimes outrank the best chunk
  ("How do I report harassment?" ranks the harassment definition first, the "How to report" chunk fourth) so the whole
  top-k goes to the model. Dense embeddings or a cross-encoder would help: replace `BM25Index.scores` / `Retriever._rerank`.
- Validation proves a quote exists and numbers match; it cannot prove the claim text faithfully paraphrases the quote.
  For high-stakes use add an LLM/NLI faithfulness check.
- `Retriever.weights`, `REFUSE_BELOW`, `PARTIAL_BELOW` are the knobs to re-tune for another document.

## MCP tools and agent (see [docs/MCP.md](docs/MCP.md))
The RAG index and a set of mock HR systems are exposed as **8 MCP tools** (`search_policy_documents`, `get_policy_section`,
`lookup_employee_profile`, `check_pto_balance`, `lookup_benefits_status`, `create_mock_hr_ticket`, `draft_hr_email`,
`check_policy_compliance`) by `policy_rag/mcp_server.py` (stdio by default, Streamable HTTP optional). The agent in
`policy_rag/agent.py` discovers them with `tools/list` and calls them only through `tools/call`.

```
python -m policy_rag.agent --list-tools
python -m policy_rag.agent "Can I work from my parents' house in another state for two weeks?" --employee E1001
python -m policy_rag.mcp_server --transport streamable-http --port 8765     # shared server; agent: --server-url http://127.0.0.1:8765/mcp
```
Without `ANTHROPIC_API_KEY` the agent uses a rule-based planner (still calling every tool through MCP); with a key, Claude
chooses the tools from the discovered schemas. The Claude loop is tested against a stub of the Anthropic client, not the live API.

## Web app (FastAPI): chat UI, `/chat`, `/health`

```bash
python -m policy_rag.web --port 8000        # then open http://127.0.0.1:8000
# or: uvicorn policy_rag.web.app:app --port 8000
```

| Endpoint | Purpose |
|---|---|
| `GET /` | Chat UI (single static page, no external assets). Employee dropdown = demo identity, example-question chips, collapsible **Sources** and **Tool calls via MCP**, live MCP status badge. |
| `POST /chat` | Body `{"message": "...", "employee_id": "E1001"?, "history": [{"role","content"}]?}` → `{answer, status, citations[{chunk_id, cite, snippet, kind}], tool_calls[{step, tool, args, ok, ms, summary}], backend, employee_id, elapsed_ms}`. `status` is `answered`, `refused_out_of_scope`, `refused_privacy` or `incomplete`. Errors: 422 bad input, 503 MCP unreachable, 504 timeout, 502 agent/LLM failure. |
| `GET /health` | `{"status": "ok"\|"degraded", "app": {...}, "mcp": {"connected", "transport", "tools", "server", "version", "latency_ms", "reconnects"}, "agent_backend"}`. The MCP check is a live `tools/list` round trip. HTTP 200 when ok, **503** when MCP is down (the app itself stays up). |
| `GET /employees`, `GET /tools` | Demo identities (mock data); tools discovered over MCP. `GET /docs` is the OpenAPI page. |

How it fits together: the app opens **one** long-lived MCP session at startup (stdio subprocess, or `MCP_SERVER_URL=http://host:port/mcp` for Streamable HTTP). Each `/chat` request gets a scoped view of that session with its own trace, so concurrent requests share the connection but not each other's tool calls. If the session dies, the next request reconnects once and retries (only when no tool call had succeeded, so a ticket can never be created twice).

Citations are built from what the tools actually returned: `quote` = verbatim evidence from compliance/PTO/benefits tools; `excerpt` = the start of a retrieved passage, listed only when the answer names that passage's citation. Backend: `AGENT_BACKEND=auto|offline|claude` (auto uses Claude when `ANTHROPIC_API_KEY` is set, otherwise the offline planner).

Limits: no real authentication (the dropdown just passes an employee ID; the refusal of other employees' IDs is a demonstration check); the Claude backend has not been run against the live API here; conversation `history` is used only by the Claude backend.
