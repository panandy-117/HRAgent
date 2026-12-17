# Design decisions

Why the HR policy assistant is built the way it is. Each choice names the reason, what was given up, and where the evidence is.
Companion documents: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (diagrams), [docs/MCP.md](docs/MCP.md), [docs/EVALUATION.md](docs/EVALUATION.md), [docs/CI_CD.md](docs/CI_CD.md).

| Area | Choice |
|---|---|
| Orchestration | Manual tool-use loop (no agent framework); a rule-based planner as the default offline backend |
| MCP server | One server, 8 tools, typed schemas, read-only vs write annotations, tools do the deterministic work |
| Transport | stdio subprocess by default; Streamable HTTP supported |
| Embedding model | **None.** Lexical retrieval (BM25) |
| Vector store | **None.** In-memory inverted index built at start-up |
| Chunking | One chunk per manual section / table (60 chunks) |
| Retrieval k | Agent asks for 6; adaptive up to 12 for compound questions |
| Deployment | One container: FastAPI web process that spawns the MCP server as a child |
| Safety | Layered: input redirects, out-of-corpus gate, scoped identity, request-only side effects, verbatim evidence, no real sends |

## 1. Orchestration: a manual loop, not a framework

The agent is one 490-line module, `agent.py` (client, both agents, intent rules): discover tools over MCP, then either (a) hand the discovered schemas to Claude and run
`tool_use` rounds until it answers (`ClaudeAgent`, capped at 10 steps), or (b) run a rule-based planner (`OfflineAgent`) that picks the same tools from the question.

- **Why not LangChain / LlamaIndex / an agent SDK:** the task is a short, bounded loop over a fixed tool set. A framework would add dependencies and abstraction
  without removing any code I would otherwise write, and would make the MCP boundary and the per-request trace (needed for the UI) harder to see and test.
- **Why keep an offline planner:** it makes the whole system runnable, testable, evaluable and deployable without an API key or network, and it is deterministic, which is what made the 91-test
  suite and the evaluation possible. It is also the weaker agent: it handles the intents I wrote rules for (the held-out run showed it misses unfamiliar ambiguity and escalation wording; see EVALUATION.md section 4).
- **Cost:** two agent implementations to keep consistent. The Claude backend is tested only against a stub and has **not** been run against the live API.

## 2. MCP server design

One server (`hr-policy-assistant`) with eight tools in three groups: **RAG** (`search_policy_documents`, `get_policy_section`), **mock structured data**
(`lookup_employee_profile`, `check_pto_balance`, `lookup_benefits_status`) and **mock actions / combined** (`create_mock_hr_ticket`, `draft_hr_email`, `check_policy_compliance`).

- **One server, not several:** all tools share the loaded index and mock data, there is one process to run and monitor, and a split would only add connections. The grouping can be separated later, since the
  agent only sees `tools/list`.
- **Logic lives in tools, not in the model:** `check_policy_compliance` and `check_pto_balance` read thresholds out of the manual text at call time and return a verdict plus **verbatim quotes**
  (an assertion fails if a quote is not in the manual). Arithmetic and rule-checking are deterministic and testable; the LLM only chooses tools and phrases the result.
- **Tools return structured JSON**, never prose-only, so the web app can build citations and a trace from real results and the evaluation can check outputs mechanically.
- **Official SDK:** built on the MCP Python SDK 2.x (`MCPServer`), pinned `mcp>=2,<3` because the API differs from 1.x. The server never writes to stdout (it carries the protocol).

## 3. Transport: stdio by default, Streamable HTTP available

stdio fits a single-container deployment: the web process spawns the server as a child, there is no extra port, no network exposure and no auth surface for the tools, and the child dies with its parent. Streamable HTTP is the
option for running the server as its own service (`MCP_SERVER_URL=http://host:port/mcp`); both are covered by tests. I did not use SSE (superseded) or a plain REST wrapper (it would not be MCP).
Trade-off: with stdio the web app and tools scale together and share a failure domain, so the app reconnects (one retry) if the child dies.

## 4. Tool schemas

Each tool has a JSON Schema generated from typed Python signatures (`Annotated[..., Field(description, ge/le, pattern)]`), so validation is enforced by the server, not by prompting:
employee IDs match `^[Ee]\d{4}$`, `top_k` is 1-10, `check_policy_compliance.request_type` is an enum of five request types. Annotations separate read-only tools (`readOnlyHint`) from the two that write
(`create_mock_hr_ticket` writes a ticket; `draft_hr_email` produces a draft marked `sent: false`). Descriptions say when to use the tool, because the model picks tools by them. The live schemas are dumped to `docs/tool_schemas.json`
and a test checks the docs match the server. Bad arguments come back as tool errors the agent can read, not crashes.

## 5. Embedding model and vector store: deliberately none

The corpus is one 10-page manual, about 60 short chunks (median 196 characters). BM25 with a small hand-written synonym map, query decomposition, rank fusion and a lightweight rerank finds the right section for
all 15 gold-section evaluation questions at k=5 (hit rate 100%, chunk recall 94%; 98% at k=8). Reasons for not using embeddings:

- exact terms matter in policy text (numbers, "FMLA", "PTO"), where lexical match is strong;
- no model download, API call or index service: start-up is about 3.6 s and the whole index is a few thousand tokens in memory;
- results are explainable (which terms matched) and tests are deterministic.

**What it costs:** it is lexical, so paraphrases outside my synonym list can miss (removing synonyms drops chunk recall 94% to 91%, and the out-of-corpus gate once refused a valid password question because "minimum
requirements" did not match "at least 14 characters"). The coverage thresholds (0.50 refuse, 0.60 partial) were tuned on this manual and about 16 labelled questions and will not transfer to another corpus untouched.
**What I would do at scale:** keep BM25 and add a dense embedding model plus a vector store (pgvector, Qdrant or similar) as a second retriever fused with the existing rank fusion; that is a contained change inside `retrieval.py`.

## 6. Chunking strategy

Chunks follow the manual's own structure: font-based detection of headings and bold lead-ins ("Accrual cap.", "Approval limits."), each lead-in section becoming one chunk, and each table rendered as `Header: value | Header: value` rows (merged across page breaks).
Every chunk carries `doc_id` (HRM-01..10), title, section, page range and category, which gives cheap citations (`[HRM-04 > Approval limits, p.5]`) and metadata filtering.
Why not fixed-size windows: they cut tables and rules mid-sentence and lose the section label citations depend on. Measured at k=5 (15 items): whole-policy chunks give 100% fact recall but 3.3x the context (5.6k vs 1.7k characters);
2-sentence windows give 98% chunk recall with 35% less context but lose section context and slice table rows; section-level (chosen) gives 97% fact recall at 1.7k characters. With 15 items a 3-4 point gap is one item, so the evidence says "section-level is sound", not "best".
Caveat: chunk IDs, `HRM-xx` numbering and categories are my own constructs, not in the PDF.

## 7. Retrieval k

The agent requests 6 and shows up to 5; the retriever raises k to cover compound questions (`k = max(k, 2 x sub-questions)`, capped at 12) and reserves a slot per sub-question, with at most 3 chunks per policy to prevent one document crowding out the others.
The k sweep (EVALUATION.md 5a): k=1 and 3 return 3-4 chunks (the floor above) at 83% fact recall; **k=5: 97% fact recall, 94% chunk recall; k=8: 100% / 98% for about 23% more context.**
Five to six balances recall against prompt size and answer length; k=8 is the better setting if recall matters more than a longer answer. Reranking (not decomposition) is what improved ordering: MRR 0.87 without, 0.95 with.

## 8. Deployment architecture

A single container (`Dockerfile`, or `render.yaml` for Render without Docker): uvicorn runs the FastAPI app, which spawns the MCP server over stdio. No database; mock ticket state is a JSON file in `HR_MOCK_STATE_DIR`.
It binds `0.0.0.0:$PORT`, exposes `/health` (app status plus a live MCP round trip, 503 when MCP is down) for platform health checks, and runs as a non-root user. CI (GitHub Actions) installs, import-checks, runs the tests and a smoke test that starts the app and calls MCP tools, builds
the image, and deploys (publish to GHCR, optional deploy hook) only on a push to `main` when every earlier job passed.
Why this shape: cheap and simple for a demo, no cross-service networking, and the same artifact runs locally and in CI. Limits: free-tier hosts add wake-up time on top of the 3.6 s boot; state in a JSON file is lost when the container is replaced; one instance, no horizontal scaling story.
The workflow and Docker image have not been run on GitHub / a real host from here.

## 9. Safety guardrails

Layered, so no single check carries the whole load:

1. **Input redirects** (inside the search tool): prompt-injection phrasing, legal advice and requests for other people's personal data are redirected before retrieval.
2. **Out-of-corpus gate:** if the question's key terms are mostly absent from the manual the tool returns `in_scope=false` and the agent stops after one call instead of improvising. Eval: 3/3 out-of-scope refused; 0 false refusals on the 25-item set after one gate fix (the held-out set had two further misses, see EVALUATION.md).
3. **Scoped identity:** the signed-in employee ID is the only one tools may use; the offline planner refuses other IDs. There is **no real authentication**, the dropdown just passes an ID; for the Claude backend the rule is in the system prompt and is not independently enforced at the MCP layer, which a production system must add.
4. **Side effects only on request, and mock only:** ticket and email tools run only when the user asks; they are annotated non-read-only; drafts are never sent (`sent: false`) and tickets go to a local file. Action-safety pass rate in the evaluation: 100% (25/25 and 10/10).
5. **Evidence over assertion:** compliance and balance tools return verbatim quotes; citations shown in the UI are built only from passages tools actually returned, and the evaluation's groundedness check flags invented numbers and quotes.
6. **Policy facts vs recommendations:** answers keep manual-sourced statements separate from a labelled "Recommendations (suggestions, not company policy)" section; legal and medical questions are redirected.
7. **Request limits:** message 1-2000 characters, employee-ID pattern, 60 s timeout, validated schemas (422 / 502 / 503 / 504 with JSON bodies).

Not covered: the original stand-alone pipeline has a post-generation validator (verbatim-quote and number checks); the agent path does not run it on Claude's final text. There is no rate limiting, no real identity, and no protection beyond pattern matching against a determined prompt-injection attempt (only a few probes were tested).
