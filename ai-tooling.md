# AI tooling: how Claude was used, and how well it worked

The whole project was built in one long agentic session with Claude (Claude Sonnet 5.5) working in a Claude Code-style workspace: a private Linux sandbox with a shell, file read/write/edit tools,
a task list, web search/fetch, and a way to send files back. I (the human) gave the requirements one stage at a time; Claude wrote the code, tests, docs and diagrams, ran them, and reported back.
No other AI tool appears in the session, and none of the code was pasted in from outside it.

## What Claude did, by stage

| Stage | Request | What Claude produced |
|---|---|---|
| 1 | RAG with retrieval, prompting, citations, guardrails | PDF ingestion (pdfplumber), BM25 + synonyms + reranking retriever, prompt builder, guardrails and answer validator, CLI demo |
| 2 | MCP tools the agent must call | MCP server with 8 tools, MCP client, two agents (Claude tool-use loop and an offline planner), mock HR data, docs |
| 3 | Web app, `/chat`, `/health` | FastAPI app, chat UI, long-lived MCP session with reconnect, citations/trace builder |
| 4 | CI/CD | GitHub Actions workflow, smoke test, Dockerfile, Render config |
| 5 | Evaluation | 25-item eval set with gold answers, metric code, ablations, latency runs, held-out set |
| 6 | Docs | Architecture diagrams, `design.md`, `deployed.md`, this file |

Claude's habits that mattered: it made a task list per stage, ran the code instead of only writing it, and used `pytest`, `curl`, real server processes, headless Chromium screenshots and the Mermaid CLI to check its own output.
The test suite grew from 46 to 91 tests over the session.

## What worked well

- **Verification by running.** Most defects were found by Claude's own runs, not by review. Examples: a non-existent `mcp.server.fastmcp` import (the installed SDK is 2.x with a different API); a validator that accepted numbers
  from the wrong table row; a reconnect that returned before the new session was ready (found by killing the MCP subprocess mid-run); a latency script whose loop variable was overwritten and terminated its own server; PDF parsing bugs
  (policy 10 swallowed by a one-column "table", labels truncated at the first space).
- **Honest evaluation.** The evaluation was reported as baseline, after fixes, and a separate held-out set written after the fixes. The held-out run was worse (7/10 behaviour accuracy vs 100% after fixes),
  and that was reported rather than tuned away. Tests also check that the metrics can fail (invented numbers, invented citations, unsafe actions).
- **Docs kept in step with code.** A test fails if the documented tool list differs from the live server, and gold answers are tested against the manual's text. Diagrams were rendered and looked at; one sequence diagram had the LLM call in the wrong order and was fixed.
- **Speed on routine work.** Boilerplate, schemas, test scaffolding, the chat UI, CI YAML and Dockerfile came out in one pass each and mostly worked first time.

## What did not work, or needed correction

- **The Render deployment failed on the first try, and I found it, not Claude.** Claude tested locally and bound to `127.0.0.1:8000`; Render needs `0.0.0.0:$PORT` and also sends `HEAD /`, which returned 405. Both were fixed only after I pasted the Render log.
  Claude had not thought to test the "host-like" case (bind address, `PORT`, health-check method).
- **Never run live:** the Claude (LLM) backend, the GitHub Actions workflow, the Docker image build, and the hosted URL. There was no API key or Docker daemon in the sandbox and the sandbox could not reach the deployed site. These are tested only
  against stubs or structurally, and the docs say so. This is the biggest gap: the default hosted agent is the offline rule-based planner, not Claude.
- **Confident statements that were wrong, later corrected:** the minimum Python version was stated as 3.9, then 3.10, then fixed to 3.11 (FastAPI needs it); `agent.py` was described as about 300 lines when it is 491; early SDK usage came from
  training-data memory and failed at import. The pattern: facts about tooling and versions were stated from memory until a check contradicted them.
- **Fixes after seeing the test set.** The evaluation exposed four defects (a false refusal, truncated answers, no clarification, no escalation) that Claude then fixed. The post-fix scores are therefore partly tuned, which is why the held-out set exists.
  Retrieval is still lexical: a tuning grid could not fix two near-miss cases, which were documented as limits instead.
- **Work stopped before finishing several times.** I had to send "please finish the project above", "finish the architecture diagram above" and "finish the design explanation above". The session also ran out of context once and continued from a summary,
  after which Claude re-read files to recover details.
- **Duplicated numbers.** Evaluation figures in `docs/EVALUATION.md` and `design.md` were copied by hand from generated results; they were checked, but nothing enforces they stay in sync if the evaluation is re-run.

## How much to trust the output

| Area | Confidence | Why |
|---|---|---|
| Policy retrieval and answers on this manual | Medium-high | Gold facts checked against the manual; held-out policy and tool questions passed; but small sets and lexical retrieval |
| MCP tools, schemas, discovery, tool calls | High | Exercised over real stdio and HTTP transports; schema-docs test |
| Web app locally | High | Real server, curl, browser screenshots, reconnect test |
| Hosted deployment | Low until checked | First attempt failed; fixes not seen working from the session |
| CI/CD workflow | Medium-low | Commands run locally; workflow itself never executed on GitHub |
| Claude backend | Low | Never run against the live API |
| Ambiguity and escalation handling | Low-medium | Rule patterns; held-out misses on unfamiliar wording |

## What I would change next time

Give the session an API key so the Claude backend is run and evaluated, run the Docker image and a host-style start (`PORT`, `0.0.0.0`, HEAD health checks) before calling anything deployed, ask for a held-out set from the start,
and have the model state which facts came from memory versus a command it ran.
