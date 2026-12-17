# Deployment

**Live app:** [HR Policy Assistant](https://hragent-3.onrender.com/) — https://hragent-3.onrender.com/

| Path | What it is |
|---|---|
| `/` | Chat UI |
| `/health` | JSON status: app status plus a live MCP round trip (HTTP 200 = ok, 503 = MCP down) |
| `/chat` | `POST {"message": "...", "employee_id": "E1001"}` returns answer, citations with snippets, tool-call trace |
| `/docs` | Interactive API docs (FastAPI / OpenAPI) |

Hosted on [Render](https://render.com) as one web service: uvicorn runs the FastAPI app, which starts the MCP server as a child process over stdio
(see [design.md](design.md) section 8 and [render.yaml](render.yaml)). Without an `ANTHROPIC_API_KEY` in the service's environment it runs the offline rule-based agent,
not Claude. Employee data is fictional demo data.

## Free-tier cold starts

Render's free web services **spin down after 15 minutes without inbound traffic**, and the next request makes them **start up again, which Render says takes about one minute**
(browsers see Render's loading page meanwhile). Render also gives each workspace **750 free instance hours per month**; a service that uses them all is suspended until the next month.
([Render: do apps sleep or have cold starts?](https://render.com/articles/do-render-apps-sleep-or-have-cold-starts))

What that means for this app:

- **First visit after idle: expect to wait up to about a minute** before the chat page appears. That is the platform waking the instance; reload if the page looks stuck.
- **After the page loads, give the first question a few seconds.** Our own part of the start-up (PDF parse, index build, starting the MCP server, discovering the 8 tools) took about 3.6 s in local tests; on a small free instance it may be slower. If the "MCP connected" badge in the header is red right after a wake-up, wait a few seconds and it refreshes (it polls `/health` every 30 s).
- **Once warm, responses are fast:** locally, p50 8 ms and p95 16 ms per `/chat` for the offline agent ([evaluation](docs/EVALUATION.md) section 6). Those figures exclude network time to Render and exclude any LLM call, so treat them as a floor, not a measurement of the hosted app.
- **State does not survive a spin-down.** Mock tickets are written to a file in the container's local storage, which is not persistent on Render's free tier; a restart or redeploy starts clean. That is fine for a demo: tickets are mock.
- **Keeping it awake has a cost.** Pinging `/health` every few minutes avoids the sleep, but a service running around the clock uses about 720 of the 750 monthly hours (per Render), leaving almost nothing for other free services in the workspace. For a demo, warming the app yourself a minute before showing it is usually better.

## Checking that it is up

1. Open `/health`. Expected shape: `{"status": "ok", "app": {...}, "mcp": {"connected": true, "tools": 8, ...}, "agent_backend": "offline"}`. `"status": "degraded"` with HTTP 503 means the web app is running but the MCP server is not.
2. Open `/` and click an example question; the answer should show **Sources** and **Tool calls via MCP**.
3. If the log says "No open ports detected", the start command must bind `0.0.0.0:$PORT`: use `python -m policy_rag.web` (it does this when `PORT` is set), or `uvicorn policy_rag.web.app:app --host 0.0.0.0 --port $PORT`.

## Not verified

The authoring environment could not reach the hosted URL, so this file records the deployment as given to me and Render's documented behaviour; **I have not tested the live instance or measured its cold-start time**.
Please check `/health` and the UI once yourself and note the real wake-up time here if you want it recorded.
