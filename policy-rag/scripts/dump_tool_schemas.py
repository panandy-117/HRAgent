"""Write docs/tool_schemas.json from a live tools/list call, so the documented schemas are never hand-edited."""
import asyncio, json, sys
from pathlib import Path
from mcp import Client, StdioServerParameters

ROOT = Path(__file__).resolve().parent.parent

async def main() -> None:
    params = StdioServerParameters(command=sys.executable, args=["-m", "policy_rag.mcp_server"], cwd=str(ROOT), env={"PYTHONPATH": str(ROOT)})
    async with Client(params) as c:
        tools = (await c.list_tools()).tools
    out = [{"name": t.name, "description": t.description, "inputSchema": t.input_schema,
            "annotations": t.annotations.model_dump(exclude_none=True) if t.annotations else None} for t in tools]
    (ROOT / "docs" / "tool_schemas.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote docs/tool_schemas.json ({len(out)} tools)")

asyncio.run(main())
