"""python -m policy_rag.web [--host 127.0.0.1] [--port 8000]"""
import argparse

import uvicorn


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the HR policy assistant web app")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    uvicorn.run("policy_rag.web.app:app", host=a.host, port=a.port)


if __name__ == "__main__":
    main()
