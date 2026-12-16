"""python -m policy_rag.web [--host HOST] [--port PORT]

Hosting platforms (Render, Railway, Heroku, Cloud Run...) set $PORT and need the app on 0.0.0.0, so when PORT is set the
defaults become host 0.0.0.0 and that port. Locally the defaults stay 127.0.0.1:8000.
"""
import argparse
import os

import uvicorn


def main() -> None:
    hosted = "PORT" in os.environ
    ap = argparse.ArgumentParser(description="Run the HR policy assistant web app")
    ap.add_argument("--host", default="0.0.0.0" if hosted else "127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    a = ap.parse_args()
    uvicorn.run("policy_rag.web.app:app", host=a.host, port=a.port)


if __name__ == "__main__":
    main()
