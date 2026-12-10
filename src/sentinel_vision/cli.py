"""CLI entrypoint for launching SentinelVision."""

from __future__ import annotations

import argparse

import uvicorn

from sentinel_vision.config import Settings


def main() -> None:
    settings = Settings()
    parser = argparse.ArgumentParser(description="Start SentinelVision server.")
    parser.add_argument("--host", default=settings.host, help=f"Bind host (default: {settings.host})")
    parser.add_argument("--port", type=int, default=settings.port, help=f"Bind port (default: {settings.port})")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    args = parser.parse_args()

    uvicorn.run(
        "sentinel_vision.api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
