"""
Application runner — start the FastAPI server with uvicorn.

Usage:
    python run.py
    python run.py --host 0.0.0.0 --port 8000 --reload
"""

import argparse
import uvicorn

from app.config import settings


def main():
    parser = argparse.ArgumentParser(description="Invoice Read System")
    parser.add_argument("--host", default=settings.API_HOST, help="Bind host")
    parser.add_argument("--port", type=int, default=settings.API_PORT, help="Bind port")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    parser.add_argument("--workers", type=int, default=1, help="Number of workers")
    args = parser.parse_args()

    print(
        "\n"
        "    +------------------------------------------------------+\n"
        "    |           Invoice Read System v1.0.0                  |\n"
        "    |------------------------------------------------------|\n"
       f"    |  API Docs:  http://{args.host}:{args.port}/docs          |\n"
       f"    |  ReDoc:     http://{args.host}:{args.port}/redoc         |\n"
       f"    |  Health:    http://{args.host}:{args.port}/api/v1/health |\n"
       f"    |  Web UI:    http://{args.host}:{args.port}/              |\n"
        "    +------------------------------------------------------+\n"
    )

    uvicorn.run(
        "app.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        workers=args.workers,
        log_level="info",
    )


if __name__ == "__main__":
    main()

