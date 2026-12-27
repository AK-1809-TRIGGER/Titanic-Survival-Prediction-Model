"""Portable API launcher and dependency-free container health check."""

import argparse
import json
import os
import sys
from urllib.error import URLError
from urllib.request import urlopen


def configured_port():
    """Use the platform's PORT when supplied; validate before starting."""
    port = int(os.environ.get("PORT", "8000"))
    if not 1 <= port <= 65535:
        raise ValueError("PORT must be between 1 and 65535")
    return port


def check_health(port):
    """Confirm the local model-serving API is ready, not merely listening."""
    try:
        with urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as response:
            return response.status == 200 and json.load(response).get("status") == "ok"
    except (OSError, URLError, ValueError, AttributeError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--healthcheck", action="store_true")
    args = parser.parse_args()
    try:
        port = configured_port()
    except ValueError as error:
        print(f"Invalid PORT: {error}", file=sys.stderr)
        return 2
    if args.healthcheck:
        return 0 if check_health(port) else 1

    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
