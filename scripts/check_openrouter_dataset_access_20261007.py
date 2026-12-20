"""Read-only credential/catalog preflight; never prints tokens or raw account data."""

from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError

from openrouter_common import http_json, load_dotenv

ROOT = Path(__file__).resolve().parents[1]
MODEL = "anthropic/claude-opus-5.5"


def main():
    load_dotenv(ROOT / ".env")
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    result = {"model": MODEL, "key_configured": bool(key), "mutations": 0}
    if key:
        try:
            auth = http_json(
                "https://openrouter.ai/api/v1/key",
                headers={"Authorization": "Bearer " + key},
                timeout=30,
            )
            result["key_authenticated"] = isinstance(auth.get("data"), dict)
        except HTTPError as error:
            result["key_authenticated"] = False
            result["auth_http_status"] = error.code
        except (URLError, TimeoutError):
            result["key_authenticated"] = "connection_unavailable"
    catalog = http_json("https://openrouter.ai/api/v1/models", timeout=30)
    matches = [row for row in catalog.get("data", []) if row.get("id") == MODEL]
    result["model_available"] = len(matches) == 1
    if matches:
        row = matches[0]
        result["pricing"] = row.get("pricing", {})
        result["supported_parameters"] = row.get("supported_parameters", [])
        result["context_length"] = row.get("context_length")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
