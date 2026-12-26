"""
src/ui/api_client.py
--------------------
Client HTTP et chargeur d'artefacts locaux pour l'interface Streamlit.
"""

import json
import os
import urllib.request
from typing import Any, Dict, Optional

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")


def call_api(method: str, path: str, payload: Optional[dict] = None) -> Dict[str, Any]:
    url = f"{API_URL}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=15) as resp:
        raw = resp.read().decode("utf-8")
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"raw": raw}


def load_json_report(path: str) -> Optional[dict]:
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def load_text_file(path: str) -> Optional[str]:
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return f.read()
