from __future__ import annotations

import json
import re
from typing import Any, Dict


def extract_first_json_object(text: str) -> str:
    text = text.strip()
    if text.startswith("{") and text.endswith("}"):
        return text
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in text: {text[:500]}")
    return match.group(0)


def parse_json_safely(text: str) -> Dict[str, Any]:
    raw = extract_first_json_object(text)
    return json.loads(raw)
