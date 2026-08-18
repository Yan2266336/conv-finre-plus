from __future__ import annotations

import json
from typing import Any, Dict, List


def render_recent_history(history: List[Dict[str, Any]], recent_window: int = 4) -> str:
    return json.dumps(history[-recent_window:], indent=2, ensure_ascii=False)
