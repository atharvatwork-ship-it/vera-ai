"""
Vera AI — Official Submission Entrypoint (`bot.py`).

Exposes:
1. `compose(category, merchant, trigger, customer=None) -> dict`
   (as required by `challenge-brief.md` §7.1)
2. `app` — FastAPI ASGI application exposing `/v1/healthz`, `/v1/metadata`,
   `/v1/context`, `/v1/tick`, `/v1/reply`, and `/v1/teardown`
   (run with `uvicorn bot:app --host 0.0.0.0 --port 8080`).
"""

from __future__ import annotations

import os
from typing import Any, Optional

import uvicorn

from vera.api import app
from vera.composer import compose as _compose_internal


def compose(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Deterministic 4-context composition contract (`challenge-brief.md` §7.1).

    Returns a dictionary containing:
        body, cta, send_as, suppression_key, rationale
    """
    res = _compose_internal(
        category=category,
        merchant=merchant,
        trigger=trigger,
        customer=customer,
    )
    return {
        "body": res["body"],
        "cta": res["cta"],
        "send_as": res["send_as"],
        "suppression_key": res["suppression_key"],
        "rationale": res["rationale"],
    }


__all__ = ["app", "compose"]


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8080"))
    uvicorn.run("bot:app", host="0.0.0.0", port=port, reload=False)
