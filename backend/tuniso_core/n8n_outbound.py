"""Outbound boundary events: Django -> n8n (Django Webhook -> n8n escalation).

Fire-and-forget: a slow or unavailable n8n must never block telemetry ingestion
or the agent loop. Disabled when N8N_ALERT_WEBHOOK_URL is empty.
"""
import hashlib
import hmac
import json
import logging
import os
import threading
import urllib.request

logger = logging.getLogger(__name__)


def _post(url: str, body: bytes, secret: str) -> None:
    headers = {"Content-Type": "application/json"}
    if secret:
        headers["X-Tunisovereign-Signature"] = hmac.new(
            secret.encode(), body, hashlib.sha256
        ).hexdigest()
    try:
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(request, timeout=5) as response:
            response.read()
    except Exception as exc:  # noqa: BLE001 - alert delivery is best effort
        logger.warning("n8n outbound webhook failed: %s", exc)


def notify_n8n(event_type: str, payload: dict) -> bool:
    """Send one event to the n8n alert webhook. Returns True when dispatched."""
    url = os.getenv("N8N_ALERT_WEBHOOK_URL", "").strip()
    if not url:
        return False
    body = json.dumps({"event": event_type, **payload}, default=str).encode()
    threading.Thread(
        target=_post,
        args=(url, body, os.getenv("N8N_SHARED_SECRET", "")),
        daemon=True,
    ).start()
    return True
