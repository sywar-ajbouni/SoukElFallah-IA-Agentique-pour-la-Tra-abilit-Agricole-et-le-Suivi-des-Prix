"""Django Channels helpers: push live events to WebSocket dashboards."""
import logging

from asgiref.sync import async_to_sync
from channels.layers import get_channel_layer
from django.utils.text import slugify

logger = logging.getLogger(__name__)
ALL_GOVERNORATES_GROUP = "gov_all"


def governorate_group(governorate: str) -> str:
    return f"gov_{slugify(governorate or 'all').replace('-', '_') or 'all'}"


def broadcast_event(governorate: str, event_type: str, payload: dict) -> bool:
    """Publish an event to the governorate group and to the national group."""
    try:
        layer = get_channel_layer()
        if layer is None:
            return False
        message = {
            "type": "tunisovereign.event",
            "event": event_type,
            "payload": payload,
        }
        send = async_to_sync(layer.group_send)
        send(governorate_group(governorate), message)
        send(ALL_GOVERNORATES_GROUP, message)
        return True
    except Exception as exc:  # noqa: BLE001 - realtime is best effort
        logger.warning("Channels broadcast failed: %s", exc)
        return False
