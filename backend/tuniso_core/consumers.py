"""WebSocket consumer for the live command center (Django Channels, ASGI).

ws://<host>:8002/ws/telemetry/?token=<JWT access token>
Members and regional auditors receive their own governorate; national roles receive all.
"""
from urllib.parse import parse_qs

from channels.db import database_sync_to_async
from channels.generic.websocket import AsyncJsonWebsocketConsumer
from rest_framework_simplejwt.tokens import AccessToken

from .models import StakeholderUser
from .realtime import ALL_GOVERNORATES_GROUP, governorate_group


@database_sync_to_async
def _user_from_token(token: str):
    try:
        validated = AccessToken(token)
        user = StakeholderUser.objects.get(pk=validated["user_id"])
    except Exception:  # noqa: BLE001 - invalid, expired or unknown user
        return None
    return user if user.is_active else None


class TelemetryConsumer(AsyncJsonWebsocketConsumer):
    async def connect(self):
        query = parse_qs(self.scope.get("query_string", b"").decode())
        token = (query.get("token") or [""])[0]
        user = await _user_from_token(token) if token else None
        if user is None:
            await self.close(code=4401)
            return

        if user.role in (
            StakeholderUser.Role.NATIONAL_ADMIN,
            StakeholderUser.Role.AGENT_SERVICE,
        ):
            self.group_name = ALL_GOVERNORATES_GROUP
        else:
            self.group_name = governorate_group(user.governorate)
        await self.channel_layer.group_add(self.group_name, self.channel_name)
        await self.accept()
        await self.send_json({"event": "connected", "group": self.group_name})

    async def disconnect(self, code):
        group_name = getattr(self, "group_name", None)
        if group_name:
            await self.channel_layer.group_discard(group_name, self.channel_name)

    async def tunisovereign_event(self, message):
        await self.send_json(
            {"event": message["event"], "payload": message["payload"]}
        )
