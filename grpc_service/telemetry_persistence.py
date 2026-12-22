import os
from datetime import datetime, timezone


class DuplicateTelemetryPacket(Exception):
    """Raised when a previously ingested signed packet is replayed."""


def persist_verified_telemetry(packet):
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "tunisovereign_project.settings")

    import django
    from django.apps import apps

    if not apps.ready:
        django.setup()

    from django.db import IntegrityError, transaction

    from backend.tunisovereign_core.models import TelemetryIngestRecord

    try:
        with transaction.atomic():
            return TelemetryIngestRecord.objects.create(
                node_code=packet.node_code,
                governorate=packet.governorate,
                metric_type=packet.metric_type,
                product=getattr(packet, "product", "") or "OLIVE_OIL",
                value=packet.value,
                storage_temp_c=packet.storage_temp_c,
                dispatch_rate=packet.dispatch_rate,
                warehouse_weight_kg=getattr(packet, "warehouse_weight_kg", 0.0),
                acidity_pct=getattr(packet, "acidity_pct", 0.0),
                humidity_pct=getattr(packet, "humidity_pct", 0.0),
                wholesale_price_tnd=getattr(packet, "wholesale_price_tnd", 0.0),
                source_timestamp=datetime.fromisoformat(
                    getattr(packet, "observed_at", "") or packet.iso_timestamp
                ).astimezone(timezone.utc),
                signature_hmac=packet.signature_hmac,
            )
    except IntegrityError as exc:
        if TelemetryIngestRecord.objects.filter(
            signature_hmac=packet.signature_hmac
        ).exists():
            raise DuplicateTelemetryPacket(
                "The signed telemetry packet was already ingested."
            ) from exc
        raise
