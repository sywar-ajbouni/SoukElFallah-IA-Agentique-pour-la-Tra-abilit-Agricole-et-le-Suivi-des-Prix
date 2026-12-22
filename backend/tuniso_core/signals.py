from django.db.models.signals import post_save
from django.dispatch import receiver

from .ml_anomaly import score_telemetry_sample
from .models import (
    AnomalyAndForecastEvent,
    CooperativeUnit,
    OnChainZKReceipt,
    ResourceNodePlot,
    StakeholderUser,
    TelemetryIngestRecord,
)
from .n8n_outbound import notify_n8n
from .realtime import broadcast_event


@receiver(post_save, sender=TelemetryIngestRecord)
def score_ingested_telemetry(sender, instance, created, **kwargs):
    if not created:
        return

    history = list(
        TelemetryIngestRecord.objects.filter(node_code=instance.node_code)
        .order_by("-source_timestamp", "-id")
        .values("value", "storage_temp_c", "dispatch_rate", "source_timestamp")[:24]
    )
    history.reverse()
    scored = score_telemetry_sample(
        stock_level_pct=instance.value,
        storage_temp_c=instance.storage_temp_c,
        dispatch_rate=instance.dispatch_rate,
        prior_stock_values=[row["value"] for row in history[:-1]],
    )
    forecast = forecast_stock_deficit_24h(history)

    TelemetryIngestRecord.objects.filter(pk=instance.pk).update(
        isolation_forest_score=scored["isolation_forest_score"],
        rolling_zscore=scored["rolling_zscore"],
        is_anomaly=scored["is_anomaly"],
        forecasted_stock_24h=forecast["forecasted_stock_24h"],
        forecasted_deficit_24h=forecast["forecasted_deficit_24h"],
        forecast_method=forecast["method"],
    )
    for field, value in {
        **scored,
        **forecast,
    }.items():
        if field in {
            "isolation_forest_score",
            "rolling_zscore",
            "is_anomaly",
            "forecasted_stock_24h",
            "forecasted_deficit_24h",
            "forecast_method",
        }:
            setattr(instance, field, value)

    event = record_anomaly_event(instance, scored, forecast)
    broadcast_event(
        instance.governorate,
        "telemetry",
        {
            "node_code": instance.node_code,
            "governorate": instance.governorate,
            "product": instance.product,
            "value": instance.value,
            "is_anomaly": scored["is_anomaly"],
            "source_timestamp": _iso(instance.source_timestamp),
        },
    )
    if event is not None:
        alert = {
            "node_code": instance.node_code,
            "governorate": instance.governorate,
            "product": instance.product,
            "anomaly_type": event.anomaly_type,
            "severity": event.severity,
            "isolation_forest_score": event.isolation_forest_score,
            "forecasted_deficit_24h": event.forecasted_deficit_24h,
            "detected_at": event.detected_at.isoformat(),
        }
        broadcast_event(instance.governorate, "anomaly", alert)
        if event.severity == AnomalyAndForecastEvent.Severity.CRITICAL:
            notify_n8n("critical_anomaly", alert)


def _iso(value) -> str:
    """ISO string for a datetime, or the raw value when a caller stored a string."""
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def _ensure_node(record: TelemetryIngestRecord) -> ResourceNodePlot:
    """Return the ResourceNodePlot of a telemetry node, provisioning it on first sight."""
    node = ResourceNodePlot.objects.filter(node_code=record.node_code).first()
    if node is not None:
        return node
    owner, created = StakeholderUser.objects.get_or_create(
        username="agent-service",
        defaults={
            "role": StakeholderUser.Role.AGENT_SERVICE,
            "governorate": record.governorate,
        },
    )
    if created:
        owner.set_unusable_password()
        owner.save(update_fields=["password"])
    coop = CooperativeUnit.objects.filter(
        governorate=record.governorate, name=f"{record.governorate} Cooperative"
    ).first() or CooperativeUnit.objects.create(
        name=f"{record.governorate} Cooperative",
        governorate=record.governorate,
        daily_quota_limit=5000.0,
    )
    return ResourceNodePlot.objects.create(
        coop=coop,
        owner=owner,
        node_code=record.node_code,
        crop_or_sector_type=record.product,
    )


def record_anomaly_event(record, scored, forecast):
    """Persist an AnomalyAndForecastEvent (UML entity) for every flagged reading."""
    if not scored["is_anomaly"]:
        return None
    if record.value < 35.0:
        anomaly_type = "HOARDING_STOCK_DROP"
    elif record.storage_temp_c > 35.0:
        anomaly_type = "COLD_STORAGE_HEAT"
    elif record.dispatch_rate > 175.0:
        anomaly_type = "DISPATCH_SURGE"
    else:
        anomaly_type = "STATISTICAL_OUTLIER"
    critical = (
        record.value < 30.0
        or record.dispatch_rate > 190.0
        or scored["rolling_zscore"] > 4.0
    )
    return AnomalyAndForecastEvent.objects.create(
        node=_ensure_node(record),
        anomaly_type=anomaly_type,
        severity=(
            AnomalyAndForecastEvent.Severity.CRITICAL
            if critical
            else AnomalyAndForecastEvent.Severity.MEDIUM
        ),
        isolation_forest_score=scored["isolation_forest_score"],
        forecasted_deficit_24h=forecast["forecasted_deficit_24h"],
    )


@receiver(post_save, sender=OnChainZKReceipt)
def announce_anchored_receipt(sender, instance, **kwargs):
    """Escalate every on-chain anchored receipt to n8n (audit dispatch) and the dashboard."""
    if not instance.tx_hash:
        return
    execution = instance.agent_execution
    governorate = getattr(execution.triggered_by, "governorate", "") or ""
    payload = {
        "thread_id": execution.thread_id,
        "governorate": governorate,
        "zk_commitment_hash": instance.zk_commitment_hash,
        "tx_hash": instance.tx_hash,
        "block_number": instance.block_number,
        "network_name": instance.network_name,
        "is_verified_on_chain": instance.is_verified_on_chain,
    }
    broadcast_event(governorate, "zk_receipt", payload)
    notify_n8n("zk_receipt_anchored", payload)


def forecast_stock_deficit_24h(history, threshold_pct=35.0):
    import math

    import numpy as np

    samples = [
        row
        for row in history
        if math.isfinite(row["value"])
        and 0.0 <= row["value"] <= 100.0
    ]
    latest = float(samples[-1]["value"]) if samples else 0.0
    timestamps = [row["source_timestamp"].timestamp() for row in samples]

    if len(samples) < 4 or max(timestamps, default=0) - min(timestamps, default=0) < 3 * 3600:
        predicted = latest
        method = "insufficient_history_baseline"
    else:
        hours_from_latest = np.array(
            [(timestamp - timestamps[-1]) / 3600.0 for timestamp in timestamps],
            dtype=float,
        )
        values = np.array([row["value"] for row in samples], dtype=float)
        slope = float(np.polyfit(hours_from_latest, values, 1)[0])
        predicted = max(0.0, min(100.0, latest + slope * 24.0))
        method = "24h_linear_trend"

    return {
        "forecasted_stock_24h": round(predicted, 3),
        "forecasted_deficit_24h": round(max(0.0, threshold_pct - predicted), 3),
        "forecast_method": method,
        "method": method,
    }
