import hashlib
import hmac
import math
import os
from datetime import datetime, timezone


def get_telemetry_hmac_secret() -> str:
    secret = os.getenv("TELEMETRY_HMAC_SECRET", "")
    if len(secret.encode("utf-8")) < 32:
        raise RuntimeError(
            "TELEMETRY_HMAC_SECRET must contain at least 32 characters."
        )
    return secret


def sign_telemetry_payload(
    *,
    node_code: str,
    governorate: str,
    metric_type: str,
    value: float,
    storage_temp_c: float,
    dispatch_rate: float,
    iso_timestamp: str,
    secret_key: str,
    warehouse_weight_kg: float = 0.0,
    acidity_pct: float = 0.0,
    humidity_pct: float = 0.0,
    wholesale_price_tnd: float = 0.0,
    product: str = "OLIVE_OIL",
    observed_at: str = "",
) -> str:
    payload = (
        f"{node_code}|{governorate}|{metric_type}|{product}|{value:.2f}|"
        f"{storage_temp_c:.2f}|{dispatch_rate:.2f}|{warehouse_weight_kg:.2f}|"
        f"{acidity_pct:.2f}|{humidity_pct:.2f}|{wholesale_price_tnd:.2f}|{iso_timestamp}|{observed_at}"
    )
    return hmac.new(
        secret_key.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256
    ).hexdigest()


def verify_telemetry_signature(
    node_code: str,
    governorate: str,
    metric_type: str,
    value: float,
    storage_temp_c: float,
    dispatch_rate: float,
    iso_timestamp: str,
    signature_hmac: str,
    secret_key: str,
    warehouse_weight_kg: float = 0.0,
    acidity_pct: float = 0.0,
    humidity_pct: float = 0.0,
    wholesale_price_tnd: float = 0.0,
    product: str = "OLIVE_OIL",
    observed_at: str = "",
) -> bool:
    measurements = (
        value,
        storage_temp_c,
        dispatch_rate,
        warehouse_weight_kg,
        acidity_pct,
        humidity_pct,
        wholesale_price_tnd,
    )
    if not all(math.isfinite(measurement) for measurement in measurements):
        return False
    if product not in ("OLIVE_OIL", "DATES", "CEREALS"):
        return False
    try:
        signed_at = datetime.fromisoformat(iso_timestamp)
    except ValueError:
        return False
    if signed_at.tzinfo is None:
        return False
    if observed_at:
        try:
            observed = datetime.fromisoformat(observed_at)
        except ValueError:
            return False
        if observed.tzinfo is None or observed > signed_at:
            return False
    if abs((datetime.now(timezone.utc) - signed_at).total_seconds()) > 300:
        return False
    expected = sign_telemetry_payload(
        node_code=node_code,
        governorate=governorate,
        metric_type=metric_type,
        value=value,
        storage_temp_c=storage_temp_c,
        dispatch_rate=dispatch_rate,
        iso_timestamp=iso_timestamp,
        secret_key=secret_key,
        warehouse_weight_kg=warehouse_weight_kg,
        acidity_pct=acidity_pct,
        humidity_pct=humidity_pct,
        wholesale_price_tnd=wholesale_price_tnd,
        product=product,
        observed_at=observed_at,
    )
    return hmac.compare_digest(expected, signature_hmac)
