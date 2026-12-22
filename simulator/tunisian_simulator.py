"""
Track 08 telemetry simulator (SYNTHETIC data).
Generates reproducible diurnal / seasonal warehouse telemetry for olive-oil, dates and cereal
lots (Sfax, Gafsa, Kairouan, Beja, Tozeur) with HMAC-signed packets. Each packet carries the
simulated measurement time (observed_at) and the real signing time (iso_timestamp), so the
history spans `hours` hours and the 24h forecast has real time-series to work on.
"""
import math
import random
import argparse
import os
import sys
from datetime import datetime, timedelta, timezone

from dotenv import load_dotenv
from grpc_service.telemetry_security import (
    get_telemetry_hmac_secret,
    sign_telemetry_payload,
)

load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

GOVERNORATE_NODES = [
    {
        "node_code": "SFAX-OLIVE-LOT-04",
        "governorate": "Sfax",
        "product": "OLIVE_OIL",
        "base_stock": 54.0,
        "base_temp": 27.0,
        "base_weight_kg": 2800.0,
        "base_acidity_pct": 0.65,
        "base_wholesale_price_tnd": 18.0,
    },
    {
        "node_code": "GAF-DATE-LOT-02",
        "governorate": "Gafsa",
        "product": "DATES",
        "base_stock": 52.0,
        "base_temp": 28.5,
        "base_weight_kg": 1900.0,
        "base_acidity_pct": 0.0,
        "base_wholesale_price_tnd": 8.5,
    },
    {
        "node_code": "KAI-CEREAL-LOT-01",
        "governorate": "Kairouan",
        "product": "CEREALS",
        "base_stock": 49.0,
        "base_temp": 30.0,
        "base_weight_kg": 4200.0,
        "base_acidity_pct": 0.0,
        "base_wholesale_price_tnd": 1.45,
    },
    {
        "node_code": "BEJA-CEREAL-LOT-07",
        "governorate": "Beja",
        "product": "CEREALS",
        "base_stock": 55.0,
        "base_temp": 27.5,
        "base_weight_kg": 3900.0,
        "base_acidity_pct": 0.0,
        "base_wholesale_price_tnd": 1.4,
    },
    {
        "node_code": "TOZ-DATE-LOT-03",
        "governorate": "Tozeur",
        "product": "DATES",
        "base_stock": 48.0,
        "base_temp": 32.0,
        "base_weight_kg": 1600.0,
        "base_acidity_pct": 0.0,
        "base_wholesale_price_tnd": 9.0,
    },
]


# (base %, diurnal amplitude, noise) of the product moisture per product.
PRODUCT_HUMIDITY = {
    "OLIVE_OIL": (54.0, 5.0, 2.0),
    "DATES": (18.0, 2.0, 1.0),
    "CEREALS": (10.5, 1.5, 1.0),
}


def generate_telemetry_batch(
    hours: int = 24,
    inject_anomaly_at_hour: int = 14,
    secret_key: str = "tunisovereign-hmac",
    day_of_year: int | None = None,
    seed: int = 42,
) -> list:
    rng = random.Random(seed)
    packets = []
    signed_at = datetime.now(timezone.utc)
    history_start = signed_at - timedelta(hours=hours - 1)
    current_day = day_of_year or datetime.now(timezone.utc).timetuple().tm_yday
    if not 1 <= current_day <= 366:
        raise ValueError("day_of_year must be between 1 and 366.")
    seasonal = math.sin(2 * math.pi * (current_day - 80) / 365.25)
    for h in range(hours):
        for node in GOVERNORATE_NODES:
            diurnal = math.sin(2 * math.pi * h / 24.0)
            stock_level = (
                node["base_stock"] + 5.0 * diurnal + 2.0 * seasonal
                + rng.uniform(-1.5, 1.5)
            )
            temp_c = (
                node["base_temp"] - 4.5 * math.cos(2 * math.pi * h / 24.0)
                + 6.0 * seasonal + rng.uniform(-0.8, 0.8)
            )
            dispatch_rate = 120.0 + 15.0 * math.sin(2 * math.pi * h / 12.0) + rng.uniform(-4.0, 4.0)
            weight_kg = node["base_weight_kg"] * (1.0 + 0.01 * diurnal) + rng.uniform(-8.0, 8.0)
            acidity_pct = (
                node["base_acidity_pct"] + rng.uniform(-0.04, 0.04)
                if node["product"] == "OLIVE_OIL"
                else 0.0
            )
            # Product moisture, consistent with the MCP acceptance limits (dates <= 25 %, cereals <= 14 %).
            humidity_base, humidity_amp, humidity_noise = PRODUCT_HUMIDITY[node["product"]]
            humidity_pct = (
                humidity_base + humidity_amp * math.sin(2 * math.pi * h / 24.0)
                + rng.uniform(-humidity_noise, humidity_noise)
            )
            wholesale_price_tnd = (
                node["base_wholesale_price_tnd"]
                * (1.0 + 0.02 * math.sin(2 * math.pi * h / 24.0) + 0.04 * seasonal)
                + rng.uniform(-0.08, 0.08)
            )

            if h in (inject_anomaly_at_hour, inject_anomaly_at_hour + 1) and node["governorate"] == "Sfax":
                stock_level -= 24.5
                temp_c += 9.5
                dispatch_rate += 70.0
                weight_kg -= 220.0
                acidity_pct = 0.72  # still under the 0.8 % olive-oil limit: hoarding, not a quality failure
                wholesale_price_tnd *= 1.35

            iso_ts = signed_at.isoformat()
            observed_at = (history_start + timedelta(hours=h)).isoformat()
            signature = sign_telemetry_payload(
                node_code=node["node_code"],
                governorate=node["governorate"],
                metric_type="STOCK",
                product=node["product"],
                value=stock_level,
                storage_temp_c=temp_c,
                dispatch_rate=dispatch_rate,
                warehouse_weight_kg=weight_kg,
                acidity_pct=acidity_pct,
                humidity_pct=humidity_pct,
                wholesale_price_tnd=wholesale_price_tnd,
                iso_timestamp=iso_ts,
                observed_at=observed_at,
                secret_key=secret_key,
            )

            packets.append({
                "hour": h,
                "node_code": node["node_code"],
                "governorate": node["governorate"],
                "product": node["product"],
                "metric_type": "STOCK",
                "stock_level_pct": round(stock_level, 2),
                "temp_c": round(temp_c, 2),
                "dispatch_rate": round(dispatch_rate, 2),
                "warehouse_weight_kg": round(weight_kg, 2),
                "acidity_pct": round(acidity_pct, 2),
                "humidity_pct": round(humidity_pct, 2),
                "wholesale_price_tnd": round(wholesale_price_tnd, 2),
                "iso_timestamp": iso_ts,
                "observed_at": observed_at,
                "signature_hmac": signature,
            })
    return packets


def send_telemetry_batch(packets: list, target: str = "localhost:50051") -> dict:
    import grpc

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.extend([root, os.path.join(root, "grpc_service")])
    import tunisovereign_pb2
    import tunisovereign_pb2_grpc

    channel = grpc.insecure_channel(target)
    stub = tunisovereign_pb2_grpc.TelemetryIngestServiceStub(channel)
    messages = (
        tunisovereign_pb2.TelemetryPacket(
            node_code=packet["node_code"],
            governorate=packet["governorate"],
            metric_type=packet["metric_type"],
            value=packet["stock_level_pct"],
            iso_timestamp=packet["iso_timestamp"],
            signature_hmac=packet["signature_hmac"],
            storage_temp_c=packet["temp_c"],
            dispatch_rate=packet["dispatch_rate"],
            warehouse_weight_kg=packet["warehouse_weight_kg"],
            acidity_pct=packet["acidity_pct"],
            humidity_pct=packet["humidity_pct"],
            wholesale_price_tnd=packet["wholesale_price_tnd"],
            product=packet["product"],
            observed_at=packet["observed_at"],
        )
        for packet in packets
    )
    acknowledgement = stub.StreamTelemetry(messages, timeout=30)
    channel.close()
    return {
        "accepted_count": acknowledgement.accepted_count,
        "anomaly_triggered": acknowledgement.anomaly_triggered,
        "agent_thread_id": acknowledgement.agent_thread_id,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Track 08 telemetry.")
    parser.add_argument("--send-grpc", action="store_true", help="Send generated telemetry to --target.")
    parser.add_argument("--target", default="localhost:50051")
    parser.add_argument("--hours", type=int, default=24)
    parser.add_argument("--anomaly-hour", type=int, default=14, help="Hour at which Sfax hoarding is injected.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    secret_key = (
        get_telemetry_hmac_secret()
        if args.send_grpc
        else os.getenv("TELEMETRY_HMAC_SECRET", "tunisovereign-hmac")
    )
    batch = generate_telemetry_batch(
        hours=args.hours,
        inject_anomaly_at_hour=args.anomaly_hour,
        secret_key=secret_key,
        seed=args.seed,
    )
    print(f"Generated {len(batch)} signed Tunisian telemetry packets across {len(GOVERNORATE_NODES)} governorates.")
    anomalies = [p for p in batch if p["stock_level_pct"] < 35.0]
    print(f"Injected critical low-stock packets (<35%): {len(anomalies)}")
    if anomalies:
        print("Sample critical packet:", anomalies[0])
    if args.send_grpc:
        print("gRPC acknowledgement:", send_telemetry_batch(batch, args.target))
