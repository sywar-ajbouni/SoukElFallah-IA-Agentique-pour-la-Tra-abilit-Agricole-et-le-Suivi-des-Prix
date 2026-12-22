"""Bridge between Django (DB, REST, gRPC) and the LangGraph agent.

* builds the agent's input from persisted telemetry (no invented defaults),
* runs / resumes the agent,
* persists AgentLoopExecution and OnChainZKReceipt for every trigger (REST, gRPC, review).
"""
import statistics
from datetime import timedelta

from django.utils import timezone

from agent.graph import resume_agent, run_agent

from .models import (
    AgentLoopExecution,
    AgriculturalLot,
    ExternalSignal,
    OnChainZKReceipt,
    StakeholderUser,
    TelemetryIngestRecord,
)

PRODUCT_LABELS = {"OLIVE_OIL": "olive oil", "DATES": "dates", "CEREALS": "cereals"}
MIN_PRICE_HISTORY = 5
EXTERNAL_SIGNAL_MAX_AGE = timedelta(hours=48)


class NodeNotFound(Exception):
    pass


def build_node_snapshot(node_code: str) -> dict:
    """Latest telemetry of a node plus a price reference computed from its own history."""
    records = list(
        TelemetryIngestRecord.objects.filter(node_code=node_code).order_by("-source_timestamp", "-id")[:48]
    )
    if not records:
        raise NodeNotFound(f"No telemetry has been ingested for node {node_code}.")
    latest, history = records[0], records[1:]

    prior_prices = [r.wholesale_price_tnd for r in history if r.wholesale_price_tnd > 0]
    if len(prior_prices) >= MIN_PRICE_HISTORY:
        reference_price = float(statistics.median(prior_prices))
        basis = f"median of the previous {len(prior_prices)} observed wholesale prices"
    else:
        reference_price = float(latest.wholesale_price_tnd or 1.0)
        basis = "insufficient history: reference = current price (no spike can be asserted)"

    previous_weight = next((r.warehouse_weight_kg for r in history if r.warehouse_weight_kg > 0), 0.0)
    weight_change_pct = (
        round((latest.warehouse_weight_kg - previous_weight) / previous_weight * 100.0, 2)
        if previous_weight > 0 and latest.warehouse_weight_kg > 0
        else 0.0
    )
    return {
        "governorate": latest.governorate,
        "product": PRODUCT_LABELS.get(latest.product, "olive oil"),
        "stock_level_pct": float(latest.value),
        "storage_temp_c": float(latest.storage_temp_c),
        "dispatch_rate": float(latest.dispatch_rate),
        "warehouse_weight_kg": float(latest.warehouse_weight_kg),
        "weight_change_pct": weight_change_pct,
        "acidity_pct": float(latest.acidity_pct),
        "humidity_pct": float(latest.humidity_pct),
        "current_price": float(latest.wholesale_price_tnd or reference_price),
        "reference_price": reference_price,
        "reference_basis": basis,
        "prior_stock_values": [float(r.value) for r in reversed(history[:24])],
    }


def _first_number(values):
    if isinstance(values, list) and values and isinstance(values[0], (int, float)):
        return float(values[0])
    return None


def latest_external_signal(governorate: str) -> dict | None:
    """Most recent Open-Meteo signal (daily forecast pushed by the n8n cron) for the governorate.
    Older than 48 h or absent -> None: the agent never decides on stale or invented weather."""
    signal = (
        ExternalSignal.objects.filter(source="open-meteo", governorate__iexact=governorate).first()
    )
    if signal is None or timezone.now() - signal.received_at > EXTERNAL_SIGNAL_MAX_AGE:
        return None
    daily = signal.payload_json or {}
    return {
        "source": signal.source,
        "received_at": signal.received_at.isoformat(),
        "temperature_2m_max": _first_number(daily.get("temperature_2m_max")),
        "et0_fao_evapotranspiration_mm": _first_number(daily.get("et0_fao_evapotranspiration")),
        "precipitation_sum_mm": _first_number(daily.get("precipitation_sum")),
    }


def commercial_from_lot(node_code: str) -> dict | None:
    """Commercial inputs for automated runs come from the AgriculturalLot registered under the
    node's code; without registered prices the system refuses to guess them."""
    lot = AgriculturalLot.objects.select_related("created_by").filter(lot_code=node_code).first()
    if lot is None or lot.production_cost_tnd is None or lot.farmgate_price_tnd is None:
        return None
    return {
        "farmgate_price": lot.farmgate_price_tnd,
        "production_cost": lot.production_cost_tnd,
        "organic_claim": "bio" in lot.certification.lower() or "organic" in lot.certification.lower(),
        "producer_wallet_address": lot.created_by.wallet_address or "",
        "requested_quantity": float(lot.quantity),
    }


def _persist(execution: AgentLoopExecution | None, result: dict, *, user, trigger_source, thread_id, text):
    confidence = float(result.get("anomaly_report", {}).get("isolation_forest_score", 0.0))
    fields = dict(
        parsed_intent_json=result.get("intent", {}),
        mcp_tools_invoked=[t for t in result.get("trace", []) if t.startswith("MCP")],
        skills_executed=result.get("trace", []),
        final_recommendation=result.get("final_explanation", ""),
        confidence_score=confidence,
        status=result.get("execution_status", AgentLoopExecution.Status.COMPLETED),
    )
    if execution is None:
        execution = AgentLoopExecution.objects.create(
            triggered_by=user, thread_id=thread_id, trigger_source=trigger_source,
            darja_transcript=text, **fields,
        )
    else:
        for name, value in fields.items():
            setattr(execution, name, value)
        execution.save()
    receipt = result.get("zk_receipt")
    if receipt:
        OnChainZKReceipt.objects.update_or_create(
            agent_execution=execution,
            defaults={
                "zk_commitment_hash": receipt["zk_commitment_hash"],
                "public_inputs_json": receipt["public_inputs"],
                "tx_hash": receipt.get("tx_hash") or None,
                "payout_tx_hash": receipt.get("payout_tx_hash") or None,
                "payout_recipient": receipt.get("payout_recipient") or "",
                "payout_amount_wei": receipt.get("payout_amount_wei"),
                "block_number": receipt.get("block_number"),
                "network_name": receipt.get("network", "Not anchored")[:32],
                "is_verified_on_chain": receipt.get("is_verified_on_chain", False),
            },
        )
    return execution


def run_and_persist(
    *, user: StakeholderUser | None, thread_id: str, node_code: str, text: str,
    commercial: dict, trigger_source: str, runtime=None,
):
    snapshot = build_node_snapshot(node_code)
    agent_input = {
        "thread_id": thread_id,
        "node_code": node_code,
        "request_text": text,
        "snapshot": snapshot,
        "commercial": commercial,
    }
    external = latest_external_signal(snapshot["governorate"])
    if external:
        agent_input["external"] = external
    result = run_agent(agent_input, runtime=runtime)
    execution = _persist(None, result, user=user, trigger_source=trigger_source,
                         thread_id=thread_id, text=text)
    return execution, result


def review_and_persist(execution: AgentLoopExecution, approved: bool, runtime=None):
    result = resume_agent(execution.thread_id, approved, runtime=runtime)
    _persist(execution, result, user=execution.triggered_by, trigger_source=execution.trigger_source,
             thread_id=execution.thread_id, text=execution.darja_transcript)
    return result
