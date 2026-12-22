"""Three modular agent skills (Track 08, SoukElFallah-FairTrade).

1. DarjaDialectParserSkill            - NLP: Darja / Arabizi / French text -> validated intent (LLM)
2. SpeculativeHoardingDetectorSkill   - domain analysis: trained IsolationForest + price/stock signals
3. FairMarginPriceStabilizerSkill     - fair farm-gate floor price (cost + target margin), also served
                                        to the agent by the MCP tool `stabilize_fair_margin`
4. ZKOriginAndQualityCertifierSkill   - ZK range proof of the quota + quality gate + Web3 anchoring

Each skill is a plain class with one `execute(...)` method and a unit test class in
backend/tunisovereign_core/tests.py. The fair-margin logic has ONE implementation (skill 3); the MCP
tool delegates to it. Quota, buyer-matching, market-stability and quality tools live in the FastMCP
server and are called by the agent.
"""
import json
import math
import os
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from backend.tunisovereign_core.ml_anomaly import score_telemetry_sample
from contracts.zk_range_proof import build_quota_range_proof, verify_quota_range_proof

Governorate = Literal[
    "Beja", "Gafsa", "Kairouan", "Kebili", "Mahdia", "Sfax", "Tozeur", "Kasserine", "Sidi_Bouzid"
]
Product = Literal["olive oil", "dates", "cereals"]


class DarjaIntent(BaseModel):
    governorate: Governorate | None = None
    product: Product | None = None
    requested_quantity: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    urgency: Literal["URGENT", "ROUTINE"] = "ROUTINE"
    language: Literal["darja", "french", "arabic", "english", "mixed"] = "darja"
    summary: str = ""


_PARSER_PROMPT = (
    "You read messages from Tunisian farmers, cooperative members and market inspectors written "
    "in Tunisian Darja (Arabic script or Arabizi/Latin digits like 3,7,9), French, or a mix.\n"
    "Return ONLY one JSON object, no markdown, with exactly these keys:\n"
    '  "governorate": one of Beja, Gafsa, Kairouan, Kebili, Mahdia, Sfax, Tozeur, Kasserine, '
    "Sidi_Bouzid, or null if not stated (remove accents)\n"
    '  "product": "olive oil" | "dates" | "cereals" | null  (zit/zitoun/huile = olive oil, '
    "tmar/deglet = dates, 9mah/ble/chair/orge = cereals)\n"
    '  "requested_quantity": number in kilograms (1 tonne = 1000) or null if no quantity is stated. '
    "Never invent a quantity.\n"
    '  "urgency": "URGENT" if the message mentions a price spike, hoarding (bayacha/ihtikar), '
    'shortage or explicit urgency, otherwise "ROUTINE"\n'
    '  "language": "darja" | "french" | "arabic" | "english" | "mixed"\n'
    '  "summary": one short sentence in French describing what the person wants.'
)


def _message_text(response) -> str:
    content = response.content
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        )
    return str(content)


def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in the model output")
    return json.loads(text[start : end + 1])


class DarjaDialectParserSkill:
    """Skill 1: structured intent extraction by the LLM, validated by Pydantic.

    If the model returns invalid JSON or a value outside the allowed enums, the validation error
    is sent back to the model once so it can repair its own answer."""

    skill_name = "DarjaDialectParserSkill"

    def __init__(self, llm):
        self.llm = llm

    def execute(self, raw_text: str) -> dict:
        if not raw_text or not raw_text.strip():
            raise ValueError("The Darja message is empty.")
        messages = [("system", _PARSER_PROMPT), ("human", raw_text)]
        last_error = None
        for _ in range(2):
            answer = _message_text(self.llm.invoke(messages))
            try:
                intent = DarjaIntent.model_validate(_extract_json(answer))
                return {"skill": self.skill_name, **intent.model_dump(), "raw_excerpt": raw_text[:120]}
            except (ValueError, ValidationError) as exc:
                last_error = exc
                messages += [
                    ("ai", answer),
                    ("human", f"Invalid answer ({exc}). Return only the corrected JSON object."),
                ]
        raise ValueError(f"The model could not produce a valid intent: {last_error}")


class SpeculativeHoardingDetectorSkill:
    """Skill 2: hoarding (bayacha) detection = trained IsolationForest outlier + price spike +
    supply tightening. The forest is the shared reference model of the ML module (trained once)."""

    skill_name = "SpeculativeHoardingDetectorSkill"
    PRICE_SPIKE_PCT = 20.0
    LOW_STOCK_PCT = 35.0
    WEIGHT_DROP_PCT = -10.0

    def execute(
        self,
        *,
        stock_level_pct: float,
        storage_temp_c: float,
        dispatch_rate: float,
        weight_change_pct: float,
        current_price: float,
        reference_price: float,
        prior_stock_values: list[float] | None = None,
    ) -> dict:
        values = (stock_level_pct, storage_temp_c, dispatch_rate, weight_change_pct, current_price, reference_price)
        if not all(math.isfinite(v) for v in values):
            raise ValueError("Detector inputs must be finite numbers.")
        if current_price <= 0 or reference_price <= 0:
            raise ValueError("Prices must be positive.")

        ml = score_telemetry_sample(
            stock_level_pct, storage_temp_c, dispatch_rate, prior_stock_values or []
        )
        price_spike_pct = round((current_price - reference_price) / reference_price * 100.0, 2)
        price_spike = price_spike_pct >= self.PRICE_SPIKE_PCT
        supply_signal = stock_level_pct < self.LOW_STOCK_PCT or weight_change_pct <= self.WEIGHT_DROP_PCT
        hoarding_risk = bool(price_spike and (supply_signal or ml["is_anomaly"]))
        if hoarding_risk:
            severity = "CRITICAL"
        elif ml["is_anomaly"] or price_spike or supply_signal:
            severity = "MEDIUM"
        else:
            severity = "LOW"
        return {
            "skill": self.skill_name,
            **ml,
            "price_spike_pct": price_spike_pct,
            "price_spike": price_spike,
            "supply_signal": supply_signal,
            "hoarding_risk": hoarding_risk,
            "severity": severity,
            "baseline": "synthetic reference distribution; not field-trained",
        }


class FairMarginPriceStabilizerSkill:
    """Skill 3: transparent fair farm-gate floor price = production cost + target margin, capped
    by the wholesale price. Pure deterministic maths on user-supplied prices (no invented data)."""

    skill_name = "FairMarginPriceStabilizerSkill"

    def execute(
        self,
        *,
        wholesale_price: float,
        farmgate_price: float,
        production_cost: float,
        target_margin_pct: float = 15.0,
    ) -> dict:
        values = (wholesale_price, farmgate_price, production_cost, target_margin_pct)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Price, cost, and margin inputs must be finite.")
        if wholesale_price <= 0 or farmgate_price < 0 or production_cost <= 0:
            raise ValueError("Prices and production cost must be positive.")
        if target_margin_pct < 0 or target_margin_pct > 100:
            raise ValueError("Target margin must be between 0 and 100 percent.")

        floor_price = round(production_cost * (1 + target_margin_pct / 100), 3)
        recommended_price = round(min(wholesale_price, max(farmgate_price, floor_price)), 3)
        return {
            "skill": self.skill_name,
            "farmgate_price": farmgate_price,
            "recommended_farmgate_price": recommended_price,
            "farmer_share_pct": round(recommended_price / wholesale_price * 100, 2),
            "target_margin_pct": target_margin_pct,
            "floor_is_affordable": floor_price <= wholesale_price,
            "basis": "user-supplied prices/costs; not an official Tunisian price feed",
        }


class ZKOriginAndQualityCertifierSkill:
    """Skill 4: ZK/Web3 settlement. Builds a Pedersen range proof that approved_units <= max_quota
    without revealing approved_units inside the proof, verifies it, applies the quality gate and
    (optionally) anchors the proof digest on-chain through Web3.py and releases the producer payout.
    With ONCHAIN_QUOTA_ENFORCEMENT=true (default, spec listing 4) the contract additionally receives
    the allocated/max units in clear to enforce the quota itself; set it to false to keep them private."""

    skill_name = "ZKOriginAndQualityCertifierSkill"

    def prove(self, *, thread_id: str, product: str, approved_units: float, max_quota: float,
              measurements_passed: bool) -> dict:
        if not measurements_passed:
            raise ValueError("Quality measurements failed; no certificate may be issued.")
        context = {"thread_id": thread_id, "product": product, "purpose": "quota"}
        bundle = build_quota_range_proof(approved_units=approved_units, max_quota=max_quota, context=context)
        if not verify_quota_range_proof(bundle["proof"], expected_context=context, expected_max_quota=max_quota):
            raise RuntimeError("The generated quota range proof did not verify.")
        return {
            "skill": self.skill_name,
            "commitment_hash": bundle["commitment_hash"],
            "proof_type": bundle["proof_type"],
            "quota_range_proof": bundle["proof"],
            "public_inputs": {
                "product": product,
                "max_quota": max_quota,
                "proof_context": context,
                "proof_type": bundle["proof_type"],
                "quota_constraint_satisfied": True,
                "organic_independently_verified": False,
                "quota_range_proof": bundle["proof"],
            },
        }

    def settle(self, *, attestation: dict, node_code: str, governorate: str, thread_id: str,
               product: str, approved_units: float, max_quota: float, payout_address: str,
               payout_amount_tnd: float) -> dict:
        receipt = {
            "zk_commitment_hash": attestation["commitment_hash"],
            "commitment_type": attestation["proof_type"],
            "public_inputs": attestation["public_inputs"],
            "quota_range_proof": attestation["quota_range_proof"],
            "proof_verified_off_chain": True,
            "tx_hash": None,
            "block_number": None,
            "network": "Proof verified off-chain; not anchored (ANCHOR_SETTLEMENTS=false)",
            "submitted_on_chain": False,
            "is_verified_on_chain": False,
            "payout_tx_hash": None,
            "payout_status": "NOT_SUBMITTED",
        }
        if os.getenv("ANCHOR_SETTLEMENTS", "true").lower() != "true":
            return receipt

        from contracts.ledger_client import (
            anchor_quota_settlement,
            release_producer_payout,
            resolve_contract_address,
        )

        contract_address = resolve_contract_address()
        chain = anchor_quota_settlement(
            contract_address=contract_address,
            node_code=node_code,
            governorate=governorate,
            agent_thread_id=thread_id,
            approved_units=approved_units,
            max_quota=max_quota,
            commitment_hash=attestation["commitment_hash"],
            range_proof=attestation["quota_range_proof"],
            proof_context=attestation["public_inputs"]["proof_context"],
        )
        receipt.update(chain)
        receipt["network"] = f"EVM ChainID {chain['chain_id']}"
        if not payout_address:
            receipt["payout_status"] = "BLOCKED_MISSING_PRODUCER_WALLET"
        else:
            receipt.update(release_producer_payout(
                contract_address=contract_address,
                commitment_hash=attestation["commitment_hash"],
                producer_address=payout_address,
                amount_tnd=payout_amount_tnd,
            ))
            receipt["payout_status"] = "PAID_IN_LOCAL_TEST_ETH"
        return receipt


class TelemetryAnomalySkill(SpeculativeHoardingDetectorSkill):
    """Generic DS2 skill name; reuses the Track 8 hoarding/IsolationForest implementation.

    Track 8's domain-specific name is SpeculativeHoardingDetectorSkill. This adapter exists
    because the unified architecture/Week 2 specification also refers to TelemetryAnomalySkill.
    It deliberately contains no second anomaly algorithm.
    """

    skill_name = "TelemetryAnomalySkill"


class ZKContractSettlementSkill(ZKOriginAndQualityCertifierSkill):
    """Generic DS2 skill name; reuses Track 8's ZK origin/quality/Web3 settlement implementation.

    Track 8's domain-specific name is ZKOriginAndQualityCertifierSkill. This adapter keeps the
    generic architecture vocabulary available without duplicating proof or settlement logic.
    """

    skill_name = "ZKContractSettlementSkill"
