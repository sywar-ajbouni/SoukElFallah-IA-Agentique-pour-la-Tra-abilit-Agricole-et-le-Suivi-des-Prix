import json
from types import SimpleNamespace
from unittest.mock import Mock, patch
from datetime import timedelta

from django.db import IntegrityError, connection
from django.test import SimpleTestCase, TestCase, TransactionTestCase, override_settings
from django.test.utils import CaptureQueriesContext
from django.utils import timezone
from asgiref.sync import sync_to_async
from channels.layers import get_channel_layer
from channels.testing import WebsocketCommunicator
from pathlib import Path
from django.core.files.uploadedfile import SimpleUploadedFile
from rest_framework.test import APIClient
from rest_framework_simplejwt.tokens import RefreshToken

import asyncio
from unittest.mock import AsyncMock

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool

from agent.graph import AgentRuntime, resume_agent, run_agent
from agent.skills.tunisovereign_skills import (
    DarjaDialectParserSkill,
    FairMarginPriceStabilizerSkill,
    SpeculativeHoardingDetectorSkill,
    ZKOriginAndQualityCertifierSkill,
)
from backend.tunisovereign_core import agent_service
import mcp_server.tunisovereign_mcp as mcp_tools
from backend.tunisovereign_core.consumers import TelemetryConsumer
from backend.tunisovereign_core.n8n_outbound import notify_n8n
from backend.tunisovereign_core.realtime import governorate_group
from backend.tunisovereign_core.ml_anomaly import TunisianTelemetryAnomalyEngine
from mcp_server.tunisovereign_mcp import calculate_sovereign_quota_allocation
from backend.tunisovereign_core.models import (
    AgriculturalLot,
    AnomalyAndForecastEvent,
    ExternalSignal,
    ResourceNodePlot,
    CooperativeUnit,
    MarketPriceObservation,
    AgentLoopExecution,
    OnChainZKReceipt,
    StakeholderUser,
    TelemetryIngestRecord,
    TraceabilityEvent,
)
from contracts.zk_range_proof import (
    build_quota_range_proof,
    proof_digest,
    verify_quota_range_proof,
)
from grpc_service.telemetry_persistence import (
    DuplicateTelemetryPacket,
    persist_verified_telemetry,
)
from grpc_service.telemetry_security import verify_telemetry_signature
from grpc_service.telemetry_security import get_telemetry_hmac_secret
from simulator.tunisian_simulator import generate_telemetry_batch


# ---------------------------------------------------------------------------
# Test doubles: a scripted chat model that *behaves like an LLM* (reads the prompt, emits tool
# calls) so the LangGraph wiring, the MCP tools, the gate and the persistence are exercised
# without network access. Real Groq runs are covered by the manual smoke test in the README.
# ---------------------------------------------------------------------------
class ScriptedChatModel(BaseChatModel):
    handler: object

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=self.handler(messages))])

    def bind_tools(self, tools, **kwargs):
        return self

    @property
    def _llm_type(self):
        return "scripted"


def scripted_llm(intent: dict, *, call_tools: bool = True, tool_overrides: dict | None = None):
    """Darja parser -> `intent`; planner -> short plan; ReAct executor -> the 5 MCP tool calls
    (then a one-line answer); gate feedback -> re-call the quota tool with the cap."""

    def handler(messages):
        system = messages[0].content if messages[0].type == "system" else ""
        if system.startswith("You read messages"):
            return AIMessage(json.dumps(intent))
        if system.startswith("You write the final audit note"):
            return AIMessage("Note finale simulée.")
        humans = [m for m in messages if m.type == "human"]
        if "Plan-and-Solve step" in humans[-1].content:
            return AIMessage("1. quota 2. prix 3. acheteur 4. marge 5. qualité")
        if "ReAct executor" not in system or not call_tools:
            return AIMessage("Rien à appeler.")
        facts = json.loads(humans[0].content.split("FACTS:\n", 1)[1])
        results = {
            m.name: json.loads(m.content) for m in messages if m.type == "tool" and m.status != "error"
        }
        gate_feedback = humans[-1] is messages[-1] and humans[-1].content.startswith("Policy gate:")
        gov, product = facts["governorate"], facts["product"]
        if gate_feedback and "calculate_sovereign_quota_allocation" in results:
            cap = results["calculate_sovereign_quota_allocation"]["max_daily_quota"]
            return AIMessage("", tool_calls=[
                {"name": "calculate_sovereign_quota_allocation", "id": "q2",
                 "args": {"governorate": gov, "requested_units": cap, "product": product}},
                {"name": "match_direct_cooperative_buyer", "id": "b2",
                 "args": {"product": product, "quantity": cap, "origin_governorate": gov}},
            ])
        if not results:
            qty, prices, tel = facts["requested_quantity_kg"], facts["prices_tnd"], facts["telemetry"]
            return AIMessage("", tool_calls=[
                {"name": "calculate_sovereign_quota_allocation", "id": "c1",
                 "args": {"governorate": gov, "requested_units": qty, "product": product}},
                {"name": "assess_market_price_stability", "id": "c2",
                 "args": {"product": product, "current_price": prices["wholesale_current"],
                          "reference_price": prices["reference"]}},
                {"name": "match_direct_cooperative_buyer", "id": "c3",
                 "args": {"product": product, "quantity": qty, "origin_governorate": gov}},
                {"name": "stabilize_fair_margin", "id": "c4",
                 "args": {"wholesale_price": prices["wholesale_current"],
                          "farmgate_price": prices["farmgate_current"],
                          "production_cost": prices["production_cost"]}},
                {"name": "evaluate_product_quality", "id": "c5",
                 "args": {"product": product, "acidity_pct": tel["acidity_pct"],
                          "humidity_pct": tel["humidity_pct"], "organic_claim": facts["organic_claim"]}},
            ])
        return AIMessage("Toutes les vérifications sont faites.")

    return ScriptedChatModel(handler=handler)


def local_runtime(llm) -> AgentRuntime:
    tools = [
        StructuredTool.from_function(fn, name=fn.__name__, description=fn.__doc__ or fn.__name__)
        for fn in (
            mcp_tools.calculate_sovereign_quota_allocation,
            mcp_tools.assess_market_price_stability,
            mcp_tools.match_direct_cooperative_buyer,
            mcp_tools.stabilize_fair_margin,
            mcp_tools.evaluate_product_quality,
        )
    ]

    async def read_resource(uri):
        if uri.endswith("/export-policy"):
            return mcp_tools.get_governorate_export_policy(uri.split("/")[-2])
        return mcp_tools.get_demo_quality_limits()

    async def load_prompt(track, governorate):
        return mcp_tools.sovereign_auditor_system_prompt(track, governorate)

    return AgentRuntime(llm, tools, read_resource, load_prompt)


def agent_input(thread_id, *, stock=28.0, price=24.0, reference=18.0, acidity=0.6, quantity=None, wallet=""):
    return {
        "thread_id": thread_id,
        "node_code": "SFAX-OLIVE-LOT-04",
        "request_text": "zit ghali fi Sfax, n7eb nbi3 6 tonnes",
        "snapshot": {
            "governorate": "Sfax", "product": "olive oil", "stock_level_pct": stock,
            "storage_temp_c": 36.0, "dispatch_rate": 180.0, "weight_change_pct": -12.0,
            "acidity_pct": acidity, "humidity_pct": 54.0, "current_price": price,
            "reference_price": reference, "reference_basis": "test", "prior_stock_values": [55, 56, 54, 57],
        },
        "commercial": {
            "farmgate_price": 10.0, "production_cost": 8.0, "organic_claim": False,
            "producer_wallet_address": wallet, "requested_quantity": quantity,
        },
    }


SFAX_INTENT = {
    "governorate": "Sfax", "product": "olive oil", "requested_quantity": 6000.0,
    "urgency": "URGENT", "language": "darja", "summary": "vente de 6 tonnes d'huile",
}


class Track08LogicTests(SimpleTestCase):
    def test_chain_transactions_use_pending_nonce(self):
        from contracts.ledger_client import _send_transaction

        web3 = Mock()
        web3.eth.get_transaction_count.return_value = 7
        web3.eth.chain_id = 31337
        web3.eth.gas_price = 1
        web3.eth.send_transaction.return_value = "transaction-hash"
        web3.eth.wait_for_transaction_receipt.return_value = SimpleNamespace(status=1)
        operation = Mock()
        operation.estimate_gas.return_value = 21_000
        operation.build_transaction.return_value = {}

        _send_transaction(web3, "sender", None, operation)

        web3.eth.get_transaction_count.assert_called_once_with("sender", "pending")
        transaction = operation.build_transaction.call_args.args[0]
        self.assertEqual(transaction["nonce"], 7)

    def test_chain_verifier_requires_the_commitment_event_in_the_given_transaction(self):
        from contracts.ledger_client import verify_on_chain_receipt

        contract_address = "0x" + "3" * 40
        commitment = bytes.fromhex("1" * 64)
        transaction_hash = "0x" + "2" * 64
        mined_receipt = SimpleNamespace(
            status=1,
            transactionHash=SimpleNamespace(hex=lambda: "2" * 64),
            blockNumber=12,
        )
        with patch("contracts.ledger_client.Web3") as web3_class:
            web3_class.is_address.return_value = True
            web3_class.to_bytes.return_value = bytes.fromhex("2" * 64)
            web3_class.to_checksum_address.return_value = contract_address
            web3 = web3_class.return_value
            web3.is_connected.return_value = True
            web3.eth.chain_id = 31337
            web3.eth.get_code.return_value = b"\x01"
            web3.eth.get_transaction_receipt.return_value = mined_receipt
            web3.eth.get_transaction.return_value = SimpleNamespace(
                to=contract_address
            )
            contract = web3.eth.contract.return_value
            contract.functions.settlements.return_value.call.return_value = (
                commitment,
                100,
                contract_address,
                False,
                "0x" + "0" * 40,
                0,
            )
            anchored_event = contract.events.CommitmentAnchored.return_value
            anchored_event.process_receipt.return_value = [
                {"args": {"commitment": commitment}}
            ]

            with patch.dict(
                "os.environ",
                {"AGENT_PRIVATE_KEY": "", "WEB3_RPC_URL": "http://localhost:8545"},
            ), patch(
                "contracts.ledger_client.compile_ledger",
                return_value=([], ""),
            ):
                result = verify_on_chain_receipt(
                    contract_address, "0x" + "1" * 64, transaction_hash
                )
                self.assertTrue(result["verified"])

                anchored_event.process_receipt.return_value = [
                    {"args": {"commitment": bytes.fromhex("4" * 64)}}
                ]
                unrelated_transaction = verify_on_chain_receipt(
                    contract_address, "0x" + "1" * 64, transaction_hash
                )

        self.assertFalse(unrelated_transaction["verified"])

    def test_telemetry_secret_must_be_configured_and_long_enough(self):
        from unittest.mock import patch

        with patch.dict("os.environ", {"TELEMETRY_HMAC_SECRET": "x" * 32}):
            self.assertEqual(get_telemetry_hmac_secret(), "x" * 32)
        with patch.dict("os.environ", {"TELEMETRY_HMAC_SECRET": "short"}):
            with self.assertRaises(RuntimeError):
                get_telemetry_hmac_secret()

    def test_simulator_hmac_verifies_and_detects_tampering(self):
        packet = generate_telemetry_batch(hours=1)[0]
        self.assertTrue(verify_telemetry_signature(
            node_code=packet["node_code"],
            governorate=packet["governorate"],
            metric_type=packet["metric_type"],
            value=packet["stock_level_pct"],
            storage_temp_c=packet["temp_c"],
            dispatch_rate=packet["dispatch_rate"],
            iso_timestamp=packet["iso_timestamp"],
            signature_hmac=packet["signature_hmac"],
            secret_key="tunisovereign-hmac",
            warehouse_weight_kg=packet["warehouse_weight_kg"],
            acidity_pct=packet["acidity_pct"],
            humidity_pct=packet["humidity_pct"],
            wholesale_price_tnd=packet["wholesale_price_tnd"],
            product=packet["product"],
            observed_at=packet["observed_at"],
        ))
        self.assertFalse(verify_telemetry_signature(
            node_code=packet["node_code"],
            governorate=packet["governorate"],
            metric_type=packet["metric_type"],
            value=float("nan"),
            storage_temp_c=packet["temp_c"],
            dispatch_rate=packet["dispatch_rate"],
            iso_timestamp=packet["iso_timestamp"],
            signature_hmac=packet["signature_hmac"],
            secret_key="tunisovereign-hmac",
            warehouse_weight_kg=packet["warehouse_weight_kg"],
            acidity_pct=packet["acidity_pct"],
            humidity_pct=packet["humidity_pct"],
            wholesale_price_tnd=packet["wholesale_price_tnd"],
            product=packet["product"],
        ))
        self.assertFalse(verify_telemetry_signature(
            node_code=packet["node_code"],
            governorate=packet["governorate"],
            metric_type=packet["metric_type"],
            value=packet["stock_level_pct"] + 1,
            storage_temp_c=packet["temp_c"],
            dispatch_rate=packet["dispatch_rate"],
            iso_timestamp=packet["iso_timestamp"],
            signature_hmac=packet["signature_hmac"],
            secret_key="tunisovereign-hmac",
            warehouse_weight_kg=packet["warehouse_weight_kg"],
            acidity_pct=packet["acidity_pct"],
            humidity_pct=packet["humidity_pct"],
            wholesale_price_tnd=packet["wholesale_price_tnd"],
            product=packet["product"],
        ))
        self.assertFalse(verify_telemetry_signature(
            node_code=packet["node_code"],
            governorate=packet["governorate"],
            metric_type=packet["metric_type"],
            value=packet["stock_level_pct"],
            storage_temp_c=packet["temp_c"],
            dispatch_rate=packet["dispatch_rate"],
            iso_timestamp=packet["iso_timestamp"],
            signature_hmac=packet["signature_hmac"],
            secret_key="tunisovereign-hmac",
            warehouse_weight_kg=packet["warehouse_weight_kg"],
            acidity_pct=packet["acidity_pct"] + 0.1,
            humidity_pct=packet["humidity_pct"],
            wholesale_price_tnd=packet["wholesale_price_tnd"],
            product=packet["product"],
        ))

    def test_mcp_allocation_respects_quota(self):
        result = calculate_sovereign_quota_allocation(
            governorate="Sfax",
            requested_units=3200.0,
            product="olive oil",
        )
        self.assertLessEqual(result["approved_units"], result["max_daily_quota"])
        self.assertIn("approved_units", result)
        self.assertEqual(result["approved_units"], 3200.0)

    def test_simulated_history_spans_hours_and_observed_at_is_signed(self):
        batch = generate_telemetry_batch(hours=6, secret_key="k" * 32)
        observed = sorted({p["observed_at"] for p in batch})
        self.assertEqual(len(observed), 6)
        packet = batch[0]
        common = dict(
            node_code=packet["node_code"], governorate=packet["governorate"], metric_type="STOCK",
            value=packet["stock_level_pct"], storage_temp_c=packet["temp_c"],
            dispatch_rate=packet["dispatch_rate"], iso_timestamp=packet["iso_timestamp"],
            signature_hmac=packet["signature_hmac"], secret_key="k" * 32,
            warehouse_weight_kg=packet["warehouse_weight_kg"], acidity_pct=packet["acidity_pct"],
            humidity_pct=packet["humidity_pct"], wholesale_price_tnd=packet["wholesale_price_tnd"],
            product=packet["product"],
        )
        self.assertTrue(verify_telemetry_signature(**common, observed_at=packet["observed_at"]))
        self.assertFalse(verify_telemetry_signature(**common, observed_at=observed[-1]))

    def test_simulator_has_reproducible_seasonal_variation(self):
        winter = generate_telemetry_batch(hours=1, day_of_year=20)[0]
        winter_repeat = generate_telemetry_batch(hours=1, day_of_year=20)[0]
        summer = generate_telemetry_batch(hours=1, day_of_year=200)[0]

        self.assertEqual(winter["stock_level_pct"], winter_repeat["stock_level_pct"])
        self.assertNotEqual(winter["temp_c"], summer["temp_c"])

    def test_quota_commitments_are_unique_per_settlement(self):
        skill = ZKOriginAndQualityCertifierSkill()
        arguments = dict(thread_id="same-thread", product="olive oil", approved_units=100.0,
                         max_quota=200.0, measurements_passed=True)
        first, second = skill.prove(**arguments), skill.prove(**arguments)
        self.assertNotEqual(first["commitment_hash"], second["commitment_hash"])
        self.assertTrue(verify_quota_range_proof(first["quota_range_proof"]))

    def test_quota_range_proof_hides_witness_and_rejects_tampering(self):
        context = {"thread_id": "proof-test", "purpose": "quota"}
        bundle = build_quota_range_proof(3150.0, 4200.0, context)

        self.assertTrue(
            verify_quota_range_proof(
                bundle["proof"], expected_context=context, expected_max_quota=4200.0
            )
        )
        self.assertNotIn("approved_units", bundle["proof"])
        self.assertNotIn("value", bundle["proof"])
        self.assertEqual(bundle["commitment_hash"], proof_digest(bundle["proof"]))

        tampered = {**bundle["proof"], "max_quota_scaled": 4_199_000}
        self.assertFalse(verify_quota_range_proof(tampered))
        self.assertFalse(
            verify_quota_range_proof(bundle["proof"], expected_max_quota=4000.0)
        )

    def test_ml_benchmark_has_required_metrics(self):
        metrics = TunisianTelemetryAnomalyEngine().fit_and_evaluate_synthetic_benchmark()
        for key in (
            "samples",
            "injected_anomalies",
            "detected_anomalies",
            "recall_by_anomaly_type",
            "precision",
            "recall",
            "f1_score",
        ):
            self.assertIn(key, metrics)
        # held-out evaluation: the hybrid detector must clearly beat IsolationForest alone
        self.assertGreater(metrics["f1_score"], 0.75)
        self.assertGreater(metrics["recall"], 0.75)
        self.assertGreater(metrics["f1_score"], metrics["isolation_forest_only_f1"])


class Track08DomainAPITests(TestCase):
    def setUp(self):
        self.user = StakeholderUser.objects.create_user(
            username="farmer", password="secure-test-password", governorate="Sfax"
        )
        self.cooperative = CooperativeUnit.objects.create(
            name="Sfax Olive Cooperative",
            governorate="Sfax",
            daily_quota_limit=5000,
        )
        self.client = APIClient()
        self.client.force_authenticate(self.user)

    def test_create_lot_and_prevent_wrong_product_unit(self):
        response = self.client.post("/api/v1/lots/", {
            "lot_code": "SFAX-OLIVE-2026-001",
            "product": "OLIVE_OIL",
            "cooperative": str(self.cooperative.pk),
            "origin_governorate": "Sfax",
            "harvest_year": 2026,
            "quantity": "800.000",
            "unit": "L",
            "certification": "Organic",
        }, format="json")
        self.assertEqual(response.status_code, 201, response.data)
        self.assertEqual(response.data["created_by"], self.user.pk)

        invalid = self.client.post("/api/v1/lots/", {
            "lot_code": "SFAX-OLIVE-2026-002",
            "product": "OLIVE_OIL",
            "cooperative": str(self.cooperative.pk),
            "origin_governorate": "Sfax",
            "harvest_year": 2026,
            "quantity": "800.000",
            "unit": "kg",
        }, format="json")
        self.assertEqual(invalid.status_code, 400)

    def test_registration_cannot_assign_privileged_role(self):
        response = self.client.post("/api/auth/register/", {
            "username": "new-agent",
            "password": "secure-test-password",
            "governorate": "Sfax",
            "role": "NATIONAL_ADMIN",
        }, format="json")
        self.assertEqual(response.status_code, 201)
        created = StakeholderUser.objects.get(username="new-agent")
        self.assertEqual(created.role, StakeholderUser.Role.COOP_MEMBER)

    def test_registration_handles_username_unique_race(self):
        with (
            patch(
                "backend.tunisovereign_core.api_rest.RegistrationSerializer.is_valid",
                return_value=True,
            ),
            patch(
                "backend.tunisovereign_core.api_rest.RegistrationSerializer.save",
                side_effect=IntegrityError("username uniqueness race"),
            ),
        ):
            response = self.client.post(
                "/api/auth/register/",
                {
                    "username": self.user.username,
                    "password": "secure-test-password",
                    "governorate": "Sfax",
                },
                format="json",
            )

        self.assertEqual(response.status_code, 400)
        self.assertIn("already registered", response.data["username"][0])

    def test_external_market_review_flags_anomalous_prices(self):
        response = self.client.post("/api/v1/market-price-review/", {
            "product": "olive oil",
            "current_price": "18.000",
            "reference_price": "10.000",
        }, format="json")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data["status"], "REVIEW_REQUIRED")
        self.assertEqual(response.data["deviation_percent"], 80.0)

        invalid = self.client.post("/api/v1/market-price-review/", {
            "product": "olive oil",
            "current_price": "0",
            "reference_price": "10.000",
        }, format="json")
        self.assertEqual(invalid.status_code, 400)

    def _seed_sfax_history(self, *, latest_stock=28.0, latest_price=24.0):
        base = timezone.now() - timedelta(hours=12)
        for hour in range(9):
            last = hour == 8
            TelemetryIngestRecord.objects.create(
                node_code="SFAX-OLIVE-04", governorate="Sfax", metric_type="STOCK", product="OLIVE_OIL",
                value=latest_stock if last else 55.0 + hour * 0.1, storage_temp_c=27.0, dispatch_rate=120.0,
                warehouse_weight_kg=2800.0, acidity_pct=0.6, humidity_pct=54.0,
                wholesale_price_tnd=latest_price if last else 18.0,
                source_timestamp=base + timedelta(hours=hour), signature_hmac=f"sig-{hour}-{latest_stock}",
            )

    def _darja_payload(self, **extra):
        return {"node_code": "SFAX-OLIVE-04", "darja_input": "zit ghali fi Sfax, nbi3 6 tonnes",
                "farmgate_price": 10, "production_cost": 8, **extra}

    def _patched_runtime(self, **llm_kwargs):
        runtime = local_runtime(scripted_llm(SFAX_INTENT, **llm_kwargs))
        return patch.object(AgentRuntime, "from_env", new=AsyncMock(return_value=runtime))

    def test_darja_agent_reads_db_telemetry_and_waits_for_human_review(self):
        self._seed_sfax_history()
        with self._patched_runtime():
            response = self.client.post("/api/v1/darja-intent/",
                                        self._darja_payload(thread_id="rest-review-001"), format="json")
        self.assertEqual(response.status_code, 202, response.data)
        execution = AgentLoopExecution.objects.get(pk=response.data["execution_id"])
        self.assertEqual(execution.status, AgentLoopExecution.Status.PENDING_REVIEW)
        self.assertTrue(response.data["review_reasons"]["hoarding_risk"])
        self.assertIn("MCP::calculate_sovereign_quota_allocation", execution.mcp_tools_invoked)
        self.assertFalse(OnChainZKReceipt.objects.filter(agent_execution=execution).exists())

        auditor = StakeholderUser.objects.create_user(
            username="reviewer", password="secure-test-password",
            role=StakeholderUser.Role.REGIONAL_AUDITOR, governorate="Sfax",
        )
        self.client.force_authenticate(auditor)
        with self._patched_runtime(), patch.dict("os.environ", {"ANCHOR_SETTLEMENTS": "false"}):
            review = self.client.post(f"/api/v1/agent-executions/{execution.pk}/human-review/",
                                      {"approved": True}, format="json")
        self.assertEqual(review.status_code, 200, review.data)
        execution.refresh_from_db()
        receipt = OnChainZKReceipt.objects.get(agent_execution=execution)
        self.assertEqual(execution.status, AgentLoopExecution.Status.COMPLETED)
        self.assertFalse(receipt.is_verified_on_chain)
        self.assertIsNone(receipt.tx_hash)

    def test_darja_agent_unknown_node_is_404_and_missing_quantity_is_422(self):
        with self._patched_runtime():
            missing = self.client.post("/api/v1/darja-intent/", self._darja_payload(node_code="NOPE"), format="json")
        self.assertEqual(missing.status_code, 404)
        self._seed_sfax_history()
        no_quantity = dict(SFAX_INTENT, requested_quantity=None)
        runtime = local_runtime(scripted_llm(no_quantity))
        with patch.object(AgentRuntime, "from_env", new=AsyncMock(return_value=runtime)):
            response = self.client.post("/api/v1/darja-intent/", self._darja_payload(), format="json")
        self.assertEqual(response.status_code, 422)

    def test_darja_agent_requires_text_or_audio_and_prices(self):
        response = self.client.post("/api/v1/darja-intent/", {"node_code": "SFAX-OLIVE-04"}, format="json")
        self.assertEqual(response.status_code, 400)
        self.assertIn("farmgate_price", response.data)

    def test_darja_agent_rejects_malformed_producer_wallet(self):
        response = self.client.post(
            "/api/v1/darja-intent/", self._darja_payload(producer_wallet_address="not-an-address"),
            format="json",
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("producer_wallet_address", response.data)

    def test_darja_agent_transcribes_audio_with_whisper(self):
        self._seed_sfax_history(latest_price=18.0, latest_stock=55.0)
        audio = SimpleUploadedFile("note.ogg", b"fake-audio", content_type="audio/ogg")
        with self._patched_runtime(), patch(
            "backend.tunisovereign_core.api_rest.transcribe_audio", return_value="zit fi Sfax 3 tonnes"
        ) as whisper, patch.dict("os.environ", {"ANCHOR_SETTLEMENTS": "false"}):
            payload = {"node_code": "SFAX-OLIVE-04", "audio": audio, "farmgate_price": 10, "production_cost": 8}
            response = self.client.post("/api/v1/darja-intent/", payload, format="multipart")
        whisper.assert_called_once()
        self.assertEqual(response.data["transcript"], "zit fi Sfax 3 tonnes")
        execution = AgentLoopExecution.objects.get(pk=response.data["execution_id"])
        self.assertEqual(execution.trigger_source, "REST_DARJA_AUDIO")

    def test_darja_agent_can_persist_a_chain_transaction_receipt(self):
        self._seed_sfax_history(latest_price=18.0, latest_stock=55.0)
        chain_receipt = {"tx_hash": "0x" + "3" * 64, "block_number": 22, "chain_id": 31337,
                         "submitted_on_chain": True, "is_verified_on_chain": True}
        small = dict(SFAX_INTENT, requested_quantity=1000.0)
        runtime = local_runtime(scripted_llm(small))
        with patch.object(AgentRuntime, "from_env", new=AsyncMock(return_value=runtime)), patch.dict(
            "os.environ", {"ANCHOR_SETTLEMENTS": "true", "CONTRACT_ADDRESS": "0x" + "4" * 40}
        ), patch("contracts.ledger_client.anchor_quota_settlement", return_value=chain_receipt):
            response = self.client.post("/api/v1/darja-intent/", self._darja_payload(), format="json")
        self.assertEqual(response.status_code, 200, response.data)
        receipt = OnChainZKReceipt.objects.get(agent_execution_id=response.data["execution_id"])
        self.assertEqual(receipt.tx_hash, chain_receipt["tx_hash"])
        self.assertEqual(receipt.network_name, "EVM ChainID 31337")
        self.assertTrue(receipt.is_verified_on_chain)

    def test_node_snapshot_is_built_from_persisted_history(self):
        with self.assertRaises(agent_service.NodeNotFound):
            agent_service.build_node_snapshot("UNKNOWN")
        self._seed_sfax_history()
        snapshot = agent_service.build_node_snapshot("SFAX-OLIVE-04")
        self.assertEqual(snapshot["current_price"], 24.0)
        self.assertEqual(snapshot["reference_price"], 18.0)
        self.assertIn("median", snapshot["reference_basis"])
        self.assertEqual(snapshot["product"], "olive oil")

    def test_commercial_inputs_for_automated_runs_come_from_a_registered_lot(self):
        self.assertIsNone(agent_service.commercial_from_lot("SFAX-OLIVE-04"))
        lot = AgriculturalLot.objects.create(
            lot_code="SFAX-OLIVE-04", product="OLIVE_OIL", cooperative=self.cooperative, created_by=self.user,
            origin_governorate="Sfax", harvest_year=2026, quantity=2000, unit="L", certification="Bio",
            production_cost_tnd=8.0, farmgate_price_tnd=10.0,
        )
        commercial = agent_service.commercial_from_lot(lot.lot_code)
        self.assertEqual(commercial["production_cost"], 8.0)
        self.assertTrue(commercial["organic_claim"])

    def test_verified_telemetry_is_persisted_and_replays_are_rejected(self):
        source = generate_telemetry_batch(hours=1)[0]
        packet = SimpleNamespace(
            node_code=source["node_code"],
            governorate=source["governorate"],
            metric_type=source["metric_type"],
            value=source["stock_level_pct"],
            storage_temp_c=source["temp_c"],
            dispatch_rate=source["dispatch_rate"],
            iso_timestamp=source["iso_timestamp"],
            signature_hmac=source["signature_hmac"],
            product=source["product"],
            warehouse_weight_kg=source["warehouse_weight_kg"],
            acidity_pct=source["acidity_pct"],
            humidity_pct=source["humidity_pct"],
            wholesale_price_tnd=source["wholesale_price_tnd"],
        )

        record = persist_verified_telemetry(packet)

        self.assertEqual(record.node_code, source["node_code"])
        self.assertEqual(record.value, source["stock_level_pct"])
        self.assertEqual(TelemetryIngestRecord.objects.count(), 1)
        with self.assertRaises(DuplicateTelemetryPacket):
            persist_verified_telemetry(packet)

    def test_telemetry_signal_persists_ml_scores_and_24h_forecast(self):
        now = timezone.now()
        created = []
        for index, stock in enumerate((60.0, 55.0, 50.0, 45.0)):
            created.append(
                TelemetryIngestRecord.objects.create(
                    node_code="SFAX-FORECAST-01",
                    governorate="Sfax",
                    metric_type="STOCK",
                    value=stock,
                    storage_temp_c=27.0,
                    dispatch_rate=120.0,
                    source_timestamp=now - timedelta(hours=3 - index),
                    signature_hmac=f"{index + 10:x}" * 64,
                )
            )

        latest = TelemetryIngestRecord.objects.get(pk=created[-1].pk)
        self.assertEqual(latest.forecast_method, "24h_linear_trend")
        self.assertEqual(latest.forecasted_stock_24h, 0.0)
        self.assertEqual(latest.forecasted_deficit_24h, 35.0)
        self.assertGreaterEqual(latest.isolation_forest_score, 0.0)
        self.assertGreaterEqual(latest.rolling_zscore, 0.0)

    def test_telemetry_packets_are_auditor_only_and_hide_signatures(self):
        record = TelemetryIngestRecord.objects.create(
            node_code="SFAX-OLIVE-04",
            governorate="Sfax",
            metric_type="STOCK",
            value=42.0,
            storage_temp_c=28.0,
            dispatch_rate=115.0,
            source_timestamp="2026-11-18T12:00:00Z",
            signature_hmac="a" * 64,
        )
        self.assertTrue(record.signature_hmac)

        self.assertEqual(self.client.get("/api/v1/telemetry-packets/").status_code, 403)

        auditor = StakeholderUser.objects.create_user(
            username="regional-auditor",
            password="secure-test-password",
            governorate="Sfax",
            role=StakeholderUser.Role.REGIONAL_AUDITOR,
        )
        self.client.force_authenticate(auditor)
        response = self.client.get("/api/v1/telemetry-packets/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.data), 1)
        self.assertNotIn("signature_hmac", response.data[0])

    def test_sse_stream_is_authenticated_and_governorate_scoped(self):
        TelemetryIngestRecord.objects.create(
            node_code="SFAX-OLIVE-04",
            governorate="Sfax",
            metric_type="STOCK",
            value=42.0,
            storage_temp_c=28.0,
            dispatch_rate=115.0,
            source_timestamp="2026-11-18T12:00:00Z",
            signature_hmac="b" * 64,
        )
        TelemetryIngestRecord.objects.create(
            node_code="GAFSA-DATES-02",
            governorate="Gafsa",
            metric_type="STOCK",
            value=38.0,
            storage_temp_c=25.0,
            dispatch_rate=90.0,
            source_timestamp="2026-11-18T12:01:00Z",
            signature_hmac="c" * 64,
        )

        response = self.client.get(
            "/api/v1/telemetry/events/?after_id=0&duration=0.1",
            HTTP_ACCEPT="text/event-stream",
        )
        stream = b"".join(response.streaming_content).decode("utf-8")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response["Content-Type"], "text/event-stream")
        self.assertIn("SFAX-OLIVE-04", stream)
        self.assertNotIn("GAFSA-DATES-02", stream)

        anonymous = APIClient().get("/api/v1/telemetry/events/")
        self.assertEqual(anonymous.status_code, 401)

    def test_receipt_verification_is_scoped_and_persists_result(self):
        execution = AgentLoopExecution.objects.create(
            triggered_by=self.user,
            thread_id="receipt-verification-test",
            trigger_source="REST_DARJA",
            final_recommendation="Test",
            confidence_score=0.5,
        )
        receipt = OnChainZKReceipt.objects.create(
            agent_execution=execution,
            zk_commitment_hash="0x" + "1" * 64,
            tx_hash="0x" + "2" * 64,
        )
        verified_result = {
            "verified": True,
            "commitment_hash": receipt.zk_commitment_hash,
            "transaction_hash": receipt.tx_hash,
            "block_number": 12,
            "chain_id": 31337,
            "is_zero_knowledge_proof": False,
        }
        with patch.dict(
            "os.environ", {"CONTRACT_ADDRESS": "0x" + "3" * 40}
        ), patch(
            "contracts.ledger_client.verify_on_chain_receipt",
            return_value=verified_result,
        ) as verify:
            response = self.client.post(
                f"/api/v1/zk-receipts/{receipt.pk}/verify/"
            )

        self.assertEqual(response.status_code, 200, response.data)
        self.assertTrue(response.data["verified"])
        verify.assert_called_once_with(
            contract_address="0x" + "3" * 40,
            commitment_hash=receipt.zk_commitment_hash,
            transaction_hash=receipt.tx_hash,
        )
        receipt.refresh_from_db()
        self.assertTrue(receipt.is_verified_on_chain)

    def test_receipt_verification_checks_stored_quota_proof(self):
        context = {
            "thread_id": "proof-receipt-test",
            "product": "olive oil",
            "purpose": "quota",
        }
        bundle = build_quota_range_proof(100.0, 200.0, context)
        execution = AgentLoopExecution.objects.create(
            triggered_by=self.user,
            thread_id="proof-receipt-test",
            trigger_source="REST_DARJA",
            final_recommendation="Test",
            confidence_score=0.5,
        )
        receipt = OnChainZKReceipt.objects.create(
            agent_execution=execution,
            zk_commitment_hash=bundle["commitment_hash"],
            tx_hash="0x" + "5" * 64,
            public_inputs_json={
                "max_quota": 200.0,
                "proof_context": context,
                "quota_range_proof": bundle["proof"],
            },
        )
        verified_result = {
            "verified": True,
            "commitment_hash": receipt.zk_commitment_hash,
            "transaction_hash": receipt.tx_hash,
            "block_number": 18,
            "chain_id": 31337,
        }
        with patch.dict(
            "os.environ", {"CONTRACT_ADDRESS": "0x" + "6" * 40}
        ), patch(
            "contracts.ledger_client.verify_on_chain_receipt",
            return_value=verified_result,
        ) as verify:
            response = self.client.post(
                f"/api/v1/zk-receipts/{receipt.pk}/verify/"
            )

        self.assertEqual(response.status_code, 200, response.data)
        self.assertTrue(response.data["verified"])
        self.assertTrue(response.data["proof_verified_off_chain"])
        self.assertTrue(response.data["is_zero_knowledge_proof"])
        verify.assert_called_once()

    def test_unanchored_receipt_cannot_be_reported_as_verified(self):
        execution = AgentLoopExecution.objects.create(
            triggered_by=self.user,
            thread_id="unanchored-verification-test",
            trigger_source="REST_DARJA",
            final_recommendation="Test",
            confidence_score=0.5,
        )
        receipt = OnChainZKReceipt.objects.create(
            agent_execution=execution,
            zk_commitment_hash="0x" + "4" * 64,
        )

        response = self.client.post(
            f"/api/v1/zk-receipts/{receipt.pk}/verify/"
        )

        self.assertEqual(response.status_code, 409)
        self.assertFalse(receipt.is_verified_on_chain)

    def test_market_prices_and_trace_events_are_append_only(self):
        self.assertEqual(self.client.put("/api/v1/market-prices/1/", {}, format="json").status_code, 404)
        self.assertEqual(self.client.delete("/api/v1/traceability/1/").status_code, 404)

    def test_graphql_reads_persisted_lots(self):
        lots = [
            AgriculturalLot.objects.create(
                lot_code=f"SFAX-OIL-GRAPHQL-{index:02}",
                product=AgriculturalLot.Product.OLIVE_OIL,
                cooperative=self.cooperative,
                created_by=self.user,
                origin_governorate="Sfax",
                harvest_year=2026,
                quantity="250.000",
                unit=AgriculturalLot.Unit.LITER,
            )
            for index in (1, 2)
        ]
        for index, lot in enumerate(lots, start=1):
            MarketPriceObservation.objects.create(
                lot=lot,
                market_name=f"Sfax market {index}",
                price_per_unit="18.000",
                reference_price_per_unit="10.000",
                source="Cooperative survey",
                created_by=self.user,
            )
            TraceabilityEvent.objects.create(
                lot=lot,
                event_type=TraceabilityEvent.EventType.HARVEST,
                location="Sfax",
                created_by=self.user,
            )
        self._graphql_login(self.user)
        with CaptureQueriesContext(connection) as captured_queries:
            response = self.client.post(
                "/graphql/",
                {
                    "query": (
                        "{ agriculturalLots { lotCode product originGovernorate "
                        "prices { marketName priceAlert } "
                        "traceability { eventType location } } }"
                    )
                },
                format="json",
            )
        self.assertEqual(response.status_code, 200, response.content)
        lots_response = response.json()["data"]["agriculturalLots"]
        self.assertEqual(
            {lot["lotCode"] for lot in lots_response},
            {"SFAX-OIL-GRAPHQL-01", "SFAX-OIL-GRAPHQL-02"},
        )
        for lot in lots_response:
            self.assertEqual(len(lot["prices"]), 1)
            self.assertTrue(lot["prices"][0]["priceAlert"])
            self.assertEqual(len(lot["traceability"]), 1)
        sql_statements = [query["sql"].lower() for query in captured_queries]
        self.assertEqual(
            sum("marketpriceobservation" in sql for sql in sql_statements),
            1,
        )
        self.assertEqual(
            sum("traceabilityevent" in sql for sql in sql_statements),
            1,
        )

    def _graphql_login(self, user):
        client = APIClient()
        token = RefreshToken.for_user(user).access_token
        client.credentials(HTTP_AUTHORIZATION=f"Bearer {token}")
        self.client = client

    def test_graphql_accepts_bearer_posts_from_clients_that_enforce_csrf(self):
        from django.test import Client

        token = RefreshToken.for_user(self.user).access_token
        strict_client = Client(enforce_csrf_checks=True)
        response = strict_client.post(
            "/graphql/",
            data=json.dumps({"query": "{ cooperatives { name } }"}),
            content_type="application/json",
            HTTP_AUTHORIZATION=f"Bearer {token}",
        )
        self.assertEqual(response.status_code, 200, response.content)
        self.assertNotIn("errors", response.json())

    def test_graphql_requires_authentication(self):
        anonymous = APIClient()
        response = anonymous.post(
            "/graphql/", {"query": "{ cooperatives { name } }"}, format="json"
        )
        body = response.json()
        self.assertIsNone(body.get("data"))
        self.assertIn("Authentication required", body["errors"][0]["message"])

    def test_graphql_nested_cooperative_graph_without_n_plus_one(self):
        auditor = StakeholderUser.objects.create_user(
            username="graphql-auditor",
            password="secure-test-password",
            governorate="Sfax",
            role=StakeholderUser.Role.REGIONAL_AUDITOR,
        )
        other_coop = CooperativeUnit.objects.create(
            name="Other governorate coop", governorate="Kebili", daily_quota_limit=100
        )
        nodes = [
            ResourceNodePlot.objects.create(
                coop=self.cooperative,
                owner=self.user,
                node_code=f"SFAX-NODE-{index}",
                crop_or_sector_type="OLIVE_OIL",
            )
            for index in range(3)
        ]
        ResourceNodePlot.objects.create(
            coop=other_coop, owner=self.user, node_code="KEBILI-NODE-0", crop_or_sector_type="DATES"
        )
        for node in nodes:
            for index in range(12):
                AnomalyAndForecastEvent.objects.create(
                    node=node,
                    anomaly_type=f"HOARDING_{index}",
                    severity=AnomalyAndForecastEvent.Severity.CRITICAL,
                    isolation_forest_score=-0.5,
                )
        for index in range(2):
            execution = AgentLoopExecution.objects.create(
                triggered_by=self.user,
                thread_id=f"graphql-thread-{index}",
                trigger_source="Darja_Voice",
                final_recommendation="ok",
                confidence_score=0.9,
            )
            OnChainZKReceipt.objects.create(
                agent_execution=execution,
                zk_commitment_hash="0x" + f"{index + 1:064x}",
                tx_hash="0x" + f"{index + 101:064x}",
                block_number=index + 1,
                is_verified_on_chain=True,
            )

        self._graphql_login(auditor)
        query = (
            "{ cooperatives { name dailyQuotaLimit "
            "nodes { nodeCode anomalies { anomalyType severity } } "
            "agentTraces { threadId status zkReceipt { txHash isVerifiedOnChain } } } }"
        )
        with CaptureQueriesContext(connection) as captured_queries:
            response = self.client.post("/graphql/", {"query": query}, format="json")
        self.assertEqual(response.status_code, 200, response.content)
        body = response.json()
        self.assertNotIn("errors", body, body)
        cooperatives = body["data"]["cooperatives"]
        # The auditor only sees the cooperatives of their own governorate.
        self.assertEqual([coop["name"] for coop in cooperatives], ["Sfax Olive Cooperative"])
        coop = cooperatives[0]
        self.assertEqual(len(coop["nodes"]), 3)
        for node in coop["nodes"]:
            self.assertEqual(len(node["anomalies"]), 10)  # latest 10 of 12
        self.assertEqual(len(coop["agentTraces"]), 2)
        self.assertTrue(all(t["zkReceipt"]["isVerifiedOnChain"] for t in coop["agentTraces"]))
        sql = [query_["sql"].lower() for query_ in captured_queries]
        # Constant number of queries per level, whatever the number of nodes/traces.
        self.assertEqual(sum("resourcenodeplot" in q for q in sql), 1)
        self.assertEqual(sum("anomalyandforecastevent" in q for q in sql), 1)
        self.assertEqual(sum("agentloopexecution" in q for q in sql), 1)

    def test_graphql_hides_audit_fields_from_coop_members(self):
        ResourceNodePlot.objects.create(
            coop=self.cooperative, owner=self.user, node_code="SFAX-NODE-X", crop_or_sector_type="DATES"
        )
        self._graphql_login(self.user)  # COOP_MEMBER
        response = self.client.post(
            "/graphql/",
            {"query": "{ cooperatives { name nodes { nodeCode anomalies { severity } } } }"},
            format="json",
        )
        body = response.json()
        self.assertTrue(
            any("REGIONAL_AUDITOR" in error["message"] for error in body["errors"]), body
        )

    def test_price_alert_and_traceability_hash(self):
        lot = AgriculturalLot.objects.create(
            lot_code="GAF-DATES-2026-001",
            product=AgriculturalLot.Product.DATES,
            cooperative=self.cooperative,
            created_by=self.user,
            origin_governorate="Gafsa",
            harvest_year=2026,
            quantity="250.000",
            unit=AgriculturalLot.Unit.KILOGRAM,
        )
        price = MarketPriceObservation.objects.create(
            lot=lot,
            market_name="Sfax wholesale market",
            price_per_unit="18.000",
            reference_price_per_unit="10.000",
            source="Cooperative survey",
            created_by=self.user,
        )
        self.assertTrue(price.price_alert)
        self.assertEqual(price.deviation_percent, 80.0)

        event = TraceabilityEvent.objects.create(
            lot=lot,
            event_type=TraceabilityEvent.EventType.EXPORT,
            location="Port of Sfax",
            created_by=self.user,
        )
        self.assertEqual(len(event.evidence_hash), 64)


class DarjaDialectParserSkillTests(SimpleTestCase):
    def _skill(self, *answers):
        queue = list(answers)
        return DarjaDialectParserSkill(ScriptedChatModel(handler=lambda m: AIMessage(queue.pop(0))))

    def test_valid_json_becomes_a_validated_intent(self):
        skill = self._skill('```json\n' + json.dumps(SFAX_INTENT) + '\n```')
        result = skill.execute("Ya khouya fi Sfax zit ghali barcha, nbi3 6 tonnes")
        self.assertEqual(result["governorate"], "Sfax")
        self.assertEqual(result["product"], "olive oil")
        self.assertEqual(result["requested_quantity"], 6000.0)
        self.assertEqual(result["urgency"], "URGENT")

    def test_model_can_repair_its_own_invalid_answer(self):
        bad = json.dumps(dict(SFAX_INTENT, governorate="Atlantis"))
        skill = self._skill(bad, json.dumps(SFAX_INTENT))
        self.assertEqual(skill.execute("zit fi Sfax")["governorate"], "Sfax")

    def test_two_invalid_answers_raise(self):
        skill = self._skill("pas du json", json.dumps(dict(SFAX_INTENT, requested_quantity=-5)))
        with self.assertRaises(ValueError):
            skill.execute("zit fi Sfax")

    def test_quantity_is_never_invented_and_empty_text_is_rejected(self):
        no_quantity = json.dumps(dict(SFAX_INTENT, requested_quantity=None))
        self.assertIsNone(self._skill(no_quantity).execute("Salem Sfax")["requested_quantity"])
        with self.assertRaises(ValueError):
            self._skill().execute("   ")


class SpeculativeHoardingDetectorSkillTests(SimpleTestCase):
    NORMAL = dict(stock_level_pct=58.0, storage_temp_c=26.0, dispatch_rate=120.0, weight_change_pct=0.0,
                  current_price=18.0, reference_price=18.0, prior_stock_values=[57, 58, 59, 58])

    def test_normal_operating_envelope(self):
        result = SpeculativeHoardingDetectorSkill().execute(**self.NORMAL)
        self.assertFalse(result["hoarding_risk"])
        self.assertEqual(result["severity"], "LOW")

    def test_price_spike_with_tight_supply_is_hoarding(self):
        result = SpeculativeHoardingDetectorSkill().execute(
            **{**self.NORMAL, "stock_level_pct": 27.0, "weight_change_pct": -14.0, "current_price": 24.5}
        )
        self.assertTrue(result["hoarding_risk"])
        self.assertEqual(result["severity"], "CRITICAL")
        self.assertGreaterEqual(result["price_spike_pct"], 20.0)

    def test_price_spike_alone_is_not_hoarding(self):
        result = SpeculativeHoardingDetectorSkill().execute(**{**self.NORMAL, "current_price": 24.0})
        self.assertTrue(result["price_spike"])
        self.assertFalse(result["hoarding_risk"])
        self.assertEqual(result["severity"], "MEDIUM")

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            SpeculativeHoardingDetectorSkill().execute(**{**self.NORMAL, "current_price": float("nan")})
        with self.assertRaises(ValueError):
            SpeculativeHoardingDetectorSkill().execute(**{**self.NORMAL, "reference_price": 0})


class ZKOriginAndQualityCertifierSkillTests(SimpleTestCase):
    def test_quality_failure_blocks_the_certificate(self):
        with self.assertRaises(ValueError):
            ZKOriginAndQualityCertifierSkill().prove(
                thread_id="t", product="olive oil", approved_units=10.0, max_quota=20.0,
                measurements_passed=False,
            )

    def test_breach_cannot_be_proven(self):
        with self.assertRaises(ValueError):
            ZKOriginAndQualityCertifierSkill().prove(
                thread_id="t", product="olive oil", approved_units=30.0, max_quota=20.0,
                measurements_passed=True,
            )

    def test_settlement_without_anchoring_is_not_reported_on_chain(self):
        skill = ZKOriginAndQualityCertifierSkill()
        attestation = skill.prove(thread_id="t", product="olive oil", approved_units=10.0,
                                  max_quota=20.0, measurements_passed=True)
        with patch.dict("os.environ", {"ANCHOR_SETTLEMENTS": "false"}):
            receipt = skill.settle(attestation=attestation, node_code="N", governorate="Sfax", thread_id="t",
                                   product="olive oil", approved_units=10.0, max_quota=20.0,
                                   payout_address="", payout_amount_tnd=100.0)
        self.assertFalse(receipt["is_verified_on_chain"])
        self.assertIsNone(receipt["tx_hash"])
        self.assertTrue(receipt["proof_verified_off_chain"])

    def test_anchoring_passes_the_proof_digest_and_pays_the_producer(self):
        skill = ZKOriginAndQualityCertifierSkill()
        attestation = skill.prove(thread_id="t", product="olive oil", approved_units=10.0,
                                  max_quota=20.0, measurements_passed=True)
        chain = {"tx_hash": "0x" + "1" * 64, "block_number": 3, "chain_id": 31337,
                 "submitted_on_chain": True, "is_verified_on_chain": True}
        payout = {"payout_tx_hash": "0x" + "2" * 64}
        with patch.dict("os.environ", {"ANCHOR_SETTLEMENTS": "true", "CONTRACT_ADDRESS": "0x" + "5" * 40}), \
                patch("contracts.ledger_client.anchor_quota_settlement", return_value=chain) as anchor, \
                patch("contracts.ledger_client.release_producer_payout", return_value=payout) as pay:
            receipt = skill.settle(attestation=attestation, node_code="N", governorate="Sfax", thread_id="t",
                                   product="olive oil", approved_units=10.0, max_quota=20.0,
                                   payout_address="0x" + "6" * 40, payout_amount_tnd=100.0)
        self.assertEqual(anchor.call_args.kwargs["commitment_hash"], proof_digest(anchor.call_args.kwargs["range_proof"]))
        pay.assert_called_once()
        self.assertEqual(receipt["payout_status"], "PAID_IN_LOCAL_TEST_ETH")
        self.assertTrue(receipt["is_verified_on_chain"])


class AgentGraphTests(SimpleTestCase):
    """The LangGraph loop with a scripted LLM, the real MCP tool functions and the real gate."""

    def setUp(self):
        env = patch.dict("os.environ", {"ANCHOR_SETTLEMENTS": "false"})
        env.start()
        self.addCleanup(env.stop)

    def _run(self, thread_id, llm=None, **kwargs):
        runtime = local_runtime(llm or scripted_llm(SFAX_INTENT))
        return run_agent(agent_input(thread_id, **kwargs), runtime=runtime), runtime

    def test_llm_drives_the_mcp_tools_and_gate_self_corrects_an_over_quota_request(self):
        result, runtime = self._run("graph-001")
        self.assertTrue(result["pending_human_review"])
        trace = result["trace"]
        self.assertIn("MCP-resource::export-policy", trace)
        self.assertIn("Plan-and-Solve", trace)
        self.assertIn("Gate:quota-self-correction", trace)  # 6000 kg > Sfax olive-oil cap of 5000
        self.assertEqual(result["interrupt"]["reasons"]["hoarding_risk"], True)

        approved = resume_agent("graph-001", True, runtime=runtime)
        self.assertEqual(approved["execution_status"], "COMPLETED")
        allocation = approved["tool_results"]["calculate_sovereign_quota_allocation"]
        self.assertEqual(allocation["approved_units"], 5000.0)
        self.assertTrue(allocation["within_quota"])
        self.assertTrue(verify_quota_range_proof(approved["zk_receipt"]["quota_range_proof"]))
        self.assertFalse(approved["zk_receipt"]["is_verified_on_chain"])
        self.assertEqual(approved["final_explanation"], "Note finale simulée.")

    def test_human_rejection_ends_without_receipt(self):
        _, runtime = self._run("graph-002")
        rejected = resume_agent("graph-002", False, runtime=runtime)
        self.assertEqual(rejected["execution_status"], "REJECTED")
        self.assertFalse(rejected.get("zk_receipt"))

    def test_no_human_gate_when_everything_is_clean(self):
        small = dict(SFAX_INTENT, requested_quantity=1000.0)
        result, _ = self._run("graph-003", scripted_llm(small), stock=55.0, price=18.0, reference=18.0)
        self.assertFalse(result["pending_human_review"])
        self.assertEqual(result["execution_status"], "COMPLETED")
        self.assertIn("ZKOriginAndQualityCertifierSkill", result["trace"])

    def test_failed_quality_is_a_hard_block_that_no_human_can_override(self):
        small = dict(SFAX_INTENT, requested_quantity=1000.0)
        result, _ = self._run("graph-004", scripted_llm(small), stock=55.0, price=18.0, reference=18.0, acidity=1.4)
        self.assertEqual(result["execution_status"], "REJECTED")
        self.assertIn("quality_failed", result["blocked_by_policy"])
        self.assertFalse(result.get("zk_receipt"))

    def test_model_that_never_calls_tools_is_blocked_after_the_gate_retries(self):
        result, _ = self._run("graph-005", scripted_llm(SFAX_INTENT, call_tools=False))
        self.assertEqual(result["execution_status"], "REJECTED")
        self.assertIn("incomplete_analysis", result["blocked_by_policy"])
        self.assertEqual(result["trace"].count("Gate:missing-tools"), 2)

    def test_missing_quantity_everywhere_is_an_error(self):
        llm = scripted_llm(dict(SFAX_INTENT, requested_quantity=None))
        with self.assertRaises(ValueError):
            self._run("graph-006", llm)

    def test_intent_falls_back_to_the_node_when_the_message_is_silent(self):
        llm = scripted_llm(dict(SFAX_INTENT, governorate=None, product=None, requested_quantity=None))
        result, _ = self._run("graph-007", llm, quantity=800.0, stock=55.0, price=18.0, reference=18.0)
        self.assertEqual(result["intent"]["governorate"], "Sfax")
        self.assertEqual(result["intent"]["requested_quantity"], 800.0)


class FairMarginPriceStabilizerSkillTests(SimpleTestCase):
    def test_floor_price_is_cost_plus_target_margin(self):
        out = FairMarginPriceStabilizerSkill().execute(
            wholesale_price=18.0, farmgate_price=7.0, production_cost=8.0, target_margin_pct=15.0
        )
        self.assertEqual(out["skill"], "FairMarginPriceStabilizerSkill")
        self.assertEqual(out["recommended_farmgate_price"], 9.2)
        self.assertEqual(out["farmer_share_pct"], round(9.2 / 18.0 * 100, 2))
        self.assertTrue(out["floor_is_affordable"])

    def test_recommended_price_never_exceeds_the_wholesale_price(self):
        out = FairMarginPriceStabilizerSkill().execute(
            wholesale_price=9.0, farmgate_price=8.0, production_cost=8.0, target_margin_pct=15.0
        )
        self.assertEqual(out["recommended_farmgate_price"], 9.0)
        self.assertFalse(out["floor_is_affordable"])

    def test_invalid_inputs_are_rejected_not_defaulted(self):
        skill = FairMarginPriceStabilizerSkill()
        with self.assertRaises(ValueError):
            skill.execute(wholesale_price=float("nan"), farmgate_price=1.0, production_cost=1.0)
        with self.assertRaises(ValueError):
            skill.execute(wholesale_price=10.0, farmgate_price=1.0, production_cost=0.0)
        with self.assertRaises(ValueError):
            skill.execute(wholesale_price=10.0, farmgate_price=1.0, production_cost=5.0, target_margin_pct=150.0)

    def test_the_mcp_tool_delegates_to_the_skill_single_implementation(self):
        from mcp_server import tunisovereign_mcp as mcp_tools

        args = dict(wholesale_price=18.0, farmgate_price=10.0, production_cost=8.0, target_margin_pct=15.0)
        self.assertEqual(mcp_tools.stabilize_fair_margin(**args), FairMarginPriceStabilizerSkill().execute(**args))


class CheckpointerPolicyTests(SimpleTestCase):
    def test_memory_checkpointer_is_refused_outside_tests(self):
        from agent import graph as agent_graph

        with patch.object(agent_graph.sys, "argv", ["manage.py", "runserver"]), patch.dict(
            "os.environ", {"POSTGRES_HOST": "", "LANGGRAPH_ALLOW_MEMORY_CHECKPOINTER": ""}
        ):
            with self.assertRaisesRegex(RuntimeError, "PostgreSQL checkpointing is required"):
                asyncio.run(agent_graph._ainvoke({"x": 1}, "t-1", local_runtime(scripted_llm(SFAX_INTENT))))


class ExternalSignalDecisionTests(TestCase):
    """Open-Meteo signals (n8n) take part in the agent's decision, not just storage."""

    def setUp(self):
        env = patch.dict("os.environ", {"ANCHOR_SETTLEMENTS": "false"})
        env.start()
        self.addCleanup(env.stop)

    def _signal(self, temperature, age=timedelta(0)):
        from .models import ExternalSignal

        signal = ExternalSignal.objects.create(
            source="open-meteo", governorate="Sfax",
            payload_json={"temperature_2m_max": [temperature], "et0_fao_evapotranspiration": [6.1],
                          "precipitation_sum": [0.0]},
        )
        ExternalSignal.objects.filter(pk=signal.pk).update(received_at=timezone.now() - age)

    def test_latest_signal_is_read_for_the_governorate(self):
        from .agent_service import latest_external_signal

        self._signal(41.5)
        found = latest_external_signal("Sfax")
        self.assertEqual(found["temperature_2m_max"], 41.5)
        self.assertEqual(found["et0_fao_evapotranspiration_mm"], 6.1)
        self.assertIsNone(latest_external_signal("Kebili"))

    def test_stale_signal_is_ignored(self):
        from .agent_service import latest_external_signal

        self._signal(41.5, age=timedelta(hours=72))
        self.assertIsNone(latest_external_signal("Sfax"))

    def _run(self, thread_id, external):
        small = dict(SFAX_INTENT, requested_quantity=1000.0)
        payload = agent_input(thread_id, stock=55.0, price=18.0, reference=18.0)
        if external:
            payload["external"] = external
        return run_agent(payload, runtime=local_runtime(scripted_llm(small)))

    def test_heat_alert_forces_a_human_review(self):
        result = self._run("ext-001", {"source": "open-meteo", "temperature_2m_max": 41.0})
        self.assertTrue(result["pending_human_review"])
        self.assertTrue(result["interrupt"]["reasons"]["heat_alert"])
        self.assertIn("ExternalSignal::open-meteo", result["trace"])

    def test_heat_threshold_is_configurable(self):
        with patch.dict("os.environ", {"HEAT_ALERT_C": "45"}):
            result = self._run("ext-004", {"source": "open-meteo", "temperature_2m_max": 41.0})
        self.assertEqual(result["execution_status"], "COMPLETED")

    def test_mild_weather_or_no_signal_does_not_block_a_clean_lot(self):
        mild = self._run("ext-002", {"source": "open-meteo", "temperature_2m_max": 29.0})
        self.assertEqual(mild["execution_status"], "COMPLETED")
        none = self._run("ext-003", None)
        self.assertEqual(none["execution_status"], "COMPLETED")


class AnomalyEventAndBoundaryTests(TestCase):
    def _record(self, **overrides):
        values = dict(
            node_code="MAHDIA-OIL-WH-01",
            governorate="Mahdia",
            metric_type="STOCK",
            product="OLIVE_OIL",
            value=20.0,
            storage_temp_c=38.0,
            dispatch_rate=200.0,
            source_timestamp=timezone.now(),
            signature_hmac="a" * 64,
        )
        values.update(overrides)
        return TelemetryIngestRecord.objects.create(**values)

    def test_flagged_reading_creates_an_anomaly_and_forecast_event(self):
        with patch("backend.tunisovereign_core.signals.notify_n8n") as notify:
            record = self._record()
        record.refresh_from_db()
        self.assertTrue(record.is_anomaly)
        event = AnomalyAndForecastEvent.objects.get()
        self.assertEqual(event.node.node_code, "MAHDIA-OIL-WH-01")
        self.assertEqual(event.node.coop.governorate, "Mahdia")
        self.assertEqual(event.severity, AnomalyAndForecastEvent.Severity.CRITICAL)
        self.assertEqual(event.anomaly_type, "HOARDING_STOCK_DROP")
        self.assertGreater(event.isolation_forest_score, 0.0)
        notify.assert_called_once()
        self.assertEqual(notify.call_args.args[0], "critical_anomaly")
        self.assertEqual(notify.call_args.args[1]["node_code"], "MAHDIA-OIL-WH-01")

    def test_normal_reading_creates_no_event_and_no_alert(self):
        with patch("backend.tunisovereign_core.signals.notify_n8n") as notify:
            self._record(value=58.0, storage_temp_c=26.0, dispatch_rate=120.0)
        self.assertEqual(AnomalyAndForecastEvent.objects.count(), 0)
        notify.assert_not_called()

    def test_existing_node_is_reused(self):
        owner = StakeholderUser.objects.create_user(username="owner", password="x" * 12)
        coop = CooperativeUnit.objects.create(name="Mahdia coop", governorate="Mahdia", daily_quota_limit=10)
        node = ResourceNodePlot.objects.create(
            coop=coop, owner=owner, node_code="MAHDIA-OIL-WH-01", crop_or_sector_type="OLIVE_OIL"
        )
        with patch("backend.tunisovereign_core.signals.notify_n8n"):
            self._record()
        self.assertEqual(ResourceNodePlot.objects.count(), 1)
        self.assertEqual(AnomalyAndForecastEvent.objects.get().node_id, node.pk)

    def test_anchored_receipt_is_escalated_to_n8n(self):
        user = StakeholderUser.objects.create_user(
            username="auditor-notify", password="x" * 12, governorate="Sfax"
        )
        execution = AgentLoopExecution.objects.create(
            triggered_by=user, thread_id="notify-1", trigger_source="TEST",
            final_recommendation="ok", confidence_score=0.5,
        )
        with patch("backend.tunisovereign_core.signals.notify_n8n") as notify:
            OnChainZKReceipt.objects.create(
                agent_execution=execution,
                zk_commitment_hash="0x" + "1" * 64,
                tx_hash="0x" + "2" * 64,
                block_number=7,
                is_verified_on_chain=True,
            )
        notify.assert_called_once()
        self.assertEqual(notify.call_args.args[0], "zk_receipt_anchored")
        self.assertEqual(notify.call_args.args[1]["tx_hash"], "0x" + "2" * 64)

    def test_receipt_without_tx_hash_is_not_escalated(self):
        execution = AgentLoopExecution.objects.create(
            thread_id="notify-2", trigger_source="TEST", final_recommendation="ok", confidence_score=0.5,
        )
        with patch("backend.tunisovereign_core.signals.notify_n8n") as notify:
            OnChainZKReceipt.objects.create(
                agent_execution=execution, zk_commitment_hash="0x" + "3" * 64
            )
        notify.assert_not_called()

    def test_external_signal_requires_the_n8n_shared_secret(self):
        client = APIClient()
        payload = {"source": "open-meteo", "governorate": "Sfax", "payload": {"et0": [4.1]}}
        with override_settings(N8N_SHARED_SECRET=""):
            self.assertEqual(
                client.post("/api/v1/external-signals/", payload, format="json").status_code, 403
            )
        with override_settings(N8N_SHARED_SECRET="s3cret"):
            wrong = client.post(
                "/api/v1/external-signals/", payload, format="json", HTTP_X_N8N_SECRET="nope"
            )
            ok = client.post(
                "/api/v1/external-signals/", payload, format="json", HTTP_X_N8N_SECRET="s3cret"
            )
        self.assertEqual(wrong.status_code, 403)
        self.assertEqual(ok.status_code, 201, ok.content)
        self.assertEqual(ExternalSignal.objects.get().payload_json, {"et0": [4.1]})


class N8NOutboundTests(SimpleTestCase):
    def test_disabled_without_webhook_url(self):
        with patch.dict("os.environ", {"N8N_ALERT_WEBHOOK_URL": ""}):
            self.assertFalse(notify_n8n("critical_anomaly", {"node_code": "X"}))

    def test_posts_signed_json_to_the_webhook_in_a_background_thread(self):
        env = {"N8N_ALERT_WEBHOOK_URL": "http://n8n.test/webhook/x", "N8N_SHARED_SECRET": "k"}
        with patch.dict("os.environ", env), patch(
            "backend.tunisovereign_core.n8n_outbound.threading.Thread"
        ) as thread:
            self.assertTrue(notify_n8n("critical_anomaly", {"node_code": "X"}))
        thread.return_value.start.assert_called_once()
        url, body, secret = thread.call_args.kwargs["args"]
        self.assertEqual(url, "http://n8n.test/webhook/x")
        self.assertEqual(json.loads(body), {"event": "critical_anomaly", "node_code": "X"})
        self.assertEqual(secret, "k")


class LedgerContractSourceTests(SimpleTestCase):
    """Static checks (no chain needed): the contract enforces the quota on request."""

    def test_enforcement_entry_point_rejects_quota_breach(self):
        source = (Path(__file__).resolve().parents[2] / "contracts" / "TuniSovereignLedger.sol").read_text()
        self.assertIn("function anchorQuotaSettlement", source)
        self.assertIn("require(allocatedUnits <= maxQuotaUnits", source)
        # The privacy-preserving entry point is still available.
        self.assertIn("function anchorCommitment", source)

    def test_quota_enforcement_is_on_by_default(self):
        client_source = (Path(__file__).resolve().parents[2] / "contracts" / "ledger_client.py").read_text()
        self.assertIn('os.getenv("ONCHAIN_QUOTA_ENFORCEMENT", "true")', client_source)


class WebSocketStreamTests(TransactionTestCase):
    async def test_websocket_requires_a_valid_jwt(self):
        communicator = WebsocketCommunicator(TelemetryConsumer.as_asgi(), "/ws/telemetry/")
        connected, _ = await communicator.connect()
        self.assertFalse(connected)

    async def test_member_receives_events_of_their_governorate(self):
        user = await sync_to_async(StakeholderUser.objects.create_user)(
            username="ws-farmer", password="x" * 12, governorate="Sfax"
        )
        token = str(RefreshToken.for_user(user).access_token)
        communicator = WebsocketCommunicator(
            TelemetryConsumer.as_asgi(), f"/ws/telemetry/?token={token}"
        )
        connected, _ = await communicator.connect()
        self.assertTrue(connected)
        self.assertEqual((await communicator.receive_json_from())["event"], "connected")

        await get_channel_layer().group_send(
            governorate_group("Sfax"),
            {"type": "tunisovereign.event", "event": "anomaly", "payload": {"node_code": "N1"}},
        )
        message = await communicator.receive_json_from()
        self.assertEqual(message, {"event": "anomaly", "payload": {"node_code": "N1"}})
        await communicator.disconnect()
