"""gRPC telemetry ingestion & urgent audit server (proto3 + grpcio).
Implements TelemetryIngestService from protos/tunisovereign.proto."""
import os
import sys
import time
from concurrent import futures

import grpc
from dotenv import load_dotenv

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(ROOT_DIR, ".env"))
sys.path.append(ROOT_DIR)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import tunisovereign_pb2
import tunisovereign_pb2_grpc
from grpc_service.telemetry_persistence import (
    DuplicateTelemetryPacket,
    persist_verified_telemetry,
)
from grpc_service.telemetry_security import (
    get_telemetry_hmac_secret,
    verify_telemetry_signature,
)

LOW_STOCK_TRIGGER_PCT = 35.0
# The agent calls an LLM and can take many seconds: it runs off the ingestion path.
_AGENT_POOL = futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="agent")


def _django():
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "tunisovereign_project.settings")
    import django
    from django.apps import apps

    if not apps.ready:
        django.setup()


def _run_agent(node_code: str, reason: str, thread_id: str):
    """Run and persist the agent for a node. Returns the execution result, or None when the node
    has no registered commercial prices (the anomaly itself is already recorded by the signal)."""
    _django()
    from backend.tunisovereign_core import agent_service

    commercial = agent_service.commercial_from_lot(node_code)
    if commercial is None:
        print(f"[agent] {node_code}: no AgriculturalLot with prices registered, run skipped.")
        return None
    try:
        _, result = agent_service.run_and_persist(
            user=None, thread_id=thread_id, node_code=node_code, text=reason,
            commercial=commercial, trigger_source="gRPC_ANOMALY",
        )
        return result
    except Exception as exc:  # background job: log, never kill the server
        print(f"[agent] {node_code}: run failed: {type(exc).__name__}: {exc}")
        return None


class TelemetryIngestServicer(tunisovereign_pb2_grpc.TelemetryIngestServiceServicer):
    def StreamTelemetry(self, request_iterator, context):
        accepted = 0
        thread_id = ""
        alerted_nodes: set[str] = set()
        try:
            secret_key = get_telemetry_hmac_secret()
        except RuntimeError as exc:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc))

        for packet in request_iterator:
            if not verify_telemetry_signature(
                node_code=packet.node_code,
                governorate=packet.governorate,
                metric_type=packet.metric_type,
                value=packet.value,
                storage_temp_c=packet.storage_temp_c,
                dispatch_rate=packet.dispatch_rate,
                iso_timestamp=packet.iso_timestamp,
                signature_hmac=packet.signature_hmac,
                secret_key=secret_key,
                warehouse_weight_kg=packet.warehouse_weight_kg,
                acidity_pct=packet.acidity_pct,
                humidity_pct=packet.humidity_pct,
                wholesale_price_tnd=packet.wholesale_price_tnd,
                product=packet.product,
                observed_at=packet.observed_at,
            ):
                context.abort(
                    grpc.StatusCode.UNAUTHENTICATED,
                    "Telemetry HMAC is invalid or its timestamp is stale.",
                )
            try:
                persist_verified_telemetry(packet)
            except DuplicateTelemetryPacket:
                context.abort(grpc.StatusCode.ALREADY_EXISTS, "Telemetry packet has already been ingested.")
            accepted += 1
            if (
                packet.metric_type in ("STOCK", "MOISTURE")
                and packet.value < LOW_STOCK_TRIGGER_PCT
                and packet.node_code not in alerted_nodes
            ):
                alerted_nodes.add(packet.node_code)
                thread_id = f"grpc-{packet.node_code}-{int(time.time())}"
                _AGENT_POOL.submit(
                    _run_agent, packet.node_code,
                    f"Alerte automatique gRPC ({packet.governorate}) : stock tombé à {packet.value:.1f}%, "
                    f"prix de gros {packet.wholesale_price_tnd:.2f} TND. Vérifier la spéculation.",
                    thread_id,
                )
        return tunisovereign_pb2.IngestAck(
            accepted_count=accepted,
            anomaly_triggered=bool(alerted_nodes),
            agent_thread_id=thread_id,
        )

    def TriggerUrgentAudit(self, request, context):
        """Run the agent now on the node's latest persisted telemetry and report the outcome."""
        _django()
        from backend.tunisovereign_core import agent_service

        try:
            agent_service.build_node_snapshot(request.node_code)
        except agent_service.NodeNotFound as exc:
            context.abort(grpc.StatusCode.NOT_FOUND, str(exc))
        if agent_service.commercial_from_lot(request.node_code) is None:
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                f"Register an AgriculturalLot '{request.node_code}' with production cost and farm-gate price first.",
            )
        result = _run_agent(
            request.node_code, request.reason, f"grpc-urgent-{request.node_code}-{int(time.time())}"
        )
        if result is None:
            context.abort(grpc.StatusCode.INTERNAL, "The agent run failed; see server logs.")
        receipt = result.get("zk_receipt") or {}
        if result.get("pending_human_review"):
            audit_status = "PENDING_HUMAN_REVIEW"
        elif receipt.get("is_verified_on_chain"):
            audit_status = "COMMITMENT_ANCHORED_ON_CHAIN"
        elif receipt:
            audit_status = "PROOF_VERIFIED_NOT_ANCHORED"
        else:
            audit_status = result.get("execution_status", "REJECTED")
        return tunisovereign_pb2.AuditResponse(status=audit_status, tx_hash=receipt.get("tx_hash") or "")


def serve(port: int = 50051):
    get_telemetry_hmac_secret()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
    tunisovereign_pb2_grpc.add_TelemetryIngestServiceServicer_to_server(TelemetryIngestServicer(), server)
    if not server.add_insecure_port(f"[::]:{port}"):
        raise RuntimeError(f"Could not bind gRPC server to port {port}.")
    print(f"[SoukElFallah-FairTrade gRPC Server] Listening on port {port}.")
    server.start()
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        server.stop(0)


if __name__ == "__main__":
    serve()
