from types import SimpleNamespace
from typing import List, Optional

import strawberry
from asgiref.sync import sync_to_async
from strawberry.dataloader import DataLoader
from strawberry.types import Info

from django.db.models import F, Window
from django.db.models.functions import RowNumber
from rest_framework_simplejwt.authentication import JWTAuthentication
from strawberry.permission import BasePermission
from strawberry.scalars import JSON

from .models import (
    AgentLoopExecution,
    AgriculturalLot,
    AnomalyAndForecastEvent,
    CooperativeUnit,
    MarketPriceObservation,
    ResourceNodePlot,
    StakeholderUser,
    TraceabilityEvent,
)

ANOMALIES_PER_NODE = 10
TRACES_PER_GOVERNORATE = 10
AUDITOR_ROLES = (
    StakeholderUser.Role.REGIONAL_AUDITOR,
    StakeholderUser.Role.NATIONAL_ADMIN,
    StakeholderUser.Role.AGENT_SERVICE,
)


# ---------------------------------------------------------------------------
# Authentication / RBAC (same JWT and roles as the REST API)
# ---------------------------------------------------------------------------
class IsAuthenticated(BasePermission):
    message = "Authentication required: send 'Authorization: Bearer <JWT access token>'."

    def has_permission(self, source, info: Info, **kwargs) -> bool:
        return info.context.user is not None


class IsAuditor(BasePermission):
    message = "REGIONAL_AUDITOR, NATIONAL_ADMIN or AGENT_SERVICE role required."

    def has_permission(self, source, info: Info, **kwargs) -> bool:
        user = info.context.user
        return user is not None and user.role in AUDITOR_ROLES


@strawberry.type
class MarketPriceType:
    market_name: str
    observed_at: str
    price_per_unit: str
    reference_price_per_unit: str
    deviation_percent: float
    price_alert: bool


@strawberry.type
class TraceabilityEventType:
    event_type: str
    occurred_at: str
    location: str
    evidence_hash: str


async def _load_market_prices(lot_codes: list[str]) -> list[list[MarketPriceType]]:
    def load():
        grouped = {lot_code: [] for lot_code in lot_codes}
        prices = MarketPriceObservation.objects.filter(
            lot__lot_code__in=lot_codes
        ).select_related("lot").order_by("observed_at", "id")
        for price in prices:
            grouped[price.lot.lot_code].append(
                MarketPriceType(
                    market_name=price.market_name,
                    observed_at=price.observed_at.isoformat(),
                    price_per_unit=str(price.price_per_unit),
                    reference_price_per_unit=str(price.reference_price_per_unit),
                    deviation_percent=price.deviation_percent,
                    price_alert=price.price_alert,
                )
            )
        return [grouped[lot_code] for lot_code in lot_codes]

    return await sync_to_async(load)()


async def _load_traceability_events(
    lot_codes: list[str],
) -> list[list[TraceabilityEventType]]:
    def load():
        grouped = {lot_code: [] for lot_code in lot_codes}
        events = TraceabilityEvent.objects.filter(
            lot__lot_code__in=lot_codes
        ).select_related("lot").order_by("occurred_at", "id")
        for event in events:
            grouped[event.lot.lot_code].append(
                TraceabilityEventType(
                    event_type=event.event_type,
                    occurred_at=event.occurred_at.isoformat(),
                    location=event.location,
                    evidence_hash=event.evidence_hash,
                )
            )
        return [grouped[lot_code] for lot_code in lot_codes]

    return await sync_to_async(load)()


@strawberry.type
class ZKReceiptType:
    zk_commitment_hash: str
    tx_hash: Optional[str]
    block_number: Optional[int]
    network_name: str
    is_verified_on_chain: bool
    payout_tx_hash: Optional[str]


@strawberry.type
class AgentTraceType:
    thread_id: str
    trigger_source: str
    status: str
    skills_executed: JSON
    mcp_tools_invoked: JSON
    final_recommendation: str
    confidence_score: float
    created_at: str
    zk_receipt: Optional[ZKReceiptType]


@strawberry.type
class AnomalyType:
    anomaly_type: str
    severity: str
    isolation_forest_score: float
    forecasted_deficit_24h: float
    detected_at: str


async def _load_nodes_by_coop(coop_ids: list) -> list[list["NodeType"]]:
    def load():
        grouped = {coop_id: [] for coop_id in coop_ids}
        for node in ResourceNodePlot.objects.filter(coop_id__in=coop_ids).order_by("node_code"):
            grouped[node.coop_id].append(
                NodeType(
                    id=node.id,
                    node_code=node.node_code,
                    crop_or_sector_type=node.crop_or_sector_type,
                    allocated_share_pct=node.allocated_share_pct,
                    is_valve_or_dispatch_active=node.is_valve_or_dispatch_active,
                )
            )
        return [grouped[coop_id] for coop_id in coop_ids]

    return await sync_to_async(load)()


async def _load_latest_anomalies(node_ids: list[int]) -> list[list[AnomalyType]]:
    """One query for all nodes: ROW_NUMBER() per node keeps the latest 10."""

    def load():
        grouped = {node_id: [] for node_id in node_ids}
        events = (
            AnomalyAndForecastEvent.objects.filter(node_id__in=node_ids)
            .annotate(
                rn=Window(
                    expression=RowNumber(),
                    partition_by=[F("node_id")],
                    order_by=[F("detected_at").desc(), F("id").desc()],
                )
            )
            .filter(rn__lte=ANOMALIES_PER_NODE)
            .order_by("node_id", "-detected_at", "-id")
        )
        for event in events:
            grouped[event.node_id].append(
                AnomalyType(
                    anomaly_type=event.anomaly_type,
                    severity=event.severity,
                    isolation_forest_score=event.isolation_forest_score,
                    forecasted_deficit_24h=event.forecasted_deficit_24h,
                    detected_at=event.detected_at.isoformat(),
                )
            )
        return [grouped[node_id] for node_id in node_ids]

    return await sync_to_async(load)()


async def _load_agent_traces(governorates: list[str]) -> list[list[AgentTraceType]]:
    """Latest agent executions (with their ZK receipt) per governorate, in one query.

    AgentLoopExecution has no FK to a cooperative: a trace belongs to a
    cooperative through the governorate of the user who triggered it.
    """

    def load():
        grouped = {gov: [] for gov in governorates}
        executions = (
            AgentLoopExecution.objects.filter(triggered_by__governorate__in=governorates)
            .select_related("triggered_by", "zk_receipt")
            .annotate(
                rn=Window(
                    expression=RowNumber(),
                    partition_by=[F("triggered_by__governorate")],
                    order_by=[F("created_at").desc(), F("id").desc()],
                )
            )
            .filter(rn__lte=TRACES_PER_GOVERNORATE)
            .order_by("-created_at", "-id")
        )
        for execution in executions:
            receipt = getattr(execution, "zk_receipt", None)
            grouped[execution.triggered_by.governorate].append(
                AgentTraceType(
                    thread_id=execution.thread_id,
                    trigger_source=execution.trigger_source,
                    status=execution.status,
                    skills_executed=execution.skills_executed,
                    mcp_tools_invoked=execution.mcp_tools_invoked,
                    final_recommendation=execution.final_recommendation,
                    confidence_score=execution.confidence_score,
                    created_at=execution.created_at.isoformat(),
                    zk_receipt=(
                        ZKReceiptType(
                            zk_commitment_hash=receipt.zk_commitment_hash,
                            tx_hash=receipt.tx_hash,
                            block_number=receipt.block_number,
                            network_name=receipt.network_name,
                            is_verified_on_chain=receipt.is_verified_on_chain,
                            payout_tx_hash=receipt.payout_tx_hash,
                        )
                        if receipt
                        else None
                    ),
                )
            )
        return [grouped[gov] for gov in governorates]

    return await sync_to_async(load)()


@strawberry.type
class NodeType:
    id: strawberry.Private[int]
    node_code: str
    crop_or_sector_type: str
    allocated_share_pct: float
    is_valve_or_dispatch_active: bool

    @strawberry.field(permission_classes=[IsAuditor])
    async def anomalies(self, info: Info) -> List[AnomalyType]:
        return await info.context.anomaly_loader.load(self.id)


@strawberry.type
class AgriculturalLotType:
    lot_code: str
    product: str
    origin_governorate: str
    harvest_year: int
    quantity: str
    unit: str
    certification: str

    @strawberry.field
    async def prices(self, info: Info) -> List[MarketPriceType]:
        return await info.context.market_price_loader.load(self.lot_code)

    @strawberry.field
    async def traceability(self, info: Info) -> List[TraceabilityEventType]:
        return await info.context.traceability_loader.load(self.lot_code)


@strawberry.type
class CooperativeType:
    id: strawberry.Private[object]
    name: str
    governorate: str
    track_domain: str
    daily_quota_limit: float
    agricultural_lot_count: int

    @strawberry.field
    async def nodes(self, info: Info) -> List[NodeType]:
        return await info.context.node_loader.load(self.id)

    @strawberry.field(permission_classes=[IsAuditor])
    async def agent_traces(self, info: Info) -> List[AgentTraceType]:
        return await info.context.agent_trace_loader.load(self.governorate)


@strawberry.type
class Query:
    @strawberry.field(permission_classes=[IsAuthenticated])
    async def agricultural_lots(
        self, info: Info, governorate: Optional[str] = None, product: Optional[str] = None
    ) -> List[AgriculturalLotType]:
        user = info.context.user

        def load():
            lots = AgriculturalLot.objects.all()
            if user.role == StakeholderUser.Role.COOP_MEMBER:
                lots = lots.filter(origin_governorate=user.governorate)
            if governorate:
                lots = lots.filter(origin_governorate__iexact=governorate)
            if product:
                lots = lots.filter(product=product)

            return [
                AgriculturalLotType(
                    lot_code=lot.lot_code,
                    product=lot.product,
                    origin_governorate=lot.origin_governorate,
                    harvest_year=lot.harvest_year,
                    quantity=str(lot.quantity),
                    unit=lot.unit,
                    certification=lot.certification,
                )
                for lot in lots
            ]

        return await sync_to_async(load)()

    @strawberry.field(permission_classes=[IsAuthenticated])
    async def cooperatives(
        self, info: Info, governorate: Optional[str] = None
    ) -> List[CooperativeType]:
        user = info.context.user

        def load():
            cooperatives = CooperativeUnit.objects.prefetch_related("agricultural_lots")
            if user.role in (
                StakeholderUser.Role.COOP_MEMBER,
                StakeholderUser.Role.REGIONAL_AUDITOR,
            ):
                cooperatives = cooperatives.filter(governorate=user.governorate)
            if governorate:
                cooperatives = cooperatives.filter(governorate__iexact=governorate)
            return [
                CooperativeType(
                    id=cooperative.id,
                    name=cooperative.name,
                    governorate=cooperative.governorate,
                    track_domain=cooperative.track_domain,
                    daily_quota_limit=cooperative.daily_quota_limit,
                    agricultural_lot_count=cooperative.agricultural_lots.count(),
                )
                for cooperative in cooperatives
            ]

        return await sync_to_async(load)()


schema = strawberry.Schema(query=Query)


def _authenticate(request):
    """Resolve the JWT bearer token to a user (None if absent or invalid)."""
    try:
        result = JWTAuthentication().authenticate(request)
    except Exception:  # InvalidToken / AuthenticationFailed -> anonymous
        return None
    if result is None:
        return None
    user, _token = result
    return user if user.is_active else None


async def create_graphql_context(request, response):
    user = await sync_to_async(_authenticate)(request)
    return SimpleNamespace(
        request=request,
        response=response,
        user=user,
        market_price_loader=DataLoader(_load_market_prices),
        traceability_loader=DataLoader(_load_traceability_events),
        node_loader=DataLoader(_load_nodes_by_coop),
        anomaly_loader=DataLoader(_load_latest_anomalies),
        agent_trace_loader=DataLoader(_load_agent_traces),
    )
