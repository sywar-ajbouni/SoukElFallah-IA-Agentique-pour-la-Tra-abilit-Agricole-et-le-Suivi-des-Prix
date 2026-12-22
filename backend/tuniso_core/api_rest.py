"""
Django 6 REST API Layer (Django REST Framework + SimpleJWT)
Exposes:
- POST /api/auth/register/ and POST /api/auth/login/ (Custom JWT claims: role, governorate, wallet_address)
- GET/POST /api/v1/cooperatives/, /api/v1/telemetry/, /api/v1/anomalies/, /api/v1/zk-receipts/
- POST /api/v1/darja-intent/ (Ingests Tunisian Darja voice transcript or text and triggers LangGraph loop)
"""
import hmac
import json
import os
import time
import uuid
from django.conf import settings
from django.db import IntegrityError, transaction
from django.core.serializers.json import DjangoJSONEncoder
from django.db import close_old_connections
from django.http import StreamingHttpResponse
from rest_framework import mixins, serializers, viewsets, permissions, status
from rest_framework.decorators import action, api_view, parser_classes, permission_classes, renderer_classes
from rest_framework.parsers import FormParser, JSONParser, MultiPartParser
from rest_framework.renderers import BaseRenderer
from rest_framework.response import Response
from rest_framework_simplejwt.serializers import TokenObtainPairSerializer
from rest_framework_simplejwt.views import TokenObtainPairView
from decimal import Decimal

from .models import (
    StakeholderUser,
    CooperativeUnit,
    ResourceNodePlot,
    TelemetryReading,
    AnomalyAndForecastEvent,
    ExternalSignal,
    AgentLoopExecution,
    OnChainZKReceipt,
    AgriculturalLot,
    MarketPriceObservation,
    TraceabilityEvent,
    TelemetryIngestRecord,
)
from . import agent_service
from agent.llm import LLMConfigurationError, transcribe_audio
from mcp_server.tunisovereign_mcp import assess_market_price_stability


# ============================================================================
# 1. Custom SimpleJWT Claims Serializer (Role, Governorate & Wallet Address)
# ============================================================================
class SovereignTokenObtainPairSerializer(TokenObtainPairSerializer):
    @classmethod
    def get_token(cls, user: StakeholderUser):
        token = super().get_token(user)
        token["role"] = user.role
        token["governorate"] = user.governorate
        token["wallet_address"] = user.wallet_address or ""
        token["preferred_dialect"] = user.preferred_dialect
        return token


class SovereignTokenObtainPairView(TokenObtainPairView):
    serializer_class = SovereignTokenObtainPairSerializer


# ============================================================================
# 2. Role-Based Permission Classes
# ============================================================================
class IsCoopMember(permissions.BasePermission):
    def has_permission(self, request, view):
        return bool(request.user and request.user.is_authenticated)


class IsRegionalAuditor(permissions.BasePermission):
    def has_permission(self, request, view):
        return bool(
            request.user
            and request.user.is_authenticated
            and request.user.role in ("REGIONAL_AUDITOR", "NATIONAL_ADMIN", "AGENT_SERVICE")
        )


class IsNationalAdmin(permissions.BasePermission):
    def has_permission(self, request, view):
        return bool(
            request.user
            and request.user.is_authenticated
            and request.user.role == "NATIONAL_ADMIN"
        )


# ============================================================================
# 3. Model Serializers
# ============================================================================
class CooperativeUnitSerializer(serializers.ModelSerializer):
    class Meta:
        model = CooperativeUnit
        fields = "__all__"


class AgriculturalLotSerializer(serializers.ModelSerializer):
    created_by = serializers.PrimaryKeyRelatedField(read_only=True)

    class Meta:
        model = AgriculturalLot
        fields = "__all__"

    def validate(self, attrs):
        product = attrs.get("product", getattr(self.instance, "product", None))
        unit = attrs.get("unit", getattr(self.instance, "unit", None))
        allowed_units = {
            AgriculturalLot.Product.OLIVE_OIL: AgriculturalLot.Unit.LITER,
            AgriculturalLot.Product.DATES: AgriculturalLot.Unit.KILOGRAM,
            AgriculturalLot.Product.CEREALS: AgriculturalLot.Unit.KILOGRAM,
        }
        if product and unit and allowed_units[product] != unit:
            raise serializers.ValidationError({"unit": "Unit must match the selected product."})
        cooperative = attrs.get("cooperative", getattr(self.instance, "cooperative", None))
        request = self.context.get("request")
        if (
            cooperative
            and request
            and request.user.role == StakeholderUser.Role.COOP_MEMBER
            and cooperative.governorate != request.user.governorate
        ):
            raise serializers.ValidationError(
                {"cooperative": "Cooperative must belong to your governorate."}
            )
        return attrs

    def create(self, validated_data):
        validated_data["created_by"] = self.context["request"].user
        return super().create(validated_data)


class MarketPriceObservationSerializer(serializers.ModelSerializer):
    created_by = serializers.PrimaryKeyRelatedField(read_only=True)
    deviation_percent = serializers.FloatField(read_only=True)
    price_alert = serializers.BooleanField(read_only=True)

    class Meta:
        model = MarketPriceObservation
        fields = "__all__"

    def validate_lot(self, lot):
        request = self.context.get("request")
        if (
            request
            and request.user.role == StakeholderUser.Role.COOP_MEMBER
            and lot.origin_governorate != request.user.governorate
        ):
            raise serializers.ValidationError("Lot must belong to your governorate.")
        return lot

    def create(self, validated_data):
        validated_data["created_by"] = self.context["request"].user
        return super().create(validated_data)


class TraceabilityEventSerializer(serializers.ModelSerializer):
    created_by = serializers.PrimaryKeyRelatedField(read_only=True)

    class Meta:
        model = TraceabilityEvent
        fields = "__all__"
        read_only_fields = ("evidence_hash",)

    def validate_lot(self, lot):
        request = self.context.get("request")
        if (
            request
            and request.user.role == StakeholderUser.Role.COOP_MEMBER
            and lot.origin_governorate != request.user.governorate
        ):
            raise serializers.ValidationError("Lot must belong to your governorate.")
        return lot

    def create(self, validated_data):
        validated_data["created_by"] = self.context["request"].user
        return super().create(validated_data)


class ResourceNodePlotSerializer(serializers.ModelSerializer):
    class Meta:
        model = ResourceNodePlot
        fields = "__all__"


class TelemetryReadingSerializer(serializers.ModelSerializer):
    class Meta:
        model = TelemetryReading
        fields = "__all__"


class TelemetryIngestRecordSerializer(serializers.ModelSerializer):
    class Meta:
        model = TelemetryIngestRecord
        fields = (
            "id",
            "node_code",
            "governorate",
            "metric_type",
            "product",
            "value",
            "storage_temp_c",
            "dispatch_rate",
            "warehouse_weight_kg",
            "acidity_pct",
            "humidity_pct",
            "wholesale_price_tnd",
            "source_timestamp",
            "ingested_at",
            "isolation_forest_score",
            "rolling_zscore",
            "is_anomaly",
            "forecasted_stock_24h",
            "forecasted_deficit_24h",
            "forecast_method",
        )
        read_only_fields = fields


class AnomalyAndForecastEventSerializer(serializers.ModelSerializer):
    class Meta:
        model = AnomalyAndForecastEvent
        fields = "__all__"


class OnChainZKReceiptSerializer(serializers.ModelSerializer):
    class Meta:
        model = OnChainZKReceipt
        fields = "__all__"


class AgentLoopExecutionSerializer(serializers.ModelSerializer):
    zk_receipt = OnChainZKReceiptSerializer(read_only=True)

    class Meta:
        model = AgentLoopExecution
        fields = "__all__"


class ServerSentEventsRenderer(BaseRenderer):
    media_type = "text/event-stream"
    format = "sse"
    charset = "utf-8"
    render_style = "text"

    def render(self, data, accepted_media_type=None, renderer_context=None):
        return data


class RegistrationSerializer(serializers.ModelSerializer):
    password = serializers.CharField(write_only=True, min_length=10)

    class Meta:
        model = StakeholderUser
        fields = ("id", "username", "password", "governorate", "wallet_address", "preferred_dialect")

    def create(self, validated_data):
        return StakeholderUser.objects.create_user(**validated_data)


class MarketPriceReviewSerializer(serializers.Serializer):
    product = serializers.ChoiceField(choices=("olive oil", "dates", "cereals"))
    current_price = serializers.DecimalField(
        max_digits=12, decimal_places=3, min_value=Decimal("0.001")
    )
    reference_price = serializers.DecimalField(
        max_digits=12, decimal_places=3, min_value=Decimal("0.001")
    )
    alert_threshold_pct = serializers.DecimalField(
        max_digits=5, decimal_places=2, min_value=Decimal("0.01"), default=Decimal("20.0")
    )


class DarjaIntentRequestSerializer(serializers.Serializer):
    """Text or voice request. Telemetry and market context are read from the database for
    `node_code`; only the commercial inputs that the system cannot know are supplied here."""

    node_code = serializers.CharField(max_length=32)
    darja_input = serializers.CharField(max_length=2000, required=False, allow_blank=True, default="")
    audio = serializers.FileField(required=False)
    thread_id = serializers.CharField(max_length=64, required=False)
    requested_quantity = serializers.FloatField(min_value=0.001, required=False)
    farmgate_price = serializers.FloatField(min_value=0)
    production_cost = serializers.FloatField(min_value=0.001)
    organic_claim = serializers.BooleanField(default=False)
    producer_wallet_address = serializers.CharField(max_length=42, required=False, allow_blank=True, default="")

    def validate(self, attrs):
        if not attrs.get("darja_input", "").strip() and not attrs.get("audio"):
            raise serializers.ValidationError("Provide darja_input text or an audio file.")
        return attrs

    def validate_producer_wallet_address(self, value):
        if value:
            from web3 import Web3

            if not Web3.is_address(value):
                raise serializers.ValidationError("A valid EVM address is required.")
        return value


# ============================================================================
# 4. DRF ViewSets & Darja Intent Webhook
# ============================================================================
class CooperativeUnitViewSet(viewsets.ModelViewSet):
    queryset = CooperativeUnit.objects.all().order_by("-created_at")
    serializer_class = CooperativeUnitSerializer
    permission_classes = [IsCoopMember]


class AgriculturalLotViewSet(viewsets.ModelViewSet):
    queryset = AgriculturalLot.objects.select_related("cooperative", "created_by").all()
    serializer_class = AgriculturalLotSerializer
    permission_classes = [IsCoopMember]

    def get_queryset(self):
        queryset = super().get_queryset()
        if self.request.user.role not in (
            StakeholderUser.Role.REGIONAL_AUDITOR,
            StakeholderUser.Role.NATIONAL_ADMIN,
        ):
            queryset = queryset.filter(origin_governorate=self.request.user.governorate)
        return queryset


class MarketPriceObservationViewSet(
    mixins.ListModelMixin, mixins.CreateModelMixin, viewsets.GenericViewSet
):
    queryset = MarketPriceObservation.objects.select_related("lot", "created_by").all()
    serializer_class = MarketPriceObservationSerializer
    permission_classes = [IsCoopMember]

    def get_queryset(self):
        queryset = super().get_queryset()
        if self.request.user.role not in (
            StakeholderUser.Role.REGIONAL_AUDITOR,
            StakeholderUser.Role.NATIONAL_ADMIN,
        ):
            queryset = queryset.filter(lot__origin_governorate=self.request.user.governorate)
        lot_code = self.request.query_params.get("lot_code")
        product = self.request.query_params.get("product")
        if lot_code:
            queryset = queryset.filter(lot__lot_code=lot_code)
        if product:
            queryset = queryset.filter(lot__product=product)
        return queryset


class TraceabilityEventViewSet(
    mixins.ListModelMixin, mixins.CreateModelMixin, viewsets.GenericViewSet
):
    queryset = TraceabilityEvent.objects.select_related("lot", "created_by").all()
    serializer_class = TraceabilityEventSerializer
    permission_classes = [IsCoopMember]

    def get_queryset(self):
        queryset = super().get_queryset()
        if self.request.user.role not in (
            StakeholderUser.Role.REGIONAL_AUDITOR,
            StakeholderUser.Role.NATIONAL_ADMIN,
        ):
            queryset = queryset.filter(lot__origin_governorate=self.request.user.governorate)
        lot_code = self.request.query_params.get("lot_code")
        if lot_code:
            queryset = queryset.filter(lot__lot_code=lot_code)
        return queryset


class AgentLoopExecutionViewSet(viewsets.ReadOnlyModelViewSet):
    queryset = AgentLoopExecution.objects.select_related("triggered_by").prefetch_related("zk_receipt").order_by("-created_at")
    serializer_class = AgentLoopExecutionSerializer
    permission_classes = [IsRegionalAuditor]

    def get_queryset(self):
        queryset = super().get_queryset()
        if self.request.user.role == StakeholderUser.Role.REGIONAL_AUDITOR:
            queryset = queryset.filter(
                triggered_by__governorate=self.request.user.governorate
            )
        execution_status = self.request.query_params.get("status")
        if execution_status:
            queryset = queryset.filter(status=execution_status)
        return queryset

    @action(detail=True, methods=["post"], url_path="human-review")
    def human_review(self, request, pk=None):
        execution = self.get_object()
        if execution.status != AgentLoopExecution.Status.PENDING_REVIEW:
            return Response(
                {"detail": "This execution is not awaiting human review."},
                status=status.HTTP_409_CONFLICT,
            )
        approved = request.data.get("approved")
        if not isinstance(approved, bool):
            return Response(
                {"approved": ["A boolean approval decision is required."]},
                status=status.HTTP_400_BAD_REQUEST,
            )

        agent_service.review_and_persist(execution, approved)
        execution.refresh_from_db()
        return Response(AgentLoopExecutionSerializer(execution).data)


class TelemetryReadingViewSet(viewsets.ModelViewSet):
    queryset = TelemetryReading.objects.select_related("node").order_by("-timestamp")
    serializer_class = TelemetryReadingSerializer
    permission_classes = [IsCoopMember]


class TelemetryIngestRecordViewSet(viewsets.ReadOnlyModelViewSet):
    queryset = TelemetryIngestRecord.objects.all()
    serializer_class = TelemetryIngestRecordSerializer
    permission_classes = [IsRegionalAuditor]

    def get_queryset(self):
        queryset = super().get_queryset()
        if self.request.user.role in (
            StakeholderUser.Role.COOP_MEMBER,
            StakeholderUser.Role.REGIONAL_AUDITOR,
        ):
            queryset = queryset.filter(governorate=self.request.user.governorate)
        return queryset


class AnomalyAndForecastEventViewSet(viewsets.ModelViewSet):
    queryset = AnomalyAndForecastEvent.objects.select_related("node").order_by("-detected_at")
    serializer_class = AnomalyAndForecastEventSerializer
    permission_classes = [IsRegionalAuditor]


class OnChainZKReceiptViewSet(viewsets.ReadOnlyModelViewSet):
    queryset = OnChainZKReceipt.objects.select_related("agent_execution").order_by("-block_number")
    serializer_class = OnChainZKReceiptSerializer
    permission_classes = [IsCoopMember]

    def get_queryset(self):
        queryset = super().get_queryset()
        if self.request.user.role == StakeholderUser.Role.COOP_MEMBER:
            queryset = queryset.filter(
                agent_execution__triggered_by=self.request.user
            )
        elif self.request.user.role == StakeholderUser.Role.REGIONAL_AUDITOR:
            queryset = queryset.filter(
                agent_execution__triggered_by__governorate=self.request.user.governorate
            )
        return queryset

    @action(detail=True, methods=["post"])
    def verify(self, request, pk=None):
        receipt = self.get_object()
        public_inputs = receipt.public_inputs_json or {}
        proof = public_inputs.get("quota_range_proof")
        proof_verified = False
        if proof is not None:
            from contracts.zk_range_proof import (
                proof_digest,
                verify_quota_range_proof,
            )

            proof_verified = (
                verify_quota_range_proof(
                    proof,
                    expected_context=public_inputs.get("proof_context"),
                    expected_max_quota=public_inputs.get("max_quota"),
                )
                and proof_digest(proof) == receipt.zk_commitment_hash
            )
            if not proof_verified:
                return Response(
                    {"detail": "The stored quota range proof is invalid."},
                    status=status.HTTP_409_CONFLICT,
                )
        if not receipt.tx_hash:
            return Response(
                {"detail": "This commitment has not been anchored on-chain."},
                status=status.HTTP_409_CONFLICT,
            )
        from contracts.ledger_client import resolve_contract_address, verify_on_chain_receipt

        try:
            contract_address = resolve_contract_address()
        except RuntimeError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_503_SERVICE_UNAVAILABLE)

        result = verify_on_chain_receipt(
            contract_address=contract_address,
            commitment_hash=receipt.zk_commitment_hash,
            transaction_hash=receipt.tx_hash,
        )
        result["proof_verified_off_chain"] = proof_verified
        result["is_zero_knowledge_proof"] = proof_verified
        receipt.is_verified_on_chain = result["verified"]
        receipt.save(update_fields=["is_verified_on_chain"])
        return Response(result)


@api_view(["POST"])
@permission_classes([permissions.AllowAny])
def register_user(request):
    serializer = RegistrationSerializer(data=request.data)
    serializer.is_valid(raise_exception=True)
    try:
        with transaction.atomic():
            user = serializer.save()
    except IntegrityError:
        username = request.data.get("username")
        if (
            isinstance(username, str)
            and StakeholderUser.objects.filter(username=username).exists()
        ):
            return Response(
                {"username": ["This username is already registered."]},
                status=status.HTTP_400_BAD_REQUEST,
            )
        raise
    return Response(RegistrationSerializer(user).data, status=status.HTTP_201_CREATED)


@api_view(["POST"])
@permission_classes([permissions.AllowAny])
def market_price_review(request):
    serializer = MarketPriceReviewSerializer(data=request.data)
    serializer.is_valid(raise_exception=True)
    result = assess_market_price_stability(
        product=serializer.validated_data["product"],
        current_price=float(serializer.validated_data["current_price"]),
        reference_price=float(serializer.validated_data["reference_price"]),
        alert_threshold_pct=float(serializer.validated_data["alert_threshold_pct"]),
    )
    return Response(result, status=status.HTTP_200_OK)


class ExternalSignalSerializer(serializers.Serializer):
    source = serializers.CharField(max_length=64)
    governorate = serializers.CharField(max_length=64, required=False, allow_blank=True, default="")
    payload = serializers.JSONField()


@api_view(["POST"])
@permission_classes([permissions.AllowAny])
def external_signal_ingest(request):
    """
    POST /api/v1/external-signals/  (called by the n8n scheduled Cron workflow)

    Open-data signals (Open-Meteo weather, wholesale bulletin, FX spread). The caller
    must present the shared secret in `X-N8N-Secret`; without N8N_SHARED_SECRET the
    endpoint is closed.
    """
    secret = getattr(settings, "N8N_SHARED_SECRET", "")
    provided = request.headers.get("X-N8N-Secret", "")
    if not secret or not hmac.compare_digest(provided, secret):
        return Response(
            {"detail": "Invalid or missing n8n shared secret."},
            status=status.HTTP_403_FORBIDDEN,
        )
    serializer = ExternalSignalSerializer(data=request.data)
    serializer.is_valid(raise_exception=True)
    data = serializer.validated_data
    signal = ExternalSignal.objects.create(
        source=data["source"],
        governorate=data["governorate"],
        payload_json=data["payload"],
    )
    return Response(
        {"id": signal.pk, "source": signal.source, "received_at": signal.received_at},
        status=status.HTTP_201_CREATED,
    )


@api_view(["GET"])
@permission_classes([IsCoopMember])
@renderer_classes([ServerSentEventsRenderer])
def telemetry_event_stream(request):
    try:
        after_id = int(request.query_params.get("after_id", "0"))
        duration = float(request.query_params.get("duration", "5"))
    except ValueError:
        return Response(
            {"detail": "after_id and duration must be numeric."},
            status=status.HTTP_400_BAD_REQUEST,
        )
    if after_id < 0 or not 0.1 <= duration <= 20:
        return Response(
            {"detail": "after_id must be non-negative and duration must be 0.1–20 seconds."},
            status=status.HTTP_400_BAD_REQUEST,
        )

    queryset = TelemetryIngestRecord.objects.all()
    if request.user.role in (
        StakeholderUser.Role.COOP_MEMBER,
        StakeholderUser.Role.REGIONAL_AUDITOR,
    ):
        queryset = queryset.filter(governorate=request.user.governorate)
    if after_id == 0:
        latest_id = queryset.order_by("-id").values_list("id", flat=True).first() or 0
        after_id = max(0, latest_id - 24)

    def events():
        nonlocal after_id
        deadline = time.monotonic() + duration
        while time.monotonic() < deadline:
            close_old_connections()
            records = list(
                queryset.filter(id__gt=after_id).order_by("id")[:100]
            )
            if records:
                for record in records:
                    after_id = record.id
                    payload = TelemetryIngestRecordSerializer(record).data
                    yield (
                        f"id: {record.id}\n"
                        "event: telemetry\n"
                        f"data: {json.dumps(payload, cls=DjangoJSONEncoder)}\n\n"
                    )
            else:
                yield ": keep-alive\n\n"
                time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))

    response = StreamingHttpResponse(
        events(),
        content_type="text/event-stream",
    )
    response["Cache-Control"] = "no-cache"
    response["X-Accel-Buffering"] = "no"
    return response


@api_view(["POST"])
@permission_classes([permissions.IsAuthenticated])
@parser_classes([JSONParser, MultiPartParser, FormParser])
def darja_intent_webhook(request):
    """POST /api/v1/darja-intent/  (JSON text, or multipart with an `audio` voice note).

    Whisper (Groq) transcribes audio, then the LangGraph agent runs on the node's persisted
    telemetry. A run that needs a human decision answers 202 and is resumed through
    POST /api/v1/agent-executions/<id>/human-review/."""
    serializer = DarjaIntentRequestSerializer(data=request.data)
    serializer.is_valid(raise_exception=True)
    data = serializer.validated_data
    text = data.get("darja_input", "").strip()
    try:
        if data.get("audio"):
            audio = data["audio"]
            text = transcribe_audio(audio.name, audio.read()).strip()
        execution, result = agent_service.run_and_persist(
            user=request.user,
            thread_id=data.get("thread_id") or f"rest-{uuid.uuid4().hex[:12]}",
            node_code=data["node_code"],
            text=text,
            commercial={
                "farmgate_price": data["farmgate_price"],
                "production_cost": data["production_cost"],
                "organic_claim": data["organic_claim"],
                "producer_wallet_address": data.get("producer_wallet_address", ""),
                "requested_quantity": data.get("requested_quantity"),
            },
            trigger_source="REST_DARJA_AUDIO" if data.get("audio") else "REST_DARJA_TEXT",
        )
    except agent_service.NodeNotFound as exc:
        return Response({"detail": str(exc)}, status=status.HTTP_404_NOT_FOUND)
    except LLMConfigurationError as exc:
        return Response({"detail": str(exc)}, status=status.HTTP_503_SERVICE_UNAVAILABLE)
    except ValueError as exc:
        return Response({"detail": str(exc)}, status=status.HTTP_422_UNPROCESSABLE_ENTITY)

    body = {
        "execution_id": execution.pk,
        "status": execution.status,
        "transcript": text,
        "intent": result.get("intent"),
        "plan": result.get("plan"),
        "trace": result.get("trace"),
        "tool_results": result.get("tool_results"),
        "hoarding_analysis": result.get("anomaly_report"),
        "message": result.get("final_explanation"),
    }
    if result.get("pending_human_review"):
        body["review_reasons"] = (result.get("interrupt") or {}).get("reasons")
        return Response(body, status=status.HTTP_202_ACCEPTED)
    receipt = result.get("zk_receipt") or {}
    body["receipt"] = {
        k: receipt.get(k)
        for k in ("zk_commitment_hash", "tx_hash", "block_number", "network", "is_verified_on_chain", "payout_status")
    }
    return Response(body, status=status.HTTP_200_OK)
