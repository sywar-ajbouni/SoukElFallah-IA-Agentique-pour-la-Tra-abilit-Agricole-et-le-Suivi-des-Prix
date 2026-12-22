from django.db import models
from django.contrib.auth.models import AbstractUser
from django.core.validators import MinValueValidator
from django.utils import timezone
from decimal import Decimal
import hashlib
import json
import uuid


class StakeholderUser(AbstractUser):
    class Role(models.TextChoices):
        COOP_MEMBER = "COOP_MEMBER", "Farmer / Citizen / Field Operator"
        REGIONAL_AUDITOR = "REGIONAL_AUDITOR", "Regional GDA / PCT / Municipal Auditor"
        NATIONAL_ADMIN = "NATIONAL_ADMIN", "Governorate / National Ministry Admin"
        AGENT_SERVICE = "AGENT_SERVICE", "Autonomous AI Agent & MCP Service Account"

    role = models.CharField(max_length=24, choices=Role.choices, default=Role.COOP_MEMBER)
    governorate = models.CharField(max_length=64, db_index=True, default="Sfax")
    wallet_address = models.CharField(max_length=42, blank=True, null=True)
    preferred_dialect = models.CharField(max_length=16, default="ar-TN")


class CooperativeUnit(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    name = models.CharField(max_length=120)
    governorate = models.CharField(max_length=64, db_index=True)
    track_domain = models.CharField(max_length=64, default="Track_08_SoukElFallah_FairTrade")
    daily_quota_limit = models.FloatField(help_text="Max daily olive-oil, dates or cereal export quota")
    contract_address = models.CharField(max_length=42, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)


class ResourceNodePlot(models.Model):
    coop = models.ForeignKey(CooperativeUnit, on_delete=models.CASCADE, related_name="nodes")
    owner = models.ForeignKey(StakeholderUser, on_delete=models.CASCADE, related_name="owned_nodes")
    node_code = models.CharField(max_length=32, unique=True)
    crop_or_sector_type = models.CharField(max_length=64)
    allocated_share_pct = models.FloatField(default=10.0)
    is_valve_or_dispatch_active = models.BooleanField(default=False)


class TelemetryReading(models.Model):
    class MetricType(models.TextChoices):
        SOIL_MOISTURE = "MOISTURE", "Crop moisture (%)"
        AQUIFER_FLOW = "FLOW", "Dispatch / transport rate (units/h)"
        TEMPERATURE = "TEMP", "Storage temperature (C)"
        PRESSURE_OR_STOCK = "STOCK", "Agricultural stock level (%)"

    node = models.ForeignKey(ResourceNodePlot, on_delete=models.CASCADE, related_name="readings")
    timestamp = models.DateTimeField(db_index=True)
    metric_type = models.CharField(max_length=16, choices=MetricType.choices)
    value = models.FloatField()
    ingestion_protocol = models.CharField(max_length=16, default="gRPC")

    class Meta:
        indexes = [models.Index(fields=["node", "metric_type", "-timestamp"])]


class TelemetryIngestRecord(models.Model):
    node_code = models.CharField(max_length=32, db_index=True)
    governorate = models.CharField(max_length=64, db_index=True)
    metric_type = models.CharField(max_length=16)
    product = models.CharField(
        max_length=16,
        choices=(
            ("OLIVE_OIL", "Olive oil"),
            ("DATES", "Dates"),
            ("CEREALS", "Cereals"),
        ),
        default="OLIVE_OIL",
        db_index=True,
    )
    value = models.FloatField()
    storage_temp_c = models.FloatField()
    dispatch_rate = models.FloatField()
    warehouse_weight_kg = models.FloatField(default=0.0)
    acidity_pct = models.FloatField(default=0.0)
    humidity_pct = models.FloatField(default=0.0)
    wholesale_price_tnd = models.FloatField(default=0.0)
    source_timestamp = models.DateTimeField(db_index=True)
    signature_hmac = models.CharField(max_length=64, unique=True)
    ingested_at = models.DateTimeField(auto_now_add=True)
    isolation_forest_score = models.FloatField(default=0.0)
    rolling_zscore = models.FloatField(default=0.0)
    is_anomaly = models.BooleanField(default=False)
    forecasted_stock_24h = models.FloatField(default=0.0)
    forecasted_deficit_24h = models.FloatField(default=0.0)
    forecast_method = models.CharField(max_length=32, default="pending")

    class Meta:
        ordering = ["-source_timestamp", "-id"]
        indexes = [
            models.Index(fields=["node_code", "-source_timestamp"]),
            models.Index(fields=["governorate", "-source_timestamp"]),
            models.Index(fields=["product", "-source_timestamp"]),
        ]


class AnomalyAndForecastEvent(models.Model):
    class Severity(models.TextChoices):
        LOW = "LOW", "Low"
        MEDIUM = "MEDIUM", "Medium"
        CRITICAL = "CRITICAL", "Critical Breach / Leak / Diversion"

    node = models.ForeignKey(ResourceNodePlot, on_delete=models.CASCADE, related_name="anomalies")
    detected_at = models.DateTimeField(auto_now_add=True)
    anomaly_type = models.CharField(max_length=64)
    severity = models.CharField(max_length=16, choices=Severity.choices)
    isolation_forest_score = models.FloatField()
    forecasted_deficit_24h = models.FloatField(default=0.0)


class ExternalSignal(models.Model):
    """Open-data signal pushed by the n8n boundary workflow (weather, wholesale bulletin, FX)."""

    source = models.CharField(max_length=64, db_index=True)
    governorate = models.CharField(max_length=64, blank=True, db_index=True)
    payload_json = models.JSONField(default=dict)
    received_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-received_at", "-id"]
        indexes = [models.Index(fields=["source", "-received_at"], name="ext_signal_source_idx")]


class AgentLoopExecution(models.Model):
    class Status(models.TextChoices):
        PENDING_REVIEW = "PENDING_REVIEW", "Pending human review"
        COMPLETED = "COMPLETED", "Completed"
        REJECTED = "REJECTED", "Rejected by reviewer"

    triggered_by = models.ForeignKey(
        StakeholderUser,
        on_delete=models.PROTECT,
        related_name="agent_executions",
        null=True,
        blank=True,
    )
    thread_id = models.CharField(max_length=64, db_index=True)
    trigger_source = models.CharField(max_length=64)
    darja_transcript = models.TextField(blank=True)
    parsed_intent_json = models.JSONField(default=dict)
    mcp_tools_invoked = models.JSONField(default=list)
    skills_executed = models.JSONField(default=list)
    final_recommendation = models.TextField()
    confidence_score = models.FloatField()
    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.COMPLETED,
        db_index=True,
    )
    created_at = models.DateTimeField(auto_now_add=True)


class OnChainZKReceipt(models.Model):
    agent_execution = models.OneToOneField(AgentLoopExecution, on_delete=models.CASCADE, related_name="zk_receipt")
    zk_commitment_hash = models.CharField(max_length=66, unique=True)
    public_inputs_json = models.JSONField(default=dict)
    tx_hash = models.CharField(max_length=66, unique=True, blank=True, null=True)
    payout_tx_hash = models.CharField(max_length=66, unique=True, blank=True, null=True)
    payout_recipient = models.CharField(max_length=42, blank=True)
    payout_amount_wei = models.DecimalField(
        max_digits=78, decimal_places=0, null=True, blank=True
    )
    block_number = models.PositiveIntegerField(null=True, blank=True)
    network_name = models.CharField(max_length=32, default="Simulated")
    is_verified_on_chain = models.BooleanField(default=False)


class AgriculturalLot(models.Model):
    class Product(models.TextChoices):
        OLIVE_OIL = "OLIVE_OIL", "Olive oil"
        DATES = "DATES", "Dates"
        CEREALS = "CEREALS", "Cereals"

    class Unit(models.TextChoices):
        KILOGRAM = "kg", "Kilogram"
        LITER = "L", "Liter"

    lot_code = models.CharField(max_length=40, unique=True)
    product = models.CharField(max_length=16, choices=Product.choices, db_index=True)
    cooperative = models.ForeignKey(
        CooperativeUnit, on_delete=models.PROTECT, related_name="agricultural_lots"
    )
    created_by = models.ForeignKey(
        StakeholderUser, on_delete=models.PROTECT, related_name="created_agricultural_lots"
    )
    origin_governorate = models.CharField(max_length=64, db_index=True)
    harvest_year = models.PositiveSmallIntegerField()
    quantity = models.DecimalField(
        max_digits=12, decimal_places=3, validators=[MinValueValidator(Decimal("0.001"))]
    )
    unit = models.CharField(max_length=2, choices=Unit.choices)
    certification = models.CharField(max_length=120, blank=True)
    production_cost_tnd = models.FloatField(null=True, blank=True, validators=[MinValueValidator(0.001)])
    farmgate_price_tnd = models.FloatField(null=True, blank=True, validators=[MinValueValidator(0.0)])
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [models.Index(fields=["product", "origin_governorate"])]

    def __str__(self):
        return f"{self.lot_code} ({self.get_product_display()})"


class MarketPriceObservation(models.Model):
    lot = models.ForeignKey(AgriculturalLot, on_delete=models.CASCADE, related_name="price_observations")
    market_name = models.CharField(max_length=120)
    observed_at = models.DateTimeField(default=timezone.now, db_index=True)
    price_per_unit = models.DecimalField(
        max_digits=12, decimal_places=3, validators=[MinValueValidator(Decimal("0.001"))]
    )
    reference_price_per_unit = models.DecimalField(
        max_digits=12, decimal_places=3, validators=[MinValueValidator(Decimal("0.001"))]
    )
    source = models.CharField(max_length=120)
    created_by = models.ForeignKey(
        StakeholderUser, on_delete=models.PROTECT, related_name="submitted_market_prices"
    )

    class Meta:
        ordering = ["-observed_at"]
        indexes = [models.Index(fields=["lot", "-observed_at"])]

    @property
    def deviation_percent(self):
        return round(
            (float(self.price_per_unit) - float(self.reference_price_per_unit))
            / float(self.reference_price_per_unit)
            * 100,
            2,
        )

    @property
    def price_alert(self):
        return abs(self.deviation_percent) >= 20


class TraceabilityEvent(models.Model):
    class EventType(models.TextChoices):
        HARVEST = "HARVEST", "Harvest"
        PROCESSING = "PROCESSING", "Processing"
        STORAGE = "STORAGE", "Storage"
        TRANSPORT = "TRANSPORT", "Transport"
        QUALITY_CHECK = "QUALITY_CHECK", "Quality check"
        EXPORT = "EXPORT", "Export"

    lot = models.ForeignKey(AgriculturalLot, on_delete=models.CASCADE, related_name="traceability_events")
    event_type = models.CharField(max_length=20, choices=EventType.choices, db_index=True)
    occurred_at = models.DateTimeField(default=timezone.now, db_index=True)
    location = models.CharField(max_length=120)
    notes = models.CharField(max_length=500, blank=True)
    metadata = models.JSONField(default=dict, blank=True)
    created_by = models.ForeignKey(
        StakeholderUser, on_delete=models.PROTECT, related_name="created_traceability_events"
    )
    evidence_hash = models.CharField(max_length=64, unique=True, editable=False)

    class Meta:
        ordering = ["occurred_at", "id"]
        indexes = [models.Index(fields=["lot", "occurred_at"])]

    def save(self, *args, **kwargs):
        if not self.evidence_hash:
            evidence = json.dumps(
                {
                    "lot_code": self.lot.lot_code,
                    "event_type": self.event_type,
                    "occurred_at": self.occurred_at.isoformat(),
                    "location": self.location,
                    "notes": self.notes,
                    "metadata": self.metadata,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            self.evidence_hash = hashlib.sha256(evidence.encode("utf-8")).hexdigest()
        super().save(*args, **kwargs)
