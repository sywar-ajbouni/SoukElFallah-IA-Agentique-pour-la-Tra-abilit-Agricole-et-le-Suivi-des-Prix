from django.contrib import admin
from django.urls import include, path
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET
from rest_framework.routers import DefaultRouter
from rest_framework_simplejwt.views import TokenRefreshView
from strawberry.django.views import AsyncGraphQLView

from backend.tunisovereign_core.api_rest import (
    CooperativeUnitViewSet,
    TelemetryReadingViewSet,
    AnomalyAndForecastEventViewSet,
    OnChainZKReceiptViewSet,
    AgriculturalLotViewSet,
    MarketPriceObservationViewSet,
    TraceabilityEventViewSet,
    AgentLoopExecutionViewSet,
    TelemetryIngestRecordViewSet,
    SovereignTokenObtainPairView,
    register_user,
    market_price_review,
    darja_intent_webhook,
    external_signal_ingest,
    telemetry_event_stream,
)
from backend.tunisovereign_core.schema_graphql import create_graphql_context, schema


class Track08GraphQLView(AsyncGraphQLView):
    async def get_context(self, request, response):
        return await create_graphql_context(request, response)


router = DefaultRouter()
router.register("cooperatives", CooperativeUnitViewSet, basename="cooperatives")
router.register("telemetry", TelemetryReadingViewSet, basename="telemetry")
router.register(
    "telemetry-packets", TelemetryIngestRecordViewSet, basename="telemetry-packets"
)
router.register("anomalies", AnomalyAndForecastEventViewSet, basename="anomalies")
router.register("zk-receipts", OnChainZKReceiptViewSet, basename="zk-receipts")
router.register("lots", AgriculturalLotViewSet, basename="lots")
router.register("market-prices", MarketPriceObservationViewSet, basename="market-prices")
router.register("traceability", TraceabilityEventViewSet, basename="traceability")
router.register("agent-executions", AgentLoopExecutionViewSet, basename="agent-executions")


@require_GET
def health(request):
    return JsonResponse({"status": "ok", "track": "Track 08 - SoukElFallah-FairTrade"})


urlpatterns = [
    path("admin/", admin.site.urls),
    path("api/health/", health),
    path("api/auth/register/", register_user),
    path("api/auth/login/", SovereignTokenObtainPairView.as_view()),
    path("api/auth/refresh/", TokenRefreshView.as_view()),
    path("api/v1/darja-intent/", darja_intent_webhook),
    path("api/v1/market-price-review/", market_price_review),
    path("api/v1/telemetry/events/", telemetry_event_stream),
    path("api/v1/external-signals/", external_signal_ingest),
    # Bearer-JWT API (no cookie session auth), so CSRF protection does not apply.
    path("graphql/", csrf_exempt(Track08GraphQLView.as_view(schema=schema))),
    path("api/v1/", include(router.urls)),
]
