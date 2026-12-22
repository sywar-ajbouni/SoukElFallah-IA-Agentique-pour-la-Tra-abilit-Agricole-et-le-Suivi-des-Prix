import math
import os

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

load_dotenv()
mcp = FastMCP(
    "TuniSovereign-MCP-Server",
    host=os.getenv("MCP_HOST", "127.0.0.1"),
    port=int(os.getenv("MCP_PORT", "8001")),
    streamable_http_path="/mcp",
    stateless_http=True,
)

GOVERNORATE_EXPORT_POLICIES = {
    "Kasserine": {"olive oil": 4200.0, "dates": 2800.0, "cereals": 4300.0},
    "Sidi_Bouzid": {"olive oil": 4500.0, "dates": 3000.0, "cereals": 4700.0},
    "Gafsa": {"olive oil": 3000.0, "dates": 4800.0, "cereals": 3200.0},
    "Kairouan": {"olive oil": 4400.0, "dates": 2600.0, "cereals": 5000.0},
    "Tozeur": {"olive oil": 2800.0, "dates": 4700.0, "cereals": 2600.0},
    "Sfax": {"olive oil": 5000.0, "dates": 3600.0, "cereals": 3900.0},
    "Beja": {"olive oil": 4300.0, "dates": 2400.0, "cereals": 5200.0},
    "Mahdia": {"olive oil": 4100.0, "dates": 2000.0, "cereals": 1500.0},
    "Kebili": {"olive oil": 1500.0, "dates": 5200.0, "cereals": 1200.0},
}

DEMO_QUALITY_LIMITS = {
    "olive oil": {"max_acidity_pct": 0.8, "max_humidity_pct": None},
    "dates": {"max_acidity_pct": None, "max_humidity_pct": 25.0},
    "cereals": {"max_acidity_pct": None, "max_humidity_pct": 14.0},
}

DEMO_COOP_BUYERS = (
    {
        "buyer_id": "SFAX-COOP-01",
        "name": "Coopérative régionale de Sfax",
        "governorate": "Sfax",
        "products": ("olive oil",),
        "min_quantity": 100.0,
        "max_quantity": 5000.0,
        "offer_price": 18.5,
    },
    {
        "buyer_id": "MAHDIA-COOP-02",
        "name": "Coopérative de Mahdia",
        "governorate": "Mahdia",
        "products": ("olive oil",),
        "min_quantity": 100.0,
        "max_quantity": 4000.0,
        "offer_price": 19.0,
    },
    {
        "buyer_id": "GAFSA-COOP-03",
        "name": "Coopérative de Gafsa",
        "governorate": "Gafsa",
        "products": ("dates",),
        "min_quantity": 50.0,
        "max_quantity": 3000.0,
        "offer_price": 9.5,
    },
    {
        "buyer_id": "BEJA-COOP-04",
        "name": "Coopérative céréalière de Béja",
        "governorate": "Beja",
        "products": ("cereals",),
        "min_quantity": 500.0,
        "max_quantity": 10000.0,
        "offer_price": 1.55,
    },
)


@mcp.resource("soukelfallah://governorate/{governorate}/export-policy")
def get_governorate_export_policy(governorate: str) -> dict:
    """Return configured per-product export caps for the selected governorate."""
    return GOVERNORATE_EXPORT_POLICIES.get(
        governorate,
        {"olive oil": 4000.0, "dates": 4000.0, "cereals": 4000.0},
    )


@mcp.resource("soukelfallah://quality/demo-acceptance-limits")
def get_demo_quality_limits() -> dict:
    """Return illustrative classroom thresholds, not official certification rules."""
    return {
        "source": "Coursework demonstration only; not a regulatory standard.",
        "products": DEMO_QUALITY_LIMITS,
    }


@mcp.tool()
def calculate_sovereign_quota_allocation(
    governorate: str,
    requested_units: float,
    product: str,
) -> dict:
    """Cap a product's proposed export volume under its governorate policy."""
    if not math.isfinite(requested_units) or requested_units < 0:
        raise ValueError("Requested export volume must be a finite non-negative number.")
    if product not in ("olive oil", "dates", "cereals"):
        raise ValueError("Unsupported Track 08 product.")

    policies = get_governorate_export_policy(governorate)
    max_quota = policies[product]
    approved_units = round(min(max_quota, requested_units), 2)

    return {
        "governorate": governorate,
        "product": product,
        "recommended_units": approved_units,
        "approved_units": approved_units,
        "max_daily_quota": max_quota,
        "within_quota": requested_units <= max_quota,
        "utilization_ratio": round(approved_units / max(1.0, max_quota), 4),
    }


@mcp.tool()
def match_direct_cooperative_buyer(
    product: str,
    quantity: float,
    origin_governorate: str,
) -> dict:
    """Match a lot to the best compatible buyer from the synthetic demo catalog."""
    if product not in ("olive oil", "dates", "cereals"):
        raise ValueError("Unsupported Track 08 product.")
    if not math.isfinite(quantity) or quantity <= 0:
        raise ValueError("Quantity must be a finite positive number.")

    candidates = [
        buyer
        for buyer in DEMO_COOP_BUYERS
        if product in buyer["products"]
        and buyer["min_quantity"] <= quantity <= buyer["max_quantity"]
    ]
    if not candidates:
        return {
            "status": "NO_MATCH",
            "buyer": None,
            "origin_governorate": origin_governorate,
            "product": product,
            "quantity": quantity,
            "catalog_source": "synthetic demonstration data",
        }

    buyer = max(candidates, key=lambda offer: offer["offer_price"])
    return {
        "status": "MATCHED",
        "buyer": {key: value for key, value in buyer.items() if key != "products"},
        "origin_governorate": origin_governorate,
        "product": product,
        "quantity": quantity,
        "direct_trade": buyer["governorate"] != origin_governorate,
        "catalog_source": "synthetic demonstration data",
    }


@mcp.tool()
def stabilize_fair_margin(
    wholesale_price: float,
    farmgate_price: float,
    production_cost: float,
    target_margin_pct: float = 15.0,
) -> dict:
    """Estimate a transparent floor price from supplied costs and target margin.
    Served by FairMarginPriceStabilizerSkill (single implementation)."""
    from agent.skills.tunisovereign_skills import FairMarginPriceStabilizerSkill

    return FairMarginPriceStabilizerSkill().execute(
        wholesale_price=wholesale_price,
        farmgate_price=farmgate_price,
        production_cost=production_cost,
        target_margin_pct=target_margin_pct,
    )


@mcp.tool()
def evaluate_product_quality(
    product: str,
    acidity_pct: float,
    humidity_pct: float,
    organic_claim: bool = False,
) -> dict:
    """Check illustrative sensor thresholds and report organic claims separately."""
    if product not in DEMO_QUALITY_LIMITS:
        raise ValueError("Unsupported Track 08 product.")
    if not all(math.isfinite(value) for value in (acidity_pct, humidity_pct)):
        raise ValueError("Quality measurements must be finite.")
    if acidity_pct < 0 or humidity_pct < 0 or humidity_pct > 100:
        raise ValueError("Acidity and humidity measurements are outside valid ranges.")

    limits = DEMO_QUALITY_LIMITS[product]
    acidity_ok = (
        limits["max_acidity_pct"] is None
        or acidity_pct <= limits["max_acidity_pct"]
    )
    humidity_ok = (
        limits["max_humidity_pct"] is None
        or humidity_pct <= limits["max_humidity_pct"]
    )
    return {
        "product": product,
        "measurements_passed": acidity_ok and humidity_ok,
        "acidity_passed": acidity_ok,
        "humidity_passed": humidity_ok,
        "organic_claim": organic_claim,
        "organic_independently_verified": False,
        "limits": limits,
        "policy_source": "illustrative coursework thresholds, not regulatory certification",
    }


@mcp.tool()
def assess_market_price_stability(
    product: str,
    current_price: float,
    reference_price: float,
    alert_threshold_pct: float = 20.0,
) -> dict:
    """Flag unusually high or low commodity prices against the declared reference."""
    if product not in ("olive oil", "dates", "cereals"):
        raise ValueError("Unsupported Track 08 product.")
    if not all(math.isfinite(value) for value in (current_price, reference_price, alert_threshold_pct)):
        raise ValueError("Prices and alert threshold must be finite numbers.")
    if current_price <= 0 or reference_price <= 0 or alert_threshold_pct <= 0:
        raise ValueError("Prices and alert threshold must be greater than zero.")

    deviation = round((current_price - reference_price) / reference_price * 100.0, 2)
    if abs(deviation) >= alert_threshold_pct:
        status = "REVIEW_REQUIRED"
        action = "Request an auditor review and verify the lot's market evidence."
    else:
        status = "WITHIN_REFERENCE_RANGE"
        action = "Continue monitoring against the declared reference price."
    return {
        "product": product,
        "current_price": current_price,
        "reference_price": reference_price,
        "deviation_percent": deviation,
        "alert_threshold_percent": alert_threshold_pct,
        "status": status,
        "recommended_action": action,
    }


@mcp.prompt()
def sovereign_auditor_system_prompt(track_name: str, governorate: str) -> str:
    '''Standardized system prompt template for the TuniSovereign LangGraph agent.'''
    return (
        f"You are the SoukElFallah-FairTrade auditor for {track_name} in {governorate}, Tunisia. "
        "Compare commodity prices with declared references, apply the per-product export cap, "
        "and require evidence review for unusual prices. Never claim that a simulated hash is a "
        "zero-knowledge proof or an on-chain transaction."
    )


if __name__ == "__main__":
    mcp.run(transport=os.getenv("MCP_TRANSPORT", "stdio"))
