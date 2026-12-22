---
name: FairMarginPriceStabilizerSkill
description: Compute a transparent fair farm-gate floor price = production cost + target margin (default 15 %), never above the wholesale price.
---
# FairMarginPriceStabilizerSkill
- Class: `FairMarginPriceStabilizerSkill().execute(wholesale_price, farmgate_price, production_cost, target_margin_pct=15.0)`.
- Single implementation: the FastMCP tool `stabilize_fair_margin` delegates to this class, so the agent calls it through MCP.
- Output: `recommended_farmgate_price`, `farmer_share_pct`, `floor_is_affordable`, `basis`.
- Invalid inputs (NaN, non-positive cost, margin outside 0-100) raise `ValueError`; nothing is defaulted or invented.
- Prices are user-supplied, not an official Tunisian feed. Tests: `FairMarginPriceStabilizerSkillTests`.
