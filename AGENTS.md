# AGENTS.md — SoukElFallah-FairTrade (Track 8)

Read this file first, then open only the `SKILL.md` of the skill you need.

## Mission
Detect speculative hoarding (bayacha) of olive oil, dates and cereals, cap exports to governorate quotas,
stabilise farm-gate margins and settle producers through a privacy-preserving on-chain commitment.

## Flow
`agent/graph.py`: intake -> analyze -> context -> plan -> agent <-> tools -> gate -> (human_review) -> settle -> finalize.
Tools/resources/prompt come from the FastMCP server `mcp_server/tunisovereign_mcp.py`. Checkpoints: PostgreSQL.

## Skills
| Skill | Role | Doc |
|---|---|---|
| `DarjaDialectParserSkill` | Darja/Arabizi/French -> validated intent (LLM + Pydantic, one self-repair) | `agent/skills/darja-dialect-parser/SKILL.md` |
| `SpeculativeHoardingDetectorSkill` | trained IsolationForest + price spike + supply signal | `agent/skills/speculative-hoarding-detector/SKILL.md` |
| `FairMarginPriceStabilizerSkill` | fair farm-gate floor price (cost + margin, capped by wholesale); served to the agent by the MCP tool `stabilize_fair_margin` | `agent/skills/fair-margin-price-stabilizer/SKILL.md` |
| `ZKOriginAndQualityCertifierSkill` | Pedersen range proof, quality gate, Web3 anchoring, payout | `agent/skills/zk-origin-quality-certifier/SKILL.md` |

Rules: plain class, `execute`/`prove`/`settle` methods, finite-number validation, one test class in
`backend/tunisovereign_core/tests.py`. No hidden defaults: unknown values raise, they are never invented.

## Guardrails
* Never claim a hash is on-chain unless `tx_hash` exists; never call organic claims certified.
* Hard blocks (missing MCP checks, quota exceeded, failed quality) cannot be overridden by a human.
* Soft risks (hoarding, price review, no buyer) require `interrupt()` approval.
* No personal/location data on-chain; only the proof digest is anchored.
* Secrets only from `.env`.

## Commands
`python manage.py test` · `python -m backend.tunisovereign_core.ml_anomaly` · `docker compose up --build`
