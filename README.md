# SoukElFallah-FairTrade — DS2 2026-2027, Track 8 (TuniSovereign-AI)

Anti-speculation and export-traceability platform for olive oil, dates and cereals
(Sfax, Mahdia, Kebili, Béja, Gafsa, Kairouan, Tozeur). Django 6 · DRF + SimpleJWT · Strawberry GraphQL ·
gRPC (proto3) · Django Channels · scikit-learn · LangGraph · FastMCP · Groq · Solidity/Web3.py (Anvil) ·
Pedersen ZK range proof · Streamlit · n8n.

## Architecture

```text
simulator --gRPC (HMAC, replay guard)--> Django 6 --signal--> IsolationForest + rolling z-score + 24h forecast
                                           |  \--> Channels WS / SSE --> Streamlit dashboard
                                           |  \--> outbound webhook ---> n8n (alerts)   n8n cron --> /api/v1/external-signals/
REST  POST /api/v1/darja-intent/  (text or audio -> Groq Whisper)         GraphQL /graphql/ (DataLoaders)
        |
        v
LangGraph (PostgreSQL checkpoints)
  intake(LLM, Darja skill) -> analyze(IsolationForest skill) -> context(MCP resources + Open-Meteo signal) -> plan(LLM)
  -> agent(LLM ReAct) <-> tools(FastMCP) -> gate(policy) -> [human_review] -> settle(ZK + Web3) -> finalize(LLM)
                               ^----------- self-correction loop -----------|
```

**What the LLM decides:** how to read the Darja message, the plan, which MCP tools to call and with which
arguments, how to repair a failed tool call, and the wording of the final audit note.
**What it cannot decide (guardrail `gate`):** quota caps, quality limits and completeness are enforced in
code. Hard blocks (missing checks, quota still exceeded, failed quality) cannot be overridden by a human;
soft risks (hoarding, price review, no buyer, heat alert from the Open-Meteo signal) suspend the run with `interrupt()` until a regional auditor
approves via `POST /api/v1/agent-executions/<id>/human-review/`.

## Rubric map

| Criterion | Where |
|---|---|
| REST / GraphQL / gRPC | `backend/tunisovereign_core/api_rest.py`, `schema_graphql.py` (5 DataLoaders), `protos/`, `grpc_service/` |
| Models, 4-role JWT | `models.py`, `SovereignTokenObtainPairSerializer`, role permissions in `api_rest.py` |
| Simulator + ML | `simulator/tunisian_simulator.py`, `ml_anomaly.py` (held-out Precision/Recall/F1) |
| LangGraph, FastMCP, skills | `agent/graph.py`, `mcp_server/tunisovereign_mcp.py` (2 resources, 5 tools, 1 prompt), `agent/skills/` (4 skills) |
| Solidity + ZK | `contracts/TuniSovereignLedger.sol`, `ledger_client.py`, `zk_range_proof.py` |
| Dashboard, SSE/WS, n8n, Docker | `dashboard/`, `consumers.py`, `workflows/`, `docker-compose.yml` |

Skills: `DarjaDialectParserSkill` (NLP, LLM), `SpeculativeHoardingDetectorSkill` (domain analysis),
`FairMarginPriceStabilizerSkill` (fair floor price; the MCP tool `stabilize_fair_margin` delegates to it, one
implementation), `ZKOriginAndQualityCertifierSkill` (ZK/Web3 settlement). Quota, buyer, market and quality
checks are MCP tools.

## Run with Docker

```bash
cp .env.example .env          # then edit: GROQ_API_KEY, POSTGRES_PASSWORD, TELEMETRY_HMAC_SECRET (>=32 chars), N8N_SHARED_SECRET
docker compose up --build     # Anvil -> contract auto-deploy -> MCP -> Django -> gRPC -> dashboard -> n8n
```

Dashboard http://localhost:8501 · API http://localhost:8000 · WebSocket ws://localhost:8002/ws/telemetry/ ·
n8n http://localhost:5678 (import the 3 files of `workflows/`) · gRPC localhost:50051.

Demo script:

```bash
docker compose exec backend python manage.py createsuperuser            # or register via /api/auth/register/
docker compose exec grpc-ingest python -m simulator.tunisian_simulator --send-grpc   # 24 h of signed telemetry
# register a lot with prices (needed for automated runs):  POST /api/v1/lots/ with production_cost_tnd, farmgate_price_tnd
# log in: POST /api/auth/login/  ->  POST /api/v1/darja-intent/ {"node_code":"SFAX-OLIVE-LOT-04","darja_input":"zit ghali fi Sfax, nbi3 6 tonnes","farmgate_price":10,"production_cost":8}
```

New accounts register as `COOP_MEMBER`; promote with the admin site (`/admin/`) to `REGIONAL_AUDITOR` /
`NATIONAL_ADMIN` / `AGENT_SERVICE`.

## Run locally (no Docker)

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
cp .env.example .env     # set GROQ_API_KEY, TELEMETRY_HMAC_SECRET, DJANGO_SECRET_KEY
python manage.py migrate && python manage.py runserver
python -m grpc_tools.protoc -I./protos --python_out=./grpc_service --grpc_python_out=./grpc_service ./protos/tunisovereign.proto
python grpc_service/server.py &                                   # separate terminal
anvil &  python -m contracts.ledger_client --deploy               # needs Foundry; set CONTRACT_ADDRESS in .env, or ANCHOR_SETTLEMENTS=false
python -m simulator.tunisian_simulator --send-grpc
streamlit run dashboard/streamlit_command_center.py
```

Without `MCP_SERVER_URL` the agent starts the FastMCP server itself over stdio.
Local runs need PostgreSQL (`POSTGRES_HOST=localhost`, the compose `db` service publishes 5432): there is no SQLite
fallback and no silent in-memory checkpointer outside unit tests.

## Tests and metrics

```bash
python manage.py test                           # 77 tests; LLM replaced by a scripted model, MCP tools are the real ones
python -m backend.tunisovereign_core.ml_anomaly # held-out P/R/F1, per-anomaly-type recall, IsolationForest-only baseline
```

## Honest limits

* Telemetry, wholesale prices, buyer catalogue, export caps and quality thresholds are **synthetic /
  illustrative**, not Tunisian official data. The price reference is the median of the lot's own history.
* The Pedersen range proof is a hand-written Fiat-Shamir construction (Python commitment, no Circom) verified
  **off-chain**. By default `ONCHAIN_QUOTA_ENFORCEMENT=true`: the contract itself rejects a breach
  (`require(allocated <= max)`, spec listing 4), which publishes the approved/max units; set it to `false`
  to anchor only the proof digest. It is not audited cryptography.
* Payouts are local test-ETH, not TND. Organic claims are never certified.
* The LLM behaviour (Groq) is not covered by automated tests; run one real request after setting the key.
* `external-signals` (Open-Meteo via n8n): the agent uses the latest forecast (< 48 h) of the lot's governorate;
  a max temperature >= `HEAT_ALERT_C` (default 38 C, illustrative) requires human review. ET0 and rain are given
  to the LLM as facts for its plan, but no deterministic rule depends on them.
