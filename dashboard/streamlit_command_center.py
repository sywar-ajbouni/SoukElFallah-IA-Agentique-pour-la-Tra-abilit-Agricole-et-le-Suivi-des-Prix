import json
import os
import sys
import streamlit as st
import pandas as pd
import plotly.express as px
import requests
from dotenv import load_dotenv

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))
from backend.tunisovereign_core.ml_anomaly import TunisianTelemetryAnomalyEngine

st.set_page_config(page_title="SoukElFallah-FairTrade Command Center (ISG Tunis DS2)", layout="wide")

st.title("SoukElFallah-FairTrade: Anti-Spéculation, Traçabilité & Stabilisation")
st.caption("Higher Institute of Management of Tunis (ISG Tunis) — 3-BI & 3-BIS Capstone (Chaouki Bayoudhi)")

api_base = os.getenv("TUNISOVEREIGN_API_URL", "http://localhost:8000").rstrip("/")

with st.sidebar:
    st.subheader("Connexion à l’API")
    username = st.text_input("Nom d’utilisateur", key="api_username")
    password = st.text_input("Mot de passe", type="password", key="api_password")
    if st.button("Se connecter"):
        try:
            response = requests.post(
                f"{api_base}/api/auth/login/",
                json={"username": username, "password": password},
                timeout=8,
            )
            response.raise_for_status()
            st.session_state["api_access_token"] = response.json()["access"]
            st.success("Connexion réussie.")
        except requests.RequestException as exc:
            st.error(f"Connexion API impossible : {exc}")
        except (KeyError, ValueError) as exc:
            st.error(f"Réponse d’authentification invalide : {exc}")
    new_governorate = st.text_input("Gouvernorat du nouveau compte", value="Sfax")
    if st.button("Créer un compte coopérateur"):
        registration_username = username.strip()
        if not registration_username or not password:
            st.error("Saisissez un nom d’utilisateur et un mot de passe.")
        elif len(password) < 10:
            st.error("Le mot de passe doit contenir au moins 10 caractères.")
        else:
            try:
                response = requests.post(
                    f"{api_base}/api/auth/register/",
                    json={
                        "username": registration_username,
                        "password": password,
                        "governorate": new_governorate,
                    },
                    timeout=8,
                )
                response.raise_for_status()
                login_response = requests.post(
                    f"{api_base}/api/auth/login/",
                    json={"username": registration_username, "password": password},
                    timeout=8,
                )
                login_response.raise_for_status()
                st.session_state["api_access_token"] = login_response.json()["access"]
                st.success("Compte coopérateur créé et connecté.")
                st.rerun()
            except requests.HTTPError as exc:
                error_response = exc.response
                if error_response is None:
                    st.error(f"Création du compte impossible : {exc}")
                else:
                    try:
                        details = error_response.json()
                    except ValueError:
                        details = error_response.text or str(exc)
                    st.error(
                        f"Création refusée (HTTP {error_response.status_code}) : {details}"
                    )
            except requests.RequestException as exc:
                st.error(f"Création du compte impossible : {exc}")
            except (KeyError, ValueError) as exc:
                st.error(f"Réponse d’inscription invalide : {exc}")

api_token = st.session_state.get("api_access_token")


def api_request(method, path, **kwargs):
    headers = kwargs.pop("headers", {})
    timeout = kwargs.pop("timeout", 8)
    if api_token:
        headers["Authorization"] = f"Bearer {api_token}"
    try:
        response = requests.request(
            method, f"{api_base}{path}", headers=headers, timeout=timeout, **kwargs
        )
    except requests.RequestException as exc:
        st.error(f"API indisponible : {exc}")
        return None
    if not response.ok:
        st.error(f"API {response.status_code} : {response.text}")
        return None
    return response


GOVERNORATE_COORDINATES = {
    "Beja": (36.73, 9.18),
    "Gafsa": (34.43, 8.78),
    "Kairouan": (35.68, 10.10),
    "Kebili": (33.70, 8.97),
    "Mahdia": (35.50, 11.06),
    "Sfax": (34.74, 10.76),
    "Tozeur": (33.92, 8.13),
}


def _read_live_telemetry() -> list[dict]:
    token = st.session_state.get("api_access_token")
    if not token:
        return []

    last_id = int(st.session_state.get("telemetry_after_id", 0))
    headers = {"Authorization": f"Bearer {token}", "Accept": "text/event-stream"}
    events = []
    event_id = None
    event_data = None
    try:
        with requests.get(
            f"{api_base}/api/v1/telemetry/events/",
            params={"after_id": last_id, "duration": 4},
            headers=headers,
            stream=True,
            timeout=(3, 7),
        ) as response:
            response.raise_for_status()
            for raw_line in response.iter_lines(decode_unicode=True):
                line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
                if not line:
                    if event_data:
                        events.append(json.loads(event_data))
                        if event_id is not None:
                            st.session_state["telemetry_after_id"] = int(event_id)
                    event_id = None
                    event_data = None
                elif line.startswith("id:"):
                    event_id = line[3:].strip()
                elif line.startswith("data:"):
                    event_data = line[5:].strip()
    except requests.RequestException as exc:
        st.error(f"Flux télémétrique indisponible : {exc}")
    except (TypeError, ValueError) as exc:
        st.error(f"Événement télémétrique invalide : {exc}")
    return events


@st.fragment(run_every="5s")
def live_telemetry_panel():
    st.subheader("Télémétrie gRPC en direct — flux SSE")
    if not st.session_state.get("api_access_token"):
        st.info("Connectez-vous pour afficher les mesures de votre gouvernorat.")
        return

    new_events = _read_live_telemetry()
    history = st.session_state.get("telemetry_live_records", [])
    by_id = {int(item["id"]): item for item in history}
    by_id.update({int(item["id"]): item for item in new_events})
    history = sorted(by_id.values(), key=lambda item: int(item["id"]))[-250:]
    st.session_state["telemetry_live_records"] = history
    if not history:
        st.info("Aucun paquet disponible. Lancez le simulateur gRPC pour alimenter le flux.")
        return

    frame = pd.DataFrame(history)
    frame["source_timestamp"] = pd.to_datetime(frame["source_timestamp"])
    locations = frame["governorate"].map(GOVERNORATE_COORDINATES)
    frame["latitude"] = locations.map(lambda point: point[0] if point else None)
    frame["longitude"] = locations.map(lambda point: point[1] if point else None)
    map_frame = frame.dropna(subset=["latitude", "longitude"])
    map_col, signal_col = st.columns([1, 2])
    with map_col:
        st.caption("Localisation approximative par gouvernorat")
        if not map_frame.empty:
            figure = px.scatter_geo(
                map_frame,
                lat="latitude",
                lon="longitude",
                color="governorate",
                size="warehouse_weight_kg",
                hover_name="node_code",
                hover_data=["product", "acidity_pct", "humidity_pct"],
                scope="africa",
                projection="mercator",
            )
            figure.update_geos(
                center={"lat": 34.0, "lon": 9.5},
                lonaxis_range=[7.0, 12.0],
                lataxis_range=[30.0, 38.0],
                showcountries=True,
            )
            st.plotly_chart(figure, use_container_width=True)
    with signal_col:
        st.caption("Masse en entrepôt")
        st.plotly_chart(
            px.line(
                frame,
                x="source_timestamp",
                y="warehouse_weight_kg",
                color="node_code",
            ),
            use_container_width=True,
        )
        st.caption("Température de stockage")
        st.plotly_chart(
            px.line(
                frame,
                x="source_timestamp",
                y="storage_temp_c",
                color="node_code",
            ),
            use_container_width=True,
        )
        st.caption("Humidité, acidité et prix Bir El Kassaa (données simulées)")
        st.plotly_chart(
            px.line(
                frame,
                x="source_timestamp",
                y="humidity_pct",
                color="node_code",
            ),
            use_container_width=True,
        )
        st.plotly_chart(
            px.line(
                frame,
                x="source_timestamp",
                y="acidity_pct",
                color="node_code",
            ),
            use_container_width=True,
        )
        st.plotly_chart(
            px.line(
                frame,
                x="source_timestamp",
                y="wholesale_price_tnd",
                color="node_code",
            ),
            use_container_width=True,
        )


col1, col2, col3, col4 = st.columns(4)
col1.metric("Secteurs agricoles", "Huile · Dattes · Céréales", "Sfax, Gafsa, Kairouan...")
col2.metric("Ingestion multi-protocole", "REST + GraphQL + gRPC", "Django 6 Core")
col3.metric("Agent & MCP", "LangGraph + FastMCP", "Détection & politique")
def _ledger_configured() -> bool:
    try:
        from contracts.ledger_client import resolve_contract_address

        resolve_contract_address()
        return True
    except Exception:
        return False


anchor_enabled = os.getenv("ANCHOR_SETTLEMENTS", "true").lower() == "true" and _ledger_configured()
col4.metric(
    "Mode de reçu",
    "Anvil local activé" if anchor_enabled else "Preuve quota ZK hors chaîne",
    (
        "Preuve vérifiée localement; digest ancré"
        if anchor_enabled
        else "Ancrage Anvil non configuré"
    ),
)

live_telemetry_panel()

st.subheader("1. Agent Darja (LLM + outils MCP) sur la télémétrie réellement ingérée")
st.caption(
    "Les mesures et les prix de référence sont lus en base pour le lot choisi (aucune valeur saisie "
    "à la main). Envoyez de la télémétrie d'abord : `python -m simulator.tunisian_simulator --send-grpc`."
)
with st.form("darja_agent_form"):
    c1, c2 = st.columns(2)
    darja_text = c1.text_area(
        "Message du cultivateur / exportateur (Darja, Arabizi ou Français) :",
        "Ya khouya fi Sfax zit zeytoun ghali barcha, n7eb nbi3 6 tonnes",
    )
    node_code = c2.text_input("Code du lot / nœud :", "SFAX-OLIVE-LOT-04")
    audio_file = c2.file_uploader("…ou note vocale Darja (Whisper)", type=["mp3", "wav", "ogg", "m4a", "webm"])
    p1, p2 = st.columns(2)
    farmgate_price = p1.number_input("Prix producteur actuel (TND/unité)", min_value=0.0, value=10.0)
    production_cost = p2.number_input("Coût de production (TND/unité)", min_value=0.001, value=8.0)
    quantity = p1.number_input("Quantité par défaut si absente du message (kg)", min_value=0.0, value=0.0)
    organic_claim = p2.checkbox("Déclaré biologique (non vérifié par un organisme)")
    producer_wallet_address = st.text_input(
        "Adresse EVM du producteur (facultative, réseau de test uniquement)"
    )
    submitted = st.form_submit_button("Lancer l'agent")

if submitted:
    data = {
        "thread_id": f"streamlit-{os.urandom(8).hex()}",
        "node_code": node_code,
        "farmgate_price": farmgate_price,
        "production_cost": production_cost,
        "organic_claim": organic_claim,
        "producer_wallet_address": producer_wallet_address,
    }
    if quantity > 0:
        data["requested_quantity"] = quantity
    if audio_file is not None:
        request_kwargs = {
            "data": {k: str(v) for k, v in data.items()},
            "files": {"audio": (audio_file.name, audio_file.getvalue())},
        }
    else:
        request_kwargs = {"json": {**data, "darja_input": darja_text}}
    with st.spinner("L'agent raisonne (LLM + MCP)…"):
        response = api_request("POST", "/api/v1/darja-intent/", timeout=180, **request_kwargs)
    if response:
        try:
            result = response.json()
        except ValueError as exc:
            st.error(f"Réponse d’analyse invalide : {exc}")
        else:
            st.session_state["last_agent_result"] = result
            if response.status_code == 202:
                st.warning(result["message"])
                st.info(
                    "Un auditeur régional doit approuver ou refuser "
                    f"l’exécution {result['execution_id']} avant tout règlement."
                )
            else:
                st.success(result["message"])

agent_result = st.session_state.get("last_agent_result")
if agent_result:
    if agent_result.get("transcript"):
        st.markdown(f"**Transcription / message :** {agent_result['transcript']}")
    if agent_result.get("review_reasons"):
        st.markdown("**Raisons de la revue humaine**")
        st.json(agent_result["review_reasons"])
    for label, key in (
        ("Intention extraite par le LLM", "intent"),
        ("Détecteur de spéculation (IsolationForest)", "hoarding_analysis"),
        ("Résultats des outils MCP", "tool_results"),
        ("Reçu / engagement", "receipt"),
    ):
        if agent_result.get(key):
            st.markdown(f"**{label}**")
            st.json(agent_result[key])
    if agent_result.get("plan"):
        st.markdown("**Plan (Plan-and-Solve)**")
        st.text(agent_result["plan"])
    if agent_result.get("trace"):
        st.markdown("**Trace d’exécution LangGraph / MCP**")
        st.dataframe(
            pd.DataFrame({"étape": range(1, len(agent_result["trace"]) + 1), "nœud / outil": agent_result["trace"]}),
            use_container_width=True,
        )

with st.expander("Décision d’un auditeur régional"):
    review_execution_id = st.number_input(
        "ID d’exécution en attente", min_value=1, step=1, value=1
    )
    review_decision = st.radio(
        "Décision", ["Approuver", "Refuser"], horizontal=True
    )
    if st.button("Soumettre la décision"):
        review_response = api_request(
            "POST",
            f"/api/v1/agent-executions/{int(review_execution_id)}/human-review/",
            json={"approved": review_decision == "Approuver"},
            timeout=180,
        )
        if review_response:
            st.success("Décision d’audit enregistrée.")
            st.json(review_response.json())

st.subheader("Engagement et vérification blockchain")
st.caption(
    "La preuve Pedersen de quota est vérifiée hors chaîne (Python). Sur Anvil sont ancrés "
    "l’empreinte de la preuve et, par défaut (ONCHAIN_QUOTA_ENFORCEMENT=true), les unités "
    "allouées/maximales en clair pour que le contrat refuse un dépassement de quota; "
    "identité, position, prix et mesures ne vont jamais on-chain. Les seuils qualité restent "
    "illustratifs et la déclaration biologique n’est pas certifiée."
)
if api_token:
    receipts_response = api_request("GET", "/api/v1/zk-receipts/")
    receipts = receipts_response.json() if receipts_response else []
    if isinstance(receipts, dict):
        receipts = receipts.get("results", [])
    if receipts:
        receipt_labels = {
            f"#{receipt['id']} — "
            f"{'ancré' if receipt.get('tx_hash') else 'non ancré'} — "
            f"{receipt.get('zk_commitment_hash', '')[:14]}…": receipt["id"]
            for receipt in receipts
        }
        selected_receipt = st.selectbox(
            "Reçu à vérifier", list(receipt_labels), key="receipt_to_verify"
        )
        if st.button("Vérifier sur la blockchain", key="verify_receipt"):
            verification = api_request(
                "POST",
                f"/api/v1/zk-receipts/{receipt_labels[selected_receipt]}/verify/",
            )
            if verification:
                details = verification.json()
                if details["verified"]:
                    st.success("Transaction et commitment vérifiés sur la blockchain.")
                else:
                    st.error("Le commitment n’a pas été vérifié sur cette transaction.")
                st.json(details)
    else:
        st.info("Aucun reçu n’est encore associé à ce compte.")
else:
    st.info("Connectez-vous pour consulter et vérifier les reçus de votre compte.")

st.subheader("2. IsolationForest Anomaly Detection Benchmark (Precision / Recall / F1)")
engine = TunisianTelemetryAnomalyEngine()
metrics = engine.fit_and_evaluate_synthetic_benchmark()
st.dataframe(pd.DataFrame([metrics]), use_container_width=True)

st.subheader("3. Lots agricoles, prix et traçabilité")
if not api_token:
    st.info("Connectez-vous dans le panneau latéral pour consulter ou enregistrer les données.")
else:
    coops_response = api_request("GET", "/api/v1/cooperatives/")
    coops = coops_response.json() if coops_response else []
    if isinstance(coops, dict):
        coops = coops.get("results", [])

    with st.expander("Créer une coopérative"):
        with st.form("create_cooperative"):
            coop_name = st.text_input("Nom de la coopérative")
            coop_governorate = st.text_input("Gouvernorat", value="Sfax")
            coop_quota = st.number_input("Quota journalier (unités)", min_value=1.0, value=5000.0)
            create_coop = st.form_submit_button("Créer")
        if create_coop:
            api_request("POST", "/api/v1/cooperatives/", json={
                "name": coop_name,
                "governorate": coop_governorate,
                "daily_quota_limit": coop_quota,
                "track_domain": "Track_08_SoukElFallah_FairTrade",
            })
            st.rerun()

    if coops:
        coop_by_name = {
            f"{coop['name']} — {coop['governorate']}": coop["id"]
            for coop in coops
        }
        lots_response = api_request("GET", "/api/v1/lots/")
        lots = lots_response.json() if lots_response else []
        if isinstance(lots, dict):
            lots = lots.get("results", [])

        with st.form("create_agricultural_lot"):
            lot_code = st.text_input("Code unique du lot")
            lot_product = st.selectbox("Produit", ["OLIVE_OIL", "DATES", "CEREALS"])
            origin_governorate = st.text_input("Gouvernorat d’origine", value="Sfax")
            harvest_year = st.number_input("Année de récolte", min_value=2000, max_value=2100, value=2026)
            lot_quantity = st.number_input("Quantité", min_value=0.001, value=100.0)
            cooperative_id = st.selectbox("Coopérative", list(coop_by_name), key="lot_cooperative")
            certification = st.text_input("Certification (facultatif)")
            create_lot = st.form_submit_button("Enregistrer le lot")
        if create_lot:
            unit = "L" if lot_product == "OLIVE_OIL" else "kg"
            api_request("POST", "/api/v1/lots/", json={
                "lot_code": lot_code,
                "product": lot_product,
                "cooperative": coop_by_name[cooperative_id],
                "origin_governorate": origin_governorate,
                "harvest_year": harvest_year,
                "quantity": lot_quantity,
                "unit": unit,
                "certification": certification,
            })
            st.rerun()

        if lots:
            st.dataframe(pd.DataFrame(lots), use_container_width=True)
            lot_by_code = {lot["lot_code"]: lot for lot in lots}
            selected_lot = st.selectbox("Lot concerné", list(lot_by_code))
            selected_lot_id = lot_by_code[selected_lot]["id"]

            price_col, event_col = st.columns(2)
            with price_col:
                with st.form("add_market_price"):
                    market_name = st.text_input("Marché", value="Marché de gros de Sfax")
                    current_market_price = st.number_input("Prix observé par unité", min_value=0.001, value=18.0)
                    reference_market_price = st.number_input("Prix de référence", min_value=0.001, value=15.0)
                    price_source = st.text_input("Source du prix", value="Relevé de coopérative")
                    add_price = st.form_submit_button("Enregistrer le prix")
                if add_price:
                    api_request("POST", "/api/v1/market-prices/", json={
                        "lot": selected_lot_id,
                        "market_name": market_name,
                        "price_per_unit": current_market_price,
                        "reference_price_per_unit": reference_market_price,
                        "source": price_source,
                    })

            with event_col:
                with st.form("add_traceability_event"):
                    event_type = st.selectbox(
                        "Étape",
                        ["HARVEST", "PROCESSING", "STORAGE", "TRANSPORT", "QUALITY_CHECK", "EXPORT"],
                    )
                    event_location = st.text_input("Lieu (origine générale / marché / port)")
                    event_notes = st.text_input("Notes")
                    add_event = st.form_submit_button("Ajouter à la traçabilité")
                if add_event:
                    api_request("POST", "/api/v1/traceability/", json={
                        "lot": selected_lot_id,
                        "event_type": event_type,
                        "location": event_location,
                        "notes": event_notes,
                    })

            prices_response = api_request(
                "GET", f"/api/v1/market-prices/?lot_code={selected_lot}"
            )
            events_response = api_request(
                "GET", f"/api/v1/traceability/?lot_code={selected_lot}"
            )
            result_col, trace_col = st.columns(2)
            if prices_response:
                result_col.write("Alertes / relevés de prix")
                result_col.dataframe(pd.DataFrame(prices_response.json()), use_container_width=True)
            if events_response:
                trace_col.write("Historique de traçabilité")
                trace_col.dataframe(pd.DataFrame(events_response.json()), use_container_width=True)
    else:
        st.info("Créez d’abord une coopérative pour pouvoir enregistrer un lot.")
