"""Interface Streamlit : streamlit run src/ui/app.py"""

import base64
import json
import sys
from pathlib import Path
from textwrap import wrap
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Streamlit ne met que le dossier de ce fichier dans le chemin d'import.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data import CATEGORIES, FEATURES, clean, describe, label  # noqa: E402
from src.evaluate import RESULTS  # noqa: E402
from src.model import RISK_LEVELS, ChurnModel, risk_level  # noqa: E402
from src.portfolio import (  # noqa: E402
    PORTFOLIO,
    campaign,
    capture,
    interval,
    rank,
    score,
    segments,
)

INK, MUTED, RULE = "#0E2A35", "#56707A", "#D5DFE3"
PETROL, ORANGE, PALE = "#0B4F5E", "#F26419", "#A9C0C7"
SHOWN_FACTORS = 7
ROOM_FOR_VALUES = {"l": 0, "r": 36, "t": 10, "b": 0}
AUTHOR = "Souleymane Sall"
CODE = "https://github.com/Souley225/customer-churn-analysis"
LINKEDIN = "https://www.linkedin.com/in/souleymanes-sall"
CHOICES = ["Contract", "PaymentMethod", "InternetService"]
PHONE_OPTIONS = ["PhoneService", "MultipleLines"]
INTERNET_OPTIONS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]
SITUATION = ["PaperlessBilling", "SeniorCitizen", "Dependents"]
# Champs gardés d'une page à l'autre.
KEPT = ("client", "source", "tenure", *CHOICES, "services", "situation")

STYLE = f"""<style>
.block-container {{max-width:1160px; padding-top:4.5rem}}
h1 {{font-size:clamp(1.9rem,4.6vw,2.9rem)!important; letter-spacing:-.02em}}
h2 {{font-size:1.45rem!important; padding-top:1.4rem!important}}
.st-key-hero {{background:{PETROL}; border-radius:14px; padding:1.4rem 1.5rem 1rem}}
.st-key-hero * {{color:#fff}}
.figures {{display:flex; flex-wrap:wrap; gap:.6rem 2.2rem; align-items:flex-end}}
.figures b {{font:700 1.75rem/1.1 'Bricolage Grotesque',sans-serif; display:block}}
.figures div:first-child b {{font-size:3.4rem; line-height:1}}
.figures span {{font-size:.95rem; max-width:13.5rem; display:block; opacity:.92}}
.st-key-input, .st-key-reasons {{background:#fff; border:1px solid {RULE}; border-radius:14px;
  padding:1.3rem 1.4rem}}
.st-key-levers {{background:#DFEAED; border-radius:14px; padding:1.3rem 1.5rem; margin-top:.6rem}}
.st-key-input h3, .st-key-reasons h3, .st-key-levers h3 {{font-size:1.25rem!important;
  padding-top:0}}
.st-key-input [data-baseweb=select] > div, .st-key-input [data-testid=stNumberInputContainer],
.st-key-input [data-testid=stNumberInputContainer] * {{background:#F2F6F7}}
.group {{font-weight:700; font-size:.82rem; color:{MUTED}; border-top:1px solid {RULE};
  padding-top:.7rem; margin-top:.3rem}}
.call {{border-left:5px solid {ORANGE}; background:#fff; padding:.8rem 1.1rem}}
.call b {{color:{INK}}}
.lead {{font-size:1.1rem; max-width:44rem; margin:0}}
.st-key-hero {{scroll-margin-top:4.5rem}}
.st-key-waiting {{border:2px dashed #A9C0C7; border-radius:14px; padding:1.5rem}}
.st-key-waiting h3 {{font-size:1.25rem!important; padding-top:0}}
.steps {{display:grid; grid-template-columns:12rem 1fr; margin:0; max-width:52rem}}
.steps dt, .steps dd {{margin:0; padding:.8rem 0; border-top:1px solid {RULE}}}
.steps dt {{font-weight:700}}
.st-key-profile {{position:fixed; top:.6rem; right:1.2rem; width:auto; z-index:999991}}
.st-key-profile button {{width:2.75rem; height:2.75rem; min-height:0; padding:0; border-radius:50%;
  background:{PETROL}!important; color:#fff!important; border:0}}
.st-key-profile button p {{font-weight:700; font-size:.9rem}}
.st-key-profile button > div > div + div {{display:none}}
.profile a {{display:flex; align-items:center; gap:.7rem; min-height:2.75rem; color:{INK};
  text-decoration:none}}
.profile a:hover {{color:{PETROL}; text-decoration:underline}}
.profile a i {{width:1.25rem; height:1.25rem; background:currentColor}}
.profile span {{display:block; color:{MUTED}; font-size:.86rem; margin-bottom:.5rem}}
.st-key-tabs {{display:none}}
.legend span {{white-space:nowrap; margin-right:1.2rem}}
/* Certains graphiques ont une version pour écran étroit : une seule des deux est visible.
   L'autre garde sa largeur, sinon Plotly la dessine mal quand on tourne le téléphone. */
@media (min-width:601px) {{[class*=st-key-narrow-] {{position:absolute; width:100%; height:0;
  overflow:hidden; visibility:hidden}}}}
@media (max-width:600px) {{[class*=st-key-wide-] {{position:absolute; width:100%; height:0;
  overflow:hidden; visibility:hidden}}}}
/* Téléphone et petite tablette : onglets en bas, à portée de pouce. */
@media (max-width:768px) {{
  [data-testid=stHeader], [data-testid=stSidebar] {{display:none}}
  .block-container {{padding:1rem 1rem 7rem}}
  h1 {{padding:.4rem 3.4rem .6rem 0!important}}
  .st-key-hero {{scroll-margin-top:1rem}}
  .st-key-profile {{position:absolute; top:.7rem; right:1rem}}
  .steps {{grid-template-columns:1fr}}
  [data-testid=stHorizontalBlock] {{gap:1rem}}
  .steps dt {{padding-bottom:0}}
  .steps dd {{border:0; padding-top:.2rem}}
  .stButton button, .stDownloadButton button, .stLinkButton a, [data-testid=stButtonGroup] button
    {{min-height:2.75rem}}
  .st-key-tabs {{display:flex; flex-flow:row nowrap; gap:0; position:fixed; left:0; right:0;
    bottom:0; width:100%; z-index:999990; background:#fff; border-top:1px solid {RULE};
    padding:.25rem .25rem calc(.25rem + env(safe-area-inset-bottom))}}
  .st-key-tabs > * {{flex:1 1 0; min-width:0; width:auto!important}}
  .st-key-tabs a {{flex-direction:column; justify-content:center; gap:.1rem; min-height:3.2rem;
    padding:.2rem 0; background:none!important; width:100%}}
  .st-key-tabs a p {{font-size:.75rem; color:{MUTED}}}
  .st-key-tabs a span {{color:{MUTED}}}
}}
</style>"""


# Données ----------------------------------------------------------------------------------


@st.cache_resource
def load_model() -> ChurnModel:
    return ChurnModel.load()


@st.cache_data
def load_results() -> dict[str, Any]:
    return json.loads(RESULTS.read_text(encoding="utf-8"))


def customers() -> pd.DataFrame | None:
    """Le fichier que l'utilisateur a scoré, None tant qu'il ne l'a pas fait."""
    return st.session_state.get("customers")


def analysed_customers() -> pd.DataFrame:
    """Les pages d'analyse montrent les clients d'exemple tant qu'aucun fichier n'est scoré."""
    frame = customers()
    return pd.read_csv(PORTFOLIO) if frame is None else frame


def use_example() -> None:
    st.session_state.update(customers=pd.read_csv(PORTFOLIO), own_file=False)


@st.cache_data(show_spinner="Calcul du risque de chaque client")
def score_portfolio(frame: pd.DataFrame) -> pd.DataFrame:
    return score(frame, load_model())


# Mise en forme ----------------------------------------------------------------------------


def number(value: float, digits: int = 0) -> str:
    text = f"{value:,.{digits}f}".replace(",", "\u202f").replace(".", ",")
    return text.replace("-", "\u2212")


def percent(value: float, digits: int = 0) -> str:
    return number(100 * value, digits) + "\u00a0%"


def points(value: float) -> str:
    return ("+" if value > 0 else "") + number(100 * value, 1) + " pts"


def dollars(value: float) -> str:
    return number(value) + "\u00a0$"


def figures(*items: tuple[str, str]) -> None:
    cells = "".join(f"<div><b>{value}</b><span>{text}</span></div>" for value, text in items)
    st.html(f'<div class="figures">{cells}</div>')


def show(fig: go.Figure, height: int, **layout: Any) -> None:
    fig.update_layout(
        height=height,
        margin={"l": 0, "r": 10, "t": 10, "b": 0},
        font={"family": "Public Sans, sans-serif", "size": 14, "color": INK},
        separators=",\u202f",
        dragmode=False,
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel={"bgcolor": INK, "font": {"color": "#FFFFFF"}},
    )
    fig.update_xaxes(gridcolor=RULE, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor=RULE, zeroline=False, automargin=True)
    fig.update_layout(**layout)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def legend(*items: tuple[str, str], mark: str = "■") -> None:
    texts = " ".join(
        f'<span><i style="color:{color};font-style:normal">{mark}</i> {name}</span>'
        for color, name in items
    )
    st.html(f'<div class="legend">{texts}</div>')


def horizontal_bars(values: pd.Series, texts: list[str], colors: str | list[str]) -> go.Figure:
    """Barres horizontales, la première valeur en haut, chiffres écrits au bout."""
    fig = go.Figure(
        go.Bar(
            x=values,
            y=["<br>".join(wrap(str(name).replace(" :", "\u00a0:"), 18)) for name in values.index],
            orientation="h",
            text=texts,
            textposition="outside",
            cliponaxis=False,
            marker={"color": colors, "cornerradius": 4},
            width=0.6,
            hovertemplate="%{y} : %{text}<extra></extra>",
        )
    )
    fig.update_yaxes(showgrid=False, autorange="reversed")
    fig.update_xaxes(showticklabels=False, showgrid=False)
    return fig


# Page 1 : scorer un client -----------------------------------------------------------------------

BY_HAND, FROM_LIST = "Je saisis ses informations", "Je le choisis dans mon fichier"


def fill_example() -> None:
    """Remplit la fiche avec un client à risque élevé. La prédiction reste à demander."""
    st.session_state.update(
        tenure=5,
        Contract="Month-to-month",
        PaymentMethod="Electronic check",
        InternetService="Fiber optic",
        services=["PhoneService"],
        situation=["PaperlessBilling"],
    )


def customer_form() -> pd.DataFrame:
    """Fiche vide en trois groupes. Un champ obligatoire non rempli vaut None."""

    def choose(column: str) -> str | None:
        name, values = CATEGORIES[column]
        return st.selectbox(
            name,
            list(values),
            index=None,
            key=column,
            placeholder="Choisir",
            format_func=lambda v: values[v].capitalize(),
        )

    def pick(title: str, columns: list[str], key: str) -> list[str]:
        kept = [column for column in st.session_state.get(key, []) if column in columns]
        st.session_state[key] = kept
        return st.pills(title, columns, selection_mode="multi", key=key, format_func=label)

    def group(title: str) -> None:
        st.html(f'<div class="group">{title}</div>')

    group("Abonnement")
    customer: dict[str, Any] = {
        "tenure": st.number_input(
            "Ancienneté (mois)", 0, 600, value=None, key="tenure", placeholder="Par exemple 5"
        )
    }
    customer["Contract"] = choose("Contract")
    customer["PaymentMethod"] = choose("PaymentMethod")

    group("Services")
    customer["InternetService"] = choose("InternetService")
    options = INTERNET_OPTIONS if customer["InternetService"] != "No" else []
    chosen = pick("Options souscrites", PHONE_OPTIONS + options, "services")
    if "PhoneService" not in chosen:
        chosen = [column for column in chosen if column != "MultipleLines"]

    group("Profil")
    chosen = [*chosen, *pick("Situation", SITUATION, "situation")]
    for column in CATEGORIES:
        customer.setdefault(column, "Yes" if column in chosen else "No")
    return pd.DataFrame([customer])


def render_risk(customer: pd.DataFrame) -> None:
    model = load_model()
    risk = float(model.predict(customer)[0])
    with st.container(key="hero"):
        items = [
            (percent(risk), f"de risque de départ, niveau {risk_level(risk)}"),
            (percent(model.average_risk), "de risque pour un client au profil moyen"),
        ]
        if "MonthlyCharges" in customer:
            revenue = float(customer["MonthlyCharges"].iloc[0])
            items.append((dollars(risk * revenue), f"menacés sur {dollars(revenue)} par mois"))
        figures(*items)


def main_reasons(effects: pd.Series, raised: bool) -> str:
    """Titre qui nomme les deux critères les plus forts dans le sens du résultat."""
    ordered = effects.sort_values(ascending=not raised)
    names = [label(str(name)) for name in ordered.index[:2]]
    names = [name if name == "Internet" else name.lower() for name in names]
    return f"Ce qui fait {'monter' if raised else 'baisser'} son risque\u00a0: {' et '.join(names)}"


def render_explanation(customer: pd.DataFrame) -> None:
    model = load_model()
    effects = model.explain(customer).iloc[0].sort_values(key=abs, ascending=False)
    values = clean(customer).iloc[0]
    risk = float(model.predict(customer)[0])
    st.subheader(main_reasons(effects, risk >= model.average_risk))
    st.write(
        f"On part du client au profil moyen, {percent(model.average_risk)} de risque. Chaque barre "
        f"ajoute ou retire des points, jusqu'aux {percent(risk)} de ce client."
    )
    main = effects.iloc[:SHOWN_FACTORS].copy()
    main.index = pd.Index([describe(str(name), values[name]) for name in main.index])
    main[f"{len(effects) - SHOWN_FACTORS} autres critères"] = effects.iloc[SHOWN_FACTORS:].sum()
    fig = horizontal_bars(
        main, [points(v) for v in main], [ORANGE if v > 0 else PETROL for v in main]
    )
    fig.add_vline(x=0, line={"color": INK, "width": 1})
    reach = main.abs().max() * 1.6
    fig.update_xaxes(range=[min(main.min() * 1.6, -reach / 2), max(main.max() * 1.6, reach / 3)])
    legend((ORANGE, "augmente le risque"), (PETROL, "réduit le risque"))
    with st.container(key="wide-reasons"):
        show(fig, 380)
    with st.container(key="narrow-reasons"):
        show(go.Figure(fig).update_traces(text=[points(v).removesuffix(" pts") for v in main]), 380)


def render_tenure(customer: pd.DataFrame) -> None:
    months = pd.Series(range(73), name="tenure")
    path = customer.loc[customer.index.repeat(len(months))].reset_index(drop=True)
    risks = 100 * load_model().predict(path.assign(tenure=months))
    now = min(int(clean(customer)["tenure"].iloc[0]), 72)
    later = min(now + 12, 72)
    if later > now:
        st.subheader(
            f"Dans {later - now} mois, sans rien changer\u00a0: {percent(risks[later] / 100)}"
        )
    else:
        st.subheader("Son risque selon l'ancienneté")
    fig = go.Figure(
        go.Scatter(
            x=months,
            y=risks,
            line={"color": PETROL, "width": 3},
            hovertemplate="%{x} mois : %{y:.0f} %<extra></extra>",
        )
    )
    fig.add_scatter(
        x=[now],
        y=[risks[now]],
        mode="markers+text",
        marker={"size": 13, "color": ORANGE},
        text=["aujourd'hui"],
        textposition="top right" if now < 50 else "top left",
        hoverinfo="skip",
    )
    fig.update_xaxes(title="Ancienneté (mois)", showgrid=False)
    fig.update_yaxes(ticksuffix=" %", range=[0, max(risks) * 1.25])
    show(fig, 260)


def render_offers(customer: pd.DataFrame) -> None:
    model = load_model()
    risk = float(model.predict(customer)[0])
    offers = model.compare_offers(customer).sort_values()
    offers = offers[offers < risk - 0.005]
    if offers.empty:
        st.subheader("Aucune offre étudiée ne réduit nettement son risque")
        return
    st.subheader(f"{offers.index[0]}\u00a0: son risque tomberait à {percent(offers.iloc[0])}")
    bars = pd.concat([pd.Series({"Aujourd'hui": risk}), offers])
    fig = horizontal_bars(bars, [percent(v) for v in bars], [ORANGE] + [PETROL] * len(offers))
    fig.update_xaxes(range=[0, bars.max() * 1.15])
    show(fig, 60 + 45 * len(bars), margin=ROOM_FOR_VALUES)
    st.caption("Risque prédit d'après les clients qui ont déjà cette offre.")


def predict_by_hand() -> pd.DataFrame | None:
    st.button("Remplir avec un exemple", icon=":material/edit_note:", on_click=fill_example)
    customer = customer_form()
    if st.button("Prédire son risque", type="primary", width="stretch"):
        missing = [label(column) for column in ["tenure", *CHOICES] if customer[column].isna()[0]]
        if missing:
            st.warning(f"Il manque : {', '.join(missing)}.")
        else:
            st.session_state.update(predicted=customer, show_result=True)
    # Une fiche modifiée après coup n'a plus de résultat : il faut relancer la prédiction.
    return customer if customer.equals(st.session_state.get("predicted")) else None


def choose_from_file(frame: pd.DataFrame) -> pd.DataFrame | None:
    portfolio = score_portfolio(frame)
    names = rank(portfolio, "risk")["client"].tolist()
    if st.session_state.get("client") not in names:
        st.session_state["client"] = None
    name = st.selectbox(
        "Numéro de client, du plus au moins risqué",
        names,
        index=None,
        key="client",
        placeholder="Choisir",
    )
    if name is None:
        return None
    customer = frame[(portfolio["client"] == name).to_numpy()].head(1)
    profile = clean(customer).iloc[0]
    st.table(
        pd.Series(
            {
                label(column): f"{profile[column]} mois"
                if column == "tenure"
                else CATEGORIES[column][1][profile[column]]
                for column in FEATURES
            },
            name="Valeur",
        )
    )
    return customer


def choose_customer() -> pd.DataFrame | None:
    """Le client à expliquer, None tant que l'utilisateur n'a rien demandé."""
    frame = customers()
    if frame is None:
        return predict_by_hand()
    source = st.radio(
        "Quel client ?",
        [BY_HAND, FROM_LIST],
        horizontal=True,
        key="source",
        label_visibility="collapsed",
    )
    return predict_by_hand() if source == BY_HAND else choose_from_file(frame)


def customer_page() -> None:
    """Saisie à gauche, réponse à droite une fois demandée, leviers en dessous."""
    st.title("Ce client va-t-il partir ?")
    st.html(
        '<p class="lead">Décrivez le client d\'un opérateur télécom. Le modèle prédit son risque '
        "de départ, l'explique et compare les offres qui pourraient le retenir.</p>"
    )
    left, right = st.columns([5, 7], gap="medium")
    with left, st.container(key="input"):
        st.subheader("Le client")
        customer = choose_customer()
    if customer is None:
        with right, st.container(key="waiting"):
            if "predicted" in st.session_state:
                st.subheader("La fiche a changé")
                st.write("Relancez la prédiction pour voir le nouveau résultat.")
            else:
                st.subheader("Le résultat s'affichera ici")
                st.write(
                    "Remplissez la fiche, ou partez de l'exemple, puis demandez la prédiction."
                )
        return
    with right:
        render_risk(customer)
        with st.container(key="reasons"):
            render_explanation(customer)
    with st.container(key="levers"):
        offers, time = st.columns(2, gap="large")
        with offers:
            render_offers(customer)
        with time:
            render_tenure(customer)
    if st.session_state.pop("show_result", False):
        # Le bouton est en bas de la fiche : sans cela, le résultat reste hors de l'écran.
        st.html(
            "<script>document.querySelector('.st-key-hero').scrollIntoView()</script>",
            unsafe_allow_javascript=True,
        )


# Page 2 : scorer un fichier ---------------------------------------------------------------

LEVEL_COLORS = {"élevé": ORANGE, "modéré": "#F9B98F", "faible": PALE}


def say_source(frame: pd.DataFrame) -> None:
    st.caption(
        "Calculé sur votre fichier."
        if st.session_state.get("own_file")
        else f"Fichier d'exemple : {number(len(frame))} clients d'un opérateur télécom, données "
        "d'IBM. Le modèle ne les a pas vus pendant son entraînement."
    )
    if customers() is None:
        st.caption("Pour analyser vos clients, chargez-les dans « Scorer un fichier ».")


def choose_file() -> None:
    """Le score se calcule quand l'utilisateur envoie un fichier ou prend l'exemple."""
    uploaded = st.file_uploader("Votre fichier CSV, un client par ligne", type="csv")
    st.write("Pas de fichier sous la main ? Essayez avec 1 409 clients d'exemple.")
    with st.container(horizontal=True):
        st.button("Scorer le fichier d'exemple", type="primary", on_click=use_example)
        st.download_button(
            "Télécharger l'exemple", PORTFOLIO.read_bytes(), "clients.csv", "text/csv"
        )
    st.caption("Votre fichier doit avoir les mêmes colonnes que l'exemple.")
    if uploaded is None:
        return
    try:
        frame = pd.read_csv(uploaded)
        if frame.empty:
            raise ValueError("Le fichier ne contient aucun client")
        clean(frame)
    except (ValueError, UnicodeDecodeError) as error:
        st.error(f"Fichier illisible. {error}")
        return
    st.session_state.update(customers=frame, own_file=True)
    st.rerun()


def forget_file() -> None:
    del st.session_state["customers"]


def batch_page() -> None:
    st.title("Scorer un fichier de clients")
    frame = customers()
    if frame is None:
        choose_file()
        return
    portfolio = score_portfolio(frame)
    ranked = rank(portfolio, "risk")
    levels = ranked["level"].value_counts().reindex(list(RISK_LEVELS), fill_value=0)
    with st.container(key="hero"):
        figures(
            (number(levels["élevé"]), f"clients à risque élevé, sur {number(len(ranked))}"),
            (number(levels["modéré"]), "à risque modéré"),
            (number(levels["faible"]), "à risque faible"),
            (percent(ranked["risk"].mean()), "de risque moyen"),
        )
    say_source(frame)
    st.button("Choisir un autre fichier", on_click=forget_file)

    st.header("Comment les risques se répartissent")
    fig = go.Figure()
    for name, color in LEVEL_COLORS.items():
        fig.add_histogram(
            x=100 * ranked.loc[ranked["level"] == name, "risk"],
            xbins={"start": 0, "end": 100, "size": 5},
            marker={"color": color, "line": {"color": "#F2F6F7", "width": 2}},
            hovertemplate="%{x} % de risque : %{y} clients<extra></extra>",
        )
    fig.update_xaxes(title="Risque de départ", ticksuffix=" %", range=[0, 100], showgrid=False)
    fig.update_yaxes(title="Clients")
    legend(*((color, name) for name, color in LEVEL_COLORS.items()))
    show(fig, 270, barmode="stack")

    st.header("Le score de chaque client")
    st.write("Cochez une ligne pour voir d'où vient son score.")
    table = pd.DataFrame(
        {
            "Client": ranked["client"],
            "Risque": 100 * ranked["risk"],
            "Niveau": ranked["level"].str.capitalize(),
            "Premier facteur de risque": ranked["cause"],
        }
    )
    picked = st.dataframe(
        table,
        hide_index=True,
        height=380,
        width="stretch",
        on_select="rerun",
        selection_mode="single-row",
        key="batch",
        column_config={
            "Risque": st.column_config.ProgressColumn(format="%.0f %%", min_value=0, max_value=100)
        },
    )
    st.download_button(
        "Télécharger les scores (CSV)",
        table.round(1).to_csv(index=False).encode("utf-8-sig"),
        "scores.csv",
        "text/csv",
    )
    if picked["selection"]["rows"]:
        name = ranked["client"].iloc[picked["selection"]["rows"][0]]
        customer = frame[(portfolio["client"] == name).to_numpy()].head(1)
        st.header(f"D'où vient le score du client {name}")
        with st.container(key="reasons"):
            render_explanation(customer)
        if st.button("Ouvrir sa fiche complète"):
            st.session_state.update(client=name, source=FROM_LIST)
            st.switch_page(PAGES["customer"])


# Page 3 : qui appeler ---------------------------------------------------------------------


def ribbon(ranked: pd.DataFrame, capacity: int) -> None:
    """Tous les clients de gauche à droite, du plus au moins prioritaire."""
    known = ranked["left"].notna().all()
    step = max(len(ranked) // 120, 1)
    groups = ranked.groupby(ranked.index // step)
    rate = groups["left" if known else "risk"].mean()
    start = groups["risk"].size().cumsum() - groups["risk"].size() / 2
    fig = go.Figure(
        go.Heatmap(
            z=[100 * rate],
            x=start,
            y=[""],
            colorscale=[[0, "#1C6070"], [0.35, "#7E6A55"], [1, "#FF7A2B"]],
            zmin=0,
            zmax=100,
            showscale=False,
            xgap=1,
            hovertemplate="%{z:.0f} % de départs<extra></extra>",
        )
    )
    fig.add_shape(
        type="rect",
        x0=0,
        x1=capacity,
        y0=-0.62,
        y1=0.62,
        line={"color": "#FFFFFF", "width": 2},
    )
    fig.update_xaxes(range=[-len(ranked) * 0.004, len(ranked) * 1.004], visible=False)
    fig.update_yaxes(visible=False, range=[-0.7, 0.7])
    show(fig, 96, margin={"l": 0, "r": 0, "t": 4, "b": 0})
    legend = "départs réels" if known else "risque prédit"
    st.caption(
        f"Chaque trait représente {step} clients, du plus au moins prioritaire. Plus il est "
        f"orange, plus il y a de {legend}. Le cadre blanc est votre liste d'appels."
        if step > 1
        else f"Un trait par client, du plus au moins prioritaire. Orange : {legend}."
    )


def render_campaign(ranked: pd.DataFrame, capacity: int) -> None:
    st.header("Combien d'appels valent le coup ?")
    st.write("Entrez vos propres chiffres.")
    left, middle, right = st.columns(3, gap="large")
    cost = left.number_input("Coût d'un client contacté ($)", 0, 500, 30, 5)
    success = middle.slider("Départs évités grâce au contact", 1, 60, 20, format="%d %%") / 100
    months = right.slider("Mois payés par un client gardé", 1, 36, 12)
    gain = campaign(ranked, cost, success, months)
    best = int(gain.idxmax()) + 1 if gain.max() > 0 else 0
    if best:
        st.html(
            f'<div class="call">Avec ces hypothèses, le gain net est de <b>'
            f"{dollars(gain.iloc[capacity - 1])}</b> pour {number(capacity)} appels. Il atteint "
            f"son maximum, <b>{dollars(gain.max())}</b>, à <b>{number(best)} appels</b>. Au-delà, "
            "un appel coûte plus qu'il ne rapporte.</div>"
        )
    else:
        st.html('<div class="call">Avec ces hypothèses, aucun appel n\'est rentable.</div>')
    fig = go.Figure(
        go.Scatter(
            x=gain.index + 1,
            y=gain,
            line={"color": PETROL, "width": 3},
            hovertemplate="%{x} appels : %{y:,.0f} $<extra></extra>",
        )
    )
    fig.add_hline(y=0, line={"color": INK, "width": 1})
    fig.add_scatter(
        x=[capacity],
        y=[gain.iloc[capacity - 1]],
        mode="markers+text",
        marker={"size": 13, "color": ORANGE},
        text=["votre liste"],
        textposition="bottom center",
        hoverinfo="skip",
    )
    fig.update_xaxes(title="Clients appelés", showgrid=False)
    fig.update_yaxes(ticksuffix=" $", tickformat=",.0f")
    show(fig, 300)


def call_page() -> None:
    st.title("Qui appeler en premier ?")
    frame = analysed_customers()
    portfolio = score_portfolio(frame)
    money = bool(portfolio["revenue"].notna().all())
    left, right = st.columns([3, 2], gap="large")
    size = len(portfolio)
    capacity = (
        left.slider(
            "Combien de clients l'équipe peut-elle appeler ?",
            1,
            size,
            max(size // 5, 1),
        )
        if size > 1
        else 1
    )
    orders = {"Revenu menacé": "at_stake", "Risque de départ": "risk"}
    order = right.radio(
        "Classer par", list(orders) if money else ["Risque de départ"], horizontal=True
    )
    ranked = rank(portfolio, orders[order])
    chosen = ranked.head(capacity)
    known = bool(ranked["left"].notna().all())
    covered = capture(ranked).iloc[capacity - 1]

    with st.container(key="hero"):
        verb = "réellement parti" if known else "menacé"
        items = [
            (
                percent(covered["revenue"] if money else covered["departures"]),
                f"du revenu {verb} se trouve dans votre liste"
                if money
                else "des départs attendus se trouvent dans votre liste",
            ),
            (f"{number(capacity)} appels", f"soit {percent(capacity / size)} des clients"),
        ]
        if money:
            items.append((dollars(chosen["at_stake"].sum()), "de revenu mensuel menacé, en liste"))
        if known:
            items.append(
                (
                    f"{percent(chosen['left'].mean())}",
                    f"des clients de la liste sont partis, contre {percent(ranked['left'].mean())} "
                    "dans tout le portefeuille",
                )
            )
        figures(*items)
        ribbon(ranked, capacity)

    st.header("La liste d'appels")
    reasons = chosen["cause"].str.replace(r"^Ancienneté : .*", "Client récent", regex=True)
    common = reasons.value_counts(normalize=True).head(3)
    st.write(
        "Ce qui pèse le plus dans leur risque : "
        + ", ".join(f"**{name}** ({percent(share)})" for name, share in common.items())
        + ". Cochez une ligne pour ouvrir la fiche du client."
    )
    table = pd.DataFrame(
        {
            "Client": chosen["client"],
            "Risque": 100 * chosen["risk"],
            "Revenu mensuel": chosen["revenue"],
            "Revenu menacé": chosen["at_stake"],
            "Premier facteur": chosen["cause"],
            "Contrat": chosen["Contract"],
            "Ancienneté": chosen["months"],
        }
    )
    if not money:
        table = table.drop(columns=["Revenu mensuel", "Revenu menacé"])
    picked = st.dataframe(
        table,
        hide_index=True,
        height=380,
        width="stretch",
        on_select="rerun",
        selection_mode="single-row",
        key="calls",
        column_config={
            "Risque": st.column_config.ProgressColumn(format="%.0f %%", min_value=0, max_value=100),
            "Revenu mensuel": st.column_config.NumberColumn(format="%.0f $"),
            "Revenu menacé": st.column_config.NumberColumn(
                format="%.0f $", help="Revenu mensuel multiplié par le risque de départ"
            ),
            "Ancienneté": st.column_config.NumberColumn(format="%d mois"),
        },
    )
    st.download_button(
        "Télécharger la liste (CSV)",
        table.round(2).to_csv(index=False).encode("utf-8-sig"),
        "liste_appels.csv",
        "text/csv",
    )
    if picked["selection"]["rows"]:
        if customers() is None:
            use_example()
        st.session_state["client"] = table.iloc[picked["selection"]["rows"][0]]["Client"]
        st.session_state["source"] = FROM_LIST
        st.switch_page(PAGES["customer"])

    if money:
        render_campaign(ranked, capacity)
    say_source(frame)


# Page 4 : où ça part ----------------------------------------------------------------------


def loss_map(groups: pd.DataFrame, narrow: bool = False) -> go.Figure:
    """Largeur : poids dans le revenu. Hauteur : part perdue. Surface : argent perdu."""
    ordered = groups.sort_values("rate", ascending=False)
    loss_rate = ordered["lost_revenue"] / ordered["revenue"]
    width = 100 * ordered["revenue_share"]
    start = width.cumsum() - width
    names = [f"{internet}, {contract}" for contract, internet in ordered.index]
    fig = go.Figure(
        go.Bar(
            x=start,
            y=100 * loss_rate,
            width=width,
            offset=0,
            marker={
                "color": [ORANGE if share > 0.1 else PALE for share in ordered["loss_share"]],
                "line": {"color": "#F2F6F7", "width": 2},
            },
            customdata=list(
                zip(names, ordered["lost_revenue"], ordered["customers"], width, strict=True)
            ),
            hovertemplate="%{customdata[0]}<br>%{y:.0f} % du revenu perdu, soit "
            "%{customdata[1]:,.0f} $ par mois<br>%{customdata[2]} clients, "
            "%{customdata[3]:.0f} % du revenu<extra></extra>",
        )
    )
    for name, x, span, y, share in zip(
        names, start, width, loss_rate, ordered["loss_share"], strict=True
    ):
        if share > 0.1:
            fig.add_annotation(
                x=x if narrow else x + span / 2,
                xanchor="left" if narrow else "center",
                align="left" if narrow else "center",
                y=100 * y,
                yanchor="bottom",
                text=f"<b>{name.replace(', ', '<br>') if narrow or span < 25 else name}</b>"
                f"<br>{percent(share)} des pertes",
                showarrow=False,
                font={"size": 12},
            )
    fig.update_xaxes(title="Part du revenu mensuel", ticksuffix=" %", range=[0, 100])
    fig.update_yaxes(title="Part de ce revenu perdue", ticksuffix=" %", range=[0, 72])
    return fig


def rate_table(
    rates: list[list[float]], columns: list[str], rows: list[str], text: list[list[str]]
) -> go.Figure:
    fig = go.Figure(
        go.Heatmap(
            z=rates,
            x=columns,
            y=rows,
            text=text,
            texttemplate="%{text}",
            colorscale=[[0, "#E3ECEF"], [0.4, "#F9C3A2"], [1, ORANGE]],
            zmin=0,
            zmax=60,
            showscale=False,
            xgap=3,
            ygap=3,
            hoverinfo="skip",
        )
    )
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, side="top")
    return fig


def loss_page() -> None:
    frame = analysed_customers()
    portfolio = score_portfolio(frame)
    known = bool(portfolio["left"].notna().all())
    money = bool(portfolio["revenue"].notna().all())
    word = "perdu" if known else "menacé"
    st.title("Où perd-on les clients ?")
    if money:
        groups = segments(portfolio, ["Contract", "InternetService"])
        contract, internet = groups.index[0]
        top = groups.iloc[0]
        with st.container(key="hero"):
            figures(
                (
                    percent(top["loss_share"]),
                    f"du revenu {word} vient d'un seul groupe : Internet {internet}, {contract}",
                ),
                (percent(top["revenue_share"]), "du revenu total, c'est le poids de ce groupe"),
                (
                    dollars(groups["lost_revenue"].sum()),
                    f"de revenu mensuel {word}, sur {dollars(groups['revenue'].sum())}",
                ),
            )
        st.header("La carte des pertes")
        st.write("La surface de chaque bloc est l'argent perdu. En orange, plus de 10 % du total.")
        for size in ("wide", "narrow"):
            with st.container(key=f"{size}-losses"):
                show(loss_map(groups, narrow=size == "narrow"), 430, bargap=0)
        with st.expander("Tous les groupes"):
            table = groups.reset_index()
            for column in ("rate", "revenue_share", "loss_share"):
                table[column] *= 100
            table = table.set_axis(
                [
                    "Contrat",
                    "Internet",
                    "Clients",
                    "Départs (%)",
                    "Revenu mensuel ($)",
                    f"Revenu {word} ($)",
                    "Part du revenu (%)",
                    "Part des pertes (%)",
                ],
                axis=1,
            )
            st.dataframe(
                table.style.format(precision=0, thousands=" "), hide_index=True, width="stretch"
            )

    st.header("À quel moment partent-ils ?")
    st.write("Part de clients partis selon l'ancienneté et le contrat.")
    cells = segments(portfolio, ["Contract", "tenure"])["rate"].unstack()
    sizes = segments(portfolio, ["Contract", "tenure"])["customers"].unstack().fillna(0)
    contracts = [name for name in CATEGORIES["Contract"][1].values() if name in cells.index]
    cells, sizes = cells.loc[contracts], sizes.loc[contracts]
    shown = 100 * cells.where(sizes >= 10)
    text = [
        [
            f"{percent(rate / 100)}<br>{int(size)} clients"
            if size >= 10
            else "trop peu<br>de clients"
            for rate, size in zip(rates, counts, strict=True)
        ]
        for rates, counts in zip(shown.to_numpy(), sizes.to_numpy(), strict=True)
    ]
    periods = list(cells.columns.astype(str))
    names = [name.capitalize() for name in contracts]
    with st.container(key="wide-tenure"):
        show(rate_table(shown.to_numpy().tolist(), periods, names, text), 260)
    with st.container(key="narrow-tenure"):
        # Trois contrats tiennent dans la largeur d'un téléphone, pas cinq périodes.
        flipped = [list(row) for row in zip(*text, strict=True)]
        heads = [name.replace(" ", "<br>", 1) for name in names]
        fig = rate_table(shown.to_numpy().T.tolist(), heads, periods, flipped)
        show(fig.update_traces(textfont={"size": 11}), 340)

    st.header("Comparer les groupes")
    column = st.selectbox("Variable", ["tenure", *CATEGORIES], format_func=label)
    table = segments(portfolio, [column])
    table = (
        table.sort_index()
        if column == "tenure"
        else table.reindex([v for v in CATEGORIES[column][1].values() if v in table.index])
    )
    low, high = interval(table["rate"], table["customers"])
    names = [
        f"{str(name).capitalize()} ({n})"
        for name, n in zip(table.index, table["customers"], strict=True)
    ]
    average = segments(portfolio.assign(all="tous"), ["all"])["rate"].iloc[0]
    fig = go.Figure(
        go.Scatter(
            x=100 * table["rate"],
            y=names,
            mode="markers",
            marker={
                "size": 14,
                "color": [ORANGE if rate > average else PETROL for rate in table["rate"]],
            },
            error_x={
                "type": "data",
                "symmetric": False,
                "array": 100 * (high - table["rate"]),
                "arrayminus": 100 * (table["rate"] - low),
                "color": MUTED,
                "thickness": 2,
                "width": 0,
            },
            hovertemplate="%{y} : %{x:.0f} %<extra></extra>",
        )
    )
    fig.add_vline(
        x=100 * average,
        line={"color": INK, "dash": "dot", "width": 1},
        annotation_text=f"moyenne {percent(average)}",
        annotation_position="top",
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(ticksuffix=" %", rangemode="tozero")
    show(fig, 90 + 52 * len(table), margin={"l": 0, "r": 10, "t": 26, "b": 0})
    st.caption(
        "Trait : intervalle à 95 %. Entre parenthèses, le nombre de clients."
        if known
        else "Votre fichier ne dit pas qui est parti : ces taux sont ceux que le modèle prédit."
    )
    say_source(frame)


# Page 5 : le projet -----------------------------------------------------------------------


def project_page() -> None:
    results = load_results()
    st.title("Le projet")
    st.html(
        '<p class="lead">Prédire le départ des clients d\'un opérateur télécom, de la préparation '
        "des données à la mise en ligne. Projet de data science et de machine learning réalisé "
        f"par {AUTHOR}.</p>"
    )
    with st.container(horizontal=True):
        st.link_button("Code sur GitHub", CODE)
        st.link_button("LinkedIn", LINKEDIN)

    st.header("Peut-on se fier au score ?")
    with st.container(key="hero"):
        figures(
            (
                percent(results["churners_in_top_20_pct"]),
                "des départs sont dans les 20 % de clients jugés les plus risqués",
            ),
            (
                f"{percent(results['average_predicted_risk'], 1)}",
                f"de départs prédits, pour {percent(results['churn_rate'], 1)} réels",
            ),
            (
                number(results["auc"], 2),
                "d'AUC : la chance de classer un client parti devant un client resté",
            ),
        )
    st.caption(
        f"Mesures sur {number(results['customers'])} clients que le modèle n'a pas vus pendant "
        "l'entraînement."
    )

    st.header("Un risque de 60 % veut-il dire 60 % ?")
    st.write(
        "Les clients sont rangés en dix groupes, du moins au plus risqué. Si le modèle est juste, "
        "les points sont sur la diagonale."
    )
    deciles = pd.DataFrame(results["calibration"])
    low, high = interval(deciles["observed"], deciles["customers"])
    fig = go.Figure()
    fig.add_scatter(
        x=[0, 100], y=[0, 100], mode="lines", line={"color": MUTED, "dash": "dot"}, hoverinfo="skip"
    )
    fig.add_scatter(
        x=100 * deciles["predicted"],
        y=100 * deciles["observed"],
        mode="markers",
        marker={"size": 13, "color": PETROL},
        error_y={
            "type": "data",
            "symmetric": False,
            "array": 100 * (high - deciles["observed"]),
            "arrayminus": 100 * (deciles["observed"] - low),
            "color": PALE,
            "thickness": 3,
            "width": 0,
        },
        hovertemplate="Prédit : %{x:.0f} %<br>Réel : %{y:.0f} %<extra></extra>",
    )
    fig.update_xaxes(title="Risque prédit", ticksuffix=" %", range=[-2, 90])
    fig.update_yaxes(title="Départs réels", ticksuffix=" %", range=[-2, 90])
    show(fig, 420)
    st.caption("Trait vertical : intervalle à 95 %.")

    st.header("Voit-il juste dans chaque groupe ?")
    importance = pd.Series(results["importance"]).sort_values(ascending=False)
    column = st.selectbox("Variable", list(importance.index), format_func=label)
    groups = pd.DataFrame(results["groups"][column])
    names = [
        f"{group.capitalize()} ({n})"
        for group, n in zip(groups["group"], groups["customers"], strict=True)
    ]
    fig = go.Figure()
    for name, real, expected in zip(names, groups["observed"], groups["predicted"], strict=True):
        fig.add_shape(
            type="line",
            x0=100 * real,
            x1=100 * expected,
            y0=name,
            y1=name,
            line={"color": PALE, "width": 4},
        )
    for key, name, color in (("observed", "réel", ORANGE), ("predicted", "prédit", PETROL)):
        fig.add_scatter(
            x=100 * groups[key],
            y=names,
            name=name,
            mode="markers",
            marker={"size": 14, "color": color},
            hovertemplate="%{y}, " + name + " : %{x:.0f} %<extra></extra>",
        )
    fig.update_xaxes(ticksuffix=" %", rangemode="tozero")
    fig.update_yaxes(autorange="reversed")
    legend((ORANGE, "départs réels"), (PETROL, "départs prédits"), mark="●")
    show(fig, 80 + 50 * len(groups))

    st.header("Sur quoi s'appuie-t-il ?")
    st.write("Écart moyen que chaque variable crée dans le risque prédit.")
    fig = horizontal_bars(
        importance.rename(index=label), [points(v).lstrip("+") for v in importance], PETROL
    )
    fig.update_xaxes(range=[0, importance.max() * 1.2])
    show(fig, 500, margin=ROOM_FOR_VALUES)
    st.caption(
        "Les montants facturés, le sexe et la vie en couple ne sont pas utilisés : "
        "les retirer ne change pas la qualité des prédictions. "
        f"Le niveau « élevé » commence à {percent(RISK_LEVELS['élevé'])} : "
        f"{percent(results['churn_rate_in_high_risk'])} de ces clients sont vraiment partis."
    )

    st.header("Le modèle")
    st.write(
        "C'est une régression logistique, avec une courbe pour l'ancienneté car le risque chute "
        "surtout les premiers mois. LightGBM, plus complexe, ne fait pas mieux en validation "
        "croisée. La régression additionne un effet par critère : on peut donc expliquer chaque "
        "prédiction exactement, sans approximation."
    )
    st.write(
        "Le modèle décrit des associations. Les clients engagés deux ans partent moins, mais "
        "les données ne disent pas si proposer ce contrat à un client risqué le retiendrait."
    )

    st.header("De l'entraînement à la mise en ligne")
    steps = {
        "Données": "Une commande télécharge les 7 043 clients publiés par IBM. Les valeurs "
        "inconnues sont refusées.",
        "Entraînement": "Une commande entraîne le modèle sur 80 % des clients. Une autre le "
        "mesure sur les 20 % restants et enregistre les chiffres de cette page.",
        "Contrôles": "À chaque modification, GitHub Actions vérifie le style, les types et "
        "lance les tests.",
        "Mise en ligne": "Si tout passe, Render publie la nouvelle version.",
        "API": "Le modèle répond aussi à d'autres programmes par une API FastAPI, à lancer "
        "depuis le dépôt.",
    }
    rows = "".join(f"<dt>{name}</dt><dd>{text}</dd>" for name, text in steps.items())
    st.html(f'<dl class="steps">{rows}</dl>')
    st.caption(
        "Python, pandas, NumPy, SciPy, scikit-learn, Streamlit, Plotly, FastAPI, pytest, ruff, "
        "mypy, GitHub Actions"
    )


PAGES = {
    "customer": st.Page(customer_page, title="Scorer un client", default=True),
    "batch": st.Page(batch_page, title="Scorer un fichier", url_path="fichier"),
    "calls": st.Page(call_page, title="Qui appeler", url_path="appels"),
    "losses": st.Page(loss_page, title="Où ça part", url_path="pertes"),
    "project": st.Page(project_page, title="Le projet", url_path="projet"),
}
# Nom court et icône de chaque page dans la barre du téléphone.
TABS = {
    "customer": ("Client", "person"),
    "batch": ("Fichier", "upload_file"),
    "calls": ("Appels", "call"),
    "losses": ("Pertes", "trending_down"),
    "project": ("Projet", "info"),
}


def profile_menu() -> None:
    """Rond en haut à droite de chaque page. Il ouvre les liens de l'auteur."""
    links = ""
    for name, link, icon in (
        ("LinkedIn", LINKEDIN, "linkedin"),
        ("Code sur GitHub", CODE, "github"),
    ):
        image = base64.b64encode(Path(f"assets/{icon}.svg").read_bytes()).decode()
        links += (
            f'<a href="{link}" target="_blank" rel="noopener"><i style="mask:'
            f'url(data:image/svg+xml;base64,{image}) center/contain no-repeat"></i>{name}</a>'
        )
    initials = "".join(word[0] for word in AUTHOR.split())
    with st.container(key="profile"), st.popover(initials):
        st.html(f'<div class="profile"><b>{AUTHOR}</b><span>Auteur du projet</span>{links}</div>')


def phone_tabs(current: Any) -> None:
    with st.container(key="tabs"):
        for key, (name, icon) in TABS.items():
            st.page_link(PAGES[key], label=name, icon=f":material/{icon}:")
    for place, page in enumerate(PAGES.values(), start=1):
        if page is current:
            active = f".st-key-tabs > :nth-child({place}) a"
            st.html(f"<style>{active} p, {active} span {{color:{PETROL}; font-weight:700}}</style>")


def main() -> None:
    st.set_page_config(page_title="Risque de départ client", page_icon="📉", layout="wide")
    st.html(STYLE)
    # Réaffecter garde ces choix d'une page à l'autre.
    for key in KEPT:
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]
    page = st.navigation(list(PAGES.values()), position="top")
    profile_menu()
    page.run()
    phone_tabs(page)


main()
