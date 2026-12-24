"""Interface Streamlit : streamlit run src/ui/app.py"""

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Streamlit ne met que le dossier de ce fichier dans le chemin d'import.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data import CATEGORIES, clean, describe, label  # noqa: E402
from src.evaluate import RESULTS  # noqa: E402
from src.model import RISK_LEVELS, ChurnModel, risk_level  # noqa: E402

INK, MUTED, GRID = "#111111", "#6B6B6B", "#E4DFD6"
RAISES, LOWERS = "#B3261E", "#2F6DB5"
SAMPLE = Path("data/synthetic_customers.csv")
SHOWN_FACTORS = 7
INTERNET_OPTIONS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


@st.cache_resource
def load_model() -> ChurnModel:
    return ChurnModel.load()


@st.cache_data
def load_results() -> dict[str, Any]:
    return json.loads(RESULTS.read_text(encoding="utf-8"))


def percent(value: float, digits: int = 0) -> str:
    return f"{100 * value:.{digits}f} %".replace(".", ",")


def points(value: float) -> str:
    return f"{100 * value:+.1f} pts".replace(".", ",").replace("-", "−")


def show(fig: go.Figure, height: int, **layout: Any) -> None:
    fig.update_layout(
        height=height,
        margin={"l": 0, "r": 10, "t": 10, "b": 0},
        font={"size": 14, "color": INK},
        separators=", ",
        dragmode=False,
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0},
        **layout,
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, tickfont_color=MUTED)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def horizontal_bars(values: pd.Series, texts: list[str], colors: str | list[str]) -> go.Figure:
    """Barres horizontales, la première valeur en haut, chiffres écrits au bout."""
    fig = go.Figure(
        go.Bar(
            x=values,
            y=values.index,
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


def customer_form() -> pd.DataFrame:
    """Fiche client en trois groupes : abonnement, services, profil."""

    def choose(column: str, index: int = 0) -> str:
        name, values = CATEGORIES[column]
        return st.selectbox(name, list(values), index, format_func=lambda v: values[v].capitalize())

    def pick(title: str, columns: list[str], default: list[str]) -> list[str]:
        return st.pills(title, columns, selection_mode="multi", default=default, format_func=label)

    st.markdown("**Abonnement**")
    left, right = st.columns(2)
    with left:
        customer: dict[str, Any] = {"tenure": st.slider("Ancienneté (mois)", 0, 72, 5)}
        online_bill = st.checkbox(label("PaperlessBilling"), value=True)
    with right:
        customer["Contract"] = choose("Contract")
        customer["PaymentMethod"] = choose("PaymentMethod")

    st.markdown("**Services**")
    customer["InternetService"] = choose("InternetService", 2)
    options = INTERNET_OPTIONS if customer["InternetService"] != "No" else []
    chosen = pick(
        "Options souscrites", ["PhoneService", "MultipleLines", *options], ["PhoneService"]
    )
    if "PhoneService" not in chosen:
        chosen = [column for column in chosen if column != "MultipleLines"]

    st.markdown("**Profil**")
    chosen = [*chosen, *pick("Situation", ["SeniorCitizen", "Dependents"], [])]
    if online_bill:
        chosen.append("PaperlessBilling")
    for column in CATEGORIES:
        customer.setdefault(column, "Yes" if column in chosen else "No")
    return pd.DataFrame([customer])


def render_risk(customer: pd.DataFrame) -> None:
    risk = float(load_model().predict(customer)[0])
    left, right = st.columns(2)
    left.metric("Risque de départ de ce client", percent(risk))
    right.metric("Niveau", risk_level(risk).capitalize())
    st.progress(risk)


def render_explanation(customer: pd.DataFrame) -> None:
    model = load_model()
    effects = model.explain(customer).iloc[0].sort_values(key=abs, ascending=False)
    values = clean(customer).iloc[0]
    st.write(
        f"Un client au profil moyen a {percent(model.average_risk)} de risque. Chaque barre montre "
        "combien de points un critère ajoute ou retire pour arriver au risque de ce client, "
        f"{percent(float(model.predict(customer)[0]))}."
    )
    main = effects.iloc[:SHOWN_FACTORS].copy()
    main.index = pd.Index([describe(str(name), values[name]) for name in main.index])
    main[f"{len(effects) - SHOWN_FACTORS} autres critères"] = effects.iloc[SHOWN_FACTORS:].sum()
    fig = horizontal_bars(
        main, [points(v) for v in main], [RAISES if v > 0 else LOWERS for v in main]
    )
    fig.add_vline(x=0, line={"color": INK, "width": 1})
    reach = main.abs().max() * 1.35
    fig.update_xaxes(range=[min(main.min() * 1.35, -reach / 3), max(main.max() * 1.35, reach / 3)])
    st.html(
        f"<span style='color:{RAISES}'>■</span> augmente le risque &emsp;"
        f"<span style='color:{LOWERS}'>■</span> réduit le risque"
    )
    show(fig, 380)


def render_offers(customer: pd.DataFrame) -> None:
    model = load_model()
    risk = float(model.predict(customer)[0])
    offers = model.compare_offers(customer).sort_values()
    offers = offers[offers < risk - 0.005]
    if offers.empty:
        st.write("Aucune des offres étudiées ne réduit nettement son risque prévu.")
        return
    bars = pd.concat([pd.Series({"Aujourd'hui": risk}), offers])
    fig = horizontal_bars(bars, [percent(v) for v in bars], [MUTED] + [LOWERS] * len(offers))
    fig.update_xaxes(range=[0, bars.max() * 1.15])
    show(fig, 60 + 45 * len(bars))
    st.caption("Risque prévu d'après les clients qui ont déjà cette offre.")


def render_analysis(customer: pd.DataFrame) -> None:
    """Explication puis offres, chacune dans son cadre."""
    with st.container(border=True):
        st.subheader("2. Comprendre ce risque")
        render_explanation(customer)
    with st.container(border=True):
        st.subheader("3. Agir")
        st.write("Son risque aujourd'hui, puis avec chaque offre qu'il n'a pas encore.")
        render_offers(customer)


def render_customer() -> None:
    with st.container(border=True):
        st.subheader("1. Prévoir le risque")
        st.write("Décrivez un client : son risque se met à jour à chaque changement.")
        result = st.container()  # au-dessus de la fiche, pour rester visible
        st.divider()
        customer = customer_form()
        with result:
            render_risk(customer)
    render_analysis(customer)


def render_file() -> None:
    st.write("Chargez un fichier CSV avec un client par ligne, ou essayez l'exemple.")
    uploaded = st.file_uploader("Fichier CSV", type="csv")
    st.download_button("Télécharger l'exemple", SAMPLE.read_bytes(), "clients.csv", "text/csv")
    try:
        customers = pd.read_csv(uploaded or SAMPLE)
        if customers.empty:
            raise ValueError("Le fichier ne contient aucun client")
        frame = clean(customers)
    except (ValueError, UnicodeDecodeError) as error:
        st.error(f"Fichier illisible. {error}")
        return

    model = load_model()
    effects = model.explain(customers)
    causes = effects.idxmax(axis=1)
    table = pd.DataFrame(
        {
            "Client": customers.get("customerID", pd.Series(range(1, len(customers) + 1))),
            "Risque": 100 * model.predict(customers),
            "Premier facteur de risque": [
                describe(cause, frame.loc[i, cause]) for i, cause in causes.items()
            ],
        }
    ).sort_values("Risque", ascending=False)
    table.insert(2, "Niveau", [risk_level(risk / 100).capitalize() for risk in table["Risque"]])

    source = uploaded.name if uploaded else "fichier d'exemple"
    st.subheader(f"{len(table)} clients, du plus au moins risqué")
    st.caption(f"Source : {source}. Cochez une ligne pour voir l'explication complète.")
    selection = st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        on_select="rerun",
        selection_mode="single-row",
        column_config={
            "Risque": st.column_config.ProgressColumn(format="%.0f %%", min_value=0, max_value=100)
        },
    )
    st.download_button(
        "Télécharger les résultats",
        table.to_csv(index=False).encode("utf-8-sig"),
        "risques.csv",
        "text/csv",
    )
    if rows := selection["selection"]["rows"]:
        chosen = table.iloc[rows[0]]
        customer = customers.loc[[chosen.name]]
        with st.container(border=True):
            st.subheader(f"1. Risque du client {chosen['Client']}")
            render_risk(customer)
        render_analysis(customer)


def render_global() -> None:
    results = load_results()
    st.subheader("Ce qui compte le plus")
    st.write(
        "Écart moyen que chaque variable crée dans le risque prévu, "
        f"sur {results['customers']} clients de test."
    )
    importance = pd.Series(results["importance"]).sort_values(ascending=False)
    fig = horizontal_bars(
        importance.rename(index=label), [points(v).lstrip("+") for v in importance], INK
    )
    fig.update_xaxes(range=[0, importance.max() * 1.2])
    show(fig, 500)

    st.subheader("Le modèle voit-il juste dans chaque groupe ?")
    column = st.selectbox("Variable", list(importance.index), format_func=label)
    groups = pd.DataFrame(results["groups"][column])
    names = [
        f"{g.capitalize()}<br>{n} clients"
        for g, n in zip(groups.group, groups.customers, strict=True)
    ]
    fig = go.Figure()
    for key, name, color in (
        ("observed", "Départs réels", INK),
        ("predicted", "Prévision", LOWERS),
    ):
        fig.add_bar(
            x=names,
            y=groups[key],
            name=name,
            text=[percent(v) for v in groups[key]],
            textposition="outside",
            cliponaxis=False,
            marker={"color": color, "cornerradius": 4},
            hovertemplate="%{x}<br>" + name + " : %{text}<extra></extra>",
        )
    top = groups[["observed", "predicted"]].to_numpy().max()
    fig.update_yaxes(range=[0, top * 1.15], showticklabels=False, showgrid=False)
    show(fig, 380, bargap=0.35, bargroupgap=0.05)
    st.caption(
        "Les montants facturés, le sexe et la vie en couple ne sont pas utilisés : "
        "les retirer ne change pas la qualité des prévisions."
    )


def render_reliability() -> None:
    results = load_results()
    st.write(
        f"Mesures faites sur {results['customers']} clients que le modèle n'a pas vus "
        "pendant l'entraînement."
    )
    left, middle, right = st.columns(3)
    left.metric("Départs réels", percent(results["churn_rate"], 1))
    middle.metric("Départs prévus", percent(results["average_predicted_risk"], 1))
    right.metric("AUC", f"{results['auc']:.2f}".replace(".", ","), help="0,5 = hasard, 1 = parfait")

    st.subheader("Un risque de 60 % veut-il dire 60 % ?")
    st.write(
        "Les clients de test sont rangés en dix groupes, du moins au plus risqué. "
        "Si le modèle est juste, les points sont sur la diagonale."
    )
    deciles = pd.DataFrame(results["calibration"])
    fig = go.Figure()
    fig.add_scatter(
        x=[0, 100], y=[0, 100], mode="lines", line={"color": MUTED, "dash": "dot"}, hoverinfo="skip"
    )
    fig.add_scatter(
        x=100 * deciles.predicted,
        y=100 * deciles.observed,
        mode="lines+markers",
        line={"color": LOWERS, "width": 2},
        marker={"size": 10},
        hovertemplate="Prévu : %{x:.0f} %<br>Réel : %{y:.0f} %<extra></extra>",
    )
    fig.update_xaxes(title="Risque prévu", ticksuffix=" %", range=[-2, 85])
    fig.update_yaxes(title="Départs réels", ticksuffix=" %", range=[-2, 85])
    show(fig, 420, showlegend=False)

    st.subheader("À quoi ça sert ?")
    st.write(
        f"En contactant les 20 % de clients les plus risqués, on touche "
        f"**{percent(results['churners_in_top_20_pct'])}** de tous ceux qui vont partir, contre "
        "20 % en les choisissant au hasard. "
        f"Le niveau « élevé » commence à {percent(RISK_LEVELS['élevé'])} de risque : "
        f"{percent(results['churn_rate_in_high_risk'])} de ces clients sont vraiment partis."
    )


def main() -> None:
    st.set_page_config(page_title="Risque de départ client", page_icon="📉", layout="centered")
    st.title("Qui risque de partir, et pourquoi ?")
    st.caption("Clients d'un opérateur télécom, données publiées par IBM")
    client, file, overall, reliability = st.tabs(
        ["Un client", "Un fichier", "Ce que le modèle a appris", "Fiabilité"]
    )
    with client:
        render_customer()
    with file:
        render_file()
    with overall:
        render_global()
    with reliability:
        render_reliability()


main()
