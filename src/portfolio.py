"""Lecture d'un portefeuille de clients : priorités d'appel, revenu menacé, segments."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data import CATEGORIES, clean, describe, split, target
from src.evaluate import TENURE_BINS, TENURE_NAMES
from src.model import ChurnModel, risk_level

PORTFOLIO = Path("data/portfolio.csv")


def score(customers: pd.DataFrame, model: ChurnModel) -> pd.DataFrame:
    """Une ligne par client : risque, revenu mensuel, revenu menacé, premier facteur.

    `left` vaut 1 si le client est parti, et reste vide si le fichier ne le dit pas.
    """
    frame = clean(customers)
    causes = model.explain(customers).idxmax(axis=1)
    revenue = pd.to_numeric(
        customers.get("MonthlyCharges", pd.Series(np.nan, customers.index)), errors="coerce"
    )
    risk = model.predict(customers)
    return pd.DataFrame(
        {
            "client": customers.get(
                "customerID", pd.Series(range(1, len(customers) + 1), customers.index)
            ).astype(str),
            "risk": risk,
            "level": [risk_level(value) for value in risk],
            "revenue": revenue,
            "at_stake": risk * revenue,
            "cause": [describe(cause, frame.loc[i, cause]) for i, cause in causes.items()],
            "tenure": pd.cut(frame["tenure"], TENURE_BINS, labels=TENURE_NAMES, right=False),
            "months": frame["tenure"],
            **{column: frame[column].map(names) for column, (_, names) in CATEGORIES.items()},
            "left": target(customers) if "Churn" in customers else np.nan,
        }
    )


def rank(portfolio: pd.DataFrame, by: str) -> pd.DataFrame:
    """Du plus au moins prioritaire."""
    return portfolio.sort_values(by, ascending=False, ignore_index=True)


def departures(portfolio: pd.DataFrame) -> pd.Series:
    """Départs réels s'ils sont connus, sinon départs attendus."""
    return portfolio["left"] if portfolio["left"].notna().all() else portfolio["risk"]


def capture(ranked: pd.DataFrame) -> pd.DataFrame:
    """Part des départs et du revenu perdu couverte par les k premiers clients."""
    lost = departures(ranked)
    money = lost * ranked["revenue"]
    return pd.DataFrame(
        {
            "contacted": np.arange(1, len(ranked) + 1),
            "departures": lost.cumsum() / lost.sum(),
            "revenue": money.cumsum() / money.sum(),
        }
    )


def campaign(ranked: pd.DataFrame, cost: float, success: float, months: int) -> pd.Series:
    """Gain net d'une campagne sur les k premiers clients, selon les hypothèses de l'équipe.

    Chaque contact coûte `cost`. Une part `success` des départs est évitée, et chaque client
    gardé paie encore `months` mois.
    """
    return (ranked["at_stake"] * success * months - cost).cumsum()


def segments(portfolio: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Clients, revenu et pertes de chaque groupe, du plus au moins coûteux."""
    lost = departures(portfolio)
    frame = portfolio.assign(lost=lost, lost_revenue=lost * portfolio["revenue"])
    table = frame.groupby(columns, observed=True).agg(
        customers=("lost", "size"),
        rate=("lost", "mean"),
        revenue=("revenue", "sum"),
        lost_revenue=("lost_revenue", "sum"),
    )
    table["revenue_share"] = table["revenue"] / table["revenue"].sum()
    table["loss_share"] = table["lost_revenue"] / table["lost_revenue"].sum()
    return table.sort_values("lost_revenue", ascending=False)


def interval(rate: pd.Series, size: pd.Series, z: float = 1.96) -> tuple[pd.Series, pd.Series]:
    """Intervalle de Wilson à 95 % pour une proportion."""
    center = (rate + z**2 / (2 * size)) / (1 + z**2 / size)
    half = z * np.sqrt(rate * (1 - rate) / size + z**2 / (4 * size**2)) / (1 + z**2 / size)
    return center - half, center + half


if __name__ == "__main__":
    # Les clients de test : le modèle ne les a jamais vus.
    _, test = split()
    test.to_csv(PORTFOLIO, index=False)
