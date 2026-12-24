"""Mesure le modèle sur les clients de test et écrit reports/results.json."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.data import CATEGORIES, clean, split, target
from src.model import RISK_LEVELS, ChurnModel

RESULTS = Path("reports/results.json")
TENURE_BINS = [0, 6, 12, 24, 48, np.inf]
TENURE_NAMES = ["0 à 5 mois", "6 à 11 mois", "12 à 23 mois", "24 à 47 mois", "48 mois et plus"]


def rates_by_group(groups: pd.Series, churned: np.ndarray, risk: np.ndarray) -> list[dict]:
    """Taux de départ réel et prédit dans chaque groupe de clients."""
    frame = pd.DataFrame({"group": groups.array, "observed": churned, "predicted": risk})
    table = frame.groupby("group", observed=True, sort=True).agg(
        observed=("observed", "mean"),
        predicted=("predicted", "mean"),
        customers=("observed", "size"),
    )
    return table.round(4).reset_index().to_dict("records")


def evaluate(model: ChurnModel, customers: pd.DataFrame) -> dict:
    churned = target(customers).to_numpy()
    risk = model.predict(customers)
    frame = clean(customers)
    top = np.argsort(-risk)[: len(risk) // 5]
    high = risk >= RISK_LEVELS["élevé"]

    tenure = pd.cut(frame["tenure"], TENURE_BINS, labels=TENURE_NAMES, right=False)
    groups = {"tenure": rates_by_group(tenure, churned, risk)}
    for column, (_, values) in CATEGORIES.items():
        names = pd.Categorical(frame[column].map(values), list(values.values()))
        groups[column] = rates_by_group(pd.Series(names), churned, risk)

    return {
        "customers": len(customers),
        "churn_rate": round(float(churned.mean()), 4),
        "average_predicted_risk": round(float(risk.mean()), 4),
        "auc": round(float(roc_auc_score(churned, risk)), 4),
        "brier": round(float(brier_score_loss(churned, risk)), 4),
        "churners_in_top_20_pct": round(float(churned[top].sum() / churned.sum()), 4),
        "churn_rate_in_top_20_pct": round(float(churned[top].mean()), 4),
        "churn_rate_in_high_risk": round(float(churned[high].mean()), 4),
        "importance": model.explain(customers).abs().mean().round(4).to_dict(),
        "calibration": rates_by_group(pd.Series(pd.qcut(risk, 10, labels=False)), churned, risk),
        "groups": groups,
    }


if __name__ == "__main__":
    _, test = split()
    RESULTS.parent.mkdir(exist_ok=True)
    results = evaluate(ChurnModel.load(), test)
    RESULTS.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print({key: value for key, value in results.items() if not isinstance(value, dict | list)})
