"""Modèle de risque de départ et explication exacte de chaque prédiction."""

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

from src.data import CATEGORIES, FEATURES, clean, split, target

MODEL = Path("models/churn.joblib")
RISK_LEVELS = {"élevé": 0.5, "modéré": 0.25, "faible": 0.0}

# Changements qu'un opérateur peut proposer à un client.
OFFERS: dict[str, dict[str, str]] = {
    "Contrat d'un an": {"Contract": "One year"},
    "Contrat de deux ans": {"Contract": "Two year"},
    "Paiement automatique": {"PaymentMethod": "Credit card (automatic)"},
    "Assistance technique": {"TechSupport": "Yes"},
    "Sécurité en ligne": {"OnlineSecurity": "Yes"},
}


def risk_level(probability: float) -> str:
    return next(name for name, floor in RISK_LEVELS.items() if probability >= floor)


@dataclass
class ChurnModel:
    pipeline: Pipeline
    average_effects: pd.Series  # effet moyen de chaque variable sur les clients d'entraînement

    @classmethod
    def fit(cls, customers: pd.DataFrame, churned: pd.Series) -> "ChurnModel":
        encoder = ColumnTransformer(
            [
                # Le risque chute les premiers mois puis se stabilise : une droite ne suffit pas.
                ("tenure", SplineTransformer(n_knots=5, extrapolation="constant"), ["tenure"]),
                (
                    "categories",
                    OneHotEncoder(categories=[list(v) for _, v in CATEGORIES.values()]),
                    list(CATEGORIES),
                ),
            ]
        )
        pipeline = make_pipeline(encoder, LogisticRegression(max_iter=5000))
        frame = clean(customers)
        pipeline.fit(frame, churned)
        return cls(pipeline, _effects(pipeline, frame).mean())

    @property
    def average_risk(self) -> float:
        """Risque d'un client dont chaque variable a un effet moyen."""
        return float(expit(self.pipeline[-1].intercept_[0] + self.average_effects.sum()))

    def predict(self, customers: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(clean(customers))[:, 1]

    def explain(self, customers: pd.DataFrame) -> pd.DataFrame:
        """Part de chaque variable dans l'écart au risque moyen, en probabilité.

        La régression additionne ses effets sur l'échelle logit. On les convertit en
        probabilité avec la pente entre le client moyen et ce client : chaque part garde son
        signe et leur somme vaut exactement l'écart entre les deux risques.
        """
        effects = _effects(self.pipeline, clean(customers)) - self.average_effects
        logit_gap = effects.sum(axis=1).to_numpy()
        risk = self.predict(customers)
        gap = risk - self.average_risk
        close = np.abs(logit_gap) < 1e-6
        slope = np.where(close, risk * (1 - risk), gap / np.where(close, 1, logit_gap))
        return effects.mul(slope, axis=0)

    def compare_offers(self, customer: pd.DataFrame) -> pd.Series:
        """Risque prédit d'un client pour chaque offre qu'il n'a pas encore."""
        current = clean(customer)
        automatic = current["PaymentMethod"].iloc[0].endswith("(automatic)")
        offers = {}
        for name, change in OFFERS.items():
            changed = current.assign(**change)
            needs_internet = {"TechSupport", "OnlineSecurity"} & set(change)
            if (
                changed.equals(current)
                or (needs_internet and current["InternetService"].iloc[0] == "No")
                or ("PaymentMethod" in change and automatic)
                or (name == "Contrat d'un an" and current["Contract"].iloc[0] == "Two year")
            ):
                continue
            offers[name] = float(self.predict(changed)[0])
        return pd.Series(offers, dtype=float)

    def save(self, path: Path = MODEL) -> None:
        path.parent.mkdir(exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "average_effects": self.average_effects}, path)

    @classmethod
    def load(cls, path: Path = MODEL) -> "ChurnModel":
        return cls(**joblib.load(path))


def _effects(pipeline: Pipeline, frame: pd.DataFrame) -> pd.DataFrame:
    """Effet de chaque variable sur l'échelle logit, un client par ligne."""
    encoder, regression = pipeline[0], pipeline[-1]
    columns = np.asarray(encoder.transform(frame)) * regression.coef_[0]
    widths = [encoder.named_transformers_["tenure"].n_features_out_]
    widths += [len(values) for _, values in CATEGORIES.values()]
    starts = np.cumsum([0, *widths[:-1]])
    return pd.DataFrame(np.add.reduceat(columns, starts, axis=1), frame.index, FEATURES)


if __name__ == "__main__":
    train, _ = split()
    ChurnModel.fit(train, target(train)).save()
