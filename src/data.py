"""Données clients : téléchargement, valeurs autorisées et libellés français."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
RAW = Path("data/telco.csv")

YES_NO = {"Yes": "oui", "No": "non"}

# Pour chaque variable du modèle : son libellé, puis celui de chaque valeur.
# Les montants facturés n'y sont pas : ils découlent des services et de l'ancienneté.
CATEGORIES: dict[str, tuple[str, dict[str, str]]] = {
    "Contract": (
        "Contrat",
        {"Month-to-month": "sans engagement", "One year": "un an", "Two year": "deux ans"},
    ),
    "InternetService": ("Internet", {"No": "aucun", "DSL": "DSL", "Fiber optic": "fibre"}),
    "PaymentMethod": (
        "Paiement",
        {
            "Electronic check": "chèque électronique",
            "Mailed check": "chèque postal",
            "Bank transfer (automatic)": "virement automatique",
            "Credit card (automatic)": "carte automatique",
        },
    ),
    "PaperlessBilling": ("Facture en ligne", YES_NO),
    "SeniorCitizen": ("Senior", YES_NO),
    "Dependents": ("Personnes à charge", YES_NO),
    "PhoneService": ("Téléphone", YES_NO),
    "MultipleLines": ("Plusieurs lignes", YES_NO),
    "OnlineSecurity": ("Sécurité en ligne", YES_NO),
    "OnlineBackup": ("Sauvegarde en ligne", YES_NO),
    "DeviceProtection": ("Protection du matériel", YES_NO),
    "TechSupport": ("Assistance technique", YES_NO),
    "StreamingTV": ("Télévision", YES_NO),
    "StreamingMovies": ("Films", YES_NO),
}
TENURE_LABEL = "Ancienneté"
FEATURES = ["tenure", *CATEGORIES]


def label(feature: str) -> str:
    return TENURE_LABEL if feature == "tenure" else CATEGORIES[feature][0]


def describe(feature: str, value: object) -> str:
    """Texte lisible pour une valeur, par exemple « Contrat : un an »."""
    if feature == "tenure":
        return f"{TENURE_LABEL} : {value} mois"
    name, values = CATEGORIES[feature]
    return f"{name} : {values[str(value)]}"


def clean(customers: pd.DataFrame) -> pd.DataFrame:
    """Garde les variables du modèle et refuse les valeurs inconnues."""
    missing = [column for column in FEATURES if column not in customers]
    if missing:
        raise ValueError(f"Colonnes manquantes : {', '.join(missing)}")
    frame = customers[FEATURES].replace({"No internet service": "No", "No phone service": "No"})
    frame["SeniorCitizen"] = frame["SeniorCitizen"].replace({0: "No", 1: "Yes"})
    for column, (_, values) in CATEGORIES.items():
        unknown = set(frame[column].unique()) - set(values)
        if unknown:
            raise ValueError(f"Valeur inconnue dans {column} : {', '.join(map(str, unknown))}")
    frame["tenure"] = pd.to_numeric(frame["tenure"], errors="coerce")
    if frame["tenure"].isna().any() or (frame["tenure"] < 0).any():
        raise ValueError("tenure doit être un nombre de mois positif")
    return frame


def split() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clients d'entraînement (80 %) et de test (20 %)."""
    raw = pd.read_csv(RAW)
    train, test = train_test_split(raw, test_size=0.2, stratify=raw["Churn"], random_state=42)
    return train, test


def target(customers: pd.DataFrame) -> pd.Series:
    return (customers["Churn"] == "Yes").astype(int)


if __name__ == "__main__":
    RAW.parent.mkdir(exist_ok=True)
    pd.read_csv(URL).to_csv(RAW, index=False)
