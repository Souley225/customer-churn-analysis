"""API de prédiction : uvicorn src.api:app"""

from functools import cache
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.data import describe
from src.model import ChurnModel, risk_level

YesNo = Literal["Yes", "No"]
PhoneOption = Literal["Yes", "No", "No phone service"]
InternetOption = Literal["Yes", "No", "No internet service"]

app = FastAPI(title="Risque de départ client")
load_model = cache(ChurnModel.load)


class Customer(BaseModel):
    tenure: int = Field(ge=0, description="Ancienneté en mois")
    Contract: Literal["Month-to-month", "One year", "Two year"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    PaperlessBilling: YesNo
    SeniorCitizen: Literal[0, 1]
    Dependents: YesNo
    PhoneService: YesNo
    MultipleLines: PhoneOption
    OnlineSecurity: InternetOption
    OnlineBackup: InternetOption
    DeviceProtection: InternetOption
    TechSupport: InternetOption
    StreamingTV: InternetOption
    StreamingMovies: InternetOption


class Factor(BaseModel):
    description: str
    effect: float = Field(description="Écart de probabilité par rapport au client moyen")


class Prediction(BaseModel):
    churn_probability: float
    risk: str
    factors: list[Factor]


@app.get("/health")
def health() -> dict[str, str]:
    load_model()
    return {"status": "ok"}


@app.post("/predict")
def predict(customers: Annotated[list[Customer], Field(min_length=1)]) -> list[Prediction]:
    """Risque de chaque client, avec les variables de la plus à la moins influente."""
    model = load_model()
    frame = pd.DataFrame([customer.model_dump() for customer in customers])
    risks, effects = model.predict(frame), model.explain(frame)
    predictions = []
    for i, risk in enumerate(risks):
        row = effects.iloc[i].sort_values(key=abs, ascending=False)
        values = frame.iloc[i].replace({"No internet service": "No", "No phone service": "No"})
        values["SeniorCitizen"] = "Yes" if values["SeniorCitizen"] else "No"
        predictions.append(
            Prediction(
                churn_probability=risk,
                risk=risk_level(risk),
                factors=[
                    Factor(description=describe(str(name), values[name]), effect=effect)
                    for name, effect in row.items()
                ],
            )
        )
    return predictions
