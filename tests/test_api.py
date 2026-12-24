import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.model import ChurnModel

client = TestClient(app)


@pytest.fixture
def customers() -> list[dict]:
    return pd.read_csv("data/synthetic_customers.csv").to_dict("records")


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_matches_the_model_and_explains(customers):
    predictions = client.post("/predict", json=customers).json()
    expected = ChurnModel.load().predict(pd.DataFrame(customers))
    assert [p["churn_probability"] for p in predictions] == pytest.approx(expected)
    effects = [abs(factor["effect"]) for factor in predictions[0]["factors"]]
    assert effects == sorted(effects, reverse=True)


def test_invalid_customers_are_refused(customers):
    assert client.post("/predict", json=[]).status_code == 422
    assert client.post("/predict", json=[{**customers[0], "tenure": -3}]).status_code == 422
    assert client.post("/predict", json=[{**customers[0], "Contract": "?"}]).status_code == 422
