"""Tests avec le modèle publié et les clients d'exemple."""

import numpy as np
import pandas as pd
import pytest

from src.data import clean
from src.model import ChurnModel, risk_level


@pytest.fixture(scope="module")
def model() -> ChurnModel:
    return ChurnModel.load()


@pytest.fixture
def customers() -> pd.DataFrame:
    return pd.read_csv("data/synthetic_customers.csv")


def test_explanation_adds_up_to_the_prediction(model, customers):
    total = model.average_risk + model.explain(customers).sum(axis=1)
    np.testing.assert_allclose(total, model.predict(customers))


def test_explanation_depends_on_the_right_variable(model, customers):
    changed = customers.assign(Contract="Two year")
    before = model.explain(customers.assign(Contract="Month-to-month"))["Contract"]
    after = model.explain(changed)["Contract"]
    assert (before > 0).all() and (after < 0).all()


def test_a_customer_gets_the_same_risk_alone_or_in_a_file(model, customers):
    # L'ancienne version oubliait l'absence d'internet quand le client était seul.
    offline = customers.assign(InternetService="No", TechSupport="No internet service")
    together = model.predict(pd.concat([customers, offline], ignore_index=True))[len(customers) :]
    alone = [model.predict(offline.iloc[[i]])[0] for i in range(len(offline))]
    np.testing.assert_allclose(together, alone)


def test_offers_skip_what_the_customer_already_has(model, customers):
    customer = customers.iloc[[0]].assign(
        Contract="Two year", InternetService="No", PaymentMethod="Bank transfer (automatic)"
    )
    assert model.compare_offers(customer).empty


def test_two_year_contract_lowers_the_risk(model, customers):
    customer = customers.iloc[[0]].assign(Contract="Month-to-month")
    assert model.compare_offers(customer)["Contrat de deux ans"] < model.predict(customer)[0]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"Contract": "Weekly"}, "Valeur inconnue dans Contract"),
        ({"TechSupport": None}, "Valeur inconnue dans TechSupport"),
        ({"tenure": "abc"}, "tenure"),
        ({"tenure": -1}, "tenure"),
    ],
)
def test_bad_values_are_refused(customers, change, message):
    with pytest.raises(ValueError, match=message):
        clean(customers.assign(**change))


def test_missing_column_is_named(customers):
    with pytest.raises(ValueError, match="Colonnes manquantes : Contract"):
        clean(customers.drop(columns="Contract"))


def test_risk_levels():
    assert [risk_level(p) for p in (0.1, 0.25, 0.5)] == ["faible", "modéré", "élevé"]
