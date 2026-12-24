"""Vérifie que chaque page attend une action, puis affiche son résultat, sans navigateur."""

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

EXAMPLE = "Scorer le fichier d'exemple"


def open_page(name: str) -> AppTest:
    script = f"""
import runpy
import streamlit as st
st.navigation = lambda *_, **__: type("Page", (), {{"run": lambda self: None}})()
st.page_link = lambda *_, **__: None
app = runpy.run_path("src/ui/app.py")
app["{name}"]()
"""
    return AppTest.from_string(script, default_timeout=60).run()


def click(app: AppTest, name: str) -> AppTest:
    return next(button for button in app.button if button.label == name).click().run()


def charts(app: AppTest) -> int:
    return len(app.get("plotly_chart"))


def test_file_page_waits_for_a_file():
    app = open_page("batch_page")
    assert not app.exception
    assert charts(app) == 0 and not app.dataframe
    click(app, EXAMPLE)
    assert not app.exception
    assert charts(app) > 0


@pytest.mark.parametrize("name", ["call_page", "loss_page", "project_page"])
def test_analysis_pages_show_their_charts_at_once(name):
    app = open_page(name)
    assert not app.exception
    assert charts(app) > 0


def test_customer_page_opens_empty():
    app = open_page("customer_page")
    assert not app.exception
    assert charts(app) == 0
    assert app.number_input[0].value is None
    assert all(box.value is None for box in app.selectbox)


def test_missing_fields_are_named():
    app = click(open_page("customer_page"), "Prédire son risque")
    assert "Contrat" in app.warning[0].value
    assert charts(app) == 0


def test_prediction_appears_on_demand_and_goes_when_the_customer_changes():
    app = click(open_page("customer_page"), "Remplir avec un exemple")
    assert charts(app) == 0
    click(app, "Prédire son risque")
    assert not app.exception
    assert charts(app) > 0
    app.number_input[0].set_value(app.number_input[0].value + 1).run()
    assert charts(app) == 0


def test_describing_a_customer_without_internet():
    app = open_page("customer_page")
    app.number_input[0].set_value(5)
    for box, value in zip(app.selectbox, ["Month-to-month", "Mailed check", "No"], strict=True):
        box.select(value)
    click(app.run(), "Prédire son risque")
    assert not app.exception
    assert charts(app) > 0


def test_call_list_follows_the_team_capacity():
    app = open_page("call_page")
    app.slider[0].set_value(25).run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 25


def test_choosing_a_customer_from_the_file():
    app = open_page("customer_page")
    assert not app.radio
    app.session_state["customers"] = pd.read_csv("data/portfolio.csv")
    app.run()
    app.radio[0].set_value("Je le choisis dans mon fichier").run()
    assert charts(app) == 0
    app.selectbox[0].select_index(0).run()
    assert not app.exception
    assert charts(app) > 0
