"""Vérifie que chaque page s'affiche et réagit, sans navigateur."""

import pytest
from streamlit.testing.v1 import AppTest


def open_page(name: str) -> AppTest:
    script = f"""
import runpy
import streamlit as st
st.navigation = lambda *_, **__: type("Page", (), {{"run": lambda self: None}})()
app = runpy.run_path("src/ui/app.py")
app["{name}"]()
"""
    return AppTest.from_string(script, default_timeout=60).run()


@pytest.mark.parametrize(
    "name", ["customer_page", "batch_page", "call_page", "loss_page", "reliability_page"]
)
def test_page_renders(name):
    app = open_page(name)
    assert not app.exception
    assert app.title


def test_describing_a_customer_without_internet():
    app = open_page("customer_page")
    internet = next(box for box in app.selectbox if box.label == "Internet")
    internet.select("No").run()
    assert not app.exception


def test_call_list_follows_the_team_capacity():
    app = open_page("call_page")
    app.slider[0].set_value(25).run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 25


def test_choosing_a_customer_from_the_list():
    app = open_page("customer_page")
    app.radio[0].set_value("Je le choisis dans la liste").run()
    assert not app.exception
    assert any(box.label.startswith("Numéro de client") for box in app.selectbox)
