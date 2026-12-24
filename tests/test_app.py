"""Vérifie que l'interface s'affiche et réagit, sans navigateur."""

from streamlit.testing.v1 import AppTest


def test_app_renders_and_reacts():
    app = AppTest.from_file("../src/ui/app.py", default_timeout=60).run()
    assert not app.exception
    risk = app.metric[0].value
    app.selectbox[0].select("Two year").run()
    assert not app.exception
    assert app.metric[0].value != risk


def test_customer_without_internet():
    app = AppTest.from_file("../src/ui/app.py", default_timeout=60).run()
    internet = next(box for box in app.selectbox if box.label == "Internet")
    internet.select("No").run()
    assert not app.exception
