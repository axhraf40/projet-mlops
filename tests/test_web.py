"""La console web doit rester utilisable quand l'API tombe."""
import os

os.environ["API_URL"] = "http://127.0.0.1:9"   # port fermé : simule une panne


def test_console_api_hors_ligne():
    from web.app import app
    c = app.test_client()
    r = c.get("/")
    assert r.status_code == 200 and "hors ligne" in r.get_data(as_text=True)
    r = c.post("/", data={"transaction": '{"Time": 1, "Amount": 2}'})
    assert "injoignable" in r.get_data(as_text=True)


def test_console_saisie_invalide():
    from web.app import app
    r = app.test_client().post("/", data={"transaction": "pas du json"})
    assert "format JSON" in r.get_data(as_text=True)
