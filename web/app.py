"""Console des analystes fraude (Flask). La clé d'API reste côté serveur, jamais dans le navigateur.

Lancer : python -m flask --app web.app run --port 5000
"""
import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv
from flask import Flask, flash, redirect, render_template, request, url_for

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
API_URL = os.environ.get("API_URL", "http://localhost:8000")
API_KEY = os.environ.get("API_KEY", "")
TIMEOUT = float(os.environ.get("API_TIMEOUT_S", "3"))
EXEMPLES = json.loads((Path(__file__).parent / "static" / "exemples.json").read_text(encoding="utf-8"))

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET", "secret-de-demo")


class ApiErreur(Exception):
    pass


def appel(methode: str, chemin: str, **kw):
    """Traduit chaque échec technique en message lisible par un analyste."""
    try:
        r = requests.request(methode, API_URL + chemin, headers={"X-API-Key": API_KEY}, timeout=TIMEOUT, **kw)
    except requests.ConnectionError:
        raise ApiErreur("Le service de score est injoignable. La transaction reste en attente : réessayez dans une minute.")
    except requests.Timeout:
        raise ApiErreur(f"Le service de score n'a pas répondu en {TIMEOUT:.0f} s. La transaction reste en attente.")
    if r.status_code == 401:
        raise ApiErreur("Accès refusé par le service de score : la clé configurée sur ce poste n'est pas valide.")
    if r.status_code == 422:
        champs = ", ".join(str(d["loc"][-1]) for d in r.json().get("detail", []))
        raise ApiErreur(f"Transaction refusée : valeur invalide ou manquante pour {champs}.")
    if r.status_code >= 400:
        raise ApiErreur(f"Erreur du service ({r.status_code}) : {r.json().get('detail', r.text)[:200]}")
    return r.json()


@app.context_processor
def version_modele():
    try:
        m = appel("GET", "/v1/modele")
        return {"modele": m, "hors_ligne": False}
    except ApiErreur:
        return {"modele": None, "hors_ligne": True}


@app.route("/", methods=["GET", "POST"])
def analyser():
    resultat, erreur, saisie = None, None, ""
    if request.method == "POST":
        saisie = request.form.get("transaction", "").strip()
        try:
            corps = json.loads(saisie)
            if not isinstance(corps, dict):
                raise ValueError
        except ValueError:
            erreur = "Le texte saisi n'est pas une transaction au format JSON."
        else:
            try:
                resultat = appel("POST", "/v1/predire", json=corps)
            except ApiErreur as e:
                erreur = str(e)
    elif request.args.get("exemple") is not None:
        i = int(request.args["exemple"])
        saisie = json.dumps(EXEMPLES[i]["transaction"] | {"id_transaction": f"DEMO-{i}"}, indent=1)
    return render_template("analyser.html", exemples=EXEMPLES, resultat=resultat, erreur=erreur, saisie=saisie)


@app.route("/file")
def file_revue():
    try:
        data, erreur = appel("GET", "/v1/alertes"), None
    except ApiErreur as e:
        data, erreur = {"alertes": []}, str(e)
    return render_template("file.html", alertes=data["alertes"], erreur=erreur)


@app.post("/file/<id_>/avis")
def avis(id_):
    verdict = request.form["verdict"]
    try:
        appel("POST", f"/v1/alertes/{id_}/avis", json={"verdict": verdict, "analyste": request.form.get("analyste", "analyste")})
        flash("Avis enregistré : " + ("fraude confirmée, carte à faire opposer." if verdict == "fraude_confirmee" else "paiement libéré."))
    except ApiErreur as e:
        flash(str(e), "erreur")
    return redirect(url_for("file_revue"))


@app.route("/surveillance")
def surveillance():
    try:
        data, erreur = appel("GET", "/v1/surveillance"), None
    except ApiErreur as e:
        data, erreur = None, str(e)
    return render_template("surveillance.html", data=data, erreur=erreur)
