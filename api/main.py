"""API d'inférence de fraude : chargement unique, validation, clé d'API, journal, latence mesurée."""
import hashlib
import json
import logging
import secrets
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader

from api.config import Settings
from api.schemas import Avis, Lot, Modele, Prediction, Transaction
from src.motifs import Expliqueur

COLS = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]
NOMS = ["Amount", "log_montant", "heure"] + [f"V{i}" for i in range(1, 29)]
SURVEILLEES = ["Amount", "V14", "V4", "V12", "V10", "V17"]

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("api")
etat: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = Settings()
    s.log_dir.mkdir(parents=True, exist_ok=True)
    etat["s"] = s
    etat["model"] = joblib.load(s.model_path)
    etat["meta"] = json.loads(s.meta_path.read_text())
    etat["exp"] = Expliqueur(etat["model"], NOMS)
    # Préchauffage : le premier appel SHAP coûte ~80 ms ; on le paie au démarrage, pas chez le client.
    X0 = pd.DataFrame([{c: 0.0 for c in COLS}])
    etat["model"].predict_proba(X0); etat["exp"].motifs(X0)
    m = etat["meta"]
    log.info(json.dumps({"evenement": "demarrage", "modele": m["nom"], "version": m["version"]}))
    yield
    etat.clear()


app = FastAPI(title="API fraude carte bancaire", version="1.0.0", lifespan=lifespan,
              description="Score de fraude en temps réel. Toute alerte part en revue humaine.")
_s = Settings()
app.add_middleware(CORSMiddleware, allow_origins=_s.cors, allow_methods=["GET", "POST"],
                   allow_headers=["X-API-Key", "Content-Type"])
cle = APIKeyHeader(name="X-API-Key", auto_error=False)


def verifier_cle(k: str | None = Security(cle)):
    if not k or not secrets.compare_digest(k, etat["s"].api_key):
        raise HTTPException(status_code=401, detail="Clé d'API absente ou invalide.")


@app.middleware("http")
async def chrono(request: Request, call_next):
    t0 = time.perf_counter()
    resp = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    resp.headers["X-Temps-Traitement-ms"] = f"{ms:.2f}"
    log.info(json.dumps({"route": request.url.path, "statut": resp.status_code, "ms": round(ms, 2)}))
    return resp


def hacher(v: str | None) -> str | None:
    return hashlib.sha256((etat["s"].salt + v).encode()).hexdigest()[:16] if v else None


def modele() -> Modele:
    m = etat["meta"]
    return Modele(nom=m["nom"], version=m["version"], famille=m["famille"], seuil_alerte=m["seuil_alerte"])


def journaliser(fichier: str, ligne: dict):
    with open(etat["s"].log_dir / fichier, "a", encoding="utf-8") as f:
        f.write(json.dumps(ligne, ensure_ascii=False) + "\n")


def scorer(txs: list[Transaction], expliquer: bool) -> list[Prediction]:
    t0 = time.perf_counter()
    X = pd.DataFrame([t.model_dump(exclude={"id_transaction"}) for t in txs])[COLS]
    scores = etat["model"].predict_proba(X)[:, 1]
    seuil = etat["meta"]["seuil_alerte"]
    alerte = scores >= seuil
    besoin = [i for i in range(len(txs)) if alerte[i] or expliquer]
    motifs = dict(zip(besoin, etat["exp"].motifs(X.iloc[besoin]))) if besoin else {}
    ms = (time.perf_counter() - t0) * 1000 / len(txs)
    out, now = [], datetime.now(timezone.utc).isoformat()
    for i, t in enumerate(txs):
        p = Prediction(id_transaction=t.id_transaction, score=round(float(scores[i]), 6),
                       decision="ALERTE_REVUE_HUMAINE" if alerte[i] else "ACCEPTEE",
                       motifs=motifs.get(i, []), modele=modele(), latence_ms=round(ms, 3))
        out.append(p)
        # Journal pseudonymisé : identifiant haché, aucune donnée de carte.
        journaliser("predictions.jsonl", {"ts": now, "id": hacher(t.id_transaction), "score": p.score,
                                          "decision": p.decision, "version": p.modele.version,
                                          "heure": float((t.Time // 3600) % 24),
                                          **{c: float(X.iloc[i][c]) for c in SURVEILLEES},
                                          "motifs": [m.variable for m in p.motifs]})
    return out


@app.get("/health")
def health():
    return {"statut": "ok", "modele_charge": "model" in etat, "version": etat.get("meta", {}).get("version")}


@app.get("/v1/modele", response_model=Modele, dependencies=[Depends(verifier_cle)])
def info_modele():
    return modele()


@app.post("/v1/predire", response_model=Prediction, dependencies=[Depends(verifier_cle)])
def predire(tx: Transaction, expliquer: bool = False):
    return scorer([tx], expliquer)[0]


@app.post("/v1/predire/lot", response_model=list[Prediction], dependencies=[Depends(verifier_cle)])
def predire_lot(lot: Lot):
    if len(lot.transactions) > etat["s"].max_lot:
        raise HTTPException(413, f"Lot limité à {etat['s'].max_lot} transactions.")
    return scorer(lot.transactions, expliquer=False)


@app.get("/v1/alertes", dependencies=[Depends(verifier_cle)])
def alertes(limite: int = 50):
    """File de revue : dernières alertes sans avis d'analyste."""
    d = etat["s"].log_dir
    avis = set()
    if (d / "avis.jsonl").exists():
        avis = {json.loads(l)["id"] for l in (d / "avis.jsonl").read_text(encoding="utf-8").splitlines() if l}
    res = []
    if (d / "predictions.jsonl").exists():
        for l in reversed((d / "predictions.jsonl").read_text(encoding="utf-8").splitlines()):
            r = json.loads(l)
            if r["decision"] == "ALERTE_REVUE_HUMAINE" and r["id"] and r["id"] not in avis:
                res.append({k: r[k] for k in ["ts", "id", "score", "Amount", "heure", "motifs", "version"]})
            if len(res) >= min(limite, 200):
                break
    return {"alertes": res, "nombre": len(res)}


@app.post("/v1/alertes/{id_hache}/avis", dependencies=[Depends(verifier_cle)])
def donner_avis(id_hache: str, avis: Avis):
    """L'analyste tranche. Ces étiquettes alimentent le réentraînement."""
    journaliser("avis.jsonl", {"ts": datetime.now(timezone.utc).isoformat(), "id": id_hache, **avis.model_dump()})
    return {"enregistre": True}


@app.get("/v1/surveillance", dependencies=[Depends(verifier_cle)])
def surveillance():
    from api.config import ROOT
    f = ROOT / "monitoring" / "derniere_derive.json"
    if not f.exists():
        raise HTTPException(404, "Aucun rapport de dérive. Lancez python -m src.monitor.")
    h = ROOT / "monitoring" / "historique.jsonl"
    hist = [json.loads(l) for l in h.read_text(encoding="utf-8").splitlines()[-14:] if l] if h.exists() else []
    return {"dernier": json.loads(f.read_text(encoding="utf-8")),
            "historique": [{k: r.get(k) for k in ["date", "decision", "alertes_par_jour", "ratio_budget", "simulation"]}
                           for r in hist]}
