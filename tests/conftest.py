"""Prépare l'environnement de test. Sans modèle réel (cas de la CI), on entraîne un petit modèle
synthétique de même interface : les tests vérifient le service, pas la qualité du modèle."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from src.common import ROOT, input_cols, load_params

CLE = "cle-de-test-0123456789abcdef"
os.environ["API_KEY"] = CLE
os.environ.setdefault("PSEUDO_SALT", "sel-test")

REEL = (ROOT / "models" / "model.joblib").exists() and not os.environ.get("FORCER_SYNTHETIQUE")


def _modele_synthetique(tmp):
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.pipeline import Pipeline

    from src.features import make_preprocessor
    p = load_params()
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(3000, 30)), columns=input_cols(p))
    X["Time"] = rng.uniform(0, 172800, 3000); X["Amount"] = rng.exponential(80, 3000)
    y = (X["V14"] < -1.8).astype(int)
    pipe = Pipeline([("prep", make_preprocessor(p)), ("model", HistGradientBoostingClassifier(max_iter=50))]).fit(X, y)
    joblib.dump(pipe, tmp / "model.joblib")
    (tmp / "model_meta.json").write_text(json.dumps({"nom": "fraude-carte", "version": 0, "famille": "synthetique",
                                                     "run_id": "test", "pr_auc_val": 0, "seuil_alerte": 0.5}))


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("modele")
    if not REEL:
        _modele_synthetique(tmp)
        os.environ["MODEL_PATH"], os.environ["META_PATH"] = str(tmp / "model.joblib"), str(tmp / "model_meta.json")
    os.environ["LOG_DIR"] = str(tmp_path_factory.mktemp("logs"))
    from fastapi.testclient import TestClient

    from api.main import app
    with TestClient(app) as c:
        yield c


@pytest.fixture
def tx():
    """Transaction légitime type (valeurs proches de zéro)."""
    return {"Time": 50000.0, "Amount": 25.5, **{f"V{i}": 0.1 for i in range(1, 29)}, "id_transaction": "T-1"}


@pytest.fixture
def tx_fraude():
    """Transaction réelle du test étiquetée fraude (ou fraude synthétique sans données)."""
    f = ROOT / "data" / "processed" / "test.parquet"
    if REEL and f.exists():
        t = pd.read_parquet(f)
        r = t[t.Class == 1].iloc[3]
        return {**{c: float(r[c]) for c in input_cols(load_params())}, "id_transaction": "T-F"}
    return {"Time": 1000.0, "Amount": 1.0, **{f"V{i}": 0.0 for i in range(1, 29)}, "V14": -6.0, "id_transaction": "T-F"}


HEADERS = {"X-API-Key": CLE}
