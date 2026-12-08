"""Fonctions partagées : paramètres, colonnes, seuil par budget d'alertes, gain métier."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_params() -> dict:
    with open(ROOT / "params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def input_cols(p: dict) -> list[str]:
    """Colonnes reçues par l'API, dans l'ordre : Time, Amount, V1..V28."""
    return p["features"]["brutes"] + p["features"]["pca"]


def taux_alerte(p: dict) -> float:
    """Part des transactions que l'équipe peut examiner : 200 / 142 404 = 0,14 %."""
    b = p["business"]
    return b["alertes_par_jour"] / b["transactions_par_jour"]


def seuil_budget(scores, p: dict) -> float:
    """Seuil fixé par le budget d'alertes, calculé sur la validation, jamais 0,5."""
    return float(np.quantile(np.asarray(scores), 1 - taux_alerte(p)))


def bilan(y, montants, alertes, p: dict) -> dict:
    """Bilan d'une politique d'alerte sur la distribution réelle."""
    y, alertes, montants = np.asarray(y), np.asarray(alertes, bool), np.asarray(montants)
    tp = int((y[alertes] == 1).sum())
    n_fraudes = int(y.sum())
    montant_fraude = float(montants[y == 1].sum())
    intercepte = float(montants[alertes & (y == 1)].sum())
    cout = p["business"]["cout_revue"] * int(alertes.sum())
    return {
        "alertes": int(alertes.sum()),
        "fraudes": n_fraudes,
        "fraudes_detectees": tp,
        "rappel": tp / n_fraudes if n_fraudes else float("nan"),
        "precision": tp / alertes.sum() if alertes.sum() else 0.0,
        "montant_fraude_total": montant_fraude,
        "montant_intercepte": intercepte,
        "part_montant_intercepte": intercepte / montant_fraude if montant_fraude else float("nan"),
        "cout_revue": cout,
        "economie_nette": intercepte - cout,
    }


def jours(df: pd.DataFrame) -> float:
    """Durée couverte par un extrait, en jours (Time est en secondes)."""
    return max((df["Time"].max() - df["Time"].min()) / 86400, 1e-9)
