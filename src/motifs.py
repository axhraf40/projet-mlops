"""Motifs d'une alerte : les trois variables qui poussent le plus le score vers « fraude ».

Partagé par l'API et le rapport d'explicabilité. Les contributions sont des valeurs SHAP,
calculées dans l'espace des variables du modèle (après pré-traitement).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap

LIBELLES = {
    "Amount": "montant de la transaction", "log_montant": "montant (échelle log)",
    "heure": "heure de la transaction",
}


def libelle(nom: str) -> str:
    return LIBELLES.get(nom, f"composante anonymisée {nom}")


class Expliqueur:
    def __init__(self, pipeline, noms: list[str], fond: pd.DataFrame | None = None):
        self.prep = pipeline.named_steps["prep"]
        self.model = pipeline.named_steps["model"]
        self.noms = noms
        if hasattr(self.model, "coef_"):
            bg = self.prep.transform(fond) if fond is not None else np.zeros((1, len(noms)))
            self.exp = shap.LinearExplainer(self.model, bg)
        else:
            self.exp = shap.TreeExplainer(self.model)

    def valeurs(self, X: pd.DataFrame) -> np.ndarray:
        sv = self.exp.shap_values(self.prep.transform(X))
        if isinstance(sv, list):          # anciens explainers : une matrice par classe
            sv = sv[1]
        sv = np.asarray(sv)
        return sv[..., 1] if sv.ndim == 3 else sv

    def motifs(self, X: pd.DataFrame, top: int = 3) -> list[list[dict]]:
        out = []
        brut = X.reset_index(drop=True)
        for i, ligne in enumerate(self.valeurs(X)):
            idx = np.argsort(-ligne)[:top]
            out.append([{"variable": self.noms[j], "libelle": libelle(self.noms[j]),
                         "contribution": round(float(ligne[j]), 4),
                         "valeur": round(float(brut.loc[i, self.noms[j]]), 4)
                         if self.noms[j] in brut.columns else None} for j in idx])
        return out
