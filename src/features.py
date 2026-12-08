"""Pré-traitement inclus dans le pipeline servi : l'API reçoit les champs bruts de la transaction."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def ajouter_variables(X: pd.DataFrame) -> pd.DataFrame:
    """Heure de la journée (la fraude se concentre la nuit) et montant en échelle log."""
    X = X.copy()
    X["heure"] = (X["Time"] // 3600) % 24
    X["log_montant"] = np.log1p(X["Amount"].clip(lower=0))
    return X.drop(columns=["Time"])


def make_preprocessor(p: dict) -> Pipeline:
    cols = ["Amount", "log_montant", "heure"] + p["features"]["pca"]
    return Pipeline([
        ("variables", FunctionTransformer(ajouter_variables)),
        ("echelle", ColumnTransformer([("num", StandardScaler(), cols)], verbose_feature_names_out=False)),
    ])


def noms_variables(p: dict) -> list[str]:
    return ["Amount", "log_montant", "heure"] + p["features"]["pca"]
