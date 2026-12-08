"""Tests des règles métier : seuil par budget, bilan, PSI, validation des données."""
import numpy as np
import pandas as pd
import pytest

from src.common import bilan, load_params, seuil_budget, taux_alerte
from src.monitor import psi
from src.prepare import valider


def test_seuil_respecte_le_budget():
    p = load_params()
    s = np.random.default_rng(0).random(100_000)
    part = (s >= seuil_budget(s, p)).mean()
    assert abs(part - taux_alerte(p)) < 2e-4


def test_seuil_n_est_pas_0_5():
    p = load_params()
    s = np.random.default_rng(1).beta(0.5, 20, 50_000)
    assert seuil_budget(s, p) != 0.5


def test_bilan_compte_juste():
    p = load_params()
    b = bilan([1, 0, 1, 0], [100, 10, 50, 5], [True, True, False, False], p)
    assert b["fraudes_detectees"] == 1 and b["rappel"] == 0.5 and b["precision"] == 0.5
    assert b["montant_intercepte"] == 100 and b["cout_revue"] == 2 * p["business"]["cout_revue"]


def test_psi_nul_sans_derive_et_fort_avec():
    rng = np.random.default_rng(0)
    a = rng.normal(size=20_000)
    assert psi(a, rng.normal(size=20_000)) < 0.02
    assert psi(a, rng.normal(1.5, 1, 20_000)) > 0.2


def test_validation_refuse_un_montant_negatif():
    p = load_params()
    df = pd.DataFrame({c: [0.0, 1.0] for c in ["Time", "Amount"] + p["features"]["pca"]} | {"Class": [0, 1]})
    valider(df, p)
    df.loc[0, "Amount"] = -3
    with pytest.raises(AssertionError):
        valider(df, p)
