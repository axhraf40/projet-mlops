"""Surveillance : dérive des entrées (PSI), dérive du volume d'alertes, décision de réentraînement.

  python -m src.monitor                       # compare le test (production simulée) à l'entraînement
  python -m src.monitor --simuler-derive      # injecte une dérive : montants x3, V14 décalée
  python -m src.monitor --source journal      # compare les transactions réellement reçues par l'API
Écrit monitoring/derniere_derive.json, monitoring/historique.jsonl et reports/derive.png.
"""
import argparse
import json
from datetime import datetime, timezone

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common import ROOT, input_cols, jours, load_params

SURVEILLEES = ["Amount", "heure", "V14", "V4", "V12", "V10", "V17"]


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index sur les déciles de la référence."""
    qs = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    qs[0], qs[-1] = -np.inf, np.inf
    r = np.histogram(ref, qs)[0] / len(ref)
    c = np.histogram(cur, qs)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def avec_heure(df):
    df = df.copy()
    df["heure"] = (df["Time"] // 3600) % 24
    return df


def simuler_derive(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Scénario : un nouveau commerçant en ligne attire de gros paniers et un profil d'achat différent."""
    rng = np.random.default_rng(seed)
    d = df.copy()
    d["Amount"] = d["Amount"] * 3
    d["V14"] = d["V14"] - 1.5 + rng.normal(0, 0.3, len(d))
    d["V4"] = d["V4"] + 1.0
    return d


def niveau(v, p):
    m = p["monitoring"]
    return "ALERTE" if v >= m["psi_alerte"] else "SURVEILLANCE" if v >= m["psi_surveillance"] else "OK"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--simuler-derive", action="store_true")
    ap.add_argument("--source", choices=["val", "test", "journal"], default="test")
    a = ap.parse_args()
    p = load_params()
    ref = avec_heure(pd.read_parquet(ROOT / "data" / "processed" / "train.parquet"))
    if a.source == "journal":
        f = ROOT / "monitoring" / "logs" / "predictions.jsonl"
        cur = pd.read_json(f, lines=True)
        scores = cur["score"].to_numpy()
        duree_j = max((pd.to_datetime(cur["ts"]).max() - pd.to_datetime(cur["ts"]).min()).total_seconds() / 86400, 1 / 24)
    else:
        cur = pd.read_parquet(ROOT / "data" / "processed" / f"{a.source}.parquet")
        if a.simuler_derive:
            cur = simuler_derive(cur, p["seed"])
        duree_j = jours(cur)
        model = joblib.load(ROOT / "models" / "model.joblib")
        scores = model.predict_proba(cur[input_cols(p)])[:, 1]
        cur = avec_heure(cur)
    meta = json.loads((ROOT / "models" / "model_meta.json").read_text())

    # Référence aux mêmes heures : les composantes ACP varient avec l'heure de la journée.
    # Comparer un soir à une journée entière déclencherait une fausse alerte (V12 à 0,30 sans dérive réelle).
    if "heure" in cur.columns:
        heures = set(cur["heure"].astype(int).unique())
        ref_h = ref[ref["heure"].astype(int).isin(heures)]
        if len(ref_h) > 5000:
            ref = ref_h
    cols = [c for c in SURVEILLEES if c in cur.columns]
    vals = {c: round(psi(ref[c].to_numpy(), cur[c].to_numpy()), 4) for c in cols if c != "heure"}
    # L'heure n'est pas surveillée par PSI : un extrait de quelques heures couvre forcément peu d'heures.
    alertes_j = float((scores >= meta["seuil_alerte"]).sum() / duree_j)
    ratio_budget = alertes_j / p["business"]["alertes_par_jour"]
    pire = max(vals.values())
    derive = pire >= p["monitoring"]["psi_alerte"]
    budget = ratio_budget >= p["monitoring"]["depassement_budget_max"]
    rapport = {
        "date": datetime.now(timezone.utc).isoformat(), "source": a.source, "simulation": a.simuler_derive,
        "modele_version": meta["version"], "transactions": len(cur), "reference_lignes": len(ref),
        "psi": vals, "niveaux": {c: niveau(v, p) for c, v in vals.items()},
        "alertes_par_jour": round(alertes_j, 1), "ratio_budget": round(ratio_budget, 2),
        "decision": ("REENTRAINER" if derive else "REVOIR_SEUIL" if budget else "RIEN"),
        "motif": ("PSI " + ", ".join(c for c, v in vals.items() if v >= p["monitoring"]["psi_alerte"]) if derive
                  else f"volume d'alertes à {ratio_budget:.0%} du budget" if budget else "aucune dérive au-dessus des seuils"),
    }
    (ROOT / "monitoring").mkdir(exist_ok=True)
    (ROOT / "monitoring" / "derniere_derive.json").write_text(json.dumps(rapport, indent=2, ensure_ascii=False))
    with open(ROOT / "monitoring" / "historique.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rapport, ensure_ascii=False) + "\n")

    fig, ax = plt.subplots(figsize=(8, 3.6))
    couleurs = ["#990033" if v >= p["monitoring"]["psi_alerte"] else "#E0A100" if v >= p["monitoring"]["psi_surveillance"]
                else "#1F3A5F" for v in vals.values()]
    ax.bar(list(vals), list(vals.values()), color=couleurs)
    ax.axhline(p["monitoring"]["psi_alerte"], color="#990033", ls="--", label="Seuil d'alerte (0,20)")
    ax.axhline(p["monitoring"]["psi_surveillance"], color="#E0A100", ls=":", label="Surveillance (0,10)")
    ax.set_ylabel("PSI"); ax.legend(frameon=False)
    ax.set_title(("Dérive simulée" if a.simuler_derive else "Production sans dérive") + f" : décision {rapport['decision']}")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / ("derive_simulee.png" if a.simuler_derive else "derive.png"), dpi=150)
    print(json.dumps(rapport, indent=2, ensure_ascii=False))
    return rapport


if __name__ == "__main__":
    main()
