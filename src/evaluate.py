"""Étape DVC 4 : évaluation du champion sur le test, dernières heures jamais vues, distribution réelle."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from src.common import ROOT, bilan, input_cols, jours, load_params

BLEU, ROUGE, VERT, GRIS = "#1F3A5F", "#990033", "#00B050", "#9AA5B1"


def main():
    p = load_params()
    model = joblib.load(ROOT / "models" / "model.joblib")
    meta = json.loads((ROOT / "models" / "model_meta.json").read_text())
    test = pd.read_parquet(ROOT / "data" / "processed" / "test.parquet")
    y = test["Class"].to_numpy()
    proba = model.predict_proba(test[input_cols(p)])[:, 1]
    seuil = meta["seuil_alerte"]           # fixé sur la validation, appliqué tel quel
    b = bilan(y, test["Amount"], proba >= seuil, p)
    b["alertes_par_jour"] = b["alertes"] / jours(test)

    # Références sans modèle et piège du seuil 0,5
    naif = {"exactitude_tout_legitime": float((y == 0).mean())}
    b05 = bilan(y, test["Amount"], proba >= 0.5, p)
    regle = bilan(y, test["Amount"], (test["Amount"] > test["Amount"].quantile(1 - b["alertes"] / len(test))).to_numpy(), p)

    # Rappel selon la taille du montant : une fraude de 1 € ne pèse pas comme une de 1 000 €
    seg = []
    for nom, masque in [("montant < 10", test["Amount"] < 10), ("10 à 100", test["Amount"].between(10, 100)),
                        ("> 100", test["Amount"] > 100)]:
        m = masque.to_numpy()
        seg.append({"segment": nom, "transactions": int(m.sum()), "fraudes": int(y[m].sum()),
                    "rappel": float(((proba >= seuil) & (y == 1) & m).sum() / max(y[m].sum(), 1))})

    metrics = {"modele": f"{meta['nom']} v{meta['version']} ({meta['famille']})", "seuil": seuil,
               "pr_auc": average_precision_score(y, proba), "roc_auc": roc_auc_score(y, proba),
               "politique_budget": b, "politique_seuil_0_5": b05, "regle_gros_montants_meme_volume": regle,
               "modele_naif": naif, "segments_montant": seg,
               "critere_rappel_atteint": bool(b["rappel"] >= p["success"]["rappel_min_au_budget"]),
               "critere_budget_respecte": bool(b["alertes_par_jour"] <= p["business"]["alertes_par_jour"] * 1.1)}
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    pr, rc, _ = precision_recall_curve(y, proba)
    ax[0].plot(rc, pr, color=BLEU, lw=2, label=f"Champion (PR-AUC {metrics['pr_auc']:.3f})")
    ax[0].axhline(y.mean(), color=GRIS, ls="--", label=f"Hasard ({100*y.mean():.2f} %)")
    ax[0].scatter([b["rappel"]], [b["precision"]], color=ROUGE, zorder=5, label="Point de fonctionnement (budget)")
    ax[0].set_xlabel("Rappel"); ax[0].set_ylabel("Précision"); ax[0].set_title("Précision-rappel sur le test")
    ax[0].legend(frameon=False, loc="lower left")
    budgets = np.arange(25, 1001, 25)
    rap = []
    for a in budgets:
        k = int(a * jours(test))
        s = np.sort(proba)[-k] if k else 1.0
        rap.append(bilan(y, test["Amount"], proba >= s, p)["rappel"])
    ax[1].plot(budgets, rap, color=BLEU, lw=2)
    ax[1].axvline(p["business"]["alertes_par_jour"], color=VERT, ls=":", label="Budget retenu : 200 alertes/jour")
    ax[1].axhline(p["success"]["rappel_min_au_budget"], color=ROUGE, ls="--", label="Critère de succès : 75 %")
    ax[1].set_xlabel("Alertes par jour"); ax[1].set_ylabel("Part des fraudes détectées")
    ax[1].set_title("Rappel selon le budget d'alertes"); ax[1].legend(frameon=False, loc="lower right")
    for a in ax: a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(ROOT / "reports" / "evaluation.png", dpi=150)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
