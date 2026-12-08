"""Étape DVC 5 : explication globale (SHAP), locale (SHAP + LIME), écarts entre groupes (Fairlearn)
et fiche modèle. Sorties dans reports/."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from fairlearn.metrics import MetricFrame, false_positive_rate, selection_rate
from lime.lime_tabular import LimeTabularExplainer
from sklearn.metrics import recall_score

from src.common import ROOT, input_cols, load_params
from src.features import noms_variables
from src.motifs import Expliqueur

BLEU, ROUGE = "#1F3A5F", "#990033"


def main():
    p = load_params()
    out = ROOT / "reports"
    model = joblib.load(ROOT / "models" / "model.joblib")
    meta = json.loads((ROOT / "models" / "model_meta.json").read_text())
    test = pd.read_parquet(ROOT / "data" / "processed" / "test.parquet")
    cols, noms = input_cols(p), noms_variables(p)
    proba = model.predict_proba(test[cols])[:, 1]
    alerte = proba >= meta["seuil_alerte"]

    # Échantillon : toutes les fraudes et 3 000 transactions normales
    rng = np.random.default_rng(p["seed"])
    idx = np.concatenate([np.where(test["Class"] == 1)[0],
                          rng.choice(np.where(test["Class"] == 0)[0], 3000, replace=False)])
    ech = test.iloc[idx]
    exp = Expliqueur(model, noms, fond=ech[cols].head(200))
    sv = exp.valeurs(ech[cols])
    Xt = pd.DataFrame(model.named_steps["prep"].transform(ech[cols]), columns=noms)

    imp = pd.Series(np.abs(sv).mean(0), index=noms).sort_values(ascending=False)
    imp.to_csv(out / "shap_importance.csv", header=["shap_moyen_abs"])
    plt.figure()
    shap.summary_plot(sv, Xt, max_display=12, show=False, plot_size=(8, 5))
    plt.title("SHAP : effet de chaque variable sur le score (test)")
    plt.tight_layout(); plt.savefig(out / "shap_global.png", dpi=150); plt.close("all")

    # Explication locale : la fraude détectée au score le plus élevé
    det = np.where(alerte & (test["Class"].to_numpy() == 1))[0]
    i = det[np.argmax(proba[det])]
    ligne = test.iloc[[i]]
    sv_l = exp.valeurs(ligne[cols])[0]
    base = exp.exp.expected_value
    base = float(np.ravel(base)[-1])
    expl = shap.Explanation(values=sv_l, base_values=base,
                            data=model.named_steps["prep"].transform(ligne[cols])[0], feature_names=noms)
    plt.figure()
    shap.plots.waterfall(expl, max_display=10, show=False)
    plt.title(f"Transaction de test n° {i} : score {proba[i]:.3f}")
    plt.tight_layout(); plt.savefig(out / "shap_local.png", dpi=150, bbox_inches="tight"); plt.close("all")
    motifs = exp.motifs(ligne[cols])[0]

    # LIME sur la même transaction, pour comparer deux méthodes locales
    Xtr = model.named_steps["prep"].transform(test[cols].sample(5000, random_state=p["seed"]))
    lime_exp = LimeTabularExplainer(Xtr, feature_names=noms, class_names=["légitime", "fraude"],
                                    mode="classification", random_state=p["seed"])
    f = lambda Z: model.named_steps["model"].predict_proba(Z)
    le = lime_exp.explain_instance(model.named_steps["prep"].transform(ligne[cols])[0], f, num_features=8)
    fig = le.as_pyplot_figure(); fig.set_size_inches(8, 4.5)
    plt.title("LIME : même transaction"); plt.tight_layout()
    plt.savefig(out / "lime_local.png", dpi=150); plt.close("all")

    # Écarts entre groupes : les données ne contiennent aucune variable sur la personne.
    # On compare deux groupes de transactions. Le test couvre 16h-24h du deuxième jour :
    # la comparaison horaire oppose donc la soirée (20h-24h) à l'après-midi (16h-20h).
    y = test["Class"].to_numpy()
    heure = ((test["Time"] // 3600) % 24).to_numpy()
    groupes = {"periode": np.where(heure >= 20, "soirée (20h-24h)", "après-midi (16h-20h)"),
               "montant": np.where(test["Amount"] < 10, "petit montant (< 10)", "montant >= 10")}
    equite = {}
    for nom, g in groupes.items():
        mf = MetricFrame(metrics={"rappel": recall_score, "taux_faux_positifs": false_positive_rate,
                                  "taux_alerte": selection_rate},
                         y_true=y, y_pred=alerte.astype(int), sensitive_features=g)
        t = mf.by_group
        t["transactions"] = pd.Series(g).value_counts()
        t["fraudes"] = pd.Series(y).groupby(g).sum()
        equite[nom] = {"par_groupe": t.reset_index().to_dict(orient="records"),
                       "ecart_rappel": float(mf.difference()["rappel"]),
                       "ecart_faux_positifs": float(mf.difference()["taux_faux_positifs"]),
                       "ratio_taux_alerte": float(mf.ratio()["taux_alerte"])}

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for a, (nom, e) in zip(ax, equite.items()):
        d = pd.DataFrame(e["par_groupe"]).set_index(e["par_groupe"] and list(e["par_groupe"][0].keys())[0])
        d[["rappel"]].plot.bar(ax=a, color=[BLEU], legend=False, rot=0)
        a2 = a.twinx(); a2.plot(range(len(d)), d["taux_faux_positifs"] * 1000, "o", color=ROUGE)
        a2.set_ylabel("Faux positifs pour 1 000 légitimes", color=ROUGE)
        a.set_ylabel("Rappel"); a.set_ylim(0, 1); a.set_xlabel(""); a.set_title(f"Groupe : {nom}")
    fig.tight_layout(); fig.savefig(out / "equite.png", dpi=150); plt.close("all")

    res = {"importance_globale_top10": imp.head(10).round(4).to_dict(),
           "transaction_expliquee": {"indice_test": int(i), "score": float(proba[i]), "motifs": motifs,
                                     "lime_top5": [[a, round(b, 4)] for a, b in le.as_list()[:5]]},
           "equite": equite}
    (out / "explicabilite.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str))
    ecrire_fiche(p, meta, res)
    print(json.dumps(res, indent=2, ensure_ascii=False, default=str)[:3000])


def ecrire_fiche(p, meta, res):
    m = json.loads((ROOT / "reports" / "metrics.json").read_text())
    b = m["politique_budget"]
    top = ", ".join(list(res["importance_globale_top10"])[:5])
    fiche = f"""# Fiche modèle : {meta['nom']} v{meta['version']}

## Usage prévu
Classer chaque paiement par carte selon son risque de fraude. Au-dessus du seuil ({meta['seuil_alerte']:.4f}),
la transaction est suspendue et envoyée à un analyste, qui confirme ou libère le paiement.
Le modèle ne bloque jamais seul une carte ni un client.

## Usages interdits
- Refuser un crédit, résilier un compte ou noter un client.
- Décider sans revue humaine.
- Appliquer le modèle à une autre banque ou une autre période sans nouvelle validation.

## Données
Jeu « Credit Card Fraud Detection » (ULB, Worldline), 284 807 transactions de porteurs européens sur
deux jours de septembre 2013, dont 492 fraudes. Les variables V1 à V28 sont des composantes ACP
anonymisées par l'émetteur ; seuls Time et Amount sont en clair. Licence ODbL (base de données ouverte).
Découpage temporel : 60 % d'entraînement, 20 % de validation, 20 % de test (les dernières heures).

## Modèle
Famille : {meta['famille']}. Pré-traitement : heure de la journée, log du montant, standardisation.
Seuil fixé par le budget d'alertes : {p['business']['alertes_par_jour']} alertes par jour.

## Performances sur le test (distribution réelle, {b['fraudes']} fraudes)
- PR-AUC : {m['pr_auc']:.3f} ; ROC-AUC : {m['roc_auc']:.3f}
- Au seuil du budget : {b['fraudes_detectees']} fraudes détectées sur {b['fraudes']} (rappel {b['rappel']:.1%}),
  précision {b['precision']:.1%}, {b['alertes_par_jour']:.0f} alertes par jour.
- Montant de fraude intercepté : {b['montant_intercepte']:.0f} sur {b['montant_fraude_total']:.0f}.

## Explicabilité
Variables les plus influentes (SHAP) : {top}. Chaque alerte de l'API porte ses trois motifs principaux.

## Écarts entre groupes
Aucune donnée sur la personne. Écarts mesurés entre groupes de transactions :
- soirée / après-midi : écart de rappel {res['equite']['periode']['ecart_rappel']:.2f}, écart de faux positifs {res['equite']['periode']['ecart_faux_positifs']:.4f}
- petit / gros montant : écart de rappel {res['equite']['montant']['ecart_rappel']:.2f}, écart de faux positifs {res['equite']['montant']['ecart_faux_positifs']:.4f}

## Limites
- 474 fraudes au total après dédoublonnage, dont 74 dans le test : un écart d'une fraude change le rappel de 1,4 point.
- Deux jours de données seulement : aucune saisonnalité, aucun week-end.
- Les composantes ACP ne sont pas interprétables par un analyste ; les motifs en V14 ou V4
  indiquent où regarder, pas pourquoi.

## Protection des données (loi 09-08)
Le jeu ne contient ni numéro de carte ni identité. L'API ne journalise que le score, la décision,
la version du modèle et un identifiant de transaction haché ; aucune donnée brute n'est conservée.
"""
    (ROOT / "reports" / "fiche_modele.md").write_text(fiche, encoding="utf-8")


if __name__ == "__main__":
    main()
