"""Étape DVC 2 : balayage de 15 configurations journalisées dans MLflow.

Toutes les métriques sont calculées sur la validation à sa distribution réelle (0,10 % de fraudes).
Le meilleur pipeline (PR-AUC) est enregistré au registre avec l'alias `challenger` ;
src/promote.py décide ensuite s'il devient `champion`.
"""
import json
import os
import time

os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.common import ROOT, bilan, input_cols, load_params, seuil_budget
from src.features import make_preprocessor


def load_split(name):
    return pd.read_parquet(ROOT / "data" / "processed" / f"{name}.parquet")


def evaluate(model, df, p, seuil=None):
    """Métriques sur la distribution réelle. Le seuil vient du budget d'alertes."""
    X, y = df[input_cols(p)], df["Class"].to_numpy()
    t0 = time.perf_counter()
    proba = model.predict_proba(X)[:, 1]
    us = (time.perf_counter() - t0) * 1e6 / len(X)
    s = seuil_budget(proba, p) if seuil is None else seuil
    b = bilan(y, df["Amount"], proba >= s, p)
    return {"pr_auc": average_precision_score(y, proba), "roc_auc": roc_auc_score(y, proba),
            "rappel_budget": b["rappel"], "precision_budget": b["precision"],
            "part_montant_intercepte": b["part_montant_intercepte"], "economie_nette": b["economie_nette"],
            "latence_us_par_ligne": us, "seuil": s}


def sous_echantillonner(df, ratio, seed):
    """Garde toutes les fraudes et tire des transactions normales pour atteindre `ratio`."""
    fraudes = df[df["Class"] == 1]
    normales = df[df["Class"] == 0].sample(n=int(len(fraudes) / ratio), random_state=seed)
    return pd.concat([fraudes, normales]).sort_values("Time")


def candidates(p):
    seed, sw = p["seed"], p["sweep"]
    for C in sw["logreg_C"]:
        yield "logreg", {"C": C}, LogisticRegression(C=C, max_iter=3000), None
    for cfg in sw["rf"]:
        yield "random_forest", cfg, RandomForestClassifier(**cfg, min_samples_leaf=3, n_jobs=-1,
                                                            random_state=seed), None
    for cfg in sw["hgb"]:
        yield "hist_gb", cfg, HistGradientBoostingClassifier(**cfg, max_iter=300, l2_regularization=1.0,
                                                             early_stopping=True, random_state=seed), None
    base = {"learning_rate": 0.05, "max_depth": 3}
    for w in sw["hgb_poids_classe"]:
        cfg = base | {"poids_fraude": w}
        yield "hist_gb_pondere", cfg, HistGradientBoostingClassifier(
            **base, max_iter=300, l2_regularization=1.0, early_stopping=True, random_state=seed,
            class_weight={0: 1, 1: w}), None
    for r in sw["sous_echantillonnage"]:
        yield "hist_gb_sous_ech", base | {"ratio": r}, HistGradientBoostingClassifier(
            **base, max_iter=300, l2_regularization=1.0, early_stopping=True, random_state=seed), r


def fenetre_recente():
    """Réentraînement : on ajoute la première moitié de la validation (données plus récentes)
    à l'entraînement ; la seconde moitié sert à choisir le modèle et à fixer le seuil."""
    train, val = load_split("train"), load_split("val")
    m = len(val) // 2
    return pd.concat([train, val.iloc[:m]]), val.iloc[m:]


def main(recent: bool = False, configs: list[str] | None = None):
    p = load_params()
    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    mlflow.set_experiment(p["mlflow"]["experiment"])
    train, val = fenetre_recente() if recent else (load_split("train"), load_split("val"))
    cols = input_cols(p)
    results = []
    with mlflow.start_run(run_name="balayage") as parent:
        mlflow.log_params({"n_train": len(train), "n_val": len(val),
                           "alertes_par_jour": p["business"]["alertes_par_jour"]})
        mlflow.set_tag("fenetre", "recente" if recent else "initiale")
        for i, (family, cfg, est, ratio) in enumerate(candidates(p)):
            if configs and family not in configs:
                continue
            tr = sous_echantillonner(train, ratio, p["seed"]) if ratio else train
            pipe = Pipeline([("prep", make_preprocessor(p)), ("model", est)])
            with mlflow.start_run(run_name=f"{family}-{i:02d}", nested=True) as run:
                t0 = time.perf_counter()
                pipe.fit(tr[cols], tr["Class"])
                m = evaluate(pipe, val, p)
                m["duree_entrainement_s"] = time.perf_counter() - t0
                if ratio:
                    # Le piège du sujet : évaluer sur un jeu rééquilibré gonfle le score.
                    m["pr_auc_val_reequilibree_TROMPEUR"] = evaluate(
                        pipe, sous_echantillonner(val, ratio, p["seed"]), p)["pr_auc"]
                mlflow.set_tags({"famille": family, "etape": "balayage"})
                mlflow.log_params({"famille": family, "lignes_entrainement": len(tr),
                                   **{k: str(v) for k, v in cfg.items()}})
                mlflow.log_metrics(m)
                sig = infer_signature(val[cols].head(5), pipe.predict_proba(val[cols].head(5))[:, 1])
                mlflow.sklearn.log_model(pipe, "model", signature=sig, input_example=val[cols].head(2))
                results.append({"run_id": run.info.run_id, "famille": family, "cfg": str(cfg), **m})
                extra = f" (rééquilibré : {m['pr_auc_val_reequilibree_TROMPEUR']:.3f})" if ratio else ""
                print(f"{family:17s} {str(cfg):55s} PR-AUC={m['pr_auc']:.4f} rappel@budget={m['rappel_budget']:.3f}{extra}")
        best = max(results, key=lambda r: r["pr_auc"])
        mlflow.log_metric("meilleur_pr_auc", best["pr_auc"])
        mlflow.set_tag("meilleur_run", best["run_id"])

    name = p["mlflow"]["model_name"]
    mv = mlflow.register_model(f"runs:/{best['run_id']}/model", name)
    client = mlflow.MlflowClient()
    client.set_registered_model_alias(name, "challenger", mv.version)
    client.set_model_version_tag(name, mv.version, "pr_auc_val", f"{best['pr_auc']:.4f}")
    client.set_model_version_tag(name, mv.version, "seuil_budget", f"{best['seuil']:.6f}")
    client.set_model_version_tag(name, mv.version, "famille", best["famille"])
    client.set_model_version_tag(name, mv.version, "fenetre", "recente" if recent else "initiale")
    # Un réentraînement n'écrase pas les sorties suivies par DVC.
    suffixe = "_reentrainement" if recent else ""
    pd.DataFrame(results).to_csv(ROOT / "reports" / f"sweep_results{suffixe}.csv", index=False)
    (ROOT / "reports" / f"train_summary{suffixe}.json").write_text(json.dumps(
        {"meilleur": best, "version_registre": int(mv.version), "nb_runs": len(results)}, indent=2))
    print(f"\nMeilleur : {best['famille']} {best['cfg']} PR-AUC={best['pr_auc']:.4f} -> v{mv.version} (challenger)")
    return {"version": int(mv.version), "pr_auc": best["pr_auc"]}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fenetre-recente", action="store_true", help="réentraînement sur données récentes")
    ap.add_argument("--familles", nargs="*", help="limiter le balayage à ces familles")
    a = ap.parse_args()
    main(a.fenetre_recente, a.familles)
