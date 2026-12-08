"""Recherche automatique (FLAML, puis H2O AutoML) comparée à une référence simple.

Chaque approche devient un run MLflow avec les mêmes métriques que le balayage.
Usage : python -m src.automl [--skip-h2o]
"""
import argparse
import json
import os
import time

os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")

import mlflow
import numpy as np
import pandas as pd
from flaml import AutoML
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.common import ROOT, input_cols, load_params
from src.features import make_preprocessor
from src.train import evaluate, load_split


class H2OWrapper:
    """Donne à un modèle H2O l'interface predict_proba de scikit-learn."""
    def __init__(self, model, cols):
        self.model, self.cols = model, cols

    def predict_proba(self, X):
        import h2o
        p1 = self.model.predict(h2o.H2OFrame(X[self.cols])).as_data_frame()["p1"].to_numpy()
        return np.column_stack([1 - p1, p1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-h2o", action="store_true")
    args = ap.parse_args()
    p = load_params()
    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    mlflow.set_experiment(p["mlflow"]["experiment"])
    train, val = load_split("train"), load_split("val")
    cols, rows = input_cols(p), []

    # 1. Référence simple : régression logistique sans réglage.
    ref = Pipeline([("prep", make_preprocessor(p)), ("model", LogisticRegression(max_iter=3000))])
    t0 = time.perf_counter(); ref.fit(train[cols], train["Class"])
    m = evaluate(ref, val, p) | {"duree_recherche_s": time.perf_counter() - t0}
    with mlflow.start_run(run_name="reference_logreg_defaut"):
        mlflow.set_tags({"famille": "logreg", "etape": "automl_comparaison"}); mlflow.log_metrics(m)
    rows.append({"approche": "Référence : régression logistique", **m})

    # 2. FLAML : budget de temps fixe, métrique alignée sur la nôtre (average precision).
    prep = make_preprocessor(p).fit(train[cols])
    automl = AutoML()
    t0 = time.perf_counter()
    automl.fit(prep.transform(train[cols]), train["Class"], task="classification", metric="ap",
               time_budget=p["automl"]["flaml_time_budget"], seed=p["seed"], verbose=0,
               estimator_list=["lgbm", "rf", "extra_tree", "xgboost"], eval_method="holdout")
    dur = time.perf_counter() - t0
    pipe = Pipeline([("prep", prep), ("model", automl.model.estimator)])
    m = evaluate(pipe, val, p) | {"duree_recherche_s": dur}
    with mlflow.start_run(run_name="flaml_automl"):
        mlflow.set_tags({"famille": "flaml", "etape": "automl_comparaison"})
        mlflow.log_params({"meilleur_estimateur": automl.best_estimator,
                           "budget_s": p["automl"]["flaml_time_budget"]})
        mlflow.log_metrics(m)
    rows.append({"approche": f"FLAML ({automl.best_estimator})", **m})

    # 3. H2O AutoML : demande Java ; ignoré proprement s'il manque.
    if not args.skip_h2o:
        try:
            import h2o
            from h2o.automl import H2OAutoML
            h2o.init(nthreads=-1, max_mem_size="3G", verbose=False)
            h2o.no_progress()
            tr = h2o.H2OFrame(train[cols + ["Class"]]); tr["Class"] = tr["Class"].asfactor()
            aml = H2OAutoML(max_models=p["automl"]["h2o_max_models"], max_runtime_secs=p["automl"]["h2o_max_runtime_s"],
                            seed=p["seed"], sort_metric="AUCPR",
                            exclude_algos=["DeepLearning", "StackedEnsemble"])
            t0 = time.perf_counter(); aml.train(x=cols, y="Class", training_frame=tr)
            dur = time.perf_counter() - t0
            m = evaluate(H2OWrapper(aml.leader, cols), val, p) | {"duree_recherche_s": dur}
            with mlflow.start_run(run_name="h2o_automl"):
                mlflow.set_tags({"famille": "h2o", "etape": "automl_comparaison"})
                mlflow.log_params({"leader": aml.leader.model_id, "max_models": p["automl"]["h2o_max_models"]})
                mlflow.log_metrics(m)
            rows.append({"approche": f"H2O AutoML ({aml.leader.algo})", **m})
            aml.leaderboard.as_data_frame().to_csv(ROOT / "reports" / "h2o_leaderboard.csv", index=False)
            h2o.cluster().shutdown()
        except Exception as exc:
            print(f"H2O ignoré : {exc}")

    best = json.loads((ROOT / "reports" / "train_summary.json").read_text())["meilleur"]
    rows.append({"approche": f"Balayage manuel ({best['famille']})",
                 **{k: best[k] for k in ["pr_auc", "roc_auc", "rappel_budget", "precision_budget",
                                         "economie_nette", "latence_us_par_ligne"]}})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "reports" / "automl_comparison.csv", index=False)
    print(df[["approche", "pr_auc", "rappel_budget", "precision_budget", "latence_us_par_ligne"]].to_string(index=False))


if __name__ == "__main__":
    main()
