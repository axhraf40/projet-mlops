"""Flux Prefect quotidien : contrôle de dérive, réentraînement conditionnel, promotion ou maintien.

  python -m flows.surveillance_flow                       # une exécution
  python -m flows.surveillance_flow --simuler-derive      # démonstration de soutenance
  python -m flows.surveillance_flow --planifier           # tous les jours à 6 h (Prefect serve)

Politique : un PSI >= 0,20 sur une variable surveillée déclenche un réentraînement sur la fenêtre
récente. Le challenger n'est promu que s'il fait au moins aussi bien que le champion sur la même
fenêtre de contrôle. Sinon le champion reste en place et un humain est prévenu.
"""
import argparse
import json
import subprocess
import sys

from prefect import flow, get_run_logger, task

from src.common import ROOT


def lancer(*args: str) -> str:
    r = subprocess.run([sys.executable, "-m", *args], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])
    return r.stdout


@task(retries=1, retry_delay_seconds=10)
def controler_derive(simuler: bool) -> dict:
    lancer("src.monitor", *(["--simuler-derive"] if simuler else []))
    return json.loads((ROOT / "monitoring" / "derniere_derive.json").read_text(encoding="utf-8"))


@task
def reentrainer() -> dict:
    lancer("src.train", "--fenetre-recente", "--familles", "hist_gb_pondere")
    return json.loads((ROOT / "reports" / "train_summary_reentrainement.json").read_text())


@task
def comparer_et_promouvoir() -> str:
    """Champion et challenger notés sur la même fenêtre (seconde moitié de la validation)."""
    import mlflow
    from sklearn.metrics import average_precision_score

    from src.common import input_cols, load_params
    from src.train import fenetre_recente
    p = load_params()
    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    _, ctrl = fenetre_recente()
    name = p["mlflow"]["model_name"]
    scores = {}
    for alias in ["champion", "challenger"]:
        m = mlflow.sklearn.load_model(f"models:/{name}@{alias}")
        scores[alias] = average_precision_score(ctrl["Class"], m.predict_proba(ctrl[input_cols(p)])[:, 1])
    if scores["challenger"] >= scores["champion"]:
        out = lancer("src.promote")
        return f"PROMU : challenger {scores['challenger']:.4f} >= champion {scores['champion']:.4f}\n{out}"
    return f"MAINTENU : challenger {scores['challenger']:.4f} < champion {scores['champion']:.4f}"


@flow(name="surveillance-fraude", log_prints=True)
def surveillance(simuler_derive: bool = False):
    log = get_run_logger()
    rapport = controler_derive(simuler_derive)
    log.info(f"Décision de surveillance : {rapport['decision']} ({rapport['motif']})")
    if rapport["decision"] != "REENTRAINER":
        return rapport["decision"]
    resume = reentrainer()
    log.info(f"Challenger v{resume['version_registre']} entraîné, PR-AUC fenêtre récente {resume['meilleur']['pr_auc']:.4f}")
    verdict = comparer_et_promouvoir()
    log.info(verdict)
    return verdict


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--simuler-derive", action="store_true")
    ap.add_argument("--planifier", action="store_true")
    a = ap.parse_args()
    if a.planifier:
        surveillance.serve(name="quotidien-6h", cron="0 6 * * *")
    else:
        surveillance(a.simuler_derive)
