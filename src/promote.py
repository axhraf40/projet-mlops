"""Promotion et retour arrière dans le registre MLflow, puis export du champion pour l'API.

  python -m src.promote               # challenger -> champion s'il fait au moins aussi bien
  python -m src.promote --rollback    # champion -> version précédente
  python -m src.promote --version 3   # choix humain explicite, tracé dans le registre
"""
import argparse
import json
import os

os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")

import joblib
import mlflow
from mlflow.exceptions import MlflowException

from src.common import ROOT, load_params


def by_alias(client, name, alias):
    try:
        return client.get_model_version_by_alias(name, alias)
    except MlflowException:
        return None


def export_champion(client, name):
    mv = client.get_model_version_by_alias(name, "champion")
    model = mlflow.sklearn.load_model(f"models:/{name}@champion")
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "models" / "model.joblib")
    meta = {"nom": name, "version": int(mv.version), "alias": "champion", "run_id": mv.run_id,
            "famille": mv.tags.get("famille", "?"), "pr_auc_val": float(mv.tags.get("pr_auc_val", "nan")),
            "seuil_alerte": float(mv.tags["seuil_budget"])}
    (ROOT / "models" / "model_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Exporté : {name} v{mv.version} ({meta['famille']}), seuil {meta['seuil_alerte']:.4f} -> models/")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollback", action="store_true")
    ap.add_argument("--version", type=int)
    args = ap.parse_args()
    p = load_params()
    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    client, name = mlflow.MlflowClient(), p["mlflow"]["model_name"]
    champ = by_alias(client, name, "champion")

    if args.rollback:
        if champ is None:
            raise SystemExit("Aucun champion : rien à annuler.")
        older = sorted((int(v.version) for v in client.search_model_versions(f"name='{name}'")
                        if int(v.version) < int(champ.version)), reverse=True)
        if not older:
            raise SystemExit("Pas de version antérieure au champion actuel.")
        client.set_registered_model_alias(name, "champion", older[0])
        client.set_registered_model_alias(name, "retire", champ.version)
        print(f"Retour arrière : champion v{champ.version} -> v{older[0]}")
    elif args.version:
        client.set_registered_model_alias(name, "champion", args.version)
        print(f"Champion fixé à la main sur la version {args.version}")
    else:
        chall = by_alias(client, name, "challenger")
        if chall is None:
            raise SystemExit("Aucun challenger.")
        new = float(chall.tags.get("pr_auc_val", 0))
        old = float(champ.tags.get("pr_auc_val", 0)) if champ else -1.0
        if champ is None or new >= old:
            client.set_registered_model_alias(name, "champion", chall.version)
            print(f"Promotion : v{chall.version} (PR-AUC val {new:.4f}) devient champion"
                  + (f" ; l'ancien v{champ.version} avait {old:.4f}" if champ else ""))
        else:
            print(f"Pas de promotion : challenger v{chall.version} {new:.4f} < champion v{champ.version} {old:.4f}")
    export_champion(client, name)


if __name__ == "__main__":
    main()
