"""Étape DVC 1 : contrôle des données, puis découpage temporel train / val / test."""
import json

import pandas as pd

from src.common import ROOT, input_cols, jours, load_params


def valider(df: pd.DataFrame, p: dict) -> None:
    """On s'arrête net plutôt que d'entraîner sur des données corrompues."""
    attendues = input_cols(p) + [p["features"]["target"]]
    manquantes = set(attendues) - set(df.columns)
    assert not manquantes, f"colonnes manquantes : {manquantes}"
    assert df[attendues].notna().all().all(), "valeurs manquantes"
    assert (df["Amount"] >= 0).all(), "montant négatif"
    assert df["Class"].isin([0, 1]).all(), "étiquette inconnue"
    assert df["Time"].is_monotonic_increasing, "transactions non triées dans le temps"


def main():
    p = load_params()
    df = pd.read_csv(ROOT / p["data"]["raw"])
    valider(df, p)
    avant = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    n = len(df)
    a = int(n * p["data"]["part_train"])
    b = int(n * (p["data"]["part_train"] + p["data"]["part_val"]))
    parts = {"train": df.iloc[:a], "val": df.iloc[a:b], "test": df.iloc[b:]}
    out = ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    stats = {"doublons_retires": avant - n}
    for name, part in parts.items():
        part.to_parquet(out / f"{name}.parquet", index=False)
        stats[name] = {"lignes": len(part), "fraudes": int(part["Class"].sum()),
                       "taux_fraude_pct": round(100 * part["Class"].mean(), 4),
                       "jours": round(jours(part), 3),
                       "debut_h": round(part["Time"].min() / 3600, 2), "fin_h": round(part["Time"].max() / 3600, 2)}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "data_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
