"""Mesure de latence sous charge : N requêtes, C clients simultanés, transactions réelles du test.

Usage : python scripts/charge.py --url http://localhost:8000 --n 2000 --c 20
Écrit reports/charge.json (p50, p95, p99, débit) et compare au budget de 100 ms.
"""
import argparse
import asyncio
import json
import os
import statistics
import time
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COLS = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--c", type=int, default=20, help="clients simultanés (mode saturation)")
    ap.add_argument("--debit", type=float, default=0, help="requêtes/s imposées (mode trafic réaliste)")
    ap.add_argument("--cle", default=os.environ.get("API_KEY", "cle-de-demo-a-changer-0123456789"))
    ap.add_argument("--sortie", default=str(ROOT / "reports" / "charge.json"))
    a = ap.parse_args()
    test = pd.read_parquet(ROOT / "data" / "processed" / "test.parquet")
    # 5 % de fraudes dans le flux de test pour exercer aussi le chemin « alerte + motifs »
    ech = pd.concat([test[test.Class == 1].sample(int(a.n * .05), replace=True, random_state=1),
                     test[test.Class == 0].sample(a.n - int(a.n * .05), random_state=1)]).sample(frac=1, random_state=2)
    corps = [{**{c: float(r[c]) for c in COLS}, "id_transaction": f"CH-{i}"} for i, r in enumerate(ech.to_dict("records"))]
    lat, serveur, codes = [], [], {}
    sem = asyncio.Semaphore(a.c)
    async with httpx.AsyncClient(base_url=a.url, headers={"X-API-Key": a.cle}, timeout=10, trust_env=False,
                                 limits=httpx.Limits(max_connections=200)) as cl:
        await cl.post("/v1/predire", json=corps[0])
        async def un(b):
            async with sem:
                t0 = time.perf_counter()
                r = await cl.post("/v1/predire", json=b)
                lat.append((time.perf_counter() - t0) * 1000)
                serveur.append(float(r.headers.get("X-Temps-Traitement-ms", "nan")))
                codes[r.status_code] = codes.get(r.status_code, 0) + 1
        t0 = time.perf_counter()
        if a.debit:
            sem = asyncio.Semaphore(10_000)
            taches = []
            for i, b in enumerate(corps):
                attente = t0 + i / a.debit - time.perf_counter()
                if attente > 0:
                    await asyncio.sleep(attente)
                taches.append(asyncio.create_task(un(b)))
            await asyncio.gather(*taches)
        else:
            await asyncio.gather(*(un(b) for b in corps))
        duree = time.perf_counter() - t0
    q = statistics.quantiles(lat, n=100)
    qs = statistics.quantiles(serveur, n=100)
    res = {"requetes": a.n, "mode": f"debit impose {a.debit} req/s" if a.debit else f"saturation {a.c} clients",
           "clients_simultanes": a.c, "codes": codes, "debit_req_s": round(a.n / duree, 1),
           "client_p50_ms": round(q[49], 1), "client_p95_ms": round(q[94], 1), "client_p99_ms": round(q[98], 1),
           "serveur_p50_ms": round(qs[49], 2), "serveur_p95_ms": round(qs[94], 2), "serveur_p99_ms": round(qs[98], 2),
           "budget_ms": 100, "p95_sous_budget": q[94] < 100}
    Path(a.sortie).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
