"""Tests du service : contrat, sécurité, décision, motifs, journal, latence."""
import time

from tests.conftest import HEADERS


def test_health_sans_cle(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["modele_charge"] is True


def test_cle_absente_refusee(client, tx):
    assert client.post("/v1/predire", json=tx).status_code == 401


def test_mauvaise_cle_refusee(client, tx):
    assert client.post("/v1/predire", json=tx, headers={"X-API-Key": "x" * 30}).status_code == 401


def test_montant_negatif_422(client, tx):
    tx["Amount"] = -1
    r = client.post("/v1/predire", json=tx, headers=HEADERS)
    assert r.status_code == 422 and r.json()["detail"][0]["loc"][-1] == "Amount"


def test_champ_manquant_422(client, tx):
    del tx["V7"]
    assert client.post("/v1/predire", json=tx, headers=HEADERS).status_code == 422


def test_champ_inconnu_422(client, tx):
    tx["numero_carte"] = "4970..."
    assert client.post("/v1/predire", json=tx, headers=HEADERS).status_code == 422


def test_texte_au_lieu_de_nombre_422(client, tx):
    tx["V3"] = "abc"
    assert client.post("/v1/predire", json=tx, headers=HEADERS).status_code == 422


def test_reponse_porte_version_et_score(client, tx):
    r = client.post("/v1/predire", json=tx, headers=HEADERS)
    b = r.json()
    assert r.status_code == 200
    assert 0 <= b["score"] <= 1 and b["decision"] in {"ACCEPTEE", "ALERTE_REVUE_HUMAINE"}
    assert b["modele"]["nom"] == "fraude-carte" and "version" in b["modele"]
    assert "X-Temps-Traitement-ms" in r.headers


def test_fraude_part_en_revue_avec_trois_motifs(client, tx_fraude):
    b = client.post("/v1/predire", json=tx_fraude, headers=HEADERS).json()
    assert b["decision"] == "ALERTE_REVUE_HUMAINE"
    assert len(b["motifs"]) == 3 and b["motifs"][0]["contribution"] > 0


def test_lot_et_limite(client, tx):
    r = client.post("/v1/predire/lot", json={"transactions": [tx] * 5}, headers=HEADERS)
    assert r.status_code == 200 and len(r.json()) == 5
    r = client.post("/v1/predire/lot", json={"transactions": [tx] * 1001}, headers=HEADERS)
    assert r.status_code == 413


def test_file_alertes_et_avis(client, tx_fraude):
    client.post("/v1/predire", json=tx_fraude, headers=HEADERS)
    file = client.get("/v1/alertes", headers=HEADERS).json()["alertes"]
    assert file, "l'alerte doit apparaître dans la file de revue"
    id_ = file[0]["id"]
    assert id_ != "T-F", "l'identifiant doit être haché"
    r = client.post(f"/v1/alertes/{id_}/avis", json={"verdict": "fraude_confirmee", "analyste": "AB"}, headers=HEADERS)
    assert r.status_code == 200
    ids = [a["id"] for a in client.get("/v1/alertes", headers=HEADERS).json()["alertes"]]
    assert id_ not in ids


def test_latence_unitaire_sous_100_ms(client, tx, tx_fraude):
    for corps in (tx, tx_fraude):
        client.post("/v1/predire", json=corps, headers=HEADERS)
        t0 = time.perf_counter()
        for _ in range(20):
            client.post("/v1/predire", json=corps, headers=HEADERS)
        assert (time.perf_counter() - t0) / 20 * 1000 < 100
