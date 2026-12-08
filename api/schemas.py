"""Contrat d'entrée et de sortie. Une entrée invalide est refusée avec un 422 détaillé."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

_v = {f"V{i}": (float, Field(..., ge=-100, le=100, description=f"Composante ACP V{i}")) for i in range(1, 29)}

TransactionBase = create_model(
    "TransactionBase",
    __config__=ConfigDict(extra="forbid"),
    Time=(float, Field(..., ge=0, le=10_000_000, description="Secondes depuis le début de la période")),
    Amount=(float, Field(..., ge=0, le=100_000, description="Montant en euros")),
    **_v,
)


class Transaction(TransactionBase):
    id_transaction: str | None = Field(None, max_length=64, description="Identifiant côté banque, haché avant journalisation")


class Motif(BaseModel):
    variable: str
    libelle: str
    contribution: float
    valeur: float | None


class Modele(BaseModel):
    nom: str
    version: int
    famille: str
    seuil_alerte: float


class Prediction(BaseModel):
    id_transaction: str | None
    score: float
    decision: Literal["ALERTE_REVUE_HUMAINE", "ACCEPTEE"]
    motifs: list[Motif]
    modele: Modele
    latence_ms: float


class Lot(BaseModel):
    transactions: list[Transaction] = Field(..., min_length=1)


class Avis(BaseModel):
    verdict: Literal["fraude_confirmee", "legitime"]
    analyste: str = Field(..., min_length=2, max_length=40)
