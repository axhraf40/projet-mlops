"""Configuration lue dans l'environnement (fichier .env en local, Secret Kubernetes en cluster)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


class Settings:
    def __init__(self):
        self.api_key = os.environ.get("API_KEY", "")
        self.model_path = Path(os.environ.get("MODEL_PATH", ROOT / "models" / "model.joblib"))
        self.meta_path = Path(os.environ.get("META_PATH", ROOT / "models" / "model_meta.json"))
        self.log_dir = Path(os.environ.get("LOG_DIR", ROOT / "monitoring" / "logs"))
        self.cors = [o.strip() for o in os.environ.get("CORS_ORIGINS", "http://localhost:5000").split(",") if o.strip()]
        self.salt = os.environ.get("PSEUDO_SALT", "sel-de-demo")
        self.max_lot = int(os.environ.get("MAX_LOT", "1000"))
        if len(self.api_key) < 16:
            raise RuntimeError("API_KEY absente ou trop courte (16 caractères minimum).")
