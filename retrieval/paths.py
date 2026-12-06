import os
from pathlib import Path

from retrieval import settings

STORAGE = Path(os.environ.get("VIC_STORAGE") or settings.app().get("storage") or "storage")

DATASETS = STORAGE / "datasets"
DATA_DIR = str(DATASETS / "merged_clean")

MODELS = STORAGE / "models"
CHECKPOINTS = str(MODELS / "checkpoints")
EXPORTS = str(MODELS / "exports")
SOURCES = str(MODELS / "sources")

VECTOR = STORAGE / "vector_db"
DB = str(VECTOR / "qdrant")
ZIP = str(VECTOR / "vector_db.zip")

THUMB_DIR = str(STORAGE / "cache" / "thumbs")
