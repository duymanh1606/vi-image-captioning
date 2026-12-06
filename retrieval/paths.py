"""Đường dẫn mặc định tới dữ liệu, checkpoint, vector DB. Mọi thứ không nằm trong git gom về MỘT thư mục: storage/.
Sang máy khác chỉ cần chép storage/ (hoặc `python -m pipeline pack`). Vị trí: `storage` trong config/app.yaml,
hoặc biến môi trường VIC_STORAGE (ưu tiên hơn).

    storage/                              mặc định ./storage (tính từ thư mục đang chạy = gốc repo)
    ├── datasets/
    │   ├── ktvic/, uitviic/              bộ gốc: raw/ (annotation, zip tải về) + images/  (notebooks/02_prepare_data)
    │   └── merged_clean/                 [chạy app] images/ + captions_{train,val,test}.json
    ├── models/
    │   ├── checkpoints/<run>/            best.pt, log, grid giải mã, test/ (+ best_decode_*, compare_*.md, vocab.json)
    │   ├── exports/qwen35_2b_lora/       adapter LoRA Qwen
    │   └── sources/                      checkpoint gốc nhận từ người khác (best_model_cnn_lstm.zip)
    ├── vector_db/
    │   ├── vector_db.zip                 [chạy app] vector dựng sẵn trên Kaggle / Colab (retrieval.restore)
    │   ├── qdrant/                       Qdrant local, giải nén từ zip (sinh lại được)
    │   └── backups/
    └── cache/thumbs/                     ảnh thu nhỏ (sinh lại được)

captions/ và results/ vẫn ở gốc repo vì nằm trong git.
"""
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
