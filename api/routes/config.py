from fastapi import APIRouter

from api.schemas import (COMPARE_K, COMPARE_MAX_K, COMPARE_MAX_MODELS, EXAMPLES, MAX_K, MODELS_POLL_MS, QUERY_MAX_LEN,
                         SEARCH_K, UiConfig)

router = APIRouter(prefix="/api", tags=["hệ thống"])


@router.get("/config", response_model=UiConfig, summary="Thông số cho giao diện",
            description="Đọc từ config/app.yaml (mục ui, limits). Không cần chờ warm-up.")
def ui_config():
    # Trả về các tham số giới hạn và câu gợi ý UI đọc từ config/app.yaml
    return {"search_k": SEARCH_K, "compare_k": COMPARE_K, "max_k": MAX_K, "compare_max_k": COMPARE_MAX_K,
            "compare_max_models": COMPARE_MAX_MODELS, "query_max_len": QUERY_MAX_LEN,
            "models_poll_ms": MODELS_POLL_MS, "examples": EXAMPLES}
