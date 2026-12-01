import time

from fastapi import APIRouter, Request

from api.errors import request_id
from api.routes import errors
from api.schemas import SearchRequest, SearchResponse
from api.service import get_service

router = APIRouter(prefix="/api", tags=["tìm kiếm"])


def image_urls(image_id):
    return {"image_url": f"/api/images/{image_id}", "thumb_url": f"/api/images/{image_id}/thumb"}


@router.post("/search", response_model=SearchResponse, responses=errors(400, 409, 422, 503),
             summary="Tìm ảnh bằng câu tiếng Việt trên 1 model",
             description="Câu truy vấn được nhúng bằng đúng text encoder của model đã chọn, rồi tìm láng giềng gần "
                         "nhất trong không gian riêng của model đó. score chỉ so được trong cùng 1 model.")
def search(req: SearchRequest, request: Request):
    t0 = time.perf_counter()
    res, port = get_service(request).search(req.query, req.model, req.k, req.split)
    results = [{"rank": r["rank"], "image_id": r["image_id"], "score": r["score"], "caption": r["caption"],
                "split": r["split"], "source": r["source"], **image_urls(r["image_id"])} for r in res["results"]]
    return {
        "request_id": request_id(request),
        "query": res["query"],
        "model": req.model,
        "model_label": port["label"],
        "text_encoder": res["text_encoder"],
        "k": req.k,
        "coverage": round(port["count"] / port["total"], 4) if port["total"] else 0.0,
        "results": results,
        "latency_ms": {"encode": res["latency_ms"]["encode"], "search": res["latency_ms"]["search"],
                       "total": round((time.perf_counter() - t0) * 1000, 1)},
    }
