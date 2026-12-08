import time

from fastapi import APIRouter, Request

from api.errors import request_id
from api.routes import errors
from api.schemas import CompareRequest, CompareResponse, SearchRequest, SearchResponse
from api.service import get_service

router = APIRouter(prefix="/api", tags=["tìm kiếm"])


def image_urls(image_id):
    # Sinh URL ảnh gốc và ảnh thu nhỏ tương ứng với image_id
    return {"image_url": f"/api/images/{image_id}", "thumb_url": f"/api/images/{image_id}/thumb"}


def coverage(port):
    # Tính tỷ lệ số ảnh đã index trên tổng số ảnh của kho dữ liệu
    return round(port["count"] / port["total"], 4) if port["total"] else 0.0


def to_results(res):
    # Chuyển kết quả trả về từ Retriever sang danh sách SearchResult chuẩn cho API
    return [{"rank": r["rank"], "image_id": r["image_id"], "score": r["score"], "dense_score": r["dense_score"],
             "rerank_score": r["rerank_score"], "caption": r["caption"], "matched_caption": r["matched_caption"],
             "split": r["split"], "source": r["source"], **image_urls(r["image_id"])} for r in res["results"]]


def latency(res):
    # Trích các thành phần độ trễ encode, search và rerank từ kết quả tìm kiếm
    return {p: res["latency_ms"][p] for p in ("encode", "search", "rerank")}


@router.post("/search", response_model=SearchResponse, responses=errors(400, 409, 422, 503),
             summary="Tìm ảnh bằng câu tiếng Việt trên 1 model",
             description="Câu truy vấn được nhúng bằng đúng text encoder của model đã chọn, rồi tìm láng giềng gần "
                         "nhất trong không gian riêng của model đó. score chỉ so được trong cùng 1 model.")
def search(req: SearchRequest, request: Request):
    # Xử lý POST /api/search tìm kiếm ảnh theo câu tiếng Việt trên một model
    t0 = time.perf_counter()
    res, port = get_service(request).search(req.query, req.model, req.k, req.split, req.rerank)
    results = to_results(res)
    return {
        "request_id": request_id(request),
        "query": res["query"],
        "model": req.model,
        "model_label": port["label"],
        "text_encoder": res["text_encoder"],
        "reranker": res["reranker"],
        "k": req.k,
        "coverage": coverage(port),
        "results": results,
        "latency_ms": {**latency(res), "total": round((time.perf_counter() - t0) * 1000, 1)},
    }


@router.post("/search/compare", response_model=CompareResponse, responses=errors(400, 422, 503),
             summary="Cùng một câu trên nhiều model, mỗi model 1 cột",
             description="columns giữ đúng thứ tự models trong request. Model chưa sẵn sàng không làm hỏng cả "
                         "request: lỗi nằm trong error của cột đó. Mã model lạ thì 400 cho cả request. "
                         "Không so score giữa các cột.")
def compare(req: CompareRequest, request: Request):
    # Xử lý POST /api/search/compare tìm cùng một câu trên nhiều model và trả kết quả từng cột
    t0 = time.perf_counter()
    columns = []
    for code, port, res, err in get_service(request).compare(req.query, req.models, req.k, req.split, req.rerank):
        columns.append({
            "model": code,
            "model_label": port["label"],
            "coverage": coverage(port),
            "results": to_results(res) if res else [],
            "latency_ms": latency(res) if res else None,
            "error": {"code": err.code, "message": err.message, "details": err.details} if err else None,
        })
    return {"request_id": request_id(request), "query": req.query, "k": req.k, "columns": columns,
            "latency_ms": {"total": round((time.perf_counter() - t0) * 1000, 1)}}
