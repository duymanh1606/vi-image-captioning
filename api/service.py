import contextlib
import logging
import threading
import time
from pathlib import Path

from qdrant_client.http.exceptions import ResponseHandlingException

from api.errors import ApiError, image_not_found, model_not_ready, unavailable, unknown_model
from retrieval.captions import HUMAN, SPLITS, load_images, load_refs
from retrieval.ports import get_reranker, get_text_encoder
from retrieval.registry import PortClosedError, read_status
from retrieval.search import Retriever

log = logging.getLogger("api")


def _check_key(port):
    # Tạo khoá định danh bộ ba (collection, text_encoder, dim) để cache kết quả kiểm tra
    return port["collection"], port["text_encoder"], port["dim"]


class SearchService:
    def __init__(self, settings, retriever=None):
        # Nạp metadata ảnh, caption tham chiếu và khởi tạo Retriever cùng khoá đồng bộ luồng
        self.settings = settings
        self.images = load_images(settings.data_dir)
        self.refs = {}
        for s in SPLITS:
            self.refs.update(load_refs(settings.data_dir, s))
        self.image_dir = Path(settings.data_dir) / "images"
        self.retriever = retriever or Retriever(settings.db, settings.qdrant_url, settings.text_encoder,
                                                settings.status_path, len(self.images),
                                                reranker=settings.reranker, rerank_top=settings.rerank_top)
        self._db_lock = contextlib.nullcontext() if settings.qdrant_url else threading.Lock()
        self._state_lock = threading.Lock()
        self._ports, self._ports_at = None, 0.0
        self._checked = {}
        self.ready = threading.Event()
        self._stop = threading.Event()

    def warmup(self):
        # Đọc trạng thái cổng, nạp sẵn encoder/reranker và bật cờ ready cho dịch vụ
        t = time.perf_counter()
        ports = self.ports(refresh=True)
        if self.retriever.reranker:
            try:
                get_reranker(self.retriever.reranker)
                log.info("reranker %s, top %d", self.retriever.reranker, self.retriever.rerank_top)
            except Exception:
                log.exception("không nạp được reranker %s -> tắt rerank", self.retriever.reranker)
                self.retriever.reranker = None
        for code, p in ports.items():
            log.info("cổng %-14s %-13s %5d/%-5d %s %s", code, p["state"], p["count"], p["total"],
                     p["text_encoder"] or "-", p["dim"] or "")
        log.info("sẵn sàng sau %.1fs | tìm được: %s", time.perf_counter() - t,
                 [c for c, p in ports.items() if p["searchable"]])
        self.ready.set()

    def start_warmup(self):
        # Khởi chạy quá trình warmup trên luồng nền để server lên nhanh và tự thử lại khi cần
        def run():
            # Thử lại warmup với exponential backoff cho tới khi thành công hoặc dừng server
            delay = 1.0
            while not self._stop.is_set():
                try:
                    self.warmup()
                    return
                except ApiError as e:
                    log.warning("warm-up chưa được (%s), thử lại sau %.0fs", e.message, delay)
                    self._stop.wait(delay)
                    delay = min(delay * 2, 30.0)
                except Exception:
                    log.exception("warm-up lỗi")
                    return
        threading.Thread(target=run, name="warmup", daemon=True).start()

    def close(self):
        # Dừng luồng warmup và đóng kết nối vector DB
        self._stop.set()
        with self._db_lock:
            self.retriever.close()

    @contextlib.contextmanager
    def _db(self):
        # Bảo vệ truy cập Qdrant local bằng lock và chuyển lỗi kết nối thành 503 SEARCH_UNAVAILABLE
        try:
            with self._db_lock:
                yield
        except ResponseHandlingException as e:
            raise unavailable(f"Không kết nối được vector DB: {e}") from e

    def _raw_ports(self, refresh=False):
        # Đọc và cache danh sách cổng từ Retriever theo chu kỳ ports_ttl_s rồi kiểm tra cấu hình
        with self._state_lock:
            now = time.monotonic()
            if refresh or self._ports is None or now - self._ports_at > self.settings.ports_ttl_s:
                with self._db():
                    self._ports = self.retriever.ports(refresh=True)
                self._ports_at = now
                for p in self._ports.values():
                    if p["searchable"]:
                        self._check(p)
            return self._ports

    def _check(self, p):
        # Kiểm tra encoder có nạp được và số chiều có khớp với collection Qdrant hay không
        key = _check_key(p)
        if key in self._checked:
            return
        try:
            dim = get_text_encoder(p["text_encoder"]).dim
            reason = None if dim == p["dim"] else \
                f"{p['collection']} có {p['dim']} chiều nhưng encoder {p['text_encoder']} cho {dim} chiều"
        except Exception as e:
            reason = f"không nạp được encoder {p['text_encoder']}: {e!r}"
        if reason:
            log.error("cổng lỗi cấu hình: %s", reason)
        self._checked[key] = reason

    def _mark_bad(self, p, reason):
        # Đánh dấu một cổng bị lỗi cấu hình để các request sau không tiếp tục gọi
        with self._state_lock:
            self._checked[_check_key(p)] = reason
        log.error("cổng lỗi cấu hình: %s", reason)

    def ports(self, refresh=False):
        # Lọc bỏ hidden_models và chuyển cổng bị lệch cấu hình sang trạng thái misconfigured
        raw = self._raw_ports(refresh)
        out = {}
        for code, p in raw.items():
            if code in self.settings.hidden_models:
                continue
            p = dict(p)
            if p["searchable"] and self._checked.get(_check_key(p)):
                p.update(state="misconfigured", searchable=False)
            out[code] = p
        return out

    def default_model(self, ports):
        # Chọn model mặc định từ settings hoặc fallback sang cổng tìm được đầu tiên (trừ human)
        want = self.settings.default_model
        if ports.get(want, {}).get("searchable"):
            return want
        ok = [c for c, p in ports.items() if p["searchable"]]
        return next((c for c in ok if c != HUMAN), ok[0] if ok else None)

    def models(self):
        # Trả danh sách ModelInfo (kèm độ phủ và tiến độ indexing) cùng mã default_model
        ports = self.ports()
        out = []
        for code, p in ports.items():
            progress = None
            if p["state"] == "indexing" and p["collection"]:
                st = read_status(self.settings.status_path, p["collection"]) or {}
                progress = {"done": st.get("done", 0), "total": st.get("total", 0), "eta_s": st.get("eta_s")}
            out.append({"code": code, "label": p["label"], "state": p["state"], "searchable": p["searchable"],
                        "count": p["count"], "total": p["total"],
                        "coverage": round(p["count"] / p["total"], 4) if p["total"] else 0.0,
                        "text_encoder": p["text_encoder"], "dim": p["dim"], "reference": code == HUMAN,
                        "progress": progress})
        return out, self.default_model(ports)

    def searchable(self):
        # Trả danh sách mã các model hiện đang tìm kiếm được
        return [c for c, p in self.ports().items() if p["searchable"]]

    def search(self, query, model, k, split=None, rerank=None):
        # Thực hiện tìm kiếm trên một model, chuẩn hoá các lỗi nghiệp vụ về ApiError tương ứng
        ports = self.ports()
        if model not in ports:
            raise unknown_model(model, list(ports))
        p = ports[model]
        searchable = [c for c, q in ports.items() if q["searchable"]]
        if not p["searchable"]:
            raise model_not_ready(model, p, searchable)
        try:
            with self._db():
                res = self.retriever.search(query, model, k, split, rerank if self.retriever.reranker else False)
        except PortClosedError:
            p = self.ports(refresh=True)[model]
            raise model_not_ready(model, p, self.searchable())
        except RuntimeError as e:
            self._mark_bad(p, str(e))
            raise model_not_ready(model, {**p, "state": "misconfigured"}, self.searchable())
        except ValueError as e:
            raise ApiError(422, "VALIDATION_ERROR", str(e))
        return res, p

    def compare(self, query, models, k, split=None, rerank=None):
        # Tìm kiếm cùng truy vấn trên nhiều model và cô lập lỗi 409 vào từng cột riêng lẻ
        ports = self.ports()
        unknown = [m for m in models if m not in ports]
        if unknown:
            raise unknown_model(unknown[0], list(ports))
        if not models:
            models = [c for c, p in ports.items() if p["searchable"] and c != HUMAN]
        out = []
        for code in models:
            try:
                res, p = self.search(query, code, k, split, rerank)
                out.append((code, p, res, None))
            except ApiError as e:
                if e.status != 409:
                    raise
                out.append((code, self.ports().get(code, ports[code]), None, e))
        return out

    def image(self, image_id):
        # Tra cứu thông tin metadata của ảnh theo image_id hoặc báo 404 IMAGE_NOT_FOUND
        im = self.images.get(image_id)
        if im is None:
            raise image_not_found(image_id)
        return im

    def image_path(self, image_id) -> Path:
        # Trả về đường dẫn file ảnh thật trên đĩa và kiểm tra sự tồn tại của file
        path = self.image_dir / self.image(image_id)["file_name"]
        if not path.is_file():
            log.warning("ảnh %s có trong dữ liệu nhưng thiếu file %s", image_id, path)
            raise image_not_found(image_id)
        return path

    def meta(self, image_id):
        # Trả split, nguồn dữ liệu và danh sách caption người viết của một ảnh
        im = self.image(image_id)
        return {"image_id": image_id, "split": im["split"], "source": im["source"],
                "references": self.refs.get(image_id, [])}


def get_service(request) -> SearchService:
    # Lấy SearchService từ app.state hoặc báo 503 nếu server chưa khởi động xong
    svc = getattr(request.app.state, "service", None)
    if svc is None:
        raise unavailable("Hệ thống chưa khởi động xong.")
    return svc
