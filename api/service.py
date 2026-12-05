"""SearchService: lớp duy nhất của tầng API gọi xuống tầng truy hồi (B). Route chỉ gọi lớp này.

Thêm vào Retriever của B:
    - khoá DB: Qdrant local chỉ cho 1 process mở và không dành cho truy cập đồng thời -> mọi lời gọi DB đi qua 1 khoá
      (Qdrant server thì không khoá)
    - TTL cho trạng thái cổng: Retriever nhớ ports() mãi; ở đây đọc lại sau settings.ports_ttl_s giây để cổng vừa index
      xong hiện lên mà không phải khởi động lại API
    - tự kiểm tra: mỗi cổng tìm được phải có số chiều collection = số chiều encoder ghi trong tên collection. Lệch thì cổng
      thành "misconfigured" (không tìm được, 409) thay vì mỗi request ném RuntimeError (500)
    - cổng ẩn (settings.hidden_models), model mặc định, tiến độ khi đang index, tra ảnh theo image_id
"""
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
    return port["collection"], port["text_encoder"], port["dim"]


class SearchService:
    def __init__(self, settings, retriever=None):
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
        self._checked = {}                       # (collection, encoder, dim) -> None nếu khớp, lý do nếu lệch
        self.ready = threading.Event()
        self._stop = threading.Event()

    # ---------- vòng đời ----------
    def warmup(self):
        """Đọc trạng thái cổng + tự kiểm tra (nạp encoder của mọi cổng tìm được, nạp reranker) -> request đầu không
        bị chậm. Reranker không nạp được thì tắt rerank (vẫn tìm vector bình thường) thay vì hỏng cả API."""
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
        """Warm-up chạy nền: server nhận request ngay, /api/ready báo khi xong. Qdrant server chưa lên thì thử lại."""
        def run():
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
        self._stop.set()
        with self._db_lock:
            self.retriever.close()

    @contextlib.contextmanager
    def _db(self):
        try:
            with self._db_lock:
                yield
        except ResponseHandlingException as e:
            raise unavailable(f"Không kết nối được vector DB: {e}") from e

    # ---------- trạng thái cổng ----------
    def _raw_ports(self, refresh=False):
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
        key = _check_key(p)
        if key in self._checked:
            return
        try:
            dim = get_text_encoder(p["text_encoder"]).dim
            reason = None if dim == p["dim"] else \
                f"{p['collection']} có {p['dim']} chiều nhưng encoder {p['text_encoder']} cho {dim} chiều"
        except Exception as e:                       # encoder không nạp được (sai tên, thiếu mạng...)
            reason = f"không nạp được encoder {p['text_encoder']}: {e!r}"
        if reason:
            log.error("cổng lỗi cấu hình: %s", reason)
        self._checked[key] = reason

    def _mark_bad(self, p, reason):
        with self._state_lock:
            self._checked[_check_key(p)] = reason
        log.error("cổng lỗi cấu hình: %s", reason)

    def ports(self, refresh=False):
        """code -> thông tin cổng theo thứ tự PORTS, đã bỏ cổng ẩn và áp trạng thái misconfigured."""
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
        want = self.settings.default_model
        if ports.get(want, {}).get("searchable"):
            return want
        ok = [c for c, p in ports.items() if p["searchable"]]
        return next((c for c in ok if c != HUMAN), ok[0] if ok else None)

    def models(self):
        """-> (danh sách thông tin cổng cho GET /api/models, model mặc định)."""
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
        return [c for c, p in self.ports().items() if p["searchable"]]

    # ---------- tìm kiếm ----------
    def search(self, query, model, k, split=None, rerank=None):
        """-> (kết quả Retriever.search, thông tin cổng). Lỗi -> ApiError đúng mã ở errors.py."""
        ports = self.ports()
        if model not in ports:
            raise unknown_model(model, list(ports))
        p = ports[model]
        searchable = [c for c, q in ports.items() if q["searchable"]]
        if not p["searchable"]:
            raise model_not_ready(model, p, searchable)
        try:
            with self._db():
                # server tắt rerank (VIC_RERANKER=none hoặc nạp lỗi) -> không bật được từ request
                res = self.retriever.search(query, model, k, split, rerank if self.retriever.reranker else False)
        except PortClosedError:                  # cổng vừa đóng / đổi sau lần đọc trạng thái
            p = self.ports(refresh=True)[model]
            raise model_not_ready(model, p, self.searchable())
        except RuntimeError as e:                # lệch số chiều phát sinh sau lần tự kiểm tra
            self._mark_bad(p, str(e))
            raise model_not_ready(model, {**p, "state": "misconfigured"}, self.searchable())
        except ValueError as e:                  # query / k sai: schema đã chặn, phòng khi gọi thẳng service
            raise ApiError(422, "VALIDATION_ERROR", str(e))
        return res, p

    def compare(self, query, models, k, split=None, rerank=None):
        """Cùng 1 câu trên nhiều model -> [(code, cổng, kết quả Retriever.search hoặc None, ApiError hoặc None)].

        Mã lạ -> 400 cho cả request. Model chưa sẵn sàng -> lỗi nằm trong cột đó, các cột khác vẫn có kết quả.
        models rỗng = mọi cổng tìm được trừ cổng tham chiếu."""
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
                if e.status != 409:              # DB mất kết nối, query sai...: hỏng cả request
                    raise
                out.append((code, self.ports().get(code, ports[code]), None, e))
        return out

    # ---------- ảnh ----------
    def image(self, image_id):
        im = self.images.get(image_id)
        if im is None:
            raise image_not_found(image_id)
        return im

    def image_path(self, image_id) -> Path:
        path = self.image_dir / self.image(image_id)["file_name"]
        if not path.is_file():
            log.warning("ảnh %s có trong dữ liệu nhưng thiếu file %s", image_id, path)
            raise image_not_found(image_id)
        return path

    def meta(self, image_id):
        im = self.image(image_id)
        return {"image_id": image_id, "split": im["split"], "source": im["source"],
                "references": self.refs.get(image_id, [])}


def get_service(request) -> SearchService:
    svc = getattr(request.app.state, "service", None)
    if svc is None:
        raise unavailable("Hệ thống chưa khởi động xong.")
    return svc
