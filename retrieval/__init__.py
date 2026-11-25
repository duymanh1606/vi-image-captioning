"""Tầng chỉ mục & truy hồi (thành viên B) cho ứng dụng tìm ảnh bằng câu tiếng Việt.

Cách làm ("caption rồi so chữ"): mỗi mô hình captioning M sinh 1 caption cho mỗi ảnh; caption được nhúng bằng MỘT
text encoder tiếng Việt và lưu vào collection riêng của M. Câu truy vấn đi qua ĐÚNG text encoder đó rồi tìm láng giềng
gần nhất -> ảnh + điểm cosine. Vì vậy vector ảnh và vector câu truy vấn luôn cùng model, cùng số chiều.

    ports.py           2 cổng mô hình (get_captioner, get_text_encoder): hợp đồng với tầng model của A
    captions.py        định dạng corpus caption (jsonl), nhập file dự đoán có sẵn, baseline caption người viết
    caption_corpus.py  [GPU / Kaggle] sinh caption cho toàn bộ ảnh bằng 1 mô hình -> captions/<model>.jsonl
    text_encoder.py    chuẩn hoá câu + text encoder tạm (sentence-transformers / hash)
    store.py           vector DB (Qdrant): schema mỗi model một collection, upsert, search
    index.py           pipeline embed theo lô: tiến độ, chạy tiếp khi bị ngắt, file trạng thái cho API
    search.py          Retriever.search(query, model, k) -> JSON cho tầng API (C)
    evaluate.py        Recall@K, MRR, độ trễ trên tập test

Chạy mọi lệnh từ thư mục gốc repo: python -m retrieval.<module> --help
"""


def utf8_stdio():
    """Windows: khi chạy qua pipe (terminal VS Code, Claude Code) stdout mặc định là cp1252 -> in tiếng Việt bị lỗi."""
    import sys
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
