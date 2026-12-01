"""Tầng API & điều phối (thành viên C): REST API cho ứng dụng tìm ảnh bằng câu tiếng Việt.

Chỉ gọi xuống tầng truy hồi của B (retrieval.search.Retriever, retrieval.registry, retrieval.captions); không import code
mô hình. Kế hoạch và hợp đồng JSON: docs/PLAN_C_api.md.

    config.py       Settings đọc biến môi trường VIC_*
    errors.py       mã lỗi thống nhất {"error": {"code", "message", "details"}, "request_id"}
    middleware.py   request_id cho mọi request, lỗi không lường trước -> 500 kèm request_id
    schemas.py      Pydantic: request / response của mọi endpoint (nguồn của docs/openapi.json)
    service.py      SearchService bọc Retriever: khoá DB, TTL trạng thái cổng, tự kiểm tra encoder, tra ảnh
    routes/         health, models, search, images
    thumbnails.py   python -m api.thumbnails: tạo trước ảnh thu nhỏ
    main.py         create_app(); chạy: uvicorn api.main:app --port 8000

Chạy mọi lệnh từ thư mục gốc repo.
"""
