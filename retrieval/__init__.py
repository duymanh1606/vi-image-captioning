def utf8_stdio():
    # Cấu hình lại stdout và stderr sang mã hoá UTF-8 để tránh lỗi hiển thị tiếng Việt
    import sys
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
