from api.schemas import ErrorBody


def errors(*codes):
    # Tạo dict khai báo các mã lỗi HTTP dùng chung schema ErrorBody cho OpenAPI
    return {c: {"model": ErrorBody} for c in codes}
