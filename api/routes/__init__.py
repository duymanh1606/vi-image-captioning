from api.schemas import ErrorBody


def errors(*codes):
    """responses={...} cho OpenAPI: các mã lỗi endpoint có thể trả, đều dùng ErrorBody."""
    return {c: {"model": ErrorBody} for c in codes}
