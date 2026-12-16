from api.schemas import ErrorBody


def errors(*codes):
    return {c: {"model": ErrorBody} for c in codes}
