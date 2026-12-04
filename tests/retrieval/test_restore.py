"""retrieval.restore: nạp vector_db.zip vào DB local (không nhúng lại), từ chối nguồn lệch caption hoặc DB đang mở."""
import shutil
import sys
import zipfile
from pathlib import Path

import pytest

from retrieval import restore
from retrieval.store import VectorStore
from tests.api.fixture_data import build


@pytest.fixture(scope="module")
def src(tmp_path_factory):
    """data/ + captions/ + vector_db.zip dựng từ bộ dữ liệu giả 12 ảnh."""
    root = build(tmp_path_factory.mktemp("restore"))
    s = VectorStore(root / "vector_db")
    s.client.delete_collection("cnn_trf__hash")                    # collection lỗi có chủ đích của fixture API
    s.close()
    z = root / "vector_db.zip"
    with zipfile.ZipFile(z, "w") as f:
        for p in (root / "vector_db").rglob("*"):
            f.write(p, p.relative_to(root / "vector_db"))
    return root


def counts(db):
    s = VectorStore(db)
    try:
        return {c["collection"]: c["count"] for c in s.collections()}
    finally:
        s.close()


def run(monkeypatch, root, *args):
    monkeypatch.setattr(sys, "argv", ["restore", str(root / "vector_db.zip"), "--data_dir", str(root / "data"),
                                      "--captions_dir", str(root / "captions"), *map(str, args)])
    restore.main()


def test_restore_local_then_skip(monkeypatch, src, tmp_path):
    db = tmp_path / "vector_db"
    run(monkeypatch, src, "--db", db)
    assert counts(db) == counts(src / "vector_db")
    assert (db / restore.MARKER).exists() and (db / "status" / "human__hash.json").exists()

    mtime = (db / restore.MARKER).stat().st_mtime
    run(monkeypatch, src, "--db", db)                              # cùng zip -> bỏ qua, không tạo bản sao lưu
    assert (db / restore.MARKER).stat().st_mtime == mtime
    assert not list(tmp_path.glob("vector_db.bak-*"))

    run(monkeypatch, src, "--db", db, "--force")                   # nạp lại -> bản cũ đổi tên .bak-<giờ>
    assert len(list(tmp_path.glob("vector_db.bak-*"))) == 1
    assert counts(db) == counts(src / "vector_db")


def test_reject_caption_mismatch(monkeypatch, src, tmp_path):
    caps = tmp_path / "captions"
    shutil.copytree(src / "captions", caps)
    p = caps / "human.jsonl"
    p.write_text(p.read_text(encoding="utf-8").replace("Một con chó", "Một con mèo", 1), encoding="utf-8")
    db = tmp_path / "vector_db"
    with pytest.raises(SystemExit) as e:
        run(monkeypatch, src, "--db", db, "--captions_dir", caps)
    assert e.value.code == 1
    assert not db.exists()                                         # lỗi -> không ghi gì


def test_check_only_writes_nothing(monkeypatch, src, tmp_path):
    db = tmp_path / "vector_db"
    run(monkeypatch, src, "--db", db, "--check")
    assert not db.exists()
    assert not list(tmp_path.glob(".restore-*"))                   # thư mục tạm đã dọn


def test_refuse_when_db_open(monkeypatch, src, tmp_path):
    db = tmp_path / "vector_db"
    run(monkeypatch, src, "--db", db)
    holder = VectorStore(db)                                       # vd API đang chạy
    try:
        with pytest.raises(SystemExit, match="process khác"):
            run(monkeypatch, src, "--db", db, "--force")
    finally:
        holder.close()
    assert not list(tmp_path.glob("vector_db.bak-*"))
    assert counts(db) == counts(src / "vector_db")


def test_zip_with_wrapper_dir_and_unsafe_paths(tmp_path, src):
    z = tmp_path / "wrapped.zip"
    with zipfile.ZipFile(z, "w") as f:
        for p in (src / "vector_db").rglob("*"):
            f.write(p, Path("vector_db") / p.relative_to(src / "vector_db"))
    root = restore.extract(z, tmp_path / "out")
    assert (root / "meta.json").exists() and root.name == "vector_db"

    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as f:
        f.writestr("../evil.txt", "x")
    with pytest.raises(SystemExit, match="không an toàn"):
        restore.extract(bad, tmp_path / "bad")
