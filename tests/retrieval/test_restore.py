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
    # Dựng DB giả hợp lệ (bỏ collection lệch chiều) rồi nén thành vector_db.zip để test restore
    root = build(tmp_path_factory.mktemp("restore"))
    s = VectorStore(root / "vector_db")
    s.client.delete_collection("cnn_trf__hash")
    s.close()
    z = root / "vector_db.zip"
    with zipfile.ZipFile(z, "w") as f:
        for p in (root / "vector_db").rglob("*"):
            f.write(p, p.relative_to(root / "vector_db"))
    return root


def counts(db):
    # Đếm số điểm của từng collection trong DB local để đối chiếu sau restore
    s = VectorStore(db)
    try:
        return {c["collection"]: c["count"] for c in s.collections()}
    finally:
        s.close()


def run(monkeypatch, root, *args):
    # Gọi restore.main() với tham số dòng lệnh giả lập qua monkeypatch sys.argv
    monkeypatch.setattr(sys, "argv", ["restore", str(root / "vector_db.zip"), "--data_dir", str(root / "data"),
                                      "--captions_dir", str(root / "captions"), *map(str, args)])
    restore.main()


def test_restore_local_then_skip(monkeypatch, src, tmp_path):
    # Kiểm tra nạp mới từ zip, bỏ qua lần chạy trùng sha256 và tạo backup khi dùng --force
    db = tmp_path / "vector_db"
    run(monkeypatch, src, "--db", db)
    assert counts(db) == counts(src / "vector_db")
    assert (db / restore.MARKER).exists() and (db / "status" / "human__hash.json").exists()

    mtime = (db / restore.MARKER).stat().st_mtime
    run(monkeypatch, src, "--db", db)
    assert (db / restore.MARKER).stat().st_mtime == mtime
    assert not list(tmp_path.glob("vector_db.bak-*"))

    run(monkeypatch, src, "--db", db, "--force")
    assert len(list(tmp_path.glob("vector_db.bak-*"))) == 1
    assert counts(db) == counts(src / "vector_db")


def test_reject_caption_mismatch(monkeypatch, src, tmp_path):
    # Kiểm tra từ chối nạp DB và không ghi dữ liệu nếu caption trong zip lệch với captions/*.jsonl
    caps = tmp_path / "captions"
    shutil.copytree(src / "captions", caps)
    p = caps / "human.jsonl"
    p.write_text(p.read_text(encoding="utf-8").replace("Một con chó", "Một con mèo", 1), encoding="utf-8")
    db = tmp_path / "vector_db"
    with pytest.raises(SystemExit) as e:
        run(monkeypatch, src, "--db", db, "--captions_dir", caps)
    assert e.value.code == 1
    assert not db.exists()


def test_check_only_writes_nothing(monkeypatch, src, tmp_path):
    # Kiểm tra cờ --check chỉ xác thực zip mà không ghi DB hay để lại thư mục tạm
    db = tmp_path / "vector_db"
    run(monkeypatch, src, "--db", db, "--check")
    assert not db.exists()
    assert not list(tmp_path.glob(".restore-*"))


def test_refuse_when_db_open(monkeypatch, src, tmp_path):
    # Kiểm tra restore từ chối ghi đè và không tạo backup khi DB đang bị tiến trình khác giữ lock
    db = tmp_path / "vector_db"
    run(monkeypatch, src, "--db", db)
    holder = VectorStore(db)
    try:
        with pytest.raises(SystemExit, match="process khác"):
            run(monkeypatch, src, "--db", db, "--force")
    finally:
        holder.close()
    assert not list(tmp_path.glob("vector_db.bak-*"))
    assert counts(db) == counts(src / "vector_db")


def test_zip_with_wrapper_dir_and_unsafe_paths(tmp_path, src):
    # Kiểm tra giải nén đúng zip có thư mục bọc ngoài và chặn đường dẫn '../' nguy hiểm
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
