from load_records import load, read_records
from src.schemas import Method


def test_read_records_semicolon(tmp_path):
    path = tmp_path / "records.csv"
    path.write_text(
        'record_id;text;extra\n1;"first; with a semicolon";x\n2;second;y\nabc;bad id;z\n3;;z\n',
        encoding="utf-8-sig",
    )
    records, errors = read_records(path)
    assert [(r.record_id, r.text) for r in records] == [(1, "first; with a semicolon"), (2, "second")]
    assert [line for line, _ in errors] == [4, 5]


def test_load_in_batches(service):
    records, _ = read_records_from(["1,cat and dog", "2,cloud revenue", "3,interest rates"])
    assert load(service, records, batch=2) == []
    assert service.store.client.count("records").count == 3
    assert service.search("cloud revenue", 1, Method.dense)[0].record_id == 2


def read_records_from(rows, tmp=None):
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "r.csv"
        path.write_text("record_id,text\n" + "\n".join(rows) + "\n", encoding="utf-8")
        return read_records(path)
