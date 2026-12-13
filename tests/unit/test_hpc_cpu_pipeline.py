from pathlib import Path
import json
import pytest
from services.training.cpu_pipeline import inspect_inputs,prepare_text
from services.training.local_database import open_local_database


def test_normalization_and_reuse(tmp_path):
    a=tmp_path/"a.txt"
    b=tmp_path/"b.txt"
    a.write_bytes(" cafe\u0301\r\n".encode())
    b.write_text("café",encoding="utf-8")
    _,_,ledger,catalog=open_local_database(tmp_path/"db")
    rows=inspect_inputs([a,b])
    result=prepare_text(rows,tmp_path/"out",ledger,catalog,"a"*40)
    assert json.loads(Path(result["locator"]).read_text())=={"text":"café"}
    assert prepare_text(list(reversed(rows)),tmp_path/"out",ledger,catalog,"a"*40)==result
    assert len(list((tmp_path/"out").iterdir()))==1


def test_changed_input_fails_closed(tmp_path):
    a=tmp_path/"a.txt"
    a.write_text("old")
    rows=inspect_inputs([a])
    a.write_text("new")
    _,_,ledger,catalog=open_local_database(tmp_path/"db")
    with pytest.raises(ValueError,match="changed"):
        prepare_text(rows,tmp_path/"out",ledger,catalog,"a"*40)
    with pytest.raises(ValueError,match="reconciliation"):
        prepare_text(rows,tmp_path/"out",ledger,catalog,"a"*40)


def test_input_limits(tmp_path):
    a=tmp_path/"a.txt"
    a.write_text("abcdef")
    with pytest.raises(ValueError):
        inspect_inputs([a],max_bytes=2)
    with pytest.raises(ValueError):
        inspect_inputs([])
