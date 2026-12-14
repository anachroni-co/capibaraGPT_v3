import sqlite3
from concurrent.futures import ThreadPoolExecutor
import pytest
from services.training.local_database import configured_database, open_local_database


def test_single_file_and_persistence(tmp_path):
    path = tmp_path/"studio.db"
    store,registry,ledger,catalog = open_local_database(path)
    exp = store.create({"test":1})
    registry.reserve(exp["id"],120,240)
    assert ledger.claim("a"*64,"local_cpu")
    assert catalog.register("b"*64,100,"local","/data/corpus")
    _,again,_,artifacts = open_local_database(path)
    with pytest.raises(ValueError):
        again.reserve("other",121,240)
    assert artifacts.lookup("b"*64)["owner"] == "local"
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_reject_split_config(tmp_path):
    with pytest.raises(ValueError):
        configured_database({"studio_db":str(tmp_path/"new"),"submission_db":str(tmp_path/"old")})
    assert not (tmp_path/"new").exists()


def test_content_has_one_owner(tmp_path):
    _,_,_,catalog = open_local_database(tmp_path/"studio.db")
    def register(owner):
        try:
            return catalog.register("a"*64,10,owner,"/data/corpus")
        except ValueError:
            return False
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sum(pool.map(register,["local","gpfs"])) == 1
    row = catalog.lookup("a"*64)
    assert not catalog.register("a"*64,10,row["owner"],row["locator"])
    with pytest.raises(ValueError):
        catalog.register("a"*64,11,row["owner"],row["locator"])


def test_git_not_payload_store(tmp_path):
    _,_,_,catalog = open_local_database(tmp_path/"studio.db")
    with pytest.raises(ValueError):
        catalog.register("a"*64,10,"github","/dataset")
