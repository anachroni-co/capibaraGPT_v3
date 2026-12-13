from pathlib import Path
import pytest
from services.training.native_inputs import NativeInputs
from services.training.local_database import open_local_database
from services.training.cpu_queue import CPUQueue


def test_native_selection_and_changed_bytes(tmp_path):
    p=tmp_path/"doc.txt"
    p.write_text("original")
    _,_,l,c=open_local_database(tmp_path/"db")
    n=NativeInputs(c.path)
    ident=n.register("document",[str(p)])[0]
    assert n.register("document",[str(p)])==[ident]
    q=CPUQueue(l,c,{}, {},tmp_path/"corpus",tmp_path/"shards","a"*40)
    assert q.options()["documents"]==[ident]
    assert q._file(q.documents,ident)==p
    p.write_text("changed")
    with pytest.raises(ValueError,match="changed"):
        q._file(q.documents,ident)


def test_wrong_type_and_symlink(tmp_path):
    p=tmp_path/"doc.txt"
    p.write_text("hello")
    _,_,_,c=open_local_database(tmp_path/"db")
    n=NativeInputs(c.path)
    with pytest.raises(ValueError):
        n.register("model",[str(p)])
    link=tmp_path/"link.txt"
    link.symlink_to(p)
    with pytest.raises(ValueError):
        n.register("document",[str(link)])
    assert n.ids("document")==[]
