from unittest.mock import Mock
import pytest
from services.training.registry_reader import read_snapshot
from services.training.app import app_factory
from services.training.local_dispatcher import main


def test_codespaces_controller_blocked(monkeypatch):
    monkeypatch.setenv("CAPIBARA_CODESPACES_CLIENT","1")
    with pytest.raises(RuntimeError,match="disabled"):
        app_factory()
    with pytest.raises(RuntimeError,match="disabled"):
        main()


def test_reader_rejects_public_repo():
    client=Mock()
    client.get.return_value.json.return_value={"private":False,"full_name":"anachroni-co/capibara-training-registry"}
    with pytest.raises(ValueError,match="destination"):
        read_snapshot(client,"token","a"*32,"b"*64)
    assert client.get.call_count==1
    client.post.assert_not_called()


def test_reader_rejects_bad_identity():
    client=Mock()
    with pytest.raises(ValueError):
        read_snapshot(client,"token","../bad","b"*64)
    client.get.assert_not_called()
