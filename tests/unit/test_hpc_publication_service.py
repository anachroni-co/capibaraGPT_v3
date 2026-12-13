from unittest.mock import Mock
import pytest
from services.training.publication_service import PublicationService
from services.training.connectivity import Connectivity


def test_offline_precedes_credentials(tmp_path):
    out=Mock()
    out.path=tmp_path/"db"
    policy=Connectivity(out.path)
    loader=Mock()
    service=PublicationService(out,policy,loader)
    with pytest.raises(RuntimeError):
        service.execute("a"*64,confirmed=True)
    loader.assert_not_called()


def test_explicit_digest_publication(tmp_path):
    out=Mock()
    out.path=tmp_path/"db"
    policy=Connectivity(out.path)
    policy.set(True)
    out.status.return_value={"state":"PENDING"}
    out.claim_digest.return_value={"sha256":"a"*64}
    registry=Mock()
    registry.publish.return_value=("b"*40,"a"*64)
    factory=Mock(return_value=registry)
    service=PublicationService(out,policy,lambda:"token",factory)
    with pytest.raises(ValueError):
        service.execute("a"*64)
    assert service.execute("a"*64,confirmed=True)["state"]=="PUBLISHED"
    out.claim_digest.assert_called_once_with("a"*64)
    out.confirm.assert_called_once_with("a"*64,"b"*40,"a"*64)
    registry.client.close.assert_called_once()


def test_destination_failure_does_not_claim(tmp_path):
    out=Mock()
    out.path=tmp_path/"db"
    policy=Connectivity(out.path)
    policy.set(True)
    out.status.return_value={"state":"PENDING"}
    registry=Mock()
    registry.verify_destination.side_effect=ValueError("not private")
    service=PublicationService(out,policy,lambda:"token",Mock(return_value=registry))
    with pytest.raises(ValueError):
        service.execute("a"*64,confirmed=True)
    out.claim_digest.assert_not_called()
