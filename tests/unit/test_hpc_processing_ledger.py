from concurrent.futures import ThreadPoolExecutor
import pytest
from services.training.processing_ledger import ProcessingLedger, operation_key


def key(params):
    return operation_key(input_sha256="a"*64, operation="tokenize",
                         implementation_sha="b"*40, parameters=params)


def test_identity_excludes_execution_location():
    assert key({"a":1,"b":2}) == key({"b":2,"a":1})
    assert key({"a":1}) != key({"a":2})


def test_single_claim_across_targets(tmp_path):
    path = tmp_path/"studio.db"
    ledger = ProcessingLedger(path)
    targets = ["local_cpu","marenostrum5","google_tpu"]
    with ThreadPoolExecutor(max_workers=3) as pool:
        assert sum(pool.map(lambda target: ledger.claim(key({}),target),targets)) == 1
    winner = ledger.lookup(key({}))["target"]
    ledger.complete(key({}),winner,"c"*64)
    assert ProcessingLedger(path).lookup(key({}))["output_sha256"] == "c"*64
    assert not ledger.claim(key({}),"local_cpu")


def test_uncertain_claim_not_reassigned(tmp_path):
    ledger = ProcessingLedger(tmp_path/"db")
    assert ledger.claim(key({}),"local_cpu")
    assert not ledger.claim(key({}),"google_tpu")
    with pytest.raises(ValueError):
        ledger.complete(key({}),"google_tpu","c"*64)
