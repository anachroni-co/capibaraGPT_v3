import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace, ModuleType
from unittest.mock import patch, Mock

from services.training import evolution as e
from services.training.artifact_catalog import ArtifactCatalog
from services.training.evolution_orbax import directory_identity, inspect_full_state
from services.training.evolution_store import EvolutionStore
from test_evolution import fixture


class Leaf:
    def __init__(self, value=1, shape=(2,), dtype="float32", finite=True, addressable=True):
        self.value, self.shape, self.dtype = value, shape, dtype
        self.finite, self.is_fully_addressable = finite, addressable

    def __int__(self):
        return self.value


class NativeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.directory = self.root / "step"
        self.directory.mkdir()
        records, self.spec, _, self.snapshots = fixture()
        self.metadata = {"dataset_manifest_sha256": records[0]["dataset"]}
        (self.directory / "training_metadata.json").write_text(json.dumps(self.metadata))
        (self.directory / "shard").write_bytes(b"fixture shard")
        manifest = directory_identity(self.directory)
        self.node = dict(records[0], kind="full_state", parameters=2, artifact=manifest["sha256"],
                         tensors=e.digest({"w": {"shape": [2], "dtype": "float32"}}))
        self.artifact = {"sha256": manifest["sha256"], "size_bytes": manifest["size_bytes"],
                         "owner": "local", "locator": str(self.directory)}
        self.template = SimpleNamespace(params={"w": Leaf()}, opt_state={"m": Leaf()}, step=Leaf(0, (), "int32"))
        self.restored = SimpleNamespace(params={"w": Leaf()}, opt_state={"m": Leaf()}, step=Leaf(1, (), "int32"))
        jax = SimpleNamespace(process_count=lambda: 1, device_get=lambda x: x,
                              numpy=SimpleNamespace(all=bool, isfinite=lambda x: x.finite),
                              tree_util=SimpleNamespace(tree_flatten_with_path=lambda t: (list(t.items()), tuple(t)),
                                                        keystr=str))
        self.addCleanup(patch.stopall)
        native = ModuleType("training.hpc.jax_checkpoint")
        self.restore = Mock(return_value=self.restored)
        native.restore_full_state = self.restore
        patch.dict(sys.modules, {"jax": jax, "training.hpc.jax_checkpoint": native}).start()
        self.jax = jax

    def inspect(self):
        return inspect_full_state(self.node, self.artifact, self.template, self.metadata)

    def test_native_restore_and_optimizer_proof(self):
        proof = self.inspect()
        self.restore.assert_called_once_with(str(self.directory), self.template, self.metadata)
        self.assertEqual(proof["step"], 1)
        self.assertEqual(proof["optimizer"], e.digest({"m": {"shape": [2], "dtype": "float32"}}))

    def test_corruption_rejected_before_restore(self):
        (self.directory / "shard").write_bytes(b"another shard")
        with self.assertRaisesRegex(ValueError, "Native directory identity"):
            self.inspect()
        self.restore.assert_not_called()

    def test_changes_during_restore_rejected(self):
        def changed(*args):
            (self.directory / "shard").write_bytes(b"changed")
            return self.restored
        self.restore.side_effect = changed
        with self.assertRaisesRegex(ValueError, "changed during restore"):
            self.inspect()

    def test_optimizer_nonfinite_and_template_mismatch(self):
        self.restored.opt_state["m"] = Leaf(finite=False)
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            self.inspect()
        self.restored.opt_state["m"] = Leaf(shape=(3,))
        with self.assertRaisesRegex(ValueError, "template mismatch"):
            self.inspect()

    def test_step_and_multi_process(self):
        self.restored.step = Leaf(9, (), "int32")
        with self.assertRaisesRegex(ValueError, "Restored step mismatch"):
            self.inspect()
        self.restored.step = Leaf(1, (), "int32")
        self.jax.process_count = lambda: 2
        with self.assertRaisesRegex(ValueError, "Multi-process"):
            self.inspect()

    def test_metadata_and_symlink(self):
        self.metadata = {"dataset_manifest_sha256": "0"*64}
        with self.assertRaisesRegex(ValueError, "metadata dataset"):
            self.inspect()
        (self.directory / "link").symlink_to(self.directory / "shard")
        with self.assertRaises(OSError):
            directory_identity(self.directory)

    def test_parameter_schema_and_count(self):
        self.node["tensors"] = "0"*64
        with self.assertRaisesRegex(ValueError, "Native parameter schema"):
            self.inspect()
        self.node["tensors"] = e.digest({"w": {"shape": [2], "dtype": "float32"}})
        self.node["parameters"] = 3
        with self.assertRaisesRegex(ValueError, "Native parameter count"):
            self.inspect()

    def test_verified_ranking_requires_native_context(self):
        db = self.root / "studio.db"
        ArtifactCatalog(db).register(self.artifact["sha256"], self.artifact["size_bytes"], "local", str(self.directory))
        store = EvolutionStore(db)
        ident = e.checkpoint(self.node)
        store.register([self.node], self.snapshots)
        req = e.request(ident, self.node, self.spec, "marenostrum5", 10, 4)
        report = {"version": 1, "request": e.digest(req), "checkpoint": ident, "artifact": self.node["artifact"],
                  "protocol": e.protocol(self.spec), "target": "marenostrum5", "job_id": "1",
                  "integrity_ok": True, "finite_ok": True, "regression_ok": True,
                  "scores": {"math": 80, "code": 80}}
        receipt = store.approve(self.spec, req, report, e.digest(report))
        blocked = store.rank(self.spec, [receipt], self.snapshots, verify_files=True)
        self.assertIn(ident, blocked["integrity_blocked"])
        result = store.rank(self.spec, [receipt], self.snapshots, verify_files=True,
                            native_contexts={ident: (self.template, self.metadata)})
        self.assertIn(ident, result["integrity_verified"])
        self.assertEqual(len(result["projection"]["cohorts"]), 1)
