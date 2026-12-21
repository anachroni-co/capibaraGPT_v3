import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path

from services.training import evolution as e
from services.training.artifact_catalog import ArtifactCatalog
from services.training.evolution_integrity import inspect_weights
from services.training.evolution_store import EvolutionStore
from test_evolution import fixture


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root / "weights.safetensors"
        records, self.spec, self.evidence, self.snapshots = fixture()
        self.node = dict(records[0], parameters=2, tensors=e.digest({"w": {"dtype": "F32", "shape": [2]}}))
        self.header = {"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}

    def write(self, data=None, header=None, trailing=b""):
        raw = json.dumps(self.header if header is None else header).encode()
        contents = struct.pack("<Q", len(raw)) + raw + (struct.pack("<ff", 1, 2) if data is None else data) + trailing
        self.file.write_bytes(contents)
        self.node["artifact"] = hashlib.sha256(contents).hexdigest()
        return {"sha256": self.node["artifact"], "size_bytes": len(contents),
                "owner": "local", "locator": str(self.file)}

    def test_exact_finite_weights(self):
        artifact = self.write()
        proof = inspect_weights(self.node, artifact)
        self.assertEqual(proof["checkpoint"], e.checkpoint(self.node))
        self.assertEqual(proof["parameters"], 2)

    def test_digest_mismatch_same_size(self):
        artifact = self.write()
        self.file.write_bytes(self.file.read_bytes()[:-4] + struct.pack("<f", 3))
        with self.assertRaisesRegex(ValueError, "Artifact digest mismatch"):
            inspect_weights(self.node, artifact)

    def test_nonfinite_values(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            artifact = self.write(struct.pack("<ff", 1, value))
            with self.assertRaisesRegex(ValueError, "Nonfinite"):
                inspect_weights(self.node, artifact)

    def test_supported_dtype_masks(self):
        for dtype, fmt, finite, nonfinite in (
            ("F16", "H", 0x3C00, 0x7C00),
            ("BF16", "H", 0x3F80, 0x7FC1),
            ("F32", "I", 0x3F800000, 0x7FC00000),
            ("F64", "Q", 0x3FF0000000000000, 0x7FF0000000000000),
        ):
            with self.subTest(dtype=dtype):
                self.node["tensors"] = e.digest({"w": {"dtype": dtype, "shape": [2]}})
                header = {"w": {"dtype": dtype, "shape": [2], "data_offsets": [0, 2 * struct.calcsize(fmt)]}}
                inspect_weights(self.node, self.write(struct.pack("<" + fmt * 2, finite, finite), header))
                with self.assertRaisesRegex(ValueError, "Nonfinite"):
                    inspect_weights(self.node, self.write(struct.pack("<" + fmt * 2, finite, nonfinite), header))

    def test_schema_parameter_and_trailing(self):
        artifact = self.write()
        for change, reason in (({"parameters": 3}, "Parameter count"), ({"tensors": "0"*64}, "Tensor schema")):
            with self.assertRaisesRegex(ValueError, reason):
                inspect_weights(dict(self.node, **change), artifact)
        with self.assertRaisesRegex(ValueError, "Unexpected trailing"):
            inspect_weights(self.node, self.write(trailing=b"x"))

    def test_bounds_and_overlap(self):
        header = {"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 9]}}
        with self.assertRaisesRegex(ValueError, "Tensor byte length"):
            inspect_weights(self.node, self.write(header=header))
        header = {"w": self.header["w"], "z": self.header["w"]}
        artifact = self.write(header=header)
        self.node.update(parameters=4, tensors=e.digest({n: {"dtype": "F32", "shape": [2]} for n in header}))
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            inspect_weights(self.node, artifact)

    def test_unsupported_kind_remote_and_symlink(self):
        artifact = self.write()
        with self.assertRaisesRegex(ValueError, "Unsupported checkpoint"):
            inspect_weights(dict(self.node, kind="full_state"), artifact)
        with self.assertRaisesRegex(ValueError, "not locally mounted"):
            inspect_weights(self.node, dict(artifact, owner="gcs"))
        link = self.root / "link"
        link.symlink_to(self.file)
        with self.assertRaises(OSError):
            inspect_weights(self.node, dict(artifact, locator=str(link)))

    def test_verified_ranking_excludes_modified_artifact(self):
        artifact = self.write()
        db = self.root / "studio.db"
        catalog = ArtifactCatalog(db)
        catalog.register(artifact["sha256"], artifact["size_bytes"], "local", artifact["locator"])
        store = EvolutionStore(db)
        ident = e.checkpoint(self.node)
        store.register([self.node], self.snapshots)
        job = e.request(ident, self.node, self.spec, "marenostrum5", 10, 4)
        report = {"version": 1, "request": e.digest(job), "checkpoint": ident,
                  "artifact": self.node["artifact"], "protocol": e.protocol(self.spec),
                  "target": "marenostrum5", "job_id": "1", "integrity_ok": True,
                  "finite_ok": True, "regression_ok": True, "scores": {"math": 80, "code": 80}}
        receipt = store.approve(self.spec, job, report, e.digest(report))
        good = store.rank(self.spec, [receipt], self.snapshots, verify_files=True)
        self.assertIn(ident, good["integrity_verified"])
        self.assertEqual(len(good["projection"]["cohorts"]), 1)
        self.file.write_bytes(b"bad")
        bad = store.rank(self.spec, [receipt], self.snapshots, verify_files=True)
        self.assertIn(ident, bad["integrity_blocked"])
        self.assertEqual(bad["projection"]["cohorts"], [])
        self.assertEqual(store.history(good["id"]), good)
