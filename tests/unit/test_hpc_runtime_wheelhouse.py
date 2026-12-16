from pathlib import Path
import tempfile
import unittest
import zipfile

from services.training.runtime_wheelhouse import (
    CANDIDATE_PACKAGES, build_manifest, locked_requirements,
)


def make_wheel(root, name, version, *, metadata_name=None, tag="py3-none-any"):
    distribution = name.replace("-", "_")
    path = root / f"{distribution}-{version}-{tag}.whl"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{distribution}-{version}.dist-info/METADATA",
                         f"Metadata-Version: 2.1\nName: {metadata_name or name}\nVersion: {version}\n\n")
    return path


class RuntimeWheelhouseTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        for name, version in CANDIDATE_PACKAGES.items():
            make_wheel(self.root, name, version)

    def test_manifest_stable_and_all_wheels_hash_locked(self):
        make_wheel(self.root, "extra-dependency", "1.0")
        first = build_manifest(self.root)
        self.assertEqual(first, build_manifest(self.root))
        self.assertEqual(len(first["files"]), len(CANDIDATE_PACKAGES) + 1)
        self.assertFalse(first["dependency_closure_verified"])
        self.assertFalse(first["runtime_verified"])
        self.assertNotIn(str(self.root), str(first))
        lock = locked_requirements(first)
        self.assertEqual(len(lock.splitlines()), len(first["files"]))
        for row in first["files"]:
            self.assertIn(f"{row['distribution']}=={row['version']} --hash=sha256:{row['sha256']}", lock)
        wheel = self.root / "extra_dependency-1.0-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "a") as archive:
            archive.writestr("extra_dependency/changed.py", "# changed bytes")
        self.assertNotEqual(first["manifest_sha256"], build_manifest(self.root)["manifest_sha256"])

    def test_rejects_missing_candidate_version_and_duplicates(self):
        (self.root / "jax-0.4.38-py3-none-any.whl").unlink()
        make_wheel(self.root, "jax", "0.4.30")
        with self.assertRaisesRegex(ValueError, "missing or incompatible"):
            build_manifest(self.root)
        make_wheel(self.root, "jax", "0.4.38")
        with self.assertRaisesRegex(ValueError, "one wheel per distribution"):
            build_manifest(self.root)

    def test_rejects_metadata_mismatch_and_unapproved_inputs(self):
        invalid = make_wheel(self.root, "wrong", "1.0", metadata_name="different")
        with self.assertRaisesRegex(ValueError, "metadata does not match"):
            build_manifest(self.root)
        invalid.unlink()
        link = self.root / "linked-1.0-py3-none-any.whl"
        link.symlink_to(self.root / "jax-0.4.38-py3-none-any.whl")
        with self.assertRaisesRegex(ValueError, "regular wheel"):
            build_manifest(self.root)
        link.unlink()
        (self.root / "requirements.txt").write_text("arbitrary")
        with self.assertRaisesRegex(ValueError, "regular wheel"):
            build_manifest(self.root)

    def test_rejects_directory_alias(self):
        with tempfile.TemporaryDirectory() as sibling:
            alias = Path(sibling) / "alias"
            alias.symlink_to(self.root, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "canonical"):
                build_manifest(alias)


class NativeWheelhouseTest(unittest.TestCase):
    def setUp(self):
        RuntimeWheelhouseTest.setUp(self)

    # Exercise the existing native input authority, including restart.
    def test_registered_wheelhouse_is_an_opaque_immutable_input(self):
        from services.training.native_inputs import NativeInputs
        with tempfile.TemporaryDirectory() as state:
            path = Path(state) / "studio.db"
            inputs = NativeInputs(path)
            ident = inputs.register("wheelhouse", [str(self.root)])[0]
            self.assertTrue(ident.startswith("native-wheelhouse-"))
            self.assertEqual(inputs.register("wheelhouse", [str(self.root)]), [ident])
            reopened = NativeInputs(path)
            rows = reopened.wheelhouses()
            self.assertEqual(rows[0]["id"], ident)
            self.assertNotIn(str(self.root), str(rows))
            directory, manifest = reopened.approved_wheelhouse(ident)
            self.assertEqual(directory, self.root)
            self.assertEqual(manifest["manifest_sha256"], rows[0]["manifest_sha256"])
            make_wheel(self.root, "extra", "1.0")
            with self.assertRaisesRegex(ValueError, "changed"):
                reopened.approved_wheelhouse(ident)
            with self.assertRaisesRegex(ValueError, "Unknown"):
                reopened.approved_wheelhouse("/private/path")

    def test_requires_single_directory(self):
        from services.training.native_inputs import NativeInputs
        with tempfile.TemporaryDirectory() as state:
            inputs = NativeInputs(Path(state) / "db")
            for paths in ([], [str(self.root), str(self.root)], [str(self.root / "jax-0.4.38-py3-none-any.whl")]):
                with self.assertRaises(ValueError):
                    inputs.register("wheelhouse", paths)
            self.assertEqual(inputs.wheelhouses(), [])
