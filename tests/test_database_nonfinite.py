"""Database non-finite input regressions, isolated from heavyweight ML imports."""
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

# The store is stdlib-only. Load it with an isolated configuration fixture
# instead of importing AudioSense's model/download/inference stack.
source = Path(__file__).resolve().parents[1] / "audiosense/storage/database.py"
base = "_mystic_database_nonfinite_fixture"
packages = {}
for name in (base, base + ".core", base + ".storage"):
    pkg = types.ModuleType(name)
    pkg.__path__ = []
    packages[name] = pkg
config = types.ModuleType(base + ".core.config")
config.DEFAULT_DB_PATH = None  # every test uses an explicit temporary path
packages[config.__name__] = config
spec = importlib.util.spec_from_file_location(base + ".storage.database", source)
database = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, packages):
    spec.loader.exec_module(database)


class DatabaseFiniteConfidenceTests(unittest.TestCase):
    BAD = (float("nan"), float("inf"), float("-inf"))

    def test_nonfinite_rejected_before_creating_store(self):
        for value in self.BAD:
            with self.subTest(value=value), tempfile.TemporaryDirectory() as tmp:
                db = Path(tmp) / "new_history" / "labels.json"
                with self.assertRaisesRegex(ValueError, "finite"):
                    database.update_audio_labels(["Dog"], [value], file_path=db)
                self.assertFalse(db.exists())
                self.assertFalse(db.parent.exists())

    def test_nonfinite_rejected_without_changing_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "labels.json"
            database.update_audio_labels(["Dog"], [0.8], file_path=db)
            baseline = db.read_bytes()
            for value in self.BAD:
                with self.subTest(value=value):
                    with self.assertRaisesRegex(ValueError, "finite"):
                        database.update_audio_labels(
                            ["Cat", "Bird"], [0.5, value], file_path=db)
                    self.assertEqual(db.read_bytes(), baseline)
                    self.assertEqual([p.name for p in db.parent.iterdir()], [db.name])

    def test_invalid_confidence_never_quarantines_existing_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "labels.json"
            db.write_bytes(b"not JSON")
            with self.assertRaisesRegex(ValueError, "finite"):
                database.update_audio_labels(["Dog"], [float("nan")], file_path=db)
            self.assertEqual(db.read_bytes(), b"not JSON")
            self.assertEqual([p.name for p in db.parent.iterdir()], [db.name])

    def test_finite_updates_rotate_and_write_strict_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "labels.json"
            database.update_audio_labels(["Dog"], [0.8], file_path=db)
            result = database.update_audio_labels(["Cat", "Bird"], [0.0, 1.0], file_path=db)
            self.assertEqual(result["old_labels"]["Dog"]["count"], 1)
            self.assertEqual(result["current_labels"]["Cat"]["confidence_scores"], [0.0])
            self.assertEqual(result["current_labels"]["Bird"]["confidence_scores"], [1.0])

            def reject_constant(token):
                raise AssertionError("nonstandard JSON constant " + token)

            self.assertEqual(json.loads(db.read_text(encoding="utf-8"),
                                        parse_constant=reject_constant), result)


if __name__ == "__main__":
    unittest.main()
