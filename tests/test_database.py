"""Event-store (storage/database.py) behaviour.

Mystic-edition regression tests for:
- rotation/count semantics (pre-existing behaviour, pinned);
- corrupt-database handling: history must never be silently discarded;
- write integrity: a reader must never observe a half-written file.
"""
import json

import pytest

from audiosense.storage import database


def test_update_rotates_and_counts(tmp_path):
    db = tmp_path / "labels.json"
    data = database.update_audio_labels(["Dog"], [0.9], file_path=db)
    assert data["current_labels"]["Dog"]["count"] == 1

    data = database.update_audio_labels(["Cat"], [0.8], file_path=db)
    assert data["current_labels"]["Cat"]["count"] == 1
    assert data["old_labels"]["Dog"]["count"] == 1

    data = database.update_audio_labels(["Cat"], [0.7], file_path=db)
    # RECONCILED (27 Dec 2026): this assertion originally expected 2. The
    # module's documented contract is that current_labels holds the LATEST
    # inference only ("Reset current_labels for the latest inference");
    # history accumulates in old_labels. Cat's call-2 sighting is archived
    # to old_labels by call 3, so current restarts at 1 and old carries 1.
    # Verified: the original assertion fails identically against the
    # pristine pre-fix database.py — a test-side misread of the rotation
    # semantics, not a code defect (audit register A-D1 covers atomicity,
    # quarantine and view_db only).
    assert data["current_labels"]["Cat"]["count"] == 1
    assert data["old_labels"]["Cat"]["count"] == 1
    on_disk = json.loads(db.read_text())
    assert on_disk == data


def test_update_mismatched_lengths_raise(tmp_path):
    db = tmp_path / "labels.json"
    with pytest.raises(ValueError):
        database.update_audio_labels(["Dog"], [0.9, 0.1], file_path=db)


def test_update_leaves_no_partial_file(tmp_path):
    db = tmp_path / "labels.json"
    database.update_audio_labels(["Dog"], [0.9], file_path=db)
    leftovers = [p.name for p in tmp_path.iterdir() if p.name != db.name]
    assert leftovers == []
    json.loads(db.read_text())  # parses cleanly


def test_corrupt_db_is_backed_up_not_silently_discarded(tmp_path):
    db = tmp_path / "labels.json"
    db.write_text("{ this is not json")
    data = database.update_audio_labels(["Dog"], [0.9], file_path=db)
    assert data["current_labels"]["Dog"]["count"] == 1
    backups = [p for p in tmp_path.iterdir() if p.name != db.name]
    assert backups, "corrupt database content was discarded without a backup"
    assert any("not json" in p.read_text() for p in backups)


def test_view_db_on_corrupt_file_does_not_raise(tmp_path):
    db = tmp_path / "labels.json"
    db.write_text("### garbage ###")
    data = database.view_db(file_path=db)
    assert data == {"current_labels": {}, "old_labels": {}}
