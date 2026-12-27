"""Packaging metadata (pyproject.toml).

Regression test: `license = "MIT"` (bare string) is rejected by current
setuptools ("project.license must be valid exactly by one definition"),
which broke source builds. PEP 621 table form is required.
"""
import tomllib
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


def test_package_version_matches_pyproject():
    # v1.1.0 bumped pyproject only; audiosense.__version__ stayed "1.0.1".
    # The two must never drift apart again.
    import audiosense

    data = tomllib.loads(PYPROJECT.read_text())
    assert audiosense.__version__ == data["project"]["version"]


def test_license_uses_pep621_table_form():
    data = tomllib.loads(PYPROJECT.read_text())
    license_field = data["project"]["license"]
    assert isinstance(license_field, dict)
    assert license_field.get("text") == "MIT" or "MIT" in str(
        license_field.get("file", "")
    )
