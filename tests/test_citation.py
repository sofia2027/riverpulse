"""Task 1: the package is citable, and the citation cannot drift from CITATION.cff."""
import pathlib

import pytest
import yaml

import riverpulse

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_version_is_a_string():
    assert isinstance(riverpulse.__version__, str)


def test_citation_names_the_author_and_the_orcid():
    t = riverpulse.citation()
    assert "Lazar, S." in t
    assert "0000-0002-4452-1014" in t


def test_citation_includes_every_required_data_source():
    t = riverpulse.citation()
    for doi in ("10.5194/essd-12-2043-2020", "10.24381/cds.a4fdd6b9"):
        assert doi in t
    assert "Lehner" in t and "2171" in t
    assert "hydrosheds.org" in t


def test_citation_cff_parses_and_matches_the_code():
    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert cff["cff-version"] == "1.2.0"
    assert cff["authors"][0]["family-names"] == "Lazar"
    assert cff["authors"][0]["orcid"] == "https://orcid.org/0000-0002-4452-1014"
    assert cff["license"] == "MIT"
    assert cff["version"] == riverpulse.__version__
    assert len(cff["references"]) == 3


def test_the_package_on_pypi_has_the_same_version_as_the_code():
    """PyPI never takes a version twice, so a forgotten number cannot be put right there."""
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert f'version = "{riverpulse.__version__}"' in pyproject.splitlines()


def test_bibtex_has_one_entry_per_reference():
    assert riverpulse.citation(fmt="bibtex").count("@") == 4


def test_citations_returns_structured_records():
    recs = riverpulse.citations()
    assert len(recs) == 4
    assert all({"kind", "title", "doi", "authors"} <= set(r) for r in recs)
    assert recs[0]["kind"] == "software"


def test_an_unknown_format_raises():
    with pytest.raises(ValueError, match="bibtex"):
        riverpulse.citation(fmt="endnote")


def test_the_software_record_carries_a_year():
    recs = riverpulse.citations()
    assert recs[0]["year"] == 2026
    assert "(2026)" in riverpulse.citation()


def test_every_bibtex_key_is_well_formed():
    import re
    keys = re.findall(r"@\w+\{([^,]+),", riverpulse.citation(fmt="bibtex"))
    assert len(keys) == 4
    assert all(re.fullmatch(r"[a-z]+\d{4}", k) for k in keys), keys
