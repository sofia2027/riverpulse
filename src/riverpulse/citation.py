"""Citation metadata, read from CITATION.cff so the file and the code cannot disagree.

The package is cited as its author's work and the data as its producers'. `citation()`
returns the whole stack, so a user who cites riverpulse cannot silently drop GloFAS or
HydroRIVERS. The rendered footer is built from the same records.
"""
from __future__ import annotations

import functools
import pathlib
import re
from typing import Any

import yaml

_FIELDS = ("kind", "title", "doi", "authors", "year", "journal", "volume", "pages", "url", "notes")


def _cff_path() -> pathlib.Path:
    """CITATION.cff, whether installed as package data or sitting in a source checkout."""
    here = pathlib.Path(__file__).resolve()
    candidates = [here.parent / "CITATION.cff"]
    candidates += [p / "CITATION.cff" for p in here.parents]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError("CITATION.cff not found; the riverpulse install is incomplete")


@functools.lru_cache(maxsize=1)
def _cff() -> dict[str, Any]:
    return yaml.safe_load(_cff_path().read_text(encoding="utf-8"))


def _people(entry: dict[str, Any]) -> list[str]:
    out = []
    for a in entry.get("authors", []):
        if "family-names" in a:
            given = a.get("given-names", "")
            initials = " ".join(f"{p[0]}." for p in given.split() if p)
            out.append(f"{a['family-names']}, {initials}".strip().rstrip(","))
        elif "name" in a:
            out.append(a["name"])
    return out


def _year(entry: dict[str, Any]) -> int | None:
    """A four-digit year, from `year` or the leading year of `date-released`."""
    if entry.get("year") is not None:
        return int(entry["year"])
    released = entry.get("date-released")
    if released is None:
        return None
    m = re.match(r"(\d{4})", str(released))
    return int(m.group(1)) if m else None


def _pages(entry: dict[str, Any]) -> str | None:
    if entry.get("start") is None:
        return None
    end = entry.get("end")
    return f"{entry['start']}-{end}" if end else str(entry["start"])


def _record(entry: dict[str, Any], kind: str) -> dict[str, Any]:
    rec = {
        "kind": kind,
        "title": " ".join(str(entry.get("title", "")).split()),
        "doi": entry.get("doi"),
        "authors": _people(entry),
        "year": _year(entry),
        "journal": entry.get("journal"),
        "volume": entry.get("volume"),
        "pages": _pages(entry),
        "url": entry.get("repository-code") or entry.get("url"),
        "notes": entry.get("notes"),
    }
    return {k: rec[k] for k in _FIELDS}


def citations() -> list[dict[str, Any]]:
    """The package's own record first, then every dataset and paper it depends on."""
    cff = _cff()
    me = _record(cff, "software")
    me["version"] = cff.get("version")
    me["orcid"] = next((a.get("orcid") for a in cff.get("authors", []) if a.get("orcid")), None)
    return [me] + [_record(r, r.get("type", "article")) for r in cff.get("references", [])]


def _text(rec: dict[str, Any]) -> str:
    bits = [", ".join(rec["authors"])]
    if rec.get("year"):
        bits.append(f"({rec['year']})")
    bits.append(rec["title"] + ".")
    if rec.get("journal"):
        vol = str(rec["volume"]) if rec.get("volume") else ""
        if rec.get("pages"):
            vol = f"{vol}, {rec['pages']}" if vol else rec["pages"]
        bits.append(f"{rec['journal']}, {vol}.".replace(" ,", ","))
    if rec["kind"] == "software":
        bits.append(f"(version {rec['version']}) [Computer software].")
    if rec.get("doi"):
        bits.append(f"https://doi.org/{rec['doi']}")
    elif rec.get("url"):
        bits.append(rec["url"])
    out = " ".join(b for b in bits if b)
    if rec["kind"] == "software" and rec.get("orcid"):
        out += f" ORCID {rec['orcid'].rsplit('/', 1)[-1]}"
    if rec.get("notes"):
        out += f" {rec['notes']}"
    return out


def _key(rec: dict[str, Any]) -> str:
    first = rec["authors"][0].split(",")[0].split()[0] if rec["authors"] else "anon"
    first = re.sub(r"[^a-z]", "", first.lower()) or "anon"
    year = rec.get("year")
    return f"{first}{year}" if year else first


def _bibtex(rec: dict[str, Any]) -> str:
    kind = {"software": "software", "data": "misc", "article": "article"}[rec["kind"]]
    lines = [f"{'@'}{kind}{{{_key(rec)},"]
    fields = {
        "title": rec["title"],
        "author": " and ".join(rec["authors"]),
        "year": rec.get("year"),
        "journal": rec.get("journal"),
        "volume": rec.get("volume"),
        "pages": rec.get("pages"),
        "doi": rec.get("doi"),
        "url": rec.get("url"),
        "version": rec.get("version"),
        "note": rec.get("notes"),
    }
    for k, v in fields.items():
        if v:
            lines.append(f"  {k} = {{{v}}},")
    lines.append("}")
    return "\n".join(lines)


def citation(fmt: str = "text") -> str:
    """Every citation this package asks for, as plain text or BibTeX."""
    if fmt not in ("text", "bibtex"):
        raise ValueError(f"fmt must be 'text' or 'bibtex', not {fmt!r}")
    recs = citations()
    if fmt == "bibtex":
        return "\n\n".join(_bibtex(r) for r in recs) + "\n"
    head = "riverpulse asks you to cite the software and the data it uses:\n"
    body = "\n\n".join(f"  {_text(r)}" for r in recs)
    tail = "\n\n  HydroRIVERS also asks for a link to www.hydrosheds.org."
    return head + "\n" + body + tail + "\n"
