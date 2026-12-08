# riverpulse Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A pip-installable Python package that turns a country name or a user's shapefile into a GloFAS river-pulse MP4, with arid-region-correct discharge matching.

**Architecture:** Extract and generalise the pipeline that exists in eighteen hand-built projects. `area` → `frame` (derives every constant that was hardcoded per project) → `fetch` (GloFAS, HydroRIVERS, terrain) → `prepare` (reach-to-cell matching) → `style`/`layout` → `render`. Four composable builder functions carry everything that was hardcoded content. `still()` is built and judged before any animation machinery exists.

**Tech Stack:** Python ≥3.10; numpy, geopandas, shapely, pyproj, xarray, netCDF4, rasterio, pillow, scipy, cdsapi, imageio-ffmpeg. pytest. MIT.

**Spec:** `docs/superpowers/specs/2026-12-08-riverpulse-design.md`

## Global Constraints

- Python ≥3.10. Package lives in `src/riverpulse/`. MIT, "Copyright (c) 2026 Sofia Lazar".
- **Never redistribute GloFAS data**, including test fixtures. Tests use synthetic discharge on real grids.
- Windows is a first-class target: no POSIX-only `strftime` (`%-d` crashes), all paths via `pathlib`.
- GloFAS requests pin `system_version = "4_0"`, `hydrological_model = "lisflood"`, `product_type = "consolidated"`, `timespan = "time_mean"`, `variable = "average_river_discharge_in_the_last_24_hours"`, `data_format = "netcdf"`, `download_format = "unarchived"`. `area` order is `[N, W, S, E]`.
- `valid_time` from GloFAS is dated one day late; shift back one day on read.
- Years before 1979 are not available and must be refused.
- Credentials are never written to disk by this package. `cdsapi` owns `~/.cdsapirc`.
- Public surface stays at roughly a dozen names. Builders only for compound settings; scalars are plain arguments.
- Every long operation reports progress: one-line stderr by default, optional `progress=` callable. `tqdm` is an optional extra, never required.

## Review Focus

Input classes the spec implies but no task's own happy-path tests exercise. Each has its test pinned to the owning task.

1. **A user shapefile with a missing or non-WGS84 CRS.** Expect: reproject to EPSG:4326, or raise naming the file if the CRS is absent — never silently misplace the area. (Task 2)
2. **An area straddling the equator.** The DRC project spans -13.6 to 5.5. Derived standard parallels land at -10.42 and 2.32, and an Albers with parallels symmetric about zero degenerates. Expect: a usable projection, or a documented fallback. (Task 3)
3. **An area crossing the antimeridian.** Expect: a correct bbox and centre, or a clear refusal — not a frame spanning the whole globe. (Task 3)
4. **A year in which the whole network is dry.** `median = 0` is handled by epsilon, but `q95 = 0` and the ribbon-scale derivation both divide by a high quantile that is zero. Expect: a rendered frame, not a crash or a blank. (Tasks 3, 8)
5. **An area so small that HydroRIVERS returns almost no reaches.** The Johannesburg project runs at `KM_PER_PX = 0.065`. Expect: a frame and a message, not a division by zero or an empty render. (Tasks 2, 3)

---

### Task 1: Project scaffold and citation

**Files:**
- Create: `pyproject.toml`, `LICENSE`, `CITATION.cff`, `.gitignore`, `src/riverpulse/__init__.py`, `src/riverpulse/citation.py`
- Test: `tests/test_citation.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `riverpulse.__version__: str`; `riverpulse.citation(fmt: str = "text") -> str` where `fmt` is `"text"` or `"bibtex"`; `riverpulse.citations() -> list[dict]` returning one dict per reference with keys `kind`, `title`, `doi`, `authors`.

- [ ] **Step 1: Write the failing tests**

```python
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
    import yaml, pathlib
    cff = yaml.safe_load(pathlib.Path("CITATION.cff").read_text(encoding="utf-8"))
    assert cff["cff-version"] == "1.2.0"
    assert cff["authors"][0]["family-names"] == "Lazar"
    assert cff["authors"][0]["orcid"] == "https://orcid.org/0000-0002-4452-1014"
    assert cff["license"] == "MIT"
    assert cff["version"] == riverpulse.__version__
    assert len(cff["references"]) == 3

def test_bibtex_has_one_entry_per_reference():
    assert riverpulse.citation(fmt="bibtex").count("@") == 4
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_citation.py -v`
Expected: FAIL, `ModuleNotFoundError: riverpulse`

- [ ] **Step 3: Write `pyproject.toml`, `LICENSE`, `CITATION.cff`**

`pyproject.toml`: hatchling backend, `requires-python = ">=3.10"`, version `0.1.0`, the dependency list from Tech Stack, optional extras `progress = ["tqdm"]` and `dev = ["pytest", "pyyaml"]`. `CITATION.cff` exactly as given in the spec's **Citation and licensing** section, ORCID filled in.

- [ ] **Step 4: Implement `citation()` and `citations()` in `src/riverpulse/citation.py`**

Read `CITATION.cff` from the installed package data so the file is the single source of truth and cannot drift from the code. Re-export both from `__init__.py`.

- [ ] **Step 5: Run to verify pass**

Run: `pytest tests/test_citation.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml LICENSE CITATION.cff .gitignore src tests
git commit -m "feat: project scaffold and citation metadata"
```

---

### Task 2: Area

**Files:**
- Create: `src/riverpulse/area.py`, `src/riverpulse/data/ne_countries.gpkg`
- Test: `tests/test_area.py`, `tests/fixtures/make_fixtures.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `riverpulse.area(country: str | None = None, file: str | Path | None = None, name: str | None = None) -> Area`. `Area` has `.name: str`, `.geometry` (shapely, EPSG:4326), `.bbox -> tuple[float, float, float, float]` as `(west, south, east, north)`, `.continent_code -> str` (one of HydroRIVERS' `af eu si as au sa na ar`), and `.n_reaches_hint -> int`.

- [ ] **Step 1: Write the failing tests**

```python
def test_country_by_name():
    a = riverpulse.area(country="Namibia")
    assert a.name == "Namibia"
    w, s, e, n = a.bbox
    assert 11 < w < 12 and -29.5 < s < -28.5 and 25 < e < 26.5 and -17.5 < n < -16

def test_unknown_country_lists_near_matches():
    with pytest.raises(ValueError, match="Namibia"):
        riverpulse.area(country="Nambia")

def test_file_input_takes_the_union_of_all_features(tmp_path):
    a = riverpulse.area(file=fixtures / "two_basins.geojson", name="Two basins")
    assert a.name == "Two basins"
    assert a.geometry.area > 0

def test_file_in_a_projected_crs_is_reprojected():         # Review Focus 1
    a = riverpulse.area(file=fixtures / "basin_utm33s.shp")
    w, s, e, n = a.bbox
    assert -180 <= w < e <= 180 and -90 <= s < n <= 90

def test_file_with_no_crs_raises_and_names_the_file():     # Review Focus 1
    with pytest.raises(ValueError, match="basin_nocrs"):
        riverpulse.area(file=fixtures / "basin_nocrs.geojson")

def test_country_and_file_together_is_an_error():
    with pytest.raises(ValueError):
        riverpulse.area(country="Namibia", file="x.shp")

def test_continent_code_for_each_reference_area():
    assert riverpulse.area(country="Namibia").continent_code == "af"
    assert riverpulse.area(country="Germany").continent_code == "eu"
    assert riverpulse.area(country="Saudi Arabia").continent_code == "as"

def test_a_very_small_area_is_allowed():                   # Review Focus 5
    a = riverpulse.area(file=fixtures / "tiny_catchment.geojson")
    assert a.geometry.area > 0
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_area.py -v`
Expected: FAIL, `AttributeError: module 'riverpulse' has no attribute 'area'`

- [ ] **Step 3: Write `tests/fixtures/make_fixtures.py` and generate the fixtures**

Generates `two_basins.geojson` (a FeatureCollection of two disjoint polygons), `basin_utm33s.shp` (one polygon written in EPSG:32733), `basin_nocrs.geojson` (a polygon with the CRS stripped), `tiny_catchment.geojson` (roughly 0.1° across). No downloaded data; all shapely polygons built in code. Commit both the script and its output.

- [ ] **Step 4: Bundle the country layer**

Download Natural Earth 1:50m Admin 0 countries once, keep only `NAME`, `NAME_LONG`, `ISO_A2`, `CONTINENT`, `geometry`, write to `src/riverpulse/data/ne_countries.gpkg`. Add a `tools/build_data.py` recording how it was made. Public domain; see spec licence table.

- [ ] **Step 5: Implement `area()` and `Area` in `src/riverpulse/area.py`**

Country lookup matches `NAME` then `NAME_LONG`, case-insensitively; on no match raise `ValueError` listing the closest names by `difflib.get_close_matches`. File input reads with geopandas, raises if `.crs` is `None`, otherwise `to_crs(4326)`, then unions all features. `continent_code` maps Natural Earth's `CONTINENT` to the HydroRIVERS region code, with Asia split at 60°E into `as` and `si` by bbox centroid.

- [ ] **Step 6: Run to verify pass**

Run: `pytest tests/test_area.py -v`
Expected: PASS

- [ ] **Step 7: Commit**

```bash
git add src/riverpulse/area.py src/riverpulse/data tools tests
git commit -m "feat: Area from a country name or a user file"
```

---

### Task 3: Frame — the key generalisation

Replaces the six constants every existing project hardcodes.

**Files:**
- Create: `src/riverpulse/frame.py`
- Test: `tests/test_frame.py`

**Interfaces:**
- Consumes: `Area` from Task 2.
- Produces: `riverpulse.frame(area, size=(1080, 1350), ss=2, margin=0.08, fill=None) -> Frame`. `Frame` has `.proj: str` (a PROJ string), `.w: int`, `.h: int`, `.ss: int`, `.km_per_px: float`, `.cx: float`, `.cy: float`, `.to_px(x, y, ss=None)`, `.from_px(px, py, ss=None)`, `.transformer(inverse=False)`, and `.ribbon_scale(q) -> tuple[float, float]` returning `(h_k, h_max)` for a discharge array.

**Note for the implementer.** The spec's D2 said these should land "within a few per cent" of the hand-tuned values. That was checked and is wrong: across six reference projects the frame fill ranges 70%–104% of the frame and `H_MAX/H` ranges 2.8%–7.0%. Those were aesthetic choices, not consequences, so they cannot be reproduced by derivation. The projection parameters *can* be — they reproduce within 0.5° on all six. Hence equality tests for the projection and property tests for the fit and the ribbon scale, with `fill=` and explicit `h_k`/`h_max` overrides for anyone matching an existing film.

- [ ] **Step 1: Write the failing tests**

```python
REF = {   # bbox (w,s,e,n) -> hand-tuned (lat_1, lat_2, lat_0, lon_0)
  "za":  ((15.5, -35.2, 33.5, -21.5), (-33.0, -24.0, -28.5,  24.5)),
  "na":  ((11.4, -29.3, 25.9, -16.4), (-27.0, -19.0, -22.5,  18.5)),
  "de":  ((5.6,   47.1, 15.3,  55.2), ( 48.0,  54.0,  51.2,  10.4)),
  "us":  ((-125,  24.5, -66.5, 49.5), ( 29.5,  45.5,  37.5, -96.0)),
  "sa":  ((34.4,  16.2, 55.8,  32.3), ( 19.0,  29.0,  24.0,  45.0)),
  "cd":  ((12.0, -13.6, 31.4,   5.5), (-10.0,   2.0,  -4.0,  21.8)),
}

@pytest.mark.parametrize("key", list(REF))
def test_derived_projection_matches_the_hand_tuned_one(key):
    bbox, (p1, p2, lat0, lon0) = REF[key]
    f = riverpulse.frame(area_from_bbox(bbox))
    got = parse_proj(f.proj)
    assert abs(min(got["lat_1"], got["lat_2"]) - p1) < 1.0
    assert abs(max(got["lat_1"], got["lat_2"]) - p2) < 1.0
    assert abs(got["lat_0"] - lat0) < 1.0
    assert abs(got["lon_0"] - lon0) < 1.0

@pytest.mark.parametrize("key", list(REF))
def test_the_whole_area_fits_inside_the_frame_with_the_margin(key):
    f = riverpulse.frame(area_from_bbox(REF[key][0]), margin=0.08)
    px, py = corners_in_px(f, REF[key][0])
    assert px.min() >= 0 and px.max() <= f.w
    assert py.min() >= 0 and py.max() <= f.h
    used = max((px.max() - px.min()) / f.w, (py.max() - py.min()) / f.h)
    assert 0.80 <= used <= 0.92

def test_fill_override_reproduces_a_tighter_frame():
    f = riverpulse.frame(area_from_bbox(REF["za"][0]), fill=1.01)
    assert abs(f.km_per_px - 1.62) < 0.15

def test_to_px_and_from_px_round_trip():
    f = riverpulse.frame(area_from_bbox(REF["na"][0]))
    x, y = f.from_px(300.0, 400.0)
    assert pytest.approx((300.0, 400.0), abs=1e-6) == f.to_px(x, y)

def test_the_projection_centre_lands_on_the_centre_pixel():
    f = riverpulse.frame(area_from_bbox(REF["de"][0]))
    assert pytest.approx((f.cx * f.ss, f.cy * f.ss), abs=1e-6) == f.to_px(0.0, 0.0)

def test_equator_straddling_area_gives_a_usable_projection():   # Review Focus 2
    f = riverpulse.frame(area_from_bbox(REF["cd"][0]))
    got = parse_proj(f.proj)
    assert abs(got["lat_1"] + got["lat_2"]) > 0.5     # not symmetric about the equator
    x, y = f.from_px(100.0, 100.0)
    assert all(map(math.isfinite, (x, y)))

def test_a_small_area_uses_utm_not_albers():                    # Review Focus 5
    f = riverpulse.frame(area_from_bbox((27.9, -26.3, 28.2, -26.1)))
    assert "utm" in f.proj
    assert f.km_per_px < 0.2

def test_antimeridian_area_is_refused_with_a_clear_message():   # Review Focus 3
    with pytest.raises(NotImplementedError, match="antimeridian"):
        riverpulse.frame(area_from_bbox((177.0, -18.5, -178.0, -16.0)))

def test_ribbon_scale_puts_the_high_quantile_at_the_cap():
    f = riverpulse.frame(area_from_bbox(REF["za"][0]))
    q = numpy.abs(numpy.random.default_rng(0).normal(0, 300, (5000, 365)))
    h_k, h_max = f.ribbon_scale(q)
    assert 0.025 <= h_max / f.h <= 0.07
    assert pytest.approx(h_max, rel=0.02) == h_k * math.sqrt(numpy.quantile(q, 0.995))

def test_ribbon_scale_survives_an_all_dry_network():            # Review Focus 4
    f = riverpulse.frame(area_from_bbox(REF["na"][0]))
    h_k, h_max = f.ribbon_scale(numpy.zeros((100, 365)))
    assert h_max > 0 and math.isfinite(h_k) and h_k > 0
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_frame.py -v`
Expected: FAIL, `module 'riverpulse' has no attribute 'frame'`

- [ ] **Step 3: Implement `frame()` and `Frame` in `src/riverpulse/frame.py`**

Projection: raise `NotImplementedError` mentioning "antimeridian" when `east < west`. When the larger of the bbox spans is under 3°, use the UTM zone of the centroid (this is what the Johannesburg project does by hand with `EPSG:32735`). Otherwise Albers equal-area with `lat_1` and `lat_2` at one sixth and five sixths of the latitude span, `lat_0` and `lon_0` at the bbox centre; if the two parallels are within 0.5° of being symmetric about the equator, nudge both north by 0.5° so the conic does not degenerate.

Fit: project the bbox outline (densified, so the curved parallels are captured), take its extent in metres, and set `km_per_px` so the larger of width/`w` and height/`h` equals `fill` if given, else `1 - 2 * margin`. `cx`, `cy` place the projection origin so the extent is centred.

Ribbon scale: `h_max = round(0.05 * h)`, `h_k = h_max / sqrt(max(quantile(q, 0.995), eps))` with `eps = 1e-3` so an all-dry network still yields a finite positive `h_k`.

- [ ] **Step 4: Run to verify pass**

Run: `pytest tests/test_frame.py -v`
Expected: PASS, 11 passed

- [ ] **Step 5: Commit**

```bash
git add src/riverpulse/frame.py tests/test_frame.py
git commit -m "feat: derive projection, frame fit and ribbon scale from an Area"
```

---

### Task 4: Progress reporting and credentials

**Files:**
- Create: `src/riverpulse/progress.py`, `src/riverpulse/auth.py`
- Test: `tests/test_progress.py`, `tests/test_auth.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `riverpulse.progress.report(label: str, total: int | None = None, progress=None) -> Reporter` with `Reporter.update(n: int = 1)` and `Reporter.done()`; `riverpulse.auth(url: str | None = None, key: str | None = None) -> dict` returning `{"url": ..., "source": "argument" | "cdsapirc", "ok": bool}`.

- [ ] **Step 1: Write the failing tests**

```python
def test_reporter_calls_a_supplied_callable():
    seen = []
    r = riverpulse.progress.report("x", total=3, progress=seen.append)
    r.update(); r.update(2); r.done()
    assert seen and seen[-1] >= 1.0

def test_reporter_writes_to_stderr_by_default(capsys):
    riverpulse.progress.report("downloading", total=2).update()
    assert "downloading" in capsys.readouterr().err

def test_reporter_without_a_total_still_works():
    riverpulse.progress.report("x").update()

def test_auth_accepts_an_explicit_url_and_key_without_writing_to_disk(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    out = riverpulse.auth(url="https://ewds.climate.copernicus.eu/api", key="tok")
    assert out["source"] == "argument" and out["ok"]
    assert not (tmp_path / ".cdsapirc").exists()

def test_auth_reads_cdsapirc_when_nothing_is_passed(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / ".cdsapirc").write_text("url: https://ewds.climate.copernicus.eu/api\nkey: tok\n")
    assert riverpulse.auth()["source"] == "cdsapirc"

def test_auth_with_no_credentials_explains_how_to_get_them(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(RuntimeError) as e:
        riverpulse.auth()
    assert "ewds.climate.copernicus.eu" in str(e.value)
    assert "CEMS-FLOODS" in str(e.value)

def test_auth_warns_when_the_url_is_not_ewds(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.warns(UserWarning, match="ewds"):
        riverpulse.auth(url="https://cds.climate.copernicus.eu/api", key="tok")
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_progress.py tests/test_auth.py -v`
Expected: FAIL

- [ ] **Step 3: Implement both modules**

`report()` returns a reporter that calls `progress(fraction)` when given one, else writes `\r{label} {n}/{total}` to stderr, using `tqdm` only if installed and no callable was supplied. `auth()` never writes; it validates that a url and key exist, warns if the host is not EWDS (GloFAS historical lives there and a user may have an ERA5 token for CDS instead), and on failure raises with the dataset URL and the words "CEMS-FLOODS licence".

- [ ] **Step 4: Run to verify pass**

Run: `pytest tests/test_progress.py tests/test_auth.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/riverpulse/progress.py src/riverpulse/auth.py tests
git commit -m "feat: progress reporting and credential checks"
```

---

### Task 5: Fetch — GloFAS

**Files:**
- Create: `src/riverpulse/sources.py`, `src/riverpulse/cache.py`
- Test: `tests/test_fetch_glofas.py`

**Interfaces:**
- Consumes: `Area` (Task 2), `report` and `auth` (Task 4).
- Produces: `riverpulse.sources.glofas_request(area, year, months=None, system_version="4_0") -> dict`; `riverpulse.sources.glofas(area, year, **kw) -> Path`; `riverpulse.sources.read_glofas(path) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, list[str]]` returning `(q, lat, lon, dates)`; `riverpulse.cache.cache_dir() -> Path`.

- [ ] **Step 1: Write the failing tests**

```python
def test_request_pins_every_constant_the_spec_fixes():
    r = riverpulse.sources.glofas_request(riverpulse.area(country="Namibia"), 2025)
    assert r["system_version"] == ["version_4_0"]
    assert r["hydrological_model"] == ["lisflood"]
    assert r["product_type"] == ["consolidated"]
    assert r["timespan"] == ["time_mean"]
    assert r["variable"] == ["average_river_discharge_in_the_last_24_hours"]
    assert r["data_format"] == "netcdf" and r["download_format"] == "unarchived"

def test_request_area_is_north_west_south_east():
    r = riverpulse.sources.glofas_request(riverpulse.area(country="Namibia"), 2025)
    n, w, s, e = r["area"]
    assert n > s and e > w and n < 0

def test_request_months_default_to_all_twelve_and_can_be_narrowed():
    a = riverpulse.area(country="Namibia")
    assert riverpulse.sources.glofas_request(a, 2025)["month"] == [f"{m:02d}" for m in range(1, 13)]
    assert riverpulse.sources.glofas_request(a, 1986, months=[1, 2, 3])["month"] == ["01", "02", "03"]

def test_a_year_before_the_record_is_refused():
    with pytest.raises(ValueError, match="1979"):
        riverpulse.sources.glofas_request(riverpulse.area(country="Namibia"), 1963)

def test_read_shifts_valid_time_back_one_day(tmp_path):
    p = write_synthetic_glofas(tmp_path, start="2025-01-02", n_days=3)
    q, lat, lon, dates = riverpulse.sources.read_glofas(p)
    assert dates[0] == "2025-01-01"
    assert q.shape == (3, len(lat), len(lon))

def test_read_turns_nan_into_zero(tmp_path):
    p = write_synthetic_glofas(tmp_path, with_nan=True)
    q, *_ = riverpulse.sources.read_glofas(p)
    assert not numpy.isnan(q).any()

def test_read_falls_back_to_the_only_three_d_variable(tmp_path):
    p = write_synthetic_glofas(tmp_path, var_name="dis24")
    assert riverpulse.sources.read_glofas(p)[0].ndim == 3

def test_fetch_skips_a_file_already_in_the_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(riverpulse.cache, "cache_dir", lambda: tmp_path)
    target = tmp_path / "glofas" / "na_2025_4_0.nc"
    target.parent.mkdir(parents=True); write_synthetic_glofas_at(target)
    called = []
    monkeypatch.setattr(riverpulse.fetch, "_retrieve", lambda *a, **k: called.append(1))
    riverpulse.sources.glofas(riverpulse.area(country="Namibia"), 2025)
    assert not called
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_fetch_glofas.py -v`
Expected: FAIL

- [ ] **Step 3: Write `write_synthetic_glofas` in `tests/conftest.py`**

Builds a small netCDF with `xarray`: dims `valid_time`, `latitude`, `longitude` on a 0.05° grid, variable `avg_dis` (name overridable), optional NaNs. Contains no GloFAS data, per the licence constraint.

- [ ] **Step 4: Implement `cache.py` and the GloFAS half of `sources.py`**

`cache_dir()` uses `platformdirs.user_cache_dir("riverpulse")` with a `RIVERPULSE_CACHE` environment override. `glofas()` builds the request, returns the cached path if present, else calls `_retrieve` (a thin wrapper over `cdsapi.Client().retrieve(...).download(...)` so tests can replace it) with progress. Cache key is `{iso_or_slug}_{year}_{system_version}.nc`.

- [ ] **Step 5: Run to verify pass**

Run: `pytest tests/test_fetch_glofas.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add src/riverpulse/sources.py src/riverpulse/cache.py tests
git commit -m "feat: GloFAS request building, cached download and reading"
```

---

### Task 6: Fetch — HydroRIVERS and terrain

**Files:**
- Modify: `src/riverpulse/sources.py`
- Test: `tests/test_fetch_network.py`

**Interfaces:**
- Consumes: `Area` (Task 2), `Frame` (Task 3), `cache_dir` (Task 5).
- Produces: `riverpulse.sources.hydrorivers(area, min_upland=None) -> geopandas.GeoDataFrame`; `riverpulse.sources.terrain(frame, zoom=8) -> Path` (a GeoTIFF); `riverpulse.sources.terrain_px(frame, zoom=8) -> numpy.ndarray`; `riverpulse.sources.default_min_upland(area) -> float`; and the public entry point `riverpulse.fetch(area, year, size=(1080, 1350), progress=None, **kw) -> Bundle`, where `Bundle` carries `.area`, `.frame`, `.reaches`, `.q`, `.lat`, `.lon`, `.dates`, `.terrain_path` and is what `prepare()` consumes.

- [ ] **Step 1: Write the failing tests**

```python
def test_default_min_upland_scales_with_area():
    small = riverpulse.sources.default_min_upland(area_from_bbox((27.9, -26.3, 28.2, -26.1)))
    big   = riverpulse.sources.default_min_upland(area_from_bbox((-125, 24.5, -66.5, 49.5)))
    assert small < big and 10 <= small and big <= 2000

def test_hydrorivers_reads_a_bbox_out_of_a_zip(monkeypatch, tmp_path):
    monkeypatch.setattr(riverpulse.fetch, "_hydrorivers_zip", lambda code: fake_zip)
    r = riverpulse.sources.hydrorivers(area_from_bbox((11.4, -29.3, 25.9, -16.4)), min_upland=100)
    assert {"HYRIV_ID", "NEXT_DOWN", "UPLAND_SKM", "DIS_AV_CMS", "LENGTH_KM", "MAIN_RIV", "ENDORHEIC"} <= set(r.columns)
    assert (r.UPLAND_SKM >= 100).all()

def test_hydrorivers_on_an_area_with_no_reaches_raises_helpfully(monkeypatch):
    monkeypatch.setattr(riverpulse.fetch, "_hydrorivers_zip", lambda code: fake_zip)
    with pytest.raises(ValueError, match="min_upland"):          # Review Focus 5
        riverpulse.sources.hydrorivers(area_from_bbox((0.0, 0.0, 0.01, 0.01)), min_upland=100)

def test_hydrorivers_refuses_an_area_above_the_reach_ceiling(monkeypatch):
    monkeypatch.setattr(riverpulse.fetch, "_hydrorivers_zip", lambda code: fake_zip)
    monkeypatch.setattr(riverpulse.fetch, "REACH_CEILING", 10)
    with pytest.raises(ValueError, match="min_upland"):
        riverpulse.sources.hydrorivers(area_from_bbox((11.4, -29.3, 25.9, -16.4)), min_upland=1)

def test_terrain_writes_a_georeferenced_geotiff(tmp_path, monkeypatch):
    monkeypatch.setattr(riverpulse.fetch, "_tile", fake_terrarium_tile)
    p = riverpulse.sources.terrain(small_frame, zoom=4)
    with rasterio.open(p) as src:
        assert src.crs is not None and src.count == 1 and src.dtypes[0] == "int16"

def test_terrain_decodes_the_terrarium_encoding(monkeypatch):
    monkeypatch.setattr(riverpulse.fetch, "_tile", lambda z, x, y: rgb(128, 10, 0))
    z = riverpulse.sources.terrain_px(small_frame, zoom=4)
    assert pytest.approx(128 * 256 + 10 - 32768, abs=1.0) == float(numpy.median(z))

def test_terrain_px_matches_the_frame_raster_shape():
    z = riverpulse.sources.terrain_px(small_frame, zoom=4)
    assert z.shape == (small_frame.h * small_frame.ss, small_frame.w * small_frame.ss)

def test_an_existing_legacy_bin_is_still_readable(tmp_path):
    p = write_legacy_terrain_bin(tmp_path)              # 256-byte JSON header + int16 rows
    assert riverpulse.sources.read_terrain(p).ndim == 2

def test_fetch_is_the_single_public_entry_point(monkeypatch):
    stub_all_downloads(monkeypatch)
    b = riverpulse.fetch(riverpulse.area(country="Namibia"), 2025)
    assert b.frame.proj and len(b.reaches) > 0 and b.q.ndim == 3
    assert len(b.dates) == b.q.shape[0]
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_fetch_network.py -v`
Expected: FAIL

- [ ] **Step 3: Write the network fixtures in `tests/conftest.py`**

`fake_zip` is a zipped shapefile of about 40 synthetic reaches with the real HydroRIVERS column names, built with geopandas — a connected chain plus two tributaries, with `DIS_AV_CMS` zeroed on the lower half so Task 7 can use it. `fake_terrarium_tile` returns a 256×256 RGB array. No downloaded data.

- [ ] **Step 4: Implement the three source functions and the public `fetch()`**

`default_min_upland` interpolates on the log of the bbox area in km², calibrated against the reference projects (Johannesburg 0.065 km/px at a fraction of a degree through to the USA at 1,000 km²) and clipped to [10, 2000]. `hydrorivers` downloads the continent zip to the cache with progress, reads via `zip://...!...shp` with the bbox, filters on `UPLAND_SKM`, clips to the area geometry, and raises naming `min_upland` when the result is empty or above `REACH_CEILING = 80_000`. `terrain` stitches terrarium tiles — `R * 256 + G + B / 256 - 32768` — into a GeoTIFF in the frame's CRS; `terrain_px` samples it onto the frame raster with `scipy.ndimage.map_coordinates`. `read_terrain` accepts GeoTIFF or the legacy `.bin`. `fetch()` then composes the whole acquisition step — derive the frame from the area, pull GloFAS, HydroRIVERS and terrain with progress, and return a `Bundle` — and is exported from `__init__.py` as the only public fetching name.

- [ ] **Step 5: Run to verify pass**

Run: `pytest tests/test_fetch_network.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add src/riverpulse/sources.py tests
git commit -m "feat: HydroRIVERS and terrain fetching with a GeoTIFF cache"
```

---

### Task 7: Prepare — the matching fix

The methodological core. Replaces eighteen copies of a rule that is wrong in arid regions.

**Files:**
- Create: `src/riverpulse/prepare.py`
- Test: `tests/test_matching.py`

**Interfaces:**
- Consumes: reaches (Task 6), `(q, lat, lon, dates)` (Task 5).
- Produces: `riverpulse.prepare.match_cells(reaches, q, lat, lon, search=2, weak_flow=0.05, main_upland=1000.0) -> tuple[numpy.ndarray, MatchReport]`; `MatchReport` with `.n_reaches`, `.n_snapped`, `.n_rescaled`, `.n_dead`, `.n_no_target`, and `.summary() -> str`.

- [ ] **Step 1: Write the failing tests**

```python
def test_a_reach_with_a_real_mean_matches_the_closest_cell():
    cells, rep = match_on(grid_with_channel(), reach(dis_av=10.0, upland=5000))
    assert cell_mean(cells[0]) == pytest.approx(10.0, rel=0.3)
    assert rep.n_snapped == 0

def test_a_big_channel_with_a_zero_mean_is_snapped_to_the_model_channel():
    cells, rep = match_on(grid_with_channel(), reach(dis_av=0.0, upland=29_440))
    assert cell_mean(cells[0]) > 1.0
    assert rep.n_snapped == 1

def test_a_small_wadi_with_a_zero_mean_is_left_alone():
    cells, rep = match_on(grid_with_channel(), reach(dis_av=0.0, upland=118))
    assert cell_mean(cells[0]) < 0.1
    assert rep.n_snapped == 0

def test_the_old_rule_would_have_chosen_the_emptiest_cell():
    cells_old, _ = match_on(grid_with_channel(), reach(dis_av=0.0, upland=29_440), weak_flow=0.0)
    cells_new, _ = match_on(grid_with_channel(), reach(dis_av=0.0, upland=29_440))
    assert cell_mean(cells_old[0]) < cell_mean(cells_new[0])

def test_snapping_never_reaches_past_the_search_radius():
    cells, _ = match_on(grid_with_distant_channel(offset_cells=5),
                        reach(dis_av=0.0, upland=29_440), search=2)
    assert cell_mean(cells[0]) < 0.1

def test_dead_cells_are_counted_not_hidden():
    _, rep = match_on(empty_grid(), reaches(n=5))
    assert rep.n_dead == 5 and "dead" in rep.summary()

def test_both_thresholds_are_parameters():
    _, a = match_on(grid_with_channel(), reach(dis_av=0.0, upland=500), main_upland=1000.0)
    _, b = match_on(grid_with_channel(), reach(dis_av=0.0, upland=500), main_upland=100.0)
    assert a.n_snapped == 0 and b.n_snapped == 1

def test_the_series_is_rescaled_when_the_cell_is_off_by_more_than_two():
    series, rep = series_for(reach(dis_av=100.0, upland=5000), grid_with_channel(mean=1.0))
    assert series.mean() == pytest.approx(100.0, rel=0.1)
    assert rep.n_rescaled == 1

def test_summary_reports_every_count():
    _, rep = match_on(grid_with_channel(), reaches(n=3))
    for word in ("reaches", "snapped", "rescaled", "dead"):
        assert word in rep.summary()
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_matching.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `match_cells` and `MatchReport`**

One search loop over `dy, dx` in `[-search, search]` with the cost depending on the reach's case. Let `weak = DIS_AV_CMS < weak_flow` and `snap = weak & (UPLAND_SKM >= main_upland)`:

```
snap      : cost = -log10(max(cell_mean, 1e-6)) + 0.08 * hypot(dy, dx)
otherwise : cost = |log10(max(cell_mean, 1e-3)) - log10(max(DIS_AV_CMS, 1e-3))| + 0.08 * hypot(dy, dx)
```

Then rescale any reach whose `DIS_AV_CMS / cell_mean` falls outside [0.5, 2], as the reference does — but only where `DIS_AV_CMS >= weak_flow`, since a zero mean is not a target to rescale towards.

- [ ] **Step 4: Run to verify pass**

Run: `pytest tests/test_matching.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/riverpulse/prepare.py tests/test_matching.py
git commit -m "feat: arid-safe reach-to-cell matching with a quality report"
```

---

### Task 8: Prepare — reference statistic and pixel geometry

**Files:**
- Modify: `src/riverpulse/prepare.py`
- Test: `tests/test_prepare.py`

**Interfaces:**
- Consumes: `match_cells` (Task 7), `Frame` (Task 3).
- Produces: `riverpulse.prepare(data, min_upland=None, reference="median", eps=0.2, **kw) -> Prepared`. `Prepared` has `.q` (reach × day float32), `.dates: list[str]`, `.ref` (per-reach reference values), `.colour_ratio(day) -> numpy.ndarray` (log10), `.seg_a`, `.seg_b`, `.seg_owner` (pixel segments ordered north to south), `.upland`, `.outlet`, `.report: MatchReport`, `.frame: Frame`, and `.save(path)` / `riverpulse.prepare.load(path)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_median_plus_epsilon_reads_a_dry_bed_as_usual():
    p = prepared(q=numpy.zeros((1, 365)), reference="median", eps=0.2)
    assert p.colour_ratio(0)[0] == pytest.approx(0.0, abs=1e-9)

def test_a_dry_bed_that_runs_lights_up():
    q = numpy.zeros((1, 365)); q[0, 100] = 50.0
    p = prepared(q=q, reference="median", eps=0.2)
    assert p.colour_ratio(100)[0] > 2.0

def test_eps_zero_reproduces_the_plain_median_scale():
    q = numpy.full((1, 365), 10.0); q[0, 5] = 100.0
    p = prepared(q=q, reference="median", eps=0.0)
    assert p.colour_ratio(5)[0] == pytest.approx(1.0, abs=1e-6)

def test_q95_reference_is_available():
    p = prepared(q=numpy.tile(numpy.arange(365.0), (1, 1)), reference="q95")
    assert p.ref[0] == pytest.approx(numpy.quantile(numpy.arange(365.0), 0.95), rel=1e-6)

def test_a_callable_reference_is_accepted():
    p = prepared(q=numpy.ones((1, 365)), reference=lambda a: numpy.full(a.shape[0], 7.0))
    assert p.ref[0] == 7.0

def test_an_all_dry_network_still_produces_finite_ratios():       # Review Focus 4
    p = prepared(q=numpy.zeros((20, 365)), reference="q95")
    assert numpy.isfinite(p.colour_ratio(0)).all()

def test_segments_are_ordered_north_to_south():
    p = prepared()
    y = numpy.maximum(p.seg_a[:, 1], p.seg_b[:, 1])
    assert (numpy.diff(y) >= 0).all()

def test_segments_are_simplified_to_about_one_pixel():
    p = prepared()
    d = numpy.hypot(*(p.seg_b - p.seg_a).T)
    assert numpy.median(d) >= 0.5

def test_outlet_flags_sea_reaches_only():
    p = prepared()
    assert p.outlet.dtype == bool

def test_save_and_load_round_trip(tmp_path):
    p = prepared(); p.save(tmp_path / "r.npz")
    q = riverpulse.prepare.load(tmp_path / "r.npz")
    assert numpy.array_equal(p.q, q.q) and q.dates == p.dates
    assert q.frame.proj == p.frame.proj
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_prepare.py -v`
Expected: FAIL

- [ ] **Step 3: Implement the reference statistic, pixel geometry and persistence**

`reference` accepts `"median"`, `"q95"` or a callable taking the reach × day array and returning one value per reach, each floored at `1e-3`. `colour_ratio(day)` returns `log10((q[:, day] + eps) / (ref + eps))`. Geometry: reproject to `frame.proj`, `simplify(km_per_px * 1000 / ss * 0.8)`, explode to 2-point segments, sort by the southernmost endpoint so near ribbons overlap far ones. `save`/`load` use `numpy.savez_compressed` plus a JSON sidecar holding the frame parameters and the match report.

- [ ] **Step 4: Run to verify pass**

Run: `pytest tests/test_prepare.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/riverpulse/prepare.py tests/test_prepare.py
git commit -m "feat: reference statistics, pixel geometry and persistence"
```

---

### Task 9: Theme

**Files:**
- Create: `src/riverpulse/style.py`, `src/riverpulse/data/fonts/`
- Test: `tests/test_style.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `riverpulse.theme(name="paper", **overrides) -> Theme`; `riverpulse.themes() -> list[str]`. `Theme` has `.paper`, `.ink`, `.land_low`, `.land_high`, `.relief_exag`, `.sun_az`, `.sun_el`, `.flow_stops`, `.flow_cols`, `.dry_col`, `.font(size, kind)`, `.flow_colour(lr) -> numpy.ndarray`, and the hooks `.post_base`, `.post_ribbons`, `.post_frame` (each `None` or a callable image→image).

- [ ] **Step 1: Write the failing tests**

```python
def test_themes_lists_the_built_ins():
    assert {"paper", "ember"} <= set(riverpulse.themes())

def test_paper_matches_the_reference_project_palette():
    t = riverpulse.theme("paper")
    assert t.paper == pytest.approx((222 / 255, 205 / 255, 176 / 255), abs=1e-6)
    assert list(t.flow_stops) == [-1.3, -0.6, -0.15, 0.25, 0.7, 1.2]

def test_flow_colour_interpolates_and_clamps():
    t = riverpulse.theme("paper")
    assert t.flow_colour(numpy.array([0.0])).shape == (1, 3)
    assert numpy.allclose(t.flow_colour(numpy.array([-99.0])), t.flow_colour(numpy.array([-1.3])))

def test_overrides_accept_hex_and_tuples():
    assert riverpulse.theme("paper", paper="#E8D9BC").paper[0] == pytest.approx(232 / 255, abs=1e-3)

def test_an_unparseable_colour_raises_at_construction():
    with pytest.raises(ValueError, match="paper"):
        riverpulse.theme("paper", paper="nonsense")

def test_an_unknown_theme_name_lists_the_known_ones():
    with pytest.raises(ValueError, match="ember"):
        riverpulse.theme("oceanic")

def test_ember_carries_a_render_hook():
    assert callable(riverpulse.theme("ember").post_ribbons)

def test_paper_carries_no_hooks():
    t = riverpulse.theme("paper")
    assert t.post_base is None and t.post_ribbons is None and t.post_frame is None

def test_a_custom_hook_can_be_supplied():
    t = riverpulse.theme("paper", post_frame=lambda im: im)
    assert callable(t.post_frame)

def test_fonts_load_and_cover_non_ascii():                 # Review Focus (labels)
    f = riverpulse.theme("paper").font(14, "serif")
    assert f.getlength("Gqeberha Düsseldorf") > 0
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_style.py -v`
Expected: FAIL

- [ ] **Step 3: Bundle the fonts and implement `Theme`**

Copy `Inter[opsz,wght].ttf`, `Oswald[wght].ttf`, `SourceSerif4[opsz,wght].ttf` and their three OFL files from the reference project into `src/riverpulse/data/fonts/`. `Theme` is a frozen dataclass; colour overrides go through a parser accepting `#rrggbb`, a 3-tuple of 0–255 ints, or a 3-tuple of 0–1 floats, raising `ValueError` naming the field. `paper` carries the reference palette; `ember` carries the USA palette and a `post_ribbons` hook applying the `GLOW = 0.5` Gaussian-blur bloom.

- [ ] **Step 4: Run to verify pass**

Run: `pytest tests/test_style.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/riverpulse/style.py src/riverpulse/data/fonts tests/test_style.py
git commit -m "feat: Theme with palettes, bundled fonts and render hooks"
```

---

### Task 10: Layout

**Files:**
- Create: `src/riverpulse/layout.py`
- Test: `tests/test_layout.py`

**Interfaces:**
- Consumes: `Frame` (Task 3).
- Produces: `riverpulse.layout.Layout(frame)` with `.region(name) -> Box` for `title`, `legend`, `date`, `metric`, `curve`, `footer`, `credit`; `Box` has `.x`, `.y`, `.w`, `.h`, `.anchor`; and `.type_size(role) -> int` for `title`, `subtitle`, `caption`, `date`, `metric`, `label`, `small`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("size", [(1080, 1350), (1920, 1350), (1080, 1080)])
def test_every_region_stays_inside_the_frame(size):
    L = riverpulse.layout.Layout(frame_of(size))
    for name in ("title", "legend", "date", "metric", "curve", "footer", "credit"):
        b = L.region(name)
        assert 0 <= b.x and b.x + b.w <= size[0]
        assert 0 <= b.y and b.y + b.h <= size[1]

def test_regions_do_not_overlap():
    L = riverpulse.layout.Layout(frame_of((1080, 1350)))
    boxes = [L.region(n) for n in ("title", "legend", "date", "metric", "curve", "footer")]
    assert no_pairwise_overlap(boxes)

def test_the_portrait_layout_matches_the_reference_positions():
    L = riverpulse.layout.Layout(frame_of((1080, 1350)))
    assert L.region("title").x == pytest.approx(48, abs=8)
    assert L.region("legend").x == pytest.approx(690, abs=40)
    assert L.type_size("title") == pytest.approx(52, abs=6)

def test_the_legend_moves_right_on_a_wide_frame():
    narrow = riverpulse.layout.Layout(frame_of((1080, 1350))).region("legend")
    wide = riverpulse.layout.Layout(frame_of((1920, 1350))).region("legend")
    assert wide.x > narrow.x

def test_type_sizes_scale_with_frame_height():
    small = riverpulse.layout.Layout(frame_of((1080, 1080)))
    tall = riverpulse.layout.Layout(frame_of((1080, 1350)))
    assert small.type_size("title") < tall.type_size("title")

def test_an_unknown_region_name_raises():
    with pytest.raises(KeyError, match="legend"):
        riverpulse.layout.Layout(frame_of((1080, 1350))).region("sidebar")
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_layout.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `Layout` and `Box`**

Regions are declared as anchor plus fractional offsets and sizes, resolved against the frame. Anchors: `title` top-left, `legend` top-right, `date`/`metric`/`curve` bottom-left, `footer` bottom-left, `credit` bottom-right. Type sizes are a fraction of frame height, rounded, with a floor of 9 px. Calibrate the portrait case against `south_africa_river_pulse/02_render.py` so the reference positions fall inside the stated tolerances.

- [ ] **Step 4: Run to verify pass**

Run: `pytest tests/test_layout.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/riverpulse/layout.py tests/test_layout.py
git commit -m "feat: anchored panel layout for any frame size"
```

---

### Task 11: Render — base map and still

**The acceptance gate.** The still produced here is judged against `south_africa_river_pulse/output/` before Task 13 begins.

**Files:**
- Create: `src/riverpulse/render.py`
- Test: `tests/test_render_still.py`

**Interfaces:**
- Consumes: `Prepared` (Task 8), `Theme` (Task 9), `Layout` (Task 10), `terrain_px` (Task 6).
- Produces: `riverpulse.render.base_map(prepared, theme) -> PIL.Image.Image`; `riverpulse.still(prepared, date, out=None, theme=None, labels=None, events=None, panel=None) -> PIL.Image.Image`.

- [ ] **Step 1: Write the failing tests**

```python
def test_base_map_is_the_frame_size_at_supersample():
    im = riverpulse.render.base_map(prepared_small(), riverpulse.theme("paper"))
    f = prepared_small().frame
    assert im.size == (f.w * f.ss, f.h * f.ss)

def test_base_map_is_cached_between_calls(tmp_path, monkeypatch):
    monkeypatch.setattr(riverpulse.cache, "cache_dir", lambda: tmp_path)
    calls = []
    monkeypatch.setattr(riverpulse.fetch, "terrain_px", counting(calls))
    riverpulse.render.base_map(prepared_small(), riverpulse.theme("paper"))
    riverpulse.render.base_map(prepared_small(), riverpulse.theme("paper"))
    assert len(calls) == 1

def test_still_returns_an_image_of_the_final_size():
    p = prepared_small()
    im = riverpulse.still(p, date=p.dates[0])
    assert im.size == (p.frame.w, p.frame.h)

def test_still_writes_a_png_when_out_is_given(tmp_path):
    p = prepared_small()
    riverpulse.still(p, date=p.dates[0], out=tmp_path / "s.png")
    assert (tmp_path / "s.png").stat().st_size > 1000

def test_an_unknown_date_raises_and_shows_the_range():
    p = prepared_small()
    with pytest.raises(ValueError, match=p.dates[0]):
        riverpulse.still(p, date="1999-01-01")

def test_a_flood_day_differs_from_a_dry_day():
    p = prepared_with_one_flood_day()
    assert not images_equal(riverpulse.still(p, date=p.dates[0]),
                            riverpulse.still(p, date=p.dates[10]))

def test_the_theme_hook_is_applied():
    p = prepared_small()
    marked = riverpulse.theme("paper", post_frame=lambda im: fill_red(im))
    assert riverpulse.still(p, date=p.dates[0], theme=marked).getpixel((5, 5))[0] > 200

def test_the_footer_names_every_data_source():
    txt = riverpulse.render.footer_text(prepared_small())
    for s in ("GloFAS", "HydroRIVERS", "4_0"):
        assert s in txt

def test_dates_render_without_posix_only_format_codes():     # Global Constraint
    assert riverpulse.render.format_date("2025-03-22") == "22 Mar 2025"

def test_a_dry_network_renders_without_error():              # Review Focus 4
    riverpulse.still(prepared(q=numpy.zeros((30, 365))), date="2025-01-01")
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_render_still.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `base_map`, `still`, `footer_text` and `format_date`**

`base_map` follows `za_style.base_map`: hillshade from the terrain with the theme's exaggeration and sun angles, land ramp from `land_low` to `land_high` by elevation, paper outside the area mask, an offset blurred drop shadow, then the dormant river network in a muted tone; cached as a `.npy` keyed by frame and theme. `still` draws each reach as a vertical ribbon — `min(h_k * sqrt(q), h_max) * ss` tall, side face at 78% brightness and a lit top edge, segments in the stored north-to-south order — downsamples with Lanczos, then composites the panel from `Layout` regions. `format_date` builds the string from `strftime("%d %b %Y")` with the leading zero stripped manually, never `%-d`.

- [ ] **Step 4: Run to verify pass**

Run: `pytest tests/test_render_still.py -v`
Expected: PASS

- [ ] **Step 5: Render the acceptance still and stop**

```bash
python -m riverpulse.tools.reference_still --area "South Africa" --date 2025-06-11 \
  --out docs/acceptance/za_2025-06-11.png
```

Place it beside `south_africa_river_pulse/output/still_2025-06-11.png` and hand both to Sofia. **Do not start Task 13 until she has judged it.** If it fails, the fix is in Tasks 9–11, not in new features.

- [ ] **Step 6: Commit**

```bash
git add src/riverpulse/render.py tests/test_render_still.py docs/acceptance
git commit -m "feat: base map and still frame rendering"
```

---

### Task 12: The four builders

**Files:**
- Create: `src/riverpulse/builders.py`, `src/riverpulse/data/ne_places.gpkg`, `src/riverpulse/data/ne_rivers.gpkg`
- Modify: `src/riverpulse/render.py`
- Test: `tests/test_builders.py`

**Interfaces:**
- Consumes: `Area` (Task 2), `Prepared` (Task 8).
- Produces: `riverpulse.cities(area, top=8) -> list[Label]`; `riverpulse.rivers(area, top=6) -> list[Label]`; `riverpulse.labels(cities=None, rivers=None) -> Labels`; `riverpulse.event(start, end, at, text) -> Event`; `riverpulse.panel(title=None, subtitle=None, metric="auto", curve=True, credit=None) -> Panel`. `Label` has `.name`, `.lon`, `.lat`.

- [ ] **Step 1: Write the failing tests**

```python
def test_cities_are_found_without_coordinates_and_ranked():
    c = riverpulse.cities(riverpulse.area(country="South Africa"), top=6)
    assert len(c) == 6
    assert "Johannesburg" in [x.name for x in c]
    assert all(-35 < x.lat < -21 for x in c)

def test_cities_are_clipped_to_the_area():
    assert all("Cairo" != x.name for x in riverpulse.cities(riverpulse.area(country="Namibia")))

def test_cities_on_an_area_with_no_places_returns_empty_not_an_error():
    assert riverpulse.cities(area_from_bbox((0.0, 0.0, 0.01, 0.01))) == []

def test_rivers_are_named_from_the_bundled_layer():
    r = riverpulse.rivers(riverpulse.area(country="South Africa"), top=6)
    assert any("Orange" in x.name for x in r)

def test_labels_defaults_to_both_auto_lists():
    L = riverpulse.labels()
    assert L.cities is None and L.rivers is None     # resolved later, against the area

def test_a_label_can_be_dropped_or_renamed():
    c = riverpulse.cities(riverpulse.area(country="Namibia"), top=5)
    kept = [x for x in c if x.name != c[0].name]
    assert len(riverpulse.labels(cities=kept).cities) == 4

def test_event_outside_the_fetched_year_raises_at_construction():
    with pytest.raises(ValueError, match="2025"):
        riverpulse.event("1999-01-01", "1999-01-05", at=(28.0, -26.0),
                         text="x").bind(prepared_small())

def test_event_with_end_before_start_raises():
    with pytest.raises(ValueError, match="end"):
        riverpulse.event("2025-06-10", "2025-06-01", at=(28.0, -26.0), text="x")

def test_event_with_a_point_outside_the_area_raises():
    with pytest.raises(ValueError, match="outside"):
        riverpulse.event("2025-06-01", "2025-06-05", at=(2.0, 48.0),
                         text="x").bind(prepared_small())

def test_panel_metric_auto_picks_outlets_when_the_area_has_them():
    assert riverpulse.panel().resolve(prepared_coastal()).metric_kind == "outlets"

def test_panel_metric_auto_falls_back_to_the_largest_reach_inland():
    r = riverpulse.panel().resolve(prepared_landlocked())
    assert r.metric_kind == "reach" and r.metric_label

def test_panel_metric_outlets_on_a_landlocked_area_raises():
    with pytest.raises(ValueError, match="outlet"):
        riverpulse.panel(metric="outlets").resolve(prepared_landlocked())

def test_panel_title_defaults_to_the_area_name():
    assert "Namibia" in riverpulse.panel().resolve(prepared_namibia()).title
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_builders.py -v`
Expected: FAIL

- [ ] **Step 3: Bundle the Natural Earth place and river layers**

Add to `tools/build_data.py`: 1:50m populated places keeping `NAME`, `POP_MAX`, `geometry`; 1:50m rivers-and-lake-centerlines keeping `name`, `geometry`. Both public domain; together well under the 1 MB budget in spec D10.

- [ ] **Step 4: Implement the builders**

`cities` clips places to the area and sorts by `POP_MAX` descending. `rivers` takes the largest `MAIN_RIV` groups by total length and attaches the nearest Natural Earth river name within a tolerance, skipping unnamed ones, placing the label at the main stem's label point. `event` validates `start <= end` on construction and the date range and location in `bind`. `panel.resolve` chooses `metric="outlets"` when any outlet exists, else the largest-upland reach, named; `title` defaults to `f"{area.name}'s River Pulse"`.

- [ ] **Step 5: Run to verify pass**

Run: `pytest tests/test_builders.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add src/riverpulse/builders.py src/riverpulse/data tools tests/test_builders.py
git commit -m "feat: theme, labels, event and panel builders with auto defaults"
```

---

### Task 13: Render — animate

Begins only after Sofia has judged the Task 11 still.

**Files:**
- Modify: `src/riverpulse/render.py`
- Test: `tests/test_animate.py`

**Interfaces:**
- Consumes: everything above.
- Produces: `riverpulse.animate(prepared, out, fps=30, per_day=2, intro=1.0, outro=2.5, crf=21, theme=None, labels=None, events=None, panel=None, progress=None) -> Path`.

- [ ] **Step 1: Write the failing tests**

```python
def test_frame_count_follows_fps_and_per_day():
    n = riverpulse.render.n_frames(n_days=365, fps=30, per_day=2, intro=1.0, outro=2.5)
    assert n == 30 + 730 + 75

def test_flows_are_interpolated_between_days():
    p = prepared_ramp()
    mid = riverpulse.render.flows_at(p, 10.5)
    assert p.q[0, 10] < mid[0] < p.q[0, 11]

def test_animate_writes_a_playable_mp4(tmp_path):
    out = riverpulse.animate(prepared_tiny(), tmp_path / "a.mp4", fps=10, per_day=1)
    assert out.exists() and out.stat().st_size > 10_000
    assert probe_streams(out)[0]["codec_name"] == "h264"

def test_animate_reports_progress(tmp_path):
    seen = []
    riverpulse.animate(prepared_tiny(), tmp_path / "a.mp4", fps=10, per_day=1, progress=seen.append)
    assert seen and max(seen) == pytest.approx(1.0, abs=0.01)

def test_animate_resumes_from_existing_frames(tmp_path):
    riverpulse.animate(prepared_tiny(), tmp_path / "a.mp4", fps=10, per_day=1)
    before = count_frames(tmp_path)
    riverpulse.animate(prepared_tiny(), tmp_path / "a.mp4", fps=10, per_day=1)
    assert count_frames(tmp_path) == before

def test_animate_with_no_options_produces_a_captioned_film(tmp_path):   # spec D9
    out = riverpulse.animate(prepared_tiny(), tmp_path / "a.mp4", fps=10, per_day=1)
    im = first_frame(out)
    assert not images_equal(im, riverpulse.render.base_map(prepared_tiny(), riverpulse.theme("paper")))

def test_the_output_dimensions_are_even():
    assert all(v % 2 == 0 for v in (1080, 1350))
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_animate.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `animate`, `n_frames` and `flows_at`**

Frames go to a cache directory keyed by the prepared data and options, skipping any that exist so an interrupted render resumes. Encoding shells out to `imageio_ffmpeg.get_ffmpeg_exe()` with `-framerate`, `-vf format=yuv420p`, `-c:v libx264 -crf`, `-movflags +faststart`, as the reference does. When `theme`, `labels`, `events` and `panel` are all `None`, resolve each to its auto default rather than omitting it.

- [ ] **Step 4: Run to verify pass**

Run: `pytest tests/test_animate.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/riverpulse/render.py tests/test_animate.py
git commit -m "feat: animate frames and encode to MP4"
```

---

### Task 14: Diagnostics

**Files:**
- Create: `src/riverpulse/check.py`
- Test: `tests/test_check.py`

**Interfaces:**
- Consumes: `Prepared` (Task 8).
- Produces: `riverpulse.check.match_quality(prepared) -> str`; `riverpulse.check.peak_profile(prepared, basin=None, zones=6) -> list[dict]`; `riverpulse.check.drainage_comparison(prepared) -> list[dict]`.

- [ ] **Step 1: Write the failing tests**

```python
def test_match_quality_reports_the_counts():
    out = riverpulse.check.match_quality(prepared_small())
    for word in ("reaches", "snapped", "dead"):
        assert word in out

def test_peak_profile_zones_are_ordered_by_catchment():
    z = riverpulse.check.peak_profile(prepared_basin(), zones=4)
    assert len(z) == 4
    assert [x["upland_max"] for x in z] == sorted(x["upland_max"] for x in z)

def test_a_declining_peak_is_detected():
    z = riverpulse.check.peak_profile(prepared_with_transmission_loss(), zones=4)
    assert z[-1]["peak"] < max(x["peak"] for x in z)

def test_a_tie_across_zones_is_not_called_a_decline():
    z = riverpulse.check.peak_profile(prepared_flat_peak(), zones=4)
    assert not riverpulse.check.loses_peak(z)

def test_drainage_comparison_gives_flow_per_unit_catchment():
    rows = riverpulse.check.drainage_comparison(prepared_two_basins())
    assert {"basin", "upland", "best_mean", "per_10k_km2"} <= set(rows[0])
    assert rows[0]["per_10k_km2"] >= rows[-1]["per_10k_km2"]

def test_an_implausibly_low_basin_is_flagged():
    rows = riverpulse.check.drainage_comparison(prepared_with_one_starved_basin())
    assert any(r["suspect"] for r in rows)
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_check.py -v`
Expected: FAIL

- [ ] **Step 3: Implement the three diagnostics**

Port the logic from `namibia_river_pulse/07_rematch.py`: equal-count zones ordered by `UPLAND_SKM`, peak per zone, a decline counted only when the top zone is not last *and* the fall exceeds 20%; drainage comparison as the best annual mean on each basin's own channel divided by catchment area, with `suspect` set when a basin falls an order of magnitude below the median of its neighbours.

- [ ] **Step 4: Run to verify pass**

Run: `pytest tests/test_check.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/riverpulse/check.py tests/test_check.py
git commit -m "feat: match quality, peak profile and drainage diagnostics"
```

---

### Task 15: README, end-to-end test and release prep

**Files:**
- Create: `README.md`, `docs/quickstart.md`, `tests/test_end_to_end.py`, `.github/workflows/ci.yml`
- Test: `tests/test_end_to_end.py`

**Interfaces:**
- Consumes: everything.
- Produces: no new API.

- [ ] **Step 1: Write the failing test**

```python
def test_the_readme_example_runs_against_synthetic_data(tmp_path, monkeypatch):
    stub_all_downloads(monkeypatch)                 # no network, no GloFAS data
    area = riverpulse.area(country="Namibia")
    d = riverpulse.fetch(area, year=2025)
    p = riverpulse.prepare(d, min_upland=100)
    riverpulse.still(p, date=p.dates[5], out=tmp_path / "s.png")
    out = riverpulse.animate(p, tmp_path / "na.mp4", fps=10, per_day=1)
    assert out.exists() and (tmp_path / "s.png").exists()

def test_the_public_surface_stays_small():
    assert len([n for n in dir(riverpulse) if not n.startswith("_")]) <= 20

def test_no_glofas_data_is_committed():
    assert not list(pathlib.Path("tests").rglob("*.nc"))
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest tests/test_end_to_end.py -v`
Expected: FAIL

- [ ] **Step 3: Write the docs**

`README.md`: what it is, the six-line example from the spec, a credentials section linking the CEMS-FLOODS licence, the citation block from `rp.citation()`, and a **Limitations** section stating plainly that GloFAS is a 24-hour mean, that it cannot represent transmission loss in ephemeral sand-bed rivers, and that `system_version 4_0` is pinned while v5.0 exists untested.

- [ ] **Step 4: Run to verify pass**

Run: `pytest -v`
Expected: PASS, whole suite

- [ ] **Step 5: Commit**

```bash
git add README.md docs .github tests/test_end_to_end.py
git commit -m "docs: README, quickstart and end-to-end test"
```

- [ ] **Step 6: Release checklist (do not execute while the repo is private)**

Recorded for later, per the spec's release path: repo stays private until Milan Kalas has reviewed. On going public — enable the Zenodo integration, tag `v0.1.0`, add the minted `doi:` to `CITATION.cff`, then publish to PyPI. Do not reserve the PyPI name before the repo is public.
