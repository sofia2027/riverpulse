# riverpulse — design

**Date:** 2026-12-08
**Author:** Sofia Lazar
**Status:** approved 2026-12-08 (D2 acceptance test revised 2026-12-08 after measurement)

## Intent and why

Sofia has built the same GloFAS river-pulse animation eighteen times by hand, one project per area:
South Africa, Namibia, Germany, the USA, Saudi Arabia, Israel, France, the DRC, the Mississippi,
Gauteng, Johannesburg, Mpumalanga and more. Every project contains its own copy of the same
pipeline with a handful of constants changed. The reach-to-cell matching cost function appears in
eighteen separate files. Fifteen `*_common.py` modules of 2.4–3.4 KB each differ only in projection
parameters, map window, docstring, and whether the boundary file is `countries.gpkg` or `states.gpkg`.

`riverpulse` makes that one installable package, so that someone who is not Sofia can produce the
same film for their own country or basin:

```python
import riverpulse as rp

rp.auth()                                       # checks CDS/EWDS credentials, once
area = rp.area(country="Namibia")               # or rp.area(file="my_basin.geojson")

d = rp.fetch(area, year=2025)                   # GloFAS + HydroRIVERS + terrain, cached
d = rp.prepare(d, min_upland=100)               # reach-to-cell matching, arid-safe

rp.still(d, date="2025-03-22", out="check.png") # judge one frame before committing
rp.animate(d, "namibia.mp4", fps=30)
```

Two things make this worth publishing rather than keeping as scripts. Nothing in any language
attaches GloFAS discharge to a river network as a reusable library — the download is already solved
(`cdsapi` in Python, `ecmwfr` in R), the reach-level step is not. And the arid-region matching fix
found in December 2026 is a real methodological correction currently sitting in eighteen copies of
broken code.

## Goals

1. `pip install riverpulse`, supply CDS credentials, choose a country **or hand over a shapefile /
   GeoJSON / GeoPackage**, and get an MP4 — with no hand-tuning of projection, frame or ribbon
   constants.
2. Output quality indistinguishable from Sofia's hand-built films. **Benchmark: the South Africa
   river pulse.** This is the measure of success, not feature count.
3. Correct discharge in arid and ephemeral-river regions by default, not behind a flag.
4. Honest about what GloFAS can and cannot show, in the documentation and in the rendered credits.
5. One dependency replacing eighteen copies of the pipeline, so a fix lands everywhere at once.

## Non-goals for v1

- **The waves and 3D work.** `south_africa_orange_waves`, `mississippi_waves`,
  `bu_coastal_flood_waves`, `04_orange_drop.py` and `drop_mascot.py` are a different visual idea and
  become a second package built on this one's data layer. Deferred by agreement, not forgotten — the
  data layer is designed so that package can depend on it. The Orange River film is therefore **not**
  a benchmark for this package.
- An R interface. Decided against: the GloFAS community is Python (`cdsapi` is the official client,
  every Copernicus CEMS/C3S training notebook is Python) and the render quality already exists in
  Python. A Shiny front-end calling this package through `reticulate` stays available later, because
  there Sofia controls the deployment environment.
- GloFAS forecast, reforecast and seasonal products. v1 is the historical reanalysis
  (`cems-glofas-historical`, consolidated, `system_version 4_0`).
- Multi-year and arbitrary date ranges (see Decisions, D5).
- A web or desktop UI. No CRAN or conda-forge. GitHub plus PyPI.

## Anti-goals

Things that would make this a failure even if every function works:

- **Output that looks templated.** Sofia has rejected two previous rounds of generated work for
  looking machine-made, correctly. A package that produces competent, generic maps has failed.
- **Silently wrong data in arid regions.** Shipping the current matching rule as a library would
  propagate the bug to every user. Worse than not shipping.
- Requiring users to compute `PROJ`, `KM_PER_PX`, `MAP_CX`, `MAP_CY`, `H_K` or `H_MAX` by hand.
  That is the thing being automated; if any of it leaks into the public API the package has failed.
- Handling passwords or tokens in our own code.

## Constraints

| Constraint                                                     | Consequence                                                                                                                                    |
| -------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| GloFAS reanalysis starts 1979                                  | `fetch()` must refuse pre-1979 with a clear message, not return empty data                                                                     |
| Values are 24-hour means ending 00 UTC                         | `valid_time` is dated a day late and must be shifted back one day; instantaneous gauge peaks can never be reproduced, and the docs must say so |
| GloFAS 4.0 has no channel-bed infiltration (5.0 adds it)       | It cannot show transmission loss. Confirmed Dec 2026: 0 of 7 Namibian ephemeral rivers show a declining flood peak. Document, don't hide       |
| HydroRIVERS is ~108 MB per continent                           | Cached download with progress and a clear first-run message                                                                                    |
| Windows / PowerShell is the primary environment                | No POSIX-only `strftime` — `%-d` crashes on Windows and is a live bug in the reference code; all paths via `pathlib`                           |
| EWDS needs an ECMWF account and CEMS-FLOODS licence acceptance | Cannot be automated; `auth()` links the licence page                                                                                           |
| Rendering loops per segment in PIL                             | Acceptable at ~38,000 reaches; it is the known hot path and sets the size ceiling (D6)                                                         |

## Approaches considered

**1. An R package.** Sofia's first instinct, since the audience was "someone else who downloads it
in R". Verified viable: `ecmwfr` v2.0.4 covers EWDS, `elevatr` fetches the same AWS terrain tiles
that `05_download_hires.py` stitches by hand, `av` bundles FFmpeg so users need nothing installed,
`rnaturalearth` supplies boundaries. *Rejected* because the renderer would be rewritten on a slower
drawing stack, betting the one thing that can sink the project — the look — on the riskiest rewrite.

**2. An R package wrapping the Python via `reticulate`.** Fastest to build, pixel-identical output.
*Rejected* because every user would need Python, geopandas and xarray installed, defeating
"download it in R and start using it".

**3. A Python package extracted and generalised from the existing projects.** *Chosen.* The
renderer, matching and styling exist and are proven across eighteen areas, so the work is extraction
and generalisation rather than invention; the geospatial stack is the one the pipeline is already
built on; and it puts the package where the GloFAS community already is.

**Within approach 3: staged, not complete.** `still()` is built and judged first against the South
Africa film, before any animation machinery exists. If the look fails it fails in a day instead of
three weeks. Chosen for that reason specifically, given the two previous rejections.

## Reference implementations

| Role | Source |
|---|---|
| Canonical pipeline and **quality benchmark** | `south_africa_river_pulse/` — `za_common.py`, `za_style.py`, `01_prepare.py`, `02_render.py` (1,035 lines) |
| Arid test case | `namibia_river_pulse/` plus the Dec 2026 diagnostics `04_check_floods.py`, `06_check_ugab_kuiseb.py`, `07_rematch.py` |
| Theme carrying render behaviour | `usa_river_pulse/02_render.py` — bloom pass (`GLOW = 0.5`, Gaussian blur) and inverted colour semantics |
| Non-country areas and wide aspect | `usa_river_pulse/` (states, 1920×1350) and `mississippi_waves/` (a basin) |
| Square aspect | `saudi_wadi_pulse/` (1080×1080) |

**Note on the Algeria scripts.** Earlier drafts of this document cited `dz_style.py` as evidence for
a q95 colour basis and a flag-derived palette. Those scripts exist only in the assistant's workspace
and were never committed to Sofia's machine. They are not a reference implementation and the claims
drawn from them have been removed.

**Note on Namibia.** `namibia_river_pulse/01_prepare.py` still carries the old single-rule cost
function; the fix in `07_rematch.py` was never patched back. So the Namibia film that exists was
rendered with the bug, and a correct render **must** look different at the lower Ugab and the
Kuiseb's mouth. See D8.

## Architecture

```
riverpulse/
  auth.py        credentials check; delegates to cdsapi
  area.py        Area: country name, or user shapefile/GeoJSON/GeoPackage
  frame.py       derive projection, frame layout and ribbon scale from an Area   <- key generalisation
  layout.py      anchored panel regions, so output size is a real parameter
  fetch.py       GloFAS (cdsapi), HydroRIVERS, terrain tiles; one cache
  prepare.py     reach-to-cell matching, reference statistics, pixel polylines
  style.py       Theme: palette, fonts, relief, colour scale, optional render hooks
  render.py      base map, ribbon frames, panel, labels, encode
  check.py       diagnostics: match quality, transmission loss, drainage comparison
  data/          bundled fonts (Inter, Oswald, Source Serif 4 — all OFL) and a country index
```

### frame.py — the key generalisation

Every existing project hardcodes six constants by hand. This module derives all six.

- **Projection:** an Albers equal-area conic fitted to the area's bounding box — standard parallels
  at 1/6 and 5/6 of the latitude span, centre at the box centroid.
- **Frame:** given an output size and margin, solve for `KM_PER_PX` so the projected area fits and
  for `MAP_CX`/`MAP_CY` so it is centred.
- **Ribbon scale (`H_K`, `H_MAX`):** derived, not hardcoded — see D2.
- `to_px` / `from_px` become methods on a `Frame` object rather than module functions closing over
  globals.

**Acceptance test (revised 2026-12-08, after measurement).** An earlier version of this section
asked for all six constants to land within a few per cent of the hand-tuned originals. That was
tested against six reference projects and is wrong, so the test is split:

- **Projection parameters: equality, within 1 degree.** The rule above reproduces every reference
  project. Measured deviations, derived minus hand-tuned: South Africa +0.15 lat_0 / 0.00 lon_0,
  Namibia -0.35 / +0.15, Germany -0.05 / +0.05, USA -0.50 / +0.25, Saudi Arabia +0.25 / +0.10,
  DRC -0.05 / -0.10. Standard parallels land within 0.9 degrees in every case.
- **Frame fit and ribbon scale: properties, not equality.** These cannot be reproduced, because
  they were aesthetic choices rather than consequences. Across the same six projects the area
  occupies between 70% and 104% of the frame (South Africa 101% of width, Germany 70%, USA 104%),
  and `H_MAX / H` ranges from 2.8% (Namibia) to 7.0% (DRC). So the test is that the area fits
  inside the frame and uses 80-92% of the constraining dimension, and that the derived ribbon cap
  falls in the observed 2.5-7% band with the high quantile of discharge landing at the cap.
- **Overrides exist for anyone reproducing an existing film.** `fill=` on `frame()` and explicit
  `h_k` / `h_max` recover a specific project's framing exactly.

### prepare.py — the matching fix

The existing rule, in all eighteen copies:

```python
cost = |log10(cell_annual_mean) - log10(max(DIS_AV_CMS, 1e-3))| + 0.08 * distance
```

In arid regions HydroRIVERS reports `DIS_AV_CMS = 0.000` for real main channels — the whole lower
Ugab at 14,723, 24,488 and 29,440 km², and the Kuiseb's outlet. The floor makes the target
`log10(0.001) = -3`, so the matcher actively seeks the emptiest nearby cell. Measured on Namibia:
1,277 reaches with over 1,000 km² upstream had no usable target, and the lower Ugab and the Kuiseb's
mouth were rendered as dead channels.

The corrected rule, three cases:

```
DIS_AV_CMS >= weak_flow (0.05 m3/s)                -> match by closeness of annual mean, as before
DIS_AV_CMS <  weak_flow AND upland >= main_upland  -> snap to the LARGEST annual mean nearby,
                                        (1,000 km2)   i.e. the model's own channel
otherwise                                          -> leave alone; a small wadi really does carry
                                                      almost nothing
```

The third case matters. An earlier version snapped every weak reach and put 333 m³/s in a 118 km²
Hoarusib headwater by grabbing the main stem's hydrograph from 15 km away. Both thresholds are
parameters with those defaults.

`prepare()` reports match quality rather than hiding it: reaches on permanently dry cells, reaches
snapped, reaches rescaled.

### Reference statistic

**Default: median plus epsilon**, as `namibia_river_pulse/02_render.py` ships it —
`log10((q + EPS) / (median + EPS))` with `EPS = 0.2` m³/s. A dry bed reads as "usual" and lights up
when it runs, which keeps one scale concept across humid and arid areas so two films stay
comparable. `EPS` is a parameter; `EPS = 0` reproduces the plain South Africa scale.

A q95-plus-dry-threshold basis is available as an option (`reference="q95"`) for anyone who wants
dry channels drawn as sand rather than as water, but it is not the default and the legend states
which basis was used.

### style.py — Theme

**Default theme: `paper`** — the South Africa look generalised: warm paper, shaded relief,
median-based flow scale. Proven across eighteen areas.

A Theme carries **behaviour as well as data**, because `usa_river_pulse/02_render.py` proves it must:
that renderer adds a bloom pass and drops the country drop-shadow. So a Theme is palette, fonts,
relief parameters and colour stops, *plus* optional hooks (`post_base`, `post_ribbons`, `post_frame`)
receiving an image and returning one. This is a plugin boundary, not a config object — see D1.

Built-in themes for v1: `paper` (default) and `ember` (extracted from the USA project, proving the
hook contract works). An `ocean` theme matching Sofia's house style — dark palette, Source Serif 4
italic with Poppins — **does not exist in any project yet**; it is a later addition needing its own
design round, and is out of v1 scope.

Hemisphere- and climate-dependent caption text (the "summer rains / winter rains" line) is supplied
by the caller or the theme, never inferred.

## Public API — composable builders

`CITIES`, `RIVERS`, `EVENTS`, title, subtitle, credits, byline and the headline metric are all
hardcoded in `02_render.py`. They do **not** become keyword arguments on `animate()`: forty keyword
arguments are undiscoverable. They become four composable builder functions, each returning an
inspectable object.

```python
rp.themes()                                  # -> ['paper', 'ember']
th = rp.theme("paper")                       # or rp.theme("paper", paper="#E8D9BC")

lab = rp.labels(
    cities = rp.cities(area, top=8),         # found for you, no coordinates typed
    rivers = rp.rivers(area, top=6),
)

ev = rp.event("2025-06-08", "2025-06-24", at=(28.78, -31.59),
              text="Eastern Cape floods - 9-11 June")

rp.animate(d, "za.mp4", theme=th, labels=lab, events=[ev],
           panel=rp.panel(title="South Africa's River Pulse", metric="outlets"))
```

**All four are optional.** `rp.animate(d, "za.mp4")` alone produces a finished film (D9).

Scope rule: builders exist only for genuinely compound settings — `theme`, `labels`, `events`,
`panel`. Simple scalars (`fps`, `min_upland`, `eps`, `crf`) stay plain arguments on the call. This
keeps the public surface at roughly a dozen names.

### cities() and rivers() are the usability crux

In every one of the eighteen projects the city and river labels were typed by hand with their
coordinates. A stranger will not look up the longitude and latitude of eight Namibian towns to try
this package; that single friction is what decides whether anyone gets as far as a first render.

So `rp.cities(area, top=8)` finds them from a bundled Natural Earth populated-places set (public
domain, about 1 MB), clipped to the area and ranked by population, returning an editable list.
`rp.rivers(area, top=6)` names the largest channels from HydroRIVERS joined to Natural Earth river
names, placed at the label point of each main stem. The user accepts the defaults and drops the two
they do not want, rather than starting from an empty dict.

### Builders validate immediately

Each builder raises on construction, not during rendering: `rp.event()` with a date outside the
fetched year, `rp.theme()` with an unparseable colour, `rp.panel(metric=...)` naming a metric the
area cannot produce (sea outlets in a landlocked basin). An error that surfaces 300 frames into a
render is the kind of thing that makes people abandon a package.

## Decisions made while writing this up

These were open questions from the builder review. They are the author's calls, not agreed in
conversation, and are the first things to challenge.

**D1 — A Theme may carry render passes, not just data.** Forced by the USA bloom pass. Themes get
three optional image-to-image hooks. Without this, every distinctive look collapses to a reskin,
which is the templated-output anti-goal.

**D2 — `H_K` and `H_MAX` are derived.** They range from `5.0, 70.0` (Johannesburg) to `0.32, 34.0`
(Mississippi) across the projects — a 15× spread, as hand-tuned as the frame constants. Derive from
`KM_PER_PX` and a high quantile of the discharge distribution so the tallest ribbon lands near a
fixed fraction of frame height, with explicit override. **Revised 2026-12-08:** measurement showed
these cannot be derived to match the hand-tuned values — `H_MAX / H` ranges 2.8% to 7.0% across the
reference projects, so they were aesthetic choices. The acceptance test is therefore a property
(the cap falls in the observed band, the high quantile lands at it), not equality. See the revised
acceptance test under `frame.py` above. The first still still cannot be judged without this.

**D3 — Panel layout is anchored, not absolute.** Each `02_render.py` carries roughly thirty
hardcoded pixel positions, and the projects already run three aspect ratios (1080×1350, 1920×1350,
1080×1080). Regions anchor to corners and stack, with type sizes scaling from frame height. Output
size is a genuine parameter or it is a lie.

**D4 — The headline panel metric is pluggable.** South Africa sums sea outlets
(`NEXT_DOWN == 0 & ENDORHEIC == 0`); the USA shows one named reach. Landlocked and endorheic areas —
Gauteng, Saudi, a closed basin — have no sea outlet, so the South Africa formulation yields nothing.
Default: sea outlets where they exist, otherwise the largest-upland reach, named.

**D5 — v1 is single-year.** The reference statistic is defined within the fetched year and the panel
curve is a year with Jan/Jul/Dec ticks. Multi-year changes the cache key, the array schema, the panel
and the definition of the statistic. Deferred, and the API is shaped so it can be added
(`year=` stays, a future `years=` does not break it).

**D6 — v1 has a stated size ceiling.** `prepare()` loads the whole discharge cube into memory and the
renderer loops per segment, so a continental basin breaks memory, the CDS request limit and the
render loop together. v1 refuses politely above a reach count in the 80,000 range with a message
suggesting a higher `min_upland`, and `min_upland` auto-scales with area by default (the projects
already vary it 33×, from 30 km² for South Africa to 1,000 km² for the USA). Tiled requests, chunked
arrays and a vectorised renderer are explicitly deferred until measured.

**D7 — `auth()` may accept an explicit `url` and `key`** and pass them straight to
`cdsapi.Client()` without persisting them, because `~/.cdsapirc` holds one url/key pair and EWDS
issues a different token from the CDS one a user may already have for ERA5. Nothing is written to
disk by us, so the no-credentials anti-goal holds.

**D8 — The arid acceptance test is the diagnostics, not resemblance.** Goal 2 is scoped to the
humid benchmark. A corrected Namibia render is *expected* to differ from the published film at the
lower Ugab and the Kuiseb's mouth; that difference is the fix working. Arid correctness is judged by
`check.py` output — reaches on dead cells, snapped counts, the per-catchment drainage comparison —
not by matching an image rendered with the bug.

**D9 — Passing nothing produces a finished film.** `rp.animate(d, "out.mp4")` with no theme,
labels, events or panel renders a complete captioned video: `paper` theme, auto cities and rivers,
a title derived from the area name, the default metric, and credits naming GloFAS, HydroRIVERS and
the terrain source. Rationale: the first thing a new user sees has to look finished, or they do not
get to the second thing. The cost is that the package will sometimes put an auto-chosen place name
or title on someone's output; mitigations are that auto titles stay plain ("Namibia's River Pulse",
never editorialised), every auto-filled element is overridable through the builder that owns it, and
the data credits are never auto-generated guesses.

**D10 — Natural Earth populated places and river names are bundled, not fetched.** Needed for D9 to
work offline and on first run, public domain, and about 1 MB. Fetching them would add a network
dependency to the one call that has to work immediately.

**D11 — The terrain cache is a GeoTIFF, not the custom `.bin`.** Decided. The existing format (a
256-byte JSON header plus raw int16 rows) works but is opaque; a GeoTIFF carries its own CRS and
bounds, opens in QGIS, and rasterio is already a dependency. Migration: `fetch()` writes GeoTIFF and
reads either, so the eighteen existing `*_terrain_z8.bin` files keep working.

**D12 — Progress is reported on every long operation.** Decided. Downloads (GloFAS queue,
HydroRIVERS at ~108 MB, terrain tiles) and renders all report. Mechanism is the author's call: plain
one-line stderr updates by default, plus an optional `progress=` callable so a Shiny or notebook
front-end can route it elsewhere. No hard `tqdm` dependency — it stays an optional extra, because a
progress bar is not worth a required dependency.

**D13 — The GloFAS system version is pinned, and exposed.** The eighteen projects all request
`system_version 4_0`. As of 2026-12-07 the EWDS dataset page advertises **GloFAS v5.0, released
2026-07-15**, and the ESSD reference paper describes v2.1. The package pins `4_0` by default so
results stay reproducible against the existing films and the December 2026 diagnostics, exposes
`system_version=` on `fetch()`, records the version used in the output metadata and the rendered
credits, and documents that v5.0 exists and has not been tested here. Silently following whatever
EWDS serves would make two of Sofia's films incomparable without either of them changing.

## Citation and licensing

The package is cited as Sofia's work; the data is cited as its producers'. `rp.citation()` returns
the whole stack so that a user citing the package cannot accidentally drop the data credits, and the
rendered footer carries the same list.

### Citing riverpulse

```
Lazar, S. (2026). riverpulse: GloFAS river discharge animations for any river network
(version 0.1.0) [Computer software]. https://github.com/sofia2027/riverpulse
```

Shipped as a `CITATION.cff` at the repo root, which GitHub renders as a "Cite this repository"
button and which `rp.citation()` reads so the two can never disagree:

```yaml
cff-version: 1.2.0
message: "If you use this software, please cite it and the datasets it depends on."
title: "riverpulse: GloFAS river discharge animations for any river network"
authors:
  - family-names: Lazar
    given-names: Sofia
    orcid: "https://orcid.org/0000-0002-4452-1014"
version: 0.1.0
date-released: 2026-XX-XX
license: MIT          # confirmed: matches github/france-autoroute-atlas/LICENSE
repository-code: "https://github.com/sofia2027/riverpulse"
references:
  - type: article            # GloFAS reanalysis
    authors:
      - {family-names: Harrigan,    given-names: Shaun}
      - {family-names: Zsoter,      given-names: Ervin}
      - {family-names: Alfieri,     given-names: Lorenzo}
      - {family-names: Prudhomme,   given-names: Christel}
      - {family-names: Salamon,     given-names: Peter}
      - {family-names: Wetterhall,  given-names: Fredrik}
      - {family-names: Barnard,     given-names: Christopher}
      - {family-names: Cloke,       given-names: Hannah}
      - {family-names: Pappenberger, given-names: Florian}
    title: "GloFAS-ERA5 operational global river discharge reanalysis 1979-present"
    journal: "Earth System Science Data"
    volume: 12
    start: 2043
    end: 2060
    year: 2020
    doi: "10.5194/essd-12-2043-2020"
  - type: data                # the GloFAS dataset itself
    title: "River discharge and related historical data from the Global Flood Awareness System"
    institution: {name: "Copernicus Emergency Management Service"}
    doi: "10.24381/cds.a4fdd6b9"
  - type: article             # HydroRIVERS
    authors:
      - {family-names: Lehner, given-names: Bernhard}
      - {family-names: Grill,  given-names: Guenther}
    title: "Global river hydrography and network routing: baseline data and new approaches to
            study the world's large river systems"
    journal: "Hydrological Processes"
    volume: 27
    issue: 15
    start: 2171
    end: 2186
    year: 2013
```

All of the above is verified against the sources. The ESSD paper's own "How to cite" block should be copied verbatim from
https://essd.copernicus.org/articles/12/2043/2020/ when the file is written.

### What the licences allow

| Source | Terms | Consequence for the package |
|---|---|---|
| GloFAS / `cems-glofas-historical` | CEMS-FLOODS datasets licence; each user accepts it on the dataset page | **The package must never redistribute GloFAS data**, not even test fixtures. `auth()` links the licence page |
| HydroRIVERS v1.0 | "free for non-commercial and commercial use" (technical documentation, section 4.1) | The package may download it on the user's behalf. Citation and a link to hydrosheds.org are required (section 4.2) |
| Natural Earth | public domain | May be bundled (D10) |
| Inter, Oswald, Source Serif 4 | SIL Open Font License; OFL text already alongside the files | May be bundled, with the OFL text shipped |
| AWS Terrain Tiles | a mosaic of SRTM, 3DEP and others, each with its own attribution | Credit line in the footer; do not redistribute tiles |

**Revised 2026-12-24.** The CEMS-FLOODS licence does allow GloFAS data to be passed on, on the
condition that readers are told the source. The Colab notebook therefore carries one small
sample, `notebooks/south_africa_2025.nc`, with the notice inside the file, in the notebook and in the
README. The tests still run on synthetic flow.

### Release path

The repository starts **private**, is shown to Milan Kalas (GloFAS, ECMWF/JRC) for review, and goes
public only if he approves. Two consequences to plan around:

- **Zenodo cannot archive a private repository**, so there is no DOI until the repo is public. Until
  then the citable form is the `CITATION.cff` above with the GitHub URL. Mint the DOI on the first
  public release, then add `doi:` to `CITATION.cff` and to `rp.citation()`.
- PyPI cannot be private either. **Do not publish to PyPI before the repo is public**, and reserve
  the name `riverpulse` only at that point. Verified free on PyPI as of 2026-12-08, along with
  `glofas`, `pyglofas` and `glofas-tools`.

**Revised 2026-12-24.** This section used to say that the Ugab and the Kuiseb show a drainage
anomaly in GloFAS. They do not. On the upstream area map of GloFAS 4.0 both rivers reach the sea
with their whole catchment: 29,342 km² for the Ugab and 18,749 km² for the Kuiseb, against 29,440
and 16,814 km² in HydroRIVERS. What stands out is how little water they carry. In 2025 it is 1.9
and 1.6 m³/s on average, while the Omaruru, a smaller river between them, has 6.6. Rain or
calibration could explain that, and neither has been checked.

## What is left to the builder

- Cache layout under a platform-appropriate user cache directory.
- Test strategy. Needs small committed fixtures **that contain no GloFAS data** (see licence table);
  synthetic discharge arrays on a real grid are the likely answer.
- Whether `fetch()` parallelises CDS requests, given the queue is the bottleneck.
