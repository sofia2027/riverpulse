<div align="center">

<img src="https://raw.githubusercontent.com/sofia2027/riverpulse/main/docs/media/logo.png" width="104" alt="">

# riverpulse

**GloFAS river discharge animations for any river network.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-1E6FA8?style=flat-square)](https://www.python.org/)
[![Licence MIT](https://img.shields.io/badge/licence-MIT-1E6FA8?style=flat-square)](https://github.com/sofia2027/riverpulse/blob/main/LICENSE)
[![GloFAS v4 reanalysis](https://img.shields.io/badge/GloFAS-v4%20reanalysis-E35E30?style=flat-square)](https://ewds.climate.copernicus.eu/datasets/cems-glofas-historical)
[![Open in Colab](https://img.shields.io/badge/Open%20in-Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/sofia2027/riverpulse/blob/main/notebooks/riverpulse.ipynb)

<img src="https://raw.githubusercontent.com/sofia2027/riverpulse/main/docs/media/south-africa-2025-06-11.png" width="430" alt="South Africa on 11 June 2025: rivers in flood in the Eastern Cape, winter rain in the Western Cape">

<sub>South Africa, 11 June 2025, during the floods in the Eastern Cape &mdash; one frame of 833</sub>

</div>

Point it at a country or at your own shapefile and it draws every river in the area, every
day of a year, as an animated map: ribbon height is discharge, colour is how that reach is
running against its own normal.

**Never used Python? [Open the notebook in Google Colab](https://colab.research.google.com/github/sofia2027/riverpulse/blob/main/notebooks/riverpulse.ipynb)** and click ▶ on
each box, from top to bottom. You get a map of any day, a film of the whole year and the
year of a single river, with South Africa in 2025 as the example. A Google account is all you
need for that: nothing to install, and no Copernicus account. The last part does the same
for any other country, or for a study area you upload. It asks you to sign in to
Copernicus first, which is free, and shows you how.

Built out of eighteen hand-made versions of the same thing, for South Africa, Namibia,
Germany, the USA, Saudi Arabia, Israel, France, the DRC and others.

```python
import riverpulse as rp

rp.auth()                                        # Copernicus credentials, checked once
area = rp.area(country="South Africa")           # or rp.area(file="my_basin.geojson")

d = rp.fetch(area, year=2025)                    # GloFAS + HydroRIVERS + terrain, cached
p = rp.prepare(d)                                # reaches matched to cells, arid-safe

rp.still(p, date="2025-06-11", out="check.png")  # judge one frame first
rp.animate(p, "south_africa.mp4", fps=30)
```

Nothing above needs a projection, a frame size, a ribbon scale or a single coordinate.
Those are derived from the area, which is the thing the eighteen hand-made versions each
tuned by hand. That includes the shape of the canvas: Switzerland is wider than it is
tall and gets a square frame, South Africa gets a portrait one. Pass `size=(1620, 1080)`
to `fetch()` if you would rather choose.

## What it produces

<div align="center">

<img src="https://raw.githubusercontent.com/sofia2027/riverpulse/main/docs/media/south-africa-loop.gif" width="430" alt="Nine seconds of South Africa's rivers, from February to June 2025">

<sub>February to June 2025: high water in the Limpopo, then in the Vaal and the Orange, then the floods in the Eastern Cape</sub>

</div>

A film has two frames for every day of the year, at 30 fps: ribbon height is discharge,
colour is how that reach is running against its own median. The same five lines produced
[Namibia](https://github.com/sofia2027/riverpulse/blob/main/docs/acceptance/na_2025-03-22.png) and
[Botswana](https://github.com/sofia2027/riverpulse/blob/main/docs/acceptance/bw_2025.png) without a hand-tuned number between them,
and Switzerland the same way, in a square frame because it is wider than it is tall.

## Installing

```bash
pip install https://github.com/sofia2027/riverpulse/archive/refs/heads/main.zip
```

Python 3.10 or newer. You do not need Git for this. riverpulse is not on PyPI yet, so
`pip install riverpulse` does not get you this package.

## Credentials

GloFAS lives in the Copernicus **Early Warning Data Store**, which is separate from the
Climate Data Store many people already use for ERA5.

1. Make a free ECMWF account, with an address from your work or university if you have
   one, and accept the **CEMS-FLOODS datasets licence** on the
   [dataset page](https://ewds.climate.copernicus.eu/datasets/cems-glofas-historical).
2. Put your token in `~/.cdsapirc` (`%USERPROFILE%\.cdsapirc` on Windows):

   ```yaml
   url: https://ewds.climate.copernicus.eu/api
   key: <your-personal-access-token>
   ```

If that file already points at the CDS for ERA5, pass the EWDS token for the session
instead: `rp.auth(key="...")`. Nothing is written to disk by this package.

`rp.auth(check=True)` asks Copernicus whether it knows the token and whether you have
accepted the licence, before anything is downloaded.

Copernicus puts every request in a queue. A year of data can be there in three minutes or
take more than an hour. If your session ends in the meantime, ask for the same area and
year again: riverpulse finds the request in your account and waits for it, instead of
sending a new one. If nothing has come after three hours, the request is probably stuck:
delete it under [your requests](https://ewds.climate.copernicus.eu/requests) and ask again.
Do that once, not over and over, and ask for one area at a time: Copernicus
[may suspend accounts](https://forum.ecmwf.int/t/data-stores-service-protection-measures-affecting-data-downloads-and-account-access-cds-ads-ewds-ecds/15481)
that send it many requests at once.

## Your own study area

```python
area = rp.area(file="my_catchment.zip", name="My catchment")
```

It takes a shapefile, GeoPackage, GeoJSON or KML. A shapefile is several files, so a `.zip`
of it or the folder it is in will do. GloFAS has one value for every 5 km or so, which makes
areas of 50 km and more the most rewarding.

## On a corporate network

If a download fails with `CERTIFICATE_VERIFY_FAILED ... self-signed certificate in
certificate chain`, your traffic is being inspected by a proxy that re-signs it with an
internal certificate authority Python does not trust. Do not turn verification off. Either
point Python at your organisation's CA bundle:

```powershell
setx REQUESTS_CA_BUNDLE C:\path\to\corporate-ca.pem
```

(`pip install pip-system-certs` often fixes it too, by making Python trust the system
certificate store), or reuse files you already have:

```powershell
setx RIVERPULSE_HYDRORIVERS C:\folder\holding\the\zip
```

`RIVERPULSE_HYDRORIVERS` takes several folders separated the way `PATH` is, and the
archive never changes, so one copy serves every project. For terrain,
`riverpulse.sources.import_legacy_terrain(frame, path)` takes an existing file. For the flow,
hand over a GloFAS file of the same area and year; no Copernicus account is needed then:

```python
d = rp.fetch(area, year=2025, glofas_file="my_glofas_2025.nc")
```

## Making it yours

Four builders, all optional. Pass none of them and you still get a finished film.

```python
labels = rp.labels(
    cities=["Johannesburg", "Cape Town",
            ("Port Elizabeth", "Gqeberha"),      # rename what Natural Earth calls it
            rp.Label("Mthatha", 28.78, -31.59)], # not in the layer, so give a position
    rivers=["Orange", "Vaal",
            rp.Label("Umzimvubu", 29.0, -30.95)],
)

rp.animate(p, "south_africa.mp4",
           theme=rp.theme("paper"),              # rp.themes() lists them
           labels=labels,
           events=[rp.event("2025-06-09", "2025-06-13", at=(28.78, -31.59),
                            text="Eastern Cape floods")],
           panel=rp.panel(title="South Africa's River Pulse",
                          caption={1: "Summer rains in the interior and the east",
                                   7: "Winter rains in the Western Cape"}))
```

`cities()` and `rivers()` find their own labels from bundled Natural Earth layers and rank
them, so the starting point is a sensible list you edit rather than an empty one. A river you
name is labelled where it runs through your area, even if most of it is in another country.

## Arid and ephemeral rivers

HydroRIVERS reports a long-term mean flow of exactly zero for many real main channels in
dry regions — the whole lower Ugab, the Kuiseb's outlet. A matcher that aims at that
number goes looking for the emptiest cell nearby and finds one, which draws a real river
as a dead channel. `prepare()` handles this: a reach with a large catchment and no usable
mean is snapped to the model's own channel, while a genuinely small wadi is left alone.
`p.report` says how many of each.

The colour scale also assumes nothing about permanence. Flow is read against the reach's
own median plus a small epsilon, so a dry bed reads as *usual* when dry and lights up when
it runs, and an ephemeral river stays comparable with a permanent one. `reference="p95"` references the colour to the reach's own 95th percentile of daily flow
instead, if you would rather see dry channels drawn as dry. Note that is a *high*-flow
value: in hydrology Q95 conventionally means the flow exceeded 95% of the time, which is
the opposite, so the name here is `p95` and `q95` warns.

## Small streams, main channels and side rivers

A GloFAS cell is about 5 km across and holds more than one small stream. A reach with less
than 1,000 km² upstream therefore takes the shape of its cell's year and the size of its own
long-term mean in HydroRIVERS. From 1,000 km² up, a reach shows what GloFAS has, so a wet year
stays wet and a dry year dry. The exception, at any size, is a cell with more than five times
the reach's mean. That is a bigger river passing by, and a side river should not carry its
flood, so it is scaled down.

`prepare(main_upland=...)` moves the 1,000 km², and `p.report` says how many reaches were
scaled and how many kept the model's flow. Checked at the 490 US river gauges where it makes a
difference, for 2019 and 2025: a main channel typically misses the measured mean by a factor
of 1.6 this way, against 2.9 if it were scaled too. There is no such check for other countries.

## Limitations

Please read these before publishing anything made with this package.

- **GloFAS is a global model.** It is not a measurement. Anyone using it for real work
  should validate it against gauge records for their own catchment. This package shows
  what the model says and reports how well each reach matched; it does not validate. A river
  can be far off: in South Africa's Breede, near Swellendam, version 4.0 has 3 m³/s on
  average in 2025. HydroRIVERS, another estimate, has 55 for the natural flow of 1971 to
  2000.
- **The total counts the rivers on the map.** The number at the bottom adds up every drawn
  river that reaches the sea or leaves the area. riverpulse draws rivers from a catchment size
  that suits the area; `rp.fetch(..., min_upland=30)` sets it to 30 km². For South Africa on
  11 June 2025 that gives 5,151 m³/s, as in the picture above. With the automatic 506 km², as
  in the notebook, it is 4,708.
- **The values are 24-hour means.** An instantaneous flood peak can be several times the
  daily mean, so compare these numbers with the daily-mean column of a gauge record, never
  with a recorded peak.
- **No transmission loss in version 4.0.** Its routing has no channel-bed infiltration, so a
  flood sent down a sand river never soaks away. Measured across Namibia's seven ephemeral
  coastal basins, not one showed a declining flood peak. Version 5.0
  [adds transmission losses](https://global-flood.emergency.copernicus.eu/news/252-the-new-copernicus-glofas-v50-hydrological-reanalysis-has-been-released/),
  but has not been tested here. `rp.check.report(p)` reports the peak
  profile for your area and for each of its largest basins separately, and says what it
  actually sees rather than reaching for a verdict.
- **One river file per area.** HydroRIVERS comes in nine files, split by river basin rather
  than by continent: Arabia and Iran are in the Europe file, Sumatra is in the Australia file.
  riverpulse picks the file from the shape of the area. An area across two of them, such as
  Canada or Kazakhstan, gets the rivers of the larger part and a warning.
- **The reanalysis starts in 1979.** Earlier events are unavailable.
- **A film of 2024 ends on 30 December.** GloFAS labels each 24-hour mean with the end of its
  window, so the values stamped 2 January describe 1 January, and the package shifts them
  back. The last day of a year is stamped 1 January of the next one. A request for the year
  brings it along: checked with real downloads of version 4.0 for 1988, 1993, 2003 to 2023 and
  2025. For 2024, version 4.0 does not have it. A file downloaded before Copernicus had added
  the last day is a day short too, like the South African example in `notebooks/`. Pass
  `months=[...]` for a specific window.
- **System version 4_0 is pinned** so results stay comparable between runs. GloFAS v5.0
  exists and has not been tested here; `rp.fetch(..., system_version="5_0")` to try it.

## Data and citation

```python
print(rp.citation())        # or rp.citation(fmt="bibtex")
```

The package is MIT licensed. The data is not this package's to license: GloFAS is used
under the CEMS-FLOODS datasets licence, which each user accepts themselves. The only GloFAS
data here is the example of the Colab notebook, `notebooks/south_africa_2025.nc`: daily flow
for South Africa, cut out of the full file, with its values unchanged. It contains modified
Copernicus Emergency Management Service information 2025. HydroRIVERS is free for commercial and
non-commercial use and asks for a citation and a link to
[hydrosheds.org](https://www.hydrosheds.org). Natural Earth is public domain. The bundled
fonts are under the SIL Open Font License.

If you use this, cite the software and the data:

- Lazar, S. (2026). *riverpulse: GloFAS river discharge animations for any river network.*
  https://github.com/sofia2027/riverpulse
- Harrigan, S. et al. (2020). GloFAS-ERA5 operational global river discharge reanalysis
  1979–present. *Earth System Science Data* **12**, 2043–2060.
  https://doi.org/10.5194/essd-12-2043-2020
- Copernicus Emergency Management Service. *River discharge and related historical data
  from the Global Flood Awareness System.* https://doi.org/10.24381/cds.a4fdd6b9
- Lehner, B. and Grill, G. (2013). Global river hydrography and network routing.
  *Hydrological Processes* **27**(15), 2171–2186.
