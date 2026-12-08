"""Switzerland's river pulse, 2025, as an MP4.

    python tools/make_switzerland_film.py

Change COUNTRY and YEAR below for anywhere else. Everything is downloaded the first time
and cached after that, so a second run of the same country and year is quick.
"""

import riverpulse as rp

# ---------------------------------------------------------------- the settings
COUNTRY = "Switzerland"
YEAR = 2025
OUTPUT = "switzerland.mp4"

# Smallest catchment to draw, in km2. Lower means more small streams and a denser map;
# raise it if the result looks like a grey smear. Leave it as None to let the package
# choose from the size of the area.
MIN_UPLAND = 30

# ---------------------------------------------------------------- the four steps
print(f"1/4  credentials")
rp.auth()

print(f"2/4  downloading GloFAS {YEAR}, the river network and the terrain for {COUNTRY}")
print("     (the CDS queue can take several minutes the first time)")
area = rp.area(country=COUNTRY)
data = rp.fetch(area, year=YEAR, min_upland=MIN_UPLAND)

print(f"3/4  matching {len(data.reaches):,} river reaches to the model grid")
pulse = rp.prepare(data)
print()
print(pulse.report.summary())
print()

print(f"4/4  rendering the film — about 835 frames, a few minutes")
out = rp.animate(pulse, OUTPUT)

print()
print(f"done: {out}")
print()
print("If you want to look at one day before committing to a whole film:")
print(f'    rp.still(pulse, "{YEAR}-06-15", out="check.png")')
