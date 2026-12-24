"""Build the outline of the nine areas HydroRIVERS is divided into, one download each.

    python tools/build_regions.py

HydroRIVERS cuts the world up by river basin, so its files follow neither continents nor
countries: the Europe file runs to Iran, the Australia file starts at Sumatra, and Russia
is shared by three. `rp.area()` uses this outline to pick the file, and nothing is drawn
with it, so half a degree is close enough. Of the 3.45 million reaches in the af, eu and na
files, 539 fall outside their own region, none by more than 0.2 degrees.

The borders below are written out by hand rather than downloaded:

  on land    Europe's edge towards Asia and Siberia, North America's towards the Arctic and
             South America, and the one at Suez follow the outermost reaches in the af, eu
             and na files. The Asia/Siberia border follows the southern divide of the Ob,
             the Yenisei and the Lena and the endorheic basins of western Mongolia, as
             figure 2 of the HydroRIVERS manual (v1.0) shows it, mostly to within a degree.
  at sea     halfway between the coasts. They only decide which file an island is in.

Not checked, because no file at hand holds them: Hawaii (put with au), the Azores (eu),
Cape Verde, Reunion and Mauritius (af), and the Kurils (as).
"""
from __future__ import annotations

import pathlib

import geopandas as gpd
from shapely.geometry import LineString, Point, box
from shapely.ops import polygonize, unary_union

OUT = (pathlib.Path(__file__).resolve().parents[1]
       / "src" / "riverpulse" / "data" / "hydrorivers_regions.geojson")

# Points (longitude, latitude) where three regions meet
EU_AS_SI = (60.6, 51.6)         # the southern end of the Urals
AF_EU_AS = (62, 12)
AF_AS_AU = (67, -12)
AS_SI_AR_AU = (170, 48)
AR_NA_AU = (-150, 50)
AR_NA_GR = (-58, 61)
EU_NA_GR = (-42, 55)
AF_EU_NA = (-40, 35)
AF_NA_SA = (-38, 15)
NA_SA_AU = (-115, 3.5)

BORDERS = {
    "Europe | Asia": [
        EU_AS_SI, (60.6, 51.1), (59.4, 50.1), (58.8, 49.1), (58.3, 47.1), (57.8, 46.6),
        (58.7, 45.9), (58.2, 44.9), (58.3, 42.6), (60.2, 42.1), (61.7, 40.9), (61.8, 39.9),
        (62.4, 39.6), (63.1, 38.4), (64.5, 37.1), (64.1, 36.1), (64.3, 35.6), (66.1, 35.4),
        (66.6, 34.9), (68.7, 34.6), (67.8, 34.1), (69.5, 33.9), (69.6, 33.6), (68.6, 32.6),
        (66.3, 28.1), (66.4, 27.6), (66.0, 26.9), (66.2, 25.3), (66, 24.5), (63, 22), AF_EU_AS],
    "Europe | Siberia": [
        EU_AS_SI, (60.0, 52.6), (60.3, 53.9), (59.5, 54.4), (60.4, 55.9), (60.4, 56.6),
        (59.1, 58.9), (59.6, 62.6), (59.3, 63.1), (59.8, 64.1), (59.6, 64.6), (65.1, 66.9),
        (66.0, 67.4), (66.2, 67.9), (67.2, 68.6), (66.6, 69.2), (64, 71), (63, 73), (68, 75.5),
        (72, 77), (72, 90)],
    "Asia | Siberia": [
        EU_AS_SI, (62.0, 51.7), (65.5, 51.4), (66.5, 50.7), (67.0, 49.5), (68.0, 49.1),
        (72.5, 49.1), (74.0, 48.4), (74.5, 48.8), (77.0, 49.0), (80.0, 48.1), (81.0, 48.4),
        (82.0, 47.3), (86.0, 47.0), (89.5, 45.8), (91.5, 45.9), (92.0, 46.7), (94.0, 45.8),
        (96.5, 45.6), (97.5, 46.6), (99.5, 47.6), (101.5, 46.5), (106.0, 46.6), (109.5, 49.4),
        (111.0, 49.7), (111.5, 51.2), (117.0, 54.2), (117.5, 53.8), (122.0, 54.4),
        (125.0, 55.8), (129.0, 55.5), (132.5, 55.7), (134.7, 55.1), (139, 55.6), (146, 54.8),
        (154, 51.5), (156.2, 50.9), (163, 49), AS_SI_AR_AU],
    "Africa | Europe": [
        AF_EU_NA, (-8, 35.9), (-5.2, 35.95), (-3, 35.7), (0, 36.9), (3, 37.6), (8, 38.1),
        (10, 37.9), (12.3, 37.3), (12.6, 36.5), (13.4, 35.2), (20, 33.9), (28, 33.3),
        (32.2, 31.9), (32.3, 31.1), (32.1, 30.6), (32.1, 30.4), (32.5, 29.9), (32.7, 29.4),
        (33.0, 28.7), (33.7, 27.9), (34.1, 27.6), (35.3, 26.3), (37.3, 23.6), (38.7, 20.5),
        (40.9, 17.2), (41.6, 15.0), (42.9, 13.0), (43.35, 12.55), (45, 11.7), (50, 13.3),
        (54, 14.2), AF_EU_AS],
    "Africa | Asia": [AF_EU_AS, (67, 0), AF_AS_AU],
    "Africa | Australia": [AF_AS_AU, (75, -30), (75, -90)],
    "Asia | Australia": [
        AF_AS_AU, (90, -3), (92, 4), (94.4, 6.4), (97.6, 5.8), (98.9, 4.9), (99.8, 3.9),
        (100.7, 2.95), (101.7, 2.25), (103.0, 1.4), (103.75, 1.15), (104.5, 1.3), (105.0, 3.0),
        (106.5, 5.2), (111, 7.5), (116.5, 13), (118, 17), (120, 21.5), (123, 21.6), (143, 22.5),
        (155, 25), (165, 40), AS_SI_AR_AU],
    "Siberia | Arctic, east of 180": [AS_SI_AR_AU, (170, 53.8), (180, 58.5)],
    "Siberia | Arctic, west of 180": [
        (-180, 58.5), (-176.5, 61.5), (-172.4, 64.05), (-169.9, 64.9), (-169.0, 65.8),
        (-169, 68), (-170, 72), (-170, 90)],
    "Arctic | Australia, east of 180": [AS_SI_AR_AU, (180, 49)],
    "Arctic | Australia, west of 180": [(-180, 49), AR_NA_AU],
    "North America | Arctic": [
        AR_NA_AU, (-141, 57), (-138.2, 58.6), (-136.9, 59.3), (-136.6, 59.9), (-135.9, 59.9),
        (-134.9, 59.6), (-134.1, 59.0), (-132.6, 59.5), (-131.6, 59.0), (-130.4, 59.2),
        (-130.1, 58.6), (-129.4, 58.3), (-127.6, 58.4), (-126.9, 57.9), (-126.6, 56.8),
        (-126.1, 56.7), (-125.9, 55.7), (-125.4, 55.2), (-123.9, 55.1), (-122.6, 54.3),
        (-120.6, 54.4), (-119.6, 53.4), (-117.6, 52.4), (-117.4, 52.9), (-115.4, 53.1),
        (-114.9, 53.7), (-112.6, 54.8), (-111.6, 54.8), (-111.4, 55.3), (-110.4, 55.3),
        (-109.9, 56.6), (-106.4, 57.1), (-104.6, 57.9), (-102.6, 59.4), (-100.1, 59.3),
        (-99.1, 59.5), (-98.9, 60.1), (-98.1, 60.2), (-96.9, 59.9), (-93.5, 60.1), (-88, 60.5),
        (-82, 61.5), (-81.1, 62.6), (-77.5, 62.85), (-72.5, 62.8), (-70.5, 62.2), (-66, 61.15),
        (-64.3, 60.9), AR_NA_GR],
    "Arctic | Greenland": [
        AR_NA_GR, (-57.5, 64), (-57.5, 66.5), (-60.5, 68.5), (-65, 72), (-71, 74.5),
        (-75, 76.3), (-74.8, 77.5), (-73.5, 78.8), (-70, 79.8), (-65.5, 81), (-61, 82),
        (-56, 83.2), (-45, 90)],
    "North America | Greenland": [AR_NA_GR, (-50, 57), EU_NA_GR],
    "Europe | Greenland": [
        EU_NA_GR, (-33, 62), (-27.5, 66), (-22, 68.3), (-14, 71.5), (-10, 77), (-5, 83), (-5, 90)],
    "Europe | North America": [EU_NA_GR, AF_EU_NA],
    "Africa | North America": [AF_EU_NA, AF_NA_SA],
    "Africa | South America": [AF_NA_SA, (-25, 0), (-22, -20), (-22, -90)],
    "North America | South America": [      # through Panama, and between Dominica and Martinique
        AF_NA_SA, (-61, 15.05), (-66, 13.5), (-75, 12.5), (-79.2, 9.75), (-79.2, 9.2),
        (-79.4, 8.85), (-79.7, 7), (-82, 4.8), (-88, 3.5), NA_SA_AU],
    "North America | Australia": [NA_SA_AU, (-135, 20), AR_NA_AU],
    "South America | Australia": [NA_SA_AU, (-115, -90)],
}

# One point inside every piece. 180 degrees cuts the Arctic, Siberia and Australia in two.
INSIDE = {"af": [(20, 0)], "ar": [(-150, 65), (178, 52)], "as": [(100, 35)],
          "au": [(135, -25), (-150, 0)], "eu": [(10, 50)], "gr": [(-40, 72)],
          "na": [(-100, 40)], "sa": [(-60, -10)], "si": [(100, 62), (-178, 68)]}


def build() -> gpd.GeoDataFrame:
    """The nine regions, sharing borders exactly and covering the whole globe."""
    edge = box(-180, -90, 180, 90).exterior
    pieces = list(polygonize(unary_union([edge, *map(LineString, BORDERS.values())])))
    rows = []
    for code, points in INSIDE.items():
        mine = [p for p in pieces if any(p.contains(Point(xy)) for xy in points)]
        if len(mine) != len(points):
            raise SystemExit(f"the borders around {code!r} do not close")
        rows.append({"region": code, "geometry": unary_union(mine)})
    if len(pieces) != sum(map(len, INSIDE.values())):
        raise SystemExit("two borders cross somewhere: there are pieces no region claims")
    return gpd.GeoDataFrame(rows, crs=4326)


if __name__ == "__main__":
    g = build()
    OUT.write_text(g.to_json(drop_id=True), encoding="utf-8", newline="\n")
    print(f"  {OUT.name}: {len(g)} regions, {OUT.stat().st_size / 1e3:.0f} kB")
