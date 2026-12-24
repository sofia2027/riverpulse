"""Task 2: an Area comes from a country name or from the user's own file."""
import pathlib
import shutil
import warnings
import zipfile

import geopandas as gpd
import pytest
from shapely.geometry import LineString, Polygon, box

import riverpulse

FIX = pathlib.Path(__file__).resolve().parent / "fixtures"


def test_country_by_name():
    a = riverpulse.area(country="Namibia")
    assert a.name == "Namibia"
    w, s, e, n = a.bbox
    assert 11 < w < 12 and -29.5 < s < -28.5 and 25 < e < 26.5 and -17.5 < n < -16


def test_unknown_country_lists_near_matches():
    with pytest.raises(ValueError, match="Namibia"):
        riverpulse.area(country="Nambia")


def test_country_lookup_ignores_case():
    assert riverpulse.area(country="namibia").name == "Namibia"


def test_file_input_takes_the_union_of_all_features():
    a = riverpulse.area(file=FIX / "two_basins.geojson", name="Two basins")
    assert a.name == "Two basins"
    assert a.geometry.area > 0
    w, s, e, n = a.bbox
    assert e - w > 1.5


def test_file_in_a_projected_crs_is_reprojected():
    a = riverpulse.area(file=FIX / "basin_utm33s.gpkg")
    w, s, e, n = a.bbox
    assert -180 <= w < e <= 180 and -90 <= s < n <= 90


def test_file_with_no_crs_raises_and_names_the_file():
    with pytest.raises(ValueError, match="basin_nocrs"):
        riverpulse.area(file=FIX / "basin_nocrs.shp")


def test_country_and_file_together_is_an_error():
    with pytest.raises(ValueError):
        riverpulse.area(country="Namibia", file="x.shp")


def test_neither_country_nor_file_is_an_error():
    with pytest.raises(ValueError):
        riverpulse.area()


def test_a_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        riverpulse.area(file=FIX / "nope.geojson")


# Expected codes are read off the region map in the HydroRIVERS manual (v1.0, figure 2), and
# for af, eu and na off the files themselves. HydroRIVERS splits the world by river basin,
# so its regions are not continents: Arabia, Turkey and Iran are in the Europe file.
@pytest.mark.parametrize("country,code", [
    ("Namibia", "af"), ("Germany", "eu"), ("United States of America", "na"), ("Brazil", "sa"),
    ("Australia", "au"), ("Greenland", "gr"),
    ("Saudi Arabia", "eu"), ("Israel", "eu"), ("Turkey", "eu"), ("Iran", "eu"),
    ("India", "as"), ("China", "as"), ("Japan", "as"),
    ("Indonesia", "au"), ("Philippines", "au")])
def test_a_country_is_looked_up_in_the_river_file_that_holds_it(country, code):
    assert riverpulse.area(country=country).continent_code == code


def _write(path, *geometries):
    gpd.GeoDataFrame(geometry=list(geometries), crs=4326).to_file(path)
    return path


@pytest.mark.parametrize("place,lon,lat,code", [
    ("Johannesburg", 28.0, -26.2, "af"), ("Zurich", 8.5, 47.4, "eu"),
    ("Miami", -80.2, 25.8, "na"), ("Sao Paulo", -46.6, -23.6, "sa"),
    ("Delhi", 77.2, 28.6, "as"), ("Brisbane", 153.0, -27.5, "au"),
    ("Yakutsk", 129.7, 62.0, "si"), ("Fairbanks", -147.7, 64.8, "ar"),
    ("Kangerlussuaq", -50.7, 67.0, "gr"),
    # places whose river basin and continent, or country, point to different files
    ("Riyadh", 46.7, 24.7, "eu"), ("Sinai", 33.9, 28.6, "eu"), ("Kandahar", 65.7, 31.6, "eu"),
    ("Kabul", 69.2, 34.5, "as"), ("Kuala Lumpur", 101.7, 3.1, "as"),
    ("Palembang", 104.8, -3.0, "au"), ("Perm", 56.2, 58.0, "eu"), ("Omsk", 73.4, 55.0, "si"),
    ("Almaty", 76.9, 43.6, "as"), ("Ulaanbaatar", 106.9, 47.9, "si"),
    ("Khabarovsk", 135.1, 48.5, "as"), ("Edmonton", -113.5, 53.5, "na"),
    ("Fort McMurray", -111.4, 56.7, "ar"), ("Costa Rica", -84.0, 10.0, "na"),
    ("Darien", -77.8, 8.2, "sa")])
def test_a_file_is_looked_up_in_the_river_file_that_holds_it(tmp_path, place, lon, lat, code):
    """Every area read from a file used to be called African, so the rivers of a Miami
    shapefile were looked for in the Africa file and never found."""
    f = _write(tmp_path / "area.geojson", box(lon - 0.2, lat - 0.2, lon + 0.2, lat + 0.2))
    assert riverpulse.area(file=f, name=place).continent_code == code


def test_a_file_of_lines_is_placed_too(tmp_path):
    f = _write(tmp_path / "river.geojson", LineString([(-80.3, 25.8), (-80.2, 25.8)]))
    assert riverpulse.area(file=f).continent_code == "na"


def test_an_outline_that_crosses_itself_is_placed_too(tmp_path):
    """Outlines drawn by hand often do, and the rest of riverpulse does not mind."""
    f = _write(tmp_path / "bow_tie.geojson",
               Polygon([(-80.4, 25.6), (-80.0, 26.0), (-80.0, 25.6), (-80.4, 26.0)]))
    assert riverpulse.area(file=f).continent_code == "na"


def test_coordinates_that_are_not_degrees_are_refused(tmp_path):
    """Metres in a file that says degrees lie in no river file, so there is none to pick."""
    f = _write(tmp_path / "metres.geojson", box(560_000, 2_840_000, 590_000, 2_870_000))
    with pytest.raises(ValueError, match="not on the globe"):
        riverpulse.area(file=f)


def test_an_area_across_two_river_files_takes_the_larger_part_and_says_so():
    """Northern Canada is in the Arctic file. By degrees that is the larger half, by ground
    it is not: a degree of longitude at 70 N is a third of one at the equator."""
    with pytest.warns(UserWarning, match="Canada.*'ar'"):
        a = riverpulse.area(country="Canada")
    assert a.continent_code == "na"


def test_every_place_on_earth_is_in_exactly_one_river_file():
    """A gap in the outline would make area() call a real place "not on the globe"."""
    from riverpulse.area import _river_files
    files = _river_files().geometry
    assert sorted(files.index) == ["af", "ar", "as", "au", "eu", "gr", "na", "sa", "si"]
    assert files.union_all().area == pytest.approx(360 * 180)
    assert sum(g.area for g in files) == pytest.approx(360 * 180)


def test_an_area_inside_one_river_file_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        riverpulse.area(country="Namibia")
        riverpulse.area(file=FIX / "two_basins.geojson")


def test_a_very_small_area_is_allowed():
    a = riverpulse.area(file=FIX / "tiny_catchment.geojson")
    assert a.geometry.area > 0
    w, s, e, n = a.bbox
    assert (e - w) < 0.5


def test_the_file_name_is_the_default_area_name():
    a = riverpulse.area(file=FIX / "tiny_catchment.geojson")
    assert a.name == "tiny_catchment"


# ---------------------------------------------------------------- a study area as people send it

def shapefile(folder, name="swakop"):
    """The five files of a shapefile, in metres (UTM 33S), as a GIS writes them."""
    folder.mkdir(parents=True, exist_ok=True)
    outline = Polygon([(14.6, -22.2), (16.9, -21.7), (17.6, -22.3), (16.8, -23.2), (14.5, -22.8)])
    gpd.GeoDataFrame(geometry=[outline], crs=4326).to_crs(32733).to_file(folder / f"{name}.shp")
    return folder


def zipped(folder, inside="", skip=()):
    """The files of a folder in a zip, below the folder `inside`."""
    out = folder.with_suffix(".zip")
    with zipfile.ZipFile(out, "w") as z:
        for f in sorted(folder.iterdir()):
            if f.suffix not in skip:
                z.write(f, inside + f.name)
    return out


@pytest.mark.parametrize("inside", ["", "My area/", "Export 2026/GIS/"])
def test_a_zipped_shapefile_is_read_wherever_it_is_in_the_zip(tmp_path, inside):
    a = riverpulse.area(file=zipped(shapefile(tmp_path / "from a colleague"), inside))
    assert a.name == "swakop"
    assert a.bbox == pytest.approx((14.5, -23.2, 17.6, -21.7), abs=1e-3)


def test_a_folder_with_a_shapefile_in_it_is_read(tmp_path):
    assert riverpulse.area(file=shapefile(tmp_path / "upload")).name == "swakop"


def test_a_folder_with_a_zip_in_it_is_read(tmp_path):
    zipped(shapefile(tmp_path / "upload" / "parts"), "My area/").replace(tmp_path / "upload" / "a.zip")
    shutil.rmtree(tmp_path / "upload" / "parts")
    assert riverpulse.area(file=tmp_path / "upload").name == "swakop"


def test_the_extra_files_a_mac_puts_in_a_zip_are_ignored(tmp_path):
    f = zipped(shapefile(tmp_path / "mac"), "My area/")
    with zipfile.ZipFile(f, "a") as z:
        z.writestr("__MACOSX/My area/._swakop.shp", b"not a shapefile")
    assert riverpulse.area(file=f).name == "swakop"


def test_a_shapefile_without_its_other_parts_says_which_one_is_missing(tmp_path):
    folder = shapefile(tmp_path / "parts")
    f = zipped(folder, skip=(".shx", ".dbf", ".prj"))
    (folder / "swakop.shx").unlink()
    for incomplete in (f, folder, folder / "swakop.shp"):
        with pytest.raises(ValueError, match="swakop.shx"):
            riverpulse.area(file=incomplete)


def test_a_zip_with_two_outlines_is_refused_and_names_them(tmp_path):
    folder = shapefile(shapefile(tmp_path / "two", "north"), "south")
    with pytest.raises(ValueError, match="north.shp, south.shp"):
        riverpulse.area(file=zipped(folder))


@pytest.mark.parametrize("name", ["notes.zip", "notes.txt", "notes.csv"])
def test_a_file_without_an_outline_says_what_is_expected(tmp_path, name):
    f = tmp_path / name
    if f.suffix == ".zip":
        with zipfile.ZipFile(f, "w") as z:
            z.writestr("readme.txt", "hello")
    else:
        f.write_text("station,flow\nSwakop,12\n", encoding="utf-8")
    with pytest.raises(ValueError, match=f"{name}.*shapefile"):
        riverpulse.area(file=f)
