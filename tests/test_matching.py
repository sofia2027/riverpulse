"""Task 7: reach-to-cell matching that does not collapse in arid regions.

The rule in all eighteen hand-built projects aims at log10(max(DIS_AV_CMS, 1e-3)). Where
HydroRIVERS reports a zero mean for a real main channel -- the whole lower Ugab, the
Kuiseb's outlet -- that target becomes -3 and the matcher hunts for the emptiest cell it
can find. These tests pin the three-case rule that replaces it.
"""
import numpy as np
import pytest

from conftest import (empty_grid, grid_with_channel, grid_with_distant_channel,
                      match_on, reach, reaches, series_for)


def test_a_reach_with_a_real_mean_matches_the_closest_cell():
    g = grid_with_channel()
    cells, rep = match_on(g, reach(dis_av=10.0, upland=5000))
    assert g.mean_at(cells[0]) == pytest.approx(10.0, rel=0.3)
    assert rep.n_snapped == 0


def test_a_big_channel_with_a_zero_mean_is_snapped_to_the_model_channel():
    g = grid_with_channel()
    cells, rep = match_on(g, reach(dis_av=0.0, upland=29_440))
    assert g.mean_at(cells[0]) > 1.0
    assert rep.n_snapped == 1


def test_a_small_wadi_with_a_zero_mean_is_left_alone():
    """It keeps the cell under its own midpoint, and is never snapped to the trunk.

    Rewritten after review. The original put the wadi *on* the channel column and asserted
    the matched cell was dry, which only passed because case 3 was relocating it to the
    emptiest cell nearby -- the very bug this module exists to remove.
    """
    from conftest import grid_custom, reach_at
    g = grid_custom({(5, 5): 0.004, (5, 7): 40.0})
    cells, rep = match_on(g, reach_at(g.lon[5], g.lat[5], dis_av=0.0, upland=118))
    assert g.mean_at(cells[0]) == pytest.approx(0.004, rel=0.05)
    assert rep.n_snapped == 0


def test_the_old_rule_would_have_chosen_the_emptiest_cell():
    g = grid_with_channel()
    old, _ = match_on(g, reach(dis_av=0.0, upland=29_440), weak_flow=0.0)
    new, _ = match_on(g, reach(dis_av=0.0, upland=29_440))
    assert g.mean_at(old[0]) < g.mean_at(new[0])


def test_snapping_never_reaches_past_the_search_radius():
    g = grid_with_distant_channel(offset_cells=5)
    cells, _ = match_on(g, reach(dis_av=0.0, upland=29_440), search=2)
    assert g.mean_at(cells[0]) < 0.1


def test_dead_cells_are_counted_not_hidden():
    _, rep = match_on(empty_grid(), reaches(n=5))
    assert rep.n_dead == 5
    assert "dead" in rep.summary()


def test_both_thresholds_are_parameters():
    g = grid_with_channel()
    _, a = match_on(g, reach(dis_av=0.0, upland=500), main_upland=1000.0)
    _, b = match_on(g, reach(dis_av=0.0, upland=500), main_upland=100.0)
    assert a.n_snapped == 0 and b.n_snapped == 1


def test_the_series_is_rescaled_when_the_cell_is_off_by_more_than_two():
    # ratio 5: the grid under-resolving a small stream, which is what rescaling is for.
    # The original used ratio 100, which is a failed match, not an undersized cell.
    s, rep = series_for(reach(dis_av=5.0, upland=300), grid_with_channel(mean=1.0))
    assert s.mean() == pytest.approx(5.0, rel=0.1)
    assert rep.n_rescaled == 1 and rep.n_rescale_refused == 0


def test_the_rescale_also_corrects_a_cell_that_is_too_large():
    s, rep = series_for(reach(dis_av=2.0, upland=300), grid_with_channel(mean=10.0))
    assert s.mean() == pytest.approx(2.0, rel=0.1)
    assert rep.n_rescaled == 1


# ---------------------------------------------------------------- main channels keep GloFAS
# Rescaling is for streams the 5 km grid cannot hold. A main channel it does hold, so there
# the difference from HydroRIVERS' 1971-2000 mean is what the model has to say.

def test_a_main_channel_keeps_the_models_own_flow():
    """The Miami River. HydroRIVERS drains 7,547 km2 of the Everglades through it and expects
    73 m3/s, GloFAS has 9 there. Stretching one to the other made a flood of 603 m3/s."""
    s, rep = series_for(reach(dis_av=73.4, upland=7547), grid_with_channel(mean=8.6))
    assert s.mean() == pytest.approx(8.6, rel=0.01)
    assert rep.n_rescaled == 0


def test_a_flood_year_is_not_flattened_to_an_average_one():
    """The James River, South Dakota, in 2019: 167 m3/s in GloFAS, 205 at the gauge, against
    36 in HydroRIVERS. A record year can be nearly five times the average."""
    s, _ = series_for(reach(dis_av=36.4, upland=50_978), grid_with_channel(mean=167.4))
    assert s.mean() == pytest.approx(167.4, rel=0.01)


@pytest.mark.parametrize("river,dis_av,upland,neighbour", [
    ("the Chobe, where it meets the Zambezi", 47.5, 155_286, 603.9),
    ("Kanab Creek, where it meets the Colorado", 8.8, 6_100, 293.0),
    ("a stream beside the Kunene", 0.11, 300, 3.2)])
def test_a_side_river_does_not_carry_the_flood_of_the_river_it_meets(river, dis_av, upland, neighbour):
    """One 5 km cell can hold both rivers, and then it has the flow of the bigger one."""
    s, rep = series_for(reach(dis_av=dis_av, upland=upland), grid_with_channel(mean=neighbour))
    assert s.mean() == pytest.approx(dis_av, rel=0.01)
    assert (rep.n_rescaled, rep.n_main_kept, rep.n_rescale_refused) == (1, 0, 0)


def test_a_main_channel_is_known_by_its_catchment_not_its_flow():
    """A dry-country river with 5,000 km2 upstream fills 200 cells however little it carries."""
    s, _ = series_for(reach(dis_av=5.0, upland=5000), grid_with_channel(mean=1.0))
    assert s.mean() == pytest.approx(1.0, rel=0.01)


def test_the_same_limit_decides_what_is_snapped_and_what_is_rescaled():
    from riverpulse.prepare import series_from_cells
    g, r = grid_with_channel(mean=1.0), reach(dis_av=5.0, upland=500)
    cells, rep = match_on(g, r, main_upland=100.0)
    assert series_from_cells(r, g.q, cells, rep).mean() == pytest.approx(1.0, rel=0.01)


def test_the_report_counts_main_channels_far_from_their_hydrorivers_mean():
    g = grid_with_channel(mean=10.0)
    _, apart = series_for(reach(dis_av=73.4, upland=7547), g)
    _, close = series_for(reach(dis_av=12.0, upland=7547), g)
    assert (apart.n_main_kept, close.n_main_kept) == (1, 0)
    assert "1 main channel" in apart.summary()


def test_a_snapped_reach_is_never_rescaled():
    # a zero mean is not a target to rescale towards
    s, rep = series_for(reach(dis_av=0.0, upland=29_440), grid_with_channel(mean=10.0))
    assert rep.n_snapped == 1 and rep.n_rescaled == 0
    assert s.mean() == pytest.approx(10.0, rel=0.1)


def test_summary_reports_every_count():
    _, rep = match_on(grid_with_channel(), reaches(n=3))
    for word in ("reaches", "snapped", "rescaled", "dead"):
        assert word in rep.summary()


def test_the_report_counts_reaches_with_no_usable_target():
    _, rep = match_on(grid_with_channel(), reaches(n=4, dis_av=0.0, upland=118))
    assert rep.n_no_target == 4 and rep.n_snapped == 0


def test_series_shape_is_reach_by_day():
    g = grid_with_channel(days=37)
    s, _ = series_for(reaches(n=3), g)
    assert s.shape == (3, 37)


# ---------------------------------------------------------------- review findings
# Added after an independent review of this module. Each of these inputs passed the
# original suite and produced silently wrong discharge.

def test_a_left_alone_reach_keeps_its_own_cell_rather_than_the_emptiest_one():
    """The original bug, surviving in case 3: target log10(1e-3) hunts the driest cell."""
    from conftest import grid_custom, reach_at
    g = grid_custom({(5, 5): 2.0, (5, 7): 0.0001})
    cells, _ = match_on(g, reach_at(g.lon[5], g.lat[5], dis_av=0.0, upland=300))
    assert g.mean_at(cells[0]) == pytest.approx(2.0, rel=0.05)


def test_the_snap_does_not_steal_an_implausibly_large_neighbour():
    """A 1,200 km2 reach must not take a 300 m3/s trunk two cells away."""
    from conftest import grid_custom, reach_at
    import geopandas as gpd
    import pandas as pd
    g = grid_custom({(5, 5): 0.3, (5, 7): 300.0})
    # a sibling with a real mean so the regional specific discharge can be estimated
    sib = reach_at(g.lon[5], g.lat[2], dis_av=0.6, upland=1000.0, rid=2)
    rs = gpd.GeoDataFrame(pd.concat(
        [reach_at(g.lon[5], g.lat[5], dis_av=0.0, upland=1200.0), sib], ignore_index=True), crs=4326)
    cells, rep = match_on(g, rs)
    assert g.mean_at(cells[0]) < 10.0
    assert rep.n_snap_rejected >= 1


def test_the_snap_still_reaches_a_genuinely_under_drained_channel():
    """The Ugab case: the model's channel is weak but real, and must still be found."""
    from conftest import grid_custom, reach_at
    import geopandas as gpd
    import pandas as pd
    g = grid_custom({(5, 6): 1.9})
    sib = reach_at(g.lon[5], g.lat[2], dis_av=0.6, upland=1000.0, rid=2)
    rs = gpd.GeoDataFrame(pd.concat(
        [reach_at(g.lon[5], g.lat[5], dis_av=0.0, upland=29_440), sib], ignore_index=True), crs=4326)
    cells, rep = match_on(g, rs)
    assert g.mean_at(cells[0]) == pytest.approx(1.9, rel=0.05)


def test_nan_discharge_never_yields_a_negative_cell_index():
    from conftest import grid_custom, reach_at
    g = grid_custom({(5, 5): 2.0})
    g.q[:, 5, 5] = np.nan
    cells, rep = match_on(g, reach_at(g.lon[5], g.lat[5], dis_av=0.0, upland=300))
    assert cells.min() >= 0


def test_a_nan_long_term_mean_is_treated_as_no_target():
    from conftest import grid_custom, reach_at
    g = grid_custom({(5, 5): 2.0})
    cells, rep = match_on(g, reach_at(g.lon[5], g.lat[5], dis_av=float("nan"), upland=29_440))
    assert cells.min() >= 0 and rep.n_no_target == 1


def test_an_ascending_latitude_axis_is_indexed_correctly():
    from conftest import grid_custom, reach_at
    g = grid_custom({(5, 5): 7.0}, ascending=True)
    cells, _ = match_on(g, reach_at(g.lon[5], g.lat[5], dis_av=5.0, upland=1000))
    assert g.mean_at(cells[0]) == pytest.approx(7.0, rel=0.05)


def test_unequal_latitude_and_longitude_spacing_is_indexed_correctly():
    from conftest import grid_custom, reach_at
    g = grid_custom({(5, 5): 7.0}, dlat=0.05, dlon=0.10)
    cells, _ = match_on(g, reach_at(g.lon[5], g.lat[5], dis_av=5.0, upland=1000))
    assert g.mean_at(cells[0]) == pytest.approx(7.0, rel=0.05)


def test_a_reach_outside_the_grid_is_refused_not_clipped_to_the_edge():
    from conftest import grid_custom, reach_at
    g = grid_custom({(5, 5): 7.0})
    with pytest.raises(ValueError, match="outside"):
        match_on(g, reach_at(g.lon[5] + 3.0, g.lat[5] - 3.0, dis_av=5.0, upland=1000))


def test_an_absurd_rescale_is_refused_and_counted():
    from conftest import grid_custom, reach_at
    g = grid_custom({(5, 5): 0.002})
    s, rep = series_for(reach_at(g.lon[5], g.lat[5], dis_av=100.0, upland=5000), g)
    assert rep.n_rescale_refused >= 1
    assert s.mean() < 50.0


def test_the_cell_index_is_row_major_on_a_non_square_grid():
    from conftest import grid_custom, reach_at
    g = grid_custom({(3, 7): 9.0})
    cells, _ = match_on(g, reach_at(g.lon[7], g.lat[3], dis_av=8.0, upland=1000))
    assert cells[0] == 3 * len(g.lon) + 7


def test_a_mixed_batch_snaps_and_matches_in_the_same_call():
    from conftest import grid_custom, reach_at
    import geopandas as gpd
    import pandas as pd
    g = grid_custom({(3, 5): 12.0, (7, 5): 12.0})
    rs = gpd.GeoDataFrame(pd.concat([
        reach_at(g.lon[5], g.lat[3], dis_av=12.0, upland=5000, rid=1),      # matched
        reach_at(g.lon[5], g.lat[7], dis_av=0.0, upland=29_440, rid=2),     # snapped
    ], ignore_index=True), crs=4326)
    cells, rep = match_on(g, rs)
    assert rep.n_snapped == 1
    assert g.mean_at(cells[0]) == pytest.approx(12.0, rel=0.05)
    assert g.mean_at(cells[1]) == pytest.approx(12.0, rel=0.05)


def test_a_snapped_reach_is_not_rescaled_even_with_a_different_weak_flow():
    g = grid_with_channel(mean=10.0)
    from riverpulse.prepare import match_cells, series_from_cells
    rs = reach(dis_av=0.02, upland=29_440)
    cells, rep = match_cells(rs, g.q, g.lat, g.lon, weak_flow=0.5)
    s = series_from_cells(rs, g.q, cells, rep)        # default weak_flow, deliberately
    assert rep.n_snapped == 1 and rep.n_rescaled == 0


def test_a_misspelled_threshold_is_an_error_not_a_silent_default():
    with pytest.raises(TypeError):
        match_on(grid_with_channel(), reach(), main_uplands=50.0)


def test_a_small_reach_sharing_a_cell_with_a_big_river_does_not_inherit_its_flood():
    """Found by running Namibia: headwater zones of 30-45 km2 were peaking at 3,827 m3/s,
    the Orange's hydrograph, because case 3 keeps the cell under the midpoint and a 5 km
    cell can hold both a trunk and a tributary."""
    from conftest import grid_custom, reach_at
    import geopandas as gpd
    import pandas as pd
    g = grid_custom({(5, 5): 900.0, (5, 4): 0.03})
    sib = reach_at(g.lon[5], g.lat[1], dis_av=0.6, upland=1000.0, rid=2)
    rs = gpd.GeoDataFrame(pd.concat(
        [reach_at(g.lon[5], g.lat[5], dis_av=0.0, upland=40.0), sib], ignore_index=True),
        crs=4326)
    cells, _ = match_on(g, rs)
    assert g.mean_at(cells[0]) < 10.0


def test_a_small_reach_with_no_plausible_cell_takes_the_quietest_nearby():
    from conftest import grid_custom, reach_at
    import geopandas as gpd
    import pandas as pd
    g = grid_custom({(5, 5): 900.0, (5, 4): 700.0, (5, 6): 500.0}, dry=400.0)
    sib = reach_at(g.lon[5], g.lat[1], dis_av=0.6, upland=1000.0, rid=2)
    rs = gpd.GeoDataFrame(pd.concat(
        [reach_at(g.lon[5], g.lat[5], dis_av=0.0, upland=40.0), sib], ignore_index=True),
        crs=4326)
    cells, _ = match_on(g, rs)
    assert g.mean_at(cells[0]) <= 500.0
