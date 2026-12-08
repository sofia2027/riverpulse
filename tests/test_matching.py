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
    g = grid_with_channel()
    cells, rep = match_on(g, reach(dis_av=0.0, upland=118))
    assert g.mean_at(cells[0]) < 0.1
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
    s, rep = series_for(reach(dis_av=100.0, upland=5000), grid_with_channel(mean=1.0))
    assert s.mean() == pytest.approx(100.0, rel=0.1)
    assert rep.n_rescaled == 1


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
