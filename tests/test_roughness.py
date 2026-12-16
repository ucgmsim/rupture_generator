"""A rough fault is a curved chart that remembers the smooth one it came from."""

import dataclasses

import h5py
import numpy as np
import pytest
import srf as srf_format

from rupture_generator import (
    Geometry,
    RuptureGeneratorError,
    SelfAffineRoughness,
    config,
    generate,
)
from rupture_generator.formats.fields import fields_to_srf, read_fields, write_fields
from rupture_generator.formats.srf import write_rupture
from rupture_generator.rupture.models import embed, geometric_correction

from .conftest import holed, slip_vectors, srf_body, tilted

ROUGH = SelfAffineRoughness(amplitude_ratio=0.005)


def _generate(scenario, roughness, realisation=None):
    model = scenario.model
    assert not isinstance(model, dict)
    return generate(
        realisation or scenario.realisation,
        scenario.medium,
        scenario.sources,
        dataclasses.replace(model, roughness=roughness),
        seed=scenario.seed,
        jump_propagation_model=scenario.jump_model,
    )


@pytest.fixture(scope="module")
def rough(scenario):
    return _generate(scenario, ROUGH)


def test_a_fault_is_smooth_by_default(ruptures):
    assert all(r.geometry.displaced_from is None for r in ruptures.values())


@pytest.mark.parametrize("segment", [None, "next"])
def test_the_config_file_roughens_the_faults_it_names(
    tmp_path, coarse_example, segment
):
    table = "roughness" if segment is None else f"segments.{segment}.roughness"
    path = tmp_path / "rough.toml"
    loaded = config.load(coarse_example)
    ratio = config.Roughness(amplitude_ratio=0.005)
    if segment is None:
        loaded = dataclasses.replace(loaded, roughness=ratio)
    else:
        segments = {segment: config.SegmentConfig(roughness=ratio)}
        loaded = dataclasses.replace(loaded, segments=segments)
    path.write_text(config.dump(loaded))
    assert f"[{table}]" in path.read_text()
    built = config.build(config.load(path))
    drawn = generate(
        built.realisation, built.medium, built.sources, built.model, seed=built.seed
    )
    rough = {n for n, r in drawn.items() if r.geometry.displaced_from is not None}
    assert rough == ({segment} if segment else set(drawn))


def test_a_rough_fault_is_drawn_as_the_curved_fault_it_is(scenario, rough):
    curved = scenario.realisation.with_segments(
        {name: rupture.geometry for name, rupture in rough.items()}
    )
    for name, drawn in _generate(scenario, SelfAffineRoughness(), curved).items():
        for field in ("slip_m", "rise_time_s", "rake_deg", "onset_s", "speed_km_s"):
            np.testing.assert_array_equal(
                getattr(drawn, field), getattr(rough[name], field)
            )


def test_a_rough_fault_delivers_its_moment(scenario, rough, ruptures):
    for name, rupture in rough.items():
        areas_km2 = rupture.geometry.areas_km2
        assert areas_km2.sum() > ruptures[name].geometry.areas_km2.sum()
        moment_nm = 1e6 * np.sum(rupture.rigidity_pa * rupture.slip_m * areas_km2)
        assert moment_nm == pytest.approx(scenario.sources[name].moment_nm, rel=1e-9)


def test_redrawing_reuses_every_embedding(scenario, rough):
    before = embed.cache_info().misses
    again = _generate(scenario, ROUGH)
    assert embed.cache_info().misses == before
    for name, rupture in again.items():
        np.testing.assert_array_equal(rupture.slip_m, rough[name].slip_m)


def test_a_hypocentre_names_the_same_cell_on_a_rough_fault(rough, ruptures):
    for name, rupture in rough.items():
        geometry, chart = rupture.geometry, ruptures[name].geometry
        np.testing.assert_array_equal(geometry.strike_arc_km, chart.strike_arc_km)
        np.testing.assert_array_equal(geometry.dip_arc_km, chart.dip_arc_km)


def test_a_rough_vertical_fault_is_corrected_as_a_vertical_one():
    for seed in range(4):
        _, vertical = _roughened(90.0, seed)
        assert 0.99 < geometric_correction(vertical, 90.0) <= 1.0


def test_a_fields_file_keeps_the_rough_fault_and_its_chart(tmp_path, rough):
    fields, made, direct = (tmp_path / n for n in ("a.h5", "made.srf", "direct.srf"))
    write_fields(fields, rough)
    for name, back in read_fields(fields).items():
        geometry = rough[name].geometry
        np.testing.assert_array_equal(back.geometry.nodes, geometry.nodes)
        np.testing.assert_array_equal(back.geometry.chart.nodes, geometry.chart.nodes)
        np.testing.assert_array_equal(back.geometry.dip_deg, geometry.dip_deg)
    fields_to_srf(fields, made)
    write_rupture(direct, rough)
    assert srf_body(made) == srf_body(direct)
    points = srf_format.read(direct).points
    depth_km = np.concatenate(
        [r.geometry.centres[..., 2].ravel() for r in rough.values()]
    )
    np.testing.assert_allclose(np.sort(points.dep), np.sort(depth_km), atol=1e-5)


def test_a_version_1_file_still_reads(tmp_path, ruptures):
    path = tmp_path / "old.h5"
    write_fields(path, ruptures)
    with h5py.File(path, "r+") as handle:
        handle.attrs["format_version"] = 1
    assert list(read_fields(path)) == list(ruptures)


def _ramp(strike_deg, dip_deg, *, along_strike, slope):
    """The plane a hanging-wall offset ``h = slope x`` makes of a flat chart.

    Moving a plane's nodes along its normal by a linear offset gives another plane, so
    every cell's dip and strike are exact. Returns it with the chart's strike.
    """
    chart, along = tilted(strike_deg, dip_deg)
    i, j = np.indices(chart.nodes.shape[:2])
    s, d = np.radians(strike_deg), np.radians(dip_deg)
    into_hanging_wall = np.array(
        [np.sin(d) * np.cos(s), -np.sin(d) * np.sin(s), -np.cos(d)]
    )
    offset_km = slope * (j if along_strike else i)
    return chart.displaced(offset_km[..., None] * into_hanging_wall), along


@pytest.mark.parametrize("strike_deg", [0.0, 30.0, 200.0])
@pytest.mark.parametrize("dip_deg", [0.0, 1.0, 40.0, 89.0, 90.0])
@pytest.mark.parametrize("slope", [-0.3, 1e-6, 0.1])
def test_a_dip_ramp_turns_the_dip_and_never_the_strike(strike_deg, dip_deg, slope):
    # These tip 89 and 90 degrees past vertical, and 0 and 1 past level.
    rough, along = _ramp(strike_deg, dip_deg, along_strike=False, slope=slope)
    expected = dip_deg - np.degrees(np.arctan(slope))
    np.testing.assert_allclose(rough.dip_deg, expected, atol=1e-6)
    np.testing.assert_allclose(
        rough.strike, np.broadcast_to(along, rough.strike.shape), atol=1e-6
    )


@pytest.mark.parametrize("dip_deg", [40.0, 90.0])
def test_a_strike_ramp_turns_the_strike(dip_deg):
    # The normal's horizontal part, sin D long, gains h' along strike.
    rough, along = _ramp(30.0, dip_deg, along_strike=True, slope=0.1)
    expected = np.cos(np.arctan(0.1 / np.sin(np.radians(dip_deg))))
    np.testing.assert_allclose(rough.strike @ along, expected, atol=1e-9)


def test_an_unmoved_chart_keeps_its_own_strike_and_dip():
    chart = holed()
    moved = chart.displaced(np.zeros_like(chart.nodes))
    np.testing.assert_allclose(moved.strike, chart.strike, atol=1e-12)
    np.testing.assert_allclose(moved.dip_deg, chart.dip_deg, atol=1e-9)


def _roughened(dip_deg, seed):
    """A chart, and it with slopes of about 0.06 each way."""
    chart, _ = tilted(30.0, dip_deg, cells=(6, 8))
    offset_km = 0.04 * np.random.default_rng(seed).standard_normal((7, 9))
    return chart, chart.displaced(offset_km[..., None] * chart.node_normals)


@pytest.mark.parametrize("dip_deg", [0.0, 1.0, 40.0, 89.0, 90.0])
@pytest.mark.parametrize("rake_deg", [0.0, 35.0, 90.0, 180.0])
@pytest.mark.parametrize("seed", range(3))
def test_slip_keeps_its_direction_on_a_rough_fault(dip_deg, rake_deg, seed):
    # Roughness tips most of a vertical fault's cells one way or the other by chance,
    # and that can't choose which wall hangs.
    chart, rough = _roughened(dip_deg, seed)
    flat, turned = slip_vectors(chart, rake_deg), slip_vectors(rough, rake_deg)
    angle_deg = np.degrees(np.arccos(np.clip(np.sum(flat * turned, axis=-1), -1, 1)))
    assert angle_deg.max() < 15.0


def test_a_vertical_faults_rake_and_strike_stay_smooth():
    _, rough = _roughened(90.0, 1)
    assert rough.dip_deg.min() < 90.0 < rough.dip_deg.max()
    rake_deg = rough.rake_from_strike(np.full(rough.cells, 170.0))
    np.testing.assert_allclose(rake_deg, 170.0, atol=15.0)
    along = tilted(30.0, 90.0)[1]
    assert np.all(rough.strike @ along > 0.95)


@pytest.fixture(scope="module")
def chart(scenario):
    return next(iter(scenario.realisation.values()))


def _moves_km(chart, amplitude_ratio=0.005, **settings):
    """How far a roughness moves each node, and how far that is off the chart."""
    model = SelfAffineRoughness(amplitude_ratio=amplitude_ratio, **settings)
    moved_km = model(chart, np.random.default_rng(7)).nodes - chart.nodes
    return moved_km, np.sum(moved_km * chart.node_normals, axis=-1)


def test_the_height_scales_with_the_ratio_and_has_no_trend(chart):
    _, single = _moves_km(chart)
    _, double = _moves_km(chart, amplitude_ratio=0.01)
    np.testing.assert_allclose(double, 2.0 * single, atol=1e-11)
    i, j = np.indices(single.shape)
    for basis in (np.ones_like(single), i, j):
        assert abs(np.sum(single * basis)) < 1e-9 * single.size
    assert 0.05 < single.std() < 0.2


def test_keeping_depth_moves_the_same_distance_off_the_chart(chart):
    _, along_normal = _moves_km(chart)
    moved_km, level = _moves_km(chart, keep_depth=True)
    np.testing.assert_allclose(level, along_normal, atol=1e-11)
    np.testing.assert_array_equal(moved_km[..., 2], 0.0)


@pytest.mark.parametrize("keep_depth", [False, True])
def test_only_the_fault_is_rough(chart, keep_depth):
    # Off the fault the nodes may collapse to a point, which has no normal.
    half = chart.cells[1] // 2
    occupied = np.ones(chart.cells, bool)
    occupied[:, half:] = False
    nodes = chart.nodes.copy()
    nodes[:, half + 1 :] = nodes[0, -1]
    partial = Geometry(nodes, occupied, chart.plane_cells)
    moved_km, height_km = _moves_km(partial, keep_depth=keep_depth)
    np.testing.assert_array_equal(moved_km[:, half + 1 :], 0.0)
    assert height_km[:, : half + 1].mean() == pytest.approx(0.0, abs=1e-11)


def test_a_level_fault_cannot_keep_its_depth():
    level, _ = tilted(0.0, 0.0)
    with pytest.raises(RuptureGeneratorError, match="depth"):
        _moves_km(level, keep_depth=True)


@pytest.mark.parametrize(
    "settings",
    [
        {"amplitude_ratio": -0.1},
        {"maximum_wavelength_km": 0.0},
        {"hurst": 0.0},
        {"hurst": 1.5},
    ],
)
def test_a_meaningless_surface_is_refused(settings):
    with pytest.raises(RuptureGeneratorError):
        SelfAffineRoughness(**settings)
