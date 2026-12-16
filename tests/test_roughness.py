"""A rough fault moves and turns each SRF point, and leaves every other field be."""

import dataclasses

import numpy as np
import pyproj
import pytest
import srf as srf_format

from rupture_generator import (
    Geometry,
    RuptureGeneratorError,
    SegmentContext,
    SelfAffineRoughness,
    generate,
)
from rupture_generator.formats.srf import _plane_slices, write_rupture
from rupture_generator.geometry.crs import true_azimuth_deg

from .conftest import holed, tilted


def _draw(scenario, roughness):
    model = scenario.model
    assert not isinstance(model, dict)
    return generate(
        scenario.realisation,
        scenario.medium,
        scenario.sources,
        dataclasses.replace(model, roughness=roughness),
        seed=scenario.seed,
        jump_propagation_model=scenario.jump_model,
    )


@pytest.fixture(scope="module")
def flat(scenario):
    return _draw(scenario, SelfAffineRoughness(amplitude_ratio=0.0))


def test_roughness_leaves_every_other_field_alone(flat, ruptures):
    for name, rough in ruptures.items():
        assert np.abs(rough.roughness_km).max() > 0.0
        for field in ("slip_m", "rise_time_s", "rake_deg", "onset_s", "speed_km_s"):
            np.testing.assert_array_equal(
                getattr(rough, field), getattr(flat[name], field)
            )


def test_a_flat_fault_writes_the_charts_points(flat, tmp_path):
    path = tmp_path / "flat.srf"
    write_rupture(path, flat)
    parsed = srf_format.read(path)

    def column(pick):
        return np.concatenate(
            [
                pick(rupture.geometry)[:, columns].ravel()
                for rupture in flat.values()
                for columns in _plane_slices(rupture.geometry)
            ]
        )

    np.testing.assert_allclose(
        parsed.points.dip, column(lambda g: g.dip_deg), atol=1e-4
    )
    np.testing.assert_allclose(
        parsed.points.dep, column(lambda g: g.centres[..., 2]), atol=1e-5
    )
    transformer = pyproj.Transformer.from_crs(flat.crs, "EPSG:4326", always_xy=True)
    np.testing.assert_allclose(
        parsed.points.stk,
        column(lambda g: true_azimuth_deg(transformer, g.centres[..., :2], g.strike)),
        atol=1e-4,
    )


def _ramp(strike_deg, dip_deg, *, along_strike, slope):
    """A flat chart, and the plane its hanging-wall offset ``h = slope x`` makes of it.

    Moving a plane's nodes along its normal by a linear offset gives another plane, so
    every cell's dip and strike are exact.
    """
    chart, along = tilted(strike_deg, dip_deg)
    i, j = np.indices(chart.nodes.shape[:2])
    s, d = np.radians(strike_deg), np.radians(dip_deg)
    into_hanging_wall = np.array(
        [np.sin(d) * np.cos(s), -np.sin(d) * np.sin(s), -np.cos(d)]
    )
    offset_km = slope * (j if along_strike else i)
    return chart, chart.displaced(offset_km[..., None] * into_hanging_wall), along


@pytest.mark.parametrize("strike_deg", [0.0, 30.0, 200.0])
@pytest.mark.parametrize("dip_deg", [0.0, 1.0, 40.0, 89.0, 90.0])
@pytest.mark.parametrize("slope", [-0.3, 0.0, 0.1])
def test_a_dip_ramp_turns_the_dip_and_never_the_strike(strike_deg, dip_deg, slope):
    # These tip 89 and 90 degrees past vertical, and 0 and 1 past level.
    chart, rough, along = _ramp(strike_deg, dip_deg, along_strike=False, slope=slope)
    strike, dips_deg = rough.orientation_from(chart)
    expected = dip_deg - np.degrees(np.arctan(slope))
    np.testing.assert_allclose(dips_deg, expected, atol=1e-6)
    np.testing.assert_allclose(strike, np.broadcast_to(along, strike.shape), atol=1e-6)


@pytest.mark.parametrize("dip_deg", [40.0, 90.0])
def test_a_strike_ramp_turns_the_strike(dip_deg):
    # The normal's horizontal part, sin D long, gains h' along strike.
    chart, rough, along = _ramp(30.0, dip_deg, along_strike=True, slope=0.1)
    strike, _ = rough.orientation_from(chart)
    expected = np.cos(np.arctan(0.1 / np.sin(np.radians(dip_deg))))
    np.testing.assert_allclose(strike @ along, expected, atol=1e-9)


def test_an_unmoved_chart_keeps_its_own_strike_and_dip():
    chart = holed()
    strike, dip_deg = chart.orientation_from(chart)
    np.testing.assert_allclose(strike, chart.strike, atol=1e-12)
    np.testing.assert_allclose(dip_deg, chart.dip_deg, atol=1e-9)


@pytest.fixture(scope="module")
def context(scenario):
    name, geometry = next(iter(scenario.realisation.items()))
    return SegmentContext(
        geometry=geometry,
        source=scenario.sources[name],
        shear_speed_km_s=np.full(geometry.cells, 3.5),
        density_g_cm3=np.full(geometry.cells, 2.7),
    )


def _offset_km(context, **settings):
    drawn = SelfAffineRoughness(**settings)(context, np.random.default_rng(7))
    return np.sum(drawn.values * context.geometry.node_normals, axis=-1), drawn


def test_the_offset_scales_with_the_ratio_and_has_no_trend(context):
    single, drawn = _offset_km(context, amplitude_ratio=0.005)
    double, _ = _offset_km(context, amplitude_ratio=0.01)
    np.testing.assert_allclose(double, 2.0 * single)
    i, j = np.indices(single.shape)
    for basis in (np.ones_like(single), i, j):
        assert abs(np.sum(single * basis)) < 1e-9 * single.size
    assert drawn.statistics["rms_km"] == pytest.approx(single.std())


def test_keeping_depth_moves_the_same_distance_off_the_chart(context):
    normal_km, _ = _offset_km(context)
    level_km, drawn = _offset_km(context, keep_depth=True)
    np.testing.assert_allclose(level_km, normal_km)
    np.testing.assert_array_equal(drawn.values[..., 2], 0.0)


@pytest.mark.parametrize("keep_depth", [False, True])
def test_only_the_fault_is_rough(context, keep_depth):
    # Off the fault the nodes may collapse to a point, which has no normal.
    n_i, n_j = context.geometry.cells
    occupied = np.ones((n_i, n_j), bool)
    occupied[:, n_j // 2 :] = False
    nodes = context.geometry.nodes.copy()
    nodes[:, n_j // 2 + 1 :] = nodes[0, -1]
    geometry = Geometry(nodes, occupied, context.geometry.plane_cells)
    partial = dataclasses.replace(context, geometry=geometry)
    offset_km, drawn = _offset_km(partial, keep_depth=keep_depth)
    np.testing.assert_array_equal(drawn.values[:, n_j // 2 + 1 :], 0.0)
    fault = offset_km[:, : n_j // 2 + 1]
    assert fault.mean() == pytest.approx(0.0, abs=1e-12)
    assert drawn.statistics["rms_km"] == pytest.approx(fault.std())


def test_a_level_fault_cannot_keep_its_depth(context):
    level, _ = tilted(0.0, 0.0)
    with pytest.raises(RuptureGeneratorError, match="depth"):
        SelfAffineRoughness(keep_depth=True)(
            dataclasses.replace(context, geometry=level), np.random.default_rng(7)
        )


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
