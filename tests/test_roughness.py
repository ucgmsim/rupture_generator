"""A rough fault is a curved fault, and nothing downstream knows it is rough."""

import dataclasses

import numpy as np
import pytest

from rupture_generator import (
    Geometry,
    RuptureGeneratorError,
    SelfAffineRoughness,
    config,
    generate,
)
from rupture_generator.formats.fields import fields_to_srf, write_fields
from rupture_generator.formats.srf import write_rupture
from rupture_generator.geometry.geometry import VERTICAL_TOLERANCE
from rupture_generator.rupture.models import geometric_correction

from .conftest import slip_vectors, srf_body, tilted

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


def test_a_fault_is_smooth_by_default(scenario, ruptures):
    for name, rupture in ruptures.items():
        assert rupture.geometry is scenario.realisation[name]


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
    rough = {n for n, r in drawn.items() if r.geometry is not built.realisation[n]}
    assert rough == ({segment} if segment else set(drawn))


def test_a_rough_fault_is_drawn_as_the_curved_fault_it_is(scenario, rough):
    curved = dataclasses.replace(
        scenario.realisation,
        segments={name: rupture.geometry for name, rupture in rough.items()},
        hypocentre=rough.hypocentre,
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


def test_the_hypocentre_moves_with_its_cell(rough, ruptures):
    (name, *before), (_, *after) = (
        dataclasses.astuple(r.hypocentre) for r in (ruptures, rough)
    )
    cell = ruptures[name].geometry.cell_at(*before)
    assert rough[name].geometry.cell_at(*after) == cell
    assert rough[name].onset_s[cell] == rough[name].onset_s.min()


def _mean_normal(geometry):
    normal = np.cross(
        geometry.nodes[1:, 1:] - geometry.nodes[:-1, :-1],
        geometry.nodes[1:, :-1] - geometry.nodes[:-1, 1:],
    ).sum(axis=(0, 1))
    return normal / np.linalg.norm(normal)


@pytest.mark.parametrize("seed", range(5))
def test_roughness_never_turns_a_whole_fault(chart, seed):
    # To rounding on a plane. A bent trace's normals differ, and turn it a little: under
    # the tolerance that holds a vertical fault's hanging wall.
    plane, _ = tilted(30.0, 90.0, cells=(30, 50))
    for smooth, tolerance in ((plane, 1e-12), (chart, VERTICAL_TOLERANCE)):
        rough = ROUGH(smooth, np.random.default_rng(seed))
        np.testing.assert_allclose(
            _mean_normal(rough), _mean_normal(smooth), atol=tolerance
        )


def test_a_rough_vertical_fault_is_corrected_as_a_vertical_one():
    for seed in range(4):
        _, vertical = _roughened(90.0, seed)
        assert 0.99 < geometric_correction(vertical, 90.0) <= 1.0


def test_a_fields_file_makes_the_rough_faults_srf(tmp_path, rough):
    fields, made, direct = (tmp_path / n for n in ("a.h5", "made.srf", "direct.srf"))
    write_fields(fields, rough)
    fields_to_srf(fields, made)
    write_rupture(direct, rough)
    assert srf_body(made) == srf_body(direct)


@pytest.mark.parametrize("dip_deg", [40.0, 89.0, 90.0])
@pytest.mark.parametrize("seed", range(3))
def test_strike_never_turns_round_on_a_rough_fault(dip_deg, seed):
    _, rough = _roughened(dip_deg, seed)
    along = tilted(30.0, dip_deg)[1]
    assert np.all(rough.strike @ along > 0.0)
    if dip_deg == 90.0:
        assert rough.dip_deg.min() < 90.0 < rough.dip_deg.max()
        rake_deg = rough.rake_from_strike(np.full(rough.cells, 170.0))
        np.testing.assert_allclose(rake_deg, 170.0, atol=15.0)


def _roughened(dip_deg, seed):
    """A chart in 100 m cells, and a rough one."""
    chart, _ = tilted(30.0, dip_deg, cells=(60, 80))
    origin = chart.nodes[0, 0]
    chart = dataclasses.replace(chart, nodes=origin + 0.1 * (chart.nodes - origin))
    return chart, ROUGH(chart, np.random.default_rng(seed))


@pytest.mark.parametrize("dip_deg", [0.0, 1.0, 40.0, 89.0, 90.0])
@pytest.mark.parametrize("rake_deg", [0.0, 35.0, 90.0, 180.0])
@pytest.mark.parametrize("seed", range(3))
def test_slip_keeps_its_direction_on_a_rough_fault(dip_deg, rake_deg, seed):
    # Roughness tips most of a vertical fault's cells one way or the other by chance,
    # and that can't choose which wall hangs.
    chart, rough = _roughened(dip_deg, seed)
    flat, turned = slip_vectors(chart, rake_deg), slip_vectors(rough, rake_deg)
    angle_deg = np.degrees(np.arccos(np.clip(np.sum(flat * turned, axis=-1), -1, 1)))
    assert angle_deg.max() < 25.0


@pytest.fixture(scope="module")
def chart(scenario):
    return next(iter(scenario.realisation.values()))


def _moves_km(chart, amplitude_ratio=0.005, **settings):
    """How far a roughness moves each node, and how far that is off the chart."""
    model = SelfAffineRoughness(amplitude_ratio=amplitude_ratio, **settings)
    moved_km = model(chart, np.random.default_rng(7)).nodes - chart.nodes
    return moved_km, np.sum(moved_km * chart.node_normals, axis=-1)


def test_the_height_scales_with_the_ratio_and_has_no_slope(chart):
    _, single = _moves_km(chart)
    _, double = _moves_km(chart, amplitude_ratio=0.01)
    np.testing.assert_allclose(double, 2.0 * single, atol=1e-11)
    assert abs(single.mean()) < 1e-11
    for axis in (0, 1):
        # Trapezoidal weights: the mean over cells of each cell's slope.
        ends = np.take(single, [0, -1], axis=axis)
        ends = np.diff(np.asarray(np.trapezoid(ends, axis=1 - axis)))
        np.testing.assert_allclose(ends, 0.0, atol=1e-9)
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
        {"amplitude_ratio": np.inf},
        {"maximum_wavelength_km": np.inf},
        {"hurst": 0.0},
        {"hurst": 1.5},
    ],
)
def test_a_meaningless_surface_is_refused(settings):
    with pytest.raises(RuptureGeneratorError):
        SelfAffineRoughness(**settings)
