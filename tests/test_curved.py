"""Ruptures on the NZ Community Fault Model's subduction interfaces, file to file.

Each interface is the example's config cut at :data:`SPACING_KM`, drawn through the
command line to an SRF and to a fields file, and both files read back.
"""

import dataclasses
import json

import numpy as np
import pyproj
import pytest

from rupture_generator import RuptureGeneratorError, generate
from rupture_generator import config as rupture_config
from rupture_generator.cli import main
from rupture_generator.formats.fields import read_fields
from rupture_generator.formats.srf import read_rupture
from rupture_generator.rupture.source import (
    GENSLIP_SKARLATOUDIS_2016,
    moment_from_magnitude,
)

from .conftest import CFM, EXAMPLE, NZTM

EXAMPLES = EXAMPLE.parent

TO_NZTM = pyproj.Transformer.from_crs("EPSG:4326", NZTM, always_xy=True)

SPACING_KM = 10.0
"""Coarse enough to be cheap: measured at 0.3 s and 140 MB to chart and draw
Hikurangi, the larger interface."""

INTERFACES = {"hikurangi": "Hikurangi", "puysegur": "Puyseguer"}
"""Each example, and the segment the fault model names its surface."""


@pytest.mark.parametrize("example", ["hikurangi", "puysegur", "maule"])
def test_the_interfaces_correlate_slip_as_skarlatoudis(example):
    (family,) = rupture_config.load(EXAMPLES / f"{example}.toml").slip.noise
    for field in dataclasses.fields(GENSLIP_SKARLATOUDIS_2016):
        assert getattr(family.relation, field.name) == pytest.approx(
            getattr(GENSLIP_SKARLATOUDIS_2016, field.name), abs=1e-4
        ), field.name


def _loaded(example, **geometry):
    """The example's config at :data:`SPACING_KM`, with ``geometry`` changes to its
    ``[geometry]``."""
    loaded = rupture_config.load(EXAMPLES / f"{example}.toml")
    return dataclasses.replace(
        loaded,
        geometry=dataclasses.replace(
            loaded.geometry, spacing_km=SPACING_KM, **geometry
        ),
    )


def _written(directory, name, loaded):
    """A config written as a rupture file."""
    path = directory / f"{name}.toml"
    path.write_text(rupture_config.dump(loaded))
    return path


def _moment_nm(rupture):
    """A drawn segment's moment, in newton metres."""
    return np.sum(
        rupture.rigidity_pa * rupture.geometry.areas_km2 * 1e6 * rupture.slip_m
    )


@pytest.fixture(scope="module", params=sorted(INTERFACES))
def drawn(request, tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp(request.param)
    path = _written(tmp_path, request.param, _loaded(request.param))
    srf_path, fields_path = tmp_path / "out.srf", tmp_path / "out.h5"
    assert main([str(path), str(srf_path)]) == 0
    assert main([str(path), str(fields_path)]) == 0
    loaded = rupture_config.load(path)
    return loaded, read_fields(fields_path), read_rupture(srf_path)


def test_the_moment_delivered_is_the_target(drawn):
    loaded, fields, srf = drawn
    target_nm = moment_from_magnitude(loaded.source.magnitude)
    (rupture,) = fields.values()
    fields_nm = _moment_nm(rupture)
    srf_nm = np.sum(srf.rigidity_pa * srf.area_m2 * srf.slip_m)
    assert fields_nm == pytest.approx(target_nm, rel=1e-9)
    # The SRF holds single precision.
    assert srf_nm == pytest.approx(target_nm, rel=1e-5)


def test_slip_is_zero_off_the_fault_and_onsets_are_causal_on_it(drawn):
    _, fields, srf = drawn
    (rupture,) = fields.values()
    occupied = rupture.geometry.occupied
    assert 0.3 < occupied.mean() < 0.9
    assert np.all(rupture.slip_m[~occupied] == 0.0)
    assert np.all(rupture.slip_m[occupied] >= 0.0)
    assert rupture.slip_m[occupied].mean() > 0.0
    # The file holds only the fault's cells, in row order.
    assert srf.slip_m.shape == (occupied.sum(),)
    np.testing.assert_allclose(
        srf.slip_m, rupture.slip_m[occupied], rtol=1e-6, atol=1e-6
    )

    hypocentre = fields.hypocentre
    assert hypocentre is not None
    cell = rupture.geometry.cell_at(hypocentre.strike_km, hypocentre.dip_km)
    onset_s = rupture.onset_s[occupied]
    assert np.all(np.isfinite(onset_s))
    assert rupture.onset_s[cell] == 0.0
    # No subfault starts with or before the one the rupture starts at.
    assert np.count_nonzero(onset_s == 0.0) == 1 and onset_s.min() == 0.0
    np.testing.assert_allclose(srf.onset_s, rupture.onset_s[occupied], atol=1e-4)


@pytest.mark.parametrize("example", sorted(INTERFACES))
def test_an_unperturbed_front_never_outruns_its_fastest_speed(example):
    # Without the timing perturbation the onset is the eikonal solve's travel time,
    # which no straight line from the hypocentre at the greatest front speed can beat. A
    # chart that let the front cut across its unoccupied cells, or that shrank the
    # fault, would.
    still = rupture_config.Perturbation(offset_s=0.0, coefficient=0.0)
    scenario = rupture_config.build(
        dataclasses.replace(_loaded(example), perturbation=still)
    )
    (rupture,) = generate(
        scenario.realisation,
        scenario.medium,
        scenario.sources,
        scenario.model,
        seed=scenario.seed,
        jump_propagation_model=scenario.jump_model,
    ).values()
    geometry, hypocentre = rupture.geometry, scenario.realisation.hypocentre
    assert hypocentre is not None
    occupied = geometry.occupied
    start = geometry.centres[geometry.cell_at(hypocentre.strike_km, hypocentre.dip_km)]
    distance_km = np.linalg.norm(geometry.centres - start, axis=-1)[occupied]
    fastest_s = distance_km / rupture.speed_km_s[occupied].max()
    # The chart's cells are true to the mesh to within its 1-2% stretch.
    assert np.all(rupture.onset_s[occupied] >= 0.97 * fastest_s)


@pytest.mark.parametrize("example", sorted(INTERFACES))
def test_a_longitude_and_latitude_lands_on_the_cell_beneath_it(example):
    loaded = _loaded(example)
    scenario = rupture_config.build(loaded)
    hypocentre = scenario.realisation.hypocentre
    assert hypocentre is not None
    assert hypocentre.segment == INTERFACES[example]
    chart = scenario.realisation[hypocentre.segment]
    cell = chart.cell_at(hypocentre.strike_km, hypocentre.dip_km)
    east_m, north_m = TO_NZTM.transform(
        loaded.hypocentre.longitude_deg, loaded.hypocentre.latitude_deg
    )
    centre = chart.centres[cell]
    offset_km = np.hypot(centre[0] - east_m / 1000.0, centre[1] - north_m / 1000.0)
    # The point lies on the fault, so within half a cell's diagonal of its cell.
    assert offset_km <= 0.5 * np.hypot(*chart.spacing_km)
    # The examples' headers state the depth at their own 5 km spacing.
    assert 12.0 < centre[2] < 20.0
    # It's the nearest occupied cell in plan.
    plan_km = np.hypot(
        chart.centres[..., 0] - east_m / 1000.0,
        chart.centres[..., 1] - north_m / 1000.0,
    )
    assert offset_km == plan_km[chart.occupied].min()


def test_the_files_read_back_with_the_hypocentre_where_it_was_asked(drawn):
    loaded, fields, srf = drawn
    (rupture,) = fields.values()
    cells = int(rupture.geometry.occupied.sum())
    # A plane with cells off the fault is one row of its occupied cells.
    (plane,) = srf.planes
    assert (plane.ndip, plane.nstk) == (1, cells)
    assert srf.slip_m.shape == (cells,)
    assert srf.hypocentre is not None
    lon, lat, depth_km = srf.hypocentre
    asked = np.array(
        TO_NZTM.transform(
            loaded.hypocentre.longitude_deg, loaded.hypocentre.latitude_deg
        )
    )
    read = np.array(TO_NZTM.transform(lon, lat))
    assert np.hypot(*(read - asked)) / 1000.0 <= 0.5 * np.hypot(
        *rupture.geometry.spacing_km
    )
    assert 12.0 < depth_km < 20.0
    # The header summarises the fault, not the rectangle around it.
    assert 0.0 <= plane.dtop < 10.0
    assert 5.0 < plane.dip < 30.0


SECTION = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "geometry": {
                "type": "LineString",
                "coordinates": [[176.6, -39.9], [176.9, -39.6]],
            },
            "properties": {
                "name": "upper plate",
                "dip_deg": 60,
                "dip_direction_deg": 300,
                "upper_depth_km": 0,
                "lower_depth_km": 20,
            },
        }
    ],
}
"""A hypothetical planar crustal fault above the Hikurangi interface, in Hawke's Bay."""


def test_a_curved_surface_and_a_planar_section_rupture_together(tmp_path):
    sections = tmp_path / "section.geojson"
    sections.write_text(json.dumps(SECTION))
    loaded = dataclasses.replace(
        _loaded("hikurangi", path=(CFM / "Hikurangi.ts.gz", sections)),
        propagation=rupture_config.Predetermined(parents={"upper plate": "Hikurangi"}),
    )
    path = _written(tmp_path, "joint", loaded)
    fields_path = tmp_path / "joint.h5"
    assert main([str(path), str(fields_path)]) == 0
    assert main([str(path), str(tmp_path / "joint.srf")]) == 0

    fields = read_fields(fields_path)
    assert list(fields) == ["Hikurangi", "upper plate"]
    section = fields["upper plate"]
    assert section.geometry.occupied.all()
    assert section.onset_s.min() > 0.0
    total_nm = sum(_moment_nm(rupture) for rupture in fields.values())
    assert total_nm == pytest.approx(
        moment_from_magnitude(loaded.source.magnitude), rel=1e-9
    )
    srf = read_rupture(tmp_path / "joint.srf")
    assert len(srf.planes) == 1 + section.geometry.planes


def test_one_name_in_two_files_is_refused():
    surface = CFM / "Hikurangi.ts.gz"
    with pytest.raises(
        RuptureGeneratorError,
        match=r"^geometry\.path: .*Hikurangi\.ts\.gz names \['Hikurangi'\], which an "
        "earlier file names too",
    ):
        rupture_config.build(_loaded("hikurangi", path=(surface, surface)))


def test_a_surface_outside_the_frame_is_refused():
    # Read in a frame for Utah, NZTM's coordinates land far from its area of use.
    with pytest.raises(
        RuptureGeneratorError, match=r"EPSG:32612 .* the faults 'Hikurangi' lie outside"
    ):
        rupture_config.build(_loaded("hikurangi", crs="EPSG:32612"))


def test_ventura_slips_up_its_sheet_where_the_flat_dips_back():
    loaded = rupture_config.load(EXAMPLES / "ventura.toml")
    loaded = dataclasses.replace(
        loaded, geometry=dataclasses.replace(loaded.geometry, spacing_km=1.0)
    )
    chart = rupture_config.build(loaded).realisation["Ventura"]
    strike, dip = chart.strike, np.radians(chart.dip_deg)
    rake = np.radians(chart.rake_from_strike(np.full(chart.cells, 90.0)))
    # Plan components of slip, from the strike, dip and rake an SRF records.
    right = np.stack([strike[..., 1], -strike[..., 0]], -1)
    slip = np.cos(rake)[..., None] * strike
    slip -= (np.sin(rake) * np.cos(dip))[..., None] * right
    up_chart = (chart.nodes[:-1, :-1] - chart.nodes[1:, :-1])[..., :2]
    on_fault = chart.occupied
    against_strike = np.sum(-right * up_chart, axis=-1) < 0.0
    assert against_strike[on_fault].mean() > 0.1
    assert np.all(np.sum(slip * up_chart, axis=-1)[on_fault] > 0.0)
