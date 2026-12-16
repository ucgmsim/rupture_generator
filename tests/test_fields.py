import dataclasses
import itertools
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import xarray as xr

from rupture_generator import Geometry, Realisation, RuptureGeneratorError
from rupture_generator.cli import main, to_srf
from rupture_generator.formats.fields import (
    FORMAT_VERSION,
    fields_to_srf,
    read_fields,
    write_fields,
)
from rupture_generator.formats.srf import read_rupture, write_rupture

from .conftest import srf_body


@pytest.fixture(scope="module")
def fields_path(tmp_path_factory, ruptures):
    path = tmp_path_factory.mktemp("fields") / "rupture.h5"
    write_fields(path, ruptures)
    return path


def test_the_srf_from_stored_fields_is_the_srf_from_the_draw(
    tmp_path, fields_path, srf_path
):
    again = tmp_path / "again.srf"
    fields_to_srf(fields_path, again)
    assert again.read_bytes() == srf_path.read_bytes()


def test_the_reader_restores_the_realisation(fields_path, ruptures):
    restored = read_fields(fields_path)
    assert list(restored) == list(ruptures)
    assert dict(restored.tree) == dict(ruptures.tree)
    assert restored.hypocentre == ruptures.hypocentre
    assert restored.crs == ruptures.crs
    for name, rupture in ruptures.items():
        back = restored[name]
        np.testing.assert_array_equal(back.geometry.nodes, rupture.geometry.nodes)
        assert back.geometry.plane_cells == rupture.geometry.plane_cells
        np.testing.assert_array_equal(back.roughness_km, rupture.roughness_km)
        np.testing.assert_array_equal(back.slip_m, rupture.slip_m)
        np.testing.assert_array_equal(back.speed_km_s, rupture.speed_km_s)
        assert back.beta is not None
        np.testing.assert_array_equal(back.beta, rupture.beta)
        assert back.statistics == rupture.statistics
        assert back.dt_s == rupture.dt_s


def test_each_segment_is_a_group_with_units(fields_path, ruptures):
    with xr.open_datatree(fields_path, engine="h5netcdf") as tree:
        assert list(tree.dataset["segment"].values) == list(ruptures)
        for name, rupture in ruptures.items():
            group = tree[name].dataset
            assert group["slip_m"].dims == ("dip", "strike")
            assert group["slip_m"].shape == rupture.geometry.cells
            assert group["slip_m"].attrs["units"] == "m"
            np.testing.assert_array_equal(
                group["centres_km"].values, rupture.geometry.centres
            )


def test_a_lone_segment_without_a_tree_or_pulse_shape_round_trips(tmp_path, ruptures):
    name = ruptures.hypocentre.segment
    impulses = dataclasses.replace(ruptures[name], beta=None)
    alone = Realisation({name: impulses}, ruptures.crs, ruptures.hypocentre)
    path = tmp_path / "alone.nc"
    write_fields(path, alone)
    stored = read_fields(path)
    assert stored[name].beta is None
    assert not stored.tree
    np.testing.assert_array_equal(stored[name].onset_s, alone[name].onset_s)


def test_a_segment_name_with_a_slash_is_refused(tmp_path, ruptures):
    renamed = {f"a/{name}": rupture for name, rupture in ruptures.items()}
    with pytest.raises(RuptureGeneratorError, match="group"):
        write_fields(tmp_path / "slash.h5", Realisation(renamed, ruptures.crs))


@pytest.mark.parametrize("new", ["segment", "parent", "..", ".", ""])
def test_a_segment_name_that_is_not_a_group_name_is_refused(tmp_path, ruptures, new):
    name = ruptures.hypocentre.segment
    hypocentre = dataclasses.replace(ruptures.hypocentre, segment=new)
    alone = Realisation({new: ruptures[name]}, ruptures.crs, hypocentre, {new: None})
    path = tmp_path / "reserved.h5"
    with pytest.raises(RuptureGeneratorError, match="group"):
        write_fields(path, alone)
    assert not path.exists()


def test_a_file_without_the_fields_is_a_rupture_error(tmp_path):
    path = tmp_path / "other.h5"
    xr.Dataset({"x": ("y", [1.0])}).to_netcdf(path, engine="h5netcdf")
    with pytest.raises(RuptureGeneratorError, match="not a fields file"):
        read_fields(path)


def test_the_cli_writes_fields_that_make_its_srf(tmp_path, coarse_example):
    direct, fields, made = (tmp_path / name for name in ("a.srf", "a.h5", "b.srf"))
    assert main([str(coarse_example), str(direct)]) == 0
    assert main([str(coarse_example), str(fields)]) == 0
    assert main([str(fields), str(made)]) == 0
    assert srf_body(made) == srf_body(direct)
    # The SRFs and the fields file keep their records inside them, not beside them.
    assert sorted(tmp_path.iterdir()) == sorted([coarse_example, direct, fields, made])


@pytest.mark.parametrize(
    ("source", "output"), [("coarse.toml", "out.txt"), ("in.h5", "out.h5")]
)
def test_the_cli_refuses_an_output_it_cannot_write(
    tmp_path, capsys, coarse_example, source, output
):
    assert main([str(tmp_path / source), str(tmp_path / output)]) == 2
    assert str(tmp_path / output) in capsys.readouterr().err


def _srf_order(rupture, grid):
    """A cell grid's values at the occupied cells, in the order an SRF writes them."""
    geometry = rupture.geometry
    edges = np.cumsum([0, *geometry.plane_cells])
    return np.concatenate(
        [grid[:, a:b][geometry.occupied[:, a:b]] for a, b in itertools.pairwise(edges)]
    )


def _stored_rows(group, rupture):
    """Each occupied cell's stored pulse, in SRF point order."""
    offset = _srf_order(rupture, group["pulse_offset"].values)
    samples = _srf_order(rupture, group["pulse_samples"].values)
    rates = group["slip_rate_m_s"].values
    return [rates[o : o + n] for o, n in zip(offset, samples, strict=True)]


def _srf_rows(path):
    """Each SRF point's slip-rate row, in metres per second."""
    read = read_rupture(path)
    return [read.pulses_m_s[a:b] for a, b in itertools.pairwise(read.pulse_offsets)]


def _copy(source, tmp_path, name="copy.h5"):
    copy = tmp_path / name
    shutil.copy(source, copy)
    return copy


@pytest.fixture(scope="module")
def holed_ruptures(ruptures):
    """The fixture's draw with cells off the fault on each segment."""
    segments = {}
    for name, rupture in ruptures.items():
        geometry = rupture.geometry
        occupied = geometry.occupied.copy()
        occupied[0, : occupied.shape[1] // 3] = False
        occupied[occupied.shape[0] // 2, occupied.shape[1] // 2] = False
        segments[name] = dataclasses.replace(
            rupture, geometry=Geometry(geometry.nodes, occupied, geometry.plane_cells)
        )
    return Realisation(segments, ruptures.crs, ruptures.hypocentre, ruptures.tree)


def test_the_file_records_its_format_version(fields_path):
    with h5py.File(fields_path) as handle:
        assert handle.attrs["format_version"] == FORMAT_VERSION == 2


def test_a_file_without_a_format_version_is_refused(tmp_path, fields_path):
    copy = _copy(fields_path, tmp_path)
    with h5py.File(copy, "a") as handle:
        del handle.attrs["format_version"]
    with pytest.raises(RuptureGeneratorError, match="not a fields file"):
        read_fields(copy)


def test_a_file_without_its_pulses_is_refused(tmp_path, fields_path):
    copy = _copy(fields_path, tmp_path)
    segment = next(iter(read_fields(copy)))
    with h5py.File(copy, "a") as handle:
        del handle[f"{segment}/slip_rate_m_s"]
    with pytest.raises(RuptureGeneratorError, match="not a fields file"):
        fields_to_srf(copy, tmp_path / "out.srf")


def test_a_file_from_a_later_format_version_is_refused(tmp_path, fields_path):
    copy = _copy(fields_path, tmp_path)
    with h5py.File(copy, "a") as handle:
        handle.attrs["format_version"] = FORMAT_VERSION + 1
    with pytest.raises(RuptureGeneratorError, match="version 2"):
        read_fields(copy)


def test_the_geographic_variables_are_what_the_srf_records(
    fields_path, srf_path, ruptures
):
    read = read_rupture(srf_path)
    stored = {"lon_deg": [], "lat_deg": [], "strike_deg": [], "dip_deg": []}
    area_m2 = []
    with xr.open_datatree(fields_path, engine="h5netcdf") as tree:
        for name, rupture in ruptures.items():
            group = tree[name].dataset
            for variable, values in stored.items():
                assert group[variable].dims == ("dip", "strike")
                assert group[variable].attrs["units"].startswith("degree")
                values.append(_srf_order(rupture, group[variable].values))
            assert group["area_km2"].attrs["units"] == "km2"
            area_m2.append(_srf_order(rupture, group["area_km2"].values) * 1.0e6)
    for variable, values in stored.items():
        np.testing.assert_allclose(
            np.concatenate(values), getattr(read, variable), rtol=1e-6
        )
    np.testing.assert_allclose(np.concatenate(area_m2), read.area_m2, rtol=1e-6)


@pytest.mark.parametrize("draw", ["ruptures", "holed_ruptures"])
def test_each_stored_pulse_is_its_srf_points_slip_rate(request, tmp_path, draw):
    realisation = request.getfixturevalue(draw)
    fields, direct = tmp_path / "rupture.h5", tmp_path / "rupture.srf"
    write_fields(fields, realisation)
    write_rupture(direct, realisation)
    stored = []
    with xr.open_datatree(fields, engine="h5netcdf") as tree:
        for name, rupture in realisation.items():
            assert rupture.beta is not None
            group = tree[name].dataset
            assert group["slip_rate_m_s"].dims == ("sample",)
            assert group["slip_rate_m_s"].dtype == np.float32
            assert group["slip_rate_m_s"].attrs["units"] == "m s-1"
            samples = group["pulse_samples"].values
            assert samples.sum() == group["slip_rate_m_s"].size
            np.testing.assert_array_equal(
                group["pulse_offset"].values.ravel(),
                np.cumsum(samples) - samples.ravel(),
            )
            assert not samples[~rupture.geometry.occupied].any()
            stored.extend(_stored_rows(group, rupture))
    from_srf = _srf_rows(direct)
    assert len(stored) == len(from_srf)
    for ours, theirs in zip(stored, from_srf, strict=True):
        np.testing.assert_allclose(ours, theirs, rtol=1e-6)
    converted = tmp_path / "converted.srf"
    fields_to_srf(fields, converted)
    assert converted.read_bytes() == direct.read_bytes()


def test_conversion_writes_the_files_own_pulses(tmp_path, fields_path, srf_path):
    copy = _copy(fields_path, tmp_path)
    segment = next(iter(read_fields(copy)))
    with h5py.File(copy, "a") as handle:
        handle[f"{segment}/slip_rate_m_s"][...] *= np.float32(2.0)
    converted = tmp_path / "doubled.srf"
    fields_to_srf(copy, converted)
    doubled = [a.astype(float) for a in _srf_rows(converted)]
    original = [a.astype(float) for a in _srf_rows(srf_path)]
    assert any(
        np.allclose(d, 2.0 * o, rtol=1e-6) and o.any()
        for d, o in zip(doubled, original, strict=True)
    )
    assert any(
        np.allclose(d, o, rtol=1e-6) and o.any()
        for d, o in zip(doubled, original, strict=True)
    )


def test_pulses_that_do_not_run_end_to_end_are_refused(tmp_path, fields_path):
    copy = _copy(fields_path, tmp_path)
    segment = next(iter(read_fields(copy)))
    with h5py.File(copy, "a") as handle:
        samples = handle[f"{segment}/pulse_samples"]
        changed = samples[...]
        changed.flat[np.flatnonzero(changed)[0]] += 1
        samples[...] = changed
    with pytest.raises(RuptureGeneratorError, match=segment):
        fields_to_srf(copy, tmp_path / "out.srf")


def test_a_failed_write_leaves_the_existing_file(tmp_path, ruptures, monkeypatch):
    path = tmp_path / "rupture.h5"
    path.write_bytes(b"an earlier file")

    def fail(self, filepath, **kwargs):
        Path(filepath).write_bytes(b"half a file")
        raise OSError("disk full")

    monkeypatch.setattr(xr.DataTree, "to_netcdf", fail)
    with pytest.raises(OSError, match="disk full"):
        write_fields(path, ruptures)
    assert path.read_bytes() == b"an earlier file"
    assert list(tmp_path.iterdir()) == [path]


def test_rupture_to_srf_writes_the_direct_srf(tmp_path, fields_path, srf_path):
    out = tmp_path / "out.srf"
    assert to_srf([str(fields_path), str(out)]) == 0
    assert out.read_bytes() == srf_path.read_bytes()


def test_rupture_to_srf_refuses_a_file_that_is_not_fields(
    tmp_path, capsys, coarse_example
):
    assert to_srf([str(coarse_example), str(tmp_path / "out.srf")]) == 2
    assert capsys.readouterr().err.startswith("rupture-to-srf: ")
    assert not (tmp_path / "out.srf").exists()


HEAVY_IMPORTS_PROBE = (
    "import sys, rupture_generator.cli; "
    "print(sorted({'xarray', 'pandas', 'h5netcdf'} & set(sys.modules)))"
)


def test_drawing_an_srf_does_not_import_xarray():
    # xarray and pandas take about a third of a second and 85 MiB to import, and an
    # SRF run never needs them. Only reading or writing a fields file does.
    loaded = subprocess.run(
        [
            sys.executable,
            "-c",
            HEAVY_IMPORTS_PROBE,
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert loaded == "[]"
