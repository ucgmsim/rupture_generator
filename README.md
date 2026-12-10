# Rupture Generator
[![DOI](https://zenodo.org/badge/1302333750.svg)](https://doi.org/10.5281/zenodo.23384099)

![Slip on the seven faults of the Beavan rupture of the 2010 Darfield earthquake, seen from the south](https://raw.githubusercontent.com/ucgmsim/rupture_generator/master/docs/images/beavan_slip.png)

*One draw of `examples/beavan.toml`: the 2010 Mw 7.1 Darfield earthquake on the seven
faults of [Beavan et al. (2012)](https://doi.org/10.1080/00288306.2012.697472),
gridded at 0.1 km and seen from the south at true scale. Darker is more slip, and the
black lines are the rupture front every five seconds. The rupture starts on the
Charing Cross fault and triggers the other six in a fixed order, each drawing its own
slip field and scaling it to its own magnitude. `just hero` draws it again.*

Kinematic rupture models for ground-motion simulation. Given a fault system and its
magnitudes, the generator draws a slip distribution and works out when each subfault
starts and how long it slips for. The result is a fields file, which holds every
subfault's fields and slip-rate pulse and exports to an SRF, or an SRF directly.

Built on the Graves and Pitarka generator
([2010](https://doi.org/10.1785/0120100057),
[2015](https://doi.org/10.1785/0220140101),
[2016](https://doi.org/10.1785/0120160088)), loosely based on the
[SCEC BBP platform](https://github.com/SCECcode/bbp).

---

## Build

The hot kernels are a Rust extension, built with
[setuptools-rust](https://github.com/PyO3/setuptools-rust). Requires Python 3.12 or
newer and a stable Rust toolchain.

```sh
uv sync                 # creates a venv and builds the Rust extension
uv sync --all-extras    # everything below too
```

| Extra   | Installs                      | Needed for              |
|---------|-------------------------------|-------------------------|
| `vis`   | rerun-sdk                     | `rupture-view`          |
| `test`  | pytest, hypothesis            | the test suite          |
| `bench` | pytest-benchmark              | `just bench`            |

---

## Quick start

```sh
uv run rupture-generator examples/alpine_hope.toml alpine_hope.h5
uv run rupture-view alpine_hope.h5
```

A rupture is one TOML file next to its fault geometry: GeoJSON sections, GOCAD TSurf
surfaces, or both. The fields file's root attributes
record the run: the config with every default written out, and the software and
inputs it ran with.

`examples/` holds past earthquakes, hazard-model scenarios and hypothetical
scenarios, each with the source of its fault geometry. Their parameters are illustrative: no example tunes them to
match the observations of its earthquake.

| Example            | Rupture                                  | Geometry from                                                                                                                                                            |
|--------------------|------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `landers.toml`     | 1992 Mw 7.28 Landers earthquake          | [Wald and Heaton (1994)](https://doi.org/10.1785/BSSA0840030668), SRCMOD s1992LANDER01WALD                                                                               |
| `northridge.toml`  | 1994 Mw 6.8 Northridge earthquake        | [Wald, Heaton and Hudnut (1996)](https://doi.org/10.1785/BSSA08601BS49), SRCMOD s1994NORTHR01WALD                                                                       |
| `beavan.toml`      | 2010 Mw 7.1 Darfield earthquake          | [Beavan et al. (2012)](https://doi.org/10.1080/00288306.2012.697472)                                                                                                     |
| `colombia.toml`    | 2026 Mw 7.4 San José del Palmar, Colombia, earthquake, intermediate depth | USGS finite-fault model [us6000tjl2](https://earthquake.usgs.gov/earthquakes/eventpage/us6000tjl2/finite-fault), trimmed with [Somerville et al. (1999)](https://doi.org/10.1785/gssrl.70.1.59) |
| `venezuela.toml`   | 2026 Mw 7.5 Catia La Mar, Venezuela, earthquake | USGS finite-fault model [us6000t7zp](https://earthquake.usgs.gov/earthquakes/eventpage/us6000t7zp/finite-fault), trimmed with  [Somerville et al. (1999)](https://doi.org/10.1785/gssrl.70.1.59) |
| `alpine_hope.toml` | Alpine-Hope Mw 8.31 scenario, rupture 71072 of the 2022 NZ NSHM | [Gerstenberger et al. (2024)](https://doi.org/10.1785/0120230165), on the NZ Community Fault Model v1.0 of [Seebeck et al. (2024)](https://doi.org/10.1080/00288306.2023.2181362) |
| `hikurangi.toml`   | Hypothetical Mw 8.9 rupture of the whole Hikurangi subduction interface | The triangulated interface of the NZ Community Fault Model v1.0 of [Seebeck et al. (2024)](https://doi.org/10.1080/00288306.2023.2181362) |
| `puysegur.toml`    | Hypothetical Mw 8.5 rupture of the whole Puysegur subduction interface | The triangulated interface of the NZ Community Fault Model v1.0 of [Seebeck et al. (2024)](https://doi.org/10.1080/00288306.2023.2181362) |
| `maule.toml`       | 2010 Mw 8.8 Maule, Chile, earthquake     | Slab2 of [Hayes et al. (2018)](https://doi.org/10.1126/science.aat4723), cut to the outline of SRCMOD s2010MAULEC02HAYE of [Hayes (2017)](https://doi.org/10.1016/j.epsl.2017.04.003) by `examples/maule_surface.py` |

`crustal.toml` is a scenario Mw 6.2 on the Hope fault, and `two_faults.toml` and
`two_faults_segments.toml` are small made-up systems for testing.

`examples/from_realisation.py` converts a [workflow](https://github.com/ucgmsim/workflow) `realisation.json` into inputs for this repository.

[![Slip on the curved Maule interface beneath the Chilean coast, the camera circling it](https://raw.githubusercontent.com/ucgmsim/rupture_generator/master/docs/images/maule_orbit.gif)](https://app.rerun.io/version/0.38.1/?url=https://raw.githubusercontent.com/ucgmsim/rupture_generator/master/docs/maule.rrd)

*The 2010 Mw 8.8 Maule earthquake on the Slab2
interface, at 5 km resolution for visualisation purposes, with depth stretched three times and Chile's coastline from
[Natural Earth](https://www.naturalearthdata.com) at sea level. The black lines are the
rupture front every ten seconds. [Open it in Rerun's web viewer](https://app.rerun.io/version/0.38.1/?url=https://raw.githubusercontent.com/ucgmsim/rupture_generator/master/docs/maule.rrd) to see an interactive 3D model. Rupture definition is in `examples/maule.toml`*

---

## Command line

| Command                                   | Effect                                                |
|-------------------------------------------|-------------------------------------------------------|
| `rupture-generator rupture.toml out.h5`   | Draw a rupture and write its fields file, `.h5` or `.nc` |
| `rupture-to-srf out.h5 out.srf`           | Export a fields file's rupture as an SRF              |
| `rupture-generator rupture.toml out.srf`  | Draw a rupture and write its SRF directly             |
| `rupture-generator out.h5 out.srf`        | The same export as `rupture-to-srf`                   |
| `rupture-view out.h5`                     | Watch the rupture in Rerun, with the `vis` extra; an `.srf` works too |
| `rupture-view out.h5 --save out.rrd`      | Save a Rerun recording instead                        |

The fields file is the primary output: an xarray DataTree in HDF5, one group per
segment, binary and compressed. It holds every drawn field in double precision on
the segment's `(dip, strike)` grid, with the chart's nodes, each cell's WGS84
position, strike, dip and area, and each subfault's slip-rate pulse in single
precision, as an SRF holds it. Its `format_version` attribute names its layout,
and `rupture_generator/formats/fields.py` describes it. Any HDF5 or netCDF reader
opens it, and `xarray.open_datatree(path, engine="h5netcdf")` reads it whole.

An SRF is an export of it. `rupture-to-srf` writes the file's own pulses, and its
SRF is byte for byte the one `rupture-generator` writes directly from the same
draw. Both keep the run's record.

The rupture viewer can be used to see an interactive 3D visualisation of a generated rupture.

![The Rerun viewer at the end of the Venezuela example: final slip on its two segments, beside the rupture's statistics, its slip histogram and its moment rate](https://raw.githubusercontent.com/ucgmsim/rupture_generator/master/docs/images/rupture_viewer.png)

*`rupture-view` on the Venezuela example, the two segments of the 2026 Mw 7.5 Catia
La Mar earthquake's finite-fault model, 86.5 s in, once every subfault has slipped.
Slip builds up on `hot` as each subfault's pulse runs, while the panels on the left
give the rupture's statistics, the distribution of slip so far, and the moment rate.
The tabs switch the fault to onset, rise time, or rake; an SRF records no rise
time, so for one the viewer shows each pulse's duration instead. Rupture parameters in
this scenario are illustrative only and not fit to the actual event.*

---

## Configuration

Every table but `[geometry]`, `[hypocentre]`, `[medium]` and `[source]` is optional.

| Table                                                     | Sets                                                                                                                                          |
|-----------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------|
| `seed`                                                    | Rupture realisation seed.                                                                                                                     |
| `[geometry]`                                              | The fault files, their projected CRS, and the grid spacing (see below).                                                                       |
| `[hypocentre]`                                            | The segment the rupture starts on, and where on it (see below).                                                                              |
| `[medium]`                                                | A 1-D velocity model: layer bottoms, shear speed, density. More complex media (e.g. 3D velocity models) are expressed through the python API. |
| `[source]`                                                | `per_fault` magnitudes and rakes, or one `finite` magnitude shared between components (see below).                                            |
| `[propagation]`                                           | Which fault triggers which: `predetermined`, `sampled`, `likeliest`.                                                                          |
| `[slip]`, `[rise]`, `[rake]`, `[speed]`, `[perturbation]` | Each field model's settings.                                                                                                                  |
| `[pulse]`                                                 | Slip-rate sampling and shape parameters.                                                                                                      |
| `[segments.<name>]`                                       | Per-segment rupture field models.                                                                                                     |

Profiles, such as `[rise.factor]`, `[speed.factor]`, `[pulse.beta]` or a noise
family's `weight`, are `constant`, `ramp` or `profile` tables. A `ramp` or `profile`
is a function of one covariate of each cell, which `covariate` names, and depth
when it is absent.

| `covariate`        | Each cell's                                                                |
|--------------------|----------------------------------------------------------------------------|
| `depth_km`         | Depth below sea level, in km (the default)                                 |
| `dip_km`           | Distance down dip from the fault's up-dip edge, in km                      |
| `dip_fraction`     | How far from the up-dip edge to the down-dip edge, 0 to 1                  |
| `strike_km`        | Distance along strike from the fault's first end, in km                    |
| `strike_fraction`  | How far from the first end to the last, 0 to 1                             |
| `edge_distance_km` | Distance across the chart to the nearest edge of the fault, in km          |

The up-dip edge is the part of the fault's outline that faces up dip, the trench on
an interface. It excludes the fault's ends, however deep an oblique end starts. On
the chart, a column's top is on the up-dip edge when the column tops within 20 km to
either side run within 45° of strike. On Hikurangi, that keeps every column that
starts deeper than 20 km, on the oblique southern end, off the edge.

Each column's shallowest fault cell takes its distance across the chart to the
nearest stretch of that edge: half a cell where the column starts on the edge.
`dip_km` then grows down the column. `dip_fraction` is `dip_km` over `dip_km` plus the
distance up from the down-dip edge, found the same way. It is 0 at the up-dip edge
and 1 at the down-dip edge, and grows down every column. The strike pair is the same
along rows, from the fault's ends.

Every distance is across the chart at its spacing. On a curved interface that is the
unrolled sheet, to within its stretch of about 1%. Each fault of a rupture measures
from its own edges, and a cell off the fault takes the value of the fault cell
nearest it. On a plane, `dip_km` and `strike_km` are the distances from the top edge
and from the start of the trace.

A `ramp` takes a `centre` and a `half_width` in the covariate's units, and the values
`below` and `above` the ramp. A `profile` takes points `at` along the covariate and
the `values` there. A profile whose points all lie outside its covariate's range,
such as a ramp centred at 6.5 on `dip_fraction`, is refused.

```toml
# Graves & Pitarka's hybrid slip noise, crossfaded 30% of the way down dip rather
# than at 6.5 km depth.
[[slip.noise]]
relation = { strike_offset = 1.67, dip_exponent = 0.5, dip_offset = 1.69, dip_saturation = 6.3 }
weight = { type = "ramp", covariate = "dip_fraction", centre = 0.3, half_width = 0.1, below = 1.0, above = 0.0 }

[[slip.noise]]
weight = { type = "ramp", covariate = "dip_fraction", centre = 0.3, half_width = 0.1, below = 0.0, above = 1.0 }

# A front at half speed on the fault's edges, rising to full speed 3 km in.
[speed.factor]
type = "ramp"
covariate = "edge_distance_km"
centre = 1.5
half_width = 1.5
below = 0.5
above = 1.0
```

`[geometry] path` is one file or a list of them, relative to the config. A file
ending in `.ts` or `.ts.gz` is a GOCAD TSurf of triangle meshes, such as the NZ
Community Fault Model's subduction interfaces, in the coordinates of `crs`. Each
mesh is one segment, named by its header. The generator unrolls the mesh onto a flat
sheet and grids that sheet at `spacing_km`. Cells off the mesh never slip. Any other
file is GeoJSON fault sections. Every segment in every file needs a name of its own,
and a curved interface and planar crustal faults can then rupture together:

```toml
[geometry]
path = ["cfm/Hikurangi.ts.gz", "crustal.geojson"]
crs = "EPSG:2193"
spacing_km = 0.1
```

`[hypocentre]` names a segment and one position on it, in one of three forms.

| Keys                                | Position                                                    |
|-------------------------------------|-------------------------------------------------------------|
| `strike_km` and `dip_km`            | Distances along the chart's top row and down its first column |
| `strike_fraction` and `dip_fraction` | The same distances as fractions of the chart's extent        |
| `longitude_deg` and `latitude_deg`  | The cell of the fault nearest the point in plan              |

A curved interface's chart has a top row and first column partly off the fault, and
a longitude and latitude suits it better. A near-vertical fault stacks its cells in
plan, so give its hypocentre as distances or fractions. Whatever the form, the
position has to name a cell of the fault.

```toml
[hypocentre]
segment = "Hikurangi"
longitude_deg = 176.42
latitude_deg = -40.42
```

A `finite` source shares its moment between segments by the apportionment of Bradley
& Faulkner, *A kinematic rupture generator for multi-segment fault geometries*.
Segments group into components: two segments join when their faults come within 5 km
of each other below 5 km depth and their dips differ by less than 20°, and a chain of
joined segments forms one component. A component's share of the moment goes as
`μ_c A_c^(3/2)`, its rigidity-weighted area times the square root of its area. Within
a component, each segment's share goes as its own `μA`, so every segment of a
component has the same mean slip. An event of one component gets one mean slip
across all its segments.

```toml
[source]
type = "finite"
magnitude = 7.8
rake_deg = 175.0

# Left out, the apportionment is `reference`: the shares above, the same every run.
[source.apportionment]
type = "sampled"  # each component's moment drawn about its share from the seed
sigma_ln = 0.85   # its standard deviation in natural-log units, the default
```

The `sampled` apportionment multiplies each component's moment by a log-normal factor
and rescales the components to the event's moment. The shares within a component stay
fixed, so the mean slip within a component stays the same and no segment's moment can
reach zero. The draw has its own stream from the seed, so it leaves the random numbers
of every other draw, such as a `sampled` propagation's tree, as they were.
`[propagation.model]` is the jump model (Shaw & Dieterich, 2007). The model gives
every gap a probability that the rupture jumps it, which picks a `sampled` or
`likeliest` tree. It also sets the widest gap each jump can cross. Among the pairs of
parent and child cells no farther apart than that, the child starts at the one the
front gets to first. By default the generator draws this distance from the seed
(`reach = "sampled"`). With `reach = "reference"` the distance is the draw's mean,
`max(delta_km, gap) + d0_km`, capped at `max_jump_km`. Each child then starts at one
place given its parent's rupture, which suits a reference scenario on a predetermined
tree:

```toml
[propagation]
type = "predetermined"

[propagation.parents]
next = "bent"

[propagation.model]
reach = "reference"
```

The `reach` key changes only where and when each child starts, never which tree a
model picks.

`[rise]` follows genslip v5.6.3. The mean rise time is `slip_coefficient` (1.1 s/m)
times the mean slip, with Graves & Pitarka's dip-and-rake correction, and rise time is
proportional to slip (`slip_exponent = 1.0`). Before v5.6.3, genslip took the mean
from the cube root of the moment, and this generator's `coefficient` key did the same.
That key is gone, and loading a file that sets it fails.

---

## Python API

The Python API can be used to generate more complex ruptures. A typical invocation looks like,

```python
# Define the geometry (or "charts") for each rupture segment.
charts = {
    name: chart.subdivide(0.1)
    for name, chart in geometry_from_geojson(handle, crs).items()
}
# Sample a rupture path from the realisation. Realisation is an abstract
# description of a rupture at this point without sampled fields.
realisation = sample_path(Realisation(charts, crs), hypocentre, rng=rng)
# Define a medium, which defines the functions that are called to sample Vs and density.
medium = layered_medium(Layers(bottom_depth_km), shear_speed_km_s, density_g_cm3)
# Sample all rupture fields on the realisation using the default
# ``RuptureModel``. Complex cases can inject functions to override slip, rise,
# rake, or rupture timing perturbation, as well as the Eikonal solver.
ruptures = generate(realisation, medium, sources, RuptureModel(), seed=seed)
write_rupture(path, ruptures)
```

### Extending

A `RuptureModel` is five field models: `slip`, `rise`, `rake`, `speed` and
`perturbation`, the onset's displacement off the coherent front. Each is any
callable with the arguments its protocol in `rupture_generator.rupture.models`
states. The defaults are the Graves & Pitarka model, which the TOML file
configures. Its `pulse` holds the slip-rate sample interval and the pulse's
rising fraction, which every segment's SRF rows follow.

The generator hands each model a `SegmentContext`, the geometry, source and
media, and an independent RNG stream. The generator checks what each model
returns and computes the moment from the slip. It also solves the front and
blends the rupture perturbations in. It refuses a slip whose moment magnitude
lies more than 0.05 from the source's.

The underlying assumptions from the Graves and Pitarka method enter via latent fields under the NORTA framework. The slip latent distribution is used to correlate to the other fields. 

![Slip, rise time, rupture time and rake on one fault, with rise time and rupture time each shown as a share of slip plus independent noise](https://raw.githubusercontent.com/ucgmsim/rupture_generator/master/docs/images/slip_rise_rake.png)

*How the fields compose. Rise time is a share of slip plus independent noise with
slip's von Kármán spectrum, and rupture time adds both to the eikonal solution. Rake
draws from the same spectrum, independent of slip. The correlations are
illustrative, not the generator's defaults.*

As an example of extending this rupture generator, lets implement a prescribed slip field to the model. To do this we must implement a `SlipField` that returns the given slip, in metres, and the _derived_ latent distribution by Gaussian anamorphosis. A helper for this is implemented in `gaussian_anamorphosis`.

```python
import dataclasses

import numpy as np

from rupture_generator import (
    STATIONARY,
    SegmentContext,
    SlipField,
    embed,
    gaussian_anamorphosis,
)


@dataclasses.dataclass(frozen=True, eq=False)
class GivenSlip:
    """A slip from elsewhere, in metres, on the segment's cells."""

    slip_m: np.ndarray

    def __call__(self, context: SegmentContext, rng: np.random.Generator) -> SlipField:
        return SlipField(
            slip_m=self.slip_m,
            latent=gaussian_anamorphosis(self.slip_m, context.geometry.occupied),
            # The scores have no noise of their own; the stationary one is the
            # nearest, and it is what the other models' draws use.
            sampler=embed(STATIONARY, context.geometry, context.source.magnitude),
        )
```

You can then inject this given slip model, either to every fault, or to a specific fault in the rupture and let the rupture generator run the other faults.

```python
models = {name: RuptureModel() for name in realisation}
models["alpine"] = RuptureModel(slip=GivenSlip(inverted_slip_m))
ruptures = generate(realisation, medium, sources, models, seed=seed)
```

All other fields can be modified in the same manner.

A profile in the API is a function of position, such as `constant_field`, or a
`ChartField`, which a model reads on the chart by its `on_chart` method.
`covariate_ramp` and `covariate_profile` build one on a covariate, a name from the
table above or any function of the chart, such as a raster sampled at the cell
centres. `chart_field` makes any function of the chart a profile.

```python
from rupture_generator import (
    GENSLIP_SUZUKI_2022,
    CorrelatedRise,
    DrawnSlip,
    NoiseFamily,
    RuptureModel,
    chart_field,
    covariate_ramp,
    read_covariate,
)

# The hybrid slip noise, crossfaded 30% of the way down dip.
shallow = covariate_ramp("dip_fraction", 0.3, 0.1, 1.0, 0.0)
deep = covariate_ramp("dip_fraction", 0.3, 0.1, 0.0, 1.0)
slip = DrawnSlip(
    noise=(NoiseFamily(GENSLIP_SUZUKI_2022, weight=shallow), NoiseFamily(weight=deep))
)

# A covariate from elsewhere: interface coupling, a RegularGridInterpolator over a
# raster in the realisation's CRS, read at each cell's centre. Rise time doubles
# where the interface creeps.
creeping = covariate_ramp(
    lambda chart: coupling(chart.centres[..., :2]), 0.5, 0.2, 2.0, 1.0
)

# Anything else of the chart: rise time follows slip more closely down dip, but
# only where the fault dips less than 30 degrees.
gentle = chart_field(
    lambda chart: read_covariate(chart, "dip_fraction") * (chart.dip_deg < 30.0)
)

model = RuptureModel(
    slip=slip, rise=CorrelatedRise(factor=creeping, slip_weight=gentle)
)
```

---

## Testing

```sh
just test     # pytest, doctests, and the Rust suites
just lint     # ty, ruff, clippy, numpydoc
just bench    # the kernels, and every example end to end with its peak RSS
```

Tests state properties wherever one exists to state, with Hypothesis on the Python
side and `proptest` on the Rust side. Numbers quoted in docstrings are measurements,
and tests assert the ones that constrain behaviour. CI runs the benchmarks on every
pull request against the base branch and posts the comparison.

---

## Known limits

- The sampler refuses a grid whose circulant embedding exceeds
  `sampling.field.MAXIMUM_EMBEDDING_CELLS`, 134 million padded cells.
- Jumps cross along a straight line. A shear wave in a layered medium bends, and
  can arrive sooner along a fast layer than along the chord. Ray traced jumps
  are a planned addition.
- A curved interface writes as one SRF plane, so tools that read the plane headers as
  rectangles, such as `srf2stoch`, see one rectangle for the whole interface.
- A curved interface's grid is regular on the unrolled sheet and can't follow a
  curving strike. The correlation lengths' strike and dip axes turn from the local
  strike and dip by 28 degrees on the NZ Community Fault Model's Hikurangi interface
  and 13 on Puysegur, for all but the most turned twentieth of the area. Rake is
  measured from each cell's own strike and is unaffected.
- Where an interface lies nearly flat and its mesh dips locally the other way, the cell's
  strike turns by 180 degrees, and a constant rake slips that cell the opposite way:
  on the Hikurangi interface charted at 5 km, 1% of the area, at 3 km depth with
  dips under 1.3 degrees.
- A TSurf file must be in the config's `crs`.
- Aspects of the Graves and Pitarka method aren't yet implemented. The main
  holdout is roughness which is implemented in an upcoming release.
