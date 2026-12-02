"""Kinematic rupture generation.

The library is plain data and plain functions, and the usual run is five calls::

    charts = {name: chart.subdivide(0.1) for name, chart in
              geometry_from_geojson(handle, crs).items()}
    realisation = sample_path(Realisation(charts, crs), hypocentre, rng=rng)
    medium = layered_medium(Layers(bottom_depth_km), shear_speed_km_s, density_g_cm3)
    drawn = generate(realisation, medium, sources, RuptureModel(), seed=seed)
    write_rupture(path, drawn)

:func:`write_fields` stores the draw instead, as a compressed HDF5 file of its fields
in double precision and its slip-rate pulses in single precision, and
:func:`~rupture_generator.formats.fields.fields_to_srf` exports the SRF from it with
the file's own pulses.

:mod:`rupture_generator.config` builds the same inputs from a TOML file, and the
command line runs that file. :func:`embed` keeps the last 128 noise embeddings, two
or three per segment, so drawing a fault system again reuses every one.
``embed.cache_clear()`` releases them.
"""

from importlib.metadata import version

from rupture_generator.errors import RuptureGeneratorError
from rupture_generator.formats.fields import read_fields, write_fields
from rupture_generator.formats.srf import write_rupture
from rupture_generator.geometry import Geometry, Segment, geometry_from_geojson
from rupture_generator.rupture.covariates import (
    COVARIATES,
    ChartField,
    Covariate,
    CovariateField,
    chart_field,
    covariate_profile,
    covariate_ramp,
    read_covariate,
)
from rupture_generator.rupture.generator import (
    JumpRule,
    JumpSeed,
    SegmentRupture,
    first_arrival,
    generate,
    generate_segment,
)
from rupture_generator.rupture.medium import (
    Layers,
    Medium,
    SpatialField,
    constant_field,
    interpolated_field,
    layered_field,
    layered_medium,
    ramp_field,
)
from rupture_generator.rupture.models import (
    GP_HYBRID,
    STATIONARY,
    CorrelatedPerturbation,
    CorrelatedRise,
    Drawn,
    DrawnSlip,
    GaussianRake,
    NoiseFamily,
    Perturbation,
    PerturbationModel,
    PulseSettings,
    RakeModel,
    RiseModel,
    RuptureModel,
    SegmentContext,
    ShearFractionSpeed,
    SlipField,
    SlipModel,
    SpeedModel,
    embed,
    gaussian_anamorphosis,
)
from rupture_generator.rupture.propagator import JumpModel, likeliest_path, sample_path
from rupture_generator.rupture.realisation import Hypocentre, Realisation
from rupture_generator.rupture.source import (
    GENSLIP_MAI_BEROZA,
    GENSLIP_SKARLATOUDIS_2016,
    GENSLIP_SUZUKI_2022,
    MAI_BEROZA,
    MOMENT_SIGMA_LN,
    SKARLATOUDIS_2016,
    SUZUKI_2022,
    CorrelationRelation,
    SegmentSource,
    component_weights,
    magnitude_from_moment,
    moment_components,
    moment_from_magnitude,
    rigidity_weighted_areas,
    segment_source,
    split_moment,
)

__version__ = version("rupture-generator")
"""The installed version, from the latest git tag when it was built."""

__all__ = [
    "COVARIATES",
    "GENSLIP_MAI_BEROZA",
    "GENSLIP_SKARLATOUDIS_2016",
    "GENSLIP_SUZUKI_2022",
    "GP_HYBRID",
    "MAI_BEROZA",
    "MOMENT_SIGMA_LN",
    "SKARLATOUDIS_2016",
    "STATIONARY",
    "SUZUKI_2022",
    "ChartField",
    "CorrelatedPerturbation",
    "CorrelatedRise",
    "CorrelationRelation",
    "Covariate",
    "CovariateField",
    "Drawn",
    "DrawnSlip",
    "GaussianRake",
    "Geometry",
    "Hypocentre",
    "JumpModel",
    "JumpRule",
    "JumpSeed",
    "Layers",
    "Medium",
    "NoiseFamily",
    "Perturbation",
    "PerturbationModel",
    "PulseSettings",
    "RakeModel",
    "Realisation",
    "RiseModel",
    "RuptureGeneratorError",
    "RuptureModel",
    "Segment",
    "SegmentContext",
    "SegmentRupture",
    "SegmentSource",
    "ShearFractionSpeed",
    "SlipField",
    "SlipModel",
    "SpatialField",
    "SpeedModel",
    "chart_field",
    "component_weights",
    "constant_field",
    "covariate_profile",
    "covariate_ramp",
    "embed",
    "first_arrival",
    "gaussian_anamorphosis",
    "generate",
    "generate_segment",
    "geometry_from_geojson",
    "interpolated_field",
    "layered_field",
    "layered_medium",
    "likeliest_path",
    "magnitude_from_moment",
    "moment_components",
    "moment_from_magnitude",
    "ramp_field",
    "read_covariate",
    "read_fields",
    "rigidity_weighted_areas",
    "sample_path",
    "segment_source",
    "split_moment",
    "write_fields",
    "write_rupture",
]
