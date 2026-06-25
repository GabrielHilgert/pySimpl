"""pySimpl: NumPy-based polyline simplification algorithms."""

from .core import (
    as_points,
    flatten,
    point_line_distance,
    point_segment_distance,
    nth_point,
    radial_distance,
    perpendicular_distance,
    reumann_witkam,
    opheim,
    lang,
    douglas_peucker,
    douglas_peucker_n,
    simplify,
)

__version__ = "0.1.0"

__all__ = [
    "as_points",
    "flatten",
    "point_line_distance",
    "point_segment_distance",
    "nth_point",
    "radial_distance",
    "perpendicular_distance",
    "reumann_witkam",
    "opheim",
    "lang",
    "douglas_peucker",
    "douglas_peucker_n",
    "simplify",
]
