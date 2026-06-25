"""
pySimpl.py

Pure-Python/Numpy polyline simplification routines inspired by psimpl.

Implemented algorithms:
    - nth_point
    - radial_distance
    - perpendicular_distance
    - reumann_witkam
    - opheim
    - lang
    - douglas_peucker
    - douglas_peucker_n

Input:
    points can be:
        - array-like with shape (n_points, dim), e.g. [(x, y), ...]
        - flat coordinate array, e.g. [x1, y1, x2, y2, ...], if dim is provided

Output:
    numpy.ndarray with shape (m_points, dim)

Notes:
    - Endpoints are kept by all simplification routines.
    - Distances are Euclidean and work for 2D, 3D, or any dimension.
    - Tolerances are normal distance units, not squared units.
"""

from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np


ArrayLike = Iterable[Sequence[float]]


def as_points(points: ArrayLike, dim: Optional[int] = None) -> np.ndarray:
    """Return points as a float numpy array with shape (n_points, dim)."""
    arr = np.asarray(points, dtype=float)

    if arr.ndim == 1:
        if dim is None:
            raise ValueError("dim must be provided when input points are flat coordinates")
        if dim <= 0:
            raise ValueError("dim must be positive")
        if arr.size % dim != 0:
            raise ValueError("flat coordinate array size must be a multiple of dim")
        arr = arr.reshape((-1, dim))

    if arr.ndim != 2:
        raise ValueError("points must be a 2D array or a flat coordinate array with dim")
    if arr.shape[0] == 0:
        return arr.copy()
    if arr.shape[1] == 0:
        raise ValueError("point dimension must be positive")

    return arr.copy()


def flatten(points: ArrayLike, dim: Optional[int] = None) -> np.ndarray:
    """Return points as a flat coordinate array."""
    return as_points(points, dim=dim).ravel()


def _copy_if_invalid(points: np.ndarray, *positive_values: float) -> Optional[np.ndarray]:
    if len(points) < 3:
        return points.copy()
    for value in positive_values:
        if value is None or value <= 0:
            return points.copy()
    return None


def _dist2_point_point(a: np.ndarray, b: np.ndarray) -> float:
    d = a - b
    return float(np.dot(d, d))


def _dist2_point_line(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Squared distance from point p to the infinite line through a-b."""
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom == 0.0:
        return _dist2_point_point(p, a)
    ap = p - a
    proj = float(np.dot(ap, ab)) / denom
    closest = a + proj * ab
    return _dist2_point_point(p, closest)


def _dist2_point_ray(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Squared distance from point p to ray a -> b."""
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom == 0.0:
        return _dist2_point_point(p, a)
    ap = p - a
    proj = float(np.dot(ap, ab)) / denom
    if proj <= 0.0:
        return _dist2_point_point(p, a)
    closest = a + proj * ab
    return _dist2_point_point(p, closest)


def _dist2_point_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Squared distance from point p to segment a-b."""
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom == 0.0:
        return _dist2_point_point(p, a)
    ap = p - a
    t = float(np.dot(ap, ab)) / denom
    t = max(0.0, min(1.0, t))
    closest = a + t * ab
    return _dist2_point_point(p, closest)


def point_line_distance(points: ArrayLike, p1: Sequence[float], p2: Sequence[float], *, dim: Optional[int] = None) -> np.ndarray:
    """Distance from one or more points to the infinite line through p1-p2."""
    pts = as_points(points, dim=dim)
    a = np.asarray(p1, dtype=float)
    b = np.asarray(p2, dtype=float)
    return np.sqrt(np.array([_dist2_point_line(p, a, b) for p in pts]))


def point_segment_distance(points: ArrayLike, p1: Sequence[float], p2: Sequence[float], *, dim: Optional[int] = None) -> np.ndarray:
    """Distance from one or more points to segment p1-p2."""
    pts = as_points(points, dim=dim)
    a = np.asarray(p1, dtype=float)
    b = np.asarray(p2, dtype=float)
    return np.sqrt(np.array([_dist2_point_segment(p, a, b) for p in pts]))


def nth_point(points: ArrayLike, n: int, *, dim: Optional[int] = None) -> np.ndarray:
    """Keep the first point, every nth following point, and the last point."""
    pts = as_points(points, dim=dim)
    if len(pts) <= 2 or n <= 0:
        return pts.copy()

    idx = list(range(0, len(pts), n))
    if idx[-1] != len(pts) - 1:
        idx.append(len(pts) - 1)
    return pts[idx].copy()


def radial_distance(points: ArrayLike, tol: float, *, dim: Optional[int] = None) -> np.ndarray:
    """
    O(n) radial distance simplification.

    Starting from a key point, remove following points while their radial
    distance from that key is smaller than tol. The first point beyond tol
    becomes the next key.
    """
    pts = as_points(points, dim=dim)
    invalid = _copy_if_invalid(pts, tol)
    if invalid is not None:
        return invalid

    tol2 = tol * tol
    out = [pts[0]]
    key = pts[0]

    for i in range(1, len(pts) - 1):
        if _dist2_point_point(pts[i], key) >= tol2:
            out.append(pts[i])
            key = pts[i]

    out.append(pts[-1])
    return np.vstack(out)


def perpendicular_distance(points: ArrayLike, tol: float, *, repeat: int = 1, dim: Optional[int] = None) -> np.ndarray:
    """
    Perpendicular Distance simplification.

    For each candidate middle point, calculate its distance to the segment
    formed by its left and right neighbors. If the distance is below tol, remove
    it and jump two vertices forward. Otherwise, keep it and move one vertex.
    Multiple passes can reduce more than 50% of points.
    """
    pts = as_points(points, dim=dim)
    invalid = _copy_if_invalid(pts, tol)
    if invalid is not None or repeat <= 0:
        return pts.copy()

    tol2 = tol * tol
    current = pts

    for _ in range(repeat):
        if len(current) <= 2:
            break

        out = [current[0]]
        i = 1
        while i < len(current) - 1:
            d2 = _dist2_point_segment(current[i], current[i - 1], current[i + 1])
            if d2 >= tol2:
                out.append(current[i])
                i += 1
            else:
                i += 2

        out.append(current[-1])
        new = np.vstack(out)
        if len(new) == len(current):
            current = new
            break
        current = new

    return current.copy()


def reumann_witkam(points: ArrayLike, tol: float, *, dim: Optional[int] = None) -> np.ndarray:
    """
    O(n) Reumann-Witkam simplification.

    A strip of width 2*tol is defined around a line through the current key and
    the next point. Points inside the strip are removed. When a point leaves the
    strip, the previous point becomes the new key.
    """
    pts = as_points(points, dim=dim)
    invalid = _copy_if_invalid(pts, tol)
    if invalid is not None:
        return invalid

    tol2 = tol * tol
    n = len(pts)
    out = [pts[0]]
    key = 0

    while key < n - 1:
        if key == n - 2:
            break

        line_a = pts[key]
        line_b = pts[key + 1]
        i = key + 2

        while i < n and _dist2_point_line(pts[i], line_a, line_b) <= tol2:
            i += 1

        if i >= n:
            break

        new_key = i - 1
        if new_key == key:
            new_key = key + 1

        out.append(pts[new_key])
        key = new_key

    if not np.array_equal(out[-1], pts[-1]):
        out.append(pts[-1])
    return np.vstack(out)


def opheim(points: ArrayLike, min_tol: float, max_tol: float, *, dim: Optional[int] = None) -> np.ndarray:
    """
    O(n) Opheim simplification.

    Constrained Reumann-Witkam variant. A ray is defined from the current key to
    the last point still inside min_tol radial distance. If no such point exists,
    the ray is defined using the next point. A new key is found when either:
        - perpendicular distance to the ray exceeds min_tol, or
        - radial distance from the key exceeds max_tol.
    """
    pts = as_points(points, dim=dim)
    invalid = _copy_if_invalid(pts, min_tol, max_tol)
    if invalid is not None:
        return invalid
    if max_tol < min_tol:
        raise ValueError("max_tol must be >= min_tol")

    min2 = min_tol * min_tol
    max2 = max_tol * max_tol
    n = len(pts)
    out = [pts[0]]
    key = 0

    while key < n - 1:
        if key == n - 2:
            break

        i = key + 1
        last_inside = None
        while i < n and _dist2_point_point(pts[i], pts[key]) <= min2:
            last_inside = i
            i += 1

        ray_idx = last_inside if last_inside is not None else key + 1
        ray_a = pts[key]
        ray_b = pts[ray_idx]

        j = max(ray_idx + 1, key + 2)
        while j < n:
            d_perp2 = _dist2_point_ray(pts[j], ray_a, ray_b)
            d_rad2 = _dist2_point_point(pts[j], pts[key])
            if d_perp2 > min2 or d_rad2 > max2:
                break
            j += 1

        if j >= n:
            break

        new_key = j - 1
        if new_key <= key:
            new_key = key + 1

        out.append(pts[new_key])
        key = new_key

    if not np.array_equal(out[-1], pts[-1]):
        out.append(pts[-1])
    return np.vstack(out)


def lang(points: ArrayLike, tol: float, look_ahead: int, *, dim: Optional[int] = None) -> np.ndarray:
    """
    Lang simplification.

    Uses a fixed-size search region. If any intermediate point is farther than
    tol from the segment joining the region endpoints, the region is shrunk from
    the end until all intermediate points fit, or until only two points remain.
    """
    pts = as_points(points, dim=dim)
    invalid = _copy_if_invalid(pts, tol, look_ahead)
    if invalid is not None:
        return invalid

    look_ahead = int(look_ahead)
    if look_ahead < 2:
        return pts.copy()

    tol2 = tol * tol
    n = len(pts)
    out = [pts[0]]
    start = 0

    while start < n - 1:
        end = min(start + look_ahead, n - 1)

        while end > start + 1:
            ok = True
            for i in range(start + 1, end):
                if _dist2_point_segment(pts[i], pts[start], pts[end]) > tol2:
                    ok = False
                    break
            if ok:
                break
            end -= 1

        out.append(pts[end])
        start = end

    return np.vstack(out)


def douglas_peucker(points: ArrayLike, tol: float, *, dim: Optional[int] = None, radial_prepass: bool = True) -> np.ndarray:
    """
    Douglas-Peucker simplification using point-to-segment distance.

    By default, it applies radial_distance first, matching psimpl's speed-up.
    Set radial_prepass=False for vanilla Douglas-Peucker.
    """
    pts = as_points(points, dim=dim)
    invalid = _copy_if_invalid(pts, tol)
    if invalid is not None:
        return invalid

    work = radial_distance(pts, tol) if radial_prepass else pts.copy()
    if len(work) <= 2:
        return work.copy()

    tol2 = tol * tol
    keep = np.zeros(len(work), dtype=bool)
    keep[0] = True
    keep[-1] = True

    stack = [(0, len(work) - 1)]
    while stack:
        start, end = stack.pop()
        if end <= start + 1:
            continue

        max_dist2 = -1.0
        index = None
        a = work[start]
        b = work[end]

        for i in range(start + 1, end):
            d2 = _dist2_point_segment(work[i], a, b)
            if d2 > max_dist2:
                max_dist2 = d2
                index = i

        if index is not None and max_dist2 > tol2:
            keep[index] = True
            stack.append((start, index))
            stack.append((index, end))

    return work[keep].copy()


@dataclass(order=True)
class _DPNCandidate:
    neg_dist2: float
    start: int
    end: int
    index: int


def _best_edge_candidate(pts: np.ndarray, start: int, end: int) -> Optional[_DPNCandidate]:
    if end <= start + 1:
        return None

    max_dist2 = -1.0
    index = -1
    a = pts[start]
    b = pts[end]

    for i in range(start + 1, end):
        d2 = _dist2_point_segment(pts[i], a, b)
        if d2 > max_dist2:
            max_dist2 = d2
            index = i

    if index < 0:
        return None
    return _DPNCandidate(-max_dist2, start, end, index)


def douglas_peucker_n(points: ArrayLike, count: int, *, dim: Optional[int] = None) -> np.ndarray:
    """
    Douglas-Peucker variant that returns exactly count points when possible.

    It repeatedly adds the currently best point among all simplification edges.
    """
    pts = as_points(points, dim=dim)
    count = int(count)

    if len(pts) <= 2 or count < 2 or count >= len(pts):
        return pts.copy()

    keep = np.zeros(len(pts), dtype=bool)
    keep[0] = True
    keep[-1] = True
    kept_count = 2

    heap = []
    first = _best_edge_candidate(pts, 0, len(pts) - 1)
    if first is not None:
        heappush(heap, first)

    while heap and kept_count < count:
        cand = heappop(heap)
        idx = cand.index
        if keep[idx]:
            continue

        keep[idx] = True
        kept_count += 1

        left = _best_edge_candidate(pts, cand.start, idx)
        right = _best_edge_candidate(pts, idx, cand.end)
        if left is not None:
            heappush(heap, left)
        if right is not None:
            heappush(heap, right)

    return pts[keep].copy()


def simplify(points: ArrayLike, method: str = "douglas_peucker", *, dim: Optional[int] = None, **kwargs) -> np.ndarray:
    """
    Dispatch helper.

    Examples:
        simplify(points, "douglas_peucker", tol=2.0)
        simplify(points, "reumann_witkam", tol=2.0)
        simplify(points, "opheim", min_tol=2.0, max_tol=20.0)
    """
    key = method.lower().replace("-", "_").replace(" ", "_")

    aliases = {
        "nth": nth_point,
        "nth_point": nth_point,
        "radial": radial_distance,
        "radial_distance": radial_distance,
        "perpendicular": perpendicular_distance,
        "perpendicular_distance": perpendicular_distance,
        "rw": reumann_witkam,
        "reumann_witkam": reumann_witkam,
        "opheim": opheim,
        "lang": lang,
        "dp": douglas_peucker,
        "rdp": douglas_peucker,
        "douglas": douglas_peucker,
        "douglas_peucker": douglas_peucker,
        "douglas_peucker_n": douglas_peucker_n,
        "dpn": douglas_peucker_n,
    }

    if key not in aliases:
        valid = ", ".join(sorted(aliases))
        raise ValueError(f"unknown method {method!r}. Valid methods: {valid}")

    return aliases[key](points, dim=dim, **kwargs)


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
