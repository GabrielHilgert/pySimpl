import numpy as np
import pySimpl as ps


def make_curve(n=500):
    x = np.linspace(0, 100, n)
    y = 10 * np.sin(x / 8) + 0.5 * np.sin(x * 2.5)
    return np.column_stack([x, y])


def check_result(name, result, original):
    assert isinstance(result, np.ndarray), name
    assert result.ndim == 2, name
    assert result.shape[1] == original.shape[1], name
    assert len(result) >= 2, name
    assert len(result) <= len(original), name
    assert np.allclose(result[0], original[0]), name
    assert np.allclose(result[-1], original[-1]), name


def test_algorithms_keep_shape_and_endpoints():
    pts = make_curve()

    tests = {
        "nth_point": ps.nth_point(pts, 10),
        "radial_distance": ps.radial_distance(pts, 2.0),
        "perpendicular_distance": ps.perpendicular_distance(pts, 0.4, repeat=3),
        "reumann_witkam": ps.reumann_witkam(pts, 1.0),
        "opheim": ps.opheim(pts, min_tol=1.0, max_tol=8.0),
        "lang": ps.lang(pts, tol=1.0, look_ahead=10),
        "douglas_peucker": ps.douglas_peucker(pts, 1.0),
        "douglas_peucker_raw": ps.douglas_peucker(pts, 1.0, radial_prepass=False),
        "douglas_peucker_n": ps.douglas_peucker_n(pts, 25),
        "dispatcher": ps.simplify(pts, "rw", tol=1.0),
    }

    for name, result in tests.items():
        check_result(name, result, pts)


def test_flat_input_with_dim():
    pts = make_curve()
    flat = pts.ravel()
    out = ps.radial_distance(flat, 2.0, dim=2)
    check_result("flat_input", out, pts)


def test_douglas_peucker_n_count():
    pts = make_curve()
    out = ps.douglas_peucker_n(pts, 25)
    assert len(out) == 25


def test_distance_helpers():
    pts = np.array([[0.0, 1.0], [0.0, 2.0]])
    d = ps.point_line_distance(pts, [0.0, 0.0], [1.0, 0.0])
    assert np.allclose(d, [1.0, 2.0])


def main():
    pts = make_curve()
    cases = [
        ("nth_point", ps.nth_point(pts, 10)),
        ("radial_distance", ps.radial_distance(pts, 2.0)),
        ("perpendicular_distance", ps.perpendicular_distance(pts, 0.4, repeat=3)),
        ("reumann_witkam", ps.reumann_witkam(pts, 1.0)),
        ("opheim", ps.opheim(pts, min_tol=1.0, max_tol=8.0)),
        ("lang", ps.lang(pts, tol=1.0, look_ahead=10)),
        ("douglas_peucker", ps.douglas_peucker(pts, 1.0)),
        ("douglas_peucker_raw", ps.douglas_peucker(pts, 1.0, radial_prepass=False)),
        ("douglas_peucker_n", ps.douglas_peucker_n(pts, 25)),
        ("dispatcher", ps.simplify(pts, "rw", tol=1.0)),
    ]
    for name, result in cases:
        check_result(name, result, pts)
        print(f"{name:24s} {len(pts):4d} -> {len(result):4d}")


if __name__ == "__main__":
    main()
