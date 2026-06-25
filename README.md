# pySimpl

`pySimpl` is a pure Python and NumPy implementation inspired by the original **psimpl** library by Elmar de Koning.

The goal of this project is to provide a lightweight implementation of common polyline simplification algorithms without requiring C++ code or external compiled dependencies.

## Disclaimer

This project is **not an official port of psimpl** and is **not affiliated with the original author**.

The implementation was produced with the assistance of **artificial intelligence (OpenAI ChatGPT)**, using the original psimpl documentation and algorithm descriptions as references. The code was written independently in Python and was **not translated line-by-line** from the original C++ implementation.

Users requiring strict compatibility with the original library should use the official C++ version.

## Original project

Original library:

- **psimpl** by Elmar de Koning
- https://psimpl.sourceforge.net/

Documentation:

- https://psimpl.sourceforge.net/documentation.html

## Implemented algorithms

- Nth Point
- Radial Distance
- Perpendicular Distance
- Reumann-Witkam
- Opheim
- Lang
- Douglas-Peucker
- Douglas-Peucker N

## Installation

From GitHub:

```bash
pip install git+https://github.com/GabrielHilgert/pySimpl.git
```

For local development:

```bash
git clone https://github.com/GabrielHilgert/pySimpl.git
cd pySimpl
pip install -e .
```

With optional tools for tests and plots:

```bash
pip install -e ".[dev]"
```

## Example

```python
import numpy as np
import pySimpl as ps

points = np.array([
    [0, 0],
    [1, 0.2],
    [2, 0.1],
    [3, 3.0],
    [4, 3.1],
])

simplified = ps.douglas_peucker(points, tol=0.5)
print(simplified)
```

Flat coordinate arrays are also supported when `dim` is provided:

```python
import pySimpl as ps

flat = [0, 0, 1, 0.2, 2, 0.1, 3, 3]
out = ps.douglas_peucker(flat, tol=1.0, dim=2)
```

## Available functions

```python
ps.nth_point(points, n=10)
ps.radial_distance(points, tol=2.0)
ps.perpendicular_distance(points, tol=2.0, repeat=3)
ps.reumann_witkam(points, tol=2.0)
ps.opheim(points, min_tol=2.0, max_tol=20.0)
ps.lang(points, tol=2.0, look_ahead=10)
ps.douglas_peucker(points, tol=2.0)
ps.douglas_peucker_n(points, count=20)
```

## Tests

```bash
pip install -e ".[test]"
pytest
```

## Plot example

```bash
pip install -e ".[plot]"
python examples/plot_comparison.py
```

This creates `pySimpl_plot_test.png`.

## License

This repository contains an independent Python implementation inspired by the algorithms described in the original psimpl project.

Please refer to the original psimpl project for the licensing terms of the C++ implementation.
