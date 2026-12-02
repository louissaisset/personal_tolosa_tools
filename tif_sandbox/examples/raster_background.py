"""Add synthetic dykes, a seawall and an embankment to a real GeoTIFF.

The GeoTIFF is the background. If it is not in the stereographic projection
centred on itself, a :class:`RasterCRSWarning` is emitted and a projected copy
is made (``reproject=True``). The new features are combined with the
background by per-pixel maximum: a structure shows only where it is higher
than the background, and it fills the raster's nodata pixels.

    python examples/raster_background.py path/to/bathymetry.tif --out out
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
from shapely.geometry import LineString

from heightmap_cad import (CenterToBoundary, ConstantHeight, Ellipse, Feature, Polygon, Rectangle,
                           LinearProfile, background_project, compose, export_project, save_project)


def add_dyke(project, p0, p1, width, crest_z, name):
    """A straight dyke: a flat-ended strip of constant crest height."""
    strip = LineString([p0, p1]).buffer(width / 2, cap_style=2)
    shape = Polygon(vertices=[list(c) for c in strip.exterior.coords[:-1]])
    project.add(Feature(shape, ConstantHeight(h=crest_z), name=name))


def build(tif, reproject: bool = True):
    """Background from ``tif`` plus one dyke, one seawall and one embankment.

    Returns ``(project, points)`` where ``points`` maps each structure to a
    point on it (plane m), for the checks in :func:`main`.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        project = background_project(tif, reproject=reproject)
    for w in caught:
        print("warning:", w.message)

    xmin, ymin, xmax, ymax = project.grid.bounds

    def at(fx, fy):  # plane point: fx from the west edge, fy from the north edge
        return xmin + fx * (xmax - xmin), ymax - fy * (ymax - ymin)

    # the dyke crosses a low coastal plain (5-10 m): it shows where the ground is
    # below 8 m, and the higher ground to the west keeps its own heights
    dyke_a, dyke_b = at(0.28, 0.36), at(0.62, 0.36)
    add_dyke(project, dyke_a, dyke_b, width=30, crest_z=8.0, name="dyke")
    dyke_pt = at(0.46, 0.36)  # a dip of the coastal plain, about 4 m
    high_pt = at(0.30, 0.36)  # on the dyke line, over higher ground

    wall = at(0.50, 0.60)  # sea side of the coast
    project.add(Feature(Rectangle(cx=wall[0], cy=wall[1], width=600, height=40, rotation=20),
                        ConstantHeight(h=5.0), name="seawall"))

    emb = at(0.20, 0.50)  # on the western coastal flat
    project.add(Feature(Ellipse(cx=emb[0], cy=emb[1], a=400, b=150, rotation=-10),
                        CenterToBoundary(h_center=10.0, h_boundary=3.0, profile=LinearProfile()),
                        name="embankment"))
    return project, {"dyke (low ground)": dyke_pt, "dyke (high ground)": high_pt,
                     "seawall": wall, "embankment": emb}


def value_at(z: np.ndarray, grid, x: float, y: float) -> float:
    """Composed value of the pixel containing plane point (x, y)."""
    col = int((x - grid.west) // grid.res_x)
    row = int((grid.north - y) // grid.res_y)
    return float(z[row, col])


def main(tif, out="out", reproject=True):
    project, points = build(tif, reproject=reproject)
    z = project.compose().astype(float)
    bg = compose(project.features[:1], project.grid, project.nodata).astype(float)  # raster only

    print(f"grid {project.grid.ncols} x {project.grid.nrows} px at "
          f"{project.grid.res_x:.1f} x {project.grid.res_y:.1f} m")
    print(f"{'point':<20}{'background':>12}{'composed':>12}")
    for name, (x, y) in points.items():
        print(f"{name:<20}{value_at(bg, project.grid, x, y):>12.2f}{value_at(z, project.grid, x, y):>12.2f}")
    # the maximum rule: the composed map is never below the background
    valid = bg != project.nodata
    assert np.all(z[valid] >= bg[valid] - 1e-4), "composed map must not go below the background"
    print(f"raster nodata pixels now holding structures: {int(((~valid) & (z != project.nodata)).sum())}")

    Path(out).mkdir(parents=True, exist_ok=True)
    save_project(project, f"{out}/raster_background.json")
    export_project(project, f"{out}/raster_background.tif")
    print(f"wrote {out}/raster_background.json and .tif")
    return project


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tif")
    ap.add_argument("--out", default="out")
    ap.add_argument("--no-reproject", action="store_true", help="fail instead of creating the projected copy")
    a = ap.parse_args()
    main(a.tif, a.out, reproject=not a.no_reproject)
