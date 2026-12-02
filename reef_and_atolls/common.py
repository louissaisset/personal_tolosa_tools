"""Output helpers shared by the atoll and linear-reef builders."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from heightmap_cad import Project, save_project, write_geotiff

__all__ = ["write_project", "sample_points", "cli"]


def write_project(project: Project, json_path, tif_path=None, depth: bool = False) -> Project:
    """Save the project JSON and, optionally, a GeoTIFF.

    The GeoTIFF holds elevations (m, positive up) unless ``depth`` is set, in
    which case it holds positive depths (the sign is flipped at export only;
    emerged land becomes negative).
    """
    Path(json_path).parent.mkdir(parents=True, exist_ok=True)
    save_project(project, json_path)
    if tif_path is not None:
        z = project.compose()
        if depth:
            z = -z  # the ocean floor covers the grid, so there is no nodata to protect
        write_geotiff(tif_path, z, project.grid, project.projection, project.nodata,
                      tags={"ATOLL_VALUES": "depth" if depth else "elevation"})
        if depth:
            # write_geotiff always labels the band "height (m)"
            import rasterio
            with rasterio.open(tif_path, "r+") as dst:
                dst.set_band_description(1, "depth (m, positive down)")
    return project


def sample_points(project: Project, x, y) -> np.ndarray:
    """Composed elevation at arbitrary points, with the same rule as
    :func:`heightmap_cad.compose` (maximum of the covering features, nodata
    elsewhere). Handy for cross-sections at exact distances."""
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    out = np.full(x.shape, -np.inf)
    for f in project.features:
        if not f.visible:
            continue
        m = np.asarray(f.shape.contains(x, y), dtype=bool)
        if m.any():
            out[m] = np.fmax(out[m], f.height.evaluate(x[m], y[m], f.shape))
    out[~np.isfinite(out)] = project.nodata
    return out


def cli(build, params, name: str, argv=None) -> Project:
    """Command line for a generation script: builds ``build(params)`` and
    writes ``<out>/<name>.json`` and, with ``--tif``, ``<out>/<name>.tif``.

    Usage: ``python my_script.py [--out DIR] [--tif] [--depth]``
    """
    import argparse

    ap = argparse.ArgumentParser(description=f"Write {name} as a heightmap_cad project.")
    ap.add_argument("--out", default="out", help="output directory (default: out)")
    ap.add_argument("--tif", action="store_true", help="also export a GeoTIFF")
    ap.add_argument("--depth", action="store_true", help="GeoTIFF holds positive depths instead of elevations")
    args = ap.parse_args(argv)
    out = Path(args.out)
    tif = out / f"{name}.tif" if args.tif else None
    project = write_project(build(params), out / f"{name}.json", tif, depth=args.depth)
    g = project.grid
    print(f"{out / (name + '.json')}: {len(project.features)} features, "
          f"{g.ncols} x {g.nrows} px at {g.res_x:g} m" + (f"; {tif}" if tif else ""))
    return project
