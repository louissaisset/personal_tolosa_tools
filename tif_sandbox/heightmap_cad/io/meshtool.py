"""Prepare the inputs of the *mesh-tool* meshing library in one folder.

mesh-tool (``python -m meshtool input.yaml``) meshes a sea domain from three
files, which :func:`export_meshtool_case` writes side by side:

* ``<name>.tif``  - the bathymetry (a GeoTIFF, elevations positive up unless
  ``depth=True``),
* ``<name>.shp``  - the domain boundary: polylines with a ``physical`` text
  field naming each arc (open boundary, coast, island, ...); the mesh size
  laws of ``input.yaml`` refer to these names,
* ``input.yaml``  - the run configuration, ready to launch from that folder.

The domain is the water of the raster: the pixels below the sea level
``ssh``. The coast is the ``z = ssh`` contour, found at sub-pixel precision
by linear interpolation between pixel centers. The outer ring of the water
polygon is split into *open boundary* arcs (the parts that run along the
edges of the raster) and *coast* arcs; every hole of the water polygon is an
*island*. Coast arcs that lie on a coastal structure (a ``sea_dike``,
``rubble_mound`` or ``vertical_wall`` feature) get their own tag so that
the mesh can be refined there.

The tool is not run here, and the mesh is not looked at: this module only
prepares and checks the inputs.
"""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPolygon, Polygon, box
from shapely.geometry.polygon import orient

from ..core.grid import Grid
from ..core.projection import Projection
from .geotiff import write_geotiff

__all__ = ["BoundaryOptions", "MeshOptions", "BoundaryArc", "BoundaryResult", "MeshtoolCase",
           "extract_boundaries", "write_boundary_shapefile", "read_boundary_shapefile",
           "build_input_yaml", "export_meshtool_case"]

SIDES = ("west", "east", "south", "north")
KEEP_MODES = ("edge", "largest", "all")
CONSTRAINTS = ("distance", "wave_length", "bathy_grad", "min_dt", "wave_setup", "custom_size")


# --------------------------------------------------------------------------------------------------------------------
# options and results
# --------------------------------------------------------------------------------------------------------------------
@dataclass
class BoundaryOptions:
    """How the domain boundary is extracted and named.

    Attributes:
        open_tag, coast_tag, island_tag: ``physical`` names of the arcs on the
            raster edges, on the outer coast and around islands.
        structure_tag: name of the coast arcs that lie on a coastal structure
            (``None`` to give them the coast/island name instead).
        split_open_sides: one open-boundary name per raster side
            (``obc_west``, ``obc_east``, ...) instead of a single ``obc``.
        number_islands: ``island1``, ``island2``, ... (largest first) instead
            of one shared name.
        keep: which water bodies are meshed. ``edge`` keeps those that touch the
            raster edge (the sea) and drops inland ponds below sea level;
            ``largest`` keeps only the largest; ``all`` keeps everything.
        min_area: islands and water bodies smaller than this (m2) are dropped
            (default: ``min_size`` squared, else four pixels).
        simplify: Douglas-Peucker tolerance (m) applied to the contour
            (default: half a pixel); 0 keeps the contour as found.
        bounds: ``(xmin, ymin, xmax, ymax)`` in the local plane (m), to mesh a
            part of the raster only.
        inset: shrinks the domain by this distance (m) from the raster (or
            ``bounds``) edges.
        structure_buffer: a coast arc is on a structure when it lies within this
            distance (m) of the structure footprint (default: two pixels).
    """

    open_tag: str = "obc"
    coast_tag: str = "land"
    island_tag: str = "island"
    structure_tag: str | None = "structure"
    split_open_sides: bool = False
    number_islands: bool = False
    keep: str = "edge"
    min_area: float | None = None
    simplify: float | None = None
    bounds: tuple[float, float, float, float] | None = None
    inset: float = 0.0
    structure_buffer: float | None = None

    def validate(self) -> None:
        if self.keep not in KEEP_MODES:
            raise ValueError(f"keep must be one of {KEEP_MODES}, got {self.keep!r}")
        for name in ("open_tag", "coast_tag", "island_tag"):
            v = getattr(self, name)
            if not v or not str(v).strip() or "," in str(v):
                raise ValueError(f"{name} must be a non-empty name without commas, got {v!r}")
        if self.structure_tag is not None and (not str(self.structure_tag).strip() or "," in self.structure_tag):
            raise ValueError(f"structure_tag must be a non-empty name without commas, got {self.structure_tag!r}")
        if self.inset < 0:
            raise ValueError("inset must be >= 0")
        for name in ("min_area", "simplify", "structure_buffer"):
            v = getattr(self, name)
            if v is not None and v < 0:
                raise ValueError(f"{name} must be >= 0")
        if self.bounds is not None:
            xmin, ymin, xmax, ymax = self.bounds
            if not (xmax > xmin and ymax > ymin):
                raise ValueError("bounds must be (xmin, ymin, xmax, ymax) with xmax > xmin and ymax > ymin")


@dataclass
class MeshOptions:
    """The values written to ``input.yaml``. They are starting points: edit the YAML freely.

    Attributes:
        min_size: smallest mesh cell (m); default: two pixels.
        coordinatesystem: CRS of the generated mesh, in any form mesh-tool accepts
            (default: the project's stereographic projection, so that the mesh,
            the shapefile and the raster share one metric plane).
        constraints: mesh-size constraints to apply; ``distance`` is mandatory.
        period_min, nb_pts, dispersion: ``wave_length`` constraint (shortest wave
            period to resolve, points per wavelength, ``airy`` or ``sw``).
        h_min: water depth (m) below which the bathymetry constraints are ignored.
        cfl, umax, dt: ``min_dt`` constraint.
        distance: size laws ``(d0, l0, d1, l1)`` (size ``l0`` up to the distance ``d0``
            from the arcs, ``l1`` beyond ``d1``) per role ``open``, ``coast`` and
            ``structure``; roles left out get defaults derived from ``min_size``.
        mesh_file_name: mesh output name (default ``<name>.msh``).
    """

    min_size: float | None = None
    coordinatesystem: str | None = None
    constraints: tuple[str, ...] = ("distance", "wave_length", "bathy_grad")
    period_min: float = 10.0
    nb_pts: int = 10
    dispersion: str = "airy"
    h_min: float = 0.2
    cfl: float = 0.8
    umax: float = 5.0
    dt: float = 0.1
    distance: dict = field(default_factory=dict)

    def validate(self) -> None:
        unknown = set(self.constraints) - set(CONSTRAINTS)
        if unknown:
            raise ValueError(f"unknown constraint(s) {sorted(unknown)}; choose among {CONSTRAINTS}")
        if "distance" not in self.constraints:
            raise ValueError("the 'distance' constraint is mandatory in mesh-tool")
        if {"wave_setup", "custom_size"} & set(self.constraints):
            raise ValueError("wave_setup and custom_size need an extra input file; add them by hand in input.yaml")
        if self.min_size is not None and not self.min_size > 0:
            raise ValueError("min_size must be > 0")
        if self.dispersion not in ("airy", "sw"):
            raise ValueError("dispersion must be 'airy' or 'sw'")
        for role, law in self.distance.items():
            if role not in ("open", "coast", "structure"):
                raise ValueError(f"distance role must be open, coast or structure, got {role!r}")
            d0, l0, d1, l1 = law
            if not (d1 > d0 >= 0 and l0 > 0 and l1 > 0):
                raise ValueError(f"distance law {role}: need 0 <= d0 < d1 and positive sizes, got {tuple(law)}")


@dataclass
class BoundaryArc:
    """One polyline of the boundary shapefile."""

    tag: str
    xy: np.ndarray  # (N, 2), local plane meters; closed when first == last
    ring: int  # index of the ring it comes from (0 = outer ring of the first water body)

    @property
    def length(self) -> float:
        return float(np.hypot(*np.diff(self.xy, axis=0).T).sum())

    @property
    def closed(self) -> bool:
        return len(self.xy) > 3 and bool(np.array_equal(self.xy[0], self.xy[-1]))


@dataclass
class BoundaryResult:
    arcs: list[BoundaryArc]
    domain: MultiPolygon
    rect: tuple[float, float, float, float]  # xmin, ymin, xmax, ymax of the meshed rectangle
    min_area: float
    simplify: float
    dropped_islands: int = 0
    dropped_islands_area: float = 0.0
    dropped_water: int = 0
    dropped_water_area: float = 0.0
    nodata_pixels: int = 0
    warnings: list[str] = field(default_factory=list)

    def tag_lengths(self) -> dict[str, tuple[int, float]]:
        """``{tag: (number of arcs, total length in m)}``."""
        out: dict[str, tuple[int, float]] = {}
        for a in self.arcs:
            n, length = out.get(a.tag, (0, 0.0))
            out[a.tag] = (n + 1, length + a.length)
        return out

    @property
    def inside_point(self) -> tuple[float, float]:
        """A point inside the domain (for mesh-tool's ``coarsen_boundary``)."""
        biggest = max(self.domain.geoms, key=lambda p: p.area)
        p = biggest.representative_point()
        return (float(p.x), float(p.y))


@dataclass
class MeshtoolCase:
    """The files written by :func:`export_meshtool_case`."""

    folder: Path
    name: str
    tif: Path
    shp: Path
    yaml: Path
    project_json: Path | None
    boundary: BoundaryResult
    min_size: float
    warnings: list[str]

    def summary(self) -> str:
        b = self.boundary
        xmin, ymin, xmax, ymax = b.rect
        lines = [f"mesh-tool case '{self.name}' in {self.folder}",
                 f"  {self.tif.name}, {self.shp.name} (+ .shx .dbf .prj), {self.yaml.name}",
                 f"  domain {xmax - xmin:g} x {ymax - ymin:g} m, min_size {self.min_size:g} m, "
                 f"{len(b.arcs)} arcs:"]
        for tag, (n, length) in sorted(b.tag_lengths().items()):
            lines.append(f"    {tag:<14} {n:>3} arc(s)  {length:>10.1f} m")
        lines += [f"  warning: {w}" for w in self.warnings]
        return "\n".join(lines)


# --------------------------------------------------------------------------------------------------------------------
# water domain from the elevation raster
# --------------------------------------------------------------------------------------------------------------------
def _require(module: str, extra: str = "meshtool"):
    try:
        return __import__(module)
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(f"{module} is needed for the mesh-tool export: pip install 'heightmap-cad[{extra}]'") from exc


def _as_polygons(geom) -> list[Polygon]:
    """Polygons of any shapely geometry (lower-dimensional parts are dropped)."""
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    if hasattr(geom, "geoms"):
        return [p for g in geom.geoms for p in _as_polygons(g)]
    return []


def _clean(geom) -> list[Polygon]:
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
    return _as_polygons(geom)


def _water_polygons(x: np.ndarray, y: np.ndarray, z: np.ndarray, ssh: float) -> list[Polygon]:
    """Polygons of ``z <= ssh`` from filled contours. ``x`` and ``y`` ascend, ``z`` is ``(len(y), len(x))``
    with NaN where there is no data."""
    _require("contourpy")
    from contourpy import FillType, contour_generator

    bad = ~np.isfinite(z)
    zz = np.ma.array(z, mask=bad) if bad.any() else z
    if bad.all():
        raise ValueError("the raster has no valid pixel")
    lo = float(np.nanmin(z)) - 1.0
    if lo > ssh:  # everything is above the sea level
        return []
    gen = contour_generator(x, y, zz, fill_type=FillType.OuterOffset)
    pts_list, off_list = gen.filled(lo, float(ssh))
    polys: list[Polygon] = []
    for pts, off in zip(pts_list, off_list):
        rings = [np.asarray(pts[off[i]:off[i + 1]], dtype=float) for i in range(len(off) - 1)]
        rings = [r for r in rings if len(r) >= 4]
        if not rings:
            continue
        polys.extend(_clean(Polygon(rings[0], rings[1:])))
    return polys


def _drop_small_holes(poly: Polygon, min_area: float) -> tuple[Polygon, int, float]:
    keep, n, area = [], 0, 0.0
    for ring in poly.interiors:
        a = Polygon(ring).area
        if a >= min_area:
            keep.append(ring)
        else:
            n += 1
            area += a
    if n == 0:
        return poly, 0, 0.0
    return Polygon(poly.exterior, keep), n, area


def _snap(coords: np.ndarray, rect, eps: float) -> np.ndarray:
    """Vertices within ``eps`` of a side of the rectangle are put exactly on it."""
    xmin, ymin, xmax, ymax = rect
    c = coords.copy()
    for col, vals in ((0, (xmin, xmax)), (1, (ymin, ymax))):
        for v in vals:
            c[np.abs(c[:, col] - v) <= eps, col] = v
    return c


def _finalize_ring(coords: np.ndarray, rect, eps: float, tol: float) -> np.ndarray:
    """Snap a closed ring to the rectangle, drop the vertices that lie in the middle of a straight run along one
    side, and simplify the coast between the vertices on the rectangle (which are never moved or removed: they
    are where the open boundary starts and ends)."""
    c = _snap(np.asarray(coords, dtype=float), rect, eps)[:-1]
    sides = _on_sides(c, rect, eps)
    # a vertex between two vertices on the same side lies on a straight line
    n = len(c)
    keep = [not (sides[i] & sides[i - 1] & sides[(i + 1) % n]) for i in range(n)]
    c = c[np.array(keep)]
    if len(c) < 3:
        return np.vstack([c, c[:1]]) if len(c) else np.zeros((0, 2))
    sides = _on_sides(c, rect, eps)
    fixed = np.array([bool(s) for s in sides])
    if tol <= 0:
        return np.vstack([c, c[:1]])
    if not fixed.any():  # island or a coast ring that does not touch the rectangle
        ring = Polygon(c).simplify(tol, preserve_topology=True).exterior
        return np.asarray(ring.coords, dtype=float)
    start = int(np.argmax(fixed))
    c = np.roll(c, -start, axis=0)
    fixed = np.roll(fixed, -start)
    out = [c[0]]
    run = [c[0]]
    for i in range(1, len(c) + 1):
        pt = c[i % len(c)]
        run.append(pt)
        if fixed[i % len(c)]:
            if len(run) > 2:
                run = np.asarray(LineString(run).simplify(tol, preserve_topology=True).coords)
            out.extend(list(run[1:]))
            run = [pt]
    return np.asarray(out, dtype=float)


def _finalize(poly: Polygon, rect, eps: float, tol: float, res: "BoundaryResult | None") -> list[Polygon]:
    shell = _finalize_ring(np.asarray(poly.exterior.coords), rect, eps, tol)
    holes = [h for h in (_finalize_ring(np.asarray(r.coords), rect, eps, tol) for r in poly.interiors) if len(h) >= 4]
    if len(shell) < 4:
        return []
    out = Polygon(shell, holes)
    if not out.is_valid:
        fixed = _clean(out)
        if res is not None:
            res.warnings.append("simplifying the coast made the water polygon invalid; it was repaired")
        return fixed
    return [out]


def _water_domain(z: np.ndarray, grid: Grid, ssh: float, opt: BoundaryOptions, min_area: float, simplify: float,
                  res: BoundaryResult | None = None):
    """The meshed water polygons and their rectangle."""
    x = grid.x_centers()
    y = grid.y_centers()[::-1]
    zz = z[::-1]
    full = (x[0], y[0], x[-1], y[-1])
    xmin, ymin, xmax, ymax = full
    if opt.bounds is not None:
        bx0, by0, bx1, by1 = opt.bounds
        xmin, ymin, xmax, ymax = max(xmin, bx0), max(ymin, by0), min(xmax, bx1), min(ymax, by1)
    xmin, ymin, xmax, ymax = xmin + opt.inset, ymin + opt.inset, xmax - opt.inset, ymax - opt.inset
    if not (xmax > xmin and ymax > ymin):
        raise ValueError("the domain is empty: bounds/inset leave no area inside the raster")
    rect = (float(xmin), float(ymin), float(xmax), float(ymax))

    # work on the part of the raster that covers the rectangle (one pixel of margin)
    c0 = max(0, int(np.searchsorted(x, xmin, side="right")) - 2)
    c1 = min(len(x), int(np.searchsorted(x, xmax, side="left")) + 2)
    r0 = max(0, int(np.searchsorted(y, ymin, side="right")) - 2)
    r1 = min(len(y), int(np.searchsorted(y, ymax, side="left")) + 2)
    if c1 - c0 < 2 or r1 - r0 < 2:
        raise ValueError("the domain covers fewer than two pixels")
    polys = _water_polygons(x[c0:c1], y[r0:r1], zz[r0:r1, c0:c1], ssh)
    if not polys:
        raise ValueError(f"no water in the domain: no pixel is below the sea level ({ssh:g} m)")

    rect_poly = box(*rect)
    clipped: list[Polygon] = []
    for p in polys:
        clipped.extend(_clean(p.intersection(rect_poly)))
    if not clipped:
        raise ValueError("no water in the domain")
    eps = 1e-9 * max(xmax - xmin, ymax - ymin)
    ring_rect = rect_poly.exterior

    def _drop_hole_count(poly):
        poly, n, a = _drop_small_holes(poly, min_area)
        if res is not None:
            res.dropped_islands += n
            res.dropped_islands_area += a
        return poly

    clipped = [_drop_hole_count(p) for p in clipped]

    # which water bodies are meshed
    kept: list[Polygon] = []
    for p in clipped:
        if p.area < min_area:
            if res is not None:
                res.dropped_water += 1
                res.dropped_water_area += p.area
            continue
        kept.append(p)
    if opt.keep == "edge":
        sel = [p for p in kept if p.exterior.distance(ring_rect) <= eps]
    elif opt.keep == "largest":
        sel = [max(kept, key=lambda p: p.area)] if kept else []
    else:
        sel = kept
    if res is not None:
        for p in kept:
            if not any(p is q for q in sel):
                res.dropped_water += 1
                res.dropped_water_area += p.area
    if not sel:
        raise ValueError("no water body is left in the domain (try keep='all' or a smaller min_area)")

    out = []
    for p in sel:
        out.extend(_finalize(p, rect, eps, simplify, res))
    sel = [_drop_hole_count(p) for p in out if p.area >= min_area]
    if not sel:
        raise ValueError("no water body is left after simplification")
    return sel, rect


# --------------------------------------------------------------------------------------------------------------------
# boundary arcs
# --------------------------------------------------------------------------------------------------------------------
def _on_sides(pts: np.ndarray, rect, eps: float) -> list[set]:
    xmin, ymin, xmax, ymax = rect
    out = []
    for px, py in pts:
        s = set()
        if abs(px - xmin) <= eps:
            s.add("west")
        if abs(px - xmax) <= eps:
            s.add("east")
        if abs(py - ymin) <= eps:
            s.add("south")
        if abs(py - ymax) <= eps:
            s.add("north")
        out.append(s)
    return out


def _split_ring(coords: np.ndarray, tags: list[str]) -> list[tuple[str, np.ndarray]]:
    """Cut a closed ring (first point repeated) into runs of equal tag; consecutive arcs share their end vertex
    exactly."""
    n = len(tags)
    changes = [i for i in range(n) if tags[i] != tags[i - 1]]
    if not changes:
        return [(tags[0], coords)]
    order = [(changes[0] + k) % n for k in range(n)]
    arcs: list[tuple[str, np.ndarray]] = []
    cur = tags[order[0]]
    pts = [coords[order[0]]]
    for idx in order:
        if tags[idx] != cur:
            arcs.append((cur, np.array(pts)))
            pts = [coords[idx]]
            cur = tags[idx]
        pts.append(coords[idx + 1])
    arcs.append((cur, np.array(pts)))
    return arcs


def extract_boundaries(z: np.ndarray, grid: Grid, *, ssh: float = 0.0, options: BoundaryOptions | None = None,
                       min_size: float | None = None, structures=()) -> BoundaryResult:
    """Boundary arcs of the water domain of an elevation raster.

    Args:
        z: elevations (m, positive up) of shape ``grid.shape``; NaN (or +-inf) where there is no data. Pixels with
            no data are not meshed.
        grid: the raster grid.
        ssh: sea level (m). Water is where ``z <= ssh``.
        options: see :class:`BoundaryOptions`.
        min_size: target smallest mesh cell (m); only used for the default ``min_area``.
        structures: shapely geometries (footprints of coastal structures) whose coast arcs get the
            ``structure_tag``.
    """
    opt = options or BoundaryOptions()
    opt.validate()
    z = np.asarray(z, dtype=float)
    if z.shape != grid.shape:
        raise ValueError(f"z has shape {z.shape}, the grid {grid.shape}")
    pix = min(grid.res_x, grid.res_y)
    min_area = opt.min_area if opt.min_area is not None else (min_size ** 2 if min_size else 4.0 * grid.res_x * grid.res_y)
    simplify = opt.simplify if opt.simplify is not None else 0.5 * pix
    nodata = int((~np.isfinite(z)).sum())
    z = np.where(np.isfinite(z), z, np.nan)

    res = BoundaryResult(arcs=[], domain=MultiPolygon(), rect=(0, 0, 0, 0), min_area=float(min_area),
                         simplify=float(simplify), nodata_pixels=nodata)
    polys, rect = _water_domain(z, grid, float(ssh), opt, float(min_area), float(simplify), res)
    res.rect = rect
    res.domain = MultiPolygon(polys)
    if not res.domain.is_valid:
        res.warnings.append("the water polygon is not valid (touching rings); check the arcs in a GIS")

    eps = 1e-9 * max(rect[2] - rect[0], rect[3] - rect[1])
    zone = None
    if opt.structure_tag and structures:
        buf = opt.structure_buffer if opt.structure_buffer is not None else 2.0 * max(grid.res_x, grid.res_y)
        zone = shapely.union_all([g.buffer(buf) for g in structures if g is not None and not g.is_empty])
        shapely.prepare(zone)

    # islands are numbered by decreasing area, over all water bodies
    holes = [(Polygon(r).area, i, k) for i, p in enumerate(polys) for k, r in enumerate(p.interiors)]
    holes.sort(key=lambda t: -t[0])
    island_number = {(i, k): n + 1 for n, (_, i, k) in enumerate(holes)}

    ring_id = 0
    for ip, poly in enumerate(polys):
        poly = orient(poly, 1.0)  # exterior counter-clockwise, holes clockwise
        # orient() keeps the ring order of the input, whose indices island_number was built from
        rings = [(poly.exterior, None)] + [(r, k) for k, r in enumerate(poly.interiors)]
        for ring, k in rings:
            coords = np.asarray(ring.coords, dtype=float)
            if len(coords) < 4:
                continue
            sides = _on_sides(coords, rect, eps)
            mid = 0.5 * (coords[:-1] + coords[1:])
            on_structure = (shapely.contains_xy(zone, mid[:, 0], mid[:, 1]) if zone is not None
                            else np.zeros(len(mid), dtype=bool))
            tags = []
            for e in range(len(mid)):
                common = sides[e] & sides[e + 1]
                if common:
                    side = next(s for s in SIDES if s in common)
                    tags.append(f"{opt.open_tag}_{side}" if opt.split_open_sides else opt.open_tag)
                elif on_structure[e]:
                    tags.append(opt.structure_tag)
                elif k is None:
                    tags.append(opt.coast_tag)
                else:
                    tags.append(f"{opt.island_tag}{island_number.get((ip, k), k + 1)}" if opt.number_islands
                                else opt.island_tag)
            for tag, xy in _split_ring(coords, tags):
                res.arcs.append(BoundaryArc(tag, xy, ring_id))
            ring_id += 1

    if not res.arcs:
        raise ValueError("the domain has no boundary")
    short = [a for a in res.arcs if not a.closed and min_size and a.length < 0.5 * min_size]
    if short:
        res.warnings.append(f"{len(short)} arc(s) shorter than half the minimum mesh size "
                            f"({min(a.length for a in short):.3g} m at the shortest): check the corners")
    if nodata:
        res.warnings.append(f"{nodata} pixel(s) without data are outside the domain (treated as land)")
    if res.dropped_islands:
        res.warnings.append(f"{res.dropped_islands} island(s) smaller than {min_area:g} m2 were removed "
                            f"({res.dropped_islands_area:.3g} m2 in all)")
    if res.dropped_water:
        res.warnings.append(f"{res.dropped_water} inland or tiny water area(s) were not meshed "
                            f"({res.dropped_water_area:.3g} m2 in all)")
    return res


# --------------------------------------------------------------------------------------------------------------------
# shapefile
# --------------------------------------------------------------------------------------------------------------------
def write_boundary_shapefile(path: str | Path, arcs: list[BoundaryArc], projection: Projection) -> Path:
    """Write the arcs as a polyline shapefile (``.shp .shx .dbf .prj``).

    The ``physical`` field (text) names each arc, as mesh-tool expects; ``arc_id`` and ``length`` (m) are for
    information. The ``.prj`` holds the stereographic CRS of ``projection``.
    """
    shp = _require("shapefile", "meshtool")
    from pyproj.enums import WktVersion

    path = Path(path).with_suffix(".shp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with shp.Writer(str(path.with_suffix("")), shapeType=shp.POLYLINE) as w:
        w.field("physical", "C", size=40)
        w.field("arc_id", "N", size=8, decimal=0)
        w.field("length", "N", size=16, decimal=2)
        for i, arc in enumerate(arcs, start=1):
            w.line([arc.xy.tolist()])
            w.record(arc.tag, i, round(arc.length, 2))
    path.with_suffix(".prj").write_text(projection.crs.to_wkt(WktVersion.WKT1_ESRI))
    path.with_suffix(".cpg").write_text("UTF-8")
    return path


def read_boundary_shapefile(path: str | Path) -> list[tuple[str, np.ndarray]]:
    """Read back ``[(physical, xy), ...]`` from a boundary shapefile."""
    shp = _require("shapefile", "meshtool")
    with shp.Reader(str(Path(path).with_suffix(""))) as r:
        names = [f[0] for f in r.fields[1:]]
        i = names.index("physical")
        return [(rec[i], np.asarray(s.points, dtype=float)) for s, rec in zip(r.shapes(), r.records())]


# --------------------------------------------------------------------------------------------------------------------
# input.yaml
# --------------------------------------------------------------------------------------------------------------------
def _g(v: float) -> str:
    """Compact exact-enough number for YAML."""
    return f"{float(v):.12g}"


def _default_laws(min_size: float) -> dict[str, tuple[float, float, float, float]]:
    m = float(min_size)
    return {
        "open": (0.0, 10.0 * m, 100.0 * m, 20.0 * m),
        "coast": (0.0, m, 50.0 * m, 10.0 * m),
        "structure": (0.0, m, 20.0 * m, 10.0 * m),
    }


def build_input_yaml(*, name: str, tif: str, shp: str, mesh: str, proj4: str, min_size: float, tags: list[str],
                     options: BoundaryOptions, mesh_options: MeshOptions, depth: bool, ssh: float,
                     inside_point: tuple[float, float], summary: list[str], launch: str, generator: str) -> str:
    """The text of ``input.yaml``: the template of mesh-tool's ``bin/input.yaml`` with the case values filled in
    and the explanatory comments kept."""
    mo = mesh_options
    laws = _default_laws(min_size)
    laws.update({k: tuple(v) for k, v in mo.distance.items()})

    roles: dict[str, list[str]] = {"open": [], "coast": [], "structure": []}
    for t in tags:
        if t == options.open_tag or t.startswith(options.open_tag + "_"):
            roles["open"].append(t)
        elif options.structure_tag and t == options.structure_tag:
            roles["structure"].append(t)
        else:
            roles["coast"].append(t)
    dist_items = []
    for role in ("coast", "structure", "open"):
        if not roles[role]:
            continue
        d0, l0, d1, l1 = laws[role]
        dist_items.append(f"""    - tags: {', '.join(roles[role])}
      threshold:
        d0: {_g(d0)}
        l0: {_g(l0)}
        d1: {_g(d1)}
        l1: {_g(l1)}
        d2:
        l2:""")
    ix, iy = inside_point
    zdir = "down" if depth else "up"

    def kv(key: str, value, comment: str = "", indent: int = 0) -> str:
        text = f"{' ' * indent}{key}: {value}".rstrip()
        return text + " " * max(2, 46 - len(text)) + f"# {comment}" if comment else text

    def q(text: str) -> str:
        """YAML single-quoted string (paths may hold spaces, colons or backslashes)."""
        return "'" + str(text).replace("'", "''") + "'"

    head = "\n".join(f"# {line}" for line in summary)
    return f"""# ==================================================================================================================== #
# mesh-tool input for the case '{name}'
# Written by {generator}. The values below are starting points: edit them freely.
#
# Launch from this folder, in the mesh-tool environment:
#     {launch}
{head}
# ==================================================================================================================== #

tool: create_mesh

# -------------------------------------------------------------------------------------------------------------------- #
# General parameters                                                                                                   #
# -------------------------------------------------------------------------------------------------------------------- #

{kv("mesh_file", q(mesh), "Name of the generated mesh file")}
{kv("bathy_file", q(tif), "Bathymetry, referenced to mean sea level, in the .tif format")}

{kv("bathy_z_direction", zdir, '"up" (default) or "down"')}
{kv("ssh_target", _g(ssh), "Sea level for computation of the water height")}

# -------------------------------------------------------------------------------------------------------------------- #
# Create mesh                                                                                                          #
# -------------------------------------------------------------------------------------------------------------------- #

create_mesh:
{kv("shp_file", q(shp), 'Domain shapefile (arcs named by the field "physical")', 2)}

{kv("shp_file_interior", "", "Interior curve shapefile", 2)}

  # Coordinate system for the generated mesh, in any format known by osr's SetFromUserInput()
  coordinatesystem: {q(mo.coordinatesystem or proj4)}

  coarsen_boundary:
    activate: false
{kv("x_inside", _g(ix), "A point inside the domain, in the srs of the shapefile (local plane, m)", 4)}
{kv("y_inside", _g(iy), "", 4)}

  flood_fill: false

  # Constraints to be applied to create the mesh :
  #      - distance    : wanted resolution depending on the distance to the arcs (MANDATORY)
  #      - wave_length : Resolution of the dispersion relation to solve specific wavelengths
  #      - bathy_grad  : Refinement constraints on bathymetry gradients
  #      - min_dt      : Minimum time step on the mesh
  #      - wave_setup  : Refinement depending on the wave setup gradient (needs a netCDF file)
  #      - custom_size : Custom resolution read from a raster file
  constraints: {', '.join(mo.constraints)}

  plot_constraint_map: false      # Show the map of constraints and mesh size before meshing

  min_size: {_g(min_size)}        # Minimum cell's size in meters

  bathy_smooth_size:              # in meters

  # 1 - Refinement thresholds depending on the distance to the arcs (MANDATORY): size l0 up to the distance d0,
  #     growing linearly to l1 at the distance d1. Every tag must exist in the shapefile.
  distance:
{chr(10).join(dist_items)}

  # 2 - Number of mesh points per wavelength (solves the dispersion relation)
  wave_length:
    dispersion: {mo.dispersion}    # airy or sw
    period_min: {_g(mo.period_min)}      # in seconds
    nb_pts: {int(mo.nb_pts)}          # Target number of points per wavelength
    h_min: {_g(mo.h_min)}
    use_smooth_bathy: false
    plot_map: false

  # 3 - Influence of bathymetry gradient
  bathy_grad:
    grad_min: 0.
    grad_max: .inf
    h_min: {_g(mo.h_min)}
    use_smooth_bathy: false
    plot_map: false

  # 4 - Minimum time step
  min_dt:
    cfl: {_g(mo.cfl)}
    umax: {_g(mo.umax)}
    dt: {_g(mo.dt)}
    h_min: {_g(mo.h_min)}
    use_smooth_bathy: false
    plot_map: false

# -------------------------------------------------------------------------------------------------------------------- #
# Next steps (set "tool:" above, or run them with another input file)                                                  #
# -------------------------------------------------------------------------------------------------------------------- #

proj_bathy:
  output_folder:                # Folder where the regional.depth files will be written
  mesh_srs:                     # Automatically detected if the mesh was generated by Mesh-tool
  method: interp                # "interp" (default) or "median"
  export_bathy_nodes: false
  output_z_direction: up        # Convention for the regional.depth file, "up" (default) or "down"
  smooth_bathy: false
  smooth_size:                  # Smoothing radius, in meters

regional_grid:
  output_folder:
  input_srs:                    # Automatically detected if the mesh was generated by meshtool

reproject:
  output_mesh_file:
  input_srs:                    # Automatically detected if the mesh was generated by meshtool
  output_srs: +proj=latlong +ellps=WGS84 +unit=degrees
"""


# --------------------------------------------------------------------------------------------------------------------
# the whole case
# --------------------------------------------------------------------------------------------------------------------
def _structure_footprints(project) -> list:
    from ..geometry.structures import CrossSectionStructure

    out = []
    for f in project.features:
        if f.visible and isinstance(f.shape, CrossSectionStructure):
            out.append(f.shape.footprint())
    return out


def export_meshtool_case(project, folder: str | Path, name: str | None = None, *, ssh: float = 0.0,
                         depth: bool = False, boundary: BoundaryOptions | None = None,
                         mesh: MeshOptions | None = None, absolute_paths: bool = False,
                         save_project_json: bool = True) -> MeshtoolCase:
    """Write ``<name>.tif``, ``<name>.shp`` (+ ``.shx .dbf .prj``), ``input.yaml`` and the project JSON in ``folder``.

    Args:
        project: a :class:`~heightmap_cad.Project`.
        folder: output folder (created if needed).
        name: base name of the files (default: the folder name).
        ssh: sea level (m); water is where the elevation is at or below it. Also written as ``ssh_target``.
        depth: write the GeoTIFF as positive depths and set ``bathy_z_direction: down``. The boundaries
            are always found on the elevations.
        boundary, mesh: see :class:`BoundaryOptions` and :class:`MeshOptions`.
        absolute_paths: write absolute file paths in ``input.yaml`` instead of file names (which then need
            mesh-tool to be launched from the case folder).
        save_project_json: also save the project as ``<name>.json`` for traceability.
    """
    from importlib.metadata import PackageNotFoundError, version

    from .project_json import save_project

    boundary = boundary or BoundaryOptions()
    mesh = mesh or MeshOptions()
    boundary.validate()
    mesh.validate()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    name = name or folder.resolve().name or "case"
    if any(c in name for c in '\\/:*?"<>| ') or not name:
        raise ValueError(f"name must be usable in a file name without spaces, got {name!r}")

    grid, proj = project.grid, project.projection
    pix = max(grid.res_x, grid.res_y)
    min_size = float(mesh.min_size) if mesh.min_size else 2.0 * pix
    warnings: list[str] = []
    if min_size < 2.0 * pix:
        warnings.append(f"min_size ({min_size:g} m) is below two pixels ({2 * pix:g} m): the mesh cannot "
                        "resolve the bathymetry that finely")

    z = project.compose(dtype=np.float32).astype(float)
    invalid = z == project.nodata
    z[invalid] = np.nan
    result = extract_boundaries(z, grid, ssh=ssh, options=boundary, min_size=min_size,
                                structures=_structure_footprints(project))
    warnings += result.warnings

    tif = folder / f"{name}.tif"
    values = np.where(invalid, project.nodata, -z if depth else z)
    write_geotiff(tif, values, grid, proj, project.nodata,
                  tags={"VALUES": "depth" if depth else "elevation", "SEA_LEVEL": str(ssh)})
    if depth:
        import rasterio

        with rasterio.open(tif, "r+") as dst:
            dst.set_band_description(1, "depth (m, positive down)")
    shp = write_boundary_shapefile(folder / f"{name}.shp", result.arcs, proj)

    def ref(p: Path) -> str:
        return str(p.resolve()) if absolute_paths else p.name

    try:
        generator = f"heightmap_cad {version('heightmap-cad')}"
    except PackageNotFoundError:  # pragma: no cover
        generator = "heightmap_cad"
    xmin, ymin, xmax, ymax = result.rect
    tags = sorted(result.tag_lengths())
    summary = [f"domain {xmax - xmin:g} x {ymax - ymin:g} m, pixel {grid.res_x:g} x {grid.res_y:g} m, "
               f"sea level {ssh:g} m, projection lon_0={proj.lon_0:g} lat_0={proj.lat_0:g}"]
    summary += [f"arcs {tag}: {n} ({length:.0f} m)" for tag, (n, length) in sorted(result.tag_lengths().items())]
    summary += [f"WARNING: {w}" for w in warnings]
    launch = "python -m meshtool input.yaml" if not absolute_paths else f"python -m meshtool {folder.resolve() / 'input.yaml'}"
    text = build_input_yaml(name=name, tif=ref(tif), shp=ref(shp), mesh=ref(folder / f"{name}.msh"),
                            proj4=proj.proj4, min_size=min_size, tags=tags, options=boundary, mesh_options=mesh,
                            depth=depth, ssh=ssh, inside_point=result.inside_point, summary=summary,
                            launch=launch, generator=generator)
    yaml_path = folder / "input.yaml"
    yaml_path.write_text(text, encoding="utf-8")

    json_path = None
    if save_project_json:
        json_path = save_project(project, folder / f"{name}.json")
    return MeshtoolCase(folder=folder, name=name, tif=tif, shp=shp, yaml=yaml_path, project_json=json_path,
                        boundary=result, min_size=min_size, warnings=warnings)
