"""``heightmap-cad-meshtool project.json``: write the mesh-tool inputs (GeoTIFF, boundary shapefile, input.yaml)
of a project into one folder. Also ``python -m heightmap_cad.meshtool_cli``."""

from __future__ import annotations

import argparse
from pathlib import Path

from .io.meshtool import CONSTRAINTS, KEEP_MODES, BoundaryOptions, MeshOptions, export_meshtool_case


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="heightmap-cad-meshtool",
        description="Write <name>.tif, <name>.shp and input.yaml, the inputs of mesh-tool, for a heightmap_cad project.")
    ap.add_argument("project", help="project JSON file")
    ap.add_argument("--out", help="output folder (default: <project>_meshtool next to the project file)")
    ap.add_argument("--name", help="base name of the files (default: the project file name)")
    ap.add_argument("--ssh", type=float, default=0.0, help="sea level in m; water is where z <= ssh (default 0)")
    ap.add_argument("--depth", action="store_true",
                    help="write the GeoTIFF as positive depths (bathy_z_direction: down); the project stays in elevations")
    ap.add_argument("--absolute-paths", action="store_true", help="write absolute paths in input.yaml")
    ap.add_argument("--no-json", action="store_true", help="do not copy the project JSON into the folder")

    g = ap.add_argument_group("boundary extraction")
    g.add_argument("--open-tag", default="obc", help="name of the open-boundary arcs (default obc)")
    g.add_argument("--coast-tag", default="land", help="name of the coast arcs (default land)")
    g.add_argument("--island-tag", default="island", help="name of the island arcs (default island)")
    g.add_argument("--structure-tag", default="structure",
                    help="name of the coast arcs on coastal structures (default structure)")
    g.add_argument("--no-structure-tag", action="store_true", help="do not name structure arcs apart")
    g.add_argument("--split-open-sides", action="store_true", help="one open boundary per side: obc_west, obc_east, ...")
    g.add_argument("--number-islands", action="store_true", help="island1, island2, ... instead of one name")
    g.add_argument("--keep", choices=KEEP_MODES, default="edge",
                    help="water bodies to mesh: those touching the raster edge (default), the largest, or all")
    g.add_argument("--min-area", type=float, help="drop islands and water bodies smaller than this, m2 (default min-size squared)")
    g.add_argument("--simplify", type=float, help="Douglas-Peucker tolerance of the contour, m (default half a pixel)")
    g.add_argument("--bounds", type=float, nargs=4, metavar=("XMIN", "YMIN", "XMAX", "YMAX"),
                    help="mesh this part of the raster only (local plane, m)")
    g.add_argument("--inset", type=float, default=0.0, help="shrink the domain from the edges by this distance, m")
    g.add_argument("--structure-buffer", type=float, help="distance from a structure footprint within which a coast arc "
                                                           "counts as structure, m (default two pixels)")

    m = ap.add_argument_group("input.yaml values")
    m.add_argument("--min-size", type=float, help="smallest mesh cell, m (default two pixels)")
    m.add_argument("--mesh-crs", help="coordinate system of the mesh (default: the project's stereographic projection)")
    m.add_argument("--constraints", default="distance,wave_length,bathy_grad",
                    help=f"comma-separated, among {', '.join(CONSTRAINTS[:4])} (default distance,wave_length,bathy_grad)")
    m.add_argument("--period-min", type=float, default=10.0, help="shortest wave period to resolve, s (default 10)")
    m.add_argument("--nb-pts", type=int, default=10, help="points per wavelength (default 10)")
    m.add_argument("--h-min", type=float, default=0.2, help="depth below which bathymetry constraints are ignored, m")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from .io.project_json import load_project

    path = Path(args.project)
    project = load_project(path)
    out = Path(args.out) if args.out else path.with_name(path.stem + "_meshtool")
    boundary = BoundaryOptions(
        open_tag=args.open_tag, coast_tag=args.coast_tag, island_tag=args.island_tag,
        structure_tag=None if args.no_structure_tag else args.structure_tag,
        split_open_sides=args.split_open_sides, number_islands=args.number_islands, keep=args.keep,
        min_area=args.min_area, simplify=args.simplify, bounds=tuple(args.bounds) if args.bounds else None,
        inset=args.inset, structure_buffer=args.structure_buffer)
    mesh = MeshOptions(
        min_size=args.min_size, coordinatesystem=args.mesh_crs,
        constraints=tuple(c.strip() for c in args.constraints.split(",") if c.strip()),
        period_min=args.period_min, nb_pts=args.nb_pts, h_min=args.h_min)
    case = export_meshtool_case(project, out, args.name or path.stem, ssh=args.ssh, depth=args.depth,
                                boundary=boundary, mesh=mesh, absolute_paths=args.absolute_paths,
                                save_project_json=not args.no_json)
    print(case.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
