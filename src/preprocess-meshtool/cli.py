#!/usr/bin/env python3


import sys
from pathlib import Path
import argparse

from .constants import METHODS
from .common import (
    _check_file, _check_output_dir, 
    _resolve_args, _print_nice_args,
    p_timer, _plot_gdf
)
from .pipelines import PIPELINES
from .common import p_error, p_ok
from geopandas import read_file

# =============================================================================
# Argument parsing
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="launch_create_inter_shp_reso.py",
        description="Generate an inner shoreline shapefile from EXTER + LTM inputs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # --- Positional arguments ------------------------------------------------
    parser.add_argument(
        "shp_file",
        type=Path,
        help="Path to the EXTER boundary shapefile (.shp).",
    )
    parser.add_argument(
        "reso",
        type=float,
        help=(
            "Target mesh resolution in metres. "
            "Controls smoothing, simplification and island-removal thresholds. "
        ),
    )

    # --- Processing parameters -----------------------------------------------
    parser.add_argument(
        "--method", "-m",
        type=str,
        default="C",
        choices=METHODS,
        metavar="METHOD",
        help=(
            "Method used to process the shoreline. "
            "Either :"
            "    - 'direct',     'd' : smoothed coast and islands only, no inner line"
            "    - 'extended',   'e' : smoothed coast and islands only, no inner line"
            "    - 'corrected',  'c' : keep inner lines with buffered infrastructures. (default)"
            "    - 'only_infra', 'o' : keep only buffered infras. (for later mesh depth correction)"
        ),
    )
    parser.add_argument(
        "--kept_poly",
        type=int,
        nargs="+",
        default=None,
        metavar="IDX",
        help=(
            "Space-separated indices of polygons to keep as coastline "
            "(0-based). "
            "If omitted, all candidate polygons are plotted and the user is "
            "prompted interactively."
        ),
    )
    parser.add_argument(
        "--exter_buff",
        type=float,
        default=-500,
        metavar="METERS",
        help=(
            "Buffer distance applied to the EXTER boundary "
            "(negative = inward shrink). Default: -500 m."
        ),
    )
    parser.add_argument(
        "--ltm_file",
        type=Path,
        default="/local/home/lsaisset/DATA/CONFIG_DATA/SHP_LAYERS/LTM_ATL.shp",
        help="Path to the LTM shoreline shapefile (.shp).",
    )
    parser.add_argument(
        "--workdir", "-w",
        type=str,
        default=None,
        help="Working directory (default: directory of the input mesh file).",
    )
    parser.add_argument(
        '--save_in', '-s',
        type=str,
        default='NEW.shp',
        help='Name of resulting file (default: INNER.shp).'
    )

    # --- Geometry tuning parameters ------------------------------------------
    parser.add_argument(
        "--tombolo_dmin",
        type=float,
        default=None,
        metavar="METERS",
        help=(
            "Inner radius of the tombolo-risk annular band: islands whose "
            "nearest larger neighbour is *closer* than this are assumed to be "
            "touching/overlapping and are kept. "
            "Default: 1 × reso."
        ),
    )
    parser.add_argument(
        "--tombolo_dmax",
        type=float,
        default=None,
        metavar="METERS",
        help=(
            "Outer radius of the tombolo-risk annular band: islands whose "
            "nearest larger neighbour is *farther* than this are left alone. "
            "Default: 3 × reso."
        ),
    )
    parser.add_argument(
        "--smooth_buff",
        type=float,
        default=None,
        metavar="METERS",
        help=(
            "Buffer distance used during the morphological open "
            "(buffer then unbuffer) smoothing pass. "
            "Default: 2 × reso."
        ),
    )
    parser.add_argument(
        "--simplify_tol",
        type=float,
        default=None,
        metavar="METERS",
        help=(
            "Douglas-Peucker tolerance applied when simplifying polygon "
            "boundaries (coast and infrastructure). "
            "Default: 0.1 × reso."
        ),
    )
    parser.add_argument(
        "--island_dist",
        type=float,
        default=None,
        metavar="METERS",
        help=(
            "Proximity threshold for island removal: an island is a removal "
            "candidate if a larger neighbour lies within this distance. "
            "Default: 5 × reso."
        ),
    )
    parser.add_argument(
        "--island_perim",
        type=float,
        default=None,
        metavar="METERS",
        help=(
            "Minimum perimeter (metres) below which a polygon is removed "
            "during the small-island filtering step. "
            "Default: 10 × reso."
        ),
    )
    parser.add_argument(
        "--island_area",
        type=float,
        default=None,
        metavar="M2",
        help=(
            "Minimum area (m²) below which a polygon is removed during the "
            "small-island filtering step. "
            "Default: 15 × reso²."
        ),
    )
    parser.add_argument(
        "--infra_buff",
        type=float,
        default=None,
        metavar="METERS",
        help=(
            "Buffer distance applied to infrastructure lines to generate "
            "their contour polygon. "
            "Default: 1 × reso."
        ),
    )
    parser.add_argument(
        "--infra_sep_buff",
        type=float,
        default=None,
        metavar="METERS",
        help=(
            "Larger buffer distance applied to infrastructure lines to carve "
            "them out of the coast/island polygons (separation mask). "
            "Default: 3 × reso."
        ),
    )

    # --- Behaviour flags ------------------------------------------------------
    parser.add_argument(
        "--no_plot",
        action="store_true",
        help=(
            "Skip the final diagnostic plot. "
            "Ignored when --kept_poly is not provided, because the "
            "interactive polygon-selection plot is always shown in that case."
        ),
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Print per-step timing information.",
    )

    return parser.parse_args()





# =============================================================================
# Main
# =============================================================================

def main() -> None:
    # =========================================================================
    # Parsing arguments
    # =========================================================================
    args = _resolve_args(parse_args())

    _check_file(args.shp_file, "EXTER boundary shapefile")
    _check_file(args.ltm_file,   "LTM shoreline shapefile")
    _check_output_dir(args.save_in.parent)

    _print_nice_args(args)

    # =========================================================================
    # Loading the original shapefiles
    # =========================================================================
    with p_timer("Reading the shapefiles", verbose=args.verbose):
        LTM_gdf   = read_file(args.ltm_file)
        EXTER_gdf = read_file(args.shp_file)

    # =========================================================================
    # Select the processing pipe
    # =========================================================================
    method_key = args.method
    if method_key not in PIPELINES:
        raise p_error(f"Invalid method '{args.method}'. Available: {', '.join(sorted(PIPELINES.keys()))}")

    p_ok(f"Running pipeline: {args.method.upper()}", verbose=args.verbose)
    result = PIPELINES[method_key](EXTER_gdf, LTM_gdf, args, verbose=args.verbose)
    

    # =========================================================================
    # Save the result as a .shp file
    # =========================================================================
    with p_timer(f"Saving file as: {args.save_in}", verbose=args.verbose):
        result.to_file(args.save_in)

    # =========================================================================
    # Plot the results
    # =========================================================================
    if not args.no_plot:
        _plot_gdf(result, 'physical')


if __name__ == "__main__":
    main()


