#!/usr/bin/env python3

from pathlib import Path
import argparse
import sys

from .constants import (
    LTM_DEFAULT_PATH, EXTER_SHP_DEFAULT_PATH, TIF_DEFAULT_PATH,
    INTER_SHP_DEFAULT_PATH, RESULT_DEFAULT_NAME,
    RESO_DEFAULT, EXTER_BUFFER_DEFAULT, METHOD_DEFAULT, 
    RELAX_BUFFER_DEFAULT
    )
from .common import (
    p_error, p_ok,
    _check_file, _check_output_dir, 
    _resolve_args, _print_nice_args,
    p_timer, _plot_gdf
    )
from .processing import _plot_all
from .pipelines import PIPELINES

from geopandas import read_file

# =============================================================================
# Argument parsing
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="preprocess-meshtool/cli.py",
        description="Generates shp and tif files for later use of meshtool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # --- Base arguments ------------------------------------------------------
    parser.add_argument(
        "--ltm_file",
        type=Path,
        default=LTM_DEFAULT_PATH,
        help="Path to the LTM shoreline shapefile.",
        )
    parser.add_argument(
        "--shp_file", 
        type=Path,
        default=EXTER_SHP_DEFAULT_PATH,
        help="Path to the EXTER boundary shapefile, if any.",
        )
    parser.add_argument(
        "--shp_file_interior", 
        type=Path,
        default=INTER_SHP_DEFAULT_PATH,
        help="Path to the INTER boundary shapefile, if any. Used only for the default yaml creation.",
        )
    parser.add_argument(
        "--tif_file", 
        type=Path,
        default=TIF_DEFAULT_PATH,
        help="Path to the tif bathymetric map file, if any. Used only for plotting and tif projection",
        )
    parser.add_argument(
        "--reso",
        type=float,
        default=RESO_DEFAULT,
        help=("Target mesh resolution in metres. "
              "Controls smoothing, simplification and island-removal thresholds. "
              ),
        )

    # --- Processing parameters -----------------------------------------------
    parser.add_argument(
        "--method", "-m",
        type=str,
        default=METHOD_DEFAULT,
        choices=PIPELINES.keys(),
        metavar="METHOD",
        help=("Method used to process the shoreline. "
              "Either :"
              "    - 'polygon_exter', 'P' : Create a simple polygon layer on the fly "
              "    - 'direct',        'D' : smoothed coast and islands only, no inner line"
              "    - 'extended',      'E' : smoothed coast and islands only, no inner line"
              "    - 'corrected',     'C' : keep inner lines with buffered infrastructures. (default)"
              "    - 'only_infra',    'O' : keep only buffered infras. (for later mesh depth correction)"
              "    - 'yaml_meshtool', 'Y' : create a default yaml file corresponding to the shp files and arguments"
              "    - 'tif_projcut',   'T' : reads the tif file and cuts and projects it to the shp domain"
              ),
        )
    parser.add_argument(
        "--land_index",
        type=int,
        nargs="+",
        default=None,
        metavar="IDX",
        help=(
            "Space-separated indices of objects to keep as coast "
            "(0-based). "
            "If omitted, all candidate objects are plotted and the user is "
            "prompted interactively."
            ),
        )
    parser.add_argument(
        "--ocean_index",
        type=int,
        nargs="+",
        default=None,
        metavar="IDX",
        help=(
            "Space-separated indices of objects to keep as ocean "
            "(0-based). "
            "If omitted, all candidate objects are plotted and the user is "
            "prompted interactively."
            ),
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
        default=RESULT_DEFAULT_NAME,
        help='Name of resulting file (default: INNER.shp).'
        )

    # --- Geometry tuning parameters ------------------------------------------
    parser.add_argument(
        "--exter_buff",
        type=float,
        default=EXTER_BUFFER_DEFAULT,
        metavar="METERS",
        help=("Buffer distance applied to the EXTER boundary "
              "(negative = inward shrink). Default: -500 m."
              ),
        )
    parser.add_argument(
        "--relax_buffer",
        type=float,
        default=RELAX_BUFFER_DEFAULT,
        metavar="METERS",
        help=("Buffer distance applied to the ocean boundary when creating the EXTER file. "
              "Default: 0 m."
              ),
        )
    parser.add_argument(
        "--tombolo_dmin",
        type=float,
        default=None,
        metavar="METERS",
        help=("Inner radius of the tombolo-risk annular band: islands whose "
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
        help=("Outer radius of the tombolo-risk annular band: islands whose "
              "nearest larger neighbour is *farther* than this are left alone. "
              "Default: 3 × reso."
              ),
        )
    parser.add_argument(
        "--smooth_buff",
        type=float,
        default=None,
        metavar="METERS",
        help=("Buffer distance used during the morphological open "
              "(buffer then unbuffer) smoothing pass. "
              "Default: 2 × reso."
              ),
        )
    parser.add_argument(
        "--simplify_tol",
        type=float,
        default=None,
        metavar="METERS",
        help=("Douglas-Peucker tolerance applied when simplifying polygon "
              "boundaries (coast and infrastructure). "
              "Default: 0.1 × reso."
              ),
        )
    parser.add_argument(
        "--island_dist",
        type=float,
        default=None,
        metavar="METERS",
        help=("Proximity threshold for island removal: an island is a removal "
              "candidate if a larger neighbour lies within this distance. "
              "Default: 5 × reso."
              ),
        )
    parser.add_argument(
        "--island_perim",
        type=float,
        default=None,
        metavar="METERS",
        help=("Minimum perimeter (metres) below which a polygon is removed "
              "during the small-island filtering step. "
              "Default: 10 × reso."
              ),
        )
    parser.add_argument(
        "--island_area",
        type=float,
        default=None,
        metavar="M2",
        help=("Minimum area (m²) below which a polygon is removed during the "
              "small-island filtering step. "
              "Default: 15 × reso²."
              ),
        )
    parser.add_argument(
        "--infra_buff",
        type=float,
        default=None,
        metavar="METERS",
        help=("Buffer distance applied to infrastructure lines to generate "
              "their contour polygon. "
              "Default: 1.5 × reso."
              ),
        )
    parser.add_argument(
        "--infra_sep_buff",
        type=float,
        default=None,
        metavar="METERS",
        help=("Larger buffer distance applied to infrastructure lines to carve "
              "them out of the coast/island polygons (separation mask). "
              "Default: 3 × reso."
              ),
        )

    # --- Behaviour flags -----------------------------------------------------
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Print per-step timing information.",
        )
    parser.add_argument(
        "--no_plot",
        action="store_true",
        help=("Skip the final diagnostic plot. "
            "Ignored when --land_index is not provided, because the "
            "interactive polygon-selection plot is always shown in that case."
            ),
        )
    parser.add_argument(
        "--only_plot",
        action="store_true",
        help=("Only plot the contents of shp_file, shp_file_interior and ltm_file"),
        )
    parser.add_argument(
        "--only_yaml",
        action="store_true",
        help=("Only write the default yaml file."),
        )
    parser.add_argument(
        "--only_tif",
        action="store_true",
        help=("Only cut and project the tif file"),
        )
    parser.add_argument(
        "--with_yaml", 
        action="store_true",
        help="Write a default yaml file for using meshtool",
        )
    parser.add_argument(
        "--with_tif", 
        action="store_true",
        help="Cut, project and save the tif depths at the end of the pipe",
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
    _print_nice_args(args)
    
    _check_output_dir(args.save_in.parent)
    
    # =========================================================================
    # Plotting only the contents of available files
    # =========================================================================
    if args.only_plot:
        import matplotlib.pyplot as plt
        import rasterio
        import rasterio.plot
        
        tiff = rasterio.open(args.tif_file)
        fig, ax = plt.subplots(1, 1)
        rasterio.plot.show(tiff, ax=ax)
        plt.show
        
        _plot_all(args, verbose=args.verbose)
        sys.exit()
            
    # =========================================================================
    # Writing only the default yaml file
    # =========================================================================
    if args.only_yaml:
        yaml = PIPELINES['yaml_meshtool'](args, verbose=args.verbose)
        sys.exit()
    
    # =========================================================================
    # Writing only the tif file cut and projected over the EXTER boundary
    # =========================================================================
    if args.only_tif: 
        _check_file(args.shp_file,   "EXTER boundary shapefile")
        _check_file(args.tif_file,   "Depth Tif file")
        tif = PIPELINES['tif_projcut'](args, verbose=args.verbose)
        sys.exit()
        
    # =========================================================================
    # Select the processing pipe
    # =========================================================================
    method_key = args.method
    if method_key not in PIPELINES.keys():
        raise p_error(f"Invalid method '{args.method}'. Available: {', '.join(sorted(PIPELINES.keys()))}")
    
    # =========================================================================
    # Loading the original shapefiles
    # =========================================================================
    with p_timer("Reading the LTM shapefile", verbose=args.verbose):
        _check_file(args.ltm_file,   "LTM shoreline shapefile")
        LTM_gdf   = read_file(args.ltm_file)
    
    
    # =========================================================================
    # Read the EXTER shapefile, or create and save it
    # =========================================================================
    if args.shp_file.is_file(): # Read the shp_file
        with p_timer("Reading the EXTER shapefile", verbose=args.verbose):
            EXTER_gdf = read_file(args.shp_file)
    else: # Manually create an EXTER boundary
        with p_timer("Running pipeline: P", verbose=args.verbose):
            EXTER_gdf = PIPELINES['P'](LTM_gdf, args, verbose=args.verbose)
        
        # If it is the only thing to do, plot and exit
        if method_key in ["polygon_exter", "P"] and not args.no_plot:
            _plot_gdf(EXTER_gdf, 'physical')
            sys.exit()

    # =========================================================================
    # Run the rest of the processing pipes
    # =========================================================================
    if method_key not in ["yaml_meshtool", "Y", 
                          "polygon_exter", "P", 
                          "tif_projcut", "T"]:
        p_ok(f"Running pipeline: {args.method}", verbose=args.verbose)
        result = PIPELINES[method_key](EXTER_gdf, LTM_gdf, args, verbose=args.verbose)
        
    # =========================================================================
    # Plot the results of the pipe
    # =========================================================================
    if not args.no_plot or method_key in ["yaml_meshtool", "Y"]:
        _plot_gdf(result, 'physical')

    if method_key in ["tif_projcut", "T"] or args.with_tif:
        tif = PIPELINES["tif_projcut"](args, verbose=args.verbose)
    
    if method_key in ["yaml_meshtool", "Y"] or args.with_yaml:
        yaml = PIPELINES["yaml_meshtool"](args, verbose=args.verbose)
        
    
if __name__ == "__main__":
    main()


