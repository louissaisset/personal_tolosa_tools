#!/usr/bin/env python3

from contextlib import contextmanager, nullcontext
from time import perf_counter
from pathlib import Path
import argparse
from numpy import atleast_1d
from geopandas import GeoDataFrame
import matplotlib.pyplot as plt

# =============================================================================
# Helpers
# =============================================================================

def p_colorize(text, color_code):
    """Adds color to terminal output"""
    return f"\033[{color_code}m{text}\033[0m"

def p_error(message, verbose=True):
    """Prints an error message in red"""
    print(f"    {p_colorize('ERROR:', '31')} {message}") if verbose else nullcontext()

def p_ok(message, verbose=True):
    """Prints an ok message in green"""
    print(f"       {p_colorize('OK:', '32')} {message}") if verbose else nullcontext()

def p_warning(message, verbose=True):
    """Prints a warning message in yellow"""
    print(f"  {p_colorize('WARNING:', '33')} {message}") if verbose else nullcontext()


@contextmanager
def _timer(name: str = ''):
    start = perf_counter()
    yield
    end = perf_counter()
    p_ok(f"{name}   {end - start:.6f}s")

def p_timer(name: str = '', verbose: bool = False):
    """Returns p_timer if verbose, else a silent no-op."""
    return _timer(name) if verbose else nullcontext()

def _check_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise p_error(f"[ERROR] {label} not found: {path}")

def _check_output_dir(path: Path) -> None:
    if not path.parent.exists():
        raise p_error(f"[ERROR] Output directory does not exist: {path.parent}")

def _resolve_args(args: argparse.Namespace) -> argparse.Namespace:
    """
    Post-process parsed arguments:
      1. Resolve all paths relative to the working directory.
      2. Fill geometry parameters that were left as None with their reso-relative defaults.
    """

    # -------------------------------------------------------------------------
    # 1. Working directory
    # -------------------------------------------------------------------------
    current_path = Path(args.workdir) if args.workdir is not None else Path.cwd()
    args.workdir = current_path

    # -------------------------------------------------------------------------
    # 2. Path resolution
    # -------------------------------------------------------------------------
    ltm_file = Path(args.ltm_file)
    args.ltm_file = ltm_file if ltm_file.is_absolute() else current_path / ltm_file
    
    tif_file = Path(args.tif_file)
    args.tif_file = tif_file if tif_file.is_absolute() else current_path / tif_file
    
    shp_file = Path(args.shp_file)
    args.shp_file = shp_file if shp_file.is_absolute() else current_path / shp_file
    
    shp_file_interior = Path(args.shp_file_interior)
    args.shp_file_interior = shp_file_interior if shp_file_interior.is_absolute() else current_path / shp_file_interior

    save_in = Path(args.save_in)
    args.save_in = save_in if save_in.is_absolute() else current_path / save_in

    # -------------------------------------------------------------------------
    # 3. Reso-relative geometry defaults
    # -------------------------------------------------------------------------
    r = args.reso
    defaults = {
        "tombolo_dmin":  1.0  * r,
        "tombolo_dmax":  3.0  * r,
        "smooth_buff":   2.0  * r,
        "simplify_tol":  0.1  * r,
        "island_dist":   5.0  * r,
        "island_perim":  10.0 * r,
        "island_area":   15.0 * r ** 2,
        "infra_buff":    1.5  * r,
        "infra_sep_buff":3.0  * r,
    }
    for attr, value in defaults.items():
        if getattr(args, attr) is None:
            setattr(args, attr, value)

    # -------------------------------------------------------------------------
    # 4. Index-relative geometry values
    # -------------------------------------------------------------------------
    args.land_index  = atleast_1d(args.land_index)  if args.land_index else []
    args.ocean_index = atleast_1d(args.ocean_index) if args.ocean_index else []

    return args


def _print_nice_args(args: argparse.Namespace) -> None:
    """
    Prints the most important contents of the parsed arguments
    """
    v = args.verbose
    p_ok("Parsed arguments:",                              verbose=v)
    p_ok("  -- I/O --",                                    verbose=v)
    p_ok(f"  workdir:           {args.workdir}",           verbose=v)
    p_ok(f"  save_in:           {args.save_in}",           verbose=v)
    p_ok(f"  shp_file:          {args.shp_file}",          verbose=v)
    p_ok(f"  shp_file_interior: {args.shp_file_interior}", verbose=v)
    p_ok(f"  ltm_file:          {args.ltm_file}",          verbose=v)
    p_ok(f"  tif_file:          {args.tif_file}",          verbose=v)

    p_ok("  -- SHP construction method --",                verbose=v)
    p_ok(f"  method:    Methode {args.method}",            verbose=v)

    p_ok("  -- Mesh resolution --",                         verbose=v)
    p_ok(f"  reso:              {args.reso} m",             verbose=v)

    p_ok("  -- EXTER boundary --",                          verbose=v)
    p_ok(f"  exter_buff:        {args.exter_buff} m",       verbose=v)
    p_ok(f"  relax_buffer:      {args.relax_buffer}",       verbose=v)
    p_ok(f"  land_index:        {args.land_index}",         verbose=v)
    p_ok(f"  ocean_index:       {args.ocean_index}",        verbose=v)

    p_ok("  -- Tombolo filtering --",                       verbose=v)
    p_ok(f"  tombolo_dmin:      {args.tombolo_dmin} m",     verbose=v)
    p_ok(f"  tombolo_dmax:      {args.tombolo_dmax} m",     verbose=v)

    p_ok("  -- Smoothing --",                               verbose=v)
    p_ok(f"  smooth_buff:       {args.smooth_buff} m",      verbose=v)
    p_ok(f"  simplify_tol:      {args.simplify_tol} m",     verbose=v)

    p_ok("  -- Island removal --",                          verbose=v)
    p_ok(f"  island_dist:       {args.island_dist} m",      verbose=v)
    p_ok(f"  island_perim:      {args.island_perim} m",     verbose=v)
    p_ok(f"  island_area:       {args.island_area} m²",     verbose=v)

    p_ok("  -- Infrastructure --",                          verbose=v)
    p_ok(f"  infra_buff:        {args.infra_buff} m",       verbose=v)
    p_ok(f"  infra_sep_buff:    {args.infra_sep_buff} m",   verbose=v)
    print("  ------------------")


def _plot_gdf(gdf: GeoDataFrame,
              key: str = 'index',
              LTM: GeoDataFrame = GeoDataFrame()) -> None:

    fig, ax = plt.subplots(1, 1, figsize=(12, 8))

    if key == 'index':
        column = gdf.index
    else:
        column = gdf.get(key)
        
    # Create the plot
    gdf.plot(column=column,
             cmap='viridis',
             categorical=True,
             legend=True,
             linewidth=2,
             ax=ax)
    
    # plot additional LTM if given
    if any(LTM):
        LTM.to_crs(gdf.crs).plot(
            ax=ax, 
            color="gray", 
            linewidth=0.8, 
            alpha=0.5, 
            label="LTM coastline"
            )
        
    # Improve legend
    if ax.get_legend():
        legend = ax.get_legend()
        legend.set_title('Physical Type')

    # Add grid
    ax.grid(True, linestyle='--', alpha=0.6, linewidth=0.5)
    ax.set_axisbelow(True)

    # Improve tick labels
    for label in ax.get_yticklabels():
        label.set_rotation(90)
        label.set_verticalalignment('center')
        label.set_horizontalalignment('center')

    for label in ax.get_xticklabels():
        label.set_rotation(0)
        label.set_verticalalignment('center')

    plt.tight_layout()
    plt.show()

    return None


