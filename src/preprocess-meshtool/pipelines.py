#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Apr  3 17:17:39 2026

@author: llsaisset
"""

from . import processing as proc
from geopandas import GeoDataFrame

# =============================================================================
# PROCESSING PIPES
# =============================================================================

def pipe_methode_c(EXTER_gdf, LTM_gdf, args, verbose=True) -> GeoDataFrame:
    """
    Method C — corrected: smoothed coast + islands + buffered infrastructure
    contours. Infrastructure polygons are carved out of coast/island lines.
    """
    # --- shared steps --------------------------------------------------------
    BND, BND_buff, BND_buff_proj = proc._format_exter(
        EXTER_gdf, LTM_gdf, args, need_proj=True, verbose=verbose
    )
    merged_gdf        = proc._build_coast_island_polygons(EXTER_gdf, LTM_gdf, BND, args, verbose)
    merged_gdf        = proc._remove_tombolo(merged_gdf, args, verbose)
    smoothed          = proc._smooth_and_simplify(merged_gdf, args, True, verbose)
    clean_polys       = proc._remove_small_islands(smoothed, args, verbose)
    clean_inner_lines = proc._polygons_to_lines(clean_polys, BND_buff, verbose)
    infra_buff_merged, infra_lines = proc._extract_and_buffer_infra(
        LTM_gdf, BND_buff_proj, clean_inner_lines.crs, args, verbose
    )
    result = proc._merge_infra_and_coastline(
        infra_lines, infra_buff_merged, clean_inner_lines, args, verbose
        )

    return result


def pipe_methode_d(EXTER_gdf, LTM_gdf, args, verbose=True) -> GeoDataFrame:
    """
    Method D — direct: smoothed coast + islands + explicit exterior boundary
    segments (tagged oceani). Spurious loops are removed after assembly.
    """
    # --- shared steps --------------------------------------------------------
    BND, BND_buff      = proc._format_exter(EXTER_gdf, LTM_gdf, args, need_proj=False, verbose=verbose)
    merged_gdf         = proc._build_coast_island_polygons(EXTER_gdf, LTM_gdf, BND, args, verbose)
    merged_gdf         = proc._remove_tombolo(merged_gdf, args, verbose)
    smoothed           = proc._smooth_and_simplify(merged_gdf, args, True, verbose)
    clean_polys        = proc._remove_small_islands(smoothed, args, verbose)
    clean_inner_lines  = proc._polygons_to_lines(clean_polys, BND_buff, verbose)
    not_so_clean_lines = proc._build_outer_boundary_lines(BND_buff, clean_polys, clean_inner_lines, args, verbose)
    result             = proc._remove_spurious_loops(not_so_clean_lines, args, verbose)

    return result


def pipe_methode_e(EXTER_gdf, LTM_gdf, args, verbose=True) -> GeoDataFrame:
    """
    Method E — extended: smoothed coast + islands only, clipped to BND_buff.
    No infrastructure, no outer boundary segments.
    """
    # --- shared steps (nothing unique after _polygons_to_lines) --------------
    BND, BND_buff = proc._format_exter(EXTER_gdf, LTM_gdf, args, need_proj=False, verbose=verbose)
    merged_gdf    = proc._build_coast_island_polygons(EXTER_gdf, LTM_gdf, BND, args, verbose)
    merged_gdf    = proc._remove_tombolo(merged_gdf, args, verbose)
    smoothed      = proc._smooth_and_simplify(merged_gdf, args, True, verbose)
    clean_polys   = proc._remove_small_islands(smoothed, args, verbose)
    result        = proc._polygons_to_lines(clean_polys, BND_buff, verbose)
    return result

def pipe_methode_o(EXTER_gdf, LTM_gdf, args, verbose=True) -> GeoDataFrame:
    """
    Method O — only_infra: buffered infrastructure contours only.
    No coast or island geometry is processed.
    """
    BND, BND_buff, BND_buff_proj = proc._format_exter(
        EXTER_gdf, LTM_gdf, args, need_proj=True, verbose=verbose
    )
    result, _ = proc._extract_and_buffer_infra(
        LTM_gdf, BND_buff_proj, BND.crs, args, verbose
    )
    return result

def pipe_methode_y() -> None:
    # Read the EXTER, LTM and INTER shp
    
    # Extract the physical tags
    # -> CAUTION method d (for EXTER only)
    
    # ask for the exterior boundary
    # ask for the land boundaries
    
    # Add the relax1 and relax2  (add an arg.relax_length= 50*resolution exter)
    
    # Apply default l and d values based on 'args.reso'
    # -> Correct it based on the element min length (at least 3 cells)
    
    # Create the corresponding yaml file
    return

# Registry for easy dispatch & future extension
PIPELINES = {
    "corrected": pipe_methode_c,
    "C": pipe_methode_c,
    "direct": pipe_methode_d,
    "D": pipe_methode_d,
    "extended": pipe_methode_e,
    "E": pipe_methode_e,
    "only_infra": pipe_methode_o,
    "O": pipe_methode_o,
    "create_yaml": pipe_methode_y,
    "Y": pipe_methode_y
}