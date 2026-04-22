#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Apr  3 17:17:39 2026

@author: llsaisset
"""

from . import processing as proc
from .constants import YAML_TEMPLATE_DEFAULT
from .common import p_timer, p_ok
from geopandas import GeoDataFrame
from pathlib import Path

from numpy import empty, newaxis, where, nan
from geopandas import read_file, GeoSeries
import rasterio
import rasterio.mask
import rasterio.plot
from rasterio.warp import calculate_default_transform, reproject, Resampling
from shapely.geometry import mapping
import matplotlib.pyplot as plt
from rasterio.windows import from_bounds
from rasterio.features import geometry_mask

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
    
    # Clean the columns
    result = result[['physical'] + [result.geometry.name]]
    
    # Save the results
    result.to_file(args.save_in)
    args.shp_file_interior = args.save_in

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
    
    # Clean the columns
    result = result[['physical'] + [result.geometry.name]]
    
    # Save the results
    result.to_file(args.save_in)
    args.shp_file = args.save_in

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
    
    # Clean the columns
    result = result[['physical'] + [result.geometry.name]]
    
    # Save the results
    result.to_file(args.save_in)
    args.shp_file_interior = args.save_in
    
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
    
    # Clean the columns
    result = result[['physical'] + [result.geometry.name]]
    
    # Save the results
    result.to_file(args.save_in)
    args.shp_file_interior = args.save_in
    
    return result


def pipe_method_p(LTM_gdf, args, verbose=True) -> GeoDataFrame:
    """
    Method P — polygon_exter: select a polygon and process it as an exterior
    shp file. Can then be used for the rest of the shp processing pipes.
    """
    
    poly_stereo = proc._create_EXTER_polygon(LTM_gdf, args, verbose=verbose)
    result = proc._cut_EXTER_add_physical(LTM_gdf, poly_stereo, args, verbose=verbose)
    
    # Clean the columns
    result = result[['physical'] + [result.geometry.name]]
    
    file = args.save_in if args.method in ["polygon_exter", "P"] else args.workdir / 'EXTER.shp'
    result.to_file(file)
    
    args.shp_file = file
    
    return result


def pipe_methode_t(args, verbose=True) -> None:
    """
    Tif cutting and projecting on the EXTER shp
    """

    p_ok("Opening tif and shp files", args.verbose)
    # -- 1. Read SHP ----------------------------------------------------------
    with p_timer(f"Read the shapefile: {args.shp_file}", args.verbose):
        gdf = read_file(args.shp_file)
        shp_crs = gdf.crs
        if shp_crs is None:
            raise ValueError("Shapefile has no CRS defined.")

    # -- 2. Open TIF (metadata only, no data loaded yet) ----------------------
    with rasterio.open(args.tif_file) as src:
        tif_crs = src.crs
        if tif_crs is None:
            raise ValueError("TIF file has no CRS defined.")

        # -- 3. Build clip geometry in the TIF's CRS --------------------------
        # Reproject the vector (cheap) instead of the raster (expensive).
        buffer_dist = abs(getattr(args, "exter_buff", args.reso))
        clip_geom = (
            gdf.geometry
            .union_all()
            .buffer(buffer_dist)
        )
        clip_geom = gdf.geometry.union_all().convex_hull.buffer(buffer_dist)

        if tif_crs != shp_crs:
            p_ok("Reprojecting SHP CRS to TIF CRS", args.verbose)
            temp_gdf = GeoSeries(clip_geom, crs=shp_crs)
            clip_geom_proj = temp_gdf.to_crs(tif_crs)
            clip_geom = clip_geom_proj.geometry.values[0]

        clip_shapes = [mapping(clip_geom)]

        # -- 4. Clip the TIF in its native CRS (window read — RAM-safe) -------
        p_ok("Clipping TIF in its native CRS")
        
        # --- Step A: read only the bounding-box window (minimal I/O) ---
        p_ok("Windowing the TIF", args.verbose)
        bbox = clip_geom.bounds  # (minx, miny, maxx, maxy)
        window = from_bounds(*bbox, transform=src.transform)
        window = window.intersection(
            rasterio.windows.Window(0, 0, src.width, src.height)  # clamp to raster extent
        )
        win_transform = src.window_transform(window)
        win_data      = src.read(window=window)   # only this tile is read from disk
        
        
        # --- Step B: apply the exact polygon mask on the small tile ----------
        p_ok("Clipping the TIF over the buffered shp ", args.verbose)
        mask = geometry_mask(
            clip_shapes,
            transform=win_transform,
            invert=True,                  # True = keep inside the polygon
            out_shape=(win_data.shape[1], win_data.shape[2]),
        )
        
        nodata = src.nodata if src.nodata is not None else nan
        clipped = where(mask[newaxis, :, :], win_data, nodata)
        
        clip_transform = win_transform
        clipped_meta = src.meta.copy()
        clipped_meta.update({
            "transform": clip_transform,
            "width":     clipped.shape[2],
            "height":    clipped.shape[1],
            "driver":    "GTiff",
            "nodata":    nodata,
        })

    # -- 5. Reproject the *small* clipped raster -> SHP CRS -------------------
    if tif_crs == shp_crs:
        p_ok("CRS match - skipping reprojection.")
        final_data      = clipped
        final_meta      = clipped_meta.copy()
        final_meta["crs"] = shp_crs
    else:
        p_ok("CRS do not match - Reprojecting clipped raster", args.verbose)
        dst_transform, dst_width, dst_height = calculate_default_transform(
            tif_crs, shp_crs,
            clipped_meta["width"],
            clipped_meta["height"],
            *rasterio.transform.array_bounds(
                clipped_meta["height"],
                clipped_meta["width"],
                clip_transform,
            ),
        )

        final_data = empty(
            (clipped.shape[0], dst_height, dst_width),
            dtype=clipped_meta["dtype"],
        )

        reproject(
            source=clipped,
            destination=final_data,
            src_transform=clip_transform,
            src_crs=tif_crs,
            dst_transform=dst_transform,
            dst_crs=shp_crs,
            src_nodata=clipped_meta.get("nodata"),
            dst_nodata=clipped_meta.get("nodata"),
            resampling=Resampling.bilinear,
        )

        # final_transform = dst_transform
        final_meta = clipped_meta.copy()
        final_meta.update({
            "crs":       shp_crs,
            "transform": dst_transform,
            "width":     dst_width,
            "height":    dst_height,
        })

    # -- 6. Save --------------------------------------------------------------
    file: Path = (
        args.save_in
        if args.method in ["tif_projcut", "T"]
        else args.workdir / "DEPTH.tif"
    )
    final_meta.update({"driver": "GTiff"})#, "compress": "lzw"})
    with rasterio.open(file, "w", **final_meta) as dst:
        dst.write(final_data)
    p_ok(f"Saved to {file}", args.verbose)
    p_ok(f"Output size : {final_meta['width']} × {final_meta['height']} px", args.verbose)
    
    args.tif_file = file
    
    return

def pipe_methode_y(args, verbose=True) -> str: 
    """
    Generates a default meshtool YAML from *args* (as returned by _resolve_args).
    """
    
    # Read params
    tif_file          = args.tif_file
    shp_file          = args.shp_file
    shp_file_interior = args.shp_file_interior
    reso              = args.reso
    
    
    # Default completion for future meshtool files
    path_to_future_files = shp_file.parent
    msh_file          = path_to_future_files / f"{shp_file.stem.split('.')[0]}.msh"
    projBathyFile     = path_to_future_files / 'regional.depth-ele.a'
    
    # Read contents
    input_srs = proc._get_proj4(shp_file)
    # Correct 'stere' into 'sterea'
    if '+proj=stere ' in input_srs:
        input_srs = input_srs.replace('+proj=stere ', '+proj=sterea ')
    exterior_tags = proc._read_physical_tags(shp_file)
    
    # Select contents
    interior_tags:      list[str] = []
    interior_tag_str:   str       = "None"
    if shp_file_interior.exists():
        interior_tags    = proc._read_physical_tags(shp_file_interior)
        interior_tag_str = ", ".join(interior_tags)
 
    # Union of all tags drives the physicalsBC entries
    all_tags = sorted(set(exterior_tags) | set(interior_tags))
    
    # Build the yaml contents
    entries       = proc._build_physicals_bc_entries(all_tags, reso)
    physicals_bc  = proc._render_physicals_bc(entries)
    content = YAML_TEMPLATE_DEFAULT.format(
        tif_file              = tif_file,
        shp_file              = shp_file,
        shp_file_interior     = shp_file_interior if shp_file_interior.exists() else "None",
        physical_tag_interior = interior_tag_str,
        input_srs             = input_srs,
        min_size              = reso,
        physicals_bc          = physicals_bc,
        msh_file              = msh_file, 
        projBathyFile         = projBathyFile, 
    )
    
    # Write and save
    if args.method in ["yaml_meshtool", "Y"]:
        filename = args.save_in
    else:
        filename = args.workdir / "MESHTOOL_YAML.yaml"
    filename.write_text(content, encoding="utf-8")
    p_ok(f"Written to: {filename}", args.verbose)
    
    command = ("conda activate meshtool-env; "
               f"python3 -m meshtool {filename} -tool create_mesh; "
               f"python3 -m meshtool {filename} -tool bathy_smooth; "
               f"python3 -m meshtool {filename} -tool regional_grid; "
               f"python3 -m meshtool {filename} -tool diagnostic")
    
    p_ok("Run the following command:", args.verbose)
    p_ok(command, args.verbose)
    
    return content

# Registry for easy dispatch & future extension
PIPELINES = {
    "polygon_exter": pipe_method_p,
    "P": pipe_method_p,
    "corrected": pipe_methode_c,
    "C": pipe_methode_c,
    "direct": pipe_methode_d,
    "D": pipe_methode_d,
    "extended": pipe_methode_e,
    "E": pipe_methode_e,
    "only_infra": pipe_methode_o,
    "O": pipe_methode_o,
    "tif_projcut": pipe_methode_t,
    "T": pipe_methode_t,
    "yaml_meshtool": pipe_methode_y,
    "Y": pipe_methode_y
    }