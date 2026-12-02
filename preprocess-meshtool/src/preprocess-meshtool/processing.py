#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from .constants import (
    REMOVED_CATSLC, 
    COASTAL_KEYWORDS, OFFSHORE_KEYWORDS, LAND_KEYWORDS
    )
from .common import p_timer, _plot_gdf, p_error
import argparse

from pathlib import Path
from copy import deepcopy
from collections import defaultdict

from numpy import atleast_1d, array, linspace
from pandas import concat, DataFrame
from geopandas import read_file, GeoDataFrame, clip
from shapely import intersection, STRtree
from shapely.ops import linemerge, polygonize, unary_union, polygonize_full, substring
from shapely.geometry import Polygon, MultiPolygon, LineString

import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.widgets import PolygonSelector

# =============================================================================
# TOOLS FOR SHP PROCESSING
# =============================================================================

def select_size_dist(poly, p, a, d):
    work = deepcopy(poly)
    work['perimeter'] = work.geometry.boundary.length
    work['area'] = work.geometry.area
    islands_mask = work.physical == 'island'

    tree = STRtree(work.geometry)
    left, right = tree.query(work.geometry, predicate='dwithin', distance=d)

    df_pairs = DataFrame({'left': left, 'right': right})
    df_pairs = df_pairs[df_pairs['left'] != df_pairs['right']]
    df_pairs = df_pairs[islands_mask.iloc[df_pairs['left']].values]
    df_pairs['area_left']  = work['area'].iloc[df_pairs['left'].values].values
    df_pairs['area_right'] = work['area'].iloc[df_pairs['right'].values].values

    too_close = df_pairs[df_pairs['area_right'] > df_pairs['area_left']]['left'].unique()
    too_close = work.index[too_close]

    small_perimeter = work['perimeter'] < p
    small_area = work['area'] < a
    in_too_close = work.index.isin(too_close)

    to_remove = small_perimeter | small_area | in_too_close

    return to_remove


def select_dist_range(poly, dmin, dmax):
    """
    Select polygons that have a bigger neighbour at a distance in (dmin, dmax).

    i.e. not touching/overlapping (further than dmin) but still close (closer than dmax).
    This is useful to identify isolated small islands sitting just offshore
    of a larger feature — too far to be merged, too close to be kept.

    Parameters
    ----------
    poly : GeoDataFrame with a 'physical' column
    dmin : minimum distance to a bigger neighbour (exclusive)
    dmax : maximum distance to a bigger neighbour (inclusive)
    """
    work = poly.copy()
    work['area'] = work.geometry.area
    islands_mask = work.physical == 'island'

    tree = STRtree(work.geometry)

    left_far, right_far   = tree.query(work.geometry, predicate='dwithin', distance=dmax)
    left_near, right_near = tree.query(work.geometry, predicate='dwithin', distance=dmin)

    pairs_far  = set(zip(left_far.tolist(),  right_far.tolist()))
    pairs_near = set(zip(left_near.tolist(), right_near.tolist()))

    pairs_band = pairs_far - pairs_near

    df_pairs = DataFrame(list(pairs_band), columns=['left', 'right'])

    df_pairs = df_pairs[df_pairs['left'] != df_pairs['right']]
    df_pairs = df_pairs[islands_mask.iloc[df_pairs['left']].values]

    df_pairs['area_left']  = work['area'].iloc[df_pairs['left'].values].values
    df_pairs['area_right'] = work['area'].iloc[df_pairs['right'].values].values
    df_pairs = df_pairs[df_pairs['area_right'] > df_pairs['area_left']]

    idx = df_pairs['left'].unique()
    in_range = work.index[idx] if idx.size > 0 else []

    return work.index.isin(in_range)


def _extract_split_points(geom) -> list:
    """
    Recursively collect Point geometries from any Shapely geometry type.
    LineString intersections (when coastline runs along the boundary) are
    reduced to their two endpoints so they still act as split locations.
    """
    from shapely.geometry import Point

    pts: list = []
    if geom is None or geom.is_empty:
        return pts

    gtype = geom.geom_type
    if gtype == "Point":
        pts.append(geom)
    elif gtype == "MultiPoint":
        pts.extend(list(geom.geoms))
    elif gtype == "LineString":
        coords = list(geom.coords)
        pts.append(Point(coords[0]))
        pts.append(Point(coords[-1]))
    elif gtype in ("MultiLineString", "GeometryCollection"):
        for g in geom.geoms:
            pts.extend(_extract_split_points(g))
    return pts


def _split_line_at_distances(line, distances: list):
    """
    Split *line* at the given *distances* (sorted, measured from line start).
    The last segment wraps around the end back to the first split point so
    that the closed polygon exterior is fully covered.

    Returns a list of LineString segments in order.
    """

    total = line.length
    n = len(distances)
    segments = []

    for i in range(n):
        start_d = distances[i]
        end_d   = distances[(i + 1) % n]

        if i < n - 1:
            seg = substring(line, start_d, end_d)
        else:
            # Wrap-around: last split point → end of line, then start → first split point
            tail  = substring(line, start_d, total)
            head  = substring(line, 0.0,     distances[0])
            merged = linemerge([tail, head])
            if merged.geom_type == "MultiLineString":
                # linemerge could not connect them (tiny gap); concatenate coords manually
                coords = list(tail.coords) + list(head.coords)
                seg = LineString(coords)
            else:
                seg = merged

        if seg and not seg.is_empty and seg.length > 1e-6:
            segments.append(seg)

    return segments


def _get_proj4(shp_path: Path) -> str:
    """Return the PROJ4 string of a shapefile's CRS."""
    gdf = read_file(shp_path)
    if gdf.crs is None:
        raise ValueError(f"'{shp_path}' has no CRS defined.")
    return gdf.crs.to_proj4()


def _read_physical_tags(shp_path: Path) -> list[str]:
    """Return sorted list of unique physical-tag values from a shapefile."""
    gdf = read_file(shp_path)
    if 'physical' in gdf.columns:
        return sorted(str(v) for v in gdf['physical'].dropna().unique())
    raise ValueError(f"No physical-tag column found in '{shp_path}'.\n")


# =============================================================================
# SHARED PROCESSING STEPS
# =============================================================================

def _format_exter(EXTER_gdf: GeoDataFrame,
                  LTM_gdf: GeoDataFrame,
                  args: argparse.Namespace,
                  need_proj: bool = False,
                  verbose: bool = True):
    """
    Build BND (single Polygon) and BND_buff (buffered boundary) from EXTER_gdf.

    Parameters
    ----------
    EXTER_gdf : GeoDataFrame
    LTM_gdf   : GeoDataFrame — only used when need_proj is True.
    args      : argparse.Namespace
    need_proj : bool
        If True, also return BND_buff_proj reprojected into LTM_gdf.crs.
        Used by methods C and O, which need to clip LTM features.
    verbose   : bool

    Returns
    -------
    BND           : GeoDataFrame  — single-row Polygon in EXTER_gdf.crs
    BND_buff      : GeoSeries     — buffered boundary in EXTER_gdf.crs
    BND_buff_proj : GeoDataFrame  — only when need_proj=True
    """
    with p_timer("Formatting the EXTER boundary", verbose=verbose):
        BND = GeoDataFrame(
            geometry=[Polygon(linemerge(EXTER_gdf.union_all()))],
            crs=EXTER_gdf.crs
        )
        BND_buff = BND.buffer(args.exter_buff)

        if need_proj:
            BND_buff_proj = (
                GeoDataFrame(geometry=BND_buff, crs=EXTER_gdf.crs)
                .to_crs(LTM_gdf.crs)
            )
            return BND, BND_buff, BND_buff_proj

    return BND, BND_buff


def _build_coast_island_polygons(EXTER_gdf: GeoDataFrame,
                                  LTM_gdf: GeoDataFrame,
                                  BND: GeoDataFrame,
                                  args: argparse.Namespace,
                                  verbose: bool = True) -> GeoDataFrame:
    """
    Clip and polygonize the LTM coastline inside BND, then tag each polygon
    as 'coast' or 'island'.

    The user is prompted interactively to select coast polygons when
    args.land_index is empty; the selection is stored back into args.land_index
    so subsequent calls within the same run skip the prompt.

    Parameters
    ----------
    EXTER_gdf : GeoDataFrame
    LTM_gdf   : GeoDataFrame
    BND       : GeoDataFrame — single-row Polygon (output of _format_exter)
    args      : argparse.Namespace

    Returns
    -------
    merged_gdf : GeoDataFrame with columns geometry and physical
    """
    with p_timer("Formatting the INNER contour into polygons", verbose=verbose):
        # Reproject LTM into EXTER crs and split coast / islands
        simpler_LTM = (
            GeoDataFrame(geometry=[linemerge(LTM_gdf.union_all())], crs=LTM_gdf.crs)
            .explode()
            .reset_index(drop=True)
            .to_crs(EXTER_gdf.crs)
        )
        coast_ini  = simpler_LTM[simpler_LTM.length == simpler_LTM.length.max()]
        island_ini = (
            simpler_LTM[simpler_LTM.index != coast_ini.index.values[0]]
            .reset_index(drop=True)
        )
        coast = coast_ini.reset_index(drop=True)

        # Clip coast to BND and polygonize
        simpler_coast = intersection(coast, BND).explode().reset_index(drop=True)
        merged = linemerge(
            list(simpler_coast.values.flatten())
            + list(BND.buffer(args.exter_buff / 2).boundary)
        )
        borders = unary_union(merged)
        poly = GeoDataFrame(geometry=list(polygonize(borders)), crs=coast.crs)

        # Interactive or pre-supplied coast polygon selection
        if not len(args.land_index):
            _plot_gdf(poly)
            inp = input("Polygons to be kept as shore (space separated): ")
            args.land_index = atleast_1d(inp.split()).astype(int)
        coast_poly = poly.iloc[args.land_index].reset_index(drop=True)

        # Polygonize islands (closed lines inside BND)
        simpler_island = (
            island_ini[island_ini.covered_by(BND.iloc[0].values[0])]
            .reset_index(drop=True)
        )
        simpler_island = simpler_island[simpler_island.is_closed]
        island_poly = GeoDataFrame(
            geometry=list(polygonize(unary_union(simpler_island))),
            crs=simpler_island.crs
        )

        merged_gdf = concat(
            [island_poly.assign(physical='island'),
             coast_poly.assign(physical='coast')],
            ignore_index=True
        )

    return merged_gdf


def _remove_tombolo(merged_gdf: GeoDataFrame,
                    args: argparse.Namespace,
                    verbose: bool = True) -> GeoDataFrame:
    """
    Drop islands that sit in the tombolo-risk annular band (dmin, dmax) around
    a larger neighbour, to prevent artificial tombolo formation during smoothing.

    Parameters
    ----------
    merged_gdf : GeoDataFrame with physical column
    args       : argparse.Namespace

    Returns
    -------
    GeoDataFrame — tombolo candidates removed
    """
    with p_timer(
        f"Remove elements to avoid the creation of artificial tombolo"
        f" - {args.tombolo_dmin} < distance < {args.tombolo_dmax}",
        verbose=verbose
    ):
        to_remove = select_dist_range(merged_gdf, args.tombolo_dmin, args.tombolo_dmax)
        return merged_gdf[~to_remove].reset_index(drop=True)


def _smooth_and_simplify(merged_gdf: GeoDataFrame,
                          args: argparse.Namespace,
                          add_physical: bool = True,
                          verbose: bool = True) -> GeoDataFrame:
    """
    Morphological open (buffer / unbuffer) to smooth polygon boundaries,
    followed by a Douglas-Peucker simplification pass.

    Coast/island tags are re-derived from the original geometry after merging.

    Parameters
    ----------
    merged_gdf : GeoDataFrame with physical column
    args       : argparse.Namespace

    Returns
    -------
    smoothed : GeoDataFrame — Polygon rows with physical column
    """
    with p_timer(
        f"Smoothing the polygons"
        f" - buffer {args.smooth_buff} / unbuffer {-args.smooth_buff}",
        verbose=verbose
    ):
        poly_union = merged_gdf.geometry.buffer(args.smooth_buff).union_all()
        if poly_union.__class__ == Polygon:
            poly_union = MultiPolygon([poly_union])

        merged_union = (
            GeoDataFrame(geometry=list(poly_union.geoms), crs=merged_gdf.crs)
            .exterior
            .polygonize()
        )

        unbuffered = (
            merged_union.geometry
            .buffer(-1 * args.smooth_buff)
            .explode()
            .reset_index(drop=True)
        )

        smoothed = (
            GeoDataFrame(geometry=unbuffered, crs=unbuffered.crs)
            .explode()
            .reset_index(drop=True)
        )
        smoothed = smoothed[smoothed.geometry.geom_type == 'Polygon'].reset_index(drop=True)
        
        if add_physical:
            # Re-assign tags from original geometry
            coast_orig_union = merged_gdf[merged_gdf.physical == 'coast'].union_all()
            smoothed['physical'] = smoothed.geometry.apply(
                lambda g: 'coast' if g.intersects(coast_orig_union) else 'island'
            )

    with p_timer(
        f"Simplify the polygons - tolerance {args.simplify_tol}",
        verbose=verbose
        ):
        smoothed.geometry = smoothed.geometry.simplify(tolerance=args.simplify_tol)

    return smoothed


def _remove_small_islands(smoothed: GeoDataFrame,
                           args: argparse.Namespace,
                           verbose: bool = True) -> GeoDataFrame:
    """
    Drop polygons that are too small (perimeter / area thresholds) or too
    close to a larger neighbour (distance threshold).

    Parameters
    ----------
    smoothed : GeoDataFrame with physical column
    args     : argparse.Namespace

    Returns
    -------
    GeoDataFrame — small islands removed
    """
    with p_timer(
        f"Removing small islands or objects too close to one another"
        f" - perimeter {args.island_perim}"
        f" - area {args.island_area}"
        f" - distance {args.island_dist}",
        verbose=verbose
        ):
        to_remove = select_size_dist(
            smoothed, args.island_perim, args.island_area, args.island_dist
        )
        return smoothed[~to_remove].reset_index(drop=True)


def _polygons_to_lines(clean_inner_polygons: GeoDataFrame,
                        BND_buff,
                        verbose: bool = True) -> GeoDataFrame:
    """
    Convert coast/island Polygons to their boundary LineStrings and clip to
    BND_buff.

    Parameters
    ----------
    clean_inner_polygons : GeoDataFrame with physical column
    BND_buff             : GeoSeries — clipping boundary

    Returns
    -------
    clean_inner_lines : GeoDataFrame with physical column
    """
    with p_timer("Formatting the inner contours back to LineStrings", verbose=verbose):
        clean_inner_lines = GeoDataFrame(
            geometry=clean_inner_polygons.boundary,
            crs=clean_inner_polygons.crs
        )
        clean_inner_lines["physical"] = clean_inner_polygons.physical
        clean_inner_lines = (
            clip(clean_inner_lines, BND_buff, sort=True)
            .explode()
            .reset_index(drop=True)
        )

    return clean_inner_lines


def _extract_and_buffer_infra(LTM_gdf: GeoDataFrame,
                               BND_buff_proj: GeoDataFrame,
                               target_crs,
                               args: argparse.Namespace,
                               verbose: bool = True) -> GeoDataFrame:
    """
    Clip LTM to BND_buff_proj, keep infrastructure categories, buffer them to
    produce contour polygons, and return both the contour GeoDataFrame and the
    raw buffered lines (needed by method C for the separation mask).

    Parameters
    ----------
    LTM_gdf       : GeoDataFrame — full LTM dataset
    BND_buff_proj : GeoDataFrame — clipping boundary in LTM crs
    target_crs    : CRS object   — reproject infra result into this crs
    args          : argparse.Namespace

    Returns
    -------
    infra_buff_merged : GeoDataFrame — LineString contours tagged 'infras'
    infra_lines       : GeoDataFrame — raw clipped infra lines (for sep mask)
    """
    with p_timer("Extracting the infrastructures", verbose=verbose):
        LTM_gdf_cut = clip(LTM_gdf, BND_buff_proj)
        infra_lines = LTM_gdf_cut[
            LTM_gdf_cut["CATSLC"].notna()
            & ~LTM_gdf_cut["CATSLC"].isin(REMOVED_CATSLC)
        ]

    with p_timer(
        f"Create a buffer around infrastructures"
        f" - buffer {args.infra_buff} / simplify {args.simplify_tol}",
        verbose=verbose
    ):
        infra_lines_buff = infra_lines.buffer(args.infra_buff)
        infra_buff_merged = (
            GeoDataFrame(geometry=[infra_lines_buff.union_all()], crs=LTM_gdf.crs)
            .explode()
            .exterior
            .polygonize()
            .reset_index(drop=True)
            .to_crs(target_crs)
        )
        
        
        infra_buff_merged_clean = _smooth_and_simplify(infra_buff_merged, 
                                                       args, 
                                                       add_physical=False, 
                                                       verbose=verbose)
        
        infra_buff_merged_clean = GeoDataFrame(
            geometry=infra_buff_merged_clean.boundary,
            crs=target_crs
        )

        infra_buff_merged_clean['physical'] = 'infras'

    return infra_buff_merged_clean, infra_lines

def _merge_infra_and_coastline(infra_lines: GeoDataFrame,
                               infra_buff_merged: GeoDataFrame,
                               clean_inner_lines: GeoDataFrame,
                               args: argparse.Namespace,
                               verbose: bool = True) -> GeoDataFrame:
    # --- unique to C: carve infra separation mask out of coast/island lines --
    with p_timer(
        f"Separate infrastructures from shore and islands"
        f" - buffer sep {args.infra_sep_buff}",
        verbose=verbose
    ):
        infra_lines_buff_sep = infra_lines.buffer(args.infra_sep_buff)
        infra_buff_sep_merged = (
            GeoDataFrame(geometry=[infra_lines_buff_sep.union_all()], crs=infra_lines_buff_sep.crs)
            .explode()
            .exterior
            .polygonize()
            .reset_index(drop=True)
        )
        infra_buff_sep_merged = (
            GeoDataFrame(geometry=infra_buff_sep_merged, crs=infra_lines_buff_sep.crs)
            .to_crs(clean_inner_lines.crs)
        )

        mask = infra_buff_sep_merged.union_all()
        cut_lines = clean_inner_lines.copy()
        cut_lines.geometry = clean_inner_lines.geometry.difference(mask)
        clean_inner_lines_cut = (
            cut_lines[~cut_lines.geometry.is_empty]
            .explode()
            .reset_index(drop=True)
        )

        # Drop coast fragments shorter than island_dist
        clean_inner_lines_cut['perimeter'] = clean_inner_lines_cut.geometry.length
        clean_inner_lines_cut = (
            clean_inner_lines_cut[clean_inner_lines_cut.perimeter > args.island_dist]
            .drop(columns="perimeter")
            .reset_index(drop=True)
        )

    # --- merge infra + cut lines ---------------------------------------------
    with p_timer("Merge the buffed infra, coast and island LineStrings", verbose=verbose):
        result = GeoDataFrame(
            concat([infra_buff_merged, clean_inner_lines_cut], ignore_index=True),
            crs=infra_buff_merged.crs
        )

    return result

def _build_outer_boundary_lines(BND_buff: GeoDataFrame, 
                                clean_polys: GeoDataFrame, 
                                clean_inner_lines: GeoDataFrame, 
                                args: argparse.Namespace,
                                verbose: bool = True) -> GeoDataFrame:
    # --- unique to D: build outer boundary lines and tag them ----------------
    with p_timer("Building outer boundary lines", verbose=verbose):
        outer_lines = GeoDataFrame(geometry=BND_buff.boundary, crs=BND_buff.crs)

        clean_outer_lines = outer_lines.copy()
        
        clean_outer_lines['geometry'] = clean_outer_lines.geometry.apply(
            lambda line: linemerge(line.difference(clean_polys.union_all()))
        )
        clean_outer_lines = (
            clean_outer_lines[~clean_outer_lines.is_empty]
            .explode()
            .reset_index(drop=True)
        )
        clean_outer_lines["physical"] = [
            f"other_{i}" for i in clean_outer_lines.index.values
        ]
        
        not_so_clean_lines = GeoDataFrame(
            concat([clean_outer_lines, clean_inner_lines], ignore_index=True),
            crs=clean_outer_lines.crs
        )
        
        return not_so_clean_lines


def _remove_spurious_loops(not_so_clean_lines: GeoDataFrame, 
                           args: argparse.Namespace,
                           verbose: bool = True) -> GeoDataFrame:
    # --- unique to D: remove spurious loops ----------------------------------
    with p_timer("Removing spurious loops", verbose=verbose):
        coast_other_mask = not_so_clean_lines["physical"].str.fullmatch(r"coast|other_\d+")
        coast_other_gdf  = not_so_clean_lines[coast_other_mask]
        island_gdf       = not_so_clean_lines[~coast_other_mask]

        polygons, dangles, cut_edges, _ = polygonize_full(coast_other_gdf.geometry)

        all_polys = list(polygons.geoms)
        if not all_polys:
            raise ValueError("No closed loop found in coast/other lines.")

        main_polygon = max(all_polys, key=lambda p: p.area)

        kept_coast_other = coast_other_gdf[coast_other_gdf.covered_by(main_polygon.boundary)]
        kept_islands     = island_gdf[island_gdf.within(main_polygon)]

        result = GeoDataFrame(
            concat([kept_coast_other, kept_islands], ignore_index=True),
            crs=not_so_clean_lines.crs,
        )
        
        # Interactive or pre-supplied coast polygon selection
        max_idx = max(result.index)
        if not len(args.ocean_index):
            no_islands_result = result[result.physical != 'island']
            _plot_gdf(no_islands_result)
            inp = input("Polygons to be kept as ocean (space separated): ")
            args.ocean_index = atleast_1d(inp.split()).astype(int)
        
        result.loc[args.ocean_index, "physical"] = "ocean"
        
        # Separate the ocean portion into relax_1 / ocean / relax_2 if asked to
        if args.relax_buffer != 0:
            buf         = float(args.relax_buffer)
            ocean_seg   = result.loc[args.ocean_index, "geometry"].values[0]
            ocean_length = float(ocean_seg.length)

            if 2.0 * buf >= ocean_length:
                raise ValueError(
                    f"relax_buffer ({buf:.1f} m) is too large: "
                    f"2 × relax_buffer ≥ ocean segment length ({ocean_length:.1f} m)."
                )
            relax_1    = substring(ocean_seg, 0.0,                buf)
            ocean_core = substring(ocean_seg, buf,                ocean_length - buf)
            relax_2    = substring(ocean_seg, ocean_length - buf, ocean_length)
        
            result.loc[max_idx + 1]      = {'geometry': relax_1,    "physical": "relax_1" }
            result.loc[max_idx + 2]      = {'geometry': relax_2,    "physical": "relax_2" }
            result.loc[args.ocean_index, "geometry"] = ocean_core
        
        # Re-index other_i tags consecutively
        other_mask = result["physical"].str.fullmatch(r"other_\d+")
        old_tags   = result.loc[other_mask, "physical"].unique()
        remap = {old: f"other_{i}" for i, old in enumerate(old_tags)}
        result.loc[other_mask, "physical"] = result.loc[other_mask, "physical"].map(remap)
        
        return result

def _create_EXTER_polygon(LTM_gdf: GeoDataFrame, 
                          args: argparse.Namespace,
                          verbose: bool = True) -> GeoDataFrame:
    
    LTM_gdf_plot = LTM_gdf.simplify(tolerance=3)
    # Plot and interactively select polygon
    fig, ax = plt.subplots(1, 1)
    LTM_gdf_plot.plot(ax=ax, facecolor="none", edgecolor="black")
    
    # Mutable container shared with callback
    state = {"verts": []}
    def onselect(verts):
        state["verts"] = verts

    selector = PolygonSelector(ax, onselect)
    ax.set_title("Click to draw polygon. Close window when done.")
    plt.show()

    # Wrap into a GeoDataFrame with same CRS as input
    polygon = Polygon(array(state["verts"]))
    poly_gdf = GeoDataFrame(geometry=[polygon], crs=LTM_gdf.crs)
    
    # Convert to lon/lat to safely define the stereographic center
    poly_ll = poly_gdf.to_crs("EPSG:4326")
    
    centroid = poly_ll.geometry.iloc[0].centroid
    lon0, lat0 = centroid.x, centroid.y
    
    # Define a stereographic CRS centered on polygon
    stereo_crs = (
        f"+proj=stere +lat_0={lat0} +lon_0={lon0} "
        "+k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
    )
    
    # Reproject polygon using to_crs()
    poly_stereo = poly_ll.to_crs(stereo_crs)
    plt.close(fig)
    
    return poly_stereo


def _cut_EXTER_add_physical(
        LTM_gdf:     GeoDataFrame,
        poly_stereo: GeoDataFrame,
        args:        argparse.Namespace,
        verbose:     bool = True,
    ) -> GeoDataFrame:
    """
    Cut the exterior boundary of *poly_stereo* using the LTM coastline, then
    interactively assign a 'physical' tag to every resulting segment:

        land     – coastline-backed segments (auto-detected, user-confirmed)
        ocean    – one segment chosen by the user
        relax_1  – first  args.relax_buffer metres of ocean  (if relax_buffer ≠ 0)
        relax_2  – last   args.relax_buffer metres of ocean  (if relax_buffer ≠ 0)
        other_N  – all remaining open-boundary segments

    The result is saved to args.save_in as an ESRI Shapefile.
    """
    from shapely.ops   import unary_union, substring
    from shapely.geometry import LineString

    # -- Reproject LTM to the stereographic CRS -------------------------------
    with p_timer("Reprojecting LTM to stereo CRS", verbose=verbose):
        LTM_stereo = LTM_gdf.to_crs(poly_stereo.crs)

    # -- Build the polygon exterior as a plain LineString ---------------------
    polygon      = poly_stereo.geometry.iloc[0]
    poly_boundary = LineString(polygon.exterior.coords)

    # -- Clip LTM to the polygon footprint ------------------------------------
    with p_timer("Clipping LTM to polygon", verbose=verbose):
        ltm_clipped = LTM_stereo.clip(poly_stereo.buffer(polygon.length/100))

    if ltm_clipped.empty:
        raise ValueError(
            "No coastline found inside the selected polygon. "
            "Enlarge the polygon or check the LTM file."
        )

    ltm_union = unary_union(ltm_clipped.geometry.values)

    # -- Find where the coastline crosses the polygon boundary ----------------
    raw_inter  = poly_boundary.intersection(ltm_union)
    split_pts  = _extract_split_points(raw_inter)

    if not split_pts:
        raise ValueError(
            "The coastline does not intersect the polygon boundary. "
            "The coastline may be entirely inside or outside the polygon."
        )

    # Project each point onto the boundary, deduplicate, and sort
    distances = sorted(
        set(round(poly_boundary.project(pt), 3) for pt in split_pts)
    )

    if len(distances) < 2:
        raise ValueError(
            f"Only {len(distances)} split point(s) found on the polygon boundary; "
            "at least 2 are needed to produce meaningful segments."
        )

    # -- Split the boundary at the intersection distances ---------------------
    segments = _split_line_at_distances(poly_boundary, distances)

    # -- Plot all segments for the user to inspect ----------------------------
    fig, ax = plt.subplots(figsize=(10, 8))
    ltm_clipped.plot(ax=ax, color="gray", linewidth=0.8, alpha=0.5, label="LTM coastline")
    
    colors = cm.viridis(linspace(0, 1, len(segments)))
    for i, (seg, color) in enumerate(zip(segments, colors)):
        xs, ys = seg.xy
        label  = f"{i}"
        ax.plot(xs, ys, linewidth=3, color=color, label=label)
        mid = seg.interpolate(0.5, normalized=True)
        ax.annotate(
            str(i), (mid.x, mid.y),
            fontsize=9, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8),
        )

    ax.legend(loc="upper right", fontsize=7, title="Segment index")
    plt.tight_layout()
    plt.show()

    # -- User picks land segments ---------------------------------------------
    # auto_land = [i for i, m in enumerate(land_mask) if m]
    # print(f"\nAuto-detected land segments : {auto_land}")
    raw = input(
        "Enter LAND segment indices (space-separated): "
    ).strip()
    land_indices: set[int] = set(int(v) for v in raw.split())

    # -- User picks the ocean segment -----------------------------------------
    non_land = [i for i in range(len(segments)) if i not in land_indices]
    print(f"\nNon-land segments           : {non_land}")
    ocean_idx = int(input("Enter the index of the OCEAN segment: ").strip())

    if ocean_idx in land_indices:
        raise ValueError(f"Segment {ocean_idx} was already tagged as land.")
    if ocean_idx not in range(len(segments)):
        raise ValueError(f"Segment index {ocean_idx} is out of range.")

    # -- Build the physical-tag records ---------------------------------------
    records      = []
    other_counter = 0

    for i, seg in enumerate(segments):
        if i in land_indices:
            tag = "land"
        elif i == ocean_idx:
            tag = "ocean"
        else:
            tag = f"other_{other_counter}"
            other_counter += 1
        records.append({"physical": tag, "geometry": seg})

    # -- Optionally split the ocean segment into relax_1 / ocean / relax_2 ----
    if args.relax_buffer != 0:
        buf         = float(args.relax_buffer)
        ocean_seg   = segments[ocean_idx]
        ocean_length = ocean_seg.length

        if 2.0 * buf >= ocean_length:
            raise ValueError(
                f"relax_buffer ({buf:.1f} m) is too large: "
                f"2 × relax_buffer ≥ ocean segment length ({ocean_length:.1f} m)."
            )

        relax_1    = substring(ocean_seg, 0.0,                       buf)
        ocean_core = substring(ocean_seg, buf,                        ocean_length - buf)
        relax_2    = substring(ocean_seg, ocean_length - buf,         ocean_length)

        new_records = []
        for rec in records:
            if rec["physical"] == "ocean":
                new_records.append({"physical": "relax_1", "geometry": relax_1})
                new_records.append({"physical": "ocean",   "geometry": ocean_core})
                new_records.append({"physical": "relax_2", "geometry": relax_2})
            else:
                new_records.append(rec)
        records = new_records

    # -- Assemble GeoDataFrame ------------------------------------------------
    resu = GeoDataFrame(records, crs=poly_stereo.crs)
    
    return resu




# =============================================================================
# PLOTTING THE FULL RESULT
# =============================================================================
def _plot_all(args:        argparse.Namespace, 
              verbose:     bool = True
              ) -> None:
    concat_list = [] 
    LTM=[]
    if args.ltm_file.is_file():
        LTM_gdf = read_file(args.ltm_file)
        LTM = LTM_gdf
    if args.shp_file.is_file():
        EXTER_gdf = read_file(args.shp_file)
        concat_list += [EXTER_gdf]
    if args.shp_file_interior.is_file():
        INTER_gdf = read_file(args.shp_file_interior)
        concat_list += [INTER_gdf]
        
    if len(concat_list):
        concatenated = concat(concat_list, ignore_index=True)
        if any(LTM):
            _plot_gdf(concatenated, 'physical', LTM)
        else:
            _plot_gdf(concatenated, 'physical')
    else: 
        raise p_error("No valid file to be read", verbose=args.verbose)
    
    return
    




# =============================================================================
# YAML CREATION
# =============================================================================

def _classify_tag(tag: str) -> str:
    """Return 'offshore', 'coastal', or 'river' for a physical tag string."""
    t = tag.lower()
    if any(k in t for k in OFFSHORE_KEYWORDS):
        return "offshore"
    if any(k in t for k in LAND_KEYWORDS):
        return "land"
    if any(k in t for k in COASTAL_KEYWORDS):
        return "coastal"
    return "river"


def _build_threshold(tier: str, reso: float) -> dict:
    """
    Build a threshold dict for a given tier and target resolution (metres).

    Rationale derived from the example config (reso ≈ 7 m):
      offshore : d0≈500r, l0≈500r, d1≈100r, l1≈30r, d2≈    , l2≈ 
      coastal  : d0≈10r , l0≈r   , d1≈30r , l1≈10r, d2≈300r, l2≈100r
      river    : d0≈4r  , l0≈r   , d1≈30r , l1≈10r, d2≈300r, l2≈100r
    """
    r = reso
    if tier == "offshore":
        return {
            "d0": round(r * 500  ),
            "l0": round(r * 500  ),
            "d1": round(r * 1000 ),
            "l1": round(r * 30   ),
            "d2": ''              ,
            "l2": ''
            }
    elif tier == "land":
        return {
            "d0": round(r * 500   ),
            "l0": round(r * 500   ),
            "d1": round(r * 1000  ),
            "l1": round(r * 500   ),
            "d2": ''               ,
            "l2": ''
        }
    elif tier == "coastal":
        return {
            "d0": round(r * 10   ),
            "l0": round(r * 1    ),
            "d1": round(r * 30   ),
            "l1": round(r * 10   ),
            "d2": round(r * 300  ),
            "l2": round(r * 100  ),
        }
    else: # river
        return {
            "d0": round(r * 4    ),
            "l0": round(r * 1    ),
            "d1": round(r * 30   ),
            "l1": round(r * 10   ),
            "d2": round(r * 300  ),
            "l2": round(r * 100  ),
        }


def _build_sampling(tier: str, reso: float) -> float:
    """Return line-simplification sampling factor for a tier."""
    sampling = {
        "offshore":    3 * reso, 
        "land":        3 * reso, 
        "coastal":   0.1 * reso, 
        "river":    0.01 * reso
        }
    return sampling[tier]


def _build_physicals_bc_entries(all_tags: list[str], reso: float) -> list[dict]:
    """
    Group tags by classification tier and return a list of physicalsBC dicts,
    ordered: offshore -> land -> coastal -> river.
    """
    groups: dict[str, list[str]] = defaultdict(list)
    for tag in all_tags:
        groups[_classify_tag(tag)].append(tag)

    entries = []
    for tier in groups.keys():
        tags = groups.get(tier)
        if not tags:
            continue
        entries.append({
            "tags":      tags,
            "sampling":  _build_sampling(tier, reso),
            "threshold": _build_threshold(tier, reso),
        })
    return entries


def _render_threshold(threshold: dict, indent: int = 6) -> str:
    pad = " " * indent
    return "\n".join(f"{pad}{k}: {v}" for k, v in threshold.items())


def _render_physicals_bc(entries: list[dict]) -> str:
    blocks = []
    for entry in entries:
        tags_str  = ", ".join(entry["tags"])
        threshold = _render_threshold(entry["threshold"])
        blocks.append(
            f"  -\n"
            f"    tags: {tags_str}\n"
            f"    sampling: {entry['sampling']}\n"
            f"    threshold:\n"
            f"{threshold}"
        )
    return "\n".join(blocks)


