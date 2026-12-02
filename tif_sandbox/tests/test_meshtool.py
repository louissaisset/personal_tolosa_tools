"""Boundary extraction, shapefile, input.yaml and the one-folder export for mesh-tool."""

import math

import numpy as np
import pytest
import rasterio
import shapely
import yaml
from pyproj import CRS
from shapely.geometry import LineString, Polygon

pytest.importorskip("contourpy")
pytest.importorskip("shapefile")

from heightmap_cad import (Circle, ConstantHeight, Feature, Grid, PlaneGradient, Project, Projection,  # noqa: E402
                           Rectangle, RubbleMound, SeaDike, StructureHeight, save_project)
from heightmap_cad.io.meshtool import (BoundaryOptions, MeshOptions, export_meshtool_case,  # noqa: E402
                                       extract_boundaries, read_boundary_shapefile)
from heightmap_cad.meshtool_cli import main as cli_main  # noqa: E402


# --------------------------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------------------------
def grid(w=1000, h=800, res=10.0, cx=0.0, cy=0.0):
    return Grid(width=w, height=h, res_x=res, res_y=res, center_x=cx, center_y=cy)


def field(g, fn):
    X, Y = g.pixel_centers()
    return fn(X, Y)


def faces(arcs):
    """Faces enclosed by the arcs, as mesh-tool's topology builder would see them: the lines are noded, then
    polygonized."""
    lines = shapely.union_all([LineString(a.xy) for a in arcs])
    return sorted(shapely.polygonize([lines]).geoms, key=lambda p: -p.area)


def total_length(arcs, tag):
    return sum(a.length for a in arcs if a.tag == tag)


def plane_project(res=10.0):
    """Sea for x < 0, land for x > 0; the field is linear so the contour is exact."""
    p = Project(grid=grid(res=res), projection=Projection(lon_0=-149.5, lat_0=-17.5))
    p.add(Feature(Rectangle(width=1000, height=800), PlaneGradient(h0=0.0, gradient=0.02, direction=0), name="beach"))
    return p


def sea_project(depth=-20.0, res=10.0, w=1000, h=800):
    p = Project(grid=grid(w, h, res), projection=Projection(lon_0=-149.5, lat_0=-17.5))
    p.add(Feature(Rectangle(width=w, height=h), ConstantHeight(h=depth), name="sea"))
    return p


# --------------------------------------------------------------------------------------------------------------------
# domain and arcs
# --------------------------------------------------------------------------------------------------------------------
def test_open_sea_is_one_closed_open_boundary():
    g = grid()
    res = extract_boundaries(field(g, lambda x, y: np.full_like(x, -20.0)), g)
    assert [a.tag for a in res.arcs] == ["obc"]
    arc = res.arcs[0]
    assert arc.closed and len(arc.xy) == 5
    # the domain spans the pixel centers, half a pixel inside the raster
    assert res.rect == (-495.0, -395.0, 495.0, 395.0)
    assert math.isclose(arc.length, 2 * (990 + 790))
    assert math.isclose(res.domain.area, 990 * 790)


def test_split_open_sides():
    g = grid()
    res = extract_boundaries(field(g, lambda x, y: np.full_like(x, -20.0)), g,
                             options=BoundaryOptions(split_open_sides=True))
    assert sorted(a.tag for a in res.arcs) == ["obc_east", "obc_north", "obc_south", "obc_west"]
    by = {a.tag: a for a in res.arcs}
    assert math.isclose(by["obc_east"].length, 790) and math.isclose(by["obc_north"].length, 990)
    assert len(faces(res.arcs)) == 1  # the four sides close up exactly


def test_straight_coast_is_exact_and_loop_is_closed():
    g = grid()
    z = field(g, lambda x, y: 0.02 * x)
    res = extract_boundaries(z, g)
    tags = sorted(a.tag for a in res.arcs)
    assert tags == ["land", "obc"]
    land = next(a for a in res.arcs if a.tag == "land")
    assert np.allclose(land.xy[:, 0], 0.0, atol=1e-9)          # the 0 contour of a linear field is exact
    assert math.isclose(land.length, 790)                      # from edge to edge
    assert {land.xy[0, 1], land.xy[-1, 1]} == {-395.0, 395.0}  # it ends on the top and bottom edges
    # one face, the sea: its area is the sea half of the domain
    f = faces(res.arcs)
    assert len(f) == 1 and math.isclose(f[0].area, 495 * 790)
    # the open boundary never leaves the raster edges
    obc = next(a for a in res.arcs if a.tag == "obc")
    xs, ys = obc.xy[:, 0], obc.xy[:, 1]
    assert np.all((np.isclose(xs, -495) | np.isclose(ys, 395) | np.isclose(ys, -395) | np.isclose(xs, 0)))


def test_arcs_share_their_end_points_exactly():
    g = grid()
    res = extract_boundaries(field(g, lambda x, y: 0.02 * x + 0.01 * y), g)
    ends = [tuple(a.xy[0]) for a in res.arcs] + [tuple(a.xy[-1]) for a in res.arcs]
    assert all(ends.count(e) == 2 for e in set(ends))  # every junction is a bit-identical vertex of two arcs


def test_island_is_a_clockwise_hole_with_the_right_size():
    g = grid(res=5.0)
    z = field(g, lambda x, y: 5.0 - 0.05 * np.hypot(x - 100, y + 50))  # cone, 0 at r = 100
    res = extract_boundaries(z, g, options=BoundaryOptions(simplify=0.0))
    assert sorted(a.tag for a in res.arcs) == ["island", "obc"]
    isl = next(a for a in res.arcs if a.tag == "island")
    assert isl.closed
    r = np.hypot(isl.xy[:, 0] - 100, isl.xy[:, 1] + 50)
    assert abs(r.mean() - 100) < 0.1 and r.max() - r.min() < 0.2
    assert not shapely.LinearRing(isl.xy).is_ccw  # holes are clockwise, the outer ring counter-clockwise
    assert shapely.LinearRing(next(a for a in res.arcs if a.tag == "obc").xy).is_ccw
    f = faces(res.arcs)
    assert len(f) == 2 and math.isclose(f[1].area, math.pi * 100 ** 2, rel_tol=0.01)


def test_islands_are_numbered_by_decreasing_size():
    g = grid(res=5.0)

    def z(x, y):
        a = 5 - 0.05 * np.hypot(x + 200, y)   # radius 100
        b = 5 - 0.1 * np.hypot(x - 200, y)    # radius 50
        return np.maximum(np.maximum(a, b), -10.0)

    res = extract_boundaries(field(g, z), g, options=BoundaryOptions(number_islands=True))
    assert sorted(a.tag for a in res.arcs) == ["island1", "island2", "obc"]
    big = next(a for a in res.arcs if a.tag == "island1")
    assert abs(np.hypot(big.xy[:, 0] + 200, big.xy[:, 1]).mean() - 100) < 1


def test_small_islands_and_inland_ponds_are_dropped_and_reported():
    g = grid(res=5.0)

    def z(x, y):
        island = 5 - 0.5 * np.hypot(x + 200, y)   # radius 10 (area ~314 m2)
        pond = -3 + 0.1 * np.hypot(x - 300, y - 100)   # a pond below sea level inside land: radius 30
        land = np.where(np.hypot(x - 300, y - 100) < 120, np.maximum(pond, 0.5), -10.0)
        return np.maximum(land, np.maximum(island, -10.0))

    zz = field(g, z)
    opt = BoundaryOptions(min_area=1000.0)
    res = extract_boundaries(zz, g, options=opt)
    assert sorted(a.tag for a in res.arcs) == ["island", "obc"]     # the big land disk stays an island, the small one goes
    assert res.dropped_islands == 1
    assert any("island(s) smaller" in w for w in res.warnings)
    # keep='all' keeps nothing more here (the pond is inside the island, a hole of it), 'edge' is the default
    kept_all = extract_boundaries(zz, g, options=BoundaryOptions(min_area=1000.0, keep="all"))
    assert len(kept_all.domain.geoms) >= 1


def test_inland_water_is_not_meshed_by_default():
    g = grid(res=5.0)

    def z(x, y):  # a big land block with a lake (below sea level) in the middle, sea around
        land = np.where((np.abs(x) < 300) & (np.abs(y) < 250), 3.0, -10.0)
        lake = np.hypot(x, y) < 80
        return np.where(lake, -2.0, land)

    zz = field(g, z)
    edge = extract_boundaries(zz, g)
    assert len(edge.domain.geoms) == 1 and edge.dropped_water == 1
    assert sorted({a.tag for a in edge.arcs}) == ["island", "obc"]
    allw = extract_boundaries(zz, g, options=BoundaryOptions(keep="all"))
    assert len(allw.domain.geoms) == 2 and allw.dropped_water == 0
    largest = extract_boundaries(zz, g, options=BoundaryOptions(keep="largest"))
    assert largest.domain.area == pytest.approx(max(p.area for p in allw.domain.geoms))


def test_bounds_and_inset_crop_the_domain():
    g = grid()
    z = field(g, lambda x, y: 0.02 * x)
    res = extract_boundaries(z, g, options=BoundaryOptions(bounds=(-300, -200, 200, 150)))
    assert res.rect == (-300.0, -200.0, 200.0, 150.0)
    land = next(a for a in res.arcs if a.tag == "land")
    assert math.isclose(land.length, 350)  # only the part of the coast inside the box
    res = extract_boundaries(z, g, options=BoundaryOptions(inset=100.0))
    assert res.rect == (-395.0, -295.0, 395.0, 295.0)
    with pytest.raises(ValueError, match="empty"):
        extract_boundaries(z, g, options=BoundaryOptions(inset=600.0))


def test_no_water_and_bad_options_raise():
    g = grid()
    with pytest.raises(ValueError, match="no water"):
        extract_boundaries(np.full(g.shape, 5.0), g)
    z = np.full(g.shape, -5.0)
    with pytest.raises(ValueError):
        extract_boundaries(z, g, options=BoundaryOptions(keep="some"))
    with pytest.raises(ValueError):
        extract_boundaries(z, g, options=BoundaryOptions(open_tag="a,b"))
    with pytest.raises(ValueError):
        extract_boundaries(z[:-1], g)


def test_nodata_pixels_are_outside_the_domain():
    g = grid(res=10.0)
    z = field(g, lambda x, y: np.full_like(x, -20.0))
    z[:, 60:] = np.nan   # the east of the raster has no data
    res = extract_boundaries(z, g)
    assert res.nodata_pixels == z.shape[0] * (z.shape[1] - 60)
    assert any("without data" in w for w in res.warnings)
    assert {a.tag for a in res.arcs} == {"obc", "land"}  # the edge of the data is a wall
    assert res.rect[2] == 495.0 and res.domain.bounds[2] == pytest.approx(g.x_centers()[59])


def test_simplification_keeps_the_domain_within_tolerance():
    g = grid(res=5.0)
    z = field(g, lambda x, y: 5.0 - 0.05 * np.hypot(x, y))
    raw = extract_boundaries(z, g, options=BoundaryOptions(simplify=0.0))
    simp = extract_boundaries(z, g, options=BoundaryOptions(simplify=2.5))
    n_raw = sum(len(a.xy) for a in raw.arcs)
    n_simp = sum(len(a.xy) for a in simp.arcs)
    assert n_simp < n_raw
    assert raw.domain.symmetric_difference(simp.domain).area < 2.5 * raw.domain.length


# --------------------------------------------------------------------------------------------------------------------
# structures
# --------------------------------------------------------------------------------------------------------------------
def structure_project():
    p = sea_project(-12.0, res=2.0, w=1200, h=800)
    p.add(Feature(RubbleMound(vertices=[[-200, 0], [200, 0]], seaward="left", crest_z=4.0, crest_width=8,
                              ends="round", base_z=-12.5), StructureHeight(), name="breakwater"))
    return p


def elevations(p):
    z = p.compose().astype(float)
    z[z == p.nodata] = np.nan
    return z


def footprints(p):
    return [f.shape.footprint() for f in p.features if hasattr(f.shape, "section")]


def test_structure_arcs_get_their_own_tag():
    p = structure_project()
    res = extract_boundaries(elevations(p), p.grid, options=BoundaryOptions(), min_size=4.0,
                             structures=footprints(p))
    tags = {a.tag for a in res.arcs}
    assert tags == {"obc", "structure"}  # the whole detached breakwater is an island made of structure
    st = next(a for a in res.arcs if a.tag == "structure")
    assert st.closed and 800 < st.length < 900  # two sides of about 400 m plus the round heads
    # without a structure tag the same ring is a plain island
    res2 = extract_boundaries(elevations(p), p.grid, options=BoundaryOptions(structure_tag=None), min_size=4.0,
                              structures=footprints(p))
    assert {a.tag for a in res2.arcs} == {"obc", "island"}


def test_structure_on_a_coast_splits_the_coast_arc():
    p = Project(grid=grid(1000, 600, 2.0), projection=Projection(lon_0=-149.5, lat_0=-17.5))
    p.add(Feature(Rectangle(width=1000, height=600), PlaneGradient(h0=0.0, gradient=0.05, direction=90),
                  name="beach"))  # sea for y < 0
    p.add(Feature(SeaDike(vertices=[[-100, 0], [100, 0]], seaward="right", crest_z=3.0, crest_width=4,
                          base_z=-6.0), StructureHeight(), name="dike"))
    res = extract_boundaries(elevations(p), p.grid, min_size=4.0, structures=footprints(p))
    assert {a.tag for a in res.arcs} == {"obc", "land", "structure"}
    # the structure arc is a part of the coast: its end points are shared with land arcs, and it is on the dike
    st = [a for a in res.arcs if a.tag == "structure"]
    assert len(st) == 1 and 150 < st[0].length < 260
    assert np.all(np.abs(st[0].xy[:, 0]) < 130)
    assert len(faces(res.arcs)) == 1


# --------------------------------------------------------------------------------------------------------------------
# shapefile
# --------------------------------------------------------------------------------------------------------------------
def test_shapefile_roundtrip_and_crs(tmp_path):
    p = plane_project()
    case = export_meshtool_case(p, tmp_path / "c", "c")
    arcs = read_boundary_shapefile(case.shp)
    assert [t for t, _ in arcs] == [a.tag for a in case.boundary.arcs]
    for (tag, xy), a in zip(arcs, case.boundary.arcs):
        assert np.array_equal(xy, a.xy)
    for ext in (".shp", ".shx", ".dbf", ".prj"):
        assert case.shp.with_suffix(ext).exists()
    import shapefile

    with shapefile.Reader(str(case.shp.with_suffix(""))) as r:
        assert r.shapeType == shapefile.POLYLINE
        assert [f[0] for f in r.fields[1:]][0] == "physical"
        assert [f[1] for f in r.fields[1:]][0] == "C"
    # the .prj describes the same plane as the GeoTIFF: same lon/lat for the same x, y
    prj = CRS.from_wkt(case.shp.with_suffix(".prj").read_text())
    from pyproj import Transformer

    a = Transformer.from_crs(prj, "EPSG:4326", always_xy=True).transform(20000.0, -15000.0)
    b = p.projection.to_lonlat(20000.0, -15000.0)
    assert np.allclose(a, b, atol=1e-10)


# --------------------------------------------------------------------------------------------------------------------
# the whole case
# --------------------------------------------------------------------------------------------------------------------
def test_export_writes_the_four_files(tmp_path):
    p = plane_project()
    case = export_meshtool_case(p, tmp_path / "case_a")
    assert case.name == "case_a"
    for f in (case.tif, case.shp, case.yaml, case.project_json):
        assert f.exists()
    with rasterio.open(case.tif) as r:
        assert r.shape == p.grid.shape and r.nodata == p.nodata
        z = r.read(1)
        assert z.min() < 0 < z.max()
        assert CRS.from_wkt(r.crs.to_wkt()) == p.projection.crs
    # the coast sits where the elevation crosses the sea level: sample the TIF along the land arc
    land = next(a for a in case.boundary.arcs if a.tag == "land")
    with rasterio.open(case.tif) as r:
        vals = np.array([v[0] for v in r.sample([tuple(xy) for xy in land.xy])])
    assert np.abs(vals).max() < 0.2  # within a fraction of a pixel step (slope 0.02 * 10 m = 0.2)


def test_yaml_is_loadable_and_consistent_with_the_files(tmp_path):
    p = plane_project()
    p.add(Feature(RubbleMound(vertices=[[-400, -300], [-200, -300]], crest_z=3.0, crest_width=6,
                              ends="round", base_z=-3.0), StructureHeight(), name="b"))
    case = export_meshtool_case(p, tmp_path / "y", "yy", mesh=MeshOptions(min_size=25.0, period_min=12.0, nb_pts=8))
    cfg = yaml.safe_load(case.yaml.read_text())
    cm = cfg["create_mesh"]
    assert cfg["tool"] == "create_mesh"
    assert cfg["mesh_file"] == "yy.msh" and cfg["bathy_file"] == "yy.tif" and cm["shp_file"] == "yy.shp"
    assert cfg["bathy_z_direction"] == "up" and cfg["ssh_target"] == 0
    assert cm["min_size"] == 25 and cm["wave_length"]["period_min"] == 12 and cm["wave_length"]["nb_pts"] == 8
    assert cm["constraints"] == "distance, wave_length, bathy_grad"
    # the checks of mesh-tool's CreateMesh.parse_config / DistanceMap that can be made without GDAL
    assert not (set(t.strip() for t in cm["constraints"].split(",")) - {"distance", "wave_length", "bathy_grad", "min_dt",
                                                                        "wave_setup", "custom_size"})
    shp_tags = {t for t, _ in read_boundary_shapefile(case.shp)}
    listed = set()
    for item in cm["distance"]:
        tags = {t.strip() for t in item["tags"].split(",")}
        assert tags <= shp_tags                     # "Unknown physical tag" otherwise
        thr = item["threshold"]
        assert thr["d1"] > thr["d0"] >= 0 and thr["l0"] > 0 and thr["l1"] > 0
        listed |= tags
    assert listed == shp_tags                       # every arc gets a size law
    assert CRS.from_user_input(cm["coordinatesystem"]) == p.projection.crs
    x, y = cm["coarsen_boundary"]["x_inside"], cm["coarsen_boundary"]["y_inside"]
    assert case.boundary.domain.contains(shapely.Point(x, y))
    assert cm["coarsen_boundary"]["activate"] is False


def test_depth_flag_flips_the_tif_and_the_yaml_but_not_the_boundary(tmp_path):
    p = plane_project()
    up = export_meshtool_case(p, tmp_path / "up", "u")
    down = export_meshtool_case(p, tmp_path / "down", "d", depth=True)
    with rasterio.open(up.tif) as a, rasterio.open(down.tif) as b:
        assert np.allclose(a.read(1), -b.read(1))
        assert b.descriptions[0].startswith("depth")
    assert yaml.safe_load(down.yaml.read_text())["bathy_z_direction"] == "down"
    assert [x.tag for x in up.boundary.arcs] == [x.tag for x in down.boundary.arcs]
    assert all(np.array_equal(x.xy, y.xy) for x, y in zip(up.boundary.arcs, down.boundary.arcs))


def test_sea_level_moves_the_coast(tmp_path):
    p = plane_project()
    c0 = export_meshtool_case(p, tmp_path / "s0", "s0")
    c1 = export_meshtool_case(p, tmp_path / "s1", "s1", ssh=2.0)   # z = 0.02 x = 2 at x = 100
    x0 = next(a for a in c0.boundary.arcs if a.tag == "land").xy[:, 0]
    x1 = next(a for a in c1.boundary.arcs if a.tag == "land").xy[:, 0]
    assert np.allclose(x0, 0.0, atol=1e-6) and np.allclose(x1, 100.0, atol=1e-3)
    assert yaml.safe_load(c1.yaml.read_text())["ssh_target"] == 2


def test_absolute_paths_and_no_json(tmp_path):
    p = plane_project()
    case = export_meshtool_case(p, tmp_path / "abs", "a", absolute_paths=True, save_project_json=False)
    cfg = yaml.safe_load(case.yaml.read_text())
    assert cfg["bathy_file"] == str((tmp_path / "abs" / "a.tif").resolve())
    assert case.project_json is None and not (tmp_path / "abs" / "a.json").exists()


def test_paths_with_spaces_and_comment_markers_survive_in_the_yaml(tmp_path):
    p = plane_project()
    folder = tmp_path / "my folder # 1: test"
    case = export_meshtool_case(p, folder, "a", absolute_paths=True, save_project_json=False)
    cfg = yaml.safe_load(case.yaml.read_text())
    assert cfg["bathy_file"] == str((folder / "a.tif").resolve())
    assert cfg["create_mesh"]["shp_file"] == str((folder / "a.shp").resolve())
    assert cfg["mesh_file"] == str((folder / "a.msh").resolve())


def test_small_min_size_and_short_arcs_are_reported(tmp_path):
    p = plane_project()
    case = export_meshtool_case(p, tmp_path / "w", "w", mesh=MeshOptions(min_size=5.0))
    assert any("below two pixels" in w for w in case.warnings)
    assert "WARNING" in case.yaml.read_text()


def test_option_validation(tmp_path):
    p = plane_project()
    with pytest.raises(ValueError, match="distance"):
        export_meshtool_case(p, tmp_path / "v", "v", mesh=MeshOptions(constraints=("wave_length",)))
    with pytest.raises(ValueError, match="unknown constraint"):
        export_meshtool_case(p, tmp_path / "v", "v", mesh=MeshOptions(constraints=("distance", "foo")))
    with pytest.raises(ValueError, match="extra input file"):
        export_meshtool_case(p, tmp_path / "v", "v", mesh=MeshOptions(constraints=("distance", "wave_setup")))
    with pytest.raises(ValueError, match="file name"):
        export_meshtool_case(p, tmp_path / "v", "my case")
    assert not (tmp_path / "v" / "my case.tif").exists()


def test_features_without_coverage_are_nodata_and_not_meshed(tmp_path):
    p = Project(grid=grid(res=10.0), projection=Projection(lon_0=-149.5, lat_0=-17.5))
    p.add(Feature(Rectangle(width=500, height=800, ), ConstantHeight(h=-20.0), name="west half only"))
    case = export_meshtool_case(p, tmp_path / "nd", "nd")
    assert case.boundary.nodata_pixels > 0 and any("without data" in w for w in case.warnings)
    with rasterio.open(case.tif) as r:
        assert (r.read(1) == p.nodata).sum() == case.boundary.nodata_pixels


def test_layered_atoll_like_case_has_island_and_open_boundary(tmp_path):
    p = sea_project(-300.0, res=10.0, w=4000, h=3000)
    p.add(Feature(Circle(radius=250), ConstantHeight(h=-1.5), name="reef flat"))
    p.add(Feature(Circle(radius=60, cx=40.0), ConstantHeight(h=1.5), name="motu"))
    case = export_meshtool_case(p, tmp_path / "at", "at", boundary=BoundaryOptions(min_area=500.0))
    tags = case.boundary.tag_lengths()
    assert set(tags) == {"obc", "island"}
    assert tags["island"][0] == 1 and 2 * math.pi * 60 * 0.9 < tags["island"][1] < 2 * math.pi * 60 * 1.1


# --------------------------------------------------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------------------------------------------------
def test_cli_writes_a_case(tmp_path, capsys):
    p = plane_project()
    js = save_project(p, tmp_path / "beach.json")
    out = tmp_path / "beach_case"
    assert cli_main([str(js), "--out", str(out), "--min-size", "30", "--split-open-sides", "--constraints",
                     "distance,min_dt", "--depth"]) == 0
    text = capsys.readouterr().out
    assert "obc_west" in text and "land" in text
    cfg = yaml.safe_load((out / "input.yaml").read_text())
    assert cfg["create_mesh"]["constraints"] == "distance, min_dt"
    assert cfg["create_mesh"]["min_size"] == 30 and cfg["bathy_z_direction"] == "down"
    assert (out / "beach.tif").exists() and (out / "beach.shp").exists()


def test_cli_default_folder_is_next_to_the_project(tmp_path):
    js = save_project(plane_project(), tmp_path / "beach.json")
    assert cli_main([str(js)]) == 0
    assert (tmp_path / "beach_meshtool" / "input.yaml").exists()


# --------------------------------------------------------------------------------------------------------------------
# topology on irregular fields
# --------------------------------------------------------------------------------------------------------------------
def assert_clean(res):
    """What mesh-tool's topology builder needs: no repeated vertex, simple arcs that meet only at shared end points,
    and faces whose areas add up to the domain."""
    for a in res.arcs:
        d = np.hypot(*np.diff(a.xy, axis=0).T)
        assert (d > 0).all(), f"zero-length segment in {a.tag}"
        assert LineString(a.xy).is_simple or a.closed, f"{a.tag} crosses itself"
    for i, a in enumerate(res.arcs):
        for b in res.arcs[i + 1:]:
            inter = LineString(a.xy).intersection(LineString(b.xy))
            assert inter.length == 0, f"{a.tag} and {b.tag} overlap"  # empty or points only
            if not inter.is_empty:
                ends = {tuple(p) for arc in (a, b) for p in (arc.xy[0], arc.xy[-1])}
                pts = [inter] if inter.geom_type == "Point" else list(inter.geoms)
                assert all((p.x, p.y) in ends for p in pts), f"{a.tag} and {b.tag} cross away from their ends"
    wet = [p for p in faces(res.arcs) if res.domain.contains(p.representative_point())]
    assert len(wet) == len(res.domain.geoms)         # one meshed face per water body
    assert math.isclose(sum(p.area for p in wet), res.domain.area, rel_tol=1e-9)


@pytest.mark.parametrize("seed", range(8))
def test_irregular_fields_give_clean_topology(seed):
    rng = np.random.default_rng(seed)
    g = grid(1600, 1200, 8.0)
    X, Y = g.pixel_centers()
    z = np.zeros_like(X)
    for _ in range(6):
        k = rng.uniform(0.002, 0.012, 2) * rng.choice([-1, 1], 2)
        z += rng.uniform(2, 8) * np.sin(k[0] * X + k[1] * Y + rng.uniform(0, 6.3))
    z += rng.uniform(-3, 3)
    res = extract_boundaries(z, g, options=BoundaryOptions(min_area=2000.0, keep="all"), min_size=40.0)
    assert len(res.domain.geoms) >= 1 and len(res.arcs) >= 1
    assert_clean(res)


def test_every_atoll_like_case_is_clean(tmp_path):
    for p in (plane_project(), structure_project()):
        case = export_meshtool_case(p, tmp_path / f"c{id(p)}", "x", save_project_json=False)
        assert_clean(case.boundary)
