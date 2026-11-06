# heightmap_cad

Build height maps of fictitious landscapes from parametric shapes, edit them in a small CAD-like editor, and export them as georeferenced float32 GeoTIFFs.

A landscape is a list of **features**. Each feature pairs a **shape** with a **height definition**:

- **Shapes** are 2D footprints: disk, ellipse, rectangle, triangle, squircle, N-sided squircle or free polygon. Any shape can be made a ring and cut to an angular sector, so ring portions are included.
- **Height definitions** are constant, tilted plane, linear ramp, radial/polar slope, or center-to-boundary. Each can be shaped by a profile such as smoothstep or a Gaussian bump. Features are rasterized on a grid and combined by taking the highest value per pixel.

Everything except the `gui` subpackage is plain Python with no display dependency, so scenes can be scripted, tested and exported headless.

## Install

Python 3.10 or newer.

```bash
pip install -e ".[all]"           # editor + mesh-tool export + tests
pip install -e ".[gui,test]"      # editor + tests
pip install -e .                  # core only (scripting and export, no Qt)
```

Core dependencies: numpy, rasterio, pyproj, shapely. The `gui` extra adds PySide6 and pyqtgraph. The `meshtool` extra adds contourpy and pyshp (both small, with no compiled GDAL dependency) for the mesh-tool export.

## Build a scene in code

```python
from heightmap_cad import (Project, Feature, Grid, Projection, Rectangle, Circle, Ellipse,
                           ConstantHeight, LinearSlope, RadialSlope, CosineRamp, save_project)

project = Project(
    grid=Grid(width=2000, height=2000, res_x=5, res_y=5),   # 400 x 400 px, centered on the origin
    projection=Projection(lon_0=6.86, lat_0=45.83),          # local plane origin
    nodata=-9999,
)
# background: just another feature
project.add(Feature(Rectangle(width=2000, height=2000), ConstantHeight(h=100), name="plain"))
# a smooth hill: cosine profile, peak at the center
project.add(Feature(Circle(cx=-300, cy=200, radius=400),
                    RadialSlope(base=100, amplitude=350, invert=True, profile=CosineRamp())))
# half of a tilted ellipse, ramping from 120 m to 220 m towards the north-east
project.add(Feature(Ellipse(cx=400, cy=-300, a=500, b=200, rotation=30, sector_start=0, sector_stop=180),
                    LinearSlope(direction=45, base=120, amplitude=100)))

project.export_geotiff("hills.tif")
save_project(project, "hills.json")       # open it in the editor: heightmap-cad hills.json
```

A larger example is in `examples/demo_scene.py` (`python examples/demo_scene.py out/`).

## The editor

```bash
heightmap-cad [project.json]      # or: python -m heightmap_cad
```

- **Create shapes.** Pick a shape in the *Shapes* palette, then click on the canvas (default size) or drag a box. *Insert → … (numeric)* adds one at the grid center so you can type its parameters. *Draw polygon*: click vertices; double-click, press Enter or click the first vertex to close; Backspace removes the last point; Esc cancels.
- **Edit shapes.** Click a footprint to select it. Drag the selected footprint to move it. Grips: yellow square = center, white squares = size/vertices, orange circles = rotation and sector start/stop. Every parameter, including sector start/stop and apex offset, is in the *Properties* panel.
- **Snapping.** Toolbar: grid snapping with its step, plus snapping to other shapes' centers and edges (capture distance about 12 screen pixels). *Edit → Snapping…* also sets the angle step used by rotation and sector grips.
- **Heights.** The *Height* section has a type dropdown and the fields of the selected type; profiled types embed a profile dropdown with its own fields.
- **Preview.** Colormapped height map with optional hillshade, plus a colorbar. The status bar shows x/y, lon/lat and the previewed height under the cursor. Large grids are previewed at reduced resolution; export always uses the full grid.
- **Project.** Feature list with visibility checkboxes, duplicate/delete, undo/redo (Ctrl+Z / Ctrl+Shift+Z), save/load JSON.
- **Export.** *File → Export GeoTIFF…* sets extent, resolution, grid center, projection center (lon/lat), nodata and output path. The values are stored in the project.
- **Mesh-tool.** *File → Export for mesh-tool…* (Ctrl+Shift+M) writes the GeoTIFF, the boundary shapefile and `input.yaml` in one folder (see "Inputs for the mesh-tool meshing library").

## Coordinate conventions

- **Units.** All lengths are meters. Heights are meters.
- **Plane.** A local Cartesian plane, x east and y north, defined by the oblique stereographic projection
  `+proj=stere +lat_0=<lat> +lon_0=<lon> +k=1 +x_0=0 +y_0=0 +ellps=WGS84`. The origin (0, 0) is the projection center.
- **Grid.** The grid is centered on `(center_x, center_y)`, which defaults to the origin. It has `ceil(width / res_x)` columns and `ceil(height / res_y)` rows; if the extent is not a whole number of pixels it grows symmetrically. Rows run north to south and columns west to east (the usual GeoTIFF layout), so the affine transform is `(res_x, 0, west, 0, -res_y, north)`.
- **Sampling.** Values are evaluated at pixel centers. A pixel belongs to a feature when its center is inside the footprint (closed: boundary points count), so edges are sharp.
- **Rings.** `ring_mode = "width"` removes everything farther than `ring_width` from the outline, giving a constant-width band. `ring_mode = "ratio"` removes a copy of the shape scaled by `ring_ratio` about its center. A ring combined with a sector is a ring portion. The ring grip slides along the ray from the center to the first outline point.
- **Angles.** Degrees, counterclockwise from +x (east). `rotation` turns a shape about its center. **Sector angles are absolute** in the plane and do not follow `rotation`. The sector apex is the shape center plus `(sector_dx, sector_dy)`; for triangles and polygons the center is the centroid. A sector with `stop - start >= 360` (the default 0 to 360) is the full shape.
- **Composition.** Per pixel, the maximum over all visible features covering it. Pixels covered by none get the nodata value (default -9999). There is no implicit base terrain.

## Height model

| Type | Formula | Parameters |
|---|---|---|
| `constant` | `h` | `h` |
| `plane` | `h0 + gradient * ((p - c) · d)` | `h0` (height at the shape center `c`), `gradient` (m/m), `direction` (uphill, deg) |
| `linear` | `base + amplitude * profile(t)` | `direction`; `t` goes 0 to 1 across the footprint along `direction` |
| `center_boundary` | `h_center + (h_boundary - h_center) * profile(t)` | `t` = 0 at the center, 1 where the ray from the center meets the outline; `reverse` uses `1 - profile(1 - t)`; center offset `(center_dx, center_dy)` |
| `radial` | `base + amplitude * profile(t)` | `mode = distance`: `t = r / radius` (radius 0 = farthest footprint point); `mode = angle`: `t = ((θ - angle_start) mod 360) / angle_span`; `invert` uses `1 - t`; center = shape center + `(center_dx, center_dy)` |
| `gaussian2d` | `base + amplitude * exp(-((u/σu)² + (v/σv)²)/2)` | `sigma_u`, `sigma_v`; `(u, v)` frame centered on the shape center + `(center_dx, center_dy)`, `u` axis at `rotation` (absolute, deg) |
| `sum` | `A + B` | `first`, `second`: any two height definitions (nested, may be sums), both evaluated on the feature's shape |

For the linear slope I chose the **start/end-height form**: `base` is the height on the back edge and `base + amplitude` the height on the front edge, whatever the shape's size, so it stays meaningful when you resize the shape. With the linear profile the gradient is `amplitude / extent`. A fixed gradient in m/m is available as the separate `plane` type.

**Center to boundary.** You give the height at the center and on the outline, and each ray from the center is normalized by its own length. The whole outline is therefore at `h_boundary`, and the slope is not constant, even with the linear profile. On a 200 × 100 m rectangle the ramp is twice as steep towards the long sides, and every height contour is a scaled copy of the outline. For rings, `h_center` applies on the inner edge.

With the default center, `t` is exact for the disk, ellipse, rectangle, squircle and N-sided squircle (closed-form gauges). Triangles and polygons, a moved center and width-mode ring edges use ray casting on the outline instead (2048 rays, error around 1e-5). For a concave outline, `t` is measured to the ray's farthest crossing. Moving the center assumes every ray from it crosses the outline once, which holds for convex shapes. Example: spherical + `reverse` with the center higher gives an exact half-ellipsoid on an ellipse.

Profiles (`t` is clipped to [0, 1]): `linear` t, `smoothstep` 3t² − 2t³, `cosine` (1 − cos πt)/2, `gaussian` exp(−((t − μ)/σ)²/2), `power` tᵖ, `log` log(1 + kt)/log(1 + k) with k > 0, and `spherical` √(1 − (1 − t)²).

Recipes: dome reaching every edge at the same height = center_boundary + spherical + reverse; bump riding on a slope = sum(linear or center_boundary, gaussian2d with base 0), on a footprint that is part of the slope's own shape (a sector or sub-rectangle, so the slope term is normalized exactly as on the full slope); rampart = ring + center_boundary (inner edge high); cone = radial + linear + invert; dome = radial + spherical (or cosine) + invert; crater rim = radial + gaussian with μ ≈ 0.8; spiral ramp = radial in angle mode.

## N-sided squircle

`GeneralizedSquircle` (registered as `gsquircle`) is the squircle generalized to `sides` = N. Within the angular sector of each edge, in the frame of that edge's normal (`x`) and the edge direction (`y`), after scaling by the semi-axes `a` and `b`, the boundary is

    x^n + tan(π/N)^(2 − n) · |y|^n = 1

This formula was chosen because it keeps the properties of the ordinary squircle:

- N = 4 gives exactly `Squircle` (`|u/a|^n + |v/b|^n = 1`).
- n = 2 gives exactly an ellipse (a circle when `a = b`), for every N.
- n → ∞ gives the straight-edged regular N-gon with apothem `a`.
- n < 2 pulls the vertices in; n < 1 makes a concave star.

The curve is smooth where sectors meet. With `rotation = 0` an edge faces east; edge normals point at `rotation + 360·k/N`.

## Background rasters

A GeoTIFF (real bathymetry, for example) can be the base of a project. Its
pixels are a `RasterHeight` feature covering the whole grid, and every feature
added on top is combined with it by per-pixel maximum, as usual.

```python
from heightmap_cad import background_project, Feature, Polygon, ConstantHeight, save_project

project = background_project("bathymetry.tif")   # warns if the CRS is not usable
project.add(Feature(Polygon(vertices=[[0, 0], [400, 0], [400, 20], [0, 20]]),
                    ConstantHeight(h=8.0), name="dyke"))   # shows where ground is below 8 m
save_project(project, "with_dyke.json")
project.export_geotiff("with_dyke.tif")
```

* **Coordinate system.** The raster must be in the stereographic projection
  centred on its own centre (the local plane of the project). A raster in
  another CRS (geographic degrees, UTM, ...) raises a `RasterCRSWarning` that
  proposes a projected copy (`<name>_stereo.tif`). Pass `reproject=True` to
  create it and continue; without it the call stops. The copy is made with
  `make_projected_copy(path)`, bilinear resampling, the source's nodata kept.
  Files written by heightmap_cad store their projection centre in the
  `PROJ_CENTER_LON`/`PROJ_CENTER_LAT` tags, so a copy is recognised as centred.
* **Grid.** The project grid starts as the raster itself, pixel for pixel, so
  the background is reproduced exactly. Structures 10-60 m wide need a finer
  grid than most bathymetries: refine it (Edit > Grid and projection, or
  `project.grid = Grid(...)`) and the raster is sampled bilinearly between
  its pixel centres (`interpolation="bilinear"`, the default; `"nearest"`
  keeps the raster's pixels as blocks). On the raster's own grid both give
  the pixel values.
* **Nodata.** Raster nodata is "no value": a feature covering it fills it
  with its own height, whatever the sign. Next to nodata, bilinear sampling
  falls back to the nearest pixel. Outside the raster, nothing.
* **Projection.** `RasterHeight.lon_0`/`lat_0` must be the project's
  projection centre. The editor keeps them in step; in scripts call
  `sync_raster_heights(project)` after changing `project.projection`.
* **JSON.** `source` is a parameter of the `RasterHeight` entry (absolute
  path). If the file is not there when the project is loaded, a file of the
  same name next to the JSON is used, so a project and its GeoTIFF can be
  moved together. Projects saved before (with `"source"` beside `"params"`)
  still load.
* **Editor.** File > Background GeoTIFF… (Ctrl+B) picks a file, runs the
  coordinate-system check (proposing, then reusing, the projected copy) and
  offers to fit the grid and projection to the raster. The file can also be
  changed in the Properties panel of the background feature (path field and
  Browse button), with the same check.
* **Example.** `examples/raster_background.py` adds a dyke, a seawall and an
  embankment to a GeoTIFF and checks the maximum rule at points where each
  shape should or should not show.

## Coastal structures

Three shapes reproduce the structure families of EurOtop (2018, 2nd ed.,
section 1.3). Each is a piecewise-linear cross-section swept along a
polyline. Only the geometry is modelled: porosity and roughness belong to the
wave model. Bullnoses, recurves and other 3D details are not.

| Shape | Family (EurOtop chapter) | Section, from the sea |
|---|---|---|
| `SeaDike` | sloping sea dikes and embankment seawalls (5) | toe berm, lower slope, berm, upper slope, crest `Ac` with optional crest (storm) wall (`Rc = Ac + wall height`), landward slope |
| `RubbleMound` | armoured rubble slopes and mounds (6) | toe berm, lower armour slope, berm, upper armour slope, armour crest `Ac`/`Gc`, optional crown wall (`Rc`), lee slope |
| `VerticalWall` | vertical, battered or steep walls (7) | rubble foundation mound (berm `B`, slope), face from `foot_z` to `Rc` with a batter (0 vertical, 0.1 = 10:1 ... 1), crest, fill or vertical rear face |

```python
from heightmap_cad import SeaDike, Feature, StructureHeight

dike = SeaDike(vertices=[[-750, 280], [-400, 300], [-150, 240]], seaward="right",
               crest_z=6.5, crest_width=5, upper_cot=4, berm_width=8, berm_z=3.0, lower_cot=3,
               toe_width=5, toe_z=-0.5, wall_height=1.0, base_z=-8)
project.add(Feature(dike, StructureHeight(), name="sea dike"))
```

* **Crest line.** `vertices` is the seaward edge of the crest (where the
  seaward slope or face meets the crest). `seaward` says on which side of the
  line the sea is, walking from the first vertex to the last. Every point
  takes the section of its nearest point on the line: the section turns
  round convex corners without gaps or steps.
* **Levels.** All levels are absolute elevations (m, the bed's datum; still
  water at 0 by convention). Slopes are given as `cot α` (3 = 1:3). With no
  berm width, the slope changes from `upper_cot` to `lower_cot` at the berm
  level (a composite slope); give both the same value for a single slope.
  The berm level is that of its middle; `berm_slope` lets it fall up to 1:15.
* **Meeting the bed.** Every slope runs down to `base_z` and the structure is
  combined with the bed by maximum, so each slope stops where it meets a
  higher bed. Keep `base_z` below the local bed (the profile view shows both).
* **Ends.** `"flat"` cuts square at the end vertices. `"round"` adds round
  heads: the seaward half-section revolved about the middle of the crest.
* **Height.** Pair a structure with `StructureHeight` (the editor does it).
  Its levels are parameters of the shape, so one form edits everything.
* **Editor.** The palette's *Coastal structures* buttons draw a crest line:
  click its vertices, double-click or Enter to finish; Backspace removes the
  last point. Vertices can then be dragged on the canvas or typed in the
  table. The outline shows the footprint down to `base_z`, the crest line
  and ticks on the seaward side.
* **Profile view.** The *Profile* dock (View > Structure profile) shows the
  selected structure's section at a chosen chainage, with its labelled
  levels, the bed (all other features) and the result (maximum), and still
  water level. The transect is drawn on the canvas. It follows every edit.
* **Resolution.** Pixels are sampled at their centres. A wall or crest
  narrower than about one pixel may not appear; the profile view warns when
  the crest is narrower than two pixels.
* **Example.** `examples/coastal_structures.py`: one structure of each family
  plus a rock revetment on a synthetic beach, with a check of the maximum
  rule along a transect through each.

## Inputs for the mesh-tool meshing library

`mesh-tool` (`python -m meshtool input.yaml`) meshes a sea domain from three files. `export_meshtool_case` writes them side by side, ready to launch from that folder. Nothing is meshed or plotted here.

```bash
heightmap-cad-meshtool project.json --out my_case --min-size 20
# or: python -m heightmap_cad.meshtool_cli project.json ...
```

```python
from heightmap_cad import load_project, export_meshtool_case, BoundaryOptions, MeshOptions

case = export_meshtool_case(load_project("project.json"), "my_case",
                            boundary=BoundaryOptions(split_open_sides=True),
                            mesh=MeshOptions(min_size=20.0, period_min=12.0))
print(case.summary())
```

In the editor: *File > Export for mesh-tool…* (Ctrl+Shift+M).

| File | Content |
|---|---|
| `<name>.tif` | the composed bathymetry on the project grid (elevations in m, positive up; `depth=True` writes positive depths and sets `bathy_z_direction: down`) |
| `<name>.shp` (+ `.shx .dbf .prj`) | the domain boundary as polylines, named by the text field `physical`; the `.prj` is the project's stereographic CRS |
| `input.yaml` | the mesh-tool configuration: paths, sea level, constraints, one size law per arc name, the mesh CRS, and the comments of mesh-tool's own template |
| `<name>.json` | the project itself, for traceability (`save_project_json=False` skips it) |

**The domain** is the water of the raster: the pixels at or below the sea level `ssh` (0 by default). The coast is the `z = ssh` contour, found at sub-pixel precision by linear interpolation between pixel centres, so the domain spans the pixel centres (half a pixel inside the raster, which keeps every mesh point where the bathymetry is defined). `bounds` meshes a part of the raster; `inset` shrinks the domain from the edges.

**Arcs and names.** The outer ring of the water polygon is cut into open-boundary arcs (`obc`: the parts on the raster edges) and coast arcs (`land`); every hole is an island (`island`, or `island1`, `island2`, … with `number_islands`, largest first). `split_open_sides` gives one open boundary per raster side (`obc_west`, …). Coast arcs lying on a `sea_dike`, `rubble_mound` or `vertical_wall` feature (within two pixels of its footprint) are named `structure`, so the size law of `input.yaml` can refine them apart from natural coasts. Arcs share their end vertices bit for bit, so mesh-tool's topology builder closes the loops without tolerance. All names can be changed in `BoundaryOptions`.

**Cleaning.** Islands and inland water smaller than `min_area` (default `min_size`²) are dropped, and `keep` chooses which water bodies are meshed: `edge` (default: those touching the raster edge, so lakes below sea level inside the land are dropped), `largest` or `all`. The coast is simplified with a Douglas-Peucker tolerance (default half a pixel); vertices on the raster edge are never moved. What was dropped is reported in `case.warnings` and as comments at the top of `input.yaml`.

**`input.yaml` values** are starting points, not recommendations: `min_size` defaults to two pixels, the constraints to `distance, wave_length, bathy_grad` (10 s waves, 10 points per wavelength), and the size laws to `min_size` at the coast and structures, growing to `10 × min_size` over `50 × min_size` (open boundary: `10 × min_size` to `20 × min_size`). Only the tags present in the shapefile are listed, because mesh-tool rejects unknown tags. The mesh CRS is the project's stereographic projection, so the mesh, the shapefile and the raster share one metric plane; set `MeshOptions(coordinatesystem="EPSG:4326")` for a longitude/latitude mesh. Paths are file names, so launch from the case folder; `absolute_paths=True` writes absolute paths instead.

**Not done.** `wave_setup` and `custom_size` need extra input files and are not generated. There are no interior curves (`shp_file_interior`). A thin passage narrower than the mesh size is not detected. The export was checked against mesh-tool's configuration code and seamsh's shapefile reader (by reading them), not by running a mesh.

## Package layout

```
heightmap_cad/
  registry.py       Registry class, Parametric base, param() field helper, plugin loader
  geometry/         Shape ABC + SectorMixin (base.py), concrete shapes (shapes.py),
                    coastal structures (structures.py)
  heights/          HeightDefinition ABC and slope types (definitions.py), profiles (profiles.py),
                    background raster (raster.py), structure profile (structure.py)
  core/             Grid, Projection, Feature, compose(), compose_points(), Project, History (undo),
                    snapping, hillshade
  io/               project JSON save/load, GeoTIFF writer, background rasters (raster.py),
                    mesh-tool export: boundary arcs, shapefile, input.yaml (meshtool.py)
  gui/              controller, canvas, auto-generated forms, panels, dialogs, main window,
                    structure profile dock (profile.py), raster CRS dialog (raster_dialogs.py),
                    mesh-tool export dialog (meshtool_dialog.py)
  main.py           entry point
  meshtool_cli.py   heightmap-cad-meshtool command
tests/              one module per area; GUI tests run headless
examples/           demo_scene.py, raster_background.py, coastal_structures.py, meshtool_case.py
```

This follows the suggested layout with three additions. `registry.py` sits at the top level because shapes, heights and profiles all share it. `core/` also holds the undo history and snapping, because neither needs Qt and both can be unit-tested. Profiles live in `heights/` with their own registry, so slopes and profiles combine freely.

## Design decisions

### Registries and parameter metadata

Each family (shapes, heights, profiles) has a `Registry`. A class joins it through a decorator:

```python
@register_shape("disk", "Disk")
@dataclass(kw_only=True)
class Circle(CenteredShape):
    radius: float = param(100.0, unit="m", minimum=1e-9, doc="Radius (m)")
```

Classes are dataclasses whose fields are declared with `param()`, which records label, kind, unit, bounds and step. That one declaration drives everything:

- **Serialization.** `to_dict()` gives `{"type": "disk", "params": {...}}`; `SHAPES.create(d)` finds the class by name. Nested objects (a profile inside a slope) round-trip through their own registry.
- **Validation.** Bounds are checked on construction and on `update()`, which rolls back on error.
- **GUI.** The palette lists `SHAPES`; the height and profile dropdowns list `HEIGHTS` and `PROFILES`; property forms are generated from `param_specs()`. The canvas gets grips from `shape.control_points()` and applies drags through `shape.drag_control_point()`.

The result is that no GUI or serializer code names a concrete shape or height type.

### Adding a shape

Subclass `Shape` (or `CenteredShape` for a center-positioned one), declare the parameters, implement the geometry, register it. (Rings are built into every shape; the annulus below only illustrates the mechanism.)

```python
from dataclasses import dataclass
import numpy as np
from heightmap_cad.geometry import CenteredShape, ControlPoint, register_shape
from heightmap_cad.registry import param

@register_shape("annulus", "Annulus")
@dataclass(kw_only=True)
class Annulus(CenteredShape):
    inner: float = param(50.0, unit="m", minimum=0.0)
    outer: float = param(100.0, unit="m", minimum=1e-9)

    def contains_full(self, x, y):
        r2 = (np.asarray(x) - self.cx) ** 2 + (np.asarray(y) - self.cy) ** 2
        return (r2 >= self.inner ** 2) & (r2 <= self.outer ** 2)

    def bounds(self):
        r = self.outer
        return (self.cx - r, self.cy - r, self.cx + r, self.cy + r)

    def outline(self, n=360):           # used for drawing, footprint extents and snapping
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return np.column_stack([self.cx + self.outer * np.cos(t), self.cy + self.outer * np.sin(t)])

    @classmethod
    def from_bbox(cls, xmin, ymin, xmax, ymax):   # used when placing by dragging a box
        r = min(xmax - xmin, ymax - ymin) / 2
        return cls(cx=(xmin + xmax) / 2, cy=(ymin + ymax) / 2, outer=r, inner=r / 2)

    # optional: grips beyond "center" and the sector grips
    def control_points(self):
        return super().control_points() + [ControlPoint("outer", self.cx + self.outer, self.cy)]

    def drag_control_point(self, name, x, y):
        if name == "outer":
            self.update(outer=float(np.hypot(x - self.cx, y - self.cy)))
        else:
            super().drag_control_point(name, x, y)
```

Sector support, translation, JSON, the palette button, the property form and the grips come with it. (For an annulus, `footprint()` should also be overridden to cut out the hole, so that the drawn outline and slope extents are exact.)

A new height type works the same way. Subclass `HeightDefinition` and implement `evaluate(x, y, shape)`, or subclass `ProfiledHeight` and implement only `normalized(x, y, shape) -> t`, then decorate with `@register_height("name")`. New profiles subclass `Profile`, implement `f(t)`, and use `@register_profile`.

**Plugins.** A separate package can contribute classes without touching this one. Declare an entry point and the editor imports it at startup:

```toml
[project.entry-points."heightmap_cad.plugins"]
my_shapes = "my_package.shapes"
```

### Other decisions

- **Undo and redo** store project snapshots (the JSON dict) in `core.History`. Every edit, whatever its kind, can be undone without writing a command class per operation, and it is tested without Qt. A grip or body drag records one step when the mouse is released. Projects are small, so snapshots are cheap.
- **Height evaluation** runs only on pixels inside the shape's raster window and inside the footprint. The window is the bounding box, or, for a shape cut to a sector, the padded bounding box of its sector footprint (`Shape.raster_bounds()`), so many thin ring portions stay cheap. `compose()` merges with `np.fmax`, so a NaN height never beats a real one.
- **Sector clipping of outlines** uses shapely: the outline polygon intersected with a wedge. That clipped footprint is also what the linear slope uses for its 0-to-1 extent, and what edge snapping targets.
- **The GeoTIFF** is written with DEFLATE compression and the floating-point predictor, tiled when large. It carries tags for the projection center and units.

## Library choices and substitutions

- **shapely (added).** It handles polygon containment (`intersects_xy`, vectorized), repair of self-intersecting polygons (`make_valid`), sector clipping of outlines, and nearest-point queries for edge snapping. Writing robust point-in-polygon and polygon clipping by hand would be reimplementing what shapely already does well. The analytic shapes still use plain numpy.
- **pyqtgraph `TargetItem` instead of `ROI` for handles.** `pg.ROI` models a shape as position/size/angle, which cannot express triangles by vertices, sector angles, or shapes added later. `TargetItem` is pyqtgraph's draggable handle; the canvas creates one per control point the shape declares, so the editor stays shape-agnostic. Footprints are a small `pg.GraphicsObject` that uses pyqtgraph's drag events.
- **Snapshot history instead of `QUndoStack`.** It is the same idea, but it lives in the core, so it is testable without a display and independent of Qt.
- **Hillshade instead of a 3D view.** A 3D view would need PyOpenGL (`pyqtgraph.opengl`), so the "shaded preview" nice-to-have is a hillshade (`core.shading.hillshade`) blended with the colormap.
- **affine** is listed explicitly because the grid builds its transform with it. It is already a rasterio dependency.

## Tests

```bash
pytest
```

The tests cover:

- containment for every shape, including rotation and sectors (wrap-around through 0, absolute angles, apex offset), bounds, grips and moving;
- the N-sided squircle: equal to the squircle for N = 4, a circle at n = 2 for any N, the regular N-gon for large n;
- rings in both modes, on every shape: constant width on a rotated rectangle, rings on a concave polygon, ring portions, the ring grip;
- the center-to-boundary height: boundary at `h_boundary` on every shape, direction-dependent slope, half-ellipsoid, center offset, rings; the analytic gauges are cross-checked against ray casting;
- squircle exponent behavior: n = 2 matches the ellipse on 20,000 random points, and area grows with n;
- every profile at t = 0, 0.5 and 1 against analytic values;
- every slope type, the 2D Gaussian (rotation, offset) and the sum (nested round trip, editing nested terms in the editor);
- the registries, including registering a new shape and height at runtime;
- grid and transform conventions, projection;
- max-combination, nodata outside all features, sharp pixel-center edges;
- undo/redo and snapping;
- the GeoTIFF (CRS parameters, transform, float32, nodata, shape, rasterio round trip, georeference of pixel centers) and the JSON round trip;
- background rasters (`test_raster.py`): the coordinate-system warning and projected copy, pixel-exact background, bilinear and nearest sampling, nodata, projection sync, the maximum rule, JSON round trip, the first JSON format, finding a moved raster next to the JSON;
- the mesh-tool export (`test_meshtool.py`): the contour of a linear field exact to 1e-9, shared end vertices, a cone island of the right radius and clockwise orientation, island numbering, dropped islands and ponds, `keep` modes, bounds and inset, nodata, simplification that keeps the rectangle's vertices, structure tags on a coast and on a detached breakwater, faces closed by the arcs (polygonize), the shapefile round trip and its `.prj` against the GeoTIFF's CRS, `input.yaml` loaded and checked against the checks of mesh-tool's `CreateMesh` and `DistanceMap`, depth mode, sea level, quoting of paths, the command line;
- coastal structures (`test_structures.py`): every section's breakpoints against hand-computed slopes, the field equal to the section on a straight line on both sides, corners and round heads without steps, footprints matching the field, flat ends, validation messages, the maximum rule with a bed, JSON round trip.

The generic tests that require every shape to support rings and to fill a box from `from_bbox` apply to area shapes only: a structure's width comes from its section, and rings do not apply to it.

`tests/test_gui.py` drives the editor headless (`QT_QPA_PLATFORM=offscreen`, set in `tests/conftest.py`) with synthetic mouse events. It covers clicking to select, dragging a footprint, dragging grips with snapping, placing by box, drawing a polygon, numeric editing, switching height and profile types, undo, export and save/open. `tests/test_gui_structures.py` draws structures with clicks and checks the profile dock (section, bed, result, chainage, transect on the canvas), parameter edits with undo, and the background workflow (warning, projected copy, fitting the grid, changing the file in the Properties panel, cancelling). `tests/test_gui_meshtool.py` checks the export dialog (defaults, settings, refusal of bad input) and the menu action. They are skipped when PySide6 is not installed.

## Limitations

- Containment is closed and evaluated at pixel centers. There is no anti-aliasing or blending at edges (by design).
- Width-mode rings and the center-to-boundary height on triangles and polygons work from a 720-point outline for curved shapes. Their error is below 1e-4 relative.
- The linear slope's extent and the auto radius of radial slopes come from a 360-point outline for curved shapes. The relative error is below 1e-5, and it is exact for rectangles, triangles and polygons.
- Snapping to edges uses each shape's footprint outline. It snaps the dragged point, not the dragged shape's own edges.
