# atoll_tool

Small Python scripts that build simplified synthetic reef bathymetries with
the heightmap_cad toolbox and write them as heightmap_cad project JSON (open it
in the editor) and, optionally, a GeoTIFF:

- `atoll.py`: atolls (closed rings around a lagoon), see [Atolls](#atolls);
- `linear_reef.py`: linear reefs along a coast (ocean on the left, land on the
  right), straight, convex or concave, with channels, motu, ridges, and spurs
  and grooves, see [Linear reefs](#linear-reefs);
- `smooth_atoll.py`: smooth atolls (N equally spaced channels with smooth banks,
  sloping reef, power-law forereef with regular spurs and grooves, optional
  ridge, smooth lagoon edge), see [Smooth atolls](#smooth-atolls);
- `reef_extras.py`: the heightmap_cad plugin behind `smooth_atoll.py` (extra
  height and profile types, loaded by the editor through the package's entry point);
- `common.py`: the shared output helpers (`write_project`, `sample_points`,
  the command line).

The script is the source of truth; the JSON is an output. Every scene is built
with the toolbox API (`Project`, `Feature`, shapes, height definitions,
`save_project`), so parameters are validated and the file stays compatible with
the editor. The spurs use two height types added to the toolbox for them,
`gaussian2d` and `sum`.

## Install and run

```bash
pip install -e "path/to/heightmap_cad[gui,test]"
pip install -e ".[test]"                # this folder: atoll, linear_reef, common

python examples/plain_ellipse.py --out out --tif            # out/plain_ellipse.json + .tif
python examples/squircle_two_channels.py --out out --tif --depth   # GeoTIFF in positive depths
python examples/linear_reef_variants.py --out out           # four straight-reef variants
heightmap-cad out/plain_ellipse.json                        # open in the editor
pytest
```

| Example | What it shows |
|---|---|
| `plain_ellipse.py` | plain elliptical atoll |
| `squircle_two_channels.py` | 5-sided squircle atoll, two channels, lagoon deepening to the center |
| `motu_island_ridge.py` | atoll with motu, a central island and an outer ridge |
| `linear_reef_variants.py` | straight reef from rectangles, three channels: plain, + ridge, + motu, + both |
| `linear_reef_spurs.py` | straight reef with channels, ridge, motu, and spurs and grooves (2 m grid) |
| `curved_reefs.py` | convex (headland) and concave (bay) reefs with channels, ridge, motu, spurs |
| `smooth_squircle_atoll.py` | 5-sided squircle atoll: 45° outer slope, power forereef with spurs, N smooth channels, ridge, smooth lagoon edge (2 m grid) |

A generation script is a parameter set plus one call:

```python
from atoll import AtollParams, Channel, run, write_atoll
from heightmap_cad import Ellipse

params = AtollParams(shape=Ellipse(a=6000, b=3800, rotation=25),
                     channels=[Channel(angle=200, width=150)])
run(params, "my_atoll")                      # command line: --out, --tif, --depth
# or, in a loop over many atolls:
write_atoll(params, "out/a1.json", "out/a1.tif")
```

`build_atoll(params)` returns the `Project` without writing anything.
`sample_points(project, x, y)` gives the composed elevation at arbitrary points,
for cross-sections at exact distances.

## Atolls

### Parameters

All values are **elevations in meters, positive up** (sea level 0, a depth of
300 m is −300). Lengths are meters, angles are degrees counterclockwise from
east, measured about the building center and absolute (they do not follow the
shape's rotation), as heightmap_cad sectors are.

`AtollParams`, from the open ocean inwards:

| Parameter | Default | Meaning |
|---|---|---|
| `shape` | `Ellipse(a=6000, b=4000)` | Building shape, an `Ellipse`, `Squircle` or `GeneralizedSquircle` (center, size, rotation). It is the **outer edge of the reef flat**. |
| `ocean_z` | −300 | Ocean floor over the whole grid (no nodata) |
| `slope_width` / `slope_gradient` | 500 / None | Outer slope from `ocean_z` up to `slope_top_z`. If `slope_gradient` (m/m) is set, the width is `(slope_top_z − ocean_z) / slope_gradient`. |
| `slope_top_z` | −50 | Top of the outer slope, at the forereef's outer edge |
| `forereef_width` | 150 | Forereef from `slope_top_z` up to `reef_z` |
| `forereef_profile`, `forereef_reverse` | `CosineRamp()`, False | Any heightmap_cad profile; `t` is 0 at the reef flat and 1 at the slope top |
| `reef_width`, `reef_z` | 400, −1.5 | Reef flat: a band inside the building outline |
| `lagoon_z` | −30 | Lagoon depth (at its edge) |
| `lagoon_center_z`, `lagoon_profile` | None, `LinearProfile()` | If set, the lagoon deepens from `lagoon_z` at its edge to `lagoon_center_z` at the center |
| `channels` | [] | `Channel(angle, width=150)` |
| `motu` | [] | `Motu(start, stop, inset=50, width=200, z=3, shore_z=0.5, profile=GaussianBump(mu=0.5, sigma=0.2))` |
| `islands` | [] | `Island(shape, peak_z=15, shore_z=0.5, profile=Spherical(), reverse=True)` |
| `ridges` | [] | `Ridge(start, stop, width=30, z=−0.5)` |
| `resolution`, `margin` | 10, 1000 | Grid pixel size; the grid is centered on the atoll and covers the outer slope plus `margin`, rounded up to 100 m |
| `lon_0`, `lat_0` | −148, −15 | Projection center (the origin of the local plane) |

**Widths are measured along the semi-axis `a`** (the shape's local x axis).
Every band is the building shape scaled about its center, so along any other
ray a band keeps the same fraction of the distance to the center. Along `b`,
an ellipse's bands are `b / a` times as wide: on a 6000 × 3800 m ellipse a
400 m reef flat is 253 m wide at the ends of the minor axis. The same holds
for the slope gradient, the motu inset and width, and the ridge width.

Optional elements:

- **Channel**: a gap through the reef flat and forereef at polar angle `angle`.
  `width` is measured across the ray at the middle of the reef flat. Its floor
  runs from `lagoon_z` at the lagoon edge to `slope_top_z` at the top of the
  slope. Its sides are rays from the building center (see Limitations).
- **Motu**: an emerged ring portion within the reef band, from `start` to `stop`.
  Its outer edge is `inset` inside the reef's outer edge and it is `width` wide
  (`inset + width ≤ reef_width`). With `profile=None` it is flat at `z`.
  Otherwise its height is `shore_z + (z − shore_z)·profile(t)`, with `t` going
  from 0 on the lagoon side to 1 on the ocean side. The default Gaussian gives a
  dome with its crest mid-band; its edges sit about 4% of the dome height above
  `shore_z`;
  `Spherical()` makes it rise toward the ocean side.
- **Island**: any heightmap_cad shape in plane coordinates, entirely inside the
  lagoon. Its outline is the shore at `shore_z`, and it rises to `peak_z` at the
  center (`Spherical` + `reverse` gives a half-ellipsoid).
- **Ridge**: a horizontal band at `z` (shallower than `reef_z`) along the outer
  edge of the reef flat, from `start` to `stop`, `width` wide.

### How an atoll is built, and the layering rules

heightmap_cad keeps, per pixel, the **highest** value of all features covering
it (edges sharp, evaluated at pixel centers). With negative elevations, that
means *the shallowest wins*, which is right for motu, islands and ridges
sitting on the reef. But a feature can never dig into another one. The
builder follows these rules:

1. **Bands are rings, never solid shapes.** The outer slope, forereef and reef
   flat are rings, so nothing shallow covers the lagoon. The lagoon is a solid
   shape inside the reef flat.
2. **Every feature is the building shape itself, scaled.** Each band is a copy
   of the building ellipse or squircle with semi-axes `a·s` and `b·s`
   (`s = 1 + d/a`, `d` its outer edge's distance from the reef edge along `a`).
   It is made a ring with `ring_mode="ratio"`, whose inner edge is the outline
   scaled about the center, which is exactly the outline of the next band
   inwards. Neighbouring bands therefore share their edge, so no pixel center
   can fall between them and show the ocean floor, and every ramp starts
   exactly on its edge. A project is a few kilobytes, and every band opens in
   the editor as an ellipse or squircle with its usual grips.
   (Constant-width rings, `ring_mode="width"`, on enlarged shapes `a + W`,
   `b + W` would not fit: the inward offset of one shape is not the next
   shape, and gaps up to 11 m on an ellipse and 68 m on a 5-sided squircle
   would show the ocean floor.)
3. **Slopes use the toolbox's center-to-boundary height.** On a ring it goes
   from the inner-edge value (`h_center`) to the outer-edge value along rays
   from the building center, so isobaths are scaled copies of the reef
   outline.
4. **Channels are gaps, filled from below.** The reef flat and forereef are
   split into ring portions (sectors sharing the building center as apex),
   leaving one gap per channel. A **hidden slope** (two features named
   `channel floor (…)`) covers the whole reef band underneath:
   - under the reef flat, linear from `lagoon_z` to `z_mid` at the reef edge;
   - under the forereef, from `z_mid` to `slope_top_z` with the forereef's own
     profile;
   - here `z_mid = lagoon_z + (slope_top_z − lagoon_z)·reef_width / (reef_width + forereef_width)`.

   With the same profile and footprint, `forereef − hidden = (reef_z − z_mid)·(1 − profile(t)) ≥ 0`,
   so the hidden slope stays under the reef everywhere and shows only in the
   gaps. (A single linear ramp would surface about 6 cm above a cosine
   forereef along the last 7 m of its toe.)
5. **Shallower things on top.** The ridge, motu and islands are placed over the
   reef or the lagoon. A motu or ridge that overlaps a channel gap is rejected,
   because it would fill the channel; an island must lie inside the lagoon.

Feature list of an atoll with channels: `ocean floor`, `outer slope`,
`channel floor (under reef flat)`, `channel floor (under forereef)`,
`forereef 1/N … N/N`, `reef flat 1/N … N/N`, `lagoon`, `ridge i`, `motu i`,
`island i`. The list order does not matter for the result.

## Linear reefs

`linear_reef.py` builds a reef along a coast: deep ocean on the left (west),
land on the right (east). From west to east: ocean floor, outer slope,
forereef, reef flat, lagoon, land.

```python
from linear_reef import Channel, LinearReefParams, Motu, Ridge, Spurs, run

params = LinearReefParams(coast="straight", length=8000,
                          channels=[Channel(y=-2500, width=150), Channel(y=200), Channel(y=2600, width=200)],
                          ridges=[Ridge(y0=-2200, y1=-300)], motu=[Motu(y0=900, y1=2100)],
                          spurs=Spurs(spacing=40), resolution=2.0)
run(params, "my_reef")
```

Positions **across** the shore are distances `s` from the reef flat's outer
(ocean-side) edge, which is at easting `reef_x`; `s` grows toward the land.
Positions **along** the shore are northings `y`; the grid covers `length` m,
centered on y = 0.

| Parameter | Default | Meaning |
|---|---|---|
| `reef_x`, `length` | 0, 8000 | Easting of the reef flat's outer edge; alongshore extent of the grid |
| `coast` | `"straight"` | `"straight"` (rectangles), `"convex"` (headland) or `"concave"` (bay) |
| `radius_x`, `radius_y` | 8000, 12000 | Curved coasts: semi-axes of the ellipse that is the reef flat's outer edge, across and along the shore |
| `ocean_z`, `slope_top_z`, `reef_z` | −300, −50, −1.5 | As for atolls |
| `slope_width` / `slope_gradient`, `forereef_width`, `forereef_profile`, `forereef_reverse`, `reef_width` | 500 / None, 150, `CosineRamp()`, False, 300 | As for atolls |
| `lagoon_width`, `lagoon_z`, `lagoon_shore_z`, `lagoon_profile` | 1200, −15, −2, linear | Lagoon from `lagoon_z` behind the reef to `lagoon_shore_z` at the shore (`None`: flat) |
| `beach_z`, `land_z`, `land_width`, `land_profile` | 0.5, 15, 1000, linear | Land rising from `beach_z` at the shore to `land_z` over `land_width`, flat beyond |
| `channels` | [] | `Channel(y, width=120)`: a gap through the reef flat and forereef |
| `motu` | [] | `Motu(y0, y1, inset=40, width=150, z=3, shore_z=0.5, profile=GaussianBump(0.5, 0.2))`, as for atolls |
| `ridges` | [] | `Ridge(y0, y1, width=25, z=−0.5)` along the reef flat's outer edge |
| `spurs` | None | `Spurs(...)`: spurs and grooves on the forereef, see below |
| `ocean_margin`, `resolution`, `lon_0`, `lat_0` | 1000, 10, −149.5, −17.5 | Ocean floor shown west of the slope foot; grid; projection center |

### Straight, convex and concave coasts

- **Straight**: every band is a `Rectangle` between two eastings, spanning the
  grid alongshore, with a `linear` height (`LinearSlope` along east or west).
  Adjacent rectangles share their edge exactly. Channel sides are parallel.
- **Convex / concave**: every band edge is an ellipse with semi-axes
  `radius_x`, `radius_y` at the reef edge, scaled about one center: east of the
  coast (on the land side) for a convex headland, west of it (in the ocean) for
  a concave bay. Bands are `ratio` rings of `Ellipse`s cut to the half-plane
  facing the ocean or the land, with `center_boundary` heights, so they share
  their edges exactly, as atoll bands do. Widths are exact at y = 0, where the
  ellipse axis points across the shore. Elsewhere each band keeps the same
  fraction of the distance to the center, as for atolls. The arc must span the
  whole grid alongshore (`radius_y` large enough), which is checked. Northings
  (channels, motu, ridges, spurs) become sector angles through the reef-flat
  mid-line, so every piece that shares a gap edge has the same angle; channel
  sides are rays from the center.

### Spurs and grooves

`Spurs(spacing=40, jitter=0.4, sigma_across=6, sigma_along=25, position=0.5,
height=2, height_jitter=0.3, length_jitter=0.3, cutoff=3, y0=None, y1=None,
seed=0)` puts many elongated Gaussian ridges across the forereef. One spur
every `spacing` m (moved randomly by ±`jitter`/2 of it), `height` m high, with
standard deviations `sigma_across` along the shore and `sigma_along` across
it, centered at `position` across the forereef (0 = reef flat, 1 = slope
top). The grooves are the forereef surface left between the spurs. The random
draws are reproducible with `seed`.

Each spur is one feature, built so that it can only add to the forereef:

- its **footprint** is a piece of the forereef band itself: a rectangle with
  the forereef's east-west extent, or a sector of the forereef's ring on a
  curved coast. It is cut `cutoff` standard deviations either side of the
  spur axis;
- its **height** is the toolbox's `sum` of the forereef's own ramp (same type,
  values and profile) and a `gaussian2d` bump with `base = 0`, rotated across
  the shore. On a piece of the same band the ramp term is normalized exactly
  as on the whole forereef, so the spur rides on the forereef surface:
  `spur − forereef = bump ≥ 0`.

Spurs that would touch a channel are left out (they would fill it). They stop
at the forereef's edges, so keep `sigma_along` small enough for the Gaussian
to fade there (the defaults leave about 1 % of the height). Spurs need a fine
grid, 1–2 m for 6 m-wide spurs. A 4 × 8 km reef at 2 m with 200 spurs composes
in about 3 s straight and 7–9 s curved.

### Layering rules

These are the atoll rules: bands are strips (rectangles or ring portions)
sharing their edges exactly; a channel is a gap in the reef flat and forereef
over a two-part hidden slope (`channel floor (…)`); motu, ridges and spurs are
shallower features on top, kept out of the channel gaps. The land is a band
rising from the shore plus an `inland` feature at `land_z`. For a convex coast
that is the inner ellipse plus a rectangle east of the center; for a concave
coast it is a ring out to an ellipse that holds the whole grid.

## Smooth atolls

`smooth_atoll.py` builds an atoll with no vertical edge between reef, channels
and lagoon. Same conventions as [Atolls](#atolls) (elevations in meters,
positive up; angles CCW from east about the building center; band widths along
the semi-axis `a`; every band a scaled copy of the building shape, a `ratio`
ring sharing its edge with its neighbours).

```python
from heightmap_cad import GeneralizedSquircle
from smooth_atoll import RidgeParams, SmoothAtollParams, SpurParams, run

params = SmoothAtollParams(shape=GeneralizedSquircle(a=3000, b=3000, sides=5, n=5),
                           n_channels=5, ridge=RidgeParams(kind="flat"), spurs=SpurParams(spacing=40))
run(params, "my_smooth_atoll")          # --out, --tif, --depth, as for atoll.py
```

From the open ocean inwards: ocean floor (`ocean_z`, −100); outer slope
(`slope_gradient`, 1.0 = 45°, from `ocean_z` to `slope_top_z`, −50); forereef
(`forereef_width` 150, from `slope_top_z` to `reef_z_outer` with
`PowerCurve(forereef_power)`, 3); reef flat (`reef_width` 400, linear from
`reef_z_outer` −1 on the ocean side to `reef_z_inner` −3 on the lagoon side);
lagoon slope (`lagoon_slope_width` 200, `lagoon_profile` = smoothstep, down to
`lagoon_z`); lagoon (`lagoon_z`, −30, uniform).

- **Channels**: `n_channels` of them, equally spaced *along the reef outline*
  (arc length, not angle), the first at polar angle `channel_phase` (default
  the shape's rotation, an edge normal). The floor is `channel_width` wide at
  the reef mid-line, flat at `lagoon_z` through the reef and lagoon slope, and
  deepens over the forereef to `slope_top_z` with the forereef's profile. Each
  side has a `channel_bank_width` bank following `channel_profile`
  (smoothstep): the reef surface, its ridge and its spurs blend into the floor
  with no vertical cut (`channel_blend` height). `n_channels=0` gives none.
  Neighbouring channels may not overlap (checked).
- **Ridge**: `RidgeParams(kind="gaussian" | "flat", height, position, sigma,
  flat_order)`, added to the reef flat surface (`sum` height), so it rides on
  the reef slope and fades out in the channels. `"flat"` is a super-Gaussian
  of order `flat_order`: flatter top, smooth sides. A ridge whose tail at the
  reef flat edges exceeds 3 % of its height, or whose crest would emerge, is
  rejected. `ridge=None` for none.
- **Spurs and grooves**: `SpurParams(spacing, height, sigma_across,
  sigma_along, position)`: one `spur_pattern` height added to the forereef
  surface, spurs equally spaced along the outline. The count is rounded to a
  multiple of `n_channels` so every channel sector is identical. The grooves
  are the forereef surface. Spurs fade out in the channel banks. They need a
  1 to 2 m grid (a warning is raised otherwise). `spurs=None` for none.

A project is 6 features (ocean floor, outer slope, forereef, reef flat, lagoon
slope, lagoon) and about 8 KB, whatever the number of channels and spurs.

`reef_extras.py` registers `channel_blend`, `spur_pattern`, `supergaussian`
and, only if the toolbox has none, `sum` (same `first`/`second` fields). A
project that uses them opens in the editor once `atoll_tool` is installed:
its `heightmap_cad.plugins` entry point (see `pyproject.toml`) loads the
module at startup.

Limitations: the outer slope is exactly 45° on the edge normals of a squircle
and gentler towards its vertices (scaled copies, see Atolls); channel and
spur widths scale with the distance from the center like every band; channel
positions are in arc length along the outline, so with `n_channels` not a
multiple of the shape's number of sides the channels are not all on edge
normals.

## GeoTIFF

`--tif` writes the composed grid with the toolbox's `write_geotiff` (float32,
local oblique stereographic CRS centered on `lon_0, lat_0`). By default it
holds elevations. `--depth` (or `write_atoll(..., depth=True)`) flips the sign
at export only: positive depths, with emerged land negative. The JSON always
stores elevations.

## Tests

`tests/test_atoll.py` checks depths along cross-sections at known distances.
Bands are scaled copies, so along any ray whose reef edge is at `r_edge` a band
edge at `d` (along `a`) sits at `r_edge·(1 + d/a)`. The sections run on
circles, ellipses and N-sided squircles, along axes, edge normals, corners and
oblique rays. The invariants:

- no nodata, deepest value −300;
- the slope is linear and reaches −50 at the forereef edge;
- the reef flat holds its depth and the lagoon is not filled by any shallower
  feature (also checked pixel by pixel on a full 5 m grid);
- every feature is a native shape (no free polygons) and a project is small;
- each channel is continuous from the lagoon to the slope, on its axis and near
  its sides, for several forereef profiles. Its width at the reef mid-line is
  the requested one, the lagoon and the ocean form a single connected deep
  region only when there are channels, and the hidden slope changes no pixel
  outside the gaps;
- motu and islands are above 0, the ridge is shallower than the reef flat, and
  their cross-sections match the formulas;
- invalid parameters are rejected.

`tests/test_linear_reef.py` and `tests/test_curved_reef.py` check the linear
reefs the same way: exact cross-shore sections at y = 0 for every coast and
forereef profile, the same profile along every ray from the ellipse center on
curved coasts, no pixel between bands, channel continuity, width and
connectivity, the hidden slope showing only in the gaps, motu and ridges, and
spurs that only raise the forereef, stay out of the channels, point across the
shore and are reproducible.

`tests/test_smooth_atoll.py` checks the smooth atoll: levels and no nodata, the
45° outer slope, the power-function forereef, the reef slope and smoothstep
lagoon edge against exact values, N equally spaced channels (count, spacing,
floor width, wall slope), channel continuity from the lagoon to the slope, no
gradient above 1 anywhere, ridge shapes, spurs that only raise the forereef and
are regularly spaced, validation, the JSON round trip and the plugin types.

`tests/test_examples.py` builds each example, runs one from the command line
and opens each one in the editor (headless Qt, offscreen).

## Limitations

- **Channel sides are radial** (sector gaps about the building center). On a
  round atoll they are nearly parallel. Near the ends of an elongated shape, or
  between the edge normals of an N-sided squircle, they cross the reef
  obliquely and the gap widens outward (about 10% across the reef on a 5 km
  atoll). Placing channels on edge normals keeps them square.
- **Band widths vary around the atoll** (rule 2): they are given along `a`
  and scale with the distance from the center. On elongated shapes the bands
  are narrower, and the slope is steeper, along the short axis.
- Motu ends and island shores are vertical cuts, as every heightmap_cad edge
  is. There is no blending.
- **Linear reefs on curved coasts** inherit the scaled-copy rule: widths are
  exact at y = 0 and scale with the distance from the ellipse center
  elsewhere. A strongly curved coast (small `radius_y`) is rejected when its
  arc no longer spans the grid.
- **Spurs are many features** (one per spur, about 25 per km of coast at the
  default spacing). The editor lists and outlines each one; that is fine for
  a few hundred. A single periodic "corrugation" height type would be lighter
  but would lose the per-spur randomness.
