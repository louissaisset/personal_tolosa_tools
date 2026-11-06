"""Coastal structures of the three EurOtop families on a synthetic beach.

* a sea dike with a berm, a toe berm and a crest (storm) wall, along a
  bending crest line;
* a detached rubble-mound breakwater with a crown wall, a toe berm and round
  heads;
* a caisson (battered vertical wall) on a rubble foundation mound, with a
  fill behind it;
* a rock revetment (rubble slope) against the land, its lee side hidden by
  the land.

The beach rises from -12 m in the south to +5 m in the north. Each structure
is combined with it by per-pixel maximum; the script checks that along a
transect through each one and writes the project JSON and a GeoTIFF.

    python examples/coastal_structures.py --out out
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from heightmap_cad import (Feature, Grid, LinearSlope, Project, Projection, Rectangle, RubbleMound, SeaDike,
                           StructureHeight, VerticalWall, compose_points, export_project, save_project)


def build() -> Project:
    project = Project(grid=Grid(width=1600, height=1000, res_x=1.0, res_y=1.0),
                      projection=Projection(lon_0=-4.15, lat_0=47.82))
    project.add(Feature(Rectangle(width=1600, height=1000), LinearSlope(direction=90, base=-12, amplitude=17),
                        name="beach"))
    structures = {
        "sea dike": SeaDike(
            vertices=[[-750, 280], [-400, 300], [-150, 240]], seaward="right",
            crest_z=6.5, crest_width=5, upper_cot=4, berm_width=8, berm_z=3.0, lower_cot=3,
            toe_width=5, toe_z=-0.5, toe_cot=2, wall_height=1.0, wall_width=0.6, wall_setback=1.0,
            land_cot=3, base_z=-8),
        "breakwater": RubbleMound(
            vertices=[[-300, -150], [100, -170]], seaward="right", ends="round",
            crest_z=4.0, crest_width=5, wall_width=4, wall_z=5.5, upper_cot=1.5, berm_z=-2.0, lower_cot=2,
            toe_width=6, toe_z=-6.0, toe_cot=1.5, lee_cot=1.5, base_z=-14),
        "caisson": VerticalWall(
            vertices=[[250, -60], [700, -110]], seaward="right",
            crest_z=5.0, crest_width=12, face_cot=0.1, foot_z=-5.0, mound_width=8, mound_cot=2,
            back_width=20, back_z=3.5, back_cot=2, base_z=-14),
        "revetment": RubbleMound(
            vertices=[[150, 250], [750, 230]], seaward="right",
            crest_z=5.5, crest_width=3, upper_cot=2, lower_cot=2, berm_z=0.0, toe_width=3, toe_z=-1.5,
            toe_cot=1.5, lee_cot=1.0, base_z=-6),
    }
    for name, shape in structures.items():
        project.add(Feature(shape, StructureHeight(), name=name))
    return project


def check(project: Project) -> None:
    """Along the mid transect of each structure, the composed map equals
    max(beach, section)."""
    beach = project.features[:1]
    print(f"{'structure':<12}{'crest (m)':>10}{'max on transect':>17}{'max |error|':>13}")
    for f in project.features[1:]:
        sh = f.shape
        x0, y0, nx, ny = sh.frame_at(sh.length / 2)
        s_min, s_max = sh.section_extent()
        s = np.linspace(s_min - 20, s_max + 20, 2001)
        x, y = x0 + s * nx, y0 + s * ny
        expected = np.fmax(compose_points(beach, x, y), sh.section_at(s))
        got = compose_points(project.features, x, y)
        err = float(np.max(np.abs(got - expected)))
        assert err < 1e-9, f"{f.name}: the maximum rule does not hold ({err})"
        print(f"{f.name:<12}{sh.crest_z:>10.2f}{got.max():>17.2f}{err:>13.1e}")


def main(out="out") -> Project:
    project = build()
    check(project)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    save_project(project, out / "coastal_structures.json")
    export_project(project, out / "coastal_structures.tif")
    g = project.grid
    print(f"wrote {out / 'coastal_structures.json'} and .tif ({g.ncols} x {g.nrows} px at {g.res_x:g} m)")
    return project


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="out")
    main(ap.parse_args().out)
