"""Build a small landscape in code, save it as a project and export a GeoTIFF.

Run:  python examples/demo_scene.py [output_dir]
Then open the project in the editor:  heightmap-cad <output_dir>/demo.json
"""

import sys
from pathlib import Path

from heightmap_cad import (
    CenterToBoundary,
    Circle,
    GeneralizedSquircle,
    ConstantHeight,
    CosineRamp,
    Ellipse,
    Feature,
    Grid,
    LinearSlope,
    PlaneGradient,
    Polygon,
    Project,
    Projection,
    RadialSlope,
    Rectangle,
    Smoothstep,
    Spherical,
    Squircle,
    Triangle,
    save_project,
)


def build() -> Project:
    project = Project(
        grid=Grid(width=4000, height=3000, res_x=5, res_y=5),  # centered on the projection origin
        projection=Projection(lon_0=6.86, lat_0=45.83),
        nodata=-9999.0,
    )
    add = project.add
    # A background is just a large feature: a gently tilted plane rising to the north.
    add(Feature(Rectangle(width=4000, height=3000), PlaneGradient(h0=200, gradient=0.02, direction=90),
                name="Valley floor"))
    add(Feature(Circle(cx=-900, cy=300, radius=700),
                RadialSlope(base=200, amplitude=600, invert=True, profile=CosineRamp()), name="Round hill"))
    add(Feature(Ellipse(cx=800, cy=-400, a=900, b=450, rotation=25),
                RadialSlope(base=250, amplitude=350, invert=True, profile=Spherical()), name="Dome ridge"))
    add(Feature(Squircle(cx=900, cy=900, a=450, b=300, n=4, rotation=-15), ConstantHeight(h=420), name="Mesa"))
    add(Feature(Circle(cx=-300, cy=-900, radius=500, sector_start=200, sector_stop=340),
                LinearSlope(direction=270, base=230, amplitude=300, profile=Smoothstep()), name="Fan"))
    add(Feature(Polygon(vertices=[[-1900, -1400], [-1300, -1200], [-1500, -700], [-1950, -800]]),
                ConstantHeight(h=330), name="Plateau"))
    add(Feature(Triangle.from_center(1500, 1100, 250, rotation=10),
                RadialSlope(base=300, amplitude=400, invert=True), name="Pyramid"))
    # A ring portion: a horseshoe rampart 150 m wide, open to the south-east.
    # Center -> boundary on a ring runs from the inner edge (450 m) to the outer edge (230 m).
    add(Feature(Circle(cx=1400, cy=-1050, radius=380, ring_mode="width", ring_width=150,
                       sector_start=-30, sector_stop=270),
                CenterToBoundary(h_center=450, h_boundary=230, profile=CosineRamp()), name="Rampart"))
    # A rounded pentagon whose dome reaches every edge at the same height,
    # so the slope is steeper towards the closer edges.
    add(Feature(GeneralizedSquircle(cx=-150, cy=1050, sides=5, a=320, b=320, n=5, rotation=90),
                CenterToBoundary(h_center=560, h_boundary=215, profile=Spherical(), reverse=True),
                name="Pentagon hill"))
    return project


def main(out_dir: str = ".") -> None:
    out = Path(out_dir)
    project = build()
    save_project(project, out / "demo.json")
    tif = project.export_geotiff(out / "demo.tif")
    print(f"wrote {out / 'demo.json'} and {tif} ({project.grid.ncols} x {project.grid.nrows} px)")


if __name__ == "__main__":
    main(*sys.argv[1:])
