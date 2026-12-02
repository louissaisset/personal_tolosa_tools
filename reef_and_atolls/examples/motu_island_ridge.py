"""An atoll with motu on its reef flat, a central island and an outer ridge.

Angles are absolute (degrees counterclockwise from east, about the atoll
center).

    python examples/motu_island_ridge.py --out out --tif
"""
from atoll import AtollParams, Island, Motu, Ridge, run
from heightmap_cad import Ellipse, Spherical

params = AtollParams(
    shape=Ellipse(a=7000, b=4500, rotation=-15),
    reef_width=600,
    motu=[
        Motu(start=-40, stop=10, inset=80, width=300, z=3.0),                     # dome, crest mid-band
        Motu(start=20, stop=55, inset=60, width=250, z=2.0, profile=None),        # flat
        Motu(start=150, stop=172, inset=120, width=200, z=2.5, profile=Spherical()),  # high on the ocean side
    ],
    islands=[
        Island(shape=Ellipse(cx=-1500, cy=500, a=600, b=350, rotation=30), peak_z=12.0),
    ],
    ridges=[
        Ridge(start=200, stop=260, width=40, z=-0.5),
    ],
)

if __name__ == "__main__":
    run(params, "motu_island_ridge")
