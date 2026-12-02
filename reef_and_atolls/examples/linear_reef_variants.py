"""A straight linear reef built from rectangles, with three channels, in four
variants: plain, with an outer ridge, with motu, with both.

Ocean to the west (left), land to the east (right).

    python examples/linear_reef_variants.py --out out --tif
"""
from dataclasses import replace

from heightmap_cad import Spherical
from linear_reef import Channel, LinearReefParams, Motu, Ridge, run

params = LinearReefParams(
    length=8000,                 # alongshore extent (m), y from -4000 to 4000
    reef_width=300,              # reef flat at -1.5 m, outer edge at x = 0
    forereef_width=150,          # -1.5 m to -50 m, cosine profile
    slope_width=500,             # -50 m to -300 m
    lagoon_width=1200,           # -15 m behind the reef, rising to -2 m at the shore
    channels=[Channel(y=-2500, width=150), Channel(y=200, width=100), Channel(y=2600, width=200)],
)

ridges = [Ridge(y0=-2200, y1=-300, width=25, z=-0.5), Ridge(y0=600, y1=2300, width=25, z=-0.5)]
motu = [
    Motu(y0=-3800, y1=-2800, inset=40, width=150, z=3.0),                       # dome, crest mid-band
    Motu(y0=-1500, y1=-600, inset=60, width=120, z=2.0, profile=None),          # flat
    Motu(y0=900, y1=2100, inset=40, width=180, z=2.5, profile=Spherical()),     # high on the ocean side
]

variants = {
    "linear_reef": params,
    "linear_reef_ridge": replace(params, ridges=ridges),
    "linear_reef_motu": replace(params, motu=motu),
    "linear_reef_ridge_motu": replace(params, ridges=ridges, motu=motu),
}

if __name__ == "__main__":
    for name, p in variants.items():
        run(p, name)
