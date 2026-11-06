"""Linear reefs along a convex coast (a headland bulging toward the ocean)
and a concave one (a bay), with three channels, a ridge, motu and spurs.

Every band edge is a portion of an ellipse: semi-axes radius_x (across the
shore) and radius_y (along the shore) at the reef flat's outer edge, all
scaled about one center (on the land side for convex, in the ocean for
concave).

    python examples/curved_reefs.py --out out --tif
"""
from dataclasses import replace

from linear_reef import Channel, LinearReefParams, Motu, Ridge, Spurs, run

base = LinearReefParams(
    length=6000,
    resolution=2.5,
    radius_x=6000,
    radius_y=9000,
    channels=[Channel(y=-1800, width=120), Channel(y=0, width=100), Channel(y=1900, width=150)],
    ridges=[Ridge(y0=-1500, y1=-300, width=25, z=-0.5)],
    motu=[Motu(y0=400, y1=1500, inset=40, width=150, z=3.0)],
    spurs=Spurs(spacing=40, sigma_across=6, sigma_along=25, height=2.0, seed=11),
)

variants = {
    "convex_reef": replace(base, coast="convex"),
    "concave_reef": replace(base, coast="concave"),
}

if __name__ == "__main__":
    for name, p in variants.items():
        run(p, name)
