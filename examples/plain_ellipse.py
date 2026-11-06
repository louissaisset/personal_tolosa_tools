"""A plain elliptical atoll: ocean floor, outer slope, forereef, reef flat, lagoon.

    python examples/plain_ellipse.py --out out --tif
"""
from atoll import AtollParams, run
from heightmap_cad import Ellipse

params = AtollParams(
    shape=Ellipse(a=6000, b=3800, rotation=25),   # outer edge of the reef flat
    reef_width=400,                               # reef flat at -1.5 m
    forereef_width=150,                           # -1.5 m to -50 m, cosine profile
    slope_width=500,                              # -50 m to -300 m
    lagoon_z=-30,
)

if __name__ == "__main__":
    run(params, "plain_ellipse")
