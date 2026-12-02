"""A straight linear reef with three channels, a ridge, motu, and spurs and
grooves on the forereef. A 2 m grid resolves the spurs.

    python examples/linear_reef_spurs.py --out out --tif
"""
from linear_reef import Channel, LinearReefParams, Motu, Ridge, Spurs, run

params = LinearReefParams(
    length=4000,
    resolution=2.0,
    channels=[Channel(y=-1200, width=120), Channel(y=100, width=80), Channel(y=1300, width=150)],
    ridges=[Ridge(y0=-1000, y1=-200, width=25, z=-0.5)],
    motu=[Motu(y0=400, y1=1100, inset=40, width=150, z=3.0)],
    spurs=Spurs(spacing=40, jitter=0.4, sigma_across=6, sigma_along=25, height=2.0, seed=7),
)

if __name__ == "__main__":
    run(params, "linear_reef_spurs")
