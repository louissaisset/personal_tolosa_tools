"""Smooth squircle atoll: 45 deg outer slope, power-law forereef with regular
spurs and grooves, gently sloping reef with N equally spaced channels and a
ridge, smooth channel banks and a smooth reef-to-lagoon transition.

    python examples/smooth_squircle_atoll.py --out out --tif          # elevations (m, positive up)
    python examples/smooth_squircle_atoll.py --out out --tif --depth  # GeoTIFF in positive depths
    heightmap-cad out/smooth_squircle_atoll.json                      # open in the editor
                                                                      # (atoll_tool installed: the plugin loads itself)
"""
from heightmap_cad import GeneralizedSquircle
from smooth_atoll import RidgeParams, SmoothAtollParams, SpurParams, run

N_CHANNELS = 5          # number of equally spaced channels (0 = none)
RIDGE = "gaussian"      # "gaussian", "flat" (flatter-topped) or None

params = SmoothAtollParams(
    # 1. generalized squircle: 5 sides, apothem a = b = 3 km, outer edge of the reef flat
    shape=GeneralizedSquircle(a=3000, b=3000, sides=5, n=5, rotation=0),

    # 2. 45 deg outer slope from -100 m to -50 m (width = 50 m / 1.0 = 50 m along a)
    ocean_z=-100, slope_top_z=-50, slope_gradient=1.0,

    # 5. forereef: -1 m -> -50 m over 150 m with a power-function profile t**3
    forereef_width=150, forereef_power=3.0,

    # 4. reef flat 400 m wide, slightly sloping towards the lagoon (-1 m ocean side, -3 m lagoon side)
    reef_width=400, reef_z_outer=-1.0, reef_z_inner=-3.0,

    # 3. + 9. uniform 30 m lagoon, joined to the reef by a smooth 200 m slope
    lagoon_z=-30, lagoon_slope_width=200,

    # 4. + 8. N equally spaced channels, flat 150 m floor, 100 m smooth banks on each side
    n_channels=N_CHANNELS, channel_width=150, channel_bank_width=100,

    # 7. ridge on the reef flat (Gaussian, or flatter-topped with kind="flat")
    ridge=None if RIDGE is None else RidgeParams(kind=RIDGE, height=1.0, position=0.8, sigma=25),

    # 6. regular spurs and grooves: one spur every 40 m along the forereef, 2 m high
    spurs=SpurParams(spacing=40, height=2.0, sigma_across=6, sigma_along=22, position=0.5),

    resolution=2.0,     # spurs need 1-2 m
)

if __name__ == "__main__":
    run(params, "smooth_squircle_atoll")
