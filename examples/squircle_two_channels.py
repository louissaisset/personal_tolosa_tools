"""A 5-sided squircle atoll with two channels and a lagoon deepening to the center.

The channels are placed on edge normals (rotation + 72 k degrees), where
their radial sides cross the reef squarely.

    python examples/squircle_two_channels.py --out out --tif
"""
from atoll import AtollParams, Channel, run
from heightmap_cad import GeneralizedSquircle, Smoothstep

params = AtollParams(
    shape=GeneralizedSquircle(a=5000, b=3800, sides=5, n=5, rotation=12),
    reef_width=350,
    forereef_width=200,
    forereef_profile=Smoothstep(),
    slope_gradient=0.6,          # 250 m over 417 m
    lagoon_z=-25,
    lagoon_center_z=-40,         # linear deepening toward the center
    channels=[
        Channel(angle=228, width=250),
        Channel(angle=300, width=120),
    ],
)

if __name__ == "__main__":
    run(params, "squircle_two_channels")
