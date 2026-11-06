"""Prepare the inputs of the mesh-tool meshing library for the coastal-structures scene.

The scene (a beach with a sea dike, a detached breakwater, a caisson and a revetment, see
``coastal_structures.py``) is composed on its grid, and one folder receives everything mesh-tool needs:

* ``<name>.tif``   the bathymetry (elevations, metres, positive up),
* ``<name>.shp``   the domain boundary, with the arcs named in the ``physical`` field:
                   ``obc`` (open sea), ``land`` (coast), ``island`` and ``structure``
                   (coast arcs on a dike, mound or wall, to refine them apart),
* ``input.yaml``   the run configuration, with a size law for every arc name.

Launch the meshing from that folder, in the mesh-tool environment::

    python -m meshtool input.yaml

This script only prepares the files. Usage::

    python examples/meshtool_case.py --out out
"""

from __future__ import annotations

import argparse
import runpy
from pathlib import Path

from heightmap_cad import export_meshtool_case
from heightmap_cad.io.meshtool import BoundaryOptions, MeshOptions

HERE = Path(__file__).resolve().parent


def main(out: str = "out"):
    project = runpy.run_path(str(HERE / "coastal_structures.py"))["build"]()
    case = export_meshtool_case(
        project, Path(out) / "coastal_structures_meshtool", "coastal_structures",
        boundary=BoundaryOptions(split_open_sides=True),
        mesh=MeshOptions(min_size=3.0, constraints=("distance", "wave_length", "bathy_grad"), period_min=8.0))
    print(case.summary())
    return case


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="out", help="output directory (default: out)")
    main(ap.parse_args().out)
