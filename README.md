# Personal TOLOSA Toolbox

Monorepo grouping several related tools. The three subfolders below were imported from their original repositories with full git history (`git subtree add`, no squash). Each import commit records the commit it came from.

## Subfolders

### `preprocess-meshtool/`

Preprocessing steps that generate the files needed by meshtool (inner/outer shoreline shapefiles, default yaml file).

- Original repository: https://github.com/submar-tlse/preprocess-meshtool
- Imported branch: `main`
- Imported commit: [`afc97e91a0d001cb15dbab2d0d7a2235f7986c89`](https://github.com/submar-tlse/preprocess-meshtool/commit/afc97e91a0d001cb15dbab2d0d7a2235f7986c89) (`hotfix`)

### `tif_sandbox/`

Package `heightmap-cad`: parametric height maps of fictitious landscapes, with a small CAD-like editor and georeferenced GeoTIFF export.

- Original repository: https://github.com/submar-tlse/tif_sandbox
- Imported branch: `main`
- Imported commit: [`ec77c614d20b39ed13b6df026a488ce64cbf145b`](https://github.com/submar-tlse/tif_sandbox/commit/ec77c614d20b39ed13b6df026a488ce64cbf145b) (`Version 0.0.01`)

### `reef_and_atolls/`

Package `atoll-tool`: synthetic atoll and reef bathymetries built with `heightmap_cad`, written as heightmap_cad project JSON and optionally as GeoTIFF.

- Original repository: https://github.com/submar-tlse/reef_and_atolls
- Imported branch: `main`
- Imported commit: [`f2c61d7cf65f032ae0537bd9a26cbf12b4a1ca7f`](https://github.com/submar-tlse/reef_and_atolls/commit/f2c61d7cf65f032ae0537bd9a26cbf12b4a1ca7f) (`version 0.0.01`)

## Other content

- `personal_tolosa_tools/` and `scripts/`: existing TOLOSA toolbox and scripts, unchanged by this import.
