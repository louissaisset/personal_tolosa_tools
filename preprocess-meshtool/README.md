# preprocess-meshtool

A command-line utility for generating some of the the necessary files for meshtool. Most notably : 
- The inner shoreline shapefiles from EXTER boundary and LTM shoreline inputs. 
- A default yaml file constructed from a list of shp files and a target resolution


## Installation

Install the tool locally in editable mode (recommended for development) or with development utilities:
```bash
# Standard installation (includes all runtime dependencies)
pip install -e .
```
> **Note**: Requires Python 3.9+ and automatically installs `geopandas`, `shapely`, `numpy`, `pandas`, and `matplotlib`.

## Quick Start

The tool is invoked via the `preprocess-meshtool` command. It requires the use of the LTM coastline file path (either in the constants or as --ltm_file), it s: the path to your EXTER boundary shapefile and the target mesh resolution (in meters).

```bash
# Default run
preprocess-meshtool 

# Specify a processing method (default is 'C')
preprocess-meshtool -m D
preprocess-meshtool --method extended

# Use a custom LTM file via environment variable or a keyword (the same is true for the bathy file (TIF_DEFAULT_PATH or --tif_file)
export MESHTOOL_LTM_PATH="/data/coastal/LTM_REGION.shp"
preprocess-meshtool -m E
preprocess-meshtool -m E --ltm_file /data/coastal/LTM_REGION.shp

# Use specific files  
preprocess-meshtool --shp_file my_EXTER_boundary.shp 
preprocess-meshtool --tif_file /path/to/my/bathy.tif
preprocess-meshtool --shp_file my_EXTER_boundary.shp --shp_file_interior my_INTER_countours.shp --tif_file /path/to/my/bathy.tif

# Skip or add steps to the pre-processing
preprocess-meshtool --only_plot --shp_file my_EXTER_boundary.shp --shp_file_interior my_INTER_countours.shp
preprocess-meshtool --only_tif --shp_file my_EXTER_boundary.shp --tif_file /path/to/my/bathy.tif
preprocess-meshtool --only_yaml --shp_file my_EXTER_boundary.shp --shp_file_interior my_INTER_countours.shp --tif_file final/bathy.tif

preprocess-meshtool --with_yaml --with_tif --no_plot

```

## Processing Pipelines

Select a pipeline with `--method` (`-m`). Each method applies a distinct sequence of geometric operations:

| Method | Flag | Purpose | Key Operations |
|:---|:---|:---|:---|
| **Corrected** | `C` or `corrected` | **Default.** Smoothed coastlines & islands with buffered infrastructure properly integrated. | 1. Morphological smoothing (buffer/unbuffer)<br>2. Tombolo-risk island removal<br>3. Douglas-Peucker simplification<br>4. Small/isolated island filtering<br>5. Infrastructure extraction & buffering<br>6. Carve separation mask from shorelines<br>7. Merge results |
| **Direct** | `D` or `direct` | Smoothed natural boundaries + explicit exterior ocean lines. Avoids spurious loops. | 1. Smooth coast/island polygons<br>2. Remove tombolo-risk islands<br>3. Simplify geometry<br>4. Filter small islands<br>5. Compute outer boundary lines (`ocean*`)<br>6. Remove spurious loops & re-index tags<br>7. Merge inner & outer lines |
| **Extended** | `E` or `extended` | Pure natural coastlines & islands, clipped to the processed EXTER buffer. | 1. Smooth coast/island polygons<br>2. Remove tombolo-risk islands<br>3. Simplify geometry<br>4. Filter small islands<br>5. Clip to EXTER buffer<br>6. Convert polygons to LineStrings |
| **Only Infrastructure** | `O` or `only_infra` | Isolates human-made features for later mesh depth correction. | 1. Extract infrastructure categories from LTM<br>2. Apply resolution-scaled buffer<br>3. Smooth & simplify contours<br>4. Return pure infrastructure geometry |
| **Create Exter boundary** | `P` or `polygon_exter` | Creates an exterior boundary for the mesh to be used as shp_file | 1. Plots the LTM, the user selects a polygon over the  plot<br>2. Reprojects the plygon in a strereoscopic coordinate system<br>3. Cuts the polygon according to the LTM line<br>4. Asks the user to assign land and ocean tags<br>5. Saves in a shp file |
| **Create Tif from shp** | `T` or `tif_projcut` | Projects and cuts a tif file in the CRS of shp_file | 1. Selects the area of the tif_file to be read<br>2. Cuts the original tif using the convex hull of shp_file<br>3. Projects the portion of the tif file in the shp CRS<br>4. <br>5. Saves in a tif file |

## Configuration & Defaults

### Environment Variables
| Variable | Description | Default Fallback |
|:---|:---|:---|
| `MESHTOOL_LTM_PATH` | Default path to the LTM shoreline shapefile | `/local/home/lsaisset/DATA/CONFIG_DATA/SHP_LAYERS/LTM_ATL.shp` |

> 💡 **Tip**: Set `MESHTOOL_LTM_PATH` in your shell profile (`~/.bashrc` or `~/.zshrc`) to avoid passing `--ltm_file` on every run.

### Automatic Parameter Scaling
Geometric thresholds are automatically derived from your `reso` value if not explicitly provided:
- `tombolo_dmin` = `1.0 × reso`
- `tombolo_dmax` = `3.0 × reso`
- `smooth_buff` = `2.0 × reso`
- `simplify_tol` = `0.1 × reso`
- `island_dist` = `5.0 × reso`
- `island_perim` = `10.0 × reso`
- `island_area` = `15.0 × reso²`
- `infra_buff` = `1.5 × reso`
- `infra_sep_buff` = `3.0 × reso`

### Interactive Polygon Selection
When `--kept_poly` is omitted, the tool plots candidate polygons and prompts you to enter space-separated indices of shore polygons to keep. Provide `--kept_poly 0 2 5` to skip the prompt in automated workflows.


