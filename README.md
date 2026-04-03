# preprocess-meshtool

A command-line utility for generating some of the the necessary files for meshtool. Most notably : 
- The inner shoreline shapefiles from EXTER boundary and LTM shoreline inputs. 
- A default yaml file constructed from a list of shp files and a target resolution


## Installation

Install the tool locally in editable mode (recommended for development) or with development utilities:
```bash
# Standard installation (includes all runtime dependencies)
pip install -e .

# With development & testing tools
pip install -e ".[dev]"
```
> **Note**: Requires Python 3.9+ and automatically installs `geopandas`, `shapely`, `numpy`, `pandas`, and `matplotlib`.

## Quick Start

The tool is invoked via the `preprocess-meshtool` command. It requires two positional arguments: the path to your EXTER boundary shapefile and the target mesh resolution (in meters).

```bash
# Default run (Method C - Corrected)
preprocess-meshtool path/to/exter_boundary.shp 100

# Specify a processing method
preprocess-meshtool path/to/exter_boundary.shp 100 -m D
preprocess-meshtool path/to/exter_boundary.shp 250 --method extended

# Use a custom LTM file via environment variable
export MESHTOOL_LTM_PATH="/data/coastal/LTM_REGION.shp"
preprocess-meshtool path/to/exter_boundary.shp 150 -m E

# Extract only infrastructure contours (for depth correction)
preprocess-meshtool path/to/exter_boundary.shp 100 -m O

# Non-interactive batch run (skip plots, show timings)
preprocess-meshtool path/to/exter_boundary.shp 100 -m C --no_plot --verbose
```

## Processing Pipelines

Select a pipeline with `--method` (`-m`). Each method applies a distinct sequence of geometric operations:

| Method | Flag | Purpose | Key Operations |
|:---|:---|:---|:---|
| **Corrected** | `C` or `corrected` | **Default.** Smoothed coastlines & islands with buffered infrastructure properly integrated. | 1. Morphological smoothing (buffer/unbuffer)<br>2. Tombolo-risk island removal<br>3. Douglas-Peucker simplification<br>4. Small/isolated island filtering<br>5. Infrastructure extraction & buffering<br>6. Carve separation mask from shorelines<br>7. Merge results |
| **Direct** | `D` or `direct` | Smoothed natural boundaries + explicit exterior ocean lines. Avoids spurious loops. | 1. Smooth coast/island polygons<br>2. Remove tombolo-risk islands<br>3. Simplify geometry<br>4. Filter small islands<br>5. Compute outer boundary lines (`ocean*`)<br>6. Remove spurious loops & re-index tags<br>7. Merge inner & outer lines |
| **Extended** | `E` or `extended` | Pure natural coastlines & islands, clipped to the processed EXTER buffer. | 1. Smooth coast/island polygons<br>2. Remove tombolo-risk islands<br>3. Simplify geometry<br>4. Filter small islands<br>5. Clip to EXTER buffer<br>6. Convert polygons to LineStrings |
| **Only Infrastructure** | `O` or `only_infra` | Isolates human-made features for later mesh depth correction. | 1. Extract infrastructure categories from LTM<br>2. Apply resolution-scaled buffer<br>3. Smooth & simplify contours<br>4. Return pure infrastructure geometry |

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
- `infra_buff` = `0.5 × reso`
- `infra_sep_buff` = `3.0 × reso`

### Interactive Polygon Selection
When `--kept_poly` is omitted, the tool plots candidate polygons and prompts you to enter space-separated indices of shore polygons to keep. Provide `--kept_poly 0 2 5` to skip the prompt in automated workflows.
```

