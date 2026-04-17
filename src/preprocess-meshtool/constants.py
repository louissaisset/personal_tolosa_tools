# Default values used in the preprocessing 

# Default paths
LTM_DEFAULT_PATH = "/local/home/lsaisset/DATA/CONFIG_DATA/SHP_LAYERS/LTM_ATL.shp"
TIF_DEFAULT_PATH = "/local/home/lsaisset/DATA/CONFIG_DATA/MNT_LAYERS/L1/MNT_TOPOBATHY_FINISTERE_NP_cropped_Brest_large_1_filled_nearest.tif"
EXTER_SHP_DEFAULT_PATH = ""
INTER_SHP_DEFAULT_PATH = ""
RESULT_DEFAULT_NAME = "RESULT.shp"

# Default geometric values
REMOVED_CATSLC = [] # [9, 12, 13]
METHOD_DEFAULT = "C"
RESO_DEFAULT = 10
EXTER_BUFFER_DEFAULT = -500
RELAX_BUFFER_DEFAULT = 0


# DEFAULT YAML FILE TEMPLATE
OFFSHORE_KEYWORDS = {"ocean", "relax", "open", "bound", "sea", "offshore", "lateral"}
LAND_KEYWORDS     = {"land", "lands", "terre"}
COASTAL_KEYWORDS  = {"coast", "island", 'infras', 'infrastructures'}
YAML_TEMPLATE_DEFAULT = """\
# ================================================================================================ #
# MESHING TOOLS : create_mesh, bathy_smooth, diagnostic                                           #
# ================================================================================================ #
 
tool: create_mesh
 
# -------------------------------------------------------------------------- #
# General inputs                                                             #
# -------------------------------------------------------------------------- #
 
# Bathymetry
# bathy_file_MSL : referenced to mean sea level. Format tif. (best if already in stereoscopic projection)
bathy_file_MSL: {tif_file}
 
# shp_files (in stereoscopic projection)
shp_file: {shp_file}
shp_file_interior: {shp_file_interior}
physical_tag_interior: {physical_tag_interior}
 
# Mesh file path for regional file creation
msh_file: {msh_file}
 
# File of regional.depth-ele.a to use for diagnostic
projBathyFile: {projBathyFile}
 
# Coordinate system of the QGIS project
# stereo : EPSG 9809 - WGS 84 : +proj=sterea +lat_0=XXXX +lon_0=YYYY +k=1 +x_0=X0 +y_0=Y0 +datum=WGS84 +units=m +no_defs
# lonlat : EPSG:4326 - WGS 84 : +proj=latlong +ellps=WGS84 +unit=degrees
coordinatesystem: {input_srs}
 
# Regional projections srs
regional:
  input_srs: {input_srs}
  output_srs: +proj=latlong +ellps=WGS84 +unit=degrees
 
# Constraints to be applied to create the mesh :
#      - 1 : resolution (physicalsBC) : wanted resolution depending on the distance to the coast (MANDATORY)
#      - 2 : dispersion (wave_length) : Resolution of the dispersion relation to solve specific wavelengths
#      - 3 : bathy_grad  : Reffinement constraints on bathymetry gradients
#      - 4 : min_dt      : Minimum time step on the mesh
constraints: resolution, bathy_grad, min_dt, # dispersion, wave_setup
 
# Offset for constraints computing
ssh_target: 7.
 
# Minimum cell's size in meters
min_size: {min_size}
 
# Show the map of constraints and mesh size before meshing
plot_constraint_map: 0
 
# 1 - Boundary conditions : reffinement thresholds depending on the distance to the coast (MANDATORY)
physicalsBC:
{physicals_bc}
 
# 2 - Number of points per wave length : Resolution of the dispersion relation
wave_length:
  dispersion: airy #, sw, lct
  file:
  period_min: 100   #seconds
  nb_pts: 10
 
# 3 - Lessen the constraints for the bathymetry gradients
# Multiplies the size computed by the gradient constraints by a
# coefficient y = 1 + ( coeff_max - 1 ) * exp( -slope * size )
# When the size approaches 0, the new value of size will approach coeff_max,
# and as the size grows towards higher values, the size will be multiplied
# by 1, and stay as it was computed by the gradient constraints.
coeff_grad:
  active: True
  coeff_max: 0.001
  slope: 1000.
 
# 4 - Minimum time step
min_dt:
  cfl: 1.
  umax: 3.
  dt: 1.
 
# 5 - Define the resolution depending on the wave setup
wave_setup:
  file: some/path/to/file.nc
  resmin: 50 #m
  resmax: 20 #m
  min_wavesetup: 0.1 #m
  max_wavesetup: 0.4 #m
 
 
# Mesh Algorithm: Frontal Delaunay
algo: 6
 
# No smoothing, only projection using median depth in cells
smoothBathy:
  tool: None # create_mesh #bathy_smooth # None
  size_filtering: 5. #m
  smoothBathyFile: #/your/path/to/your/smoothed/bathymetry.nc # OPTIONNAL
 
# Diagnostic keys to check and write inside a vtk file
diagnostic: time_step, size
"""